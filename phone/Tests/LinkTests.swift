import XCTest
@testable import Brickgauge

/// The link over a real socket on this machine.
@MainActor
final class LinkTests: XCTestCase {
    private func connected() async throws -> (Link, FakeMac) {
        let mac = try FakeMac()
        try await wait("a port") { mac.address != nil }
        let link = Link(hello: .hello(pretend: true), key: .test)
        link.start(address: mac.address)
        try await wait("the connection") { link.isConnected && mac.connections == 1 }
        return (link, mac)
    }

    func testHelloComesFirstAndMessagesArrive() async throws {
        let (link, mac) = try await connected()
        var messages: [MacMessage] = []
        link.onMessage = { messages.append($0) }
        link.sendState(.answer(1, why: nil))
        try await wait("two messages") { mac.received.count == 2 }
        XCTAssertEqual(mac.received.first, .hello(pretend: true))
        mac.send("Z", "whatever")
        mac.send("O", #"{"id": 4, "do": "photo"}"#)
        try await wait("the order") { !messages.isEmpty }
        XCTAssertEqual(messages, [.order(Order(id: 4, work: .photo))])
        link.stop()
        mac.close()
    }

    func testItConnectsAgainAfterAboutOneSecond() async throws {
        let (link, mac) = try await connected()
        let first = link.session
        mac.hangUp()
        try await wait("the loss") { !link.isConnected }
        let lost = Clock.now
        try await wait("the second connection") { link.isConnected }
        XCTAssertEqual(Clock.now - lost, 1, accuracy: 0.5)
        XCTAssertEqual(link.session, first + 1)
        link.stop()
        mac.close()
    }

    func testAMacThatStartsLaterIsReached() async throws {
        let early = try FakeMac()
        try await wait("a port") { early.address != nil }
        let address = try XCTUnwrap(early.address)
        early.close()
        let link = Link(hello: .hello(pretend: true), key: .test)
        link.start(address: address)
        try await Task.sleep(nanoseconds: 1_500_000_000)
        XCTAssertFalse(link.isConnected)
        let late = try FakeMac(port: address.port)
        try await wait("the connection") { link.isConnected }
        link.stop()
        late.close()
    }

    func testALengthThatIsTooLongClosesTheConnection() async throws {
        let (link, mac) = try await connected()
        mac.send(Data([0x4D, 0x7F, 0, 0, 0]))
        try await wait("the loss") { !link.isConnected }
        link.stop()
        mac.close()
    }

    func testVideoIsDroppedWhileTheFrameBeforeIsStillLeaving() async throws {
        let (link, mac) = try await connected()
        // Larger than what the network stack takes in at once.
        let frame = Message("V", Data(count: 30_000_000))
        XCTAssertTrue(link.sendVideo(frame))
        XCTAssertFalse(link.sendVideo(frame))
        try await wait("the frame", for: 20) { mac.received.contains { $0.body.count == frame.body.count } }
        try await wait("room for the next") { link.sendVideo(Message("V", Data([1]))) }
        link.stop()
        mac.close()
    }

    func testAMacWithAnotherKeyNeverGetsAMessageAndIsNotObeyed() async throws {
        let mac = try FakeMac(key: .other)
        try await wait("a port") { mac.address != nil }
        let link = Link(hello: .hello(pretend: true), key: .test)
        var messages = 0
        link.onMessage = { _ in messages += 1 }
        link.start(address: mac.address)
        try await wait("two attempts") { mac.arrivals >= 2 }
        try await wait("the reason") { if case .refused = link.status { return true } else { return false } }
        XCTAssertEqual(mac.connections, 0)
        XCTAssertEqual(mac.received, [])
        XCTAssertEqual(link.session, 0)
        XCTAssertEqual(messages, 0)
        link.stop()
        mac.close()
    }

    func testWithoutAKeyItDoesNotEvenTryAndPairingStartsIt() async throws {
        let mac = try FakeMac()
        try await wait("a port") { mac.address != nil }
        let link = Link(hello: .hello(pretend: true), key: nil)
        link.start(address: mac.address)
        try await Task.sleep(nanoseconds: 1_300_000_000)
        XCTAssertEqual(link.status, .notPaired)
        XCTAssertEqual(mac.arrivals, 0)
        link.pair(with: .test)
        try await wait("the connection") { link.isConnected }
        link.pair(with: .other)
        XCTAssertFalse(link.isConnected)
        try await wait("an attempt with the new key") { mac.arrivals >= 2 }
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertFalse(link.isConnected)
        link.stop()
        mac.close()
    }
}
