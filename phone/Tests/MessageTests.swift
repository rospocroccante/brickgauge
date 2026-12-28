import XCTest
@testable import Brickgauge

final class MessageTests: XCTestCase {
    private func object(_ message: Message) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: message.body) as? [String: Any])
    }

    private func velocity(_ json: String) -> Velocity? {
        guard case let .velocity(velocity)? = MacMessage(Message("M", Data(json.utf8))) else { return nil }
        return velocity
    }

    private func order(_ json: String) -> Order? {
        guard case let .order(order)? = MacMessage(Message("O", Data(json.utf8))) else { return nil }
        return order
    }

    // MARK: The stream

    func testTheHeaderIsALetterAndFourBytesBigEndian() {
        XCTAssertEqual(Message("H", Data([7, 8])).bytes, Data([0x48, 0, 0, 0, 2, 7, 8]))
        let long = Message("V", Data(count: 0x012345)).bytes
        XCTAssertEqual(long.prefix(5), Data([0x56, 0, 1, 0x23, 0x45]))
    }

    func testAStreamCutAnywhereGivesTheSameMessages() throws {
        let sent = [Message("M", Data("abc".utf8)), Message("O", Data()), Message("M", Data(count: 300))]
        let stream = sent.reduce(Data()) { $0 + $1.bytes }
        for size in 1...stream.count {
            var reader = MessageReader()
            var received: [Message] = []
            var rest = stream
            while !rest.isEmpty {
                received += try reader.read(Data(rest.prefix(size)))
                rest = Data(rest.dropFirst(size))
            }
            XCTAssertEqual(received, sent, "pieces of \(size)")
        }
    }

    func testAPieceThatIsASliceOfAnotherBuffer() throws {
        let stream = Data([1, 2, 3]) + Message("M", Data([9])).bytes
        var reader = MessageReader()
        XCTAssertEqual(try reader.read(stream[3...5]), [])
        XCTAssertEqual(try reader.read(stream[6...]), [Message("M", Data([9]))])
    }

    func testALengthAboveSixtyFourMebibytesIsAnError() throws {
        var reader = MessageReader()
        XCTAssertEqual(try reader.read(Data([0x4D, 4, 0, 0, 0])), [])
        reader = MessageReader()
        XCTAssertThrowsError(try reader.read(Data([0x4D, 4, 0, 0, 1])))
        reader = MessageReader()
        XCTAssertThrowsError(try reader.read(Data([0x4D, 0xFF, 0xFF, 0xFF, 0xFF])))
    }

    func testUnknownKindsAreSkipped() throws {
        var reader = MessageReader()
        let stream = Message("Z", Data([1, 2])).bytes + Message("O", Data(#"{"id":1,"do":"land"}"#.utf8)).bytes
        let known = try reader.read(stream).compactMap(MacMessage.init)
        XCTAssertEqual(known, [.order(Order(id: 1, work: .land))])
    }

    // MARK: Mac to phone

    func testVelocities() {
        XCTAssertEqual(
            velocity(#"{"forward": 0.2, "right": -1, "up": 0.0, "turn": 12.5}"#),
            Velocity(forward: 0.2, right: -1, up: 0, turn: 12.5))
    }

    func testVelocitiesThatAreNotFiniteReachTheGuardAsSuch() {
        for bad in ["NaN", "Infinity", "-Infinity", "1e999", "null", "\"fast\""] {
            let read = velocity(#"{"forward": 0.1, "right": \#(bad), "up": 0.0, "turn": 0.0}"#)
            XCTAssertEqual(read?.isFinite, false, bad)
        }
        XCTAssertEqual(velocity("{}")?.isFinite, false)
        XCTAssertEqual(velocity("nonsense")?.isFinite, false)
        XCTAssertEqual(velocity("")?.isFinite, false)
    }

    func testOrders() {
        XCTAssertEqual(order(#"{"id": 7, "do": "photo"}"#), Order(id: 7, work: .photo))
        XCTAssertEqual(order(#"{"id": 7, "do": "prepare"}"#), Order(id: 7, work: .prepare))
        XCTAssertEqual(order(#"{"id": 7, "do": "takeoff"}"#), Order(id: 7, work: .takeoff))
        XCTAssertEqual(order(#"{"id": 7, "do": "release"}"#), Order(id: 7, work: .release))
        XCTAssertEqual(
            order(#"{"id": 9, "do": "fetch", "names": ["A.JPG", "B.JPG"]}"#),
            Order(id: 9, work: .fetch(names: ["A.JPG", "B.JPG"])))
        XCTAssertEqual(
            order(#"{"id": 3, "do": "rehearse", "on": true}"#), Order(id: 3, work: .rehearse(on: true)))
    }

    func testOrdersThatMakeNoSense() {
        XCTAssertEqual(order(#"{"id": 1, "do": "loop"}"#), Order(id: 1, work: .unknown("loop")))
        XCTAssertEqual(order(#"{"id": 1, "do": "fetch"}"#), Order(id: 1, work: .unknown("fetch")))
        XCTAssertEqual(order(#"{"id": 1, "do": "rehearse"}"#), Order(id: 1, work: .unknown("rehearse")))
        XCTAssertEqual(order(#"{"id": 1}"#), Order(id: 1, work: .unknown("")))
        XCTAssertNil(order(#"{"do": "land"}"#))
        XCTAssertNil(order("[1]"))
    }

    // MARK: Phone to Mac

    func testHello() throws {
        let hello = try object(.hello(pretend: true))
        XCTAssertEqual(hello as NSDictionary, ["protocol": 1, "aircraft": NSNull(), "pretend": true])
    }

    func testStateHasEveryField() throws {
        var state = AircraftState()
        state.connected = true
        state.height = 1.5
        state.velocity = [0.1, .nan, -0.2]
        state.battery = 88
        let message = Message.state(
            state, at: 12.5, armed: true, control: false, landing: true, letGo: nil, notice: nil)
        let fields = try object(message)
        XCTAssertEqual(Set(fields.keys), [
            "time", "connected", "armed", "control", "motors", "flying", "height", "heading", "velocity",
            "gimbal", "battery", "low_battery", "satellites", "gps", "vision", "photos_left", "camera_busy",
            "mode", "rehearsal", "place", "let_go", "notice", "aircraft", "landing",
        ])
        XCTAssertEqual(fields["landing"] as? Bool, true)
        XCTAssertEqual(fields["time"] as? Double, 12.5)
        XCTAssertEqual(fields["velocity"] as? [Double], [0.1, 0, -0.2])
        XCTAssertEqual(fields["photos_left"] as? Int, -1)
        XCTAssertTrue(fields["place"] is NSNull)
        XCTAssertTrue(fields["let_go"] is NSNull)
        XCTAssertTrue(fields["aircraft"] is NSNull)
        XCTAssertTrue(String(decoding: message.body, as: UTF8.self).contains(#""armed":true"#))
    }

    func testStateWithAPlaceAndAReason() throws {
        var state = AircraftState()
        state.place = [1, 2, 3]
        state.model = "DJI Mini 2"
        let fields = try object(
            .state(state, at: 0, armed: false, control: false, landing: false, letGo: "You pressed STOP", notice: "x"))
        XCTAssertEqual(fields["place"] as? [Double], [1, 2, 3])
        XCTAssertEqual(fields["let_go"] as? String, "You pressed STOP")
        XCTAssertEqual(fields["aircraft"] as? String, "DJI Mini 2")
    }

    func testAnswers() throws {
        let good = try object(.answer(7, why: nil, adding: ["name": "DJI_0123.JPG"]))
        XCTAssertEqual(good as NSDictionary, ["id": 7, "ok": true, "why": NSNull(), "name": "DJI_0123.JPG"])
        let bad = try object(.answer(8, why: "Not armed"))
        XCTAssertEqual(bad as NSDictionary, ["id": 8, "ok": false, "why": "Not armed"])
    }

    func testVideoAndFile() {
        XCTAssertEqual(
            Message.video(Data([0xFF, 0xD8]), at: 1.0).body, Data([0x3F, 0xF0, 0, 0, 0, 0, 0, 0, 0xFF, 0xD8]))
        XCTAssertEqual(Message.file(named: "A.J", Data([5]))?.body, Data([0, 3, 0x41, 0x2E, 0x4A, 5]))
        XCTAssertNil(Message.file(named: String(repeating: "x", count: 70_000), Data()))
    }

    // MARK: Addresses

    func testAddresses() {
        XCTAssertEqual(MacAddress("127.0.0.1")?.host, "127.0.0.1")
        XCTAssertEqual(MacAddress("127.0.0.1")?.port, 5600)
        XCTAssertEqual(MacAddress(" mac.local:5601 ")?.host, "mac.local")
        XCTAssertEqual(MacAddress("mac.local:5601")?.port, 5601)
        XCTAssertEqual(MacAddress("fe80::1")?.host, "fe80::1")
        XCTAssertEqual(MacAddress("[::1]:77")?.host, "::1")
        XCTAssertEqual(MacAddress("[::1]:77")?.port, 77)
        for bad in ["", "  ", "mac:", "mac:0", "mac:99999", ":5600", "a b", "[::1]x"] {
            XCTAssertNil(MacAddress(bad), bad)
        }
    }
}
