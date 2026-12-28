import XCTest
@testable import Brickgauge

/// A card that gives one list after the other, and the last one again and again.
@MainActor
private final class FakeCard: PhotoCard {
    var lastPhoto: TimeInterval?
    var lists: [[CardFile]] = []
    var refusal: String?
    var now = 1000.0
    private(set) var calls: [String] = []

    func openCard() async throws {
        calls.append("open \(Int(now))")
        if let refusal { throw Refusal(refusal) }
    }

    func cardFiles(within limit: TimeInterval) async throws -> [CardFile] {
        lists.count > 1 ? lists.removeFirst() : lists.first ?? []
    }

    func closeCard() async { calls.append("close") }
}

@MainActor
final class CardReaderTests: XCTestCase {
    private var card = FakeCard()
    private var arrived: [String: Data] = [:]
    private nonisolated static let photo = Data([0xFF, 0xD8, 1, 2, 3, 0xFF, 0xD9])

    override func setUp() async throws {
        card = FakeCard()
        arrived = [:]
    }

    private func file(
        _ name: String, _ bytes: Data? = photo, size: Int? = nil, created: String = "2026-12-27 10:00:00"
    ) -> CardFile {
        CardFile(name: name, size: Int64(size ?? bytes?.count ?? 0), created: created) { bytes }
    }

    private func fetch(_ names: [String]) async throws -> Fetched {
        let reader = CardReader(card: card, clock: { [card] in card.now }, wait: { [card] in card.now += $0 })
        return try await reader.fetch(names) { name, bytes in
            self.arrived[name] = bytes
            return true
        }
    }

    func testPhotosArriveAndTheOthersAreMissing() async throws {
        card.lists = [[file("DJI_0001.JPG"), file("DJI_0002.JPG"), file("DJI_0002.DNG")]]
        let fetched = try await fetch(["DJI_0002.JPG", "DJI_0003.JPG"])
        XCTAssertEqual(fetched, Fetched(missing: ["DJI_0003.JPG"]))
        XCTAssertEqual(arrived, ["DJI_0002.JPG": CardReaderTests.photo])
        XCTAssertEqual(card.calls, ["open 1000", "close"])
    }

    func testTheCardRestsTenSecondsAfterTheLastPhoto() async throws {
        card.lists = [[file("DJI_0001.JPG")]]
        card.lastPhoto = 996
        _ = try await fetch(["DJI_0001.JPG"])
        XCTAssertEqual(card.calls, ["open 1006", "close"])
    }

    func testAFalseListIsReadAgainAfterThreeSeconds() async throws {
        let falseLists = [[], [file("DJI_0000.jpg", nil)], [file("DJI_0000.jpg")],
                          [file("DJI_0001.JPG", nil), file("DJI_0002.JPG", nil)], [file("DJI_0009.JPG")]]
        for falseList in falseLists {
            try await setUp()
            card.lists = [falseList, falseList, [file("DJI_0001.JPG")]]
            let fetched = try await fetch(["DJI_0001.JPG"])
            XCTAssertEqual(fetched, Fetched(missing: []))
            XCTAssertEqual(card.calls, ["open 1000", "close", "open 1003", "close", "open 1006", "close"])
        }
    }

    func testAfterThreeFalseListsThePersonHasToTakeTheCard() async throws {
        card.lists = [[file("DJI_0000.jpg", nil)]]
        let fetched = try await fetch(["DJI_0001.JPG"])
        XCTAssertEqual(fetched.missing, ["DJI_0001.JPG"])
        XCTAssertEqual(fetched.why, "The drone gives no true list of its photos: take them from the card")
        XCTAssertEqual(card.calls.count, 6)
    }

    func testACardThatDoesNotOpenIsTriedThreeTimesAndClosed() async throws {
        card.refusal = "busy"
        let fetched = try await fetch(["DJI_0001.JPG"])
        XCTAssertEqual(fetched.why, "The drone gives no true list of its photos: take them from the card (busy)")
        XCTAssertEqual(card.calls, ["open 1000", "close", "open 1003", "close", "open 1006", "close"])
    }

    func testAPhotoThatIsNotWholeIsMissing() async throws {
        let cut = CardReaderTests.photo.dropLast(2)
        card.lists = [[file("A.JPG", Data(), size: 7), file("B.JPG", CardReaderTests.photo, size: 8),
                       file("C.JPG", cut), file("D.JPG", nil, size: 7), file("E.JPG")]]
        let fetched = try await fetch(["A.JPG", "B.JPG", "C.JPG", "D.JPG", "E.JPG"])
        XCTAssertEqual(fetched, Fetched(missing: ["A.JPG", "B.JPG", "C.JPG", "D.JPG"]))
        XCTAssertEqual(Array(arrived.keys), ["E.JPG"])
    }

    /// DJI may write zeros or a second small picture after the end of the photo.
    func testMoreAfterTheEndMarkIsFineAndAnUnknownSizeToo() async throws {
        let padded = CardReaderTests.photo + Data(repeating: 0, count: 60_000)
        let far = CardReaderTests.photo + Data(repeating: 0, count: 70_000)
        card.lists = [[file("A.JPG", padded), file("B.JPG", far), file("C.JPG", size: 0)]]
        let fetched = try await fetch(["A.JPG", "B.JPG", "C.JPG"])
        XCTAssertEqual(fetched, Fetched(missing: ["B.JPG"]))
    }

    func testTheNewestOfANameCounts() async throws {
        let new = CardReaderTests.photo + Data([0])
        card.lists = [[file("DJI_0001.JPG", new, created: "2026-12-27 10:00:00"),
                       file("DJI_0001.JPG", created: "2025-01-01 10:00:00")]]
        _ = try await fetch(["DJI_0001.JPG"])
        XCTAssertEqual(arrived["DJI_0001.JPG"], new)
    }

    func testACancelledFetchClosesTheCard() async throws {
        let first = file("A.JPG")
        card.lists = [[first, CardFile(name: "B.JPG", size: 7, created: "") {
            withUnsafeCurrentTask { $0?.cancel() }
            return CardReaderTests.photo
        }]]
        let task = Task { try await fetch(["A.JPG", "B.JPG"]) }
        let result = await task.result
        XCTAssertThrowsError(try result.get()) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(Array(arrived.keys), ["A.JPG"])
        XCTAssertEqual(card.calls, ["open 1000", "close"])
    }
}
