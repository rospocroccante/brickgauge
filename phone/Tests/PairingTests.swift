import XCTest
@testable import Brickgauge

@MainActor
final class PairingTests: XCTestCase {
    private final class Store: KeyStore {
        var key: PairingKey?
        var works = true

        func load() -> PairingKey? { key }

        func save(_ key: PairingKey) -> Bool {
            if works { self.key = key }
            return works
        }
    }

    /// 32 bytes, 0 to 31, as Python's `base64.urlsafe_b64encode` writes them without padding.
    private let text = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8"
    private let store = Store()
    private var mayPair = true
    private var used: [PairingKey] = []
    private lazy var pairing = Pairing(
        store: store, mayPair: { [unowned self] in self.mayPair }, use: { [unowned self] in self.used.append($0) })

    private func open(_ link: String) throws {
        pairing.open(try XCTUnwrap(URL(string: link)))
    }

    // MARK: The key

    func testReadsTheKeyAsTheMacWritesIt() {
        XCTAssertEqual(PairingKey(text: text)?.bytes, Data(0..<32))
        let both = PairingKey(text: String(repeating: "-_", count: 21) + "8")
        XCTAssertEqual(both?.bytes.prefix(3), Data([0xFB, 0xFF, 0xBF]))
    }

    func testRefusesKeysOfTheWrongLengthOrAlphabet() {
        let start = String(text.dropLast())
        let end = String(text.dropFirst())
        var bad: [String] = ["", start, text + "A", text + "=", start + "="]
        bad += ["+" + end, "/" + end, " " + end, "\u{E9}" + String(end.dropFirst())]
        // Decodes to the same bytes, but nobody writes it like this.
        bad.append(start + "9")
        for key in bad { XCTAssertNil(PairingKey(text: key), key) }
    }

    func testTheKeyDoesNotShowItself() throws {
        let key = try XCTUnwrap(PairingKey(text: text))
        var dumped = ""
        dump(key, to: &dumped)
        for shown in ["\(key)", String(reflecting: key), "\(Optional(key) as Any)", dumped] {
            XCTAssertFalse(shown.contains(text) || shown.contains("32 bytes"), shown)
        }
    }

    func testReadsTheLink() throws {
        let good = try XCTUnwrap(URL(string: "brickgauge://pair?key=\(text)"))
        XCTAssertEqual(PairingKey(link: good)?.bytes, Data(0..<32))
        for bad in [
            "brickgauge://pair", "brickgauge://pair?key=", "brickgauge://pair?key=abc", "brickgauge://fly?key=\(text)",
            "https://pair?key=\(text)", "brickgauge://pair?key=\(text)&key=\(text)", "brickgauge://pair?other=\(text)",
        ] {
            XCTAssertNil(PairingKey(link: try XCTUnwrap(URL(string: bad))), bad)
        }
    }

    // MARK: The question

    func testNothingHappensWithoutAYes() throws {
        try open("brickgauge://pair?key=\(text)")
        XCTAssertTrue(pairing.asks)
        XCTAssertNil(store.key)
        XCTAssertEqual(used, [])
        pairing.answer(false)
        XCTAssertFalse(pairing.asks)
        pairing.answer(true)
        XCTAssertNil(store.key)
        XCTAssertEqual(used, [])
    }

    func testAYesReplacesTheKey() throws {
        store.key = .other
        try open("brickgauge://pair?key=\(text)")
        pairing.answer(true)
        XCTAssertEqual(store.key?.bytes, Data(0..<32))
        XCTAssertEqual(used, [try XCTUnwrap(store.key)])
        XCTAssertNil(pairing.notice)
    }

    func testABadLinkIsRefusedInWordsWithoutTheKey() throws {
        try open("brickgauge://pair?key=\(text)x")
        XCTAssertFalse(pairing.asks)
        let notice = try XCTUnwrap(pairing.notice)
        XCTAssertFalse(notice.contains(text))
    }

    func testNotWhileFlyingNeitherWhenOpenedNorWhenAnswered() throws {
        mayPair = false
        try open("brickgauge://pair?key=\(text)")
        XCTAssertFalse(pairing.asks)
        XCTAssertNotNil(pairing.notice)
        mayPair = true
        try open("brickgauge://pair?key=\(text)")
        mayPair = false
        pairing.answer(true)
        XCTAssertNil(store.key)
        XCTAssertEqual(used, [])
        XCTAssertNotNil(pairing.notice)
    }

    func testAKeyThatCannotBeKeptIsNotUsed() throws {
        store.works = false
        try open("brickgauge://pair?key=\(text)")
        pairing.answer(true)
        XCTAssertEqual(used, [])
        XCTAssertNotNil(pairing.notice)
    }

    func testOnlyThePretendAircraftTakesItsKeyFromTheCommandLine() {
        let options = LaunchOptions(["app", "-key", text])
        store.key = .other
        XCTAssertEqual(Pairing.firstKey(pretend: true, options: options, store: store)?.bytes, Data(0..<32))
        XCTAssertEqual(Pairing.firstKey(pretend: false, options: options, store: store), .other)
        XCTAssertEqual(Pairing.firstKey(pretend: true, options: LaunchOptions(["app"]), store: store), .other)
        XCTAssertNil(Pairing.firstKey(pretend: true, options: LaunchOptions(["app", "-key", "short"]), store: store))
    }

    // MARK: Several Macs

    func testMacsTakeTurns() {
        var turns = Turns<String>()
        XCTAssertNil(turns.current)
        turns.failed()
        turns.found(["a", "b", "c"])
        var tried: [String?] = []
        for _ in 0..<4 {
            tried.append(turns.current)
            turns.failed()
        }
        XCTAssertEqual(tried, ["a", "b", "c", "a"])
        XCTAssertEqual(turns.current, "b")
        turns.found(["0", "a", "b"])
        XCTAssertEqual(turns.current, "b", "a new false Mac does not take the turn")
        turns.found(["0", "a"])
        XCTAssertEqual(turns.current, "0")
        turns.found([])
        XCTAssertNil(turns.current)
    }
}
