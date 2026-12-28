import XCTest
@testable import Brickgauge

final class RestartTests: XCTestCase {
    private static let suite = "org.example.brickgauge.restart-tests." + UUID().uuidString
    private var store: UserDefaults!

    override func setUp() {
        store = UserDefaults(suiteName: RestartTests.suite)
        store.removePersistentDomain(forName: RestartTests.suite)
    }

    override func tearDown() {
        store.removePersistentDomain(forName: RestartTests.suite)
    }

    func testNothingIsNeededBeforeTheFirstRehearsal() {
        XCTAssertFalse(Restart(store: store).isNeeded)
    }

    func testTheRestartIsStillNeededAfterTheAppWasKilled() {
        Restart(store: store).simulatorStarts()
        var next = Restart(store: store)
        XCTAssertTrue(next.isNeeded)
        for now in 0..<10 { next.look(aircraft: false, remote: true, at: Double(now)) }
        XCTAssertTrue(next.isNeeded, "this app has not seen the aircraft yet")
        for now in 10..<20 { next.look(aircraft: true, remote: true, at: Double(now)) }
        XCTAssertTrue(next.isNeeded)
        for now in 20..<30 { next.look(aircraft: false, remote: true, at: Double(now)) }
        XCTAssertFalse(next.isNeeded)
        XCTAssertFalse(Restart(store: store).isNeeded)
    }

    /// A short loss of the radio looks the same.
    func testOnlyEightSecondsWithoutTheAircraftAreARestart() {
        for (gone, needed) in [(7, true), (9, false)] {
            var subject = Restart(store: store)
            subject.simulatorStarts()
            subject.look(aircraft: true, remote: true, at: 0)
            for now in 1...1 + gone { subject.look(aircraft: false, remote: true, at: Double(now)) }
            subject.look(aircraft: true, remote: true, at: Double(2 + gone))
            XCTAssertEqual(subject.isNeeded, needed, "gone for \(gone) seconds")
        }
    }

    func testThePersonCanSayThatItWasDone() {
        let subject = Restart(store: store)
        subject.simulatorStarts()
        subject.wasDone()
        XCTAssertFalse(Restart(store: store).isNeeded)
    }

    /// Without the cable nobody knows what the aircraft does.
    func testACableThatIsPulledOutIsNoRestart() {
        var subject = Restart(store: store)
        subject.simulatorStarts()
        subject.look(aircraft: true, remote: true, at: 0)
        subject.look(aircraft: false, remote: true, at: 1)
        for now in 2..<10 { subject.look(aircraft: false, remote: false, at: Double(now)) }
        for now in 10..<20 { subject.look(aircraft: false, remote: true, at: Double(now)) }
        subject.look(aircraft: true, remote: true, at: 20)
        XCTAssertTrue(subject.isNeeded)
    }
}
