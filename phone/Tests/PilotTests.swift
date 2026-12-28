import XCTest
@testable import Brickgauge

/// The pilot with an aircraft that writes down what it is told, a Mac over a real socket, and a
/// clock that only the test moves.
@MainActor
final class PilotTests: XCTestCase {
    /// Tests of two build folders can run at the same time and must not share their settings.
    private static let suite = "org.example.brickgauge.pilot-tests."
        + String(Bundle.main.bundlePath.utf8.reduce(5381) { $0 &* 33 &+ UInt64($1) }, radix: 36)

    private var now = 1000.0
    private var aircraft = FakeAircraft()
    private var link = Link(hello: .hello(pretend: false), key: .test)
    private var mac: FakeMac!
    private var pilot: Pilot!
    private var store: UserDefaults!

    override func setUp() async throws {
        now = 1000
        aircraft = FakeAircraft()
        aircraft.state.connected = true
        aircraft.state.battery = 80
        aircraft.state.photosLeft = 10
        aircraft.state.sticks = [0, 0, 0, 0]
        aircraft.state.modeSwitch = 1
        aircraft.state.gps = 4
        store = UserDefaults(suiteName: PilotTests.suite)
        store.removePersistentDomain(forName: PilotTests.suite)
        mac = try FakeMac()
        try await wait("a port") { self.mac.address != nil }
        link = Link(hello: .hello(pretend: false), key: .test)
        pilot = Pilot(aircraft: aircraft, link: link, store: store, clock: { [unowned self] in self.now })
        link.start(address: mac.address)
        try await wait("the connection") { self.link.isConnected }
    }

    override func tearDown() async throws {
        link.stop()
        mac.close()
        store.removePersistentDomain(forName: PilotTests.suite)
    }

    /// Moves the clock in steps of 40 ms, with an aircraft that keeps talking.
    private func pass(_ seconds: TimeInterval) {
        let end = now + seconds
        while now < end - 1e-9 {
            now += Pilot.period
            aircraft.state.heard = now
            aircraft.state.sticksHeard = now
            aircraft.state.batteryHeard = now
            pilot.tick()
        }
    }

    private func arm() {
        pass(0.04)
        pilot.holdBegan()
        pass(1.04)
        pilot.holdEnded()
    }

    /// Gives an order over the socket and waits for its answer while the clock runs.
    private func order(_ id: Int, _ rest: String, line: UInt = #line) async throws -> [String: Any] {
        mac.send("O", #"{"id": \#(id), "do": \#(rest)}"#)
        for _ in 0..<500 {
            if let answer = mac.answer(id) { return answer }
            pass(0.04)
            try await Task.sleep(nanoseconds: 4_000_000)
        }
        XCTFail("no answer to order \(id)", line: line)
        return [:]
    }

    private func deliver(_ id: Int, _ rest: String) async throws {
        mac.send("O", #"{"id": \#(id), "do": \#(rest)}"#)
        try await Task.sleep(nanoseconds: 50_000_000)
    }

    private func hover() {
        aircraft.state.motors = true
        aircraft.state.flying = true
        aircraft.state.height = 1.2
    }

    /// Armed in the air, in control.
    private func armInTheAir() {
        hover()
        arm()
        pass(0.04)
    }

    /// The Mac keeps asking for 0.5 m/s forward while the clock runs.
    private func fly(_ seconds: TimeInterval) async throws {
        let end = now + seconds
        while now < end - 1e-9 {
            mac.send("M", #"{"forward": 0.5, "right": 0, "up": 0, "turn": 0}"#)
            try await Task.sleep(nanoseconds: 15_000_000)
            pass(0.04)
        }
    }

    // MARK: Control

    /// The app may have died in flight, with virtual stick mode on.
    func testANewStartEndsControlUntilTheAircraftConfirms() {
        aircraft.controlRefusal = "busy"
        hover()
        pass(2)
        XCTAssertGreaterThanOrEqual(aircraft.count("control off"), 5)
        XCTAssertEqual(aircraft.count("send"), 0)
        XCTAssertEqual(pilot.screen.missing, [Guard.unconfirmed])
        XCTAssertEqual(pilot.screen.notice, Guard.unconfirmed)
        aircraft.controlRefusal = nil
        pass(0.4)
        aircraft.forget()
        pass(2)
        XCTAssertEqual(aircraft.calls, [])
        XCTAssertNil(pilot.screen.notice)
        XCTAssertEqual(pilot.screen.missing, [])
    }

    func testAReconnectionEndsControlAgain() {
        pass(0.1)
        aircraft.forget()
        aircraft.state.connected = false
        aircraft.onControlLost?()
        aircraft.state.connected = true
        pass(0.4)
        XCTAssertEqual(aircraft.calls, ["control off"])
    }

    /// The radio link takes its time: an answer counts although the app has asked again meanwhile.
    func testAnAnswerThatTakesLongerThanTheNextTryCounts() {
        aircraft.answersLater = true
        pass(1)
        XCTAssertGreaterThan(aircraft.controlAnswers.count, 2)
        aircraft.controlAnswers[0](nil)
        XCTAssertTrue(pilot.mayPair)
    }

    func testAnOldAnswerDoesNotCountForANewWish() async throws {
        armInTheAir()
        aircraft.answersLater = true
        pilot.stop()
        pass(0.1)
        let old = try XCTUnwrap(aircraft.controlAnswers.first)
        aircraft.state.connected = false
        aircraft.onControlLost?()
        aircraft.state.connected = true
        old(nil)
        XCTAssertFalse(pilot.mayPair)
        pass(0.1)
        XCTAssertEqual(pilot.screen.missing, [Guard.unconfirmed])
    }

    func testArmingTakesControlAndChangesTheSettings() {
        arm()
        XCTAssertEqual(aircraft.calls, ["control off", "control on"])
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 0, .lostRemote: 0])
    }

    func testStopSendsZeroThenEndsControlAndPutsTheSettingsBack() {
        hover()
        arm()
        pass(0.2)
        aircraft.forget()
        pilot.stop()
        XCTAssertEqual(aircraft.calls, ["send", "control off"])
        XCTAssertEqual(aircraft.sent, [.zero])
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 1, .lostRemote: 2])
        pass(1)
        XCTAssertEqual(aircraft.calls, ["send", "control off"])
    }

    func testAnUnconfirmedStopGoesOnSendingZeroAndSaysSo() async throws {
        armInTheAir()
        try await fly(0.2)
        aircraft.forget()
        aircraft.controlRefusal = "busy"
        pilot.stop()
        pass(2)
        XCTAssertGreaterThan(aircraft.sent.count, 45)
        XCTAssertEqual(aircraft.sent.filter { $0 != .zero }, [])
        XCTAssertGreaterThanOrEqual(aircraft.count("control off"), 5)
        XCTAssertEqual(pilot.screen.letGo, "You pressed STOP")
        XCTAssertEqual(pilot.screen.missing, [Guard.unconfirmed])
        XCTAssertEqual(pilot.screen.notice, Guard.unconfirmed)
        try await Task.sleep(nanoseconds: 50_000_000)
        pass(0.12)
        try await wait("the state") { self.mac.objects("S").last?["notice"] as? String == Guard.unconfirmed }
        XCTAssertEqual(mac.objects("S").last?["control"] as? Bool, true)
        aircraft.controlRefusal = nil
        pass(0.4)
        aircraft.forget()
        pass(1)
        XCTAssertEqual(aircraft.calls, [])
        XCTAssertNil(pilot.screen.notice)
    }

    /// The zeros after letting go can fail for a second as well.
    func testFailingZerosDoNotStartTheEndOfControlAgain() {
        armInTheAir()
        aircraft.answersLater = true
        pilot.stop()
        aircraft.onControlLost?()
        aircraft.controlAnswers[0](nil)
        pass(0.1)
        XCTAssertEqual(pilot.screen.missing, [])
    }

    func testAStickLetsGoWithoutWaitingForTheNextTick() {
        hover()
        arm()
        pass(0.2)
        aircraft.forget()
        aircraft.state.sticks = [0, 0, 0, 100]
        aircraft.onChange?()
        XCTAssertEqual(aircraft.calls, ["send", "control off"])
    }

    func testVelocitiesGoOutWithEveryTickAndOnlyThen() async throws {
        hover()
        arm()
        mac.send("M", #"{"forward": 5, "right": 0, "up": 0, "turn": 0}"#)
        try await Task.sleep(nanoseconds: 50_000_000)
        aircraft.forget()
        pass(0.2)
        XCTAssertEqual(aircraft.sent.count, 5)
        XCTAssertEqual(aircraft.sent.map(\.forward), Array(repeating: 0.6, count: 5))
        aircraft.onChange?()
        XCTAssertEqual(aircraft.sent.count, 5)
    }

    func testEndingControlIsRepeatedUntilTheAircraftConfirms() {
        hover()
        arm()
        aircraft.forget()
        aircraft.controlRefusal = "busy"
        pilot.stop()
        pass(1)
        XCTAssertGreaterThanOrEqual(aircraft.calls.filter { $0 == "control off" }.count, 3)
        aircraft.controlRefusal = nil
        pass(0.4)
        aircraft.forget()
        pass(2)
        XCTAssertEqual(aircraft.calls, [])
    }

    func testAnAircraftThatRefusesControlInFlightIsGivenBack() {
        hover()
        pass(0.04)
        aircraft.controlRefusal = "not now"
        aircraft.forget()
        arm()
        for _ in 0..<60 {
            pass(0.1)
            pilot.tick()
        }
        XCTAssertFalse(pilot.screen.armed)
        XCTAssertNotNil(pilot.screen.letGo)
        XCTAssertEqual(aircraft.sent.filter { $0 != .zero }, [])
    }

    func testControlThatEndsInTheAirIsNotTakenBack() async throws {
        armInTheAir()
        try await fly(0.2)
        XCTAssertEqual(aircraft.sent.last?.forward, 0.5)
        aircraft.forget()
        aircraft.onControlLost?()
        try await fly(1)
        XCTAssertEqual(aircraft.count("control on"), 0)
        XCTAssertEqual(aircraft.sent.filter { $0 != .zero }, [])
        XCTAssertFalse(pilot.screen.armed)
        XCTAssertEqual(pilot.screen.letGo, "The aircraft ended virtual stick mode")
    }

    func testControlThatEndsOnTheGroundIsAskedForAgain() {
        arm()
        pass(0.1)
        aircraft.forget()
        aircraft.onControlLost?()
        pass(1)
        XCTAssertEqual(aircraft.calls.first, "control on")
        XCTAssertTrue(pilot.screen.armed)
    }

    /// The screen shows on the ground that control is refused; the take-off goes on.
    func testRefusedControlIsShownOnTheGroundAndDoesNotCancelTheTakeOff() async throws {
        aircraft.controlRefusal = "not on the ground"
        arm()
        pass(6)
        XCTAssertEqual(pilot.screen.notice, "The aircraft refuses control: not on the ground")
        try await takeOff(1)
        aircraft.state.takingOff = true
        hover()
        pass(3)
        XCTAssertEqual(aircraft.count("cancel take-off"), 0)
        XCTAssertTrue(pilot.screen.armed)
        aircraft.state.takingOff = false
        pass(4)
        XCTAssertNil(mac.answer(1))
        aircraft.controlRefusal = nil
        pass(1)
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["ok"] as? Bool, true)
        XCTAssertEqual(aircraft.count("cancel take-off"), 0)
    }

    func testControlRefusedAfterTheTakeOffLeavesTheDroneHovering() async throws {
        aircraft.controlRefusal = "no"
        arm()
        try await takeOff(1)
        hover()
        pass(5.6)
        XCTAssertFalse(pilot.screen.armed)
        XCTAssertEqual(aircraft.count("cancel take-off"), 0)
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["why"] as? String, "Let go: The aircraft refused control: no")
    }

    // MARK: Leaving the screen

    func testTheAppStaysAwakeUntilTheDroneIsGivenBack() {
        var awake: [Bool] = []
        pilot.stayAwake = { awake.append($0) }
        armInTheAir()
        aircraft.controlRefusal = "busy"
        pilot.foreground(false)
        XCTAssertEqual(pilot.screen.letGo, nil)
        pass(1)
        XCTAssertEqual(awake, [true])
        XCTAssertEqual(pilot.screen.letGo, "The app left the screen")
        aircraft.controlRefusal = nil
        pass(0.4)
        XCTAssertEqual(awake, [true, false])
        pilot.foreground(false)
        XCTAssertEqual(awake, [true, false, false])
    }

    // MARK: Taking control

    func testARefusalIsNotBelievedWhenTheModeSaysOtherwise() async throws {
        aircraft.controlRefusal = "unknown error"
        aircraft.mode = false
        hover()
        pass(0.2)
        XCTAssertEqual(pilot.screen.missing, [], "the mode says that virtual stick mode is off")
        aircraft.mode = true
        arm()
        try await fly(6)
        XCTAssertTrue(pilot.screen.armed)
        XCTAssertEqual(aircraft.sent.last?.forward, 0.5)

        pilot.stop()
        pass(2)
        XCTAssertEqual(pilot.screen.missing, [Guard.unconfirmed], "the mode says that it is still on")
    }

    func testAnAircraftThatIgnoresVelocitiesGetsZerosAndIsGivenBack() async throws {
        armInTheAir()
        try await fly(0.2)
        aircraft.forget()
        aircraft.takesVelocities = false
        try await fly(0.8)
        XCTAssertTrue(pilot.screen.armed)
        XCTAssertGreaterThan(aircraft.sent.count, 10)
        XCTAssertEqual(aircraft.sent.filter { $0 != .zero }, [])
        aircraft.takesVelocities = true
        try await fly(0.2)
        XCTAssertEqual(aircraft.sent.last?.forward, 0.5)
        aircraft.takesVelocities = false
        try await fly(5.5)
        XCTAssertFalse(pilot.screen.armed)
        XCTAssertEqual(pilot.screen.letGo, "The aircraft refused control: it ignores velocities")
    }

    func testControlIsNotAskedForDuringTheTakeOff() async throws {
        aircraft.controlRefusal = "not on the ground"
        arm()
        try await takeOff(1)
        aircraft.state.takingOff = true
        hover()
        aircraft.forget()
        pass(3)
        XCTAssertEqual(aircraft.count("control on"), 0)
        aircraft.controlRefusal = nil
        aircraft.state.takingOff = false
        pass(1)
        XCTAssertEqual(aircraft.count("control on"), 1)
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["ok"] as? Bool, true)
    }

    // MARK: Going home

    func testTheCountdownToGoingHomeIsRefusedAndTheMacHearsOfTheBattery() async throws {
        aircraft.state.homeCountdown = .running
        hover()
        pass(3)
        XCTAssertEqual(aircraft.count("stay"), 0, "the person flies and decides")
        aircraft.state.homeCountdown = .none
        armInTheAir()
        aircraft.state.homeCountdown = .running
        try await fly(2.5)
        XCTAssertEqual(aircraft.count("stay"), 3)
        aircraft.state.homeCountdown = .over
        aircraft.forget()
        try await fly(2)
        XCTAssertEqual(aircraft.count("stay"), 0)
        XCTAssertTrue(pilot.screen.armed)
        try await wait("the state") { self.mac.objects("S").last?["low_battery"] as? Bool == true }

        aircraft.state.goingHome = true
        pass(0.04)
        XCTAssertEqual(pilot.screen.letGo, "The aircraft started to go home by itself")
    }

    // MARK: Pairing

    func testPairingIsForTheGroundOnlyAndBeforeStarting() {
        pass(0.04)
        XCTAssertTrue(pilot.mayPair)
        aircraft.state.flying = true
        XCTAssertFalse(pilot.mayPair)
        aircraft.state.flying = false
        arm()
        XCTAssertFalse(pilot.mayPair)
        aircraft.controlRefusal = "busy"
        pilot.stop()
        XCTAssertFalse(pilot.mayPair, "the aircraft has not confirmed that control has ended")
        aircraft.controlRefusal = nil
        pass(0.4)
        XCTAssertTrue(pilot.mayPair)
    }

    // MARK: Settings

    func testSettingsThatCannotBeReadStayAndTheScreenSaysSo() {
        aircraft.canRead = false
        arm()
        pass(0.2)
        XCTAssertTrue(pilot.screen.armed)
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 1, .lostRemote: 2])
        XCTAssertEqual(pilot.screen.notice?.contains("Could not read smart return to home"), true)
        pilot.stop()
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 1, .lostRemote: 2])
    }

    func testSettingsThatCouldNotBePutBackAreTriedAgain() {
        arm()
        aircraft.canWrite = false
        pilot.stop()
        pass(1)
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 0, .lostRemote: 0])
        XCTAssertEqual(pilot.screen.notice?.contains("Could not put back"), true)
        aircraft.canWrite = true
        pass(6)
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 1, .lostRemote: 2])
        XCTAssertNil(pilot.screen.notice)
    }

    func testSettingsArePutBackAfterTheAppWasKilledInFlight() {
        arm()
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 0, .lostRemote: 0])
        let other = Link(hello: .hello(pretend: false), key: .test)
        pilot = Pilot(aircraft: aircraft, link: other, store: store, clock: { [unowned self] in self.now })
        pass(0.1)
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 1, .lostRemote: 2])
    }

    /// Arms and orders a take-off that must be refused before the motors start.
    private func refusedTakeOff() async throws -> String {
        arm()
        let answer = try await order(1, #""takeoff""#)
        pass(4)
        XCTAssertEqual(answer["ok"] as? Bool, false)
        XCTAssertEqual(aircraft.count("take off"), 0)
        return answer["why"] as? String ?? ""
    }

    func testNoTakeOffWhenTheSettingsCannotBeChanged() async throws {
        aircraft.canWrite = false
        let why = try await refusedTakeOff()
        XCTAssertEqual(why, "Could not change what to do when the remote controller is lost. "
            + "Set signal lost to hover in DJI Fly, close DJI Fly and open this app again")
    }

    func testNoTakeOffWhenTheSettingsCannotBeRead() async throws {
        aircraft.canRead = false
        let why = try await refusedTakeOff()
        XCTAssertTrue(why.contains("Could not read what to do when the remote controller is lost"), why)
        XCTAssertTrue(why.contains("Set signal lost to hover in DJI Fly"), why)
        XCTAssertFalse(why.contains("home"), why)
    }

    /// DJI Fly has no switch for it on a Mini 2, so nobody could help.
    func testSmartReturnHomeAloneDoesNotStopTheTakeOff() async throws {
        aircraft.canWrite = false
        aircraft.settings = [.smartReturnHome: 1, .lostRemote: 0]
        arm()
        try await takeOff(1)
        XCTAssertNil(pilot.screen.offer)
        hover()
        pass(0.6)
        try await fly(0.2)
        let warning = "This drone may start to fly home at a low battery. "
            + "While the app steers, it calls that off and lands below 15 per cent"
        XCTAssertEqual(pilot.screen.notice, "Could not change smart return to home. " + warning)
        XCTAssertEqual(mac.objects("S").last?["notice"] as? String, pilot.screen.notice)

        aircraft.state.homeCountdown = .running
        try await fly(2.5)
        XCTAssertEqual(aircraft.count("stay"), 3)
        aircraft.state.homeCountdown = .over
        aircraft.state.battery = 15
        try await fly(0.4)
        XCTAssertTrue(pilot.screen.armed)
        XCTAssertEqual(aircraft.count("land"), 0)
        aircraft.state.battery = 14
        try await fly(0.4)
        XCTAssertEqual(aircraft.count("land"), 1)
        XCTAssertTrue(pilot.screen.landing)
    }

    func testSmartReturnHomeWithoutAnAnswerNeedsNoConfirmation() async throws {
        aircraft.settings = [.lostRemote: 0]
        arm()
        pass(0.12)
        XCTAssertNil(pilot.screen.offer)
        try await takeOff(1)
        XCTAssertEqual(pilot.screen.notice?.contains("Could not read smart return to home"), true)
        XCTAssertEqual(pilot.screen.notice?.contains("may start to fly home"), true)
    }

    private func hold(_ what: ByHand) {
        pilot.byHandBegan(what)
        pass(1.2)
        pilot.byHandEnded()
    }

    func testSettingsWithoutAnAnswerCanBeConfirmedByHandForOneTakeOff() async throws {
        aircraft.canRead = false
        _ = try await refusedTakeOff()
        pilot.stop()
        pass(0.12)
        XCTAssertEqual(pilot.screen.offer, .signalLost)
        hold(.signalLost)
        XCTAssertNil(pilot.screen.offer)
        arm()
        try await takeOff(2)
        hover()
        pass(0.12)
        try await wait("the notice") {
            (self.mac.objects("S").last?["notice"] as? String)?.contains("Signal lost confirmed by hand") == true
        }
        pilot.stop()
        aircraft.state.flying = false
        aircraft.state.motors = false
        aircraft.state.height = 0
        pass(0.12)
        XCTAssertEqual(pilot.screen.notice?.contains("by hand"), false)
        arm()
        let again = try await order(3, #""takeoff""#)
        XCTAssertEqual(again["ok"] as? Bool, false)
    }

    func testAWrongSettingIsNeverOffered() async throws {
        aircraft.canWrite = false
        _ = try await refusedTakeOff()
        XCTAssertNil(pilot.screen.offer)
        pilot.stop()
        pass(0.12)
        XCTAssertNil(pilot.screen.offer)
    }

    /// One setting is not answered, the other has the wrong value and cannot be changed.
    func testOneWrongSettingIsEnoughForNoOffer() async throws {
        aircraft.canWrite = false
        aircraft.settings[.smartReturnHome] = nil
        _ = try await refusedTakeOff()
        XCTAssertNil(pilot.screen.offer)
    }

    func testTheRestartCanBeConfirmedByHand() {
        aircraft.state.problem = Restart.advice
        pass(0.12)
        XCTAssertEqual(pilot.screen.offer, .restart)
        XCTAssertEqual(pilot.screen.missing, [Restart.advice])
        hold(.restart)
        XCTAssertEqual(aircraft.count("restart done"), 1)
        XCTAssertNil(pilot.screen.offer)
        XCTAssertEqual(pilot.screen.missing, [])
    }

    func testOneSettingAloneRefusesTheTakeOffToo() async throws {
        aircraft.canWrite = false
        aircraft.settings[.smartReturnHome] = 0
        let why = try await refusedTakeOff()
        XCTAssertFalse(why.contains("smart return to home"), why)
        XCTAssertTrue(why.contains("Set signal lost to hover in DJI Fly"), why)
    }

    func testASettingThatIsAlreadyAsWantedNeedsNoWriting() async throws {
        aircraft.canWrite = false
        aircraft.settings = [.smartReturnHome: 0, .lostRemote: 0]
        arm()
        try await takeOff(1)
        XCTAssertNil(pilot.screen.notice)
    }

    /// The person follows the advice of the refusal and changes the settings in DJI Fly.
    func testAfterARefusalTheSettingsMadeInDJIFlyCount() async throws {
        aircraft.canWrite = false
        _ = try await refusedTakeOff()
        pilot.stop()
        pass(1)
        aircraft.settings = [.smartReturnHome: 0, .lostRemote: 0]
        arm()
        try await takeOff(2)
        aircraft.canWrite = true
        pilot.stop()
        pass(6)
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 0, .lostRemote: 0], "nothing was changed by the app")
    }

    func testAWriteThatWorkedInSpiteOfAnErrorCounts() async throws {
        aircraft.canWrite = false
        aircraft.settingsAnswerLater = true
        arm()
        aircraft.answerSettings()
        aircraft.answerSettings()
        aircraft.settings = [.smartReturnHome: 0, .lostRemote: 0]
        aircraft.answerSettings()
        try await takeOff(1)
        aircraft.settingsAnswerLater = false
        aircraft.canWrite = true
        pilot.stop()
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 1, .lostRemote: 2])
    }

    func testTheTakeOffWaitsForTheSettingsAndThenCounts() async throws {
        aircraft.settingsAnswerLater = true
        arm()
        try await deliver(1, #""takeoff""#)
        pass(5)
        XCTAssertNil(pilot.screen.countdown)
        XCTAssertNil(mac.answer(1))
        aircraft.answerSettings()
        aircraft.answerSettings()
        pass(0.12)
        XCTAssertEqual(pilot.screen.countdown, 3)
        XCTAssertEqual(aircraft.count("take off"), 0)
        pass(3)
        XCTAssertEqual(aircraft.count("take off"), 1)
    }

    func testTheTakeOffDoesNotWaitForTheSettingsForEver() async throws {
        aircraft.settingsAnswerLater = true
        arm()
        try await deliver(1, #""takeoff""#)
        pass(6.9)
        XCTAssertNil(mac.answer(1))
        pass(0.2)
        try await wait("the answer") { self.mac.answer(1) != nil }
        let why = mac.answer(1)?["why"] as? String ?? ""
        XCTAssertTrue(why.contains("No answer yet about what to do when the remote controller is lost"), why)
        XCTAssertFalse(pilot.screen.armed)
        pass(5)
        XCTAssertEqual(aircraft.count("take off"), 0)
    }

    /// One rehearsal shows whether a Mini 2 takes the two settings.
    func testARehearsalTakesOffAllTheSameAndTheNoticeStays() async throws {
        aircraft.state.rehearsal = true
        aircraft.canWrite = false
        arm()
        try await takeOff(1)
        hover()
        pass(1)
        pilot.stop()
        aircraft.state.flying = false
        aircraft.state.motors = false
        aircraft.canWrite = true
        pass(6)
        XCTAssertEqual(pilot.screen.notice?.contains("Could not change smart return to home"), true)
        try await wait("the notice") {
            (self.mac.objects("S").last?["notice"] as? String)?.contains("Could not change smart") == true
        }
    }

    // MARK: Orders

    /// Orders the take-off and lets the countdown pass.
    private func takeOff(_ id: Int) async throws {
        try await deliver(id, #""takeoff""#)
        pass(3.04)
        XCTAssertEqual(aircraft.count("take off"), 1)
    }

    func testTheCountdownIsShownAndHeardBeforeTheMotorsStart() async throws {
        var beeps = 0
        pilot.beep = { beeps += 1 }
        arm()
        try await deliver(1, #""takeoff""#)
        var shown: [Int?] = []
        for _ in 0..<3 {
            pass(0.96)
            shown.append(pilot.screen.countdown)
        }
        XCTAssertEqual(shown, [3, 2, 1])
        XCTAssertEqual(beeps, 3)
        XCTAssertEqual(aircraft.count("take off"), 0)
        pass(0.2)
        XCTAssertEqual(aircraft.count("take off"), 1)
        XCTAssertNil(pilot.screen.countdown)
        XCTAssertEqual(beeps, 3)
    }

    func testTheMacEndsTheCountdownAndTheMotorsStayOff() async throws {
        arm()
        try await deliver(1, #""takeoff""#)
        pass(2)
        let released = try await order(2, #""release""#)
        XCTAssertEqual(released["ok"] as? Bool, true)
        XCTAssertEqual(mac.answer(1)?["why"] as? String, "Let go: The Mac let go")
        pass(5)
        XCTAssertEqual(aircraft.count("take off"), 0)
        XCTAssertEqual(aircraft.count("cancel take-off"), 0)
    }

    func testAnotherConnectionCannotUseAnOldArming() async throws {
        arm()
        mac.hangUp()
        try await wait("the loss") { !self.link.isConnected }
        pass(0.1)
        XCTAssertFalse(pilot.screen.armed)
        try await wait("the second connection", for: 10) { self.link.isConnected }
        let answer = try await order(1, #""takeoff""#)
        XCTAssertEqual(answer["ok"] as? Bool, false)
        XCTAssertEqual(aircraft.count("take off"), 0)
    }

    func testATakeOffThatHappensAfterAnErrorGetsNoVelocities() async throws {
        aircraft.answersLater = true
        arm()
        aircraft.controlAnswers.last?(nil)
        try await takeOff(1)
        aircraft.takeoffAnswers[0]("timeout")
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["ok"] as? Bool, false)
        hover()
        aircraft.state.takingOff = true
        aircraft.state.height = 0.3
        aircraft.forget()
        try await fly(0.4)
        XCTAssertEqual(aircraft.sent, [])
    }

    func testTheAnswerToAnOldTakeOffDoesNotCount() async throws {
        aircraft.answersLater = true
        arm()
        aircraft.controlAnswers.last?(nil)
        try await takeOff(1)
        aircraft.takeoffAnswers[0]("timeout")
        try await deliver(2, #""takeoff""#)
        pass(3.04)
        XCTAssertEqual(aircraft.takeoffAnswers.count, 2)
        aircraft.takeoffAnswers[0]("late")
        try await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertNil(mac.answer(2))
        aircraft.takeoffAnswers[1]("no")
        try await wait("the answer") { self.mac.answer(2) != nil }
        XCTAssertEqual(mac.answer(2)?["why"] as? String, "The aircraft refused to take off: no")
    }

    func testCallingOffIsRepeatedUntilItWorksButNotForEver() async throws {
        for (word, works) in [("cancel take-off", true), ("cancel landing", false)] {
            try await tearDown()
            try await setUp()
            if word == "cancel landing" {
                armInTheAir()
                try await deliver(1, #""land""#)
                aircraft.state.landing = true
            } else {
                arm()
                try await takeOff(1)
                aircraft.state.takingOff = true
            }
            pass(0.2)
            pilot.stop()
            pass(1.2)
            XCTAssertEqual(aircraft.count(word), 3)
            if works { aircraft.state.takingOff = false }
            pass(10)
            XCTAssertEqual(aircraft.count(word), works ? 3 : 6)
        }
    }

    func testARefusedLandingIsAskedForAgainWithoutTheMacsVelocities() async throws {
        armInTheAir()
        aircraft.landingRefusal = "busy"
        try await deliver(1, #""land""#)
        aircraft.forget()
        try await fly(1.5)
        XCTAssertGreaterThanOrEqual(aircraft.count("land"), 2)
        XCTAssertEqual(aircraft.count("control on"), 0)
        XCTAssertEqual(aircraft.sent.filter { $0 != .zero }, [])
        XCTAssertNil(mac.answer(1))
        XCTAssertEqual(pilot.screen.notice?.contains("refuses to land: busy"), true)
        aircraft.landingRefusal = nil
        pass(1.1)
        aircraft.state.landing = true
        pass(0.1)
        aircraft.forget()
        pass(10)
        XCTAssertEqual(aircraft.count("land"), 0)
        XCTAssertNil(pilot.screen.notice)
    }

    func testALandingThatNeverEndsLetsGoAndAnswers() async throws {
        armInTheAir()
        aircraft.landingRefusal = "busy"
        try await deliver(1, #""land""#)
        pass(59.9)
        XCTAssertNil(mac.answer(1))
        pass(0.3)
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(
            mac.answer(1)?["why"] as? String,
            "Let go: The landing did not end in 60 seconds. The aircraft refused to land: busy")
        XCTAssertFalse(pilot.screen.armed)
        aircraft.forget()
        pass(10)
        XCTAssertEqual(aircraft.count("land"), 0)
    }

    func testTheAnswerToAnOldLandingDoesNotCount() async throws {
        armInTheAir()
        aircraft.answersLater = true
        try await deliver(1, #""land""#)
        pass(7)
        XCTAssertGreaterThanOrEqual(aircraft.landingAnswers.count, 2)
        aircraft.landingAnswers[0]("late")
        pass(0.2)
        XCTAssertEqual(pilot.screen.notice?.contains("late") ?? false, false)
    }

    func testTakeOffIsRefusedUnlessArmed() async throws {
        pass(0.04)
        let answer = try await order(1, #""takeoff""#)
        XCTAssertEqual(answer["ok"] as? Bool, false)
        XCTAssertEqual(aircraft.count("take off"), 0)
    }

    func testTakeOffAnswersWhenTheAircraftHovers() async throws {
        arm()
        aircraft.forget()
        try await takeOff(1)
        try await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertNil(mac.answer(1))
        XCTAssertEqual(aircraft.calls, ["take off"])
        hover()
        let answer = try await order(2, #""loop""#)
        XCTAssertEqual(answer["why"] as? String, "Busy with the order before this one")
        pass(0.6)
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["ok"] as? Bool, true)
    }

    func testARefusedTakeOffIsAnswered() async throws {
        arm()
        aircraft.takeoffRefusal = "no fly zone"
        let answer = try await order(1, #""takeoff""#)
        XCTAssertEqual(answer["why"] as? String, "The aircraft refused to take off: no fly zone")
    }

    func testAMacLostInTheTakeOffDoesNotCancelIt() async throws {
        arm()
        try await takeOff(1)
        hover()
        aircraft.state.takingOff = true
        aircraft.state.height = 0.3
        pass(0.2)
        mac.hangUp()
        try await wait("the loss") { !self.link.isConnected }
        pass(3)
        XCTAssertTrue(pilot.screen.armed)
        aircraft.state.takingOff = false
        aircraft.state.height = 1.2
        pass(1)
        XCTAssertEqual(pilot.screen.letGo, "The connection to the Mac was lost")
        XCTAssertEqual(aircraft.count("cancel take-off"), 0)
        XCTAssertEqual(aircraft.sent.filter { $0 != .zero }, [])
    }

    func testALandOrderOnTheGroundDisarms() async throws {
        arm()
        let landed = try await order(1, #""land""#)
        XCTAssertEqual(landed["ok"] as? Bool, true)
        pass(0.12)
        XCTAssertFalse(pilot.screen.armed)
        let answer = try await order(2, #""takeoff""#)
        XCTAssertEqual(answer["ok"] as? Bool, false)
        pass(4)
        XCTAssertEqual(aircraft.count("take off"), 0)
    }

    /// What the Mac hears about a landing in the next state.
    private func landing() async throws -> Bool? {
        let before = mac.objects("S").count
        pass(0.12)
        try await wait("a state") { self.mac.objects("S").count > before }
        return mac.objects("S").last?["landing"] as? Bool
    }

    func testTheMacHearsOfALandingThatItDidNotOrder() async throws {
        armInTheAir()
        try await fly(0.2)
        var heard = try await landing()
        XCTAssertEqual(heard, false)
        aircraft.state.battery = 14
        heard = try await landing()
        XCTAssertEqual(heard, true, "before the aircraft itself says that it lands")
        aircraft.state.landing = true
        heard = try await landing()
        XCTAssertEqual(heard, true)
        aircraft.state.sticks = [0, 200, 0, 0]
        aircraft.state.landing = false
        heard = try await landing()
        XCTAssertEqual(heard, false, "a stick cancels it")
        aircraft.state.landing = true
        heard = try await landing()
        XCTAssertEqual(heard, true, "the aircraft lands by itself")
        aircraft.state.flying = false
        aircraft.state.motors = false
        heard = try await landing()
        XCTAssertEqual(heard, false, "it is down")
    }

    func testLandingEndsControlFirstConfirmsAndAnswersWhenTheMotorsStop() async throws {
        hover()
        arm()
        pass(0.1)
        aircraft.forget()
        try await deliver(1, #""land""#)
        pass(0.04)
        XCTAssertEqual(aircraft.calls, ["send", "control off", "land"])
        aircraft.state.landing = true
        aircraft.state.asksToConfirmLanding = true
        pass(0.5)
        XCTAssertEqual(aircraft.calls.filter { $0 == "confirm landing" }.count, 1)
        aircraft.state.flying = false
        pass(0.2)
        try await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertNil(mac.answer(1))
        aircraft.state.motors = false
        pass(0.1)
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["ok"] as? Bool, true)
        XCTAssertEqual(aircraft.settings, [.smartReturnHome: 1, .lostRemote: 2])
        XCTAssertFalse(pilot.screen.armed)
    }

    func testStopDuringLandingCancelsItAndAnswers() async throws {
        hover()
        arm()
        try await deliver(1, #""land""#)
        aircraft.state.landing = true
        pass(0.2)
        pilot.stop()
        XCTAssertEqual(aircraft.calls.last, "cancel landing")
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["why"] as? String, "Let go: You pressed STOP")
    }

    func testLandAndReleaseGoThroughDuringAnotherOrder() async throws {
        hover()
        arm()
        aircraft.photo = {
            try await Task.sleep(nanoseconds: 2_000_000_000)
            return "LATE.JPG"
        }
        try await deliver(1, #""photo""#)
        try await deliver(2, #""land""#)
        XCTAssertTrue(aircraft.calls.contains("control off"))
        let released = try await order(3, #""release""#)
        XCTAssertEqual(released["ok"] as? Bool, true)
        XCTAssertTrue(aircraft.calls.contains("cancel landing"))
        try await wait("the photo") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["name"] as? String, "LATE.JPG")
    }

    func testFetchOnlyOnTheGround() async throws {
        aircraft.files = ["A.JPG": Data([1, 2, 3])]
        hover()
        let refused = try await order(1, #""fetch", "names": ["A.JPG"]"#)
        XCTAssertEqual(refused["ok"] as? Bool, false)
        aircraft.state.flying = false
        aircraft.state.motors = false
        let answer = try await order(2, #""fetch", "names": ["A.JPG", "B.JPG"]"#)
        XCTAssertEqual(answer["missing"] as? [String], ["B.JPG"])
        let kinds = mac.received.map(\.kind)
        let file = try XCTUnwrap(kinds.firstIndex(of: UInt8(ascii: "F")))
        XCTAssertEqual(mac.received[file].body, Data([0, 5]) + Data("A.JPG".utf8) + Data([1, 2, 3]))
        XCTAssertLessThan(file, try XCTUnwrap(kinds.lastIndex(of: UInt8(ascii: "A"))))
    }

    /// Reading a card with hundreds of files takes a while.
    func testALongFetchIsNotCutOffAndStatesKeepFlowing() async throws {
        aircraft.files = ["A.JPG": Data([1])]
        var isRead = false
        aircraft.readingTheCard = { while !isRead { try? await Task.sleep(nanoseconds: 1_000_000) } }
        try await deliver(1, #""fetch", "names": ["A.JPG"]"#)
        let before = mac.received.filter { $0.kind == UInt8(ascii: "S") }.count
        for _ in 0..<60 {
            pass(5)
            try await Task.sleep(nanoseconds: 2_000_000)
        }
        XCTAssertNil(mac.answer(1))
        XCTAssertTrue(link.isConnected)
        XCTAssertGreaterThan(mac.received.filter { $0.kind == UInt8(ascii: "S") }.count, before + 50)
        isRead = true
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["ok"] as? Bool, true)
    }

    func testAPhotoWithoutANameIsStillAPhoto() async throws {
        aircraft.photo = { nil }
        let answer = try await order(1, #""photo""#)
        XCTAssertEqual(answer["ok"] as? Bool, true)
        XCTAssertTrue(answer["name"] is NSNull)
    }

    func testACardThatCannotBeReadIsRefusedWithTheNamesThatAreMissing() async throws {
        aircraft.files = ["A.JPG": Data([1])]
        aircraft.cardRefusal = "No true list"
        let answer = try await order(1, #""fetch", "names": ["A.JPG", "B.JPG"]"#)
        XCTAssertEqual(answer["ok"] as? Bool, false)
        XCTAssertEqual(answer["why"] as? String, "No true list")
        XCTAssertEqual(answer["missing"] as? [String], ["B.JPG"])
    }

    func testAFetchEndsAtOnceWhenTheAircraftGoes() async throws {
        aircraft.files = ["A.JPG": Data([1])]
        var isTidy = false
        // Like the SDK, this does not care that it was cancelled.
        var readers = 0
        aircraft.readingTheCard = {
            readers += 1
            while !isTidy { try? await Task.sleep(nanoseconds: 1_000_000); await Task.yield() }
        }
        try await deliver(1, #""fetch", "names": ["A.JPG"]"#)
        XCTAssertNil(mac.answer(1))
        aircraft.state.connected = false
        pass(0.04)
        try await wait("the answer") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["why"] as? String, "The aircraft was disconnected")
        XCTAssertEqual(mac.answer(1)?["missing"] as? [String], ["A.JPG"])

        // The next one waits until the first has left the card, and the first sends nothing any more.
        aircraft.state.connected = true
        try await deliver(2, #""fetch", "names": ["A.JPG"]"#)
        XCTAssertNil(mac.answer(2))
        XCTAssertEqual(readers, 1)
        XCTAssertFalse(mac.received.contains { $0.kind == UInt8(ascii: "F") })
        isTidy = true
        try await wait("the second answer") { self.mac.answer(2) != nil }
        XCTAssertEqual(mac.answer(2)?["ok"] as? Bool, true)
        XCTAssertEqual(mac.received.filter { $0.kind == UInt8(ascii: "F") }.count, 1)
    }

    func testAFetchEndsWhenTheMacGoes() async throws {
        aircraft.files = ["A.JPG": Data([1])]
        var wasCancelled = false
        aircraft.readingTheCard = {
            do { try await Task.sleep(nanoseconds: 20_000_000_000) } catch { wasCancelled = true }
        }
        try await deliver(1, #""fetch", "names": ["A.JPG"]"#)
        mac.hangUp()
        try await wait("the end of the fetch") { wasCancelled }
    }

    func testTheCameraMayBePreparedBeforeArmingAndAgainAfter() async throws {
        aircraft.choice = owners
        let first = try await order(1, #""prepare""#)
        XCTAssertEqual(first["ok"] as? Bool, true)
        XCTAssertFalse(pilot.screen.armed)
        arm()
        let second = try await order(2, #""prepare""#)
        XCTAssertEqual(second["ok"] as? Bool, true)
        XCTAssertTrue(pilot.screen.armed)
        hover()
        pass(0.2)
        touchDown()
        pilot.stop()
        try await settle(0.2)
        XCTAssertEqual(aircraft.choice, owners, "not what the first prepare had left")
    }

    func testWhatTheCameraDoesNotSayIsANotice() {
        aircraft.state.cameraNotice = Zoom.unread
        pass(0.2)
        XCTAssertEqual(pilot.screen.notice, Zoom.unread)
    }

    // MARK: The owner's camera

    private let owners = CameraChoice(format: 2, ratio: 1)

    private func settle(_ seconds: TimeInterval) async throws {
        pass(seconds)
        try await Task.sleep(nanoseconds: 30_000_000)
        // Long enough for the next screen.
        pass(0.2)
    }

    private func flyWithTheCameraPrepared() async throws {
        arm()
        _ = try await order(1, #""prepare""#)
        XCTAssertEqual(aircraft.choice, FakeAircraft.forFlight)
        aircraft.state.motors = true
        aircraft.state.flying = true
        pass(1)
    }

    private func touchDown() {
        aircraft.state.flying = false
        aircraft.state.motors = false
    }

    func testTheCameraIsPutBackAfterTheFetch() async throws {
        aircraft.files = ["A.JPG": Data([1])]
        try await flyWithTheCameraPrepared()
        touchDown()
        pilot.stop()
        _ = try await order(2, #""fetch", "names": ["A.JPG"]"#)
        try await settle(0.1)
        XCTAssertEqual(aircraft.choice, owners)
        XCTAssertNil(pilot.screen.notice)
        try await settle(200)
        XCTAssertEqual(aircraft.restores, 1)
    }

    func testTheCameraIsNeverPutBackInTheAirButOnTheGroundAfterLettingGo() async throws {
        try await flyWithTheCameraPrepared()
        pilot.stop()
        try await settle(200)
        XCTAssertEqual(aircraft.restores, 0)
        aircraft.state.flying = false
        try await settle(5)
        XCTAssertEqual(aircraft.restores, 0, "the motors are still on")
        aircraft.state.motors = false
        try await settle(0.1)
        XCTAssertEqual(aircraft.choice, owners)
    }

    func testPuttingBackStopsWhenThePersonStartsAgain() async throws {
        try await flyWithTheCameraPrepared()
        pilot.stop()
        var goOn = false
        aircraft.restoring = { while !goOn { try? await Task.sleep(nanoseconds: 1_000_000) } }
        touchDown()
        try await settle(0.1)
        XCTAssertEqual(aircraft.restores, 1)
        arm()
        goOn = true
        try await settle(0.1)
        XCTAssertTrue(pilot.screen.armed)
        XCTAssertEqual(aircraft.choice, FakeAircraft.forFlight)
        XCTAssertNil(pilot.screen.notice)
        // The camera is prepared again, but what the owner had is what it was before the first time.
        _ = try await order(2, #""prepare""#)
        pilot.stop()
        try await settle(0.1)
        XCTAssertEqual(aircraft.choice, owners)
    }

    func testACameraThatIsPreparedAndWaitsStaysPrepared() async throws {
        _ = try await order(1, #""prepare""#)
        try await settle(300)
        XCTAssertEqual(aircraft.restores, 0)
        link.stop()
        try await settle(11)
        XCTAssertEqual(aircraft.choice, owners, "the Mac has gone for good")
    }

    func testACameraThatDoesNotTakeItBackIsReportedAndTriedAgain() async throws {
        try await flyWithTheCameraPrepared()
        aircraft.cameraRefusal = "busy"
        pilot.stop()
        touchDown()
        try await settle(0.1)
        XCTAssertTrue(pilot.screen.notice?.contains("busy") ?? false)
        aircraft.cameraRefusal = nil
        try await settle(11)
        XCTAssertEqual(aircraft.choice, owners)
        XCTAssertNil(pilot.screen.notice)
    }

    func testACameraThatDoesNotSayHowItIsSetIsReported() async throws {
        aircraft.canRead = false
        _ = try await order(1, #""prepare""#)
        pass(0.2)
        XCTAssertTrue(pilot.screen.notice?.contains("file format") ?? false)
    }

    func testTheCameraIsPutBackAfterTheAppWasKilled() async throws {
        try await flyWithTheCameraPrepared()
        link.stop()
        touchDown()
        let other = Link(hello: .hello(pretend: false), key: .test)
        pilot = Pilot(aircraft: aircraft, link: other, store: store, clock: { [unowned self] in self.now })
        try await settle(11)
        XCTAssertEqual(aircraft.choice, owners)
    }

    func testRehearsalNeedsThePersonToConfirm() async throws {
        pass(0.04)
        aircraft.forget()
        try await deliver(1, #""rehearse", "on": true"#)
        XCTAssertTrue(pilot.asksAboutPropellers)
        pilot.propellersAreOff(false)
        try await wait("the refusal") { self.mac.answer(1) != nil }
        XCTAssertEqual(mac.answer(1)?["ok"] as? Bool, false)
        XCTAssertEqual(aircraft.calls, [])

        try await deliver(2, #""rehearse", "on": true"#)
        pilot.propellersAreOff(true)
        try await wait("the answer") { self.mac.answer(2) != nil }
        XCTAssertEqual(mac.answer(2)?["ok"] as? Bool, true)
        XCTAssertEqual(aircraft.calls, ["rehearse"])
    }

    func testRehearsalIsRefusedWithTheMotorsOn() async throws {
        aircraft.state.motors = true
        pass(0.04)
        let answer = try await order(1, #""rehearse", "on": true"#)
        XCTAssertEqual(answer["ok"] as? Bool, false)
        XCTAssertFalse(pilot.asksAboutPropellers)
    }

    func testTheStateGoesOutTenTimesASecond() async throws {
        let before = mac.objects("S").count
        for _ in 0..<50 {
            pass(0.04)
            try await Task.sleep(nanoseconds: 2_000_000)
        }
        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(Double(mac.objects("S").count - before), 20, accuracy: 2)
    }
}
