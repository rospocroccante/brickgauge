import XCTest
@testable import Brickgauge

/// Every rule with times written out. The clock starts at 100 so that a forgotten zero shows.
final class GuardTests: XCTestCase {
    private var subject = Guard()
    private var state = AircraftState()
    /// Whether the aircraft confirms virtual stick mode.
    private var givesControl = true
    private var settings = FlightSetting.Readiness.ready
    /// Whether the settings failed only because the aircraft did not answer.
    private var unanswered = false

    override func setUp() {
        subject = Guard()
        state = AircraftState()
        state.connected = true
        state.battery = 80
        state.photosLeft = 100
        state.sticks = [0, 0, 0, 0]
        state.modeSwitch = 1
        state.gps = 4
        givesControl = true
        settings = .ready
        unanswered = false
    }

    // MARK: Helpers

    /// The aircraft speaks at `now`, then the app asks what to do.
    @discardableResult
    private func tick(_ now: Double, speaks: Bool = true) -> Guard.Action {
        if speaks { state.heard = now }
        return step(now)
    }

    /// Like `tick`, with the remote controller and the battery silent when the test says so.
    private func step(_ now: Double, sticks: Bool = true, battery: Bool = true) -> Guard.Action {
        if !sticks || !battery { state.heard = now }
        if sticks { state.sticksHeard = now }
        if battery { state.batteryHeard = now }
        subject.control(
            isOn: subject.armed && givesControl, isOff: !subject.armed, refusal: givesControl ? nil : "busy")
        subject.settings(settings, unanswered: unanswered)
        subject.update(state)
        return subject.tick(at: now)
    }

    private func arm(at now: Double = 100) {
        subject.macConnected(true, at: now - 2)
        tick(now - 1)
        subject.holdBegan(at: now - 1)
        XCTAssertEqual(tick(now), .takeControl)
        XCTAssertTrue(subject.armed)
    }

    /// Take-off ordered at 100, motors at 103, off the ground.
    private func startTakeOff() {
        arm()
        XCTAssertNil(subject.takeOff(at: 100))
        for now in [101.0, 102, 102.96] { XCTAssertEqual(tick(now), .nothing) }
        XCTAssertEqual(tick(103), .takeOff)
        state.motors = true
        state.takingOff = true
    }

    /// Hovering since 106, the take-off done.
    private func hoverAfterTakeOff() {
        startTakeOff()
        state.flying = true
        state.velocity = [0, 0, 0.5]
        XCTAssertEqual(tick(105), .nothing)
        state.takingOff = false
        state.velocity = [0, 0, 0]
        state.height = 1.2
        XCTAssertEqual(tick(106), .nothing)
    }

    /// Armed and hovering at 3 m, with a velocity asked at `now`.
    private func fly(at now: Double = 100) {
        state.flying = true
        state.motors = true
        state.height = 3
        arm(at: now)
        subject.ask(Velocity(forward: 0.2), at: now)
    }

    private func sent(_ velocity: Velocity, height: Double = 3, line: UInt = #line) -> SafeVelocity {
        state.height = height
        subject.ask(velocity, at: 100.1)
        guard case let .send(safe) = tick(100.1) else {
            XCTFail("nothing was sent", line: line)
            return .zero
        }
        return safe
    }

    private func assertLetGo(
        _ action: Guard.Action, _ reason: String, stopping: Guard.Manoeuvre = .none, line: UInt = #line
    ) {
        XCTAssertEqual(action, .letGo(stopping: stopping), line: line)
        XCTAssertFalse(subject.armed, line: line)
        XCTAssertEqual(subject.letGoReason, reason, line: line)
    }

    // MARK: 1. Arming

    func testHoldingForOneSecondArms() {
        subject.macConnected(true, at: 99)
        tick(100)
        subject.holdBegan(at: 100)
        XCTAssertEqual(tick(100.98), .nothing)
        XCTAssertFalse(subject.armed)
        XCTAssertEqual(tick(101), .takeControl)
        XCTAssertTrue(subject.armed)
    }

    func testLettingTheButtonGoEarlyDoesNotArm() {
        subject.macConnected(true, at: 99)
        subject.holdBegan(at: 100)
        tick(100.9)
        subject.holdEnded()
        XCTAssertEqual(tick(101.5), .nothing)
        XCTAssertFalse(subject.armed)
    }

    func testArmingNeedsEverything() {
        let cases: [(String, (inout AircraftState) -> Void)] = [
            ("The aircraft is not connected", { $0.connected = false }),
            ("The remote controller has not reported its sticks", { $0.sticks = nil }),
            ("Centre the sticks", { $0.sticks = [0, 51, 0, 0] }),
            ("Centre the sticks", { $0.sticks = [0, 0, 0, -51] }),
            ("The battery has not reported", { $0.battery = nil }),
            ("The battery is below 30 %", { $0.battery = 29 }),
            ("The camera has not reported its card", { $0.photosLeft = nil }),
            ("There is no card in the aircraft", { $0.photosLeft = -1 }),
            ("The card is full", { $0.photosLeft = 0 }),
            ("The aircraft is going home", { $0.goingHome = true }),
            ("The aircraft is landing", { $0.landing = true }),
            ("Restart the aircraft", { $0.problem = "Restart the aircraft" }),
        ]
        for (reason, spoil) in cases {
            setUp()
            spoil(&state)
            subject.macConnected(true, at: 99)
            tick(100)
            XCTAssertEqual(subject.missing(at: 100), [reason])
            subject.holdBegan(at: 100)
            XCTAssertEqual(tick(101), .nothing, reason)
            XCTAssertFalse(subject.armed, reason)
        }
    }

    func testArmingNeedsTheMac() {
        tick(100)
        XCTAssertEqual(subject.missing(at: 100), ["The Mac is not connected"])
        subject.macConnected(true, at: 100)
        XCTAssertEqual(subject.missing(at: 100), [])
        subject.macConnected(false, at: 100)
        XCTAssertEqual(subject.missing(at: 100), ["The Mac is not connected"])
    }

    func testArmingNeedsAFreshState() {
        subject.macConnected(true, at: 99)
        tick(100)
        XCTAssertEqual(subject.missing(at: 101), [])
        XCTAssertEqual(subject.missing(at: 101.1), ["The aircraft is not connected"])
    }

    func testThirtyPercentAndFiftyOnTheSticksAreEnough() {
        state.battery = 30
        state.sticks = [50, -50, 50, -50]
        state.photosLeft = 1
        arm()
    }

    func testOnlyThePretendAircraftArmsItself() {
        for pretend in [true, false] {
            setUp()
            subject = Guard(pretend: pretend, armsItself: true)
            XCTAssertEqual(tick(100), .nothing)
            subject.macConnected(true, at: 100)
            XCTAssertEqual(tick(100.04), pretend ? .takeControl : .nothing)
            XCTAssertEqual(subject.armed, pretend)
        }
    }

    func testArmingItselfHappensOncePerConnectionAndOnTheGround() {
        subject = Guard(pretend: true, armsItself: true)
        subject.macConnected(true, at: 100)
        XCTAssertEqual(tick(100), .takeControl)
        subject.stop()
        assertLetGo(tick(100.1), "You pressed STOP")
        XCTAssertEqual(tick(100.2), .nothing)
        state.flying = true
        subject.macConnected(false, at: 101)
        subject.macConnected(true, at: 102)
        XCTAssertEqual(tick(102), .nothing)
        XCTAssertEqual(subject.letGoReason, "You pressed STOP")
        state.flying = false
        XCTAssertEqual(tick(103), .takeControl)
    }

    func testNothingIsSentWithoutArming() {
        state.flying = true
        state.motors = true
        state.height = 3
        subject.macConnected(true, at: 99)
        subject.ask(Velocity(forward: 0.2), at: 100)
        XCTAssertEqual(tick(100), .nothing)
        subject.release()
        XCTAssertEqual(tick(100), .nothing)
        XCTAssertNil(subject.letGoReason)
    }

    // MARK: 2. Sticks, switch, and what DJI does by itself

    func testAStickLetsGo() {
        for axis in 0..<4 {
            for push in [51, -51] {
                setUp()
                fly()
                state.sticks?[axis] = push > 0 ? 50 : -50
                XCTAssertEqual(tick(100.04), .send(sentForward(0.2)))
                state.sticks?[axis] = push
                assertLetGo(tick(100.08), "You moved a stick")
                XCTAssertEqual(tick(100.12), .nothing)
            }
        }
    }

    func testAShortPushBetweenTwoTicksStillLetsGo() {
        fly()
        state.sticks = [300, 0, 0, 0]
        subject.update(state)
        state.sticks = [0, 0, 0, 0]
        subject.update(state)
        assertLetGo(subject.tick(at: 100.04), "You moved a stick")
    }

    func testTheFlightModeSwitchLetsGo() {
        fly()
        state.modeSwitch = 2
        assertLetGo(tick(100.04), "You turned the flight mode switch")
    }

    func testGoingHomeLetsGo() {
        fly()
        state.goingHome = true
        assertLetGo(tick(100.04), "The aircraft started to go home by itself")
    }

    func testLandingByItselfLetsGo() {
        fly()
        state.landing = true
        assertLetGo(tick(100.04), "The aircraft started to land by itself")
    }

    func testAStickDuringOurLandingStopsTheLanding() {
        fly()
        XCTAssertNil(subject.land(at: 100.04))
        state.landing = true
        XCTAssertEqual(tick(100.08), .nothing)
        state.sticks = [0, 0, 200, 0]
        assertLetGo(tick(100.12), "You moved a stick", stopping: .landing)
    }

    func testTheEndOfTheRehearsalLetsGo() {
        state.rehearsal = true
        arm()
        state.rehearsal = false
        assertLetGo(tick(100.04), "The rehearsal has ended")
    }

    // MARK: 3. STOP

    func testStopLetsGo() {
        fly()
        subject.stop()
        assertLetGo(tick(100.04), "You pressed STOP")
    }

    func testStopDuringTakeOffStopsTheTakeOff() {
        startTakeOff()
        subject.stop()
        assertLetGo(tick(103.04), "You pressed STOP", stopping: .takeoff)
    }

    func testStopWorksWithoutArming() {
        subject.stop()
        assertLetGo(tick(100), "You pressed STOP")
    }

    func testReleaseLetsGoAndArmingAgainForgetsTheReason() {
        fly()
        subject.release()
        assertLetGo(tick(100.04), "The Mac let go")
        subject.holdBegan(at: 101)
        XCTAssertEqual(tick(102), .takeControl)
        XCTAssertNil(subject.letGoReason)
    }

    // MARK: 4. Silence of the Mac

    func testOldVelocitiesCountAsZero() {
        fly()
        XCTAssertEqual(tick(100.3), .send(sentForward(0.2)))
        XCTAssertEqual(tick(100.31), .send(.zero))
        XCTAssertEqual(tick(103), .send(.zero))
        assertLetGo(tick(103.01), "No velocities from the Mac for 3 seconds")
    }

    func testSilenceCountsFromArmingWhenNoVelocityEverCame() {
        state.flying = true
        state.motors = true
        arm()
        XCTAssertEqual(tick(103), .send(.zero))
        assertLetGo(tick(103.01), "No velocities from the Mac for 3 seconds")
    }

    func testVelocitiesFromBeforeArmingAreForgotten() {
        state.flying = true
        state.motors = true
        state.height = 3
        subject.ask(Velocity(forward: 0.5), at: 99.99)
        arm()
        XCTAssertEqual(tick(100.04), .send(.zero))
    }

    func testLosingTheMacLetsGoAfterOneSecond() {
        fly()
        subject.macConnected(false, at: 100.1)
        subject.macConnected(false, at: 101)
        XCTAssertEqual(tick(101.1), .send(.zero))
        assertLetGo(tick(101.11), "The connection to the Mac was lost")
    }

    func testAShortLossOfTheMacIsForgiven() {
        fly()
        subject.macConnected(false, at: 100.1)
        subject.macConnected(true, at: 100.9)
        subject.ask(Velocity(forward: 0.2), at: 101.2)
        XCTAssertEqual(tick(101.2), .send(sentForward(0.2)))
    }

    func testOnTheGroundWaitingEndsAfterSixtySeconds() {
        arm()
        XCTAssertEqual(tick(160), .nothing)
        XCTAssertTrue(subject.armed)
        assertLetGo(tick(160.1), "No take-off for 60 seconds")
    }

    func testOnTheGroundLosingTheMacDisarmsAtOnce() {
        arm()
        subject.macConnected(false, at: 101)
        subject.macConnected(true, at: 101.01)
        assertLetGo(tick(101.04), "The connection to the Mac was lost")
        XCTAssertNotNil(subject.takeOff(at: 102))
    }

    func testLosingTheMacDuringTheCountdownEndsIt() {
        arm()
        XCTAssertNil(subject.takeOff(at: 100))
        subject.macConnected(false, at: 101)
        assertLetGo(tick(101.04), "The connection to the Mac was lost", stopping: .countdown)
    }

    func testAMacLostInTheTakeOffLeavesTheDroneHovering() {
        startTakeOff()
        state.flying = true
        subject.macConnected(false, at: 103)
        XCTAssertEqual(tick(106), .nothing)
        state.takingOff = false
        XCTAssertEqual(tick(107), .nothing)
        XCTAssertEqual(tick(107.5), .takenOff)
        assertLetGo(tick(107.54), "The connection to the Mac was lost")
    }

    func testAMacThatComesBackLateInTheTakeOffDoesNotSteer() {
        startTakeOff()
        state.flying = true
        subject.macConnected(false, at: 103)
        XCTAssertEqual(tick(105), .nothing)
        subject.macConnected(true, at: 105)
        state.takingOff = false
        XCTAssertEqual(tick(106), .nothing)
        XCTAssertEqual(tick(106.5), .takenOff)
        assertLetGo(tick(106.54), "The connection to the Mac was lost")
        state.flying = false
        state.motors = false
        XCTAssertEqual(tick(110), .nothing)
        subject.holdEnded()
        subject.holdBegan(at: 111)
        XCTAssertEqual(tick(112), .takeControl)
        XCTAssertEqual(tick(113), .nothing)
        XCTAssertTrue(subject.armed)
    }

    func testLandingGoesOnWithoutTheMac() {
        fly()
        XCTAssertNil(subject.land(at: 100))
        state.landing = true
        subject.macConnected(false, at: 100)
        XCTAssertEqual(tick(104), .nothing)
        XCTAssertTrue(subject.armed)
    }

    // MARK: 5. Limits

    func testTheLevelLimitIsOnTheLengthOfTheVector() {
        fly()
        let safe = sent(Velocity(forward: 0.6, right: -0.6))
        XCTAssertEqual(hypot(safe.forward, safe.right), 0.6, accuracy: 1e-9)
        XCTAssertEqual(safe.forward, -safe.right, accuracy: 1e-9)
        XCTAssertEqual(sent(Velocity(forward: 0.3, right: 0.4)).right, 0.4)
    }

    func testOnlyStraightBackMayGoFaster() {
        fly()
        XCTAssertEqual(sent(Velocity(forward: -0.9)).forward, -0.9)
        XCTAssertEqual(sent(Velocity(forward: -3)).forward, -1)
        XCTAssertEqual(sent(Velocity(forward: 0.9)).forward, 0.6)
        let aslant = sent(Velocity(forward: -0.9, right: 0.1))
        XCTAssertEqual(hypot(aslant.forward, aslant.right), 0.6, accuracy: 1e-9)
    }

    func testVerticalAndTurnLimits() {
        fly()
        XCTAssertEqual(sent(Velocity(up: 2, turn: 90)).up, 0.5)
        XCTAssertEqual(sent(Velocity(up: 2, turn: 90)).turn, 30)
        XCTAssertEqual(sent(Velocity(up: -2, turn: -90)).up, -0.5)
        XCTAssertEqual(sent(Velocity(up: -2, turn: -90)).turn, -30)
        XCTAssertEqual(sent(Velocity(up: 0.4, turn: 12)).turn, 12)
    }

    func testHugeNumbersStayInsideTheLimits() {
        fly()
        let huge = Double.greatestFiniteMagnitude
        let safe = sent(Velocity(forward: huge, right: huge, up: huge, turn: -huge))
        XCTAssertEqual(hypot(safe.forward, safe.right), 0.6, accuracy: 1e-9)
        XCTAssertEqual(safe.up, 0.5)
        XCTAssertEqual(safe.turn, -30)
    }

    func testOneNumberThatIsNotFiniteMakesTheWholeMessageZero() {
        fly()
        for bad in [Double.nan, .infinity, -.infinity] {
            XCTAssertEqual(sent(Velocity(forward: bad, right: 0.1, up: 0.1, turn: 5)), .zero)
            XCTAssertEqual(sent(Velocity(forward: 0.1, right: bad, up: 0.1, turn: 5)), .zero)
            XCTAssertEqual(sent(Velocity(forward: 0.1, right: 0.1, up: bad, turn: 5)), .zero)
            XCTAssertEqual(sent(Velocity(forward: 0.1, right: 0.1, up: 0.1, turn: bad)), .zero)
        }
    }

    // MARK: 6. Ceiling and floor

    func testNoClimbingAtTenMetres() {
        fly()
        XCTAssertEqual(sent(Velocity(up: 0.5), height: 9.5).up, 0.5)
        XCTAssertEqual(sent(Velocity(up: 0.3), height: 9.99).up, 0.01, accuracy: 1e-9)
        XCTAssertEqual(sent(Velocity(up: 0.3), height: 10).up, 0)
        XCTAssertEqual(sent(Velocity(up: -0.3), height: 12).up, -0.3)
        XCTAssertEqual(sent(Velocity(forward: 0.2, up: 0.3), height: 10).forward, 0.2)
    }

    func testNoDescendingBelowSixtyCentimetres() {
        fly()
        XCTAssertEqual(sent(Velocity(up: -0.5), height: 1.11).up, -0.5)
        XCTAssertEqual(sent(Velocity(up: -0.3), height: 0.7).up, -0.1, accuracy: 1e-9)
        XCTAssertEqual(sent(Velocity(up: -0.3), height: 0.6).up, 0)
        XCTAssertEqual(sent(Velocity(up: -0.3), height: 0.59).up, 0)
        XCTAssertEqual(sent(Velocity(up: 0.3), height: 0.2).up, 0.3)
    }

    func testAHeightThatIsNotANumberAllowsNeither() {
        fly()
        XCTAssertEqual(sent(Velocity(up: 0.3), height: .nan).up, 0)
        XCTAssertEqual(sent(Velocity(up: -0.3), height: .nan).up, 0)
    }

    // MARK: 7. Silence of the aircraft

    func testNoStateForOneSecondMeansZeroAndForThreeLetsGo() {
        fly()
        for now in [100.5, 101.0] {
            subject.ask(Velocity(forward: 0.2), at: now)
            XCTAssertEqual(tick(now, speaks: false), .send(sentForward(0.2)))
        }
        for now in [101.01, 102, 103] {
            subject.ask(Velocity(forward: 0.2), at: now)
            XCTAssertEqual(tick(now, speaks: false), .send(.zero))
        }
        subject.ask(Velocity(forward: 0.2), at: 103.01)
        assertLetGo(tick(103.01, speaks: false), "No word from the aircraft for 3 seconds")
    }

    // MARK: 8. Leaving the foreground

    func testLeavingTheForegroundLetsGo() {
        fly()
        subject.foreground(false)
        assertLetGo(tick(100.04), "The app left the screen")
        XCTAssertEqual(subject.missing(at: 100.04), ["The app is not in front"])
        subject.foreground(true)
        XCTAssertEqual(subject.missing(at: 100.04), [])
    }

    // MARK: 9. Low battery

    func testALowBatteryLands() {
        fly()
        state.battery = 15
        XCTAssertEqual(tick(100.04), .send(sentForward(0.2)))
        state.battery = 14
        XCTAssertEqual(tick(100.08), .land)
        XCTAssertEqual(subject.manoeuvre, .landing)
        XCTAssertEqual(tick(100.12), .nothing)
        XCTAssertTrue(subject.armed)
    }

    func testALowBatteryLandsEvenWhenTheMacIsLost() {
        fly()
        subject.macConnected(false, at: 100)
        state.battery = 10
        XCTAssertEqual(tick(105), .land)
    }

    // MARK: What falls silent alone

    func testSticksThatAreNoLongerReportedLetGo() {
        fly()
        subject.ask(Velocity(forward: 0.2), at: 100.9)
        XCTAssertEqual(step(101, sticks: false), .send(sentForward(0.2)))
        assertLetGo(step(101.1, sticks: false), "No word from the remote controller for 1 second")
        XCTAssertEqual(
            subject.missing(at: 101.1),
            ["The aircraft has not confirmed that it gave control back: turn the flight mode switch",
             "The remote controller has not reported its sticks"])
    }

    func testABatteryThatIsNoLongerReportedLetsGo() {
        fly()
        for now in stride(from: 101.0, through: 110, by: 1) {
            subject.ask(.zero, at: now)
            XCTAssertEqual(step(now, battery: false), .send(.zero))
        }
        assertLetGo(step(110.1, battery: false), "No word from the battery for 10 seconds")
        XCTAssertTrue(subject.missing(at: 110.1).contains("The battery has not reported"))
    }

    func testSilentSticksDoNotEndALanding() {
        fly()
        XCTAssertNil(subject.land(at: 100))
        state.landing = true
        XCTAssertEqual(step(105, sticks: false), .nothing)
        XCTAssertTrue(subject.armed)
    }

    // MARK: Position

    func testInFlightTheAircraftMustHoldItsPosition() {
        let spoils: [(inout AircraftState) -> Void] = [{ $0.gps = 2 }, { $0.attitudeOnly = true }]
        for spoil in spoils {
            setUp()
            fly()
            spoil(&state)
            XCTAssertEqual(tick(100.1), .send(sentForward(0.2)))
            subject.ask(.zero, at: 101)
            XCTAssertEqual(tick(101.1), .send(.zero))
            assertLetGo(tick(101.2), "The aircraft no longer holds its position")
            XCTAssertTrue(subject.missing(at: 101.2).contains("The aircraft does not hold its position"))
        }
    }

    func testVisionIsEnoughAndAShortGapIsForgiven() {
        fly()
        state.gps = 0
        state.vision = true
        subject.ask(.zero, at: 102)
        XCTAssertEqual(tick(102), .send(.zero))
        state.vision = false
        XCTAssertEqual(tick(102.5), .send(.zero))
        state.vision = true
        XCTAssertEqual(tick(103), .send(.zero))
        state.vision = false
        XCTAssertEqual(tick(103.8), .send(.zero))
        XCTAssertTrue(subject.armed)
    }

    func testAWeakPositionIsNoRefusalOnTheGround() {
        state.gps = 0
        arm()
        XCTAssertNil(subject.takeOff(at: 100))
    }

    func testNoVelocityGoesOutBeforeThePositionHolds() {
        state.gps = 0
        hoverAfterTakeOff()
        for now in [106.5, 107, 109] {
            subject.ask(Velocity(forward: 0.2), at: now)
            XCTAssertEqual(tick(now), .nothing)
        }
        state.vision = true
        XCTAssertEqual(tick(109.1), .takenOff)
        subject.ask(Velocity(forward: 0.2), at: 109.2)
        guard case .send = tick(109.2) else { return XCTFail("nothing was sent") }
    }

    func testAPositionThatNeverHoldsLetsGoFiveSecondsAfterTheHoverBegan() {
        state.gps = 0
        hoverAfterTakeOff()
        XCTAssertEqual(tick(106.5), .nothing)
        XCTAssertEqual(tick(111), .nothing)
        assertLetGo(tick(111.1), "The aircraft does not hold its position", stopping: .settling)
    }

    // MARK: Control

    func testRefusedControlCountsFromTheHoverAndCancelsNoTakeOff() {
        givesControl = false
        hoverAfterTakeOff()
        XCTAssertEqual(tick(106.5), .nothing)
        XCTAssertEqual(tick(111), .nothing)
        assertLetGo(tick(111.1), "The aircraft refused control: busy", stopping: .settling)
    }

    func testControlThatEndsByItselfLetsGoInTheAirOnly() {
        arm()
        subject.controlEnded()
        XCTAssertTrue(subject.armed)
        setUp()
        fly()
        subject.controlEnded()
        assertLetGo(tick(100.04), "The aircraft ended virtual stick mode")
    }

    func testArmingInTheAirNeedsTheOldControlToHaveEnded() {
        state.flying = true
        state.motors = true
        subject.macConnected(true, at: 98)
        tick(99)
        subject.control(isOn: false, isOff: false, refusal: nil)
        XCTAssertEqual(subject.missing(at: 99), [Guard.unconfirmed])
        state.flying = false
        subject.update(state)
        XCTAssertEqual(subject.missing(at: 99), [])
    }

    // MARK: Countdown

    func testTheCountdownCountsThreeSeconds() {
        arm()
        XCTAssertNil(subject.countdown(at: 100))
        XCTAssertNil(subject.takeOff(at: 100))
        XCTAssertEqual([100, 100.9, 101.1, 102.1, 102.99].map { subject.countdown(at: $0) }, [3, 3, 2, 1, 1])
        XCTAssertEqual(tick(103), .takeOff)
        XCTAssertNil(subject.countdown(at: 103))
    }

    func testATakeOffWaitsSevenSecondsForTheSettings() {
        settings = .working("No answer")
        arm()
        XCTAssertNil(subject.takeOff(at: 100))
        XCTAssertEqual(tick(106.9), .nothing)
        XCTAssertNil(subject.countdown(at: 106.9))
        settings = .ready
        XCTAssertEqual(tick(107), .nothing)
        XCTAssertEqual(subject.countdown(at: 107), 3)
        XCTAssertEqual(tick(109.8), .nothing)
        XCTAssertEqual(tick(110), .takeOff)
        state.motors = true
        XCTAssertEqual(tick(120), .nothing)
        assertLetGo(tick(120.1), "The take-off did not finish", stopping: .takeoff)

        setUp()
        settings = .working("No answer")
        arm()
        XCTAssertNil(subject.takeOff(at: 100))
        XCTAssertEqual(tick(107), .nothing)
        assertLetGo(tick(107.1), "No answer", stopping: .countdown)
    }

    func testASettingThatFailsWhileTheTakeOffWaitsEndsIt() {
        settings = .working("No answer")
        arm()
        XCTAssertNil(subject.takeOff(at: 100))
        XCTAssertEqual(tick(102), .nothing)
        settings = .failed("Could not change it")
        assertLetGo(tick(103), "Could not change it", stopping: .countdown)
        XCTAssertNil(subject.countdown(at: 103))
    }

    func testARehearsalNeedsNoSettings() {
        for readiness in [FlightSetting.Readiness.working("No answer"), .failed("Could not change it")] {
            setUp()
            settings = readiness
            state.rehearsal = true
            startTakeOff()
        }
    }

    // MARK: What the person confirms by hand

    /// Holds from `now` and returns what counts after a little more than a second.
    private func confirm(_ what: ByHand, at now: Double) -> ByHand? {
        tick(now)
        subject.byHandBegan(what, at: now)
        tick(now + 0.96)
        XCTAssertNil(subject.confirmByHand(at: now + 0.96))
        tick(now + 1)
        return subject.confirmByHand(at: now + 1)
    }

    private func noAnswer() {
        settings = .failed("Could not read it")
        unanswered = true
    }

    func testTheSettingsConfirmedByHandCountForOneTakeOff() {
        noAnswer()
        XCTAssertEqual(confirm(.signalLost, at: 90), .signalLost)
        XCTAssertTrue(subject.settingsAreByHand)
        XCTAssertNil(subject.offer(at: 91))
        startTakeOff()
        XCTAssertTrue(subject.settingsAreByHand)
        state.motors = false
        state.takingOff = false
        subject.takeoffRefused()
        XCTAssertEqual(tick(104), .nothing)
        XCTAssertEqual(subject.takeOff(at: 104), "Could not read it")
        XCTAssertEqual(subject.offer(at: 104), .signalLost)
    }

    func testTheSettingsConfirmedByHandAreForgotten() {
        let ends: [(String, () -> Void)] = [
            ("let go", { self.subject.stop() }),
            ("landed", {
                XCTAssertNil(self.subject.takeOff(at: 100))
                XCTAssertNil(self.subject.land(at: 100))
                XCTAssertEqual(self.tick(104), .landed)
            }),
            ("disconnected", {
                self.state.connected = false
                self.state.heard = nil
                self.tick(100.04, speaks: false)
                self.state.connected = true
            }),
        ]
        for (name, end) in ends {
            setUp()
            noAnswer()
            XCTAssertEqual(confirm(.signalLost, at: 90), .signalLost)
            arm()
            end()
            XCTAssertFalse(subject.settingsAreByHand, name)
            tick(105)
            arm(at: 110)
            XCTAssertEqual(subject.takeOff(at: 110), "Could not read it", name)
        }
    }

    func testAWrongValueIsNeverConfirmedByHand() {
        noAnswer()
        XCTAssertEqual(confirm(.signalLost, at: 90), .signalLost)
        unanswered = false
        arm()
        XCTAssertFalse(subject.settingsAreByHand)
        XCTAssertEqual(subject.takeOff(at: 100), "Could not read it")
        setUp()
        settings = .failed("Could not change it")
        XCTAssertNil(confirm(.signalLost, at: 90))
        XCTAssertNil(subject.offer(at: 91))
    }

    func testARestartIsConfirmedOnTheGroundWithoutASimulatorOnly() {
        XCTAssertNil(confirm(.restart, at: 90))
        state.problem = Restart.advice
        XCTAssertEqual(confirm(.restart, at: 92), .restart)
        for change: (inout AircraftState) -> Void in [
            { $0.motors = true }, { $0.flying = true }, { $0.rehearsal = true }, { $0.connected = false },
        ] {
            setUp()
            state.problem = Restart.advice
            change(&state)
            XCTAssertNil(confirm(.restart, at: 94))
        }
    }

    func testAShortOrBrokenHoldConfirmsNothing() {
        state.problem = Restart.advice
        tick(90)
        subject.byHandBegan(.restart, at: 90)
        subject.byHandEnded()
        tick(92)
        XCTAssertNil(subject.confirmByHand(at: 92))
        subject.byHandBegan(.restart, at: 92)
        state.motors = true
        tick(92.5)
        XCTAssertNil(subject.confirmByHand(at: 92.5))
        state.motors = false
        tick(94)
        XCTAssertNil(subject.confirmByHand(at: 94), "the hold must begin again")
    }

    func testStopAStickAndTheMacEndTheCountdown() {
        let ends: [(String, () -> Void)] = [
            ("You pressed STOP", { self.subject.stop() }),
            ("You moved a stick", { self.state.sticks = [0, 51, 0, 0] }),
            ("The Mac let go", { self.subject.release() }),
        ]
        for (reason, end) in ends {
            setUp()
            arm()
            XCTAssertNil(subject.takeOff(at: 100))
            XCTAssertEqual(tick(102.9), .nothing)
            end()
            assertLetGo(tick(102.96), reason, stopping: .countdown)
            XCTAssertEqual(tick(103.1), .nothing)
        }
    }

    func testAProblemEndsTheCountdownAndRefusesTheTakeOff() {
        arm()
        XCTAssertNil(subject.takeOff(at: 100))
        state.problem = "Restart the aircraft"
        XCTAssertEqual(tick(102.9), .nothing)
        assertLetGo(tick(103), "Restart the aircraft", stopping: .countdown)
        setUp()
        arm()
        state.problem = "Restart the aircraft"
        tick(100.1)
        XCTAssertEqual(subject.takeOff(at: 100.1), "Restart the aircraft")
    }

    /// The Mac waits 25 seconds for the answer.
    func testTheSlowestTakeOffEndsWithinTwentyFiveSeconds() {
        state.gps = 0
        startTakeOff()
        XCTAssertEqual(tick(119.4), .nothing)
        state.flying = true
        state.takingOff = false
        XCTAssertEqual(tick(119.48), .nothing)
        XCTAssertEqual(tick(120), .nothing)
        assertLetGo(tick(124.52), "The aircraft does not hold its position", stopping: .settling)
    }

    // MARK: Take-off

    func testTakeOffIsRefusedWithoutArming() {
        tick(100)
        XCTAssertNotNil(subject.takeOff(at: 100))
        XCTAssertNotNil(subject.land(at: 100))
    }

    func testTakeOffEndsWhenTheAircraftHovers() {
        hoverAfterTakeOff()
        XCTAssertNotNil(subject.takeOff(at: 106))
        XCTAssertEqual(tick(106.4), .nothing)
        XCTAssertEqual(tick(106.5), .takenOff)
        // Silence of the Mac counts from the hover, not from the take-off order.
        XCTAssertEqual(tick(109.4), .send(.zero))
        assertLetGo(tick(109.6), "No velocities from the Mac for 3 seconds")
    }

    func testATakeOffThatDoesNotFinishLetsGo() {
        startTakeOff()
        XCTAssertEqual(tick(120), .nothing)
        assertLetGo(tick(120.1), "The take-off did not finish", stopping: .takeoff)
    }

    func testARefusedTakeOffThatHappensAllTheSameGetsNoVelocities() {
        startTakeOff()
        state.motors = false
        state.takingOff = false
        subject.takeoffRefused()
        XCTAssertEqual(tick(104), .nothing)
        state.motors = true
        state.takingOff = true
        state.flying = true
        state.height = 0.3
        for now in [105.0, 110, 120] {
            subject.ask(Velocity(forward: 0.5), at: now)
            XCTAssertEqual(tick(now), .nothing)
        }
        assertLetGo(tick(120.1), "The take-off did not finish", stopping: .takeoff)
    }

    /// Off the ground without `takingOff`: the mode may come later than the height.
    func testLiftingOffIsATakeOffWhateverTheModeSays() {
        arm()
        state.motors = true
        state.flying = true
        state.velocity = [0, 0, 0.5]
        subject.ask(Velocity(forward: 0.5), at: 101)
        XCTAssertEqual(tick(101), .nothing)
        XCTAssertEqual(subject.manoeuvre, .takeoff)
    }

    func testARefusedTakeOffStaysArmed() {
        startTakeOff()
        state.motors = false
        state.takingOff = false
        subject.takeoffRefused()
        XCTAssertEqual(tick(130), .nothing)
        XCTAssertNil(subject.takeOff(at: 130))
    }

    // MARK: Landing

    func testVelocitiesAreIgnoredDuringLandingAndLandingDisarms() {
        fly()
        XCTAssertNil(subject.land(at: 100))
        state.landing = true
        for step in 1...20 {
            let now = 100 + Double(step) / 5
            subject.ask(Velocity(up: 0.5), at: now)
            XCTAssertEqual(tick(now), .nothing)
        }
        state.flying = false
        XCTAssertEqual(tick(104.1), .nothing)
        state.motors = false
        XCTAssertEqual(tick(104.2), .landed)
        XCTAssertFalse(subject.armed)
        XCTAssertNil(subject.letGoReason)
        XCTAssertEqual(tick(104.3), .nothing)
    }

    func testALandingThatEndsInTheAirLetsGo() {
        fly()
        XCTAssertNil(subject.land(at: 100))
        state.landing = true
        XCTAssertEqual(tick(101), .nothing)
        state.landing = false
        subject.ask(Velocity(forward: 0.5), at: 102)
        XCTAssertEqual(tick(102), .nothing)
        assertLetGo(tick(102.1), "The aircraft stopped landing", stopping: .landing)
    }

    func testALandingThatNeverBeginsOrNeverEndsLetsGoAfterSixtySeconds() {
        for begins in [false, true] {
            setUp()
            fly()
            XCTAssertNil(subject.land(at: 100))
            state.landing = begins
            for now in stride(from: 101.0, through: 160, by: 1) {
                subject.ask(Velocity(forward: 0.5), at: now)
                XCTAssertEqual(tick(now), .nothing)
            }
            XCTAssertEqual(subject.landingHasBegun, begins)
            assertLetGo(tick(160.1), "The landing did not end in 60 seconds", stopping: .landing)
        }
    }

    func testLandingInsteadOfATakeOffWaitsForLateMotors() {
        arm()
        XCTAssertNil(subject.takeOff(at: 100))
        XCTAssertEqual(tick(103), .takeOff)
        XCTAssertNil(subject.land(at: 103.1))
        XCTAssertEqual(tick(106), .nothing)
        XCTAssertEqual(tick(106.2), .landed)
        setUp()
        arm()
        XCTAssertNil(subject.takeOff(at: 100))
        XCTAssertNil(subject.land(at: 101))
        XCTAssertEqual(tick(101.04), .landed)
    }

    func testMotorsThatStopWithoutALandingLetGo() {
        fly()
        XCTAssertEqual(tick(100.1), .send(sentForward(0.2)))
        state.flying = false
        state.motors = false
        assertLetGo(tick(100.2), "The motors stopped")
    }

    private func sentForward(_ speed: Double) -> SafeVelocity {
        var other = Guard()
        var hovering = state
        hovering.sticks = [0, 0, 0, 0]
        hovering.heard = 100
        hovering.gps = 4
        hovering.attitudeOnly = false
        hovering.sticksHeard = 100
        hovering.batteryHeard = 100
        hovering.height = 3
        hovering.battery = 80
        hovering.flying = true
        hovering.motors = true
        other.control(isOn: false, isOff: true, refusal: nil)
        other.macConnected(true, at: 99)
        other.update(hovering)
        other.holdBegan(at: 99)
        _ = other.tick(at: 100)
        other.ask(Velocity(forward: speed), at: 100)
        guard case let .send(safe) = other.tick(at: 100) else { return .zero }
        return safe
    }
}
