import XCTest
@testable import Brickgauge

/// Which way the drone goes. A mistake here flies it into the wall.
final class VirtualStickTests: XCTestCase {
    /// What goes to the SDK when the Mac asks for this velocity, through the guard as in flight.
    private func stick(_ velocity: Velocity) throws -> VirtualStick {
        var rules = Guard(pretend: true, armsItself: false)
        var state = AircraftState()
        state.connected = true
        state.heard = 1
        state.sticksHeard = 1
        state.batteryHeard = 1
        state.battery = 90
        state.photosLeft = 1
        state.sticks = [0, 0, 0, 0]
        state.gps = 4
        state.motors = true
        state.flying = true
        state.height = 3
        rules.control(isOn: false, isOff: true, refusal: nil)
        rules.macConnected(true, at: 0)
        rules.update(state)
        rules.holdBegan(at: 0)
        XCTAssertEqual(rules.tick(at: 1), .takeControl)
        rules.control(isOn: true, isOff: false, refusal: nil)
        rules.ask(velocity, at: 1)
        guard case let .send(safe) = rules.tick(at: 1) else { throw Refusal("nothing was sent") }
        return VirtualStick(safe)
    }

    private func check(
        _ stick: VirtualStick, pitch: Float = 0, roll: Float = 0, yaw: Float = 0, throttle: Float = 0,
        line: UInt = #line
    ) {
        XCTAssertEqual([stick.pitch, stick.roll, stick.yaw, stick.throttle], [pitch, roll, yaw, throttle], line: line)
    }

    func testForwardIsRoll() throws {
        check(try stick(Velocity(forward: 0.25)), roll: 0.25)
        check(try stick(Velocity(forward: -0.25)), roll: -0.25)
    }

    func testRightIsPitch() throws {
        check(try stick(Velocity(right: 0.25)), pitch: 0.25)
        check(try stick(Velocity(right: -0.25)), pitch: -0.25)
    }

    func testUpIsThrottle() throws {
        check(try stick(Velocity(up: 0.25)), throttle: 0.25)
        check(try stick(Velocity(up: -0.25)), throttle: -0.25)
    }

    func testClockwiseIsYaw() throws {
        check(try stick(Velocity(turn: 20)), yaw: 20)
        check(try stick(Velocity(turn: -20)), yaw: -20)
    }

    /// Numbers of `DJIFlightControllerBaseTypes.h`: velocity, velocity, angular velocity, body.
    func testTheModesAreVelocitiesInTheFrameOfTheDrone() {
        XCTAssertEqual(VirtualStick.Modes.rollPitch, 1)
        XCTAssertEqual(VirtualStick.Modes.vertical, 0)
        XCTAssertEqual(VirtualStick.Modes.yaw, 1)
        XCTAssertEqual(VirtualStick.Modes.frame, 1)
        XCTAssertTrue(VirtualStick.Modes.advanced)
    }
}
