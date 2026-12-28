/// A velocity in the terms of DJI's virtual stick, and the control modes in which those terms mean
/// what is said here. In any other mode the same numbers are angles or heights, without a limit.
/// This file knows nothing of the SDK, so that the tests can reach it.
struct VirtualStick: Equatable {
    /// Metres a second to the right.
    let pitch: Float
    /// Metres a second forward.
    let roll: Float
    /// Degrees a second clockwise.
    let yaw: Float
    /// Metres a second up.
    let throttle: Float

    /// In the body frame DJI's pitch velocity is along the axis to the right and its roll velocity
    /// along the axis to the front.
    init(_ velocity: SafeVelocity) {
        pitch = Float(velocity.right)
        roll = Float(velocity.forward)
        yaw = Float(velocity.turn)
        throttle = Float(velocity.up)
    }

    /// The raw values of the SDK's enumerations in `DJIFlightControllerBaseTypes.h`.
    enum Modes {
        /// `DJIVirtualStickRollPitchControlModeVelocity`
        static let rollPitch: UInt8 = 1
        /// `DJIVirtualStickVerticalControlModeVelocity`
        static let vertical: UInt8 = 0
        /// `DJIVirtualStickYawControlModeAngularVelocity`
        static let yaw: UInt8 = 1
        /// `DJIVirtualStickFlightCoordinateSystemBody`
        static let frame: UInt8 = 1
        /// Holds the position against the wind when the velocity is zero.
        static let advanced = true
    }
}
