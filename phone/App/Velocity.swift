/// A velocity in the frame of the drone, as somebody asks for it. The aircraft does not accept this
/// type: only `Guard` can turn it into a `SafeVelocity`.
struct Velocity: Equatable {
    /// Metres a second.
    var forward = 0.0
    var right = 0.0
    var up = 0.0
    /// Degrees a second, clockwise seen from above.
    var turn = 0.0

    static let zero = Velocity()

    var isFinite: Bool {
        forward.isFinite && right.isFinite && up.isFinite && turn.isFinite
    }
}
