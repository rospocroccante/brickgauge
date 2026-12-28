import Foundation

/// The digital zoom changes the focal length that the Mac computes with, and a photo does not show it.
enum Zoom {
    static let unread = "Could not read the zoom of the camera: look in DJI Fly that it is 1x"

    /// Returns what to tell the person, nil when the zoom is off. The factor goes from 1 to 4.
    static func check(_ factor: Double?) throws -> String? {
        guard let factor, factor.isFinite, factor > 0.99 else { return unread }
        guard factor < 1.01 else { throw Refusal("The camera zooms and does not go back to 1x") }
        return nil
    }
}
