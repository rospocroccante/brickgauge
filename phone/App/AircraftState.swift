import Foundation

/// What the aircraft last said about itself. Times are seconds of the phone's monotonic clock.
struct AircraftState: Equatable {
    /// With a battery just good enough for the way home the aircraft counts down from 10 seconds and
    /// then goes home by itself, unless somebody says no. It asks once in a flight.
    enum HomeCountdown {
        case none, running, over
    }

    /// When the flight controller, the remote controller and the battery last spoke. Each of them
    /// can fall silent alone, and then what it said last stays here.
    var heard: TimeInterval?
    var sticksHeard: TimeInterval?
    var batteryHeard: TimeInterval?
    var connected = false
    /// What the aircraft calls itself, nil until it has said so.
    var model: String?

    var motors = false
    var flying = false
    var takingOff = false
    /// The aircraft is landing, whoever asked for it.
    var landing = false
    var goingHome = false
    /// The aircraft waits near the ground for somebody to confirm the landing.
    var asksToConfirmLanding = false

    /// Metres above the take-off point.
    var height = 0.0
    /// Degrees clockwise from north, 0 to 360.
    var heading = 0.0
    /// North, east, up in metres a second.
    var velocity = [0.0, 0.0, 0.0]
    /// Pitch of the camera in degrees, 0 is level.
    var gimbal = 0.0

    /// Percent, nil until the battery has reported.
    var battery: Int?
    var batteryWarning = false
    var homeCountdown = HomeCountdown.none
    /// The countdown is a warning too, also after somebody has said no to it.
    var lowBattery: Bool { batteryWarning || homeCountdown != .none }
    /// For the person: what the camera did not say about its settings.
    var cameraNotice: String?
    var satellites = 0
    var gps = 0
    var vision = false
    /// A flight mode in which the aircraft keeps itself level and drifts with the wind.
    var attitudeOnly = false

    /// -1 with no card, nil until the camera has reported.
    var photosLeft: Int?
    var cameraBusy = false
    var mode = ""

    /// The simulator inside the aircraft is running.
    var rehearsal = false
    /// North, east, up in metres from the start of the rehearsal.
    var place: [Double]?

    /// The four stick axes, each -660 to 660, nil until the remote controller has reported.
    var sticks: [Int]?
    /// Position of the flight mode switch on the remote controller.
    var modeSwitch: Int?

    /// Something that must be put right before flying, in words.
    var problem: String?

    /// Zero velocity means standing still. DJI calls a GPS level of 3 enough to hover.
    var holdsPosition: Bool { !attitudeOnly && (gps >= 3 || vision) }
}
