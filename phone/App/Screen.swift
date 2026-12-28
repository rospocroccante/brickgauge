import Foundation

/// What the screen shows, in words.
struct Screen: Equatable {
    var drone = "Drone: not connected"
    var mac = "Mac: not connected"
    var battery = "Battery: unknown"
    /// Said on the ground only, where it does not stop the take-off.
    var position: String?
    /// Seconds until the motors start.
    var countdown: Int?
    var armed = false
    var landing = false
    var flying = false
    var macIsConnected = false
    var paired = true
    var missing: [String] = []
    var letGo: String?
    var notice: String?
    /// What the person can confirm by hand, next to the notice about it.
    var offer: ByHand?

    init() {}

    init(
        aircraft: AircraftState, pretend: Bool, mac status: Link.Status, armed: Bool, landing: Bool,
        missing: [String], letGo: String?, notice: String?, countdown: Int? = nil, offer: ByHand? = nil
    ) {
        self.armed = armed
        self.landing = landing
        self.missing = missing
        self.letGo = letGo
        self.notice = notice
        self.countdown = countdown
        self.offer = offer
        flying = aircraft.flying

        if aircraft.connected {
            let name = aircraft.model ?? "unknown model"
            let height = String(format: "%.1f m", aircraft.height)
            let doing = aircraft.flying ? "flying at \(height)" : aircraft.motors ? "motors on" : "on the ground"
            drone = "Drone: \(name), \(doing)" + (aircraft.rehearsal && !pretend ? ", rehearsal" : "")
            if !aircraft.flying, !aircraft.holdsPosition {
                position = "Position: weak GPS, level \(aircraft.gps). "
                    + "The app lets go if the drone cannot hold its place in the air"
            }
        }
        switch status {
        case .refused(let name):
            mac = "Mac: \(name) has another key. Pair again if this is yours"
        case .notPaired:
            mac = "Mac: not paired"
            paired = false
        case .looking: mac = "Mac: looking for it"
        case let .connecting(name): mac = "Mac: trying \(name)"
        case let .connected(name):
            mac = "Mac: connected to \(name)"
            macIsConnected = true
        }
        if let percent = aircraft.battery {
            battery = "Battery: \(percent) %"
        }
        switch aircraft.photosLeft {
        case nil: break
        case let left? where left < 0: battery += ", no card"
        case let left?: battery += ", \(left) photos left"
        }
    }
}
