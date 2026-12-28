import Foundation

/// The aircraft does not fly right after its simulator has run, until it is switched off and on. The
/// app keeps that on disk, because it may be killed in between, and forgets it only when it has seen
/// the aircraft disappear while the remote controller was still there.
struct Restart {
    static let advice = "Switch the aircraft off and on again, with this app open and the remote controller "
        + "connected: it does not fly right after a rehearsal"
    private static let key = "the aircraft must be switched off and on"
    /// A short loss of the radio looks the same, and a cable that is pulled out takes the aircraft away a
    /// moment before the remote controller.
    private static let goneLimit = 8.0

    private let store: UserDefaults
    private var seen = false
    private var goneSince: TimeInterval?

    init(store: UserDefaults = .standard) {
        self.store = store
    }

    var isNeeded: Bool { store.bool(forKey: Restart.key) }

    func simulatorStarts() {
        store.set(true, forKey: Restart.key)
    }

    /// The person says so.
    func wasDone() {
        store.removeObject(forKey: Restart.key)
    }

    /// To be called every second with what is connected.
    mutating func look(aircraft: Bool, remote: Bool, at now: TimeInterval) {
        if aircraft || !remote {
            seen = aircraft
            goneSince = nil
        } else if seen {
            let since = goneSince ?? now
            goneSince = since
            guard now - since >= Restart.goneLimit else { return }
            wasDone()
            seen = false
        }
    }
}
