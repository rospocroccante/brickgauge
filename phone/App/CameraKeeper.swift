import Foundation

/// File format and picture shape of the camera, in the SDK's own numbers. Nil is what it did not say.
struct CameraChoice: Codable, Equatable {
    var format: Int?
    var ratio: Int?
}

/// Gives the owner the camera back as it was, on the ground only. The old values are also kept on disk:
/// if the app is killed, the next start puts them back.
@MainActor
final class CameraKeeper {
    /// How long the ground stays quiet before the camera is given back, if nothing says that it is over.
    static let patienceWithMac = 60.0
    static let patienceWithoutMac = 10.0
    private static let retryAfter = 10.0
    private static let storeKey = "old choice of the camera"

    /// What went wrong, for the screen and for the Mac.
    private(set) var notice: String?

    private let aircraft: Aircraft
    private let store: UserDefaults
    /// The app was armed since the camera was changed. True for what an earlier start left behind.
    private var used = true
    private var fetched = false
    private var isFree = false
    private var quietSince: TimeInterval?
    private var nextTry: TimeInterval = 0
    private var work: Task<Void, Never>?

    init(aircraft: Aircraft, store: UserDefaults) {
        self.aircraft = aircraft
        self.store = store
    }

    /// To be called before the camera is changed.
    func remember(_ choice: CameraChoice, armed: Bool) {
        used = armed
        fetched = false
        notice = choice.format == nil || choice.ratio == nil
            ? "Could not read how the camera was set. Check file format and aspect ratio in DJI Fly afterwards" : nil
        // What is still there is older, so it is the owner's.
        if old == nil { old = choice }
    }

    func photosWereFetched() {
        fetched = true
    }

    /// The camera does one thing at a time.
    func finish() async {
        await work?.value
    }

    func tick(at now: TimeInterval, armed: Bool, letGo: Bool, busy: Bool, macConnected: Bool) {
        guard let old else { return isFree = false }
        if armed { used = true }
        let state = aircraft.state
        if !state.connected, used, work == nil {
            notice = "The camera is not yet as it was. Connect the drone again to put it back"
        }
        isFree = state.connected && !state.flying && !state.motors && !armed && !busy && (used || !macConnected)
        guard isFree else { return quietSince = nil }
        let since = quietSince ?? now
        quietSince = since
        let isOver = used && (fetched || letGo)
        let patience = macConnected ? CameraKeeper.patienceWithMac : CameraKeeper.patienceWithoutMac
        guard work == nil, now >= nextTry, isOver || now - since >= patience else { return }
        work = Task { [weak self] in await self?.putBack(old, at: now) }
    }

    private func putBack(_ choice: CameraChoice, at now: TimeInterval) async {
        do {
            try await aircraft.restoreCamera(choice) { [weak self] in self?.isFree ?? false }
            old = nil
            // What could not be read could not be put back either, so that notice stays.
            if choice.format != nil, choice.ratio != nil { notice = nil }
        } catch is CancellationError {
            // Something more important came. The next quiet moment will do.
        } catch {
            notice = "The camera is not as it was: \(error.why). Check file format and aspect ratio in DJI Fly"
            nextTry = now + CameraKeeper.retryAfter
        }
        work = nil
    }

    private var old: CameraChoice? {
        get { store.data(forKey: CameraKeeper.storeKey).flatMap { try? JSONDecoder().decode(CameraChoice.self, from: $0) } }
        set {
            if let newValue, let data = try? JSONEncoder().encode(newValue) {
                store.set(data, forKey: CameraKeeper.storeKey)
            } else {
                store.removeObject(forKey: CameraKeeper.storeKey)
            }
        }
    }
}
