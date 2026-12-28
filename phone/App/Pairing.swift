import Combine
import Foundation

/// Takes the link from the Mac's QR code. A web page could open such a link as well, so nothing
/// happens without a yes from the person.
@MainActor
final class Pairing: ObservableObject {
    private static let refusal = "Pairing works only on the ground, before you start"

    @Published private(set) var asks = false
    /// What went wrong, in words.
    @Published private(set) var notice: String? {
        didSet {
            hiding?.cancel()
            guard notice != nil else { return }
            hiding = Task { [weak self] in
                try? await Task.sleep(nanoseconds: 10_000_000_000)
                if !Task.isCancelled { self?.notice = nil }
            }
        }
    }
    private var hiding: Task<Void, Never>?

    private let store: KeyStore
    private let mayPair: () -> Bool
    private let use: (PairingKey) -> Void
    private var offered: PairingKey?

    init(store: KeyStore, mayPair: @escaping () -> Bool, use: @escaping (PairingKey) -> Void) {
        self.store = store
        self.mayPair = mayPair
        self.use = use
    }

    func open(_ link: URL) {
        offered = nil
        asks = false
        notice = nil
        guard mayPair() else { return notice = Pairing.refusal }
        guard let key = PairingKey(link: link) else {
            return notice = "This is not a pairing code of Brickgauge. Show the code on the Mac again"
        }
        offered = key
        asks = true
    }

    func answer(_ yes: Bool) {
        let key = offered
        offered = nil
        asks = false
        guard yes, let key else { return }
        // The person may have started in the meantime.
        guard mayPair() else { return notice = Pairing.refusal }
        guard store.save(key) else { return notice = "The iPhone could not keep the key. Nothing has changed" }
        use(key)
    }

    /// A key on the command line counts for the pretend aircraft only.
    static func firstKey(pretend: Bool, options: LaunchOptions, store: KeyStore) -> PairingKey? {
        if pretend, let given = options.key { return PairingKey(text: given) }
        return store.load()
    }
}
