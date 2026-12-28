import Foundation

/// Follows one photo from the order to the card. The Mini 2 may name it wrongly, late or never, so
/// the name is only what the camera said, and a photo without a name is still a photo.
struct PhotoWatch {
    enum Verdict: Equatable {
        case waiting
        case done(name: String?)
        case failed(String)
    }

    private static let limit = 10.0
    private static let nameLimit = 3.0
    /// Between taking and storing the camera can look idle for a moment.
    private static let idleTime = 0.3
    /// How long after the shutter the camera has to look idle when nobody saw it work.
    private static let unseenTime = 1.0

    let asked: TimeInterval
    /// The last name the camera said before: it can come a second time.
    let before: String?

    private var shutter: TimeInterval?
    private var refusal: String?
    private var hasWorked = false
    private var isWorking = false
    private var idleSince: TimeInterval?
    private var heard = -TimeInterval.infinity
    private var name: String?
    private var named: TimeInterval?
    private var written: TimeInterval?

    init(asked: TimeInterval, before: String?) {
        self.asked = asked
        self.before = before
    }

    /// The camera's answer to the order. It can get lost.
    mutating func shutterAnswered(_ refusal: String?, at now: TimeInterval) {
        self.refusal = refusal
        if refusal == nil { shutter = now }
    }

    mutating func cameraReported(isWorking: Bool, at now: TimeInterval) {
        heard = now
        self.isWorking = isWorking
        if isWorking {
            hasWorked = true
            idleSince = nil
        } else {
            idleSince = idleSince ?? now
        }
    }

    mutating func cameraNamed(_ name: String, at now: TimeInterval) {
        // Before the shutter it can only be the name of the photo before.
        guard shutter != nil || hasWorked, PhotoName.isJPG(name), name != before else { return }
        self.name = name
        named = now
    }

    mutating func verdict(at now: TimeInterval) -> Verdict {
        if let refusal { return .failed("Could not take a photo: \(refusal)") }
        if written == nil, isOnTheCard(at: now) { written = now }
        guard let written else {
            return now - asked > PhotoWatch.limit ? .failed("No photo on the card after 10 seconds") : .waiting
        }
        if let name { return .done(name: name) }
        return now - written >= PhotoWatch.nameLimit ? .done(name: nil) : .waiting
    }

    private func isOnTheCard(at now: TimeInterval) -> Bool {
        guard !isWorking else { return false }
        if hasWorked, let idleSince, heard - idleSince >= PhotoWatch.idleTime { return true }
        if let shutter, heard - shutter > PhotoWatch.unseenTime { return true }
        if let named, now - named > PhotoWatch.unseenTime { return true }
        return false
    }
}
