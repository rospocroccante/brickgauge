import Foundation

/// Keeps DJI's virtual stick mode where it should be. The aircraft may refuse a request or answer
/// late, so each request is repeated until the aircraft confirms it.
@MainActor
final class ControlSwitch {
    private static let retryOn = 0.75
    private static let retryOff = 0.3
    private static let patienceOn = 5.0
    private static let patienceOff = 1.0

    /// The aircraft has confirmed that it takes our velocities.
    private(set) var isOn = false
    /// The aircraft has confirmed the opposite. False at the start: the app may have died in flight
    /// and left the mode on, so a new one asks first of all to end it.
    private(set) var isOff = false
    /// Why the aircraft did not do what it was last asked.
    private(set) var refusal: String?

    private let aircraft: Aircraft
    private var wanted = false
    /// Answers count as long as nothing new was wanted since. They may take longer than the time
    /// between two tries.
    private var wish = 0
    private var nextTry: TimeInterval = 0
    private var missingSince: TimeInterval?

    init(aircraft: Aircraft) {
        self.aircraft = aircraft
    }

    /// Asks at once when the wish changes. `force` asks even when nothing seems to have changed.
    func set(_ on: Bool, at now: TimeInterval, force: Bool = false) {
        guard on != wanted || force else { return }
        wanted = on
        startAgain()
        if on { isOff = false } else { isOn = false }
        ask(at: now)
    }

    /// The aircraft may have changed the mode by itself, or is another one.
    func lost() {
        isOn = false
        isOff = false
        startAgain()
    }

    func tick(at now: TimeInterval) {
        if wanted ? isOn : isOff {
            missingSince = nil
        } else {
            missingSince = missingSince ?? now
            if now >= nextTry { ask(at: now) }
        }
    }

    /// What the aircraft has not done in all this time, nil when all is well.
    func trouble(at now: TimeInterval) -> String? {
        guard let since = missingSince,
              now - since > (wanted ? ControlSwitch.patienceOn : ControlSwitch.patienceOff)
        else { return nil }
        let reason = refusal.map { ": \($0)" } ?? ""
        return wanted ? "The aircraft refuses control\(reason)" : Guard.unconfirmed
    }

    private func startAgain() {
        wish += 1
        missingSince = nil
        refusal = nil
    }

    private func ask(at now: TimeInterval) {
        let on = wanted
        nextTry = now + (on ? ControlSwitch.retryOn : ControlSwitch.retryOff)
        let current = wish
        aircraft.setControl(on) { [weak self] refusal in
            guard let self, self.wish == current else { return }
            guard refusal != nil else { return self.confirm(on) }
            self.refusal = refusal
            // The refusal can be wrong: what the aircraft says about its mode decides.
            self.aircraft.readControl { [weak self] mode in
                guard let self, self.wish == current, mode == on else { return }
                self.confirm(on)
            }
        }
    }

    private func confirm(_ on: Bool) {
        refusal = nil
        isOn = on
        isOff = !on
    }
}
