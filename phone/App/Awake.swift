import UIKit

/// Asks iOS for the seconds after the app has left the screen, to give the drone back in.
@MainActor
final class Awake {
    private var task = UIBackgroundTaskIdentifier.invalid

    func stay(_ on: Bool) {
        if on, task == .invalid {
            task = UIApplication.shared.beginBackgroundTask { [weak self] in
                MainActor.assumeIsolated { self?.end() }
            }
        } else if !on {
            end()
        }
    }

    private func end() {
        guard task != .invalid else { return }
        UIApplication.shared.endBackgroundTask(task)
        task = .invalid
    }
}
