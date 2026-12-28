import Foundation

/// Runs `work` on the main thread: at once when already there, soon otherwise.
func onMain(_ work: @escaping @MainActor () -> Void) {
    if Thread.isMainThread {
        MainActor.assumeIsolated { work() }
    } else {
        DispatchQueue.main.async { MainActor.assumeIsolated { work() } }
    }
}

/// Passes on the first answer only, on the main thread, and answers by itself when none comes. The
/// SDK can lose a completion with the radio link, and could call one twice.
final class Once<Answer>: @unchecked Sendable {
    private var done: (@MainActor (Answer) -> Void)?

    init(after limit: TimeInterval, orElse answer: Answer, _ done: @escaping @MainActor (Answer) -> Void) {
        self.done = done
        DispatchQueue.main.asyncAfter(deadline: .now() + limit) { self.answer(answer) }
    }

    func answer(_ answer: Answer) {
        onMain {
            let done = self.done
            self.done = nil
            done?(answer)
        }
    }
}
