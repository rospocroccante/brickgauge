import Foundation

/// Runs `work` and gives up after some seconds, even when the work never answers: a completion of
/// the SDK can get lost with the radio link.
@MainActor
func within<Value>(
    _ seconds: TimeInterval, else why: String, _ work: @escaping @MainActor () async throws -> Value
) async throws -> Value {
    let race = Race<Value>()
    let limit = Task { @MainActor in
        try? await Task.sleep(nanoseconds: UInt64(seconds * 1e9))
        guard !Task.isCancelled else { return }
        race.stop(why)
    }
    defer { limit.cancel() }
    return try await race.run(work)
}

/// Work that somebody else can stop. Who waits for it hears at once; the work itself is cancelled and
/// may need a while longer to tidy up.
@MainActor
final class Race<Value> {
    private var continuation: CheckedContinuation<Value, Error>?
    private var work: Task<Void, Never>?

    func run(_ work: @escaping @MainActor () async throws -> Value) async throws -> Value {
        try await withCheckedThrowingContinuation { continuation in
            self.continuation = continuation
            self.work = Task { @MainActor in
                do { self.finish(.success(try await work())) } catch { self.finish(.failure(error)) }
            }
        }
    }

    func stop(_ why: String) {
        finish(.failure(Refusal(why)))
    }

    /// Returns when the work has really ended.
    func ended() async {
        await work?.value
    }

    private func finish(_ result: Result<Value, Error>) {
        guard let continuation else { return }
        self.continuation = nil
        work?.cancel()
        continuation.resume(with: result)
    }
}
