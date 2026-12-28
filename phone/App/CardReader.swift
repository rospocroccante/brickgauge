import Foundation

/// A file as the card lists it.
struct CardFile {
    let name: String
    let size: Int64
    /// The camera's own words, which sort by time.
    let created: String
    /// What came over the air, whole or not.
    let contents: @MainActor () async -> Data?
}

/// The card while it is in the aircraft. The camera has to leave its photo mode to read it.
@MainActor
protocol PhotoCard: AnyObject {
    /// When the camera last took or stored a photo.
    var lastPhoto: TimeInterval? { get }
    func openCard() async throws
    func cardFiles(within limit: TimeInterval) async throws -> [CardFile]
    func closeCard() async
}

struct Fetched: Equatable {
    var missing: [String]
    /// Set when the card could not be read at all, so that asking again is of no use.
    var why: String?
}

/// Reads photos from the card over the air. The Mini 2 often gives a false list, with a single
/// `DJI_0000.jpg` or with empty files, and its downloads can break off. Opening the card again
/// sometimes helps.
@MainActor
struct CardReader {
    static let rest = 10.0
    static let pause = 3.0
    static let tries = 3
    /// For all the lists together: a card with hundreds of files takes its time.
    static let limit = 900.0

    let card: PhotoCard
    var clock: () -> TimeInterval = { Clock.now }
    var wait: (TimeInterval) async throws -> Void = { try await Task.sleep(nanoseconds: UInt64($0 * 1e9)) }

    func fetch(_ names: [String], each: (String, Data) async -> Bool) async throws -> Fetched {
        guard !names.isEmpty else { return Fetched(missing: []) }
        let end = clock() + CardReader.limit
        var reason = ""
        for attempt in 0..<CardReader.tries where clock() < end {
            if attempt > 0 { try await wait(CardReader.pause) }
            while let last = card.lastPhoto, clock() - last < CardReader.rest {
                try await wait(CardReader.rest - (clock() - last))
            }
            try Task.checkCancellation()
            do {
                try await card.openCard()
                let files = CardReader.find(names, in: try await card.cardFiles(within: end - clock()))
                if !files.isEmpty {
                    let missing = try await handOver(names, files, each)
                    await card.closeCard()
                    return Fetched(missing: missing)
                }
                reason = ""
            } catch let refusal as Refusal {
                reason = " (\(refusal.why))"
            } catch {
                await card.closeCard()
                throw error
            }
            await card.closeCard()
        }
        return Fetched(
            missing: names, why: "The drone gives no true list of its photos: take them from the card\(reason)")
    }

    private func handOver(
        _ names: [String], _ files: [String: CardFile], _ each: (String, Data) async -> Bool
    ) async throws -> [String] {
        var missing: [String] = []
        for name in names {
            var isThere = false
            if let file = files[name], let bytes = try await download(file) {
                isThere = await each(name, bytes)
            }
            if !isThere { missing.append(name) }
        }
        return missing
    }

    private func download(_ file: CardFile) async throws -> Data? {
        for _ in 0..<2 {
            try Task.checkCancellation()
            let bytes = await file.contents()
            try Task.checkCancellation()
            if let bytes, CardReader.isWhole(bytes, file) { return bytes }
        }
        return nil
    }

    /// Empty when the list is false. Numbers start again after 9999, so the newest of a name is the one.
    static func find(_ names: [String], in files: [CardFile]) -> [String: CardFile] {
        guard files.contains(where: { $0.size > 0 && $0.name.lowercased() != "dji_0000.jpg" }) else { return [:] }
        var found: [String: CardFile] = [:]
        for name in names {
            found[name] = files
                .filter { $0.name.lowercased() == name.lowercased() }
                .max { $0.created < $1.created }
        }
        return found
    }

    /// The size is what counts, if the list gives one. DJI may write more after the end mark of a JPEG,
    /// such as a second small picture, so the mark only has to be somewhere near the end.
    static func isWhole(_ bytes: Data, _ file: CardFile) -> Bool {
        guard !bytes.isEmpty, file.size <= 0 || bytes.count == file.size else { return false }
        return !PhotoName.isJPG(file.name) || bytes.suffix(1 << 16).range(of: Data([0xFF, 0xD9])) != nil
    }
}
