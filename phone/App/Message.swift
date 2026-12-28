import Foundation

/// One message on the wire: a letter, the length in four bytes big endian, the body.
struct Message: Equatable {
    static let longestBody = 64 * 1024 * 1024

    let kind: UInt8
    let body: Data

    init(_ kind: Character, _ body: Data) {
        self.kind = kind.asciiValue ?? 0
        self.body = body
    }

    fileprivate init(kind: UInt8, body: Data) {
        self.kind = kind
        self.body = body
    }

    var bytes: Data {
        var data = Data([kind])
        data.append(bigEndian: UInt32(body.count))
        data.append(body)
        return data
    }
}

/// Puts messages together from a stream that may be cut anywhere.
struct MessageReader {
    struct TooLong: Error {}

    private var pending = Data()

    mutating func read(_ data: Data) throws -> [Message] {
        pending.append(data)
        var messages: [Message] = []
        var start = pending.startIndex
        while pending.endIndex - start >= 5 {
            let length = pending[(start + 1)..<(start + 5)].reduce(0) { $0 << 8 | Int($1) }
            guard length <= Message.longestBody else { throw TooLong() }
            let end = start + 5 + length
            guard pending.endIndex >= end else { break }
            messages.append(Message(kind: pending[start], body: Data(pending[(start + 5)..<end])))
            start = end
        }
        pending = Data(pending[start...])
        return messages
    }
}

extension Data {
    mutating func append<Number: FixedWidthInteger>(bigEndian number: Number) {
        Swift.withUnsafeBytes(of: number.bigEndian) { append(contentsOf: $0) }
    }
}
