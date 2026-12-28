import Foundation

/// The secret that this phone and one Mac share. Whoever knows it can steer the drone, so it never
/// shows itself in a log or a message.
struct PairingKey: Equatable, CustomStringConvertible, CustomReflectable {
    static let length = 32

    let bytes: Data
    var description: String { "a pairing key" }
    var customMirror: Mirror { Mirror(self, children: []) }

    init?(bytes: Data) {
        guard bytes.count == PairingKey.length else { return nil }
        self.bytes = bytes
    }

    /// 43 characters of base64url without padding. Only the one spelling that the Mac writes will do.
    init?(text: String) {
        let ordinary = text.replacingOccurrences(of: "-", with: "+").replacingOccurrences(of: "_", with: "/")
        guard text.utf8.count == 43, let bytes = Data(base64Encoded: ordinary + "="),
              PairingKey.text(of: bytes) == text else { return nil }
        self.init(bytes: bytes)
    }

    /// Reads `brickgauge://pair?key=...`, the link in the Mac's QR code.
    init?(link: URL) {
        guard let parts = URLComponents(url: link, resolvingAgainstBaseURL: false),
              parts.scheme?.lowercased() == "brickgauge", parts.host == "pair", parts.path.isEmpty,
              let items = parts.queryItems, items.count == 1, items[0].name == "key",
              let text = items[0].value else { return nil }
        self.init(text: text)
    }

    private static func text(of bytes: Data) -> String {
        bytes.base64EncodedString().replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "=", with: "")
    }
}
