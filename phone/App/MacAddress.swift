import Foundation
import Network

/// The address of the Mac as a person types it: a name or a number, with or without a port.
struct MacAddress: Equatable {
    static let usualPort: UInt16 = 5600
    /// Where the address typed by hand is remembered.
    static let storeKey = "address of the Mac"

    let host: String
    let port: UInt16

    init?(_ text: String) {
        var host = text.trimmingCharacters(in: .whitespacesAndNewlines)
        var port = MacAddress.usualPort
        let parts = host.split(separator: ":", omittingEmptySubsequences: false)
        if host.hasPrefix("["), let end = host.firstIndex(of: "]") {
            let rest = host[host.index(after: end)...]
            if !rest.isEmpty {
                guard rest.first == ":", let number = UInt16(rest.dropFirst()) else { return nil }
                port = number
            }
            host = String(host[host.index(after: host.startIndex)..<end])
        } else if parts.count == 2 {
            guard let number = UInt16(parts[1]) else { return nil }
            host = String(parts[0])
            port = number
        }
        guard !host.isEmpty, port > 0, !host.contains(where: \.isWhitespace) else { return nil }
        self.host = host
        self.port = port
    }

    var endpoint: NWEndpoint? {
        NWEndpoint.Port(rawValue: port).map { .hostPort(host: NWEndpoint.Host(host), port: $0) }
    }
}
