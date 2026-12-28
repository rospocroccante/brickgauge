import Foundation
import Security

/// Where the key stays between two starts of the app.
protocol KeyStore {
    func load() -> PairingKey?
    /// Replaces the key before. Returns false when the old state remains.
    func save(_ key: PairingKey) -> Bool
}

/// The Keychain of this iPhone. The key does not go into backups or to other devices.
struct Keychain: KeyStore {
    private let item: [CFString: Any] = [
        kSecClass: kSecClassGenericPassword,
        kSecAttrService: "brickgauge",
        kSecAttrAccount: "key of the Mac",
    ]

    func load() -> PairingKey? {
        var query = item
        query[kSecReturnData] = true
        var found: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &found) == errSecSuccess else { return nil }
        return (found as? Data).flatMap(PairingKey.init(bytes:))
    }

    func save(_ key: PairingKey) -> Bool {
        let content: [CFString: Any] = [
            kSecValueData: key.bytes,
            kSecAttrAccessible: kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
        ]
        let status = SecItemUpdate(item as CFDictionary, content as CFDictionary)
        guard status == errSecItemNotFound else { return status == errSecSuccess }
        return SecItemAdd(item.merging(content) { $1 } as CFDictionary, nil) == errSecSuccess
    }
}
