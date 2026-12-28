import Foundation
import Network

/// TLS 1.2 with the shared key and nothing else: no certificate is ever good enough.
enum Secured {
    static let identity = "brickgauge"
    private static let suite = tls_ciphersuite_t(rawValue: UInt16(TLS_PSK_WITH_AES_128_GCM_SHA256))

    static func parameters(key: PairingKey, tcp: NWProtocolTCP.Options) -> NWParameters {
        let tls = NWProtocolTLS.Options()
        let options = tls.securityProtocolOptions
        sec_protocol_options_set_min_tls_protocol_version(options, .TLSv12)
        sec_protocol_options_set_max_tls_protocol_version(options, .TLSv12)
        sec_protocol_options_add_pre_shared_key(options, dispatch(key.bytes), dispatch(Data(identity.utf8)))
        if let suite { sec_protocol_options_append_tls_ciphersuite(options, suite) }
        // A session from before must not outlive the key it was made with.
        sec_protocol_options_set_tls_resumption_enabled(options, false)
        sec_protocol_options_set_tls_tickets_enabled(options, false)
        // Called only when the other side offers a certificate instead of the key.
        sec_protocol_options_set_verify_block(options, { _, _, answer in answer(false) }, .main)
        let parameters = NWParameters(tls: tls, tcp: tcp)
        parameters.prohibitedInterfaceTypes = [.cellular]
        return parameters
    }

    static func isSecured(_ connection: NWConnection) -> Bool {
        guard let suite, let tls = connection.metadata(definition: NWProtocolTLS.definition)
            as? NWProtocolTLS.Metadata else { return false }
        return sec_protocol_metadata_get_negotiated_tls_ciphersuite(tls.securityProtocolMetadata) == suite
    }

    private static func dispatch(_ data: Data) -> __DispatchData {
        data.withUnsafeBytes { DispatchData(bytes: $0) } as __DispatchData
    }
}
