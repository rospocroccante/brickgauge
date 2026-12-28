import Network
import XCTest
@testable import Brickgauge

/// A Mac on the loopback interface: listens on a free port, keeps what it receives.
@MainActor
final class FakeMac {
    private let listener: NWListener
    private var connection: NWConnection?
    private var reader = MessageReader()
    private(set) var received: [Message] = []
    /// Everybody who came, and those who had the key.
    private(set) var arrivals = 0
    private(set) var connections = 0
    private var guests: [NWConnection] = []

    /// Like the program on the Mac, this side takes nothing but the shared key either.
    init(port: UInt16 = 0, key: PairingKey = .test) throws {
        let parameters = Secured.parameters(key: key, tcp: NWProtocolTCP.Options())
        parameters.allowLocalEndpointReuse = true
        listener = try NWListener(using: parameters, on: NWEndpoint.Port(rawValue: port) ?? .any)
        listener.newConnectionHandler = { [weak self] new in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.arrivals += 1
                new.stateUpdateHandler = { [weak self] state in
                    MainActor.assumeIsolated {
                        guard let self, case .ready = state else { return }
                        self.connections += 1
                        self.connection = new
                        self.reader = MessageReader()
                        self.receive(new)
                    }
                }
                self.guests.append(new)
                new.start(queue: .main)
            }
        }
        listener.start(queue: .main)
    }

    var address: MacAddress? {
        listener.port.flatMap { $0.rawValue == 0 ? nil : MacAddress("127.0.0.1:\($0.rawValue)") }
    }

    func send(_ kind: Character, _ json: String) {
        send(Message(kind, Data(json.utf8)).bytes)
    }

    func send(_ bytes: Data) {
        connection?.send(content: bytes, completion: .contentProcessed { _ in })
    }

    func hangUp() {
        guests.forEach { $0.cancel() }
        guests = []
        connection = nil
    }

    func close() {
        hangUp()
        listener.cancel()
    }

    func objects(_ kind: Character) -> [[String: Any]] {
        received.filter { $0.kind == kind.asciiValue }.compactMap {
            try? JSONSerialization.jsonObject(with: $0.body) as? [String: Any]
        }
    }

    func answer(_ id: Int) -> [String: Any]? {
        objects("A").first { $0["id"] as? Int == id }
    }

    private func receive(_ connection: NWConnection) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, ended, error in
            MainActor.assumeIsolated {
                guard let self, self.connection === connection else { return }
                if let data, let messages = try? self.reader.read(data) { self.received += messages }
                if !ended, error == nil { self.receive(connection) }
            }
        }
    }
}

extension PairingKey {
    static let test = PairingKey(filledWith: 7)
    static let other = PairingKey(filledWith: 8)

    private init(filledWith byte: UInt8) {
        guard let key = PairingKey(bytes: Data(repeating: byte, count: PairingKey.length)) else { fatalError() }
        self = key
    }
}

@MainActor
extension XCTestCase {
    func wait(
        _ what: String, for seconds: TimeInterval = 5, line: UInt = #line, until isTrue: @escaping @MainActor () -> Bool
    ) async throws {
        let end = Clock.now + seconds
        while !isTrue() {
            if Clock.now > end { return XCTFail("waited too long for: \(what)", line: line) }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
    }
}
