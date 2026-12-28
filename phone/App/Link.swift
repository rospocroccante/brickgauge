import Foundation
import Network

/// The connection to the Mac, secured with the key from pairing. Without a key it does nothing. It looks for the Mac with Bonjour, or uses the address typed by
/// hand, and tries again every second for as long as the app runs. Everything happens on the main queue.
@MainActor
final class Link {
    enum Status: Equatable {
        case notPaired
        /// The Mac with this name did not have the key.
        case refused(String)
        case looking
        case connecting(String)
        case connected(String)
    }

    private static let retryAfter = 1.0
    private static let patience = 5.0
    /// More states than this waiting to leave means that the network is behind: newer ones will do.
    private static let mostWaitingStates = 5

    var onStatus: ((Status) -> Void)?
    var onMessage: ((MacMessage) -> Void)?
    private(set) var status: Status {
        didSet { if status != oldValue { onStatus?(status) } }
    }
    /// Changes with every connection, so that an answer never reaches a program that did not ask.
    private(set) var session = 0

    private let hello: Message
    private var key: PairingKey?
    private var address: MacAddress?
    private var browser: NWBrowser?
    private var turns = Turns<NWEndpoint>()
    private var connection: NWConnection?
    private var reader = MessageReader()
    private var attempt = 0
    private var running = false
    private var videoIsLeaving = false
    private var waitingStates = 0

    init(hello: Message, key: PairingKey?) {
        self.hello = hello
        self.key = key
        status = key == nil ? .notPaired : .looking
    }

    var isConnected: Bool {
        if case .connected = status { return true }
        return false
    }

    /// The new key replaces the one before, and so does the connection.
    func pair(with key: PairingKey) {
        self.key = key
        if running { start(address: address) } else { drop() }
    }

    /// Nil means: look for the Mac with Bonjour.
    func start(address: MacAddress?) {
        running = true
        self.address = address
        browser?.cancel()
        browser = nil
        turns = Turns()
        guard key != nil else { return drop() }
        if address == nil { browse() }
        connect()
    }

    func stop() {
        running = false
        browser?.cancel()
        browser = nil
        drop()
    }

    // MARK: Sending

    func send(_ message: Message) {
        guard isConnected else { return }
        connection?.send(content: message.bytes, completion: .contentProcessed { _ in })
    }

    func sendState(_ message: Message) {
        guard isConnected, waitingStates < Link.mostWaitingStates, let connection else { return }
        waitingStates += 1
        connection.send(content: message.bytes, completion: .contentProcessed { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.connection === connection else { return }
                self.waitingStates -= 1
            }
        })
    }

    /// Returns false when the frame was dropped because the one before has not left yet.
    @discardableResult
    func sendVideo(_ message: Message) -> Bool {
        guard isConnected, !videoIsLeaving, let connection else { return false }
        videoIsLeaving = true
        connection.send(content: message.bytes, completion: .contentProcessed { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.connection === connection else { return }
                self.videoIsLeaving = false
            }
        })
        return true
    }

    /// Waits until the file has left, so that only one photo at a time is in memory.
    func sendFile(_ message: Message) async -> Bool {
        guard isConnected, let connection else { return false }
        return await withCheckedContinuation { done in
            connection.send(content: message.bytes, completion: .contentProcessed { error in
                done.resume(returning: error == nil)
            })
        }
    }

    // MARK: Finding the Mac

    private func browse() {
        let browser = NWBrowser(for: .bonjour(type: "_brickgauge._tcp", domain: nil), using: .tcp)
        browser.browseResultsChangedHandler = { [weak self] results, _ in
            MainActor.assumeIsolated {
                guard let self, self.browser === browser else { return }
                self.turns.found(results.map(\.endpoint).sorted { "\($0)" < "\($1)" })
                if self.connection == nil { self.connect() }
            }
        }
        browser.stateUpdateHandler = { [weak self] state in
            MainActor.assumeIsolated {
                guard case .failed = state, let self, self.browser === browser else { return }
                browser.cancel()
                self.after(Link.retryAfter) {
                    guard self.running, self.browser === browser else { return }
                    self.browse()
                }
            }
        }
        self.browser = browser
        browser.start(queue: .main)
    }

    // MARK: Connecting

    private func connect() {
        drop()
        guard running, let key else { return }
        guard let endpoint = address == nil ? turns.current : address?.endpoint else { return }
        attempt += 1
        let current = attempt

        let connection = NWConnection(to: endpoint, using: Secured.parameters(key: key, tcp: Link.tcp))
        self.connection = connection
        status = .connecting(Link.name(of: endpoint))
        connection.stateUpdateHandler = { [weak self] state in
            MainActor.assumeIsolated {
                guard let self, self.connection === connection else { return }
                switch state {
                case .ready: self.connected(connection, to: endpoint)
                case .waiting(.tls), .failed(.tls):
                    let wasConnected = self.isConnected
                    self.connectionLost()
                    if !wasConnected { self.status = .refused(Link.name(of: endpoint)) }
                case .waiting, .failed, .cancelled: self.connectionLost()
                default: break
                }
            }
        }
        connection.start(queue: .main)
        after(Link.patience) { [weak self] in
            guard let self, self.attempt == current, !self.isConnected else { return }
            self.connectionLost()
        }
    }

    private func connected(_ connection: NWConnection, to endpoint: NWEndpoint) {
        guard !isConnected else { return }
        guard Secured.isSecured(connection) else { return connectionLost() }
        session += 1
        reader = MessageReader()
        videoIsLeaving = false
        waitingStates = 0
        status = .connected(Link.name(of: endpoint))
        send(hello)
        receive(from: connection)
    }

    private func receive(from connection: NWConnection) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [weak self] data, _, ended, error in
            MainActor.assumeIsolated {
                guard let self, self.connection === connection else { return }
                if let data {
                    guard let messages = try? self.reader.read(data) else { return self.connectionLost() }
                    for message in messages.compactMap(MacMessage.init) { self.onMessage?(message) }
                }
                if ended || error != nil { return self.connectionLost() }
                self.receive(from: connection)
            }
        }
    }

    private func connectionLost() {
        if !isConnected { turns.failed() }
        drop()
        let current = attempt
        after(Link.retryAfter) { [weak self] in
            guard let self, self.attempt == current, self.connection == nil else { return }
            self.connect()
        }
    }

    private func drop() {
        let old = connection
        connection = nil
        old?.stateUpdateHandler = nil
        old?.cancel()
        status = key == nil ? .notPaired : .looking
    }

    private func after(_ delay: TimeInterval, _ work: @escaping @MainActor () -> Void) {
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
            MainActor.assumeIsolated { work() }
        }
    }

    /// The keepalive notices a Mac that went away without a word, for example out of Wi-Fi range.
    private static var tcp: NWProtocolTCP.Options {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        tcp.enableKeepalive = true
        tcp.keepaliveIdle = 2
        tcp.keepaliveInterval = 1
        tcp.keepaliveCount = 3
        tcp.connectionDropTime = 5
        return tcp
    }

    private static func name(of endpoint: NWEndpoint) -> String {
        switch endpoint {
        case let .service(name, _, _, _): return name
        case let .hostPort(host, port) where port.rawValue == MacAddress.usualPort: return "\(host)"
        default: return "\(endpoint)"
        }
    }
}
