import Foundation

/// The messages the Mac sends to the phone.
enum MacMessage: Equatable {
    case velocity(Velocity)
    case order(Order)

    /// Nil for kinds this app does not know and for orders without an id to answer to.
    init?(_ message: Message) {
        switch message.kind {
        case UInt8(ascii: "M"): self = .velocity(Velocity(json: message.body))
        case UInt8(ascii: "O"):
            guard let order = Order(json: message.body) else { return nil }
            self = .order(order)
        default: return nil
        }
    }
}

struct Order: Equatable {
    enum Work: Equatable {
        case prepare, takeoff, land, photo, release
        case fetch(names: [String])
        case rehearse(on: Bool)
        case unknown(String)
    }

    let id: Int
    let work: Work

    init(id: Int, work: Work) {
        self.id = id
        self.work = work
    }

    fileprivate init?(json: Data) {
        guard let object = try? JSONSerialization.jsonObject(with: json) as? [String: Any],
              let id = object["id"] as? Int else { return nil }
        self.id = id
        let name = object["do"] as? String ?? ""
        switch name {
        case "prepare": work = .prepare
        case "takeoff": work = .takeoff
        case "land": work = .land
        case "photo": work = .photo
        case "release": work = .release
        case "fetch":
            guard let names = object["names"] as? [String] else { fallthrough }
            work = .fetch(names: names)
        case "rehearse":
            guard let on = object["on"] as? Bool else { fallthrough }
            work = .rehearse(on: on)
        default: work = .unknown(name)
        }
    }
}

private extension Velocity {
    struct Wire: Decodable {
        let forward, right, up, turn: Double
    }

    /// Python writes NaN and Infinity into JSON. They must reach `Guard`, which makes the message
    /// zero, and so must a message that makes no sense at all.
    init(json: Data) {
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        guard let wire = try? decoder.decode(Wire.self, from: json) else {
            self.init(forward: .nan)
            return
        }
        self.init(forward: wire.forward, right: wire.right, up: wire.up, turn: wire.turn)
    }
}
