import Foundation

/// The messages the phone sends to the Mac.
extension Message {
    /// The aircraft is often not known yet when the Mac connects, so its name comes with every state.
    static func hello(pretend: Bool) -> Message {
        json("H", ["protocol": 1, "aircraft": NSNull(), "pretend": pretend])
    }

    /// `notice` is not about letting go: it says for example that a setting could not be changed.
    static func state(
        _ state: AircraftState, at now: TimeInterval, armed: Bool, control: Bool, landing: Bool, letGo: String?,
        notice: String?
    ) -> Message {
        json("S", [
            "time": now,
            "aircraft": state.model ?? NSNull(),
            "connected": state.connected,
            "armed": armed,
            "control": control,
            "landing": landing,
            "motors": state.motors,
            "flying": state.flying,
            "height": finite(state.height),
            "heading": finite(state.heading),
            "velocity": state.velocity.map(finite),
            "gimbal": finite(state.gimbal),
            "battery": state.battery ?? 0,
            "low_battery": state.lowBattery,
            "satellites": state.satellites,
            "gps": state.gps,
            "vision": state.vision,
            "photos_left": state.photosLeft ?? -1,
            "camera_busy": state.cameraBusy,
            "mode": state.mode,
            "rehearsal": state.rehearsal,
            "place": state.place.map { $0.map(finite) } ?? NSNull(),
            "let_go": letGo ?? NSNull(),
            "notice": notice ?? NSNull(),
        ])
    }

    static func video(_ jpeg: Data, at time: TimeInterval) -> Message {
        var body = Data(capacity: jpeg.count + 8)
        body.append(bigEndian: time.bitPattern)
        body.append(jpeg)
        return Message("V", body)
    }

    static func answer(_ id: Int, why: String?, adding extra: [String: Any] = [:]) -> Message {
        var object = extra
        object["id"] = id
        object["ok"] = why == nil
        object["why"] = why ?? NSNull()
        return json("A", object)
    }

    /// Nil when the name does not fit in two bytes of length.
    static func file(named name: String, _ bytes: Data) -> Message? {
        let encoded = Data(name.utf8)
        guard let length = UInt16(exactly: encoded.count) else { return nil }
        var body = Data(capacity: bytes.count + encoded.count + 2)
        body.append(bigEndian: length)
        body.append(encoded)
        body.append(bytes)
        return Message("F", body)
    }

    private static func json(_ kind: Character, _ object: [String: Any]) -> Message {
        let valid = JSONSerialization.isValidJSONObject(object)
        let body = valid ? try? JSONSerialization.data(withJSONObject: object, options: .sortedKeys) : nil
        return Message(kind, body ?? Data("{}".utf8))
    }

    /// JSON has no word for a number that is not finite.
    private static func finite(_ number: Double) -> Double {
        number.isFinite ? number : 0
    }
}
