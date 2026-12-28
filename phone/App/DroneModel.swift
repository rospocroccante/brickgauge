/// This app flies the Mini 2 and no other aircraft, because nobody has tried another.
enum DroneModel {
    /// Why an aircraft must not fly with this app, nil when it may. `name` is what the SDK calls it.
    static func refusal(of name: String?, isMini2: Bool) -> String? {
        guard let name else { return "The aircraft has not said which model it is" }
        return isMini2 ? nil : "This app does not fly the \(name), only the Mini 2"
    }
}

enum PhotoName {
    /// With JPEG plus RAW the camera writes a DNG beside each JPG and announces both.
    static func isJPG(_ name: String) -> Bool {
        name.lowercased().hasSuffix(".jpg")
    }
}
