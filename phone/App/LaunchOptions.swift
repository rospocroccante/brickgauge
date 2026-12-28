/// `-pretend`, `-arm`, `-key` with 43 characters, `-view` with a folder, and `-mac 127.0.0.1` or, for
/// another port, `-mac 127.0.0.1:5601`.
struct LaunchOptions: Equatable {
    var pretend = false
    /// Works with the pretend aircraft only: see `Guard`.
    var arm = false
    var mac: MacAddress?
    /// As typed. Works with the pretend aircraft only: see `Pairing.firstKey`.
    var key: String?
    /// A folder with `live.jpg` and `photo.jpg` for the pretend aircraft.
    var view: String?

    init(_ arguments: [String]) {
        pretend = arguments.contains("-pretend")
        arm = arguments.contains("-arm")
        func value(after name: String) -> String? {
            guard let place = arguments.firstIndex(of: name), place + 1 < arguments.count else { return nil }
            return arguments[place + 1]
        }
        mac = value(after: "-mac").flatMap(MacAddress.init)
        key = value(after: "-key")
        view = value(after: "-view")
    }
}
