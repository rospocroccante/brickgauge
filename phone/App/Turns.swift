/// Several programs can announce themselves as the Mac. The app tries one after the other, so that one
/// without the key cannot keep it from the right one.
struct Turns<Place: Equatable> {
    private var places: [Place] = []
    private(set) var current: Place?

    /// Stays with the current place while it is still there.
    mutating func found(_ places: [Place]) {
        self.places = places
        if let current, places.contains(current) { return }
        current = places.first
    }

    /// To be called when the current place could not be reached. A connection that worked and was lost
    /// is no reason to go elsewhere.
    mutating func failed() {
        guard let current, let index = places.firstIndex(of: current) else { return }
        self.current = places[(index + 1) % places.count]
    }
}
