/// What a person may say when the aircraft does not. Without it a drone that never answers could not
/// fly again.
enum ByHand {
    case restart, signalLost

    var words: String {
        switch self {
        case .restart: return "I switched the drone off and on"
        case .signalLost: return "Signal lost is set to hover in DJI Fly"
        }
    }
}
