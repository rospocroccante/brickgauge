import Foundation

/// Where DJI's simulator says the aircraft is, as north, east, up. DJI's header calls X east and Y
/// north, other people found the opposite on this aircraft, so the latitude and longitude, which have
/// no such doubt, settle it as soon as the aircraft has moved a little.
struct SimulatorPlace {
    private static let metresPerDegree = 111_320.0
    private static let clearDifference = 0.3

    /// Where the app first heard of the simulator. X and Y are not zero there when the app is opened
    /// again in the middle of a rehearsal.
    private var start: (latitude: Double, longitude: Double, x: Double, y: Double)?
    private var xIsNorth = true

    mutating func place(x: Double, y: Double, z: Double, latitude: Double, longitude: Double) -> [Double] {
        if latitude.isFinite, longitude.isFinite, latitude != 0 || longitude != 0 {
            let start = self.start ?? (latitude, longitude, x, y)
            self.start = start
            let north = (latitude - start.latitude) * SimulatorPlace.metresPerDegree
            let east = (longitude - start.longitude) * SimulatorPlace.metresPerDegree
                * cos(start.latitude * .pi / 180)
            let errorIfNorth = hypot(x - start.x - north, y - start.y - east)
            let errorIfEast = hypot(y - start.y - north, x - start.x - east)
            if abs(errorIfNorth - errorIfEast) > SimulatorPlace.clearDifference {
                xIsNorth = errorIfNorth < errorIfEast
            }
        }
        return xIsNorth ? [x, y, -z] : [y, x, -z]
    }
}
