//
//  GeoLabelViewModel.swift
//  visor-please-work
//
//  Created by william on 11/10/25.
//

import Foundation
import CoreLocation
import Combine
import SwiftUI

// MARK: - Model

struct POI: Identifiable, Decodable {
    let id = UUID()
    let lat: Double
    let lon: Double
    let labels: [String]

    // Optional timestamp from JSONL (e.g., "2025-11-02T23:35:17.999Z")
    let tUTC: Date?

    // Filled after loading by computing from consecutive timestamps
    var headingDeg: Double?

    enum CodingKeys: String, CodingKey {
        case lat, lon, labels
        case t_utc
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        lat = try c.decode(Double.self, forKey: .lat)
        lon = try c.decode(Double.self, forKey: .lon)
        labels = (try? c.decode([String].self, forKey: .labels)) ?? []

        if let ts = try? c.decode(String.self, forKey: .t_utc) {
            let fmt = ISO8601DateFormatter()
            fmt.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
            tUTC = fmt.date(from: ts) ?? ISO8601DateFormatter().date(from: ts)
        } else {
            tUTC = nil
        }
        headingDeg = nil
    }

    var coordinate: CLLocationCoordinate2D {
        CLLocationCoordinate2D(latitude: lat, longitude: lon)
    }
}

// MARK: - Loader (JSONL in app bundle)

enum POILoader {
    static func loadJSONL(named resource: String) -> [POI] {
        guard let url = Bundle.main.url(forResource: resource, withExtension: "jsonl") else {
            print("❌ Could not find \(resource).jsonl in bundle")
            return []
        }
        do {
            let raw = try String(contentsOf: url, encoding: .utf8)
            var results: [POI] = []
            let decoder = JSONDecoder()
            for line in raw.components(separatedBy: .newlines) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }
                if let data = trimmed.data(using: .utf8),
                   let poi = try? decoder.decode(POI.self, from: data) {
                    results.append(poi)
                }
            }
            return results
        } catch {
            print("❌ Error reading JSONL: \(error)")
            return []
        }
    }
}

// MARK: - ViewModel

final class GeoLabelViewModel: NSObject, ObservableObject, CLLocationManagerDelegate {
    // Tunables
    private let distanceThresholdMeters: CLLocationDistance = 5.0
    private let headingToleranceDeg: CLLocationDirection = 90.0
    private let minDistanceForUserHeading: CLLocationDistance = 1.5 // meters to accept a new user-heading sample

    // State
    @Published var activeLabels: [String] = []
    @Published var debugText: String = "…"

    private let manager = CLLocationManager()
    private var pois: [POI] = []

    // User-heading from consecutive GPS points
    private var lastUserLocForHeading: CLLocation?
    private var userHeadingFromTrack: CLLocationDirection?

    // Raw and smoothed anchors for outlier filtering + adaptive smoothing
    private var lastRawLoc: CLLocation?
    private var lastSmoothedLoc: CLLocation?

    // Outlier thresholds and smoothing params
    private let maxHorizAcc: CLLocationAccuracy = 50.0   // meters; drop very imprecise fixes
    private let maxJumpSpeed: CLLocationSpeed = 60.0      // m/s; drop impossible teleports
    private let minDtForSpeed: TimeInterval = 0.2         // seconds; ignore near-simultaneous fixes

    // Adaptive EMA parameters: more smoothing when slow, less when fast
    private let minAlpha: Double = 0.15
    private let maxAlpha: Double = 0.85
    private let speedRef: CLLocationSpeed = 12.0          // m/s (~27 mph) where alpha ~ mid

    // Weighted smoothing over recent GPS samples (newest gets highest weight)
    private let smoothingWindowSize = 5
    private var recentUserLocs: [CLLocation] = []

    func start() {
        // Load and preprocess POIs
        var loaded = POILoader.loadJSONL(named: "poi")
        loaded = dedupPOIs(loaded, places: 7)                   // collapse near-identical coords (optional)
        loaded = computePOIHeadings(loaded)                     // ← compute heading from consecutive timestamps
        self.pois = loaded

        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBestForNavigation
        manager.activityType = .automotiveNavigation
        manager.pausesLocationUpdatesAutomatically = false
        manager.distanceFilter = kCLDistanceFilterNone

        manager.requestWhenInUseAuthorization()
        manager.startUpdatingLocation()
        // We intentionally ignore compass heading; we derive heading from consecutive GPS points.
    }

    // MARK: CLLocationManagerDelegate

    func locationManager(_ manager: CLLocationManager, didChangeAuthorization status: CLAuthorizationStatus) {
        if status == .authorizedWhenInUse || status == .authorizedAlways {
            manager.startUpdatingLocation()
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let loc = locations.last else { return }

        // --- Outlier rejection against previous raw fix ---
        if let prevRaw = lastRawLoc {
            // Discard overly imprecise fixes
            if loc.horizontalAccuracy < 0 || loc.horizontalAccuracy > maxHorizAcc {
                print("⚠️ drop fix (accuracy=\(loc.horizontalAccuracy)m)")
                return
            }

            let dt = loc.timestamp.timeIntervalSince(prevRaw.timestamp)
            if dt <= 0 || dt < minDtForSpeed {
                // ignore zero/negative or too-rapid updates
                return
            }

            let dist = loc.distance(from: prevRaw)
            let spd  = dist / dt
            if spd > maxJumpSpeed {
                print("⚠️ drop fix (teleport \(String(format: "%.1f", spd)) m/s, dist=\(String(format: "%.1f", dist))m, dt=\(String(format: "%.2f", dt))s)")
                return
            }
        }

        // Accept this raw fix
        lastRawLoc = loc

        // --- Adaptive exponential smoothing (low lag at higher speed) ---
        let smLoc = computeAdaptiveSmoothedLocation(current: loc, previous: lastSmoothedLoc)
        lastSmoothedLoc = smLoc

        // Update user track-based heading from consecutive *smoothed* points
        if let prev = lastUserLocForHeading {
            let d = smLoc.distance(from: prev)
            if d >= minDistanceForUserHeading {
                userHeadingFromTrack = bearingDegrees(from: prev.coordinate, to: smLoc.coordinate)
                lastUserLocForHeading = smLoc
            }
            // If too close, keep last heading; don't update anchor
        } else {
            lastUserLocForHeading = smLoc // seed with first smoothed fix
        }

        // Evaluate using the smoothed location
        evaluate(currentLoc: smLoc)
    }

    // MARK: - Core logic

    private func evaluate(currentLoc loc: CLLocation) {
        // 1) collect nearby POIs
        let nearby = pois.compactMap { poi -> (poi: POI, distance: CLLocationDistance)? in
            let d = CLLocation(latitude: poi.lat, longitude: poi.lon).distance(from: loc)
            return d <= distanceThresholdMeters ? (poi, d) : nil
        }.sorted { $0.distance < $1.distance }

        guard let candidate = nearby.first else {
            activeLabels = []
            debugText = "No points within \(Int(distanceThresholdMeters)) m"
            return
        }

        // 2) we need both user heading and POI heading (from track)
        guard let userH = userHeadingFromTrack else {
            activeLabels = []
            debugText = "Need more movement to estimate heading…"
            return
        }
        guard let poiH = candidate.poi.headingDeg else {
            activeLabels = []
            debugText = "POI has no derived heading (insufficient data in JSONL)."
            return
        }

        // 3) heading agreement check (user vs POI travel direction)
        let delta = angleDiffDegrees(userH, poiH)
        if delta <= headingToleranceDeg {
            activeLabels = candidate.poi.labels
            debugText = """
            MATCH nearest @ \(String(format: "%.1f", candidate.distance)) m
            userH=\(String(format: "%.0f", userH))°  poiH=\(String(format: "%.0f", poiH))°  Δ=\(String(format: "%.0f", delta))° ≤ \(Int(headingToleranceDeg))°
            """
            logMatch(poi: candidate.poi,
                     distance: candidate.distance,
                     userHeading: userH,
                     poiHeading: poiH,
                     delta: delta)
        } else {
            activeLabels = []
            debugText = """
            Heading off. nearest=\(String(format: "%.1f", candidate.distance)) m
            userH=\(String(format: "%.0f", userH))°  poiH=\(String(format: "%.0f", poiH))°  Δ=\(String(format: "%.0f", delta))° > \(Int(headingToleranceDeg))°
            """
        }
    }

    // MARK: - Helpers

    /// Weighted-average the last N user positions (lat/lon) to reduce jitter/outliers.
    /// Uses causal weights 1..N (oldest=1 ... newest=N) so the newest fix dominates.
    /// Returns a CLLocation carrying through the most recent altitude/accuracy/speed.
    private func computeSmoothedLocation(_ buffer: [CLLocation]) -> CLLocation? {
        guard let latest = buffer.last else { return nil }
        let n = buffer.count
        var sumW = 0.0
        var accLat = 0.0
        var accLon = 0.0

        for (i, p) in buffer.enumerated() {
            let w = Double(i + 1) // 1..n (newest has weight n)
            sumW += w
            accLat += w * p.coordinate.latitude
            accLon += w * p.coordinate.longitude
        }

        let smLat = accLat / sumW
        let smLon = accLon / sumW
        let coord = CLLocationCoordinate2D(latitude: smLat, longitude: smLon)

        return CLLocation(coordinate: coord,
                          altitude: latest.altitude,
                          horizontalAccuracy: latest.horizontalAccuracy,
                          verticalAccuracy: latest.verticalAccuracy,
                          course: latest.course,
                          speed: latest.speed,
                          timestamp: latest.timestamp)
    }

    /// Adaptive exponential smoothing of user location.
    /// Alpha grows with apparent speed so the position stays responsive when moving fast.
    private func computeAdaptiveSmoothedLocation(current: CLLocation,
                                                 previous: CLLocation?) -> CLLocation {
        guard let prevSm = previous else { return current }

        // Estimate apparent speed from previous smoothed -> current raw.
        let dt = max(current.timestamp.timeIntervalSince(prevSm.timestamp), 0.001)
        let v  = current.distance(from: prevSm) / dt

        // Map speed to alpha in [minAlpha, maxAlpha]
        let t = max(0.0, min(1.0, v / speedRef))
        let alpha = minAlpha + (maxAlpha - minAlpha) * t

        // Smooth lat/lon directly (good enough at driving scales)
        let lat = alpha * current.coordinate.latitude  + (1 - alpha) * prevSm.coordinate.latitude
        let lon = alpha * current.coordinate.longitude + (1 - alpha) * prevSm.coordinate.longitude
        let coord = CLLocationCoordinate2D(latitude: lat, longitude: lon)

        return CLLocation(coordinate: coord,
                          altitude: current.altitude,
                          horizontalAccuracy: current.horizontalAccuracy,
                          verticalAccuracy: current.verticalAccuracy,
                          course: current.course,
                          speed: current.speed,
                          timestamp: current.timestamp)
    }

    /// Compute POI heading from consecutive timestamps (forward bearing).
    /// If two consecutive points are identical, falls back to previous distinct neighbor.
    private func computePOIHeadings(_ input: [POI]) -> [POI] {
        guard !input.isEmpty else { return input }
        var pois = input

        // Sort indices by tUTC (nil timestamps keep original order at the end)
        let idxs = pois.indices.sorted { i, j in
            switch (pois[i].tUTC, pois[j].tUTC) {
            case let (a?, b?): return a < b
            case (_?, nil):    return true
            case (nil, _?):    return false
            default:           return i < j
            }
        }

        func coord(_ i: Int) -> CLLocationCoordinate2D { pois[i].coordinate }

        for (k, i) in idxs.enumerated() {
            var heading: Double?

            // try forward neighbor with nonzero displacement
            var m = k + 1
            while m < idxs.count {
                let j = idxs[m]
                if coord(i).latitude != coord(j).latitude || coord(i).longitude != coord(j).longitude {
                    heading = bearingDegrees(from: coord(i), to: coord(j))
                    break
                }
                m += 1
            }

            // fallback to backward neighbor
            if heading == nil, k > 0 {
                var m2 = k - 1
                while true {
                    let j = idxs[m2]
                    if coord(i).latitude != coord(j).latitude || coord(i).longitude != coord(j).longitude {
                        heading = bearingDegrees(from: coord(j), to: coord(i))
                        break
                    }
                    if m2 == 0 { break }
                    m2 -= 1
                }
            }

            pois[i].headingDeg = heading
        }

        return pois
    }

    /// Optional: collapse near-identical coordinates (helps with dense frame-by-frame logs)
    private func dedupPOIs(_ pois: [POI], places: Int) -> [POI] {
        var seen = Set<String>()
        var out: [POI] = []
        out.reserveCapacity(pois.count)
        for var p in pois {
            let la = Double(String(format:"%.*f", places, p.lat)) ?? p.lat
            let lo = Double(String(format:"%.*f", places, p.lon)) ?? p.lon
            let key = "\(la),\(lo),\(p.labels.joined(separator: "|"))"
            if !seen.contains(key) {
                seen.insert(key)
                p = POIProxy.copyWith(p, lat: la, lon: lo)
                out.append(p)
            }
        }
        return out
    }

    // Small trick: since POI is Decodable with let fields, use a proxy to change lat/lon for dedup output.
    private enum POIProxy {
        static func copyWith(_ p: POI, lat: Double? = nil, lon: Double? = nil, heading: Double? = nil) -> POI {
            // rebuild by re-encoding minimal fields we care about
            var copy = POI(lat: p.lat, lon: p.lon, labels: p.labels, tUTC: p.tUTC, headingDeg: p.headingDeg)
            if let lat = lat { copy = POI(lat: lat, lon: copy.lon, labels: copy.labels, tUTC: copy.tUTC, headingDeg: copy.headingDeg) }
            if let lon = lon { copy = POI(lat: copy.lat, lon: lon, labels: copy.labels, tUTC: copy.tUTC, headingDeg: copy.headingDeg) }
            if let heading = heading { copy.headingDeg = heading }
            return copy
        }
    }
}

// Convenience initializer to help POIProxy copy (kept internal to this file)
private extension POI {
    init(lat: Double, lon: Double, labels: [String], tUTC: Date?, headingDeg: Double?) {
        self.lat = lat
        self.lon = lon
        self.labels = labels
        self.tUTC = tUTC
        self.headingDeg = headingDeg
    }
}

// MARK: - Geometry

private func deg2rad(_ d: Double) -> Double { d * .pi / 180.0 }
private func rad2deg(_ r: Double) -> Double { r * 180.0 / .pi }

/// Initial bearing (forward azimuth) from A to B, in degrees [0,360).
private func bearingDegrees(from a: CLLocationCoordinate2D, to b: CLLocationCoordinate2D) -> CLLocationDirection {
    let φ1 = deg2rad(a.latitude)
    let φ2 = deg2rad(b.latitude)
    let Δλ = deg2rad(b.longitude - a.longitude)
    let y = sin(Δλ) * cos(φ2)
    let x = cos(φ1) * sin(φ2) - sin(φ1) * cos(φ2) * cos(Δλ)
    var θ = atan2(y, x)
    var deg = rad2deg(θ)
    deg = fmod(deg + 360.0, 360.0)
    return deg
}

/// Smallest absolute angle difference in degrees ∈ [0,180].
private func angleDiffDegrees(_ a: CLLocationDirection, _ b: CLLocationDirection) -> CLLocationDirection {
    let diff = abs(a - b).truncatingRemainder(dividingBy: 360)
    return min(diff, 360 - diff)
}

// MARK: - Logging

private extension GeoLabelViewModel {
    func logMatch(poi: POI,
                  distance: CLLocationDistance,
                  userHeading: CLLocationDirection,
                  poiHeading: CLLocationDirection,
                  delta: CLLocationDirection) {
        let lat = String(format: "%.6f", poi.lat)
        let lon = String(format: "%.6f", poi.lon)
        let dist = String(format: "%.1f", distance)
        let hU  = String(format: "%.0f", userHeading)
        let hP  = String(format: "%.0f", poiHeading)
        let d   = String(format: "%.0f", delta)
        print("✅ MATCH labels=[\(poi.labels.joined(separator: ", "))] @ (\(lat), \(lon))  dist=\(dist)m  userH=\(hU)°  poiH=\(hP)°  Δ=\(d)°")
    }
}
