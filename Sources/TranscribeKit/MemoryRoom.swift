import Foundation
#if canImport(os)
import os
#endif

/// The memory this process may still take before the system ends it.
///
/// Why this exists: on an iPhone an app's memory includes the models that the Neural Engine runs (measured on an
/// iPhone 16 Pro Max with iOS 27.3: 0.8 GB for the 8-bit Nano of version 0.1 and 2.6 GB for the 8-bit 2B, where
/// the app may take about 3.5 GB), and an app over its limit is ended, which cannot be caught. A format-2 variant
/// has pieces it runs without (docs/windows.md, "Loading"). What each takes on a phone's Neural Engine is not
/// measured yet; if a function there holds weights of its own, the seven windows of the 8-bit Nano are 2.6 GB. So
/// before such a piece is loaded the room is asked for, and a piece that may not fit is left out: the variant then
/// runs that audio in a longer window or a larger decoder size, as it does while the piece is still loading.
package enum MemoryRoom {
    /// What stays free for the transcription itself and for the rest of the app.
    package static let reserve: UInt64 = 600_000_000

    /// Bytes the process may still take, or nil where the system sets no limit to ask for (a Mac).
    package static func available() -> UInt64? {
        #if os(iOS) && !targetEnvironment(macCatalyst)
        let bytes = os_proc_available_memory()
        return bytes > 0 ? UInt64(bytes) : nil
        #else
        return nil
        #endif
    }

    /// Whether a piece fits whose files take `bytes` (the most it can need: its own copy of the weights). With
    /// `available` unknown, it does.
    package static func hasRoom(for bytes: UInt64, available: UInt64? = available()) -> Bool {
        guard let available else { return true }
        return available >= bytes + reserve
    }
}
