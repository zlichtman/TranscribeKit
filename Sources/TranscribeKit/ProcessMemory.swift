import Darwin

/// The process's memory as the system accounts it (what Xcode's memory gauge and jetsam limits on iOS use), for
/// the command-line tools' reports.
package enum ProcessMemory {
    /// Current and peak physical footprint in bytes since the process started, or nil if the kernel refuses.
    package static func physicalFootprint() -> (current: UInt64, peak: UInt64)? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return nil }
        return (info.phys_footprint, UInt64(max(0, info.ledger_phys_footprint_peak)))
    }
}
