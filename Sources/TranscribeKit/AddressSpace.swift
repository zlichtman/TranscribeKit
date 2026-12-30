import Darwin
import Foundation

/// The process's virtual address space: how much of it is still unused, and whether a model fits on the GPU.
///
/// Why this exists: Core ML's GPU path maps scratch files into the process, far more than the model's size
/// (measured on macOS 27.2 with nano-fp16, all three models on the GPU: 135 files of 64 MB, 8.6 GB, for 0.9 GB of
/// weights; on the Neural Engine 0.25 GB). A Mac has room for that. An iPhone app does not: on an iPhone 16 Pro Max
/// with iOS 27.3 an app has about 10 GB of address space, and with it used up Core ML's GPU code ends the process
/// in an assertion (`createMemrefHeap: newHeapWithDescriptor returned nil`) or the next allocation anywhere in the
/// app fails. Neither can be caught. So before a model is loaded on the GPU the room is measured, and a load that
/// would not fit is refused with an error instead.
package enum AddressSpace {
    /// Address space the GPU path needs per byte of a model's weights. Measured at 9.7 (above), rounded up.
    package static let gpuBytesPerWeightByte: UInt64 = 10

    /// Bytes of address space no mapping uses yet, or `nil` when the kernel does not say.
    package static func freeBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        let lowest = UInt64(info.min_address), highest = UInt64(info.max_address)
        guard status == KERN_SUCCESS, highest > lowest else { return nil }

        // Walk the regions between the two ends; what they do not cover is free. A reserved region (such as the
        // large guard region iOS places in an app's address space) counts as used, as it should.
        var used: UInt64 = 0
        var address = vm_address_t(lowest)
        while UInt64(address) < highest {
            var size: vm_size_t = 0
            var region = vm_region_basic_info_data_64_t()
            var regionCount = mach_msg_type_number_t(
                MemoryLayout<vm_region_basic_info_data_64_t>.size / MemoryLayout<natural_t>.size)
            var object: mach_port_t = 0
            let found = withUnsafeMutablePointer(to: &region) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(regionCount)) {
                    vm_region_64(mach_task_self_, &address, &size, VM_REGION_BASIC_INFO_64, $0, &regionCount, &object)
                }
            }
            if object != 0 { mach_port_deallocate(mach_task_self_, object) }
            guard found == KERN_SUCCESS, size > 0 else { break }  // no region at or above `address`
            let start = max(UInt64(address), lowest)
            let end = min(UInt64(address) &+ UInt64(size), highest)
            if end > start { used += end - start }
            let next = address &+ size
            guard next > address else { break }
            address = next
        }
        let total = highest - lowest
        return total > used ? total - used : 0
    }

    /// The address space the GPU path is expected to need for the models that `computeUnits` places on the GPU
    /// (`gpu` or `all`), from the size of their files; 0 when none runs there.
    package static func bytesNeededOnGPU(_ folder: ModelFolder, _ computeUnits: ModelComputeUnits) -> UInt64 {
        let placed: [(ModelFolder.Model, ComputeUnits)] = [
            (.audioEncoder, computeUnits.encoder), (.crossKV, computeUnits.crossKV), (.textDecoder, computeUnits.decoder),
        ]
        var weights: UInt64 = 0
        for (model, units) in placed where units == .cpuAndGPU || units == .all {
            if let url = folder.modelURLs[model] { weights += sizeOfFiles(in: url) }
        }
        return weights * gpuBytesPerWeightByte
    }

    /// Refuses a load on the GPU that the address space has no room for: see the type's documentation.
    package static func checkRoomForGPU(_ folder: ModelFolder, _ computeUnits: ModelComputeUnits,
                                        free: UInt64? = freeBytes()) throws(TranscriptionError) {
        let needed = bytesNeededOnGPU(folder, computeUnits)
        guard needed > 0, let free, free < needed else { return }
        func gigabytes(_ bytes: UInt64) -> String { String(format: "%.1f GB", Double(bytes) / 1e9) }
        throw .modelLoadingFailed(
            model: folder.configuration.variant,
            reason: "running it on the GPU needs about \(gigabytes(needed)) of address space, and this app has "
                + "\(gigabytes(free)) left. Core ML would stop the app instead of reporting that. On an iPhone or "
                + "iPad, run float16 variants on the Neural Engine and float32 variants on the CPU "
                + "(the default there), or give the app more address space.")
    }

    /// The bytes of every file under `directory`.
    package static func sizeOfFiles(in directory: URL) -> UInt64 {
        guard let files = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: [.fileSizeKey]) else {
            return 0
        }
        var total: UInt64 = 0
        for case let file as URL in files {
            total += UInt64((try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        return total
    }
}
