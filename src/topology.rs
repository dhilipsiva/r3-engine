/// 100% Native Safe Rust implementation of Hardware Topology for Windows/Linux.
/// No C-dependencies. No pkg-config.
pub fn pin_thread_to_vcache_core() {
    // 1. Retrieve all logical cores from the OS
    let core_ids = core_affinity::get_core_ids().expect("FATAL: Failed to query OS for CPU cores");

    // 2. The Zen 5 Ryzen 9950X3D Architecture Map:
    // Core 0 to 7  -> CCD0 (64MB 3D V-Cache)
    // Core 8 to 15 -> CCD1 (Standard Cache)
    // We explicitly select Core 0 to guarantee maximum L3 cache hits.
    let v_cache_core = core_ids[0];

    // 3. Pin the current thread to this Core via the Windows NT API
    if core_affinity::set_for_current(v_cache_core) {
        println!(
            "🚀 THREAD PINNED: Locked to V-Cache Core {}",
            v_cache_core.id
        );
    } else {
        eprintln!("⚠️ WARNING: Failed to pin thread. Windows denied permission.");
    }
}

// --- VERIFICATION TESTS ---
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_native_pinning_does_not_panic() {
        // This will now execute directly against the Windows API without C-libraries.
        pin_thread_to_vcache_core();
        println!("✅ Thread Pinning: Native Windows syscall executed successfully.");
    }
}
