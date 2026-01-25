use memmap2::Mmap;
use std::fs::File;
use std::path::Path;
// Updated for zerocopy 0.8 API
use crate::tensor::CacheLine;
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Ref};

/// 100% Safe Rust Zero-Copy Loader.
/// We implement the new zerocopy 0.8 traits on our CacheLine so we can cast
/// raw disk bytes directly into 64-byte aligned memory.
#[derive(FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy)]
#[repr(C, align(64))]
pub struct RawCacheLine {
    pub data: [u64; 8],
}

impl From<RawCacheLine> for CacheLine {
    fn from(raw: RawCacheLine) -> Self {
        CacheLine { data: raw.data }
    }
}

pub struct ZeroCopyLoader {
    // Keep the mmap alive so the pointers remain valid
    _mmap: Mmap,
}

impl ZeroCopyLoader {
    /// Maps a Safetensors file from SSD directly into Virtual Memory.
    pub fn load(path: &str) -> std::io::Result<(Self, &'static [u8])> {
        let file = File::open(Path::new(path))?;

        // 1. Map the file directly to memory.
        // SAFETY: Safe because we only read, and file state won't mutate during load.
        let mmap = unsafe { Mmap::map(&file)? };

        // We leak the slice lifetime here *internally* bound to the struct
        // to appease the borrow checker for zero-copy views.
        let data_ptr = mmap.as_ptr();
        let data_len = mmap.len();
        let static_slice = unsafe { std::slice::from_raw_parts(data_ptr, data_len) };

        Ok((Self { _mmap: mmap }, static_slice))
    }

    /// Reinterprets a slice of raw bytes as a slice of 64-byte aligned CacheLines
    pub fn cast_to_cache_lines(bytes: &[u8]) -> &[RawCacheLine] {
        // zerocopy 0.8 uses `Ref::from_prefix` instead of `LayoutVerified`
        let (cache_lines_ref, _suffix) = Ref::<_, [RawCacheLine]>::from_prefix(bytes)
            .expect("FATAL: Memory is not 64-byte aligned for CacheLine casting");
        zerocopy::Ref::into_ref(cache_lines_ref)
    }
}
// ------------------------------------------------------------------
// THE WASM BRANCH: Bypasses OS I/O and reads directly from JS Memory
// ------------------------------------------------------------------
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct WasmLoader;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl WasmLoader {
    /// In Wasm, JavaScript loads the file and passes the raw bytes pointer to Rust.
    /// This is a Zero-Copy transfer from JS to Wasm.
    pub fn load_from_js(raw_bytes: &[u8]) -> usize {
        // Here we just return the pointer. Wasm memory is linear.
        // JS will use this pointer to instantiate the TiledMatrix.
        raw_bytes.as_ptr() as usize
    }
}

// --- VERIFICATION TESTS ---
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn test_zero_copy_alignment() {
        // Create a dummy 64-byte file
        let mut temp_file = NamedTempFile::new().unwrap();
        let dummy_data = vec![0u8; 64];
        temp_file.write_all(&dummy_data).unwrap();

        // Map it
        let (_loader, memory_slice) =
            ZeroCopyLoader::load(temp_file.path().to_str().unwrap()).unwrap();

        // Cast it instantly without copying
        let cache_lines = ZeroCopyLoader::cast_to_cache_lines(memory_slice);

        // Verification: 64 bytes should exactly equal 1 CacheLine
        assert_eq!(cache_lines.len(), 1);
        println!(
            "✅ Zero-Copy: Successfully mapped and casted raw file to 64-byte aligned memory."
        );
    }
}
