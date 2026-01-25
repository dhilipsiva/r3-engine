#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct CacheLine {
    pub data: [u64; 8],
}

impl CacheLine {
    pub fn zero() -> Self {
        Self { data: [0; 8] }
    }
}

pub struct L2Tile<'a> {
    pub positive_mask: &'a [CacheLine],
    pub negative_mask: &'a [CacheLine],
    pub cols: usize,
}

pub struct TiledMatrix<'a> {
    pub total_rows: usize,
    pub total_cols: usize,
    pub tiles: Vec<L2Tile<'a>>,
    pub tiles_per_row: usize,
}

// THE FIX: Explicit lifetime declaration <'a>
impl<'a> TiledMatrix<'a> {
    /// Creates a TiledMatrix by slicing up an existing Zero-Copy memory view.
    /// No memory is allocated here.
    pub fn from_slice(
        rows: usize,
        cols: usize,
        pos_memory: &'a [CacheLine],
        neg_memory: &'a [CacheLine],
    ) -> Self {
        let tile = L2Tile {
            positive_mask: pos_memory,
            negative_mask: neg_memory,
            cols,
        };

        Self {
            total_rows: rows,
            total_cols: cols,
            tiles: vec![tile], // For this MVP, we use one giant tile
            tiles_per_row: 1,
        }
    }

    /// ZERO-COPY EMBEDDING LOOKUP:
    /// Instantly grabs the vector for a specific Token ID.
    pub fn load_embedding(&self, token_id: usize, target_buffer: &mut crate::matmul::Vector) {
        let tile = &self.tiles[0];
        let cols_in_lines = tile.cols.div_ceil(512);
        let start_idx = token_id * cols_in_lines;

        // Copy the CacheLines directly from the SSD map into the CPU L1 Cache
        for i in 0..cols_in_lines {
            // In BitNet, embeddings might be stored as positive/negative masks
            // For generation, we merge them into the active buffer
            target_buffer.data[i] = tile.positive_mask[start_idx + i];
        }
    }
}

// Add to src/tensor.rs inside `impl<'a> TiledMatrix<'a>`
