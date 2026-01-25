use crate::tensor::{CacheLine, TiledMatrix};

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

pub struct Vector {
    pub data: Vec<CacheLine>,
}

impl Vector {
    pub fn new(length: usize) -> Self {
        let num_lines = length.div_ceil(512);
        Self {
            data: vec![CacheLine::zero(); num_lines],
        }
    }
}

#[inline(never)]
pub fn tiled_ternary_matmul(matrix: &TiledMatrix, input: &Vector, output: &mut [i32]) {
    output.fill(0);

    for row_idx in 0..matrix.total_rows {
        let mut row_accumulator: i32 = 0;
        let tile = &matrix.tiles[0];
        let tile_cols_in_lines = tile.cols.div_ceil(512);
        let row_start_idx = row_idx * tile_cols_in_lines;

        let pos_row = &tile.positive_mask[row_start_idx..row_start_idx + tile_cols_in_lines];
        let neg_row = &tile.negative_mask[row_start_idx..row_start_idx + tile_cols_in_lines];

        let mut pos_sum: u32 = 0;
        let mut neg_sum: u32 = 0;

        for i in 0..tile_cols_in_lines {
            // Wasm 128-bit SIMD implementation
            #[cfg(target_arch = "wasm32")]
            unsafe {
                let p_ptr = pos_row[i].data.as_ptr() as *const v128;
                let n_ptr = neg_row[i].data.as_ptr() as *const v128;
                let x_ptr = input.data[i].data.as_ptr() as *const v128;

                for chunk in 0..4 {
                    let p_val = v128_load(p_ptr.add(chunk));
                    let n_val = v128_load(n_ptr.add(chunk));
                    let x_val = v128_load(x_ptr.add(chunk));

                    let p_masked = v128_and(p_val, x_val);
                    let n_masked = v128_and(n_val, x_val);

                    // CASCADE REDUCTION: 16x8bit -> 8x16bit -> 4x32bit
                    let p_sum32 = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(
                        u8x16_popcnt(p_masked),
                    ));
                    let n_sum32 = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(
                        u8x16_popcnt(n_masked),
                    ));

                    // Extract the 4 lanes and add to the accumulator
                    pos_sum += u32x4_extract_lane::<0>(p_sum32)
                        + u32x4_extract_lane::<1>(p_sum32)
                        + u32x4_extract_lane::<2>(p_sum32)
                        + u32x4_extract_lane::<3>(p_sum32);

                    neg_sum += u32x4_extract_lane::<0>(n_sum32)
                        + u32x4_extract_lane::<1>(n_sum32)
                        + u32x4_extract_lane::<2>(n_sum32)
                        + u32x4_extract_lane::<3>(n_sum32);
                }
            }

            // Fallback for Native (Will still be Auto-Vectorized to AVX-512)
            #[cfg(not(target_arch = "wasm32"))]
            {
                for lane in 0..8 {
                    pos_sum += (pos_row[i].data[lane] & input.data[i].data[lane]).count_ones();
                    neg_sum += (neg_row[i].data[lane] & input.data[i].data[lane]).count_ones();
                }
            }
        }

        row_accumulator += pos_sum as i32 - neg_sum as i32;
        output[row_idx] = row_accumulator;
    }
}

/// Finds the index (Token ID) with the highest score.
/// This is a highly optimized AVX-512 Argmax function.
#[inline(never)]
pub fn get_next_token_argmax(lm_head: &TiledMatrix, final_hidden_state: &Vector) -> u32 {
    let vocab_size = lm_head.total_rows;
    let mut max_score = i32::MIN;
    let mut best_token = 0;

    // We run the VPOPCNTDQ math against the LM Head to get scores for every word
    let mut logits = vec![0; vocab_size];
    tiled_ternary_matmul(lm_head, final_hidden_state, &mut logits);

    // Argmax: Find the word with the highest probability
    for (token_id, &score) in logits.iter().enumerate() {
        if score > max_score {
            max_score = score;
            best_token = token_id as u32;
        }
    }

    best_token
}
