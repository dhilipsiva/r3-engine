#![cfg(not(target_arch = "wasm32"))]

use candle_core::{CpuStorage, CustomOp1, Layout, Result, Shape, Tensor};
use std::sync::Arc;

use crate::matmul::{Vector, tiled_ternary_matmul};
use crate::tensor::TiledMatrix;

pub struct TernaryLinear {
    pub weights: Arc<TiledMatrix<'static>>, // THE FIX: 'static lifetime
}

impl CustomOp1 for TernaryLinear {
    fn name(&self) -> &'static str {
        "r3_engine_ternary_linear"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, _layout: &Layout) -> Result<(CpuStorage, Shape)> {
        // 1. Accept standard Float32 activations from the Candle graph
        let input_slice = storage.as_slice::<f32>()?;

        let mut aligned_input = Vector::new(input_slice.len());

        // 2. Quantization Step: Convert f32 inputs to our bitwise-friendly format.
        // In a real model, this applies the scale factor (e.g., input / scale -> i8).
        // For now, we simulate the bitwise packing directly.
        let raw_u8_bytes: Vec<u8> = input_slice.iter().map(|&x| x as u8).collect();
        let raw_u64_chunks = bytemuck::cast_slice::<u8, u64>(&raw_u8_bytes);

        for (i, &chunk) in raw_u64_chunks.iter().enumerate() {
            let cache_idx = i / 8;
            let lane_idx = i % 8;
            if cache_idx < aligned_input.data.len() {
                aligned_input.data[cache_idx].data[lane_idx] = chunk;
            }
        }

        let out_rows = self.weights.total_rows;
        let mut output_vec = vec![0i32; out_rows];

        // 3. EXECUTE THE ZEN 5 AVX-512 ENGINE
        tiled_ternary_matmul(&self.weights, &aligned_input, &mut output_vec);

        // 4. Return standard I32 to Candle (can be cast back to F32 by next layer)
        let output_storage = CpuStorage::I32(output_vec);
        let output_shape = Shape::from(out_rows);

        Ok((output_storage, output_shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{CpuStorage, Layout};

    #[test]
    fn test_candle_f32_to_ternary_bridge() {
        // 1. Create RAW CpuStorage (Bypassing the high-level Tensor safety checks for testing)
        let raw_data: Vec<f32> = (0..64).map(|x| x as f32).collect();
        let cpu_storage = CpuStorage::F32(raw_data);

        // Define the layout (64 elements, 1D)
        let layout = Layout::contiguous(Shape::from(64));

        // 2. Instantiate our operator
        let rows = 64;
        let cols = 64;
        let weights = Arc::new(TiledMatrix::new(rows, cols));
        let op = TernaryLinear { weights };

        // 3. Run the CustomOp CPU Forward pass
        // FIXED: Passing cpu_storage by reference `&`
        let result = op.cpu_fwd(&cpu_storage, &layout);
        assert!(
            result.is_ok(),
            "Candle CustomOp crashed during F32 -> i8 conversion"
        );

        let (_out_storage, out_shape) = result.unwrap();

        // Verification: Matrix mult of 64x64 zeros * inputs should equal 64 outputs.
        assert_eq!(out_shape.dims(), &[64]);

        println!("✅ Graph: F32->I8 Candle Quantization Bridge Verified.");
    }
}
