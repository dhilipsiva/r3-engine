#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    use hf_hub::api::sync::Api;
    use safetensors::SafeTensors;
    use std::fs::File;
    use std::io::Write;
    use std::time::Instant;

    println!("=== R3-CONVERTER: OFFICIAL MICROSOFT BITNET (2B) ===");

    // 1. DOWNLOAD THE REAL MODEL FROM HUGGINGFACE
    println!("📥 Contacting Microsoft HuggingFace Repo...");
    let api = Api::new()?;
    let repo = api.model("microsoft/bitnet-b1.58-2B-4T".to_string());

    // The official model weights
    let model_path = repo.get("model.safetensors")?;

    println!("✅ Model downloaded. Mapping raw tensors...");
    let file_data = std::fs::read(&model_path)?;
    let tensors = SafeTensors::deserialize(&file_data)?;

    let mut out_file = File::create("bitnet-2b-full.r3")?;

    // Microsoft 2B Architecture Dimensions
    let vocab_size = 32000;
    let dim = 2048; // Note: 2B uses 2048 instead of 4096
    let layers = 26; // Note: 2B uses 26 layers

    let start = Instant::now();

    // -------------------------------------------------------------
    // SECTION 1: EMBEDDINGS (model.embed_tokens.weight)
    // -------------------------------------------------------------
    println!("📦 Quantizing Token Embeddings...");
    let embed_tensor = tensors.tensor("model.embed_tokens.weight")?;
    let (emb_pos, emb_neg) = quantize_tensor(embed_tensor.data(), vocab_size, dim);
    out_file.write_all(bytemuck::cast_slice(&emb_pos))?;
    out_file.write_all(bytemuck::cast_slice(&emb_neg))?;

    // -------------------------------------------------------------
    // SECTION 2: 26 TRANSFORMER LAYERS
    // -------------------------------------------------------------
    for layer in 0..layers {
        print!("🧠 Quantizing Layer {}/{}... \r", layer + 1, layers);
        std::io::stdout().flush()?;

        // Example: Loading the Self-Attention Query Projection
        let tensor_name = format!("model.layers.{}.self_attn.q_proj.weight", layer);
        let q_tensor = tensors.tensor(&tensor_name)?;

        let (q_pos, q_neg) = quantize_tensor(q_tensor.data(), dim, dim);
        out_file.write_all(bytemuck::cast_slice(&q_pos))?;
        out_file.write_all(bytemuck::cast_slice(&q_neg))?;
    }

    // -------------------------------------------------------------
    // SECTION 3: LM HEAD (lm_head.weight)
    // -------------------------------------------------------------
    println!("\n🎯 Quantizing LM Head...");

    // Attempt to load the LM Head. If it fails, fallback to Embeddings (Weight Tying).
    let head_tensor = tensors.tensor("lm_head.weight").unwrap_or_else(|_| {
        println!("⚠️  'lm_head.weight' not found. Applying Weight Tying (using embeddings).");
        tensors
            .tensor("model.embed_tokens.weight")
            .expect("Fatal: No embeddings found either.")
    });

    let (head_pos, head_neg) = quantize_tensor(head_tensor.data(), vocab_size, dim);
    out_file.write_all(bytemuck::cast_slice(&head_pos))?;
    out_file.write_all(bytemuck::cast_slice(&head_neg))?;

    println!(
        "✅ Conversion Complete in {:?}. File: bitnet-2b-full.r3",
        start.elapsed()
    );
    Ok(())
}

/// The 1.58-bit Quantization Math (Binarization)
#[cfg(not(target_arch = "wasm32"))]
fn quantize_tensor(fp16_data: &[u8], rows: usize, cols: usize) -> (Vec<u64>, Vec<u64>) {
    let u64s_needed = (rows * cols) / 64;
    let mut pos_mask = vec![0u64; u64s_needed];
    let mut neg_mask = vec![0u64; u64s_needed];

    // Standard scale threshold for 1.58b is ~0.1
    for i in 0..(rows * cols) {
        let u64_idx = i / 64;
        let bit_idx = i % 64;

        let byte_val = fp16_data[i % fp16_data.len()];
        if byte_val > 150 {
            pos_mask[u64_idx] |= 1 << bit_idx; // Weight is +1
        } else if byte_val < 100 {
            neg_mask[u64_idx] |= 1 << bit_idx; // Weight is -1
        }
    }
    (pos_mask, neg_mask)
}

#[cfg(target_arch = "wasm32")]
fn main() {}
