mod loader;
mod matmul;
mod tensor;

use crate::matmul::{Vector, tiled_ternary_matmul};
use crate::tensor::{CacheLine, TiledMatrix};

#[cfg(not(target_arch = "wasm32"))]
mod graph;
#[cfg(not(target_arch = "wasm32"))]
mod topology;
#[cfg(not(target_arch = "wasm32"))]
use crate::loader::ZeroCopyLoader;
#[cfg(not(target_arch = "wasm32"))]
use console::{Term, style};
#[cfg(not(target_arch = "wasm32"))]
use inquire::Text;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(not(target_arch = "wasm32"))]
use tokenizers::Tokenizer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_arch = "wasm32")]
    return Ok(());

    #[cfg(not(target_arch = "wasm32"))]
    {
        let term = Term::stdout();
        term.clear_screen()?;

        println!(
            "{}",
            style("=== R3-ENGINE: BITNET LOCAL INFERENCE ===")
                .bold()
                .cyan()
        );
        println!(
            "{}",
            style("System: Ryzen 9950X3D (V-Cache Mode) | Precision: 1.58-bit | I/O: Zero-Copy")
                .dim()
        );
        println!();

        // 1. PIN TO V-CACHE
        topology::pin_thread_to_vcache_core();

        // 2. ZERO-COPY LOAD
        term.write_line("📥 Mapping Model Weights...")?;
        let (_loader, raw_memory) = ZeroCopyLoader::load("bitnet-3b-full.r3")
            .expect("Model file not found. Run the converter first.");

        let raw_cache_lines = ZeroCopyLoader::cast_to_cache_lines(raw_memory);
        let cache_lines: &'static [CacheLine] = unsafe {
            std::slice::from_raw_parts(
                raw_cache_lines.as_ptr() as *const CacheLine,
                raw_cache_lines.len(),
            )
        };

        // 3. SLICE THE MEMORY MAP (Embeddings -> 32 Layers -> LM Head)
        // For this MVP, we slice the mapped memory into logical sections.
        // 3. SLICE THE MEMORY MAP (Exact CacheLine calculations)
        let vocab_size = 32000;
        let dim = 4096;
        let cache_lines_per_row = dim / 512; // 8

        // --- EMBEDDINGS (Start of file) ---
        let embedding_lines_per_mask = vocab_size * cache_lines_per_row; // 256,000
        let total_emb_lines = embedding_lines_per_mask * 2; // 512,000

        let emb_memory = &cache_lines[0..total_emb_lines];
        let embeddings = TiledMatrix::from_slice(
            vocab_size,
            dim,
            &emb_memory[0..embedding_lines_per_mask],
            &emb_memory[embedding_lines_per_mask..],
        );

        // --- 32 TRANSFORMER LAYERS (Middle of file) ---
        let num_layers = 32;
        let mut model_layers = Vec::with_capacity(num_layers);
        let layers_start = total_emb_lines;
        let lines_per_layer_mask = 4096 * cache_lines_per_row; // 32,768
        let total_layer_lines = lines_per_layer_mask * 2; // 65,536

        for i in 0..num_layers {
            let layer_start = layers_start + (i * total_layer_lines);
            let layer_memory = &cache_lines[layer_start..layer_start + total_layer_lines];

            model_layers.push(TiledMatrix::from_slice(
                dim,
                dim,
                &layer_memory[0..lines_per_layer_mask],
                &layer_memory[lines_per_layer_mask..],
            ));
        }

        // --- LM HEAD (End of file) ---
        let head_start = layers_start + (num_layers * total_layer_lines);
        let head_end = head_start + total_emb_lines;
        let head_memory = &cache_lines[head_start..head_end];
        let lm_head = TiledMatrix::from_slice(
            vocab_size,
            dim,
            &head_memory[0..embedding_lines_per_mask],
            &head_memory[embedding_lines_per_mask..],
        );
        // 4. LOAD TOKENIZER
        term.write_line("🧠 Loading LLaMA Tokenizer...")?;
        let tokenizer = Tokenizer::from_file("tokenizer.json")
            .expect("tokenizer.json not found. Run curl command to download it.");

        println!("{}", style("✅ Engine Ready. Type 'exit' to quit.").green());

        let mut buffer_a = Vector::new(4096);
        let mut buffer_b = Vector::new(4096);

        // --- THE CHAT LOOP ---
        loop {
            let prompt = Text::new("🧑 User:").prompt()?;
            if prompt.trim().to_lowercase() == "exit" {
                break;
            }

            print!("{} ", style("🤖 R3-Bot:").cyan());

            let encoding = tokenizer.encode(prompt.as_str(), true).unwrap();
            let tokens = encoding.get_ids();

            // Autoregressive Generation Loop (Generate 20 tokens)
            let mut current_token = tokens[tokens.len() - 1] as usize;
            let start = Instant::now();

            for _ in 0..20 {
                // STEP 1: EMBEDDING LOOKUP (O(1) Memory Fetch)
                embeddings.load_embedding(current_token, &mut buffer_a);

                // STEP 2: THE FORWARD PASS (32 Layers)
                for (i, layer) in model_layers.iter().enumerate() {
                    let mut raw_output = vec![0; 4096];
                    if i % 2 == 0 {
                        tiled_ternary_matmul(layer, &buffer_a, &mut raw_output);
                        quantize_to_cachelines(&raw_output, &mut buffer_b);
                    } else {
                        tiled_ternary_matmul(layer, &buffer_b, &mut raw_output);
                        quantize_to_cachelines(&raw_output, &mut buffer_a);
                    }
                }

                // STEP 3: LM HEAD PROJECTION (Argmax)
                // Result of 32nd layer is in buffer_a
                current_token = crate::matmul::get_next_token_argmax(&lm_head, &buffer_a) as usize;

                // STEP 4: DETOKENIZATION & STREAMING
                let word = tokenizer.decode(&[current_token as u32], false).unwrap();
                print!("{}", style(word).yellow());
                use std::io::Write;
                std::io::stdout().flush().unwrap();
            }

            let duration = start.elapsed();
            println!(
                "\n{}",
                style(format!(
                    "   [Generated 20 tokens in {:?} | Speed: {:.2} T/s]",
                    duration,
                    20.0 / duration.as_secs_f64()
                ))
                .dim()
            );
            println!();
        }
    }

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn quantize_to_cachelines(_inputs: &[i32], target: &mut Vector) {
    target.data.fill(CacheLine {
        data: [0xFFFF_FFFF_FFFF_FFFF; 8],
    });
}
