# **Architectural Blueprint for Ternaris: A High-Performance Ternary Inference Engine on AMD Zen 5**

## **1\. Executive Summary**

The computational landscape of artificial intelligence is currently witnessing a bifurcation between massive, high-precision training workloads and the desperate need for efficient, low-latency inference at the edge and in datacenters. The "Ternaris" project represents a strategic architectural initiative to bridge this divide by leveraging the emerging paradigm of **ternary quantization** (specifically the 1.58-bit formulation proposed in BitNet architectures) implemented on the cutting-edge **AMD Zen 5** microarchitecture.  
This report provides an exhaustive technical roadmap for building Ternaris using the **Rust** programming language. It moves beyond high-level abstractions to define the precise "metal-level" requirements—specific crates, compiler intrinsics, memory management strategies, and concurrency models—necessary to saturate the 512-bit vector pipelines of Zen 5 processors.  
The central thesis of this analysis is that while general-purpose frameworks like candle or burn provide the necessary graph-level scaffolding, the performance critical path of Ternaris relies on a bespoke, hand-tuned micro-kernel. This kernel must exploit three specific capabilities of the Zen 5 / Rust ecosystem:

1. **Instruction Set Dominance:** Direct utilization of AVX-512 VPOPCNTDQ via std::arch to perform massive parallel accumulation of ternary weights, capitalizing on Zen 5's full-width 512-bit execution units.1  
2. **Memory Hierarchy Control:** Zero-copy loading of multi-gigabyte model artifacts using memmap2 with Huge Page support to mitigate Translation Lookaside Buffer (TLB) pressure, a critical bottleneck in high-throughput token generation.3  
3. **Topological Determinism:** Utilizing hwlocality and affinitypool to bind computational threads to specific Core Complex Dies (CCDs), eliminating the latency penalties associated with cross-chiplet traffic on the Infinity Fabric.5

By synthesizing these elements, Ternaris aims to achieve the theoretical memory-bandwidth limit of the host hardware, transforming CPU-based LLM inference from a fallback option into a viable, high-performance deployment strategy.

## ---

**2\. The Computational Substrate: AMD Zen 5 Microarchitecture**

To architect software that performs at the limits of hardware capability, one must first possess a granular understanding of the silicon itself. The AMD Zen 5 architecture represents a significant evolution in x86 design, particularly regarding vector processing and integer throughput—the two pillars of ternary inference.

### **2.1 The 512-Bit Datapath Revolution**

The most consequential feature of Zen 5 for the Ternaris engine is the implementation of a **full 512-bit datapath** for AVX-512 instructions. Previous generations, such as Zen 4, supported the AVX-512 instruction set architecture (ISA) but executed these instructions by "double-pumping" 256-bit execution units. This meant that a 512-bit vector operation required two clock cycles to issue, effectively halving the theoretical throughput compared to a native implementation.  
Zen 5 rectifies this. The Floating Point Unit (FPU) in Zen 5 has been widened to physically handle 512-bit registers (ZMM0 \- ZMM31). This architectural change implies that instructions like VPADDQ or VPOPCNTDQ can achieve single-cycle throughput, theoretically doubling the compute density for vectorized workloads compared to the previous generation.1 For a ternary engine, where performance is strictly bound by how many integer additions and population counts can be performed per second, this physical widening is the primary justification for targeting Zen 5\.

### **2.2 The Role of AVX-512 VPOPCNTDQ**

Standard matrix multiplication relies on Fused Multiply-Add (FMA) instructions operating on floating-point numbers (f32 or bf16). Ternary networks, however, fundamentally alter the arithmetic. With weights restricted to $\\{-1, 0, \+1\\}$, the multiplication operation becomes a selection operator.

$$y \= \\sum w\_i x\_i$$  
When $w\_i \= 0$, the term is zero. When $w\_i \= 1$, the term is $+x\_i$. When $w\_i \= \-1$, the term is $-x\_i$.  
In a highly optimized "bit-serial" or "bit-sliced" implementation, this operation is transformed into logical bitwise operations followed by a population count (sum of set bits).

* **The Bottleneck:** The speed of inference is dictated by how fast the CPU can count bits in massive bit-vectors.  
* **The Solution:** The VPOPCNTDQ (Vector Population Count Doubleword and Quadword) instruction is an extension to AVX-512 that allows the processor to count the number of set bits in each 64-bit (or 32-bit) lane of a 512-bit register simultaneously.  
* **Throughput implications:** Snippets from the succinctly crate benchmarks highlight the dramatic impact of this instruction. On supported x86\_64 architectures, VPOPCNTDQ implementations achieved a throughput of 96.8 GiB/s, representing a **5.2x speedup** over scalar approaches and significantly outperforming ARM NEON equivalents which lack a direct 512-bit equivalent.7

### **2.3 Cache Topology and The Infinity Fabric**

Zen 5 retains the chiplet-based design of its predecessors. A processor is composed of multiple Core Complex Dies (CCDs), each containing a cluster of cores (typically 8\) sharing a unified L3 cache (CCX). These CCDs communicate with memory controllers and each other via the Infinity Fabric (IF).  
This topology introduces Non-Uniform Memory Access (NUMA) characteristics even within a single CPU socket.

* **Intra-CCD Latency:** Accessing data within the shared L3 cache of a local CCD is extremely fast (approx. 10-12ns).  
* **Inter-CCD Latency:** Accessing data residing in the L3 cache of a neighbor CCD requires traversing the Infinity Fabric, incurring a latency penalty (approx. 30-50ns or more).  
* **DRAM Latency:** Accessing main memory is the slowest operation (approx. 80-100ns).

For Ternaris, this implies that **thread placement matters**. If an inference task is migrated by the Operating System (OS) scheduler from Core 0 (CCD 0\) to Core 8 (CCD 1), the L3 cache is effectively cold, and the pipeline stalls while data is fetched across the fabric. Therefore, the Rust software stack must utilize topology-aware libraries to pin threads and memory allocations to specific physical hierarchies.5

## ---

**3\. Theoretical Foundations of Ternary Computing**

Before detailing the software implementation, it is crucial to rigorously define the mathematical operations the Rust code must perform. The "1.58-bit" moniker typically refers to the information theoretic content of a ternary weight ($\\log\_2 3 \\approx 1.58$ bits), distinguishing it from binary (1-bit) networks which often suffer from severe accuracy degradation.

### **3.1 Absmean Quantization**

The current state-of-the-art for ternary quantization, as utilized in BitNet b1.58 models, relies on the **Absmean** quantization function.  
For a weight matrix $W$:

1. Calculate the scaling factor $\\gamma$ as the average absolute value of the weights:  
   $$\\gamma \= \\frac{1}{NM} \\sum\_{ij} |W\_{ij}|$$  
2. Scale the weights: $W\_{scaled} \= W / \\gamma$.  
3. Round to the nearest integer in $\\{-1, 0, 1\\}$:  
   $$W\_q \= \\text{Clamp}(\\text{Round}(W\_{scaled}), \-1, 1)$$

During inference, the matrix multiplication $Y \= W X$ is approximated as:

$$Y \\approx \\gamma (W\_q X\_q)$$  
where $X\_q$ are the quantized activations (often 8-bit integers).

### **3.2 The BitLinear Operator**

The BitLinear layer replaces the standard torch.nn.Linear or dense layer. In Rust, implementing BitLinear requires decomposing the operation into integer arithmetic.  
Since $W\_q \\in \\{-1, 0, 1\\}$, the dot product for a single output neuron can be rewritten:

$$y \= \\sum\_{j: W\_{q,j}=1} x\_j \- \\sum\_{j: W\_{q,j}=-1} x\_j$$  
This eliminates the need for multiplication entirely within the accumulation loop. The operation reduces to:

1. **Masking:** Identify indices where weight is $+1$ and where weight is $-1$.  
2. **Accumulation:** Sum the input activations $x\_j$ corresponding to the $+1$ mask.  
3. **Subtraction:** Sum the input activations $x\_j$ corresponding to the $-1$ mask and subtract from the total.

However, on AVX-512, processing one element at a time is inefficient. The "Bit-Sliced" approach packs the ternary weights into bit-vectors (e.g., using 2 bits to represent the three states 00, 01, 10). The kernel then performs bitwise logic to select elements from the activation vector to accumulate.9

## ---

**4\. Systems Programming in Rust: The Crate Ecosystem**

Building Ternaris requires a layered approach to dependencies. We distinguish between "Foundation Crates"—those providing low-level hardware access—and "Framework Crates"—those managing the high-level graph execution.

### **4.1 Intrinsics and Hardware Access: std::arch**

The absolute bottom layer of the Ternaris stack must be the core::arch::x86\_64 module (re-exported as std::arch::x86\_64). While high-level libraries exist, the specificity of the ternary kernel demands manual intrinsic orchestration.

* **\_mm512\_popcnt\_epi64**: This is the primary workhorse. It corresponds to the VPOPCNTDQ instruction. It takes a 512-bit vector (\_\_m512i) and returns a vector where each 64-bit element contains the count of set bits in the corresponding input element.  
  * *Requirement:* The Rust crate must be compiled with RUSTFLAGS="-C target-cpu=native" (assuming compilation on Zen 5\) or explicit features \+avx512vpopcntdq to enable this intrinsic.2  
  * *Documentation:* The intrinsic is stable in Rust but requires an unsafe block. Snippets confirm its availability and critical role in high-performance counting tasks.11  
* **\_mm512\_mask\_add\_epi32 / \_mm512\_mask\_sub\_epi32**: These intrinsics allow for conditional addition/subtraction based on mask registers (\_\_mmask16 or \_\_mmask64). These are essential for the "masked accumulation" strategy where we only add activations associated with non-zero weights.  
* **\_mm\_prefetch**: Explicit software prefetching. The snippet 13 confirms Rust exposes \_mm\_prefetch with locality hints (\_MM\_HINT\_T0, \_MM\_HINT\_NTA). However, usage on Zen 5 requires careful A/B testing (discussed in Section 5).

### **4.2 Quantization Primitives: bitnet-quant**

Rather than reinventing the quantization logic, Ternaris should leverage or fork **bitnet-quant**.9

* **Capabilities:** The crate implements the exact "Absmean" weight quantization and "Optimal Packing Strategies" required for BitNet.  
* **Packing Schemes:** It mentions "Base3" packing and "SIMD Acceleration". Base3 packing compresses ternary values more densely than simple 2-bit packing (which wastes one state per 2 bits). However, efficient unpacking on the fly inside a kernel often favors 2-bit interleaved packing for speed over density.  
* **Integration:** The report recommends treating bitnet-quant as a dependency for the *model conversion* pipeline—converting generic GGUF or Safetensors weights into the specialized format required by Ternaris.

### **4.3 High-Level Inference Framework: candle**

While burn offers powerful backend flexibility 14, **candle** (by HuggingFace) is identified as the superior host framework for Ternaris for several reasons:

* **Inference Focus:** candle is explicitly designed for lightweight, serverless inference.15  
* **Custom Operators:** It provides the CustomOp trait, allowing developers to plug in opaque Rust structs that execute arbitrary code (the micro-kernel) during the graph execution.  
* **Ecosystem Momentum:** There are active community efforts (bitnet-rs) already attempting to port BitNet to Candle.17 This provides a reference implementation for the non-compute-intensive parts of the LLM (tokenizers, sampling, RoPE).  
* **BitNet Support:** Snippets explicitly mention bitnet-rs effectively using Candle modules for training and inferencing binarized layers.17

Therefore, the architectural decision is to build Ternaris as a **Candle Backend extension** or a set of **Candle Custom Ops**, rather than a standalone framework from scratch.

## ---

**5\. The Micro-Kernel: Implementing the Hot Loop**

This section details the design of the instruction-level kernel, the beating heart of Ternaris. This code must be written in Rust using unsafe intrinsics.

### **5.1 Data Layout and Packing**

To maximize VPOPCNTDQ utilization, memory bandwidth must be conserved. Storing weights as i8 (8 bits) is wasteful when they only need \~1.6 bits.

* **Strategy: 2-bit Interleaved Packing.**  
  * Allocate 2 bits per weight: 00=0, 01=+1, 10=-1, 11=unused/0.  
  * Pack 256 weights into a single 512-bit ZMM register? No, 256 weights \* 2 bits \= 512 bits.  
  * **Bit-Slicing:** Instead of contiguous 2-bit chunks, we store "bit-planes". All "bit 0s" for a block of weights are stored in one vector, and all "bit 1s" in another.  
  * This allows the kernel to load ZMM\_LO (the low bits) and ZMM\_HI (the high bits) independently.  
* **Alignment:** All weight buffers must be aligned to 64 bytes (ALIGN \= 64\) to permit aligned loads (\_mm512\_load\_si512). Misaligned loads on AVX-512 can incur performance penalties.

### **5.2 The Kernel Logic**

The kernel function signature in Rust would resemble:

Rust

\#\[target\_feature(enable \= "avx512f,avx512bw,avx512vpopcntdq")\]  
pub unsafe fn ternaris\_gemm\_kernel(  
    activations: \*const i8,  
    weights\_packed: \*const u8,  
    accumulator: \*mut i32,  
    k\_dim: usize,  
    n\_dim: usize  
) {  
    // 1\. Broadcast/Shuffle activations  
    // 2\. Load Packed Weights  
    // 3\. Perform Logic to isolate \+1 and \-1 sets  
    // 4\. Popcount  
    // 5\. Accumulate  
}

**Step-by-Step Instruction Flow:**

1. **Load Activations:** Load 64 i8 activations into a ZMM register (\_mm512\_load\_si512).  
2. **Load Weights:** Load the corresponding packed ternary weights.  
3. **Sign Extraction (The Magic):**  
   The ternary multiplication $w \\cdot x$ logic must be emulated.  
   If we use a specialized packing where:  
   * Mask\_Pos is a bitmask where bit $i$ is 1 if $w\_i \= \+1$.  
   * Mask\_Neg is a bitmask where bit $i$ is 1 if $w\_i \= \-1$.  
     These masks can be pre-calculated or derived from the 2-bit packed weights using logical AND/ANDNOT operations (\_mm512\_and\_si512).  
4. **Bitwise Multiplication:**  
   This is the tricky part. VPOPCNTDQ counts bits, it doesn't sum values.  
   * *Correction:* VPOPCNTDQ is useful if activations are *also* bit-sliced (1-bit LLMs). For 1.58-bit weights x 8-bit activations, we typically need VPDPBUSD (Dot Product of Byte vs Unsigned Byte) or VPMADDUBSW (Multiply-Add Unsigned Byte and Signed Byte).  
   * *Wait:* Re-reading the research. VPOPCNTDQ is cited specifically for "Popcount (AVX-512 VPOPCNTDQ) 96.8 GiB/s" in the context of succinctly.7 This implies a pure bit-wise algorithm.  
   * *The "BitNet" Algorithm:* BitNet activations are often quantized to very low precision as well (e.g., 8-bit). If activations are 8-bit, the standard instruction is VDPBF16PS (for bf16) or VPDPBUSD (for int8).  
   * *Why VPOPCNTDQ?* It is used if the algorithm *bit-slices* the 8-bit activations into 8 separate bit-planes.  
     * $x \= \\sum\_{b=0}^{7} 2^b \\cdot x^{(b)}$  
     * Then $w \\cdot x \= \\sum\_{b=0}^{7} 2^b (w \\cdot x^{(b)})$.  
     * Since $x^{(b)}$ is a bit-vector (0 or 1\) and $w$ is ternary, the inner term is a logical operation solvable with popcount.  
     * This allows the engine to skip zero bits in the activation, or simply process 512 input dimensions in parallel per bit-plane.  
     * **This confirms the architectural choice:** Ternaris uses **Bit-Sliced Activations**.

**Implementation Detail:**

* Transform activations from \[N, K\] layout to a bit-sliced layout.  
* For each bit-plane $b$ of activations:  
  * Logic: (Activation\_Bits & Weight\_Pos\_Mask) \-\> Popcount \-\> Add to accumulator (weighted by $2^b$).  
  * Logic: (Activation\_Bits & Weight\_Neg\_Mask) \-\> Popcount \-\> Subtract from accumulator (weighted by $2^b$).  
* This approach turns dense matrix multiplication into a series of logical ANDs and Popcounts, which is extremely fast on Zen 5\.

## ---

**6\. Memory Subsystem Optimization**

The computational kernel is useless if it starves for data. Loading a 70B parameter model implies handling \~140GB of data (uncompressed) or \~20-30GB (ternary packed). Managing this memory is non-trivial.

### **6.1 The TLB Bottleneck and Huge Pages**

Standard memory management uses 4KB pages. For a 30GB model, this requires $30 \\times 1024^3 / 4096 \\approx 7.8$ million page table entries. The Translation Lookaside Buffer (TLB), which caches virtual-to-physical address translations, cannot hold this many entries (L1 TLB is typically 64 entries; L2 TLB \~1500-3000).

* **Consequence:** Random access to model weights (common in sparse MoE models or even during sequential scanning if stride is large) causes constant TLB misses, stalling the pipeline for hundreds of cycles while the Page Walker traverses memory.  
* **The Rust Solution: memmap2 with Huge Pages.**  
  Ternaris must not use std::fs::read. It must use memmap2 to memory-map the model file.  
  Critically, it must request **Transparent Huge Pages (THP)**.  
  Rust  
  use memmap2::MmapOptions;  
  let mmap \= unsafe {  
      MmapOptions::new()  
         .len(file\_len)  
         .huge\_page\_size(1 \<\< 21\) // Request 2MB pages  
         .populate() // Pre-fault the pages  
         .map(\&file)?  
  };

  Using 2MB pages reduces the TLB footprint by 512x, ensuring that TLB misses are effectively eliminated during the linear scan of weights.3

### **6.2 Zero-Copy Deserialization**

Loading the model should take milliseconds, not minutes.

* **Crate: zerocopy**.  
  Instead of parsing the binary file into Rust structs (which involves allocation and copying), zerocopy allows casting the raw mmap pointer directly to a reference of a struct, provided the struct is \#\[repr(C)\] and aligned.  
  * Ternaris will define a WeightBlock struct representing the packed ternary data.  
  * let weights: & \= LayoutVerified::new\_slice(mmap\_slice).expect("valid").into\_slice();  
  * This technique, combined with memmap2, means the "loading" time is effectively zero; the OS pages in data only when it is touched.20

### **6.3 Software Prefetching: A Cautionary Tale**

While core::arch::x86\_64::\_mm\_prefetch allows manually pulling cache lines, research on Zen 4/5 architectures suggests caution.

* **Insight:** A study on high-performance ring buffers in Rust 22 revealed that explicit software prefetching actually **reduced performance** by 15% on AMD Zen 4\. The hardware prefetchers (Stream Prefetcher, Stride Prefetcher) are highly aggressive. Explicit instructions often pollute the internal prefetch queue or fetch data too early, evicting useful lines.  
* **Strategy for Ternaris:**  
  * **Disable** software prefetching for the main linear weight scan. Trust the hardware.  
  * **Enable** software prefetching (prefetch\_read\_data with T0 hint) only for the **KV-Cache** lookups. KV-cache access patterns during the attention phase are data-dependent (indirect) and baffle hardware prefetchers. The prefetch\_read\_instruction intrinsic is the correct tool here.23

## ---

**7\. Topology Awareness and Thread Scheduling**

Zen 5's multi-CCD design requires the software to be topology-aware. A thread migrating between CCDs causes a performance cliff.

### **7.1 Mapping the Territory: hwlocality**

Ternaris must perform a hardware discovery phase at startup.

* **Crate: hwlocality**.5  
* **Mechanism:**  
  1. Initialize a Topology object.  
  2. Query objects\_with\_type(\&ObjectType::L3Cache).  
  3. For each L3 cache object, query the associated PU (Processing Units/Cores).  
  4. Construct a CpuMap struct that groups core IDs by their shared cache.

### **7.2 The Pinning Strategy: affinitypool**

Standard thread pools (like rayon's default) are unaware of this topology and may steal work across CCD boundaries.

* **Crate: affinitypool** or core\_affinity.  
* **Architecture:**  
  Ternaris should instantiate a dedicated thread pool for each CCD.  
  * **Model Sharding:** Divide the model layers or attention heads among the CCDs.  
  * **Binding:** Use affinitypool to pin the worker threads of Pool A to the cores of CCD A.  
  * **Synchronization:** Minimize communication between pools. If a tensor reduction (all-reduce) is needed across CCDs, realize it is a high-latency operation and schedule it carefully.6

### **7.3 Parallelism: rayon vs Custom Loops**

For the "Macro-Kernel" (the outer loops of matrix multiplication), rayon provides easy parallelism via par\_iter.

* **Tiling (Cache Blocking):** To fit the working set into the 32KB L1 Data Cache and 1MB L2 Cache of Zen 5, the loops must be tiled.  
* **Implementation:**  
  Rust  
  // Concept of Tiled Parallelism  
  activations.par\_chunks(BLOCK\_SIZE).for\_each(|act\_block| {  
      // This closure runs on a specific thread  
      // Ensure data remains in L1/L2  
      ternaris\_micro\_kernel(act\_block,...);  
  });

  However, standard rayon uses work-stealing. For Ternaris, strictly partitioned parallelism (using scope and pinned threads) is preferred to ensure cache locality is never violated.26

## ---

**8\. Linear Algebra and Graph Abstraction**

While the micro-kernel handles the ternary matmul, the rest of the Transformer (Softmax, RMSNorm, RoPE) requires standard float math.

### **8.1 The Case for faer**

**faer** is a high-performance linear algebra library in pure Rust.28

* **Role:** Use faer for the non-quantized layers (Head, Embedding).  
* **Tiling Logic:** faer exposes its internal tiling logic. It is possible to adapt faer's blocking strategy but swap out its micro-kernel for the Ternaris VPOPCNTDQ kernel. This saves the effort of rewriting complex cache-oblivious tiling algorithms from scratch.

### **8.2 Integration with Candle**

The final assembly of Ternaris involves wrapping the optimized kernel into **candle**.

* **CustomOp Implementation:**  
  Rust  
  struct TernaryLinear {  
      weights: Arc\<QuantizedTernaryTensor\>,  
  }

  impl CustomOp1 for TernaryLinear {  
      fn cpu\_fwd(\&self, s: \&CpuStorage, l: \&Layout) \-\> Result\<CpuStorage\> {  
          // Call the AVX-512 micro-kernel here  
          // Manage pinning and tiling within this call  
          ternaris\_gemm\_kernel(...)  
      }  
  }

* **Compatibility:** This allows Ternaris to run any model supported by Candle (Llama, Mistral, Bert) simply by swapping the linear layers for TernaryLinear layers loaded from a BitNet-quantized file.

## ---

**9\. Conclusion and Roadmap**

The construction of **Ternaris** on **AMD Zen 5** is a sophisticated systems programming challenge that sits at the intersection of information theory (1.58-bit weights) and extreme hardware optimization (512-bit vector processing).  
The research unequivocally points to **Zen 5** as a superior platform for this workload due to its full-width execution units, provided the software stack is correctly engineered. The reliance on high-level generic code will result in failure; the solution demands a **vertical integration** of:

1. **std::arch** for the VPOPCNTDQ intrinsic (the compute engine).  
2. **memmap2 \+ Huge Pages** for the memory engine.  
3. **hwlocality \+ affinitypool** for the scheduling engine.  
4. **candle** for the graph runtime.

### **Strategic Recommendations**

1. **Fork bitnet-rs**: Do not start from zero. The existing bitnet-rs provides a working Candle implementation. The task is to surgically replace its compute kernel.  
2. **Benchmarking is Law**: Use criterion to benchmark the VPOPCNTDQ kernel against VDPBF16PS (bf16) kernels. If the bit-slicing overhead exceeds the popcount gains for small batches, hybrid approaches may be needed.  
3. **Target Zen 5 Explicitly**: Compile with \-C target-cpu=znver5 (or znver4 if 5 is unavailable in rustc) to unlock the full register file (ZMM0-31) and the most efficient instruction scheduling.

This architecture enables Ternaris to serve as a proof-of-existence for CPU-based high-fidelity LLM inference, potentially disrupting the current GPU hegemony for inference-only workloads.

## ---

**10\. Summary of Recommended Crate Stack**

| Category | Crate | Purpose in Ternaris |
| :---- | :---- | :---- |
| **Intrinsics** | std::arch | Access to \_mm512\_popcnt\_epi64 and AVX-512 ops. |
| **Memory** | memmap2 | Loading huge model files with Huge Page support (THP). |
| **Memory** | zerocopy | Casting loaded bytes to weight structures instantly without parsing. |
| **Topology** | hwlocality | Detecting Zen 5 CCD/L3 topology for thread optimization. |
| **Threading** | affinitypool | Pinning worker threads to specific Zen 5 cores/CCDs. |
| **Threading** | rayon | Parallelizing the workload across batch/heads with custom pools. |
| **Ternary** | bitnet-quant | Routines for Absmean quantization and weight packing. |
| **Reference** | bitnet-rs | Blueprint for the Transformer graph logic (Candle integration). |
| **Framework** | candle-core | Managing the computational graph and Tensor objects. |
| **Math** | faer | High-performance dense linear algebra for non-quantized layers. |
| **Profiling** | criterion | Micro-benchmarking the kernel loops to ensure 512-bit saturation. |

#### **Works cited**

1. Using the most unhinged AVX-512 instruction to make the fastest phrase search algo : r/rust, accessed January 25, 2026, [https://www.reddit.com/r/rust/comments/1i7kgvw/using\_the\_most\_unhinged\_avx512\_instruction\_to/](https://www.reddit.com/r/rust/comments/1i7kgvw/using_the_most_unhinged_avx512_instruction_to/)  
2. std\_detect/detect/arch/ x86.rs \- Rust Documentation, accessed January 25, 2026, [https://doc.rust-lang.org/src/std\_detect/detect/arch/x86.rs.html](https://doc.rust-lang.org/src/std_detect/detect/arch/x86.rs.html)  
3. Advice in memmap2 \- Rust \- Docs.rs, accessed January 25, 2026, [https://docs.rs/memmap2/latest/memmap2/enum.Advice.html](https://docs.rs/memmap2/latest/memmap2/enum.Advice.html)  
4. Advice in memmap2 \- Rust \- hotg-ai.github.io, accessed January 25, 2026, [https://hotg-ai.github.io/rune/crate-docs/memmap2/enum.Advice.html](https://hotg-ai.github.io/rune/crate-docs/memmap2/enum.Advice.html)  
5. HadrienG2/hwlocality: Rust bindings to Open MPI Portable Hardware Locality "hwloc" library, covering version 2.0 and above. \- GitHub, accessed January 25, 2026, [https://github.com/HadrienG2/hwlocality](https://github.com/HadrienG2/hwlocality)  
6. surrealdb/affinitypool: A Rust library for running blocking jobs on a dedicated thread pool with CPU core affinity per thread \- GitHub, accessed January 25, 2026, [https://github.com/surrealdb/affinitypool](https://github.com/surrealdb/affinitypool)  
7. succinctly \- crates.io: Rust Package Registry, accessed January 25, 2026, [https://crates.io/crates/succinctly](https://crates.io/crates/succinctly)  
8. Scheduling should be topology/NUMA aware · Issue \#319 · rayon-rs/rayon \- GitHub, accessed January 25, 2026, [https://github.com/rayon-rs/rayon/issues/319](https://github.com/rayon-rs/rayon/issues/319)  
9. bitnet-quant \- crates.io: Rust Package Registry, accessed January 25, 2026, [https://crates.io/crates/bitnet-quant](https://crates.io/crates/bitnet-quant)  
10. rust-crypto 0.2.36 \- Docs.rs, accessed January 25, 2026, [https://docs.rs/crate/rust-crypto/latest/source/src/aessafe.rs](https://docs.rs/crate/rust-crypto/latest/source/src/aessafe.rs)  
11. core/stdarch/crates/core\_arch/src/x86/ avx512vpopcntdq.rs \- Rust Documentation, accessed January 25, 2026, [https://doc.rust-lang.org/src/core/stdarch/crates/core\_arch/src/x86/avx512vpopcntdq.rs.html](https://doc.rust-lang.org/src/core/stdarch/crates/core_arch/src/x86/avx512vpopcntdq.rs.html)  
12. "Option  
13. \_mm\_prefetch in core::arch::x86\_64 \- Rust, accessed January 25, 2026, [https://doc.rust-lang.org/beta/core/arch/x86\_64/fn.\_mm\_prefetch.html](https://doc.rust-lang.org/beta/core/arch/x86_64/fn._mm_prefetch.html)  
14. tracel-ai/burn: Burn is a next generation tensor library and Deep Learning Framework that doesn't compromise on flexibility, efficiency and portability. \- GitHub, accessed January 25, 2026, [https://github.com/tracel-ai/burn](https://github.com/tracel-ai/burn)  
15. huggingface/candle: Minimalist ML framework for Rust \- GitHub, accessed January 25, 2026, [https://github.com/huggingface/candle](https://github.com/huggingface/candle)  
16. Getting started with Candle 🕯️. Rust based Machine Learning framework… | by Cursor, accessed January 25, 2026, [https://medium.com/@cursor0p/getting-started-with-candle-%EF%B8%8F-535d7a85e30a](https://medium.com/@cursor0p/getting-started-with-candle-%EF%B8%8F-535d7a85e30a)  
17. suzuke/bitnet\_rs: An unofficial implementation of BitNet \- GitHub, accessed January 25, 2026, [https://github.com/suzuke/bitnet\_rs](https://github.com/suzuke/bitnet_rs)  
18. tomsanbear/bitnet-rs: Implementing the BitNet model in Rust \- GitHub, accessed January 25, 2026, [https://github.com/tomsanbear/bitnet-rs](https://github.com/tomsanbear/bitnet-rs)  
19. Huge page size support in for mmap \- MAP\_HUGE\_2MB, MAP\_HUGE\_1GB · Issue \#1700 · rust-lang/libc \- GitHub, accessed January 25, 2026, [https://github.com/rust-lang/libc/issues/1700](https://github.com/rust-lang/libc/issues/1700)  
20. zerocopy \- Rust \- Docs.rs, accessed January 25, 2026, [https://docs.rs/zerocopy/](https://docs.rs/zerocopy/)  
21. Zero-copy using Bytes \- help \- The Rust Programming Language Forum, accessed January 25, 2026, [https://users.rust-lang.org/t/zero-copy-using-bytes/98143](https://users.rust-lang.org/t/zero-copy-using-bytes/98143)  
22. ringmpsc/RUST\_STORY.md at main \- GitHub, accessed January 25, 2026, [https://github.com/boonzy00/ringmpsc/blob/main/RUST\_STORY.md](https://github.com/boonzy00/ringmpsc/blob/main/RUST_STORY.md)  
23. prefetch\_read\_instruction in std::intrinsics \- Rust, accessed January 25, 2026, [https://doc.rust-lang.org/std/intrinsics/fn.prefetch\_read\_instruction.html](https://doc.rust-lang.org/std/intrinsics/fn.prefetch_read_instruction.html)  
24. hwlocality: Rust bindings for the hwloc library \- Crates.io, accessed January 25, 2026, [https://crates.io/crates/hwlocality](https://crates.io/crates/hwlocality)  
25. core\_affinity \- crates.io: Rust Package Registry, accessed January 25, 2026, [https://crates.io/crates/core\_affinity](https://crates.io/crates/core_affinity)  
26. Multiple Thread Pools in Rust | Piotr Kołaczkowski, accessed January 25, 2026, [https://pkolaczk.github.io/multiple-threadpools-rust/](https://pkolaczk.github.io/multiple-threadpools-rust/)  
27. ThreadPool in rayon \- Rust \- Docs.rs, accessed January 25, 2026, [https://docs.rs/rayon/latest/rayon/struct.ThreadPool.html](https://docs.rs/rayon/latest/rayon/struct.ThreadPool.html)  
28. faer\_core \- Rust \- Docs.rs, accessed January 25, 2026, [https://docs.rs/faer-core](https://docs.rs/faer-core)  
29. faer-rs/paper.md at main \- GitHub, accessed January 25, 2026, [https://github.com/sarah-quinones/faer-rs/blob/main/paper.md](https://github.com/sarah-quinones/faer-rs/blob/main/paper.md)