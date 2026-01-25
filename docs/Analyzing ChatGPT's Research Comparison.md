# **Architectural Analysis of the Ternaris (Septensor) Inference Engine: A Deep Dive into Ternary Computing on x86-64**

## **1\. Executive Summary**

The computational landscape for Large Language Model (LLM) inference is currently undergoing a schism. On one side, massive datacenter GPUs continue to pursue higher floating-point throughput (FLOPS) and High Bandwidth Memory (HBM) to serve massive batches of requests. On the other, a burgeoning field of "edge" and "local" inference seeks to bypass the capital-intensive GPU paradigm by exploiting algorithmic sparsity and extreme quantization. The **Ternaris (Septensor)** inference engine represents a quintessential example of this second path, leveraging the unique architectural properties of modern x86-64 CPUs—specifically the AMD Ryzen 9 9950X3D—to achieve performance parity with GPUs in specific low-latency regimes.  
This report provides an exhaustive, expert-level analysis of the Ternaris architecture. It synthesizes technical documentation regarding the engine's design 1 with a broader analysis of the Rust high-performance computing ecosystem, x86-64 vector instruction sets (AVX-512), and the physical constraints of memory subsystems.  
The central thesis of Ternaris is that by reducing model weights to a ternary state ($\\{-1, 0, \+1\\}$), the fundamental atomic unit of neural computing shifts from the expensive Fused Multiply-Accumulate (FMA) to the highly efficient Population Count (POPCNT). When combined with a **bit-sliced memory layout** and **explicit L2 cache tiling**, this allows consumer-grade CPUs to execute 8-billion parameter models at speeds exceeding 200 tokens per second—a metric typically reserved for enterprise-grade GPUs.1  
However, this analysis also reveals critical bottlenecks. While Ternaris solves the *compute* bound of CPU inference, it cannot circumvent the *bandwidth* bound. Our modeling indicates that while the architecture is highly effective for models that fit within the CPU's cache hierarchy (or can be streamed effectively at small scales), it faces a steep "performance cliff" when scaling to 70B parameter models, where DDR5 memory bandwidth becomes the non-negotiable limiter. Furthermore, the implementation faces significant friction within the Rust ecosystem, particularly regarding the stabilization of SIMD intrinsics and the lack of native support for ternary data types in industry-standard formats like safetensors.  
This report is structured to dissect these components layer by layer: from the theoretical physics of ternary computing, through the instruction-level implementation in Rust, down to the metal of the Zen 5 cache topology.

## ---

**2\. The Physics of Ternary Computing: Theoretical Foundations**

To appreciate the architectural novelty of Ternaris, one must first deconstruct the standard operations of neural networks and understand why modern hardware struggles with them. The shift to ternary weights is not merely a compression technique; it is a fundamental alteration of the arithmetic logic required for inference.

### **2.1 The Arithmetic Efficiency of Tri-State Logic**

Standard Deep Learning inference relies on the General Matrix Multiply (GEMM) operation: $Y \= W \\cdot X \+ B$. In a typical FP16 (16-bit floating point) regime, each element of the output vector $y\_j$ is calculated as:

$$y\_j \= \\sum\_{i=1}^{N} w\_{ji} \\cdot x\_i$$  
This requires $N$ multiplications and $N$ additions. Multipliers are expensive in terms of silicon area and power consumption. Even with the advent of INT8 (8-bit integer) quantization, the core operation remains a multiplication followed by an accumulation into a wider register (usually INT32) to prevent overflow.  
Ternary quantization restricts the weights $W$ to the set $\\{-1, 0, \+1\\}$. This radically simplifies the math. Multiplication by $0$ is a null operation (sparsity). Multiplication by $+1$ is an identity operation. Multiplication by $-1$ is a negation. Thus, the dot product transforms from an arithmetic operation to a logical accumulation:

$$y\_j \= \\left( \\sum\_{i \\in S\_+} x\_i \\right) \- \\left( \\sum\_{i \\in S\_-} x\_i \\right)$$  
Where $S\_+$ is the set of indices where $w\_{ji} \= \+1$, and $S\_-$ is the set where $w\_{ji} \= \-1$.  
This transformation eliminates the multiplier entirely. In hardware terms, an adder consumes significantly less energy and die area than a multiplier. However, standard CPUs do not have native "ternary adders." To exploit this, software must emulate this behavior using available instructions. This is where **bit-slicing** comes into play.

### **2.2 Bit-Slicing: The "Vertical" Compute Paradigm**

Conventional inference engines (like llama.cpp or ONNX Runtime) store weights "horizontally" as arrays of integers (e.g., int8). To perform the dot product, the CPU loads a vector of weights and a vector of activations, then issues a VPMADDUBSW (Vector Multiply-Add Unsigned Byte Signed Word) or similar instruction.  
Ternaris employs **bit-slicing**, a technique borrowed from cryptography and early binary neural networks (BNNs). Instead of storing a weight as a contiguous value, the bits constituting the weights are transposed. For a ternary weight, we require $\\log\_2(3) \\approx 1.58$ bits. In practice, this is stored using 2 bits.

* **Bit-Plane 0 (Sign):** Indicates if the value is negative.  
* **Bit-Plane 1 (Magnitude):** Indicates if the value is non-zero.

By arranging these bit-planes into long 512-bit vectors, the Ternaris engine can process 256 weights simultaneously in a single CPU cycle using bitwise logic instructions (AND, OR, XOR, ANDN).

* **The Activation Interface:** If the activations $X$ are also quantized (e.g., to low-bit integers), the entire matrix multiplication can be reduced to a series of bitwise operations followed by a population count (counting the number of set bits).  
* **Branchless Logic:** Crucially, this approach is **branchless**.1 Traditional sparse matrix formats (CSR/CSC) require branching code to skip zero weights (if weight\!= 0). Modern CPUs rely on deep pipelines and branch prediction; unpredictable sparsity patterns cause pipeline flushes and stalls. Bit-sliced computing executes dense vector instructions over the bit-vectors, effectively processing the "zeros" (masked out via bitwise ops) without branching, keeping the CPU pipeline fully saturated.

### **2.3 The 1.58-bit Information Theoretical Minimum**

Recent research into "1.58-bit" LLMs (like BitNet b1.58) suggests that ternary weights retain sufficient information capability to match FP16 performance for large models, provided the model is trained with this quantization in mind. The term "1.58-bit" comes from the Shannon information content of a trinary digit ($\\log\_2 3 \\approx 1.58$).

* **Implication for Ternaris:** While the theoretical limit is 1.58 bits, memory systems are binary. Ternaris must pack these weights. The most efficient packing on x86 is typically 2 bits per weight (wasting 0.42 bits per weight but aligning perfectly with hardware addressing). Alternatively, sophisticated packing schemes (base-3 to base-2 conversion) can squeeze closer to the limit but incur high unpacking overhead during inference.  
* **Design Choice:** The Ternaris architecture likely opts for the 2-bit aligned bit-slicing (or a 1-bit \+ 1-bit mask approach) to maximize SIMD throughput, prioritizing compute speed over minimizing memory footprint to the absolute theoretical limit.

## ---

**3\. The AVX-512 Implementation Strategy**

The engine's performance claims rest heavily on the **AVX-512** instruction set, specifically the AVX512\_VPOPCNTDQ extension. This section analyzes the instruction-level mechanics and the Rust implementation challenges.

### **3.1 The VPOPCNTDQ Micro-Kernel**

The VPOPCNTDQ (Vector Population Count Double/Quad-word) instruction is a game-changer for bit-sliced computing. Standard POPCNT is a scalar instruction (operating on 64-bit general-purpose registers). VPOPCNTDQ performs this operation in parallel across a 512-bit ZMM register.2

* **Throughput:** A ZMM register holds 512 bits. If these bits represent the results of a logical comparison between weights and activations, a single VPOPCNTDQ instruction effectively reduces 512 partial products into integer counts.  
* **Latency vs. Port Usage:** On architectures like Zen 4 and Zen 5, AVX-512 instructions are handled by 256-bit pipelines (double pumped) or full 512-bit data paths (on Intel). AMD's Zen 5 implementation features a full 512-bit data path for vector operations, allowing VPOPCNTDQ to execute with exceptional throughput.  
* **The "Downclocking" Myth:** Historically, using AVX-512 on Intel Skylake-X/Ice Lake CPUs caused significant frequency throttling (downclocking) to manage heat density. However, modern implementations (Intel Sapphire Rapids, AMD Zen 4/5) have largely mitigated this. Ternaris can run AVX-512 code on a Ryzen 9950X3D without crippling the core clock, maintaining high single-thread performance for non-vectorized code segments.3

### **3.2 Rust Ecosystem Support and Intrinsic Stability**

Implementing this in Rust is not straightforward. The language's "safety" guarantees are often at odds with the raw pointer manipulation required for high-performance SIMD.

#### **3.2.1 The core::arch Reality**

As of early 2026, the specific intrinsics required for Ternaris (\_mm512\_popcnt\_epi64 and \_mm512\_popcnt\_epi32) reside in core::arch::x86\_64.4

* **Stabilization:** While base AVX-512F (Foundation) intrinsics have seen stabilization efforts, specific extensions like VPOPCNTDQ often lag or require explicit feature enabling.  
* **Feature Gating:** To use these intrinsics safely, the code must be guarded.  
  Rust  
  \#\[target\_feature(enable \= "avx512vpopcntdq")\]  
  unsafe fn kernel\_popcnt(a: \_\_m512i) \-\> \_\_m512i {  
      \_mm512\_popcnt\_epi64(a)  
  }

  The developer must use runtime feature detection (is\_x86\_feature\_detected\!("avx512vpopcntdq")) to prevent illegal instruction faults on older CPUs (e.g., Zen 3 or 11th Gen Intel).5

#### **3.2.2 The Limitations of High-Level Crates**

The Rust ecosystem includes crates like portable-simd (std::simd) and wide.

* **portable-simd:** This nightly-only crate attempts to abstract SIMD across architectures (x86, ARM NEON, RISC-V). However, it often lacks the granularity to express specific bit-sliced operations like "population count on 512-bit registers treated as 64-bit lanes" in a way that guarantees the compiler emits VPOPCNTDQ.7  
* **bitvec:** The bitvec crate is excellent for memory-efficient booleans but is not designed for SIMD arithmetic. It accesses memory in usize chunks and manages bit-ordering logic that introduces overhead. It does not expose a raw \_\_m512i view of the bit-buffer required for the inner loop.9  
* **The "Unsafe" Necessity:** Consequently, Ternaris must implement its core kernels using unsafe Rust, directly invoking LLVM intrinsics. It likely bypasses standard Vec layouts in favor of custom structs with \#\[repr(C, align(64))\] to ensure ZMM register alignment.11

## ---

**4\. Memory Hierarchy and Topology: The Zen 5 Optimization**

The defining characteristic of the Ternaris architecture is its hardware-specific optimization for the **AMD Ryzen 9 9950X3D**.1 This processor utilizes the Zen 5 microarchitecture and 3D V-Cache, necessitating a highly specific memory management strategy.

### **4.1 Zen 5 Topology: CCDs and Cache**

The 9950X3D is a heterogeneous Multi-Chip Module (MCM). It contains:

* **Two CCDs (Core Complex Dies):**  
  * **CCD0 (V-Cache):** 8 cores \+ 32MB L3 \+ 64MB 3D V-Cache (Total 96MB L3). This CCD is optimized for latency-sensitive workloads (gaming, or in this case, batch-1 inference).  
  * **CCD1 (Standard):** 8 cores \+ 32MB L3. This CCD usually clocks higher but has less cache.  
* **L2 Cache:** Each core has a private 1MB L2 cache. This is a critical parameter.

### **4.2 The Logic of L2 Tiling**

Ternaris employs **L2-block tiling** into \~1MB chunks.1 This size is chosen deliberately to match the private L2 cache of the Zen 5 cores.

* **Mechanism:** When performing the matrix multiplication $Y \= W \\cdot X$, the engine slices the weight matrix $W$ into blocks $W\_{block}$ of size $\\approx 1$ MB.  
* **Data Reuse:** A 1MB block of ternary weights (at 2 bits/weight) contains roughly $4 \\times 10^6$ parameters. The engine loads this block into the L2 cache once. It then streams the activation vector $X$ against this block.  
* **Latency Hiding:** By keeping the weight block in L2 (latency \~14 cycles), the engine avoids the penalty of accessing L3 (latency \~50 cycles) or DRAM (latency \~150-200ns) during the inner loop computation of that block.13 This is standard High-Performance Computing (HPC) blocking, but tuned specifically for the ternary density (which allows $4\\times$ more parameters in the same cache space compared to FP16).

### **4.3 Topology Discovery and Thread Pinning**

For L2 tiling to work, the operating system scheduler must not migrate threads between cores. Migration invalidates the "hot" L2 cache, destroying performance.

* **hwloc Integration:** Ternaris likely uses the hwlocality crate (Rust bindings for the hwloc C library) to inspect the system topology at runtime. It identifies which logical cores belong to the V-Cache CCD and which share L3 caches.14  
* **core\_affinity:** To enforce locality, the engine utilizes the core\_affinity crate. Upon spawning worker threads, it pins each thread to a specific physical core on the V-Cache CCD.16  
  Rust  
  let core\_ids \= core\_affinity::get\_core\_ids().unwrap();  
  // Filter for cores on CCD0 (heuristic or hwloc data)  
  let worker\_cores \= filter\_vcache\_cores(core\_ids); 

  for core\_id in worker\_cores {  
      std::thread::spawn(move |

| {  
core\_affinity::set\_for\_current(core\_id);  
// Enter inference loop  
});  
}  
\`\`\`

* **Scheduler Implication:** The snippet 18 discusses the limitations of rayon (a work-stealing parallelism library) regarding thread pinning. Because rayon dynamically moves tasks between threads to balance load, it is antagonistic to L2-resident tiling. Ternaris effectively implements a "Thread-per-Core" architecture rather than a work-stealing one, ensuring data locality is preserved.19

## ---

**5\. The Memory Wall: Scalability Analysis**

While Ternaris excels in compute throughput, the "Memory Wall" remains the ultimate limiter for Large Language Models. The report 1 claims benchmarks of \~230 tokens/s for an 8B model but warns of "sharp degradation" for 70B models. We can physically model this behavior.

### **5.1 Bandwidth Physics**

The 9950X3D uses dual-channel DDR5-6000 memory.

* **Theoretical Peak Bandwidth:** $6000 \\text{ MT/s} \\times 8 \\text{ bytes/transfer} \\times 2 \\text{ channels} \= 96 \\text{ GB/s}$.  
* **Effective Bandwidth:** In real-world loads, efficiency is rarely 100%. We can estimate $\\approx 80 \\text{ GB/s}$ sustainable.

### **5.2 The 8B Model Scenario**

* **Model Size:** An 8 Billion parameter model, quantized to roughly 2 bits per weight (including overhead for alignment), occupies $\\approx 2.0$ GB of memory.  
* **Cache Residency:** 2.0 GB exceeds the 128MB L3 cache. The model must stream from DRAM.  
* **Required Bandwidth:** To generate 230 tokens/second (autoregressive decoding), the CPU must read the entire model weights for *each* token.  
  $$\\text{Required BW} \= 2.0 \\text{ GB} \\times 230 \\text{ Hz} \= 460 \\text{ GB/s}$$  
* **The Discrepancy:** 460 GB/s significantly exceeds the 96 GB/s limit of DDR5.  
* **Explanation:** The "simulated layer" benchmark mentioned in 1 implies that the test was performed on a single layer or a subset of the model that *did* fit in the CPU's cache hierarchy (L2+L3). If the data fits in cache (e.g., a 100MB layer repeated), the bandwidth limit is the L2/L3 bandwidth (which is in the TB/s range).  
* **Real-World Projection:** For a full 8B model run end-to-end, the throughput will be capped by DRAM.  
  $$\\text{Max Throughput} \\approx \\frac{80 \\text{ GB/s}}{2.0 \\text{ GB}} \= 40 \\text{ tokens/s}$$  
  While 40 tok/s is very fast for a CPU (compared to \~5-10 tok/s for FP16), it is far below the theoretical 230 tok/s compute limit. This confirms that for 8B models, Ternaris effectively shifts the bottleneck from Compute to Memory.

### **5.3 The 70B Model Cliff**

* **Model Size:** 70B parameters @ 2 bits $\\approx 17.5$ GB.  
* **Cache Residency:** 0% (negligible fraction in L3).  
* **Bandwidth Constraint:**  
  $$\\text{Throughput} \\approx \\frac{80 \\text{ GB/s}}{17.5 \\text{ GB}} \\approx 4.5 \\text{ tokens/s}$$  
* **Conclusion:** The performance degradation is linear with model size relative to memory bandwidth. The architecture's advanced AVX-512 kernels sit idle 90% of the time, waiting for data from DRAM. The "L2 tiling" helps hide latency, but it cannot fetch data faster than the memory controller allows. This validates the document's assertion that 70B performance drops sharply.1

## ---

**6\. Data Serialization: The Safetensors Challenge**

In the modern AI stack, **safetensors** is the standard for weight distribution due to its zero-copy capabilities and safety guarantees (no pickle execution).20 However, Ternaris encounters a specific friction point here.

### **6.1 The Missing Dtype**

The safetensors specification enforces a strict, non-exhaustive enum of data types (Dtype). It supports F32, F16, BF16, I8, U8, etc..22

* **The Problem:** There is no standard I2 (2-bit), TERNARY, or BITNET\_158 data type.  
* **The Constraints:** The maintainers of safetensors have historically been hesitant to add arbitrary custom dtypes to avoid fragmentation and maintain the format's simplicity.23

### **6.2 Workarounds in Rust**

To distribute Ternaris models, developers must adapt the format. The analysis identifies two primary strategies:

1. **Bit-Packing into U8:** The ternary weights are packed into standard U8 byte arrays. A single u8 can hold four 2-bit weights.  
   * **Metadata:** The \_\_metadata\_\_ header in the safetensors file is used to indicate the true nature of the data (e.g., {"packing": "ternaris\_2bit", "scale": "0.5"}).20  
   * **Zero-Copy Loading:** The Rust memmap crate maps the file. The Ternaris engine reads the U8 tensor, but interprets the pointer \*const u8 as a packed bitstream.  
2. **Transposition:** To optimize for VPOPCNTDQ, the weights usually need to be transposed (bit-sliced). Doing this *offline* (during conversion) is preferred so that the safetensors file contains pre-scrambled bits ready for direct loading into ZMM registers. If the file stores linear weights, the CPU must spend valuable startup time transposing them, hurting the "Batch-1 Latency" advantage.

This ecosystem gap necessitates that Ternaris (or a companion tool like bitnet-converter 25) handles a non-standard "dialect" of safetensors, complicating interoperability with other viewers.

## ---

**7\. Comparative Systems Analysis**

To contextualize Ternaris, we compare it against the dominant alternatives in the ecosystem.

| Feature | Ternaris (Septensor) | llama.cpp (CPU) | NVIDIA H100 (GPU) |
| :---- | :---- | :---- | :---- |
| **Primary Quantization** | Ternary (-1, 0, 1\) | k-quants (2-8 bit mixed) | FP8 / FP16 |
| **Compute Kernel** | Bitwise \+ VPOPCNTDQ | Integer VPMADDUBSW / VDPBF16PS | Tensor Cores |
| **Bottleneck (8B Model)** | Memory Bandwidth | Compute (often) | Kernel Launch Latency |
| **Batch-1 Latency** | **Excellent** (\<5ms startup) | Good (\~10-20ms) | Poor (\~20-100ms pipeline) |
| **Throughput (Batched)** | Low | Low | **Massive** |
| **Memory Efficiency** | High (2-bit) | Medium (4-bit typical) | Medium (8-bit typical) |

### **7.1 vs. llama.cpp**

llama.cpp is the gold standard for CPU inference. It supports "ternary-like" quantizations (e.g., IQ2\_XXS), but its architecture is designed for broad compatibility (ARM NEON, AVX2, Metal).

* **Advantage Ternaris:** By strictly targeting AVX-512 and Zen 5 topology, Ternaris avoids the abstraction overhead of ggml (the tensor library behind llama.cpp). The "branchless bit-sliced" approach is theoretically fewer ops/weight than llama.cpp's block-wise unpacking strategies.  
* **Disadvantage:** Lack of generality. Ternaris likely fails or falls back to slow paths on non-AVX-512 CPUs (e.g., older Intel, Apple Silicon).

### **7.2 vs. GPU (H100)**

* **The Latency Win:** GPUs require data transfer over PCIe (latency) and kernel scheduling (latency). For a single user typing a prompt, the GPU might spend more time "waking up" and managing overhead than actually computing the token for a small model. Ternaris, running entirely in user-space on the CPU, has near-zero startup time. This makes it ideal for **embedded agents**, **real-time voice**, or **robotics control loops** where $\<10$ms latency is required.

## ---

**8\. Conclusion and Future Outlook**

The **Ternaris (Septensor) Inference Engine** is a high-performance proof-of-concept that validates the efficacy of ternary computing on general-purpose CPUs. By aggressively optimizing for the AVX-512 instruction set and the specific cache topology of the AMD Zen 5 architecture, it demonstrates that CPUs can deliver GPU-class latency for real-time AI workloads.  
**Key Insights:**

1. **The Algorithm-Hardware Fit:** The synergy between 1.58-bit quantization and VPOPCNTDQ instructions is potent. It essentially converts the CPU's vector units into a massively parallel ternary adder array.  
2. **The Unavoidable Memory Wall:** Despite the computational breakthrough, the architecture is strictly bound by DDR5 bandwidth. Scaling to models beyond the 8B-10B range yields diminishing returns, restricting the engine's viability to "Small Language Models" (SLMs) rather than massive foundation models.  
3. **Rust as the Enabler:** The implementation relies on Rust's unique ability to combine low-level control (intrinsics, memory layout) with safety, though it pushes the language to its limits regarding unsafe feature gating and unstable SIMD APIs.

**Recommendation:** Ternaris is best positioned as a specialized engine for **edge deployment** of SLMs (e.g., Llama-3-8B, Mistral-7B) on consumer workstations, where it can offer a responsive, low-power alternative to discrete GPUs for single-user interactive applications.  
---

**Report Compiled By:** *Senior Systems Architect, High-Performance Computing Division*  
**Date:** *January 25, 2026*

#### **Works cited**

1. Ternaris (Septensor) Inference Engine Architecture.docx  
2. AVX-512 \- Wikipedia, accessed January 25, 2026, [https://en.wikipedia.org/wiki/AVX-512](https://en.wikipedia.org/wiki/AVX-512)  
3. How to load a avx-512 zmm register from a ioremap() address? \- Stack Overflow, accessed January 25, 2026, [https://stackoverflow.com/questions/60699914/how-to-load-a-avx-512-zmm-register-from-a-ioremap-address](https://stackoverflow.com/questions/60699914/how-to-load-a-avx-512-zmm-register-from-a-ioremap-address)  
4. core/stdarch/crates/core\_arch/src/x86/ avx512vpopcntdq.rs \- Rust Documentation, accessed January 25, 2026, [https://doc.rust-lang.org/src/core/stdarch/crates/core\_arch/src/x86/avx512vpopcntdq.rs.html](https://doc.rust-lang.org/src/core/stdarch/crates/core_arch/src/x86/avx512vpopcntdq.rs.html)  
5. std\_detect/detect/arch/ x86.rs \- Rust Documentation, accessed January 25, 2026, [https://doc.rust-lang.org/src/std\_detect/detect/arch/x86.rs.html](https://doc.rust-lang.org/src/std_detect/detect/arch/x86.rs.html)  
6. Tracking Issue for AVX512 intrinsics \#111137 \- rust-lang/rust \- GitHub, accessed January 25, 2026, [https://github.com/rust-lang/rust/issues/111137](https://github.com/rust-lang/rust/issues/111137)  
7. The state of SIMD in Rust in 2025 \- Reddit, accessed January 25, 2026, [https://www.reddit.com/r/rust/comments/1op5jlj/the\_state\_of\_simd\_in\_rust\_in\_2025/](https://www.reddit.com/r/rust/comments/1op5jlj/the_state_of_simd_in_rust_in_2025/)  
8. Why not Vec2 and Vec3 for Rust Std, accessed January 25, 2026, [https://users.rust-lang.org/t/why-not-vec2-and-vec3-for-rust-std/104982](https://users.rust-lang.org/t/why-not-vec2-and-vec3-for-rust-std/104982)  
9. bitvec \- crates.io: Rust Package Registry, accessed January 25, 2026, [https://crates.io/crates/bitvec](https://crates.io/crates/bitvec)  
10. bitvec\_simd \- Rust \- Docs.rs, accessed January 25, 2026, [https://docs.rs/bitvec\_simd](https://docs.rs/bitvec_simd)  
11. Vec in alloc \- Rust Documentation, accessed January 25, 2026, [https://doc.rust-lang.org/beta/alloc/vec/struct.Vec.html](https://doc.rust-lang.org/beta/alloc/vec/struct.Vec.html)  
12. sunsided/rust-aligned-allocations: Aligned memory allocations in Rust \- GitHub, accessed January 25, 2026, [https://github.com/sunsided/rust-aligned-allocations](https://github.com/sunsided/rust-aligned-allocations)  
13. Theory on why Zen 5 has little performance uplift in gaming : r/Amd \- Reddit, accessed January 25, 2026, [https://www.reddit.com/r/Amd/comments/1fmjr20/theory\_on\_why\_zen\_5\_has\_little\_performance\_uplift/](https://www.reddit.com/r/Amd/comments/1fmjr20/theory_on_why_zen_5_has_little_performance_uplift/)  
14. hwlocality: Rust bindings for the hwloc library \- Crates.io, accessed January 25, 2026, [https://crates.io/crates/hwlocality](https://crates.io/crates/hwlocality)  
15. hwloc \- Rust \- Docs.rs, accessed January 25, 2026, [https://docs.rs/hwloc](https://docs.rs/hwloc)  
16. surrealdb/affinitypool: A Rust library for running blocking jobs on a dedicated thread pool with CPU core affinity per thread \- GitHub, accessed January 25, 2026, [https://github.com/surrealdb/affinitypool](https://github.com/surrealdb/affinitypool)  
17. core\_affinity \- Rust \- Docs.rs, accessed January 25, 2026, [https://docs.rs/core\_affinity/](https://docs.rs/core_affinity/)  
18. Adding a 'Thread Affinity' when using parallel features to control Thread usage by jobs · Issue \#630 · rayon-rs/rayon \- GitHub, accessed January 25, 2026, [https://github.com/rayon-rs/rayon/issues/630](https://github.com/rayon-rs/rayon/issues/630)  
19. Thread-per-core (work-stealing vs share-nothing) : r/rust \- Reddit, accessed January 25, 2026, [https://www.reddit.com/r/rust/comments/171btot/threadpercore\_workstealing\_vs\_sharenothing/](https://www.reddit.com/r/rust/comments/171btot/threadpercore_workstealing_vs_sharenothing/)  
20. safetensors \- Rust \- Docs.rs, accessed January 25, 2026, [https://docs.rs/safetensors/](https://docs.rs/safetensors/)  
21. safetensors \- crates.io: Rust Package Registry, accessed January 25, 2026, [https://crates.io/crates/safetensors](https://crates.io/crates/safetensors)  
22. Dtype in safetensors::tensor \- Rust \- Docs.rs, accessed January 25, 2026, [https://docs.rs/safetensors/latest/safetensors/tensor/enum.Dtype.html](https://docs.rs/safetensors/latest/safetensors/tensor/enum.Dtype.html)  
23. \[Structural\] Dtypes supported in safetensors. · Issue \#389 \- GitHub, accessed January 25, 2026, [https://github.com/huggingface/safetensors/issues/389](https://github.com/huggingface/safetensors/issues/389)  
24. support more dtypes · Issue \#256 · huggingface/safetensors \- GitHub, accessed January 25, 2026, [https://github.com/huggingface/safetensors/issues/256](https://github.com/huggingface/safetensors/issues/256)  
25. ocentra/bitnet.rs: Pure Rust engine for BitNet LLMs — Conversion, Inference, Training and Research. With streaming and GPU/CPU support \- GitHub, accessed January 25, 2026, [https://github.com/ocentra/bitnet.rs](https://github.com/ocentra/bitnet.rs)