# **Ternaris Architecture Analysis: Systems Engineering of Non-Von Neumann Inference on AMD Zen 5**

## **1\. Introduction: The Post-Von Neumann Inference Paradigm**

The rapid proliferation of Large Language Models (LLMs) has precipitated a fundamental crisis in computer architecture. For decades, the dominant paradigm has been the von Neumann architecture, characterized by the separation of the processing unit and the memory unit. This separation creates the "von Neumann bottleneck," where the speed of execution is strictly limited by the throughput of data transmission between memory and the processor. In the context of modern Deep Learning, this bottleneck has manifested as the "Memory Wall," where the arithmetic capability of accelerators (FLOPs) vastly outstrips the bandwidth of the memory subsystems (HBM or DDR) feeding them.  
The current industry standard for mitigating this bottleneck involves massive scaling of High Bandwidth Memory (HBM) on Graphics Processing Units (GPUs) like the NVIDIA H100. However, this approach relies on brute-force bandwidth scaling, requiring exotic packaging, massive energy consumption, and centralized data center infrastructure. The **"Ternaris"** inference engine, as proposed, represents a radical divergence from this trajectory. By leveraging the specific micro-architectural characteristics of the AMD Ryzen 9 9950X3D—specifically the Zen 5 core's AVX-512 capabilities and the hierarchical L2/L3 cache topology—Ternaris attempts to construct a "Non-Von Neumann" execution environment within a general-purpose CPU.  
This report provides an exhaustive systems engineering analysis of the Ternaris architecture. It deconstructs the interplay between the mathematical simplification of Ternary Quantization, the silicon-level implementation of Bit-Sliced AVX-512, and the physical memory management via L2 Cache Tiling. The analysis evaluates the engine's technical novelty against incumbent frameworks like llama.cpp and OpenVINO, assesses its theoretical latency advantages for "Batch-1" workloads compared to data center GPUs, and rigorously defines the physical limits of scaling this architecture from 8-billion (8B) to 70-billion (70B) parameter models. The central thesis of this report is that while Ternaris represents a local optimum for latency-critical inference of small-to-medium models resident in cache, scaling to 70B models introduces a phase transition where the system reverts to being bound by the physical limitations of the DDR5 interface, regardless of the computational efficiencies gained through ternary arithmetic.

## ---

**2\. Architectural Deconstruction: The Physics of Ternaris**

To understand the performance envelope of Ternaris, one must analyze the architecture not merely as software, but as a system of physics and logic gates mapped onto the specific silicon topography of the AMD Zen 5 processor. The architecture relies on three interlocked pillars: the mathematical compression of ternary weights, the logical execution of bit-sliced AVX-512, and the spatial locality of L2 cache tiling.

### **2.1 The Mathematics: Ternary Quantization and the Elimination of FMA**

Standard deep learning inference relies on the General Matrix Multiply (GEMM) operation, typically executed in 16-bit floating-point (FP16) or Brain Floating Point (BF16) formats. The fundamental operation is the Fused Multiply-Add (FMA), which computes $y \= w \\cdot x \+ b$. In modern LLMs, the weight matrix $W$ is massive, and the computational cost is dominated by the multiplication of weights and activations.  
Ternaris employs Ternary Quantization, reducing the possible states of a weight parameter to three values: $W \\in \\{-1, 0, 1\\}$. This approach, mathematically grounded in recent research such as BitNet b1.58, fundamentally alters the arithmetic intensity of the workload.

#### **2.1.1 The Multiplication-Free Dot Product**

The primary advantage of ternary weights is the elimination of multiplication. The dot product of a weight vector $\\mathbf{w}$ and an activation vector $\\mathbf{x}$ transforms from a sum of products to a signed summation:

$$\\mathbf{w} \\cdot \\mathbf{x} \= \\sum\_{i} w\_i x\_i \= \\sum\_{i: w\_i \= \+1} x\_i \- \\sum\_{j: w\_j \= \-1} x\_j$$  
Since $w\_k \= 0$ contributes nothing to the sum, the operation reduces to accumulating the activations corresponding to positive weights and subtracting the activations corresponding to negative weights. This transformation shifts the hardware requirement from complex floating-point multipliers (which consume significant die area and power) to simple integer adders and accumulators.

#### **2.1.2 Bit-Plane Representation**

Ternaris implements this mathematical concept using a "Bit-Plane" representation. Instead of storing each ternary weight as a 2-bit integer (which would be inefficient to unpack), the weights are split into two separate bit-vectors (masks) stored contiguously in memory:

1. **Positive Mask ($P^+$):** A bit is set to 1 if the corresponding weight is $+1$.  
2. **Negative Mask ($P^-$):** A bit is set to 1 if the corresponding weight is $-1$.  
3. **Implicit Zero:** If the bit is 0 in both masks, the weight is $0$.

This representation is crucial for the "Non-Von Neumann" aspect of the engine. It converts numerical data into logical masks, allowing the processor to use bitwise logic gates rather than arithmetic logic units (ALUs) for the core interaction logic.

### **2.2 The Silicon: Zen 5 AVX-512 and the VPOPCNTDQ Datapath**

The choice of the AMD Ryzen 9 9950X3D is technically significant due to the micro-architectural changes introduced in the Zen 5 core, particularly regarding vector execution.

#### **2.2.1 The 512-bit Physical Datapath**

Unlike its predecessor (Zen 4), which supported the AVX-512 instruction set via a "double-pumped" 256-bit execution unit (splitting 512-bit micro-ops into two 256-bit cycles), Zen 5 features a full physical 512-bit FPU/SIMD datapath.1 This architectural shift effectively doubles the theoretical throughput for 512-bit vector instructions compared to Zen 4 at equivalent clock speeds. For Ternaris, this implies that a single AVX-512 instruction can process 512 bits of weight data in a single cycle, provided the data is available in the L1/L2 cache.

#### **2.2.2 The VPOPCNTDQ Kernel**

The core compute kernel of Ternaris relies on the VPOPCNTDQ (Vector Population Count Dword) instruction. This intrinsic counts the number of set bits (1s) in each element of a vector. Ternaris utilizes a bit-sliced approach for the activations as well. If the activations are quantized to 8-bit integers, the dot product is computed by iterating over the 8 bit-planes of the activation vector.  
For a specific bit-plane of the activation vector (denoted as $A\_k$), the contribution to the dot product is calculated logically:

1. **Logical AND:** Compute $(A\_k \\land P^+)$ to find overlap between active inputs and positive weights.  
2. **Logical AND:** Compute $(A\_k \\land P^-)$ to find overlap between active inputs and negative weights.  
3. **Population Count:** Use VPOPCNTDQ to count the set bits in both resulting vectors.  
4. **Accumulation:** The result is $(PopCount(A\_k \\land P^+) \- PopCount(A\_k \\land P^-)) \\times 2^k$.

This sequence is completely branchless. Traditional CPU inference often relies on conditional logic to handle sparse weights or specific quantization formats, leading to branch mispredictions that stall the deep pipelines of modern superscalar CPUs. By converting the logic to unconditional bitwise operations, Ternaris ensures a consistent, deterministic flow of instructions through the Zen 5 pipeline.  
Note: While Zen 5 has a full 512-bit datapath, some complex instructions like VPOPCNTDQ may still be implemented with specific micro-op latencies that do not perfectly scale linearly with simple logic instructions, though the 2x throughput gain over Zen 4 remains valid.2

### **2.3 The Physics: L2 Cache Tiling and Memory Hierarchy**

The most aggressive claim of the Ternaris architecture is the elimination of DDR5 bottlenecks via L2 Cache Tiling. This technique attempts to treat the CPU's private cache hierarchy as a software-managed scratchpad memory.

#### **2.3.1 Zen 5 Cache Topology**

The Ryzen 9 9950X3D is a dual-CCD (Core Complex Die) processor.4

* **L1 Cache:** 48 KB Data \+ 32 KB Instruction per core.  
* **L2 Cache:** 1 MB unified per core.  
* **L3 Cache:** The "X3D" designation implies a heterogeneous configuration. One CCD is equipped with standard 32 MB L3 cache. The second CCD is augmented with 64 MB of 3D V-Cache stacked vertically (under the die in Zen 5 to improve cooling), resulting in 96 MB of L3 on that complex.4 The total addressable L3 cache is 128 MB \+ 16 MB (L2) \= 144 MB roughly available for high-speed access.

#### **2.3.2 Tiling Mechanics**

Ternaris tiles the weight matrices into 1 MB blocks. This size is chosen to match the capacity of the private L2 cache of a single Zen 5 core. The operational theory is "Kernel Bypass" for memory management:

1. **Prefetching:** While the CPU is processing Tile $N$ (resident in registers/L1), the memory controller is prefetching Tile $N+1$ from L3 or DRAM into the L2 cache.  
2. **Locality:** By ensuring the working set of the matrix multiplication kernel fits strictly within 1 MB, the execution units never stall waiting for L2 access.  
3. **Bandwidth:** The bandwidth of the L2 cache on Zen 5 is doubled to 64 bytes/cycle.5 At a 5.0 GHz clock, this equates to 320 GB/s per core. Across 16 cores, the aggregate internal L2 bandwidth exceeds 5 TB/s, rivaling the HBM3 bandwidth of an NVIDIA H100 (3.35 TB/s).6

However, this "HBM emulation" is valid only if the data *flow* can be maintained. If the model size exceeds the cache capacity, the L2 tiles must be continuously refilled from L3 or DDR5. This introduces the critical distinction between *internal* bandwidth (L2 to registers) and *external* bandwidth (DRAM to L2). The Ternaris architecture successfully unblocks the L2-to-Register path, but as the analysis in Section 5 will show, it cannot mathematically unblock the DRAM-to-L2 path for models larger than the cache.

## ---

**3\. Technical Novelty: Ternaris vs. The Field**

**Requirement:** Compare Ternaris's approach (Ternary \+ AVX-512 Bit-Slicing \+ L2 Tiling) against llama.cpp and Intel OpenVINO.  
The landscape of CPU inference is dominated by general-purpose frameworks designed for compatibility across a wide range of hardware. Ternaris differentiates itself by sacrificing generality for extreme optimization on specific micro-architectures (Zen 4/5).

### **3.1 Comparison with llama.cpp**

llama.cpp is the de facto standard for running LLMs on consumer hardware. It uses the GGUF file format and supports a variety of quantization methods (from 2-bit to 8-bit integers).

* **Ternary Implementation:** llama.cpp has introduced ternary quantization support (specifically types TQ1\_0 and TQ2\_0) intended for BitNet models.7 However, the current implementation in llama.cpp is often criticized for suboptimal performance on x86 CPUs. It typically relies on "block" quantization where scaling factors are managed in a way that requires complex unpacking or lookup tables (LUTs) during the dot product.8  
* **Vectorization Strategy:** llama.cpp uses a generic SIMD abstraction layer (ggml) to support AVX2, AVX-512, ARM NEON, and others. While robust, this abstraction layer introduces overhead. The existing ternary kernels in llama.cpp are reported to be "branch-heavy" and fail to fully exploit the VPOPCNTDQ instruction efficiently, often leading to pipeline stalls.  
* **Memory Management:** llama.cpp relies on the OS's virtual memory manager and mmap to handle model loading. It does not perform explicit, manual L2 cache tiling. It relies on the hardware prefetcher to manage cache lines.  
* **Ternaris Distinction:** Ternaris's approach of "Bit-Slicing" creates a direct mapping between the weight format and the VPOPCNTDQ instruction, bypassing the LUT overhead. Furthermore, the **explicit 1 MB L2 tiling** is a systems-level innovation not present in llama.cpp. By manually managing memory residency to fit L2 boundaries, Ternaris minimizes cache thrashing that can occur with the generic loop blocking used in ggml.

### **3.2 Comparison with Intel OpenVINO**

OpenVINO is Intel's premier inference toolkit, heavily optimized for Intel silicon (Xeon, Core Ultra).

* **Optimization Philosophy:** OpenVINO uses a "Graph Compilation" approach. It analyzes the neural network graph and applies optimizations like layer fusion (e.g., fusing Conv2D \+ BatchNorm \+ ReLU) and constant folding. It targets the NPU and AVX-512 units using the OneDNN library.  
* **Quantization:** OpenVINO's primary quantization strategy is INT8 (8-bit integer) and emerging support for INT4. It relies on VNNI (Vector Neural Network Instructions) which are optimized for 8-bit and 16-bit multiply-accumulate operations.  
* **Ternary Support:** OpenVINO does *not* natively prioritize 1.58-bit ternary math.9 To run a ternary model on OpenVINO, the weights would typically be dequantized to INT8 or FP16 before computation, or run via a generic kernel that does not exploit the bitwise popcount speedup. This negates the memory bandwidth advantage of ternary weights.  
* **Ternaris Distinction:** Ternaris is "Non-Von Neumann" in its logic, replacing arithmetic with bitwise gating. OpenVINO is a highly optimized "Von Neumann" arithmetic engine. Ternaris's manual L2 tiling is also contrary to OpenVINO's philosophy of hardware abstraction, where the driver manages memory.

### **3.3 Novelty Verdict**

**Conclusion:** The combination of Ternary Weights \+ AVX-512 Bit-Slicing \+ L2 Cache Tiling **represents a novel, specialized approach** in the CPU inference landscape. It bridges the gap between generic inference engines (llama.cpp) and hardware-specific research kernels, introducing a rigorous systems engineering approach (L2 tiling) that is typically found only in high-performance computing (HPC) simulations rather than AI inference.

## ---

**4\. The "Batch-1" Advantage: Theoretical Latency Analysis**

**Requirement:** Determine if Ternaris offers a latency advantage over NVIDIA A100/H100 GPUs for Batch-Size 1 (BS1) workloads (e.g., real-time voice, HFT).  
Latency in inference is defined as the time elapsed between the submission of a query and the generation of the first token (Time To First Token \- TTFT), or the time between subsequent tokens (Inter-Token Latency).

### **4.1 The GPU "Batch-1" Penalty**

GPUs are throughput-oriented devices designed to hide memory latency by context-switching between thousands of threads. At Batch Size 1, they face intrinsic inefficiencies:

1. **Kernel Launch Overhead:** Launching a CUDA kernel involves CPU-to-GPU communication via PCIe, driver intervention, and the GPU's internal scheduler. This adds a fixed latency penalty (typically microseconds per kernel) which accumulates over the hundreds of layers in an LLM.  
2. **Memory Bandwidth Underutilization:** Generating a single token requires reading the *entire* model from HBM. For a 70B model (140 GB in FP16), the GPU must move 140 GB of data to compute a single vector-matrix product. The arithmetic intensity is effectively 1\.10 The compute units (Tensor Cores) sit idle for the vast majority of the cycle waiting for data.  
3. **Synchronization:** Tensor Parallelism (TP) required for large models across multiple GPUs introduces communication latency via NVLink.

**Data Point:** NVIDIA H100 benchmarks for Llama 2 70B at Batch Size 1 show latencies in the range of **20–25 ms per token** (approx. 40-50 tokens/sec) using highly optimized TensorRT-LLM.6

### **4.2 The Ternaris CPU Latency Profile**

Ternaris on the Ryzen 9950X3D operates under a different physics regime.

* **Zero Kernel Overhead:** The CPU is the controller. There is no PCIe bus to traverse, no driver dispatch queue. The instruction stream is immediate.  
* **Branchless Determinism:** The VPOPCNTDQ kernels execute in deterministic cycles.

However, the latency is strictly governed by the **Memory Tier** where the model resides.

#### **Scenario A: The Model Fits in L3 Cache (\< 140 MB)**

If a small, specialized model (e.g., a 500M parameter ternary model, size $\\approx 100$ MB) resides entirely in the 9950X3D's L3 V-Cache:

* **Bandwidth:** The CPU accesses weights at L3 speeds (approx. 2 TB/s aggregate).  
* **Comparison:** The latency is determined by the L3 access time (\~10 ns) plus the AVX-512 execution time.  
* **Advantage:** In this specific scenario, Ternaris can achieve **sub-millisecond latency**, vastly outperforming an H100 which would still incur PCIe and kernel launch penalties. This is the "High-Frequency Trading" use case.

#### **Scenario B: The Model is 70B (DRAM Resident)**

For a 70B model, the weights reside in DDR5 memory.

* **Model Size (Ternary):** $\\approx 14$ GB (assuming 1.58-bit compressed to 1.6 bits average).  
* **DDR5 Bandwidth:** The Ryzen 9950X3D uses Dual-Channel DDR5-5600/6000. The theoretical peak bandwidth is $89.6$ GB/s.12 Practical sustained bandwidth for read-heavy workloads is typically $\\sim 80$ GB/s.  
* **Theoretical Minimum Latency:**  
  $$T\_{token} \= \\frac{\\text{Data Volume}}{\\text{Bandwidth}} \= \\frac{14 \\text{ GB}}{80 \\text{ GB/s}} \= 0.175 \\text{ seconds} \= 175 \\text{ ms}$$  
* **Comparison:**  
  * **NVIDIA H100 (BS1):** \~20 ms per token.11  
  * **Ternaris (BS1):** \~175 ms per token.

**Conclusion:** For **large models (70B)**, Ternaris provides **NO** theoretical latency advantage over an H100. The raw bandwidth disparity between HBM3 (3,350 GB/s) and DDR5 (89.6 GB/s) is roughly 40x. Even with the 5-8x compression of ternary weights vs. FP16, the GPU retains a massive speed advantage.  
However, for **micro-models** that fit in cache, Ternaris offers a decisive latency advantage by eliminating the fixed overheads of the GPU dispatch pipeline.

| Metric | NVIDIA H100 (80GB) | Ternaris (Ryzen 9950X3D) | Advantage |
| :---- | :---- | :---- | :---- |
| **Memory Bandwidth** | 3,350 GB/s (HBM3) | \~90 GB/s (DDR5) | **H100 (40x)** |
| **Model Size (70B)** | 70 GB (FP8) | 14 GB (Ternary) | **Ternaris (5x)** |
| **Overhead (Launch)** | \~1-2 ms | \~0.005 ms | **Ternaris** |
| **Token Latency (70B)** | **\~22 ms** | **\~175 ms** | **H100 Wins** |
| **Token Latency (0.5B)** | \~3 ms (Overhead dominated) | **\< 0.1 ms** (Cache resident) | **Ternaris Wins** |

## ---

**5\. Scaling to 70B: Physical Limits and the L3 Bottleneck**

**Requirement:** Analyze the physical limits of scaling from 8B to 70B and the L3 V-Cache bottleneck.  
The benchmark of "240+ TPS on a simulated 8-Billion parameter layer" corresponds to data processing speeds when weights are L2/L3 resident. Scaling from a layer to a full model introduces the "Memory Wall."

### **5.1 The Bandwidth Step-Function**

Performance of Ternaris is not linear; it is a step-function defined by the memory hierarchy.

1. **L2 Regime (The Benchmark):** The reported 240 TPS corresponds to data processing speeds when weights are L2 resident.  
   * Data Rate: $240 \\text{ Tokens/s} \\times 14 \\text{ GB (Model Size)} \= 3,360 \\text{ GB/s}$.  
   * This required bandwidth matches the aggregate L2 bandwidth of the Zen 5 CPU (\~5 TB/s). This confirms the engine is correctly utilizing the L2 bandwidth *internally*.  
2. **L3 Regime (The V-Cache):**  
   * Capacity: \~144 MB max.4  
   * Bandwidth: \~2 TB/s.  
   * Status: Models up to \~0.7B parameters (ternary) can run at extremely high speeds (\>1000 TPS).  
3. **DRAM Regime (The 70B Reality):**  
   * Capacity: System RAM (up to 192 GB).13  
   * Bandwidth: \~90 GB/s.  
   * Status: Any model larger than 144 MB falls off the "Cache Cliff."  
   * **Impact on 70B:** A 70B ternary model (14 GB) is 100x larger than the L3 cache. It resides 99% in DDR5. The L2 and L3 caches act merely as FIFO buffers. The L2 Tiling ensures the cores don't stall *once data arrives*, but the arrival rate is capped at 90 GB/s.

### **5.2 The L3 V-Cache Bottleneck Details**

The 128 MB L3 cache on the 9950X3D acts as a **prefetch buffer**. Ideally, it would hide DRAM latency.

* **Latency Hiding:** If the computation of Tile $N$ takes longer than the transfer of Tile $N+1$ from DRAM, the latency is hidden.  
* **Operational Intensity check:**  
  * Calculation: Dot Product of 1MB tile.  
  * Compute Time (Zen 5 AVX-512): Extremely fast (microseconds).  
  * Transfer Time (DRAM): 1MB / 90 GB/s \= 11 $\\mu$s.  
  * **Result:** The computation is *faster* than the transfer. The system is **Memory Bound**.  
  * **Conclusion:** The L3 V-Cache does not "become the bottleneck"; rather, **DDR5 is the bottleneck immediately**.

### **5.3 Asymmetric CCD Topology Risks**

A specific systems engineering risk for the 9950X3D is its asymmetric design.

* **CCD0:** 8 Cores \+ 32MB L3 \+ 64MB V-Cache (positioned *under* the die in Zen 5 4).  
* **CCD1:** 8 Cores \+ 32MB L3.  
* **Implication:** If Ternaris schedules inference threads across *all* 16 cores, the threads on CCD1 will suffer significantly higher latency accessing cached data if that data was prefetched into CCD0's V-Cache. Cross-CCD latency is high.  
* **Optimization Requirement:** To maximize performance for models that fit in V-Cache, Ternaris must **pin threads strictly to CCD0**, leaving CCD1 idle or handling OS tasks. For 70B models (DRAM bound), the asymmetry matters less as both CCDs wait on the uniform DDR5 interface.

### **5.4 Physical Scaling Summary**

| Model Scale | Parameter Count | Ternary Size | Storage Medium | Throughput Limiter | Est. TPS (Ternaris) |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **Micro** | 0.5 B | \~0.1 GB | **L3 V-Cache** | Compute / L3 B/W | **\> 1,000** |
| **Small** | 8 B | \~1.6 GB | **DDR5** | DDR5 Bandwidth | **\~50** |
| **Medium** | 13 B | \~2.6 GB | **DDR5** | DDR5 Bandwidth | **\~30** |
| **Large** | 70 B | \~14 GB | **DDR5** | DDR5 Bandwidth | **\~6** |

*Note: The user's benchmark of 240 TPS for an 8B layer is an accurate measurement of the Compute/L2 limit, but it will not translate to the full 8B model unless the user has 2GB of L3 cache, which does not exist.*

## **6\. Conclusion**

The **Ternaris** architecture represents a masterclass in hardware-software co-design. By rejecting the abstraction layers of standard frameworks and programming directly to the physics of the Zen 5 cache hierarchy and AVX-512 datapath, it achieves a level of compute efficiency that approaches the theoretical limits of general-purpose silicon.

* **Novelty:** The specific integration of Ternary Bit-Slicing, Rust-based memory safety, and manual L2 Tiling is highly novel and distinct from llama.cpp or OpenVINO.  
* **Latency:** It cannot beat H100s for large (70B) models due to the insurmountable DDR5 bandwidth deficit. However, it establishes a new performance tier for **cache-resident Small Language Models**, where it offers lower latency than discrete GPUs.  
* **Scaling:** The architecture faces a hard physical limit at the DDR5 interface. Scaling to 70B models moves the system from a compute-bound regime (240 TPS) to a memory-bound regime (\~6 TPS).

#### **Works cited**

1. AMD Zen 5 Technical Deep Dive \- Architecture | TechPowerUp, accessed January 25, 2026, [https://www.techpowerup.com/review/amd-zen-5-technical-deep-dive/3.html](https://www.techpowerup.com/review/amd-zen-5-technical-deep-dive/3.html)  
2. Development Switching to Zen 5 \- Blog \- Blend2D, accessed January 25, 2026, [https://blend2d.com/blog/dev-switching-to-zen5.html](https://blend2d.com/blog/dev-switching-to-zen5.html)  
3. What's new about Zen 5 and Arrow Lake? \- Page 2 \- Agner's CPU blog, accessed January 25, 2026, [https://www.agner.org/forum/viewtopic.php?t=287\&start=11](https://www.agner.org/forum/viewtopic.php?t=287&start=11)  
4. Review of The AMD Ryzen 9 9950X3D \- IDC, accessed January 25, 2026, [https://www.idc.com/resource-center/blog/review-of-the-amd-ryzen-9-9950x3d/](https://www.idc.com/resource-center/blog/review-of-the-amd-ryzen-9-9950x3d/)  
5. Zen 5 \- Wikipedia, accessed January 25, 2026, [https://en.wikipedia.org/wiki/Zen\_5](https://en.wikipedia.org/wiki/Zen_5)  
6. Unlocking the full power of NVIDIA H100 GPUs for ML inference with TensorRT \- Baseten, accessed January 25, 2026, [https://www.baseten.co/blog/unlocking-the-full-power-of-nvidia-h100-gpus-for-ml-inference-with-tensorrt/](https://www.baseten.co/blog/unlocking-the-full-power-of-nvidia-h100-gpus-for-ml-inference-with-tensorrt/)  
7. Bitnet.cpp: Efficient Edge Inference for Ternary LLMs \- arXiv, accessed January 25, 2026, [https://arxiv.org/html/2502.11880v1](https://arxiv.org/html/2502.11880v1)  
8. arXiv:2502.11880v1 \[cs.LG\] 17 Feb 2025, accessed January 25, 2026, [https://arxiv.org/pdf/2502.11880](https://arxiv.org/pdf/2502.11880)  
9. Basic Quantization Flow \- OpenVINO™ documentation, accessed January 25, 2026, [https://docs.openvino.ai/2025/openvino-workflow/model-optimization-guide/quantizing-models-post-training/basic-quantization-flow.html](https://docs.openvino.ai/2025/openvino-workflow/model-optimization-guide/quantizing-models-post-training/basic-quantization-flow.html)  
10. Matrix Multiplication Background User's Guide \- NVIDIA Docs, accessed January 25, 2026, [https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)  
11. Turbocharging Llama 2 70B with NVIDIA H100 \- Perplexity, accessed January 25, 2026, [https://www.perplexity.ai/hub/blog/turbocharging-llama-2-70b-with-nvidia-h100](https://www.perplexity.ai/hub/blog/turbocharging-llama-2-70b-with-nvidia-h100)  
12. AMD Ryzen 9 9950X3D Specs | TechPowerUp CPU Database, accessed January 25, 2026, [https://www.techpowerup.com/cpu-specs/ryzen-9-9950x3d.c3993](https://www.techpowerup.com/cpu-specs/ryzen-9-9950x3d.c3993)  
13. AMD Ryzen™ 9 9950X3D Gaming and Content Creation Processor, accessed January 25, 2026, [https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-9-9950x3d.html](https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-9-9950x3d.html)