# Case Study: CUDA Graph Optimization for Inference Pipeline

**Author:** Mustafa-cuda-dev  
**Repository:** [cuda-graph-optimization](https://github.com/Mustafa-cuda-dev/cuda-graph-optimization)  
**Hardware:** NVIDIA T4 (sm_75)  
**Goal:** Reduce inference latency by eliminating kernel launch overhead and redundant memory traffic using kernel fusion and CUDA Graphs.

---

## 1. Project Overview

In production inference, latency is critical. Each kernel launch adds CPU-side overhead (~5–12 μs per launch on modern drivers). For pipelines with many small kernels, this overhead can dominate execution time. This project optimises a transformer‑style inference pipeline (GEMM → Bias → GELU → LayerNorm) using two techniques:

1. **Kernel Fusion** – Combine Bias, GELU, and LayerNorm into a single kernel, reducing global memory round‑trips and launch count.
2. **CUDA Graph** – Capture the entire pipeline as a graph, eliminating per‑kernel launch overhead entirely.

The pipeline is benchmarked on NVIDIA T4 (sm_75) with three modes: sync baseline, stream pipeline, and CUDA Graph.

---

## 2. Technical Challenges & Solutions

### 2.1. Warp Divergence Under Volta+ Independent Thread Scheduling
- **Problem:** In the fused kernel, a grid‑stride loop `for (int i = tx; i < N; i += num_threads)` causes threads within a warp to execute a different number of iterations when `N` is not a multiple of `num_threads`. Calling `__shfl_down_sync` without explicit reconvergence is undefined behavior under Volta+ ITS.
- **Solution:** Inserted `__syncwarp()` immediately after the loop, before any warp‑level shuffle operation. This guarantees all threads in the warp reconverge, making the shuffle mask `0xffffffff` safe.

### 2.2. 32‑bit Integer Overflow in Global Memory Offsets
- **Problem:** Index arithmetic like `row0 * N + col0` used signed 32‑bit `int`. For large matrices (>2³¹ elements), this overflows, causing out‑of‑bounds accesses.
- **Solution:** Cast row indices to `size_t` before multiplication: `(size_t)row0 * N + col0`. All kernel parameters and local index variables now use 64‑bit types.

### 2.3. Redundant GELU Re‑evaluation
- **Problem:** The fused kernel computed GELU twice: once in Phase 1 (for mean/variance) and again in Phase 4 (for output). This wasted transcendental math and global memory bandwidth.
- **Solution:** Cached the computed `gelu_val` in a thread‑local array `local_val[4]` (each thread processes at most 4 elements for the test size). Reused the cached value in Phase 4, eliminating redundant computation and global reads.

### 2.4. Non‑Coalesced Global Memory Access in GEMM
- **Problem:** The original 16×16 block layout caused warps to span two rows, leading to strided (non‑coalesced) global memory transactions when loading A and B.
- **Solution:** Switched to a **32×8** block layout. This ensures each warp (32 threads) maps to a single row, enabling fully coalesced 128‑byte transfers. Used a linear 1D loading phase to further improve coalescing and reduce bank conflicts.

### 2.5. Shared Memory Bank Conflicts
- **Problem:** With the previous layout, threads in the same warp writing to different rows caused 2‑way bank conflicts during shared memory loads.
- **Solution:** The 32×8 layout, combined with linear 1D loading, reduced conflicts. Padding `[32][33]` remained but conflict degree dropped to minimal. No further changes were needed – any residual conflicts had negligible impact.

### 2.6. Hardcoded Shared Memory Offsets in LayerNorm
- **Problem:** `s_sq_sum = s_mem + 8` assumed exactly 8 warps (256 threads). If block size changed, this would corrupt memory.
- **Solution:** Computed `num_warps = blockDim.x / 32` and used it to offset `s_sq_sum = s_mem + num_warps`. All reductions now scale dynamically with block dimension.

### 2.7. Partial Tile Handling in GEMM
- **Problem:** The GEMM loop used `ph < K / 32`, discarding the final partial tile when `K % 32 != 0`.
- **Solution:** Switched to ceiling division: `num_phases = (K + 31) / 32`. Added boundary checks when loading into shared memory, zeroing out‑of‑bounds elements.

---

## 3. Final Architecture

### Pipeline Components
- **GEMM Kernel** – Tiled FP32 matrix multiplication with 32×8 block layout, 1D linear loading, and bank‑conflict‑free shared memory (padding 33 columns).
- **Fused Kernel** – Bias addition + GELU activation + LayerNorm in a single pass. GELU values cached in registers. Warp‑shuffle reductions with `__syncwarp()` safety.

### CUDA Graph Integration
- Both kernels launched on the same stream.
- Graph captured with `cudaStreamCaptureModeGlobal`.
- Graph instantiated once; subsequent launches use `cudaGraphLaunch`.

### Benchmark Modes
1. **Sync Baseline** – `cudaStreamSynchronize()` after each kernel.
2. **Stream Pipeline** – Overlapped launches, one sync at the end.
3. **CUDA Graph** – Pre‑captured graph, repeated launches.

---

## 4. Benchmark Results

**Hardware:** NVIDIA T4 (sm_75) on Google Colab  
**Pipeline:** GEMM (128×1024×1024) + Bias + GELU + LayerNorm (1024 dims)  
**Iterations:** 1000

| Execution Mode | Latency (μs) | Throughput (iter/s) | Speedup vs Sync |
|----------------|--------------|---------------------|-----------------|
| Sync Baseline | 402.46 | 2,484.69 | 1.00× |
| Stream Pipeline | 282.46 | 3,540.32 | 1.43× |
| **CUDA Graph** | **281.81** | **3,548.54** | **1.43×** |

**Graph Instantiation Cost:** 161.13 μs  
**Amortization Point:** 2 runs (instantiation cost recouped almost immediately)

**Compiler Report:**
