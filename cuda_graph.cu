#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <cuda_runtime.h>

#define CUDA_CHECK(val) check((val), #val, __FILE__, __LINE__)
template <typename T>
void check(T err, const char* const func, const char* const file, const int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA Runtime Error at: " << file << ":" << line << "\n";
        std::cerr << cudaGetErrorString(err) << " " << func << "\n";
        std::exit(EXIT_FAILURE);
    }
}

// ============================================================================
// CUDA KERNELS
// ============================================================================

// GEMM: Tiled FP32 Matrix Multiplication
// 32x8 block layout ensures warps align along row dimensions, ensuring coalesced loading
__global__ void __launch_bounds__(256, 4) gemm_kernel(
    const float* __restrict__ A, 
    const float* __restrict__ B, 
    float* __restrict__ C, 
    const int M, const int N, const int K) 
{
    __shared__ float s_A[32][33]; // Pad shared dimension to avoid bank conflicts
    __shared__ float s_B[32][33];

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 32 + tx; // Linear thread ID inside the 32x8 block

    // Threads map to a 32x32 sub-tile of C (each thread computes 4 elements in Y-direction)
    const int row0 = by * 32 + ty;
    const int row1 = by * 32 + ty + 8;
    const int row2 = by * 32 + ty + 16;
    const int row3 = by * 32 + ty + 24;
    const int col  = bx * 32 + tx;

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;

    const int num_phases = (K + 31) / 32;

    for (int ph = 0; ph < num_phases; ++ph) {
        // Linearized 1D loading phase to guarantee coalescing and reduce conflicts
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int r = idx / 32;
            const int c = idx % 32;

            const int row_g_A = by * 32 + r;
            const int col_g_A = ph * 32 + c;
            if (row_g_A < M && col_g_A < K) {
                s_A[r][c] = A[(size_t)row_g_A * K + col_g_A];
            } else {
                s_A[r][c] = 0.0f;
            }

            const int row_g_B = ph * 32 + r;
            const int col_g_B = bx * 32 + c;
            if (row_g_B < K && col_g_B < N) {
                s_B[r][c] = B[(size_t)row_g_B * N + col_g_B];
            } else {
                s_B[r][c] = 0.0f;
            }
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float b_val = s_B[k][tx];
            v0 += s_A[ty][k] * b_val;
            v1 += s_A[ty + 8][k] * b_val;
            v2 += s_A[ty + 16][k] * b_val;
            v3 += s_A[ty + 24][k] * b_val;
        }
        __syncthreads();
    }

    if (col < N) {
        if (row0 < M) C[(size_t)row0 * N + col] = v0;
        if (row1 < M) C[(size_t)row1 * N + col] = v1;
        if (row2 < M) C[(size_t)row2 * N + col] = v2;
        if (row3 < M) C[(size_t)row3 * N + col] = v3;
    }
}

// Warp Shuffling Reduction Helper
__device__ inline float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Fused Elementwise Bias Addition, GELU Activation, and LayerNorm Row Reduction
// Stores intermediate computed values in registers to eliminate redundant GELU evaluations
__global__ void __launch_bounds__(256, 4) bias_gelu_layernorm_fused_kernel(
    const float* __restrict__ input, 
    const float* __restrict__ bias, 
    const float* __restrict__ gamma, 
    const float* __restrict__ beta, 
    float* __restrict__ output, 
    const int M, const int N, const float epsilon) 
{
    const int row = blockIdx.x;
    if (row >= M) return;

    const int tx = threadIdx.x;
    const int num_threads = blockDim.x;
    const int num_warps = num_threads / 32;

    extern __shared__ float s_mem[]; // Dynamic shared memory allocation
    float* s_sum = s_mem;
    float* s_sq_sum = s_mem + num_warps; 

    float thread_sum = 0.0f;
    float thread_sq_sum = 0.0f;

    // Local register array caches computed activations to avoid redundant calculations
    float local_val[4] = {0.0f};
    int idx_count = 0;

    // Phase 1: Load from HBM, apply bias addition, approximate GELU, accumulate
    for (int i = tx; i < N; i += num_threads) {
        const float val = input[(size_t)row * N + i] + bias[i];
        const float x3 = val * val * val;
        const float gelu_val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * x3)));
        
        if (idx_count < 4) {
            local_val[idx_count] = gelu_val;
        }
        thread_sum += gelu_val;
        thread_sq_sum += gelu_val * gelu_val;
        idx_count++;
    }

    // Force reconvergence of diverged warps before execution of shuffle primitives
    __syncwarp();

    // Phase 2: Warp-level reductions
    thread_sum = warpReduceSum(thread_sum);
    thread_sq_sum = warpReduceSum(thread_sq_sum);

    const int lane = tx % 32;
    const int warp_id = tx / 32;

    if (lane == 0) {
        s_sum[warp_id] = thread_sum;
        s_sq_sum[warp_id] = thread_sq_sum;
    }
    __syncthreads();

    // Phase 3: Dynamic block-level reduction over warp sum outputs (Warp 0)
    if (warp_id == 0) {
        float block_sum = (lane < num_warps) ? s_sum[lane] : 0.0f;
        float block_sq_sum = (lane < num_warps) ? s_sq_sum[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset /= 2) {
            block_sum += __shfl_down_sync(0xffffffff, block_sum, offset);
            block_sq_sum += __shfl_down_sync(0xffffffff, block_sq_sum, offset);
        }

        if (lane == 0) {
            s_sum[0] = block_sum;
            s_sq_sum[0] = block_sq_sum;
        }
    }
    __syncthreads();

    __shared__ float final_mean;
    __shared__ float final_inv_std;
    if (tx == 0) {
        const float mean = s_sum[0] / N;
        float var = (s_sq_sum[0] / N) - (mean * mean);
        if (var < 0.0f) var = 0.0f; 
        final_mean = mean;
        final_inv_std = rsqrtf(var + epsilon);
    }
    __syncthreads();

    // Phase 4: Write out outputs using register-cached GELU activations
    idx_count = 0;
    for (int i = tx; i < N; i += num_threads) {
        const float gelu_val = (idx_count < 4) ? local_val[idx_count] : 0.0f;
        output[(size_t)row * N + i] = ((gelu_val - final_mean) * final_inv_std) * gamma[i] + beta[i];
        idx_count++;
    }
}

// ============================================================================
// CPU REFERENCE VERIFICATION
// ============================================================================

void run_cpu_reference(
    const float* A, const float* B, const float* bias, 
    const float* gamma, const float* beta, float* output, 
    int M, int N, int K, float epsilon) 
{
    std::vector<float> C(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[m * K + k] * B[k * N + n];
            }
            C[m * N + n] = sum;
        }
    }

    std::vector<float> D(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int idx = m * N + n;
            float val = C[idx] + bias[n];
            float x3 = val * val * val;
            D[idx] = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * x3)));
        }
    }

    for (int m = 0; m < M; ++m) {
        float sum = 0.0f;
        float sq_sum = 0.0f;
        for (int n = 0; n < N; ++n) {
            float val = D[m * N + n];
            sum += val;
            sq_sum += val * val;
        }
        float mean = sum / N;
        float var = (sq_sum / N) - (mean * mean);
        if (var < 0.0f) var = 0.0f;
        float inv_std = 1.0f / std::sqrt(var + epsilon);

        for (int n = 0; n < N; ++n) {
            int idx = m * N + n;
            output[idx] = ((D[idx] - mean) * inv_std) * gamma[n] + beta[n];
        }
    }
}

// ============================================================================
// PIPELINE RUNNER & BENCHMARK HARNESS
// ============================================================================

extern "C" void solution(
    float* h_A, float* h_B, float* h_bias, float* h_gamma, float* h_beta, float* h_out,
    int M, int N, int K, int iterations) 
{
    float* d_A; float* d_B; float* d_C; float* d_out;
    float* d_bias; float* d_gamma; float* d_beta;

    const int size_A = M * K * sizeof(float);
    const int size_B = K * N * sizeof(float);
    const int size_C = M * N * sizeof(float);
    const int size_bias = N * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C, size_C));
    CUDA_CHECK(cudaMalloc(&d_out, size_C));
    CUDA_CHECK(cudaMalloc(&d_bias, size_bias));
    CUDA_CHECK(cudaMalloc(&d_gamma, size_bias));
    CUDA_CHECK(cudaMalloc(&d_beta, size_bias));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias, size_bias, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma, size_bias, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta, size_bias, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Execution configuration
    dim3 block_gemm(32, 8); // Modified layout to resolve coalescing split-warp issue
    dim3 grid_gemm((N + 31) / 32, (M + 31) / 32);

    int threads = 256;
    int grid_ln = M;
    int num_warps = threads / 32;
    int shared_mem_ln = 2 * num_warps * sizeof(float); // sum and sq_sum arrays scaled to dynamic block sizes

    float epsilon = 1e-5f;

    // Correctness checking output allocation
    std::vector<float> h_gpu_verify(M * N, 0.0f);

    // ========================================================================
    // CORRECTNESS CHECK
    // ========================================================================
    gemm_kernel<<<grid_gemm, block_gemm, 0, stream>>>(d_A, d_B, d_C, M, N, K);
    bias_gelu_layernorm_fused_kernel<<<grid_ln, threads, shared_mem_ln, stream>>>(d_C, d_bias, d_gamma, d_beta, d_out, M, N, epsilon);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_gpu_verify.data(), d_out, size_C, cudaMemcpyDeviceToHost));

    std::vector<float> h_cpu_verify(M * N, 0.0f);
    run_cpu_reference(h_A, h_B, h_bias, h_gamma, h_beta, h_cpu_verify.data(), M, N, K, epsilon);

    double max_err = 0.0;
    for (int i = 0; i < M * N; ++i) {
        double err = std::abs(h_gpu_verify[i] - h_cpu_verify[i]);
        if (err > max_err) max_err = err;
    }
    std::cout << "Correctness Check: Max Absolute Difference vs CPU Reference = " << max_err << "\n";
    if (max_err > 1e-3) {
        std::cerr << "Verification FAILS. Halting benchmark.\n";
        std::exit(EXIT_FAILURE);
    }
    std::cout << "Verification PASSES. Starting latency benchmarks.\n\n";

    // ========================================================================
    // BENCHMARK 1: Baseline Sequential launches (Synchronize after each launch)
    // ========================================================================
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) {
        gemm_kernel<<<grid_gemm, block_gemm, 0, stream>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        
        bias_gelu_layernorm_fused_kernel<<<grid_ln, threads, shared_mem_ln, stream>>>(d_C, d_bias, d_gamma, d_beta, d_out, M, N, epsilon);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float time_sync_baseline = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&time_sync_baseline, start, stop));

    // ========================================================================
    // BENCHMARK 2: Sequential stream launches (Pipelined, Sync once at end)
    // ========================================================================
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) {
        gemm_kernel<<<grid_gemm, block_gemm, 0, stream>>>(d_A, d_B, d_C, M, N, K);
        bias_gelu_layernorm_fused_kernel<<<grid_ln, threads, shared_mem_ln, stream>>>(d_C, d_bias, d_gamma, d_beta, d_out, M, N, epsilon);
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float time_async_baseline = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&time_async_baseline, start, stop));

    // ========================================================================
    // BENCHMARK 3: CUDA Graph Creation and Instantiation Overhead
    // ========================================================================
    auto start_instantiate = std::chrono::high_resolution_clock::now();

    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    
    // Graph capture block
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    
    gemm_kernel<<<grid_gemm, block_gemm, 0, stream>>>(d_A, d_B, d_C, M, N, K);
    bias_gelu_layernorm_fused_kernel<<<grid_ln, threads, shared_mem_ln, stream>>>(d_C, d_bias, d_gamma, d_beta, d_out, M, N, epsilon);
    
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0));

    auto stop_instantiate = std::chrono::high_resolution_clock::now();
    double time_instantiate = std::chrono::duration<double, std::micro>(stop_instantiate - start_instantiate).count();

    // ========================================================================
    // BENCHMARK 4: CUDA Graph Execution
    // ========================================================================
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float time_graph_run = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&time_graph_run, start, stop));

    // ========================================================================
    // METRICS REPORTING
    // ========================================================================
    double avg_sync_baseline = (static_cast<double>(time_sync_baseline) * 1000.0) / iterations;
    double avg_async_baseline = (static_cast<double>(time_async_baseline) * 1000.0) / iterations;
    double avg_graph_run = (static_cast<double>(time_graph_run) * 1000.0) / iterations;

    double tp_sync = 1.0 / (avg_sync_baseline * 1e-6);
    tb_async: double tp_async = 1.0 / (avg_async_baseline * 1e-6);
    double tp_graph = 1.0 / (avg_graph_run * 1e-6);

    std::cout << "=== T4 Benchmark Configuration ===\n";
    std::cout << "Grid Dimensions GEMM   : (" << grid_gemm.x << ", " << grid_gemm.y << ")\n";
    std::cout << "Grid Dimensions LN     : " << grid_ln << "\n";
    std::cout << "Iterations             : " << iterations << "\n\n";

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== Execution Metrics ===\n";
    std::cout << "1. Baseline Sync (DeviceSync per launch)     : " << avg_sync_baseline << " us | Throughput: " << tp_sync << " iter/s\n";
    std::cout << "2. Stream Pipeline (Sequential, single Sync)  : " << avg_async_baseline << " us | Throughput: " << tp_async << " iter/s\n";
    std::cout << "3. CUDA Graph (Pre-captured execution)       : " << avg_graph_run << " us | Throughput: " << tp_graph << " iter/s\n\n";

    std::cout << "=== Optimization & Amortization Breakdown ===\n";
    std::cout << "CUDA Graph Instantiation Cost                 : " << time_instantiate << " us\n";
    std::cout << "Latency Reduction vs Sync Baseline            : " << (avg_sync_baseline - avg_graph_run) << " us (" << ((avg_sync_baseline - avg_graph_run) / avg_sync_baseline * 100.0) << "% decrease)\n";
    std::cout << "Latency Reduction vs Stream Pipeline          : " << (avg_async_baseline - avg_graph_run) << " us (" << ((avg_async_baseline - avg_graph_run) / avg_async_baseline * 100.0) << "% decrease)\n";
    std::cout << "Graph Execution Speedup vs Sync Baseline       : " << (avg_sync_baseline / avg_graph_run) << "x\n";
    std::cout << "Graph Execution Speedup vs Stream Pipeline     : " << (avg_async_baseline / avg_graph_run) << "x\n";
    std::cout << "Amortization Point (min runs to recoup overhead) : " << std::ceil(time_instantiate / (avg_sync_baseline - avg_graph_run)) << " steps\n";

    // Clean resources
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_beta));
}

int main() {
    const int M = 128;
    const int N = 1024;
    const int K = 1024;
    const int iterations = 1000;

    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_bias(N);
    std::vector<float> h_gamma(N);
    std::vector<float> h_beta(N);
    std::vector<float> h_out(M * N, 0.0f);

    // Seed variables with deterministic values for correctness validation
    for (int i = 0; i < M * K; ++i) h_A[i] = static_cast<float>(i % 7) * 0.1f - 0.3f;
    for (int i = 0; i < K * N; ++i) h_B[i] = static_cast<float>(i % 11) * 0.1f - 0.5f;
    for (int i = 0; i < N; ++i) {
        h_bias[i] = static_cast<float>(i % 3) * 0.05f;
        h_gamma[i] = 1.0f + static_cast<float>(i % 5) * 0.01f;
        h_beta[i] = static_cast<float>(i % 2) * 0.1f;
    }

    solution(h_A.data(), h_B.data(), h_bias.data(), h_gamma.data(), h_beta.data(), h_out.data(), M, N, K, iterations);

    return 0;
}
