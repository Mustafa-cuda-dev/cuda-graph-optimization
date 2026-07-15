# cuda-graph-optimization
CUDA Graph optimization for inference pipeline (GEMM + Bias + GELU + LayerNorm) on NVIDIA T4. Achieves 1.43x speedup with zero register spills and full correctness. Production-ready for transformer inference.
