# CUDA Kernels for LLM Inference

This project implements high-performance CUDA kernels for operations
used in LLM inference.

Included:
- CUDA softmax kernel
- Benchmark suite (vs PyTorch native)
- Memory-access optimized kernels
- Warp-level parallelism

## Build
python setup.py install

## Run Benchmark
python softmax/benchmark.py

Outputs:
- Kernel execution time
- Speedup vs PyTorch

