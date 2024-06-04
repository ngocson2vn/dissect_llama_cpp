#!/bin/bash

export GGML_PERF=1

echo "===== No CUDA Perf ====="
unset GGML_USE_CUBLAS
./main

echo

echo "===== Yes CUDA Perf ====="
export GGML_USE_CUBLAS=1
./main