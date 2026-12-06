#!/bin/bash

# export GGML_PERF=1
# export LLM_DEBUG=1

# With CUDA
export GGML_USE_CUBLAS=1
export CUDA_VISIBLE_DEVICES=3
export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64
./main models/llama-2-13b-chat.Q4_0.gguf

# # Without CUDA
# unset GGML_USE_CUBLAS
# ./main