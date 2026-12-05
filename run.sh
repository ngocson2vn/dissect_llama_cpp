#!/bin/bash

# export GGML_PERF=1
# export LLM_DEBUG=1

# With CUDA
export GGML_USE_CUBLAS=1
export CUDA_VISIBLE_DEVICES=0,1
./main models/Meta-Llama-3-8B-Instruct.Q8_0.gguf

# # Without CUDA
# unset GGML_USE_CUBLAS
# ./main