#!/bin/bash

# export GGML_PERF=1

# With CUDA
export GGML_USE_CUBLAS=1
export CUDA_VISIBLE_DEVICES=0,1
./main

# # Without CUDA
# unset GGML_USE_CUBLAS
# ./main