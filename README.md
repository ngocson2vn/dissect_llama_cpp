# Dissect llama.cpp
GitHub repo: [https://ngocson2vn.github.io/dissect_llama_cpp/](https://ngocson2vn.github.io/dissect_llama_cpp/)

## Purpose
This is for studying [llama.cpp](https://github.com/ggerganov/llama.cpp).  
The code in [llama.cpp](https://github.com/ggerganov/llama.cpp) has been modified/rearranged to be more easily understood.


## Source Code Structure
### 1. main.cpp
It performs the following main tasks:
- (1) Takes in a prompt
- (2) Loads weights from `.gguf` file
- (3) Builds computational graph (DAG)
- (4) Executes computational graph (DAG)
- (5) Print out generated tokens

### 2. fundamentals.c
It includes all quantization functions

### 3. ggml-cuda.cu
It includes CUDA kernels for GPU operations in the computation graph.


## How to build
```bash
cd dissect_llama_cpp/
vim Makefile
# Adjust GENCODE_FLAGS suitable with your GPU model's compute capabilities

make
```

## How to run
```bash
# Download `llama-2-13b-chat.Q4_0.gguf`
cd models
wget https://huggingface.co/TheBloke/Llama-2-13B-chat-GGUF/resolve/main/llama-2-13b-chat.Q4_0.gguf
cd ..

# Run
vim run.sh
# Adjust CUDA_VISIBLE_DEVICES

./run.sh
```
