# Dissect llama.cpp
## Purpose
This is for studying [llama.cpp](https://github.com/ggerganov/llama.cpp).  
The code in [llama.cpp](https://github.com/ggerganov/llama.cpp) has been modified/rearranged to be more easily understood.


## Source Code Structure
|File                            | Content                                                                                                                  
|--------------------------------|-------------------------------------------------------------------------------------------------------------------------------
| main.cpp                       | It performs the following main tasks:<br/> (1) Takes in a prompt<br/> (2) Loads weights from `.gguf` file<br/> (3) Builds computational graph (DAG)<br/> (4) Executes computational graph (DAG)<br/> (4) Print out generated tokens
| fundamentals.c                 | Quantization functions
| ggml-cuda.cu                   | CUDA kernels for GPU operations in the computation graph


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
