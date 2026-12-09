CC := /usr/bin/gcc
CXX := /usr/bin/g++

CUDA_VERSION := 13.1
NVCC := /usr/local/cuda-$(CUDA_VERSION)/bin/nvcc
GENCODE_FLAGS := -gencode arch=compute_100a,code=sm_100a
# GENCODE_FLAGS := -gencode arch=compute_120,code=sm_120

$(info CC=$(CC))
$(info CXX=$(CXX))

DEFINES =-DGGML_USE_K_QUANTS -DGGML_USE_CUBLAS
ifdef GGML_PERF
	DEFINES += -DGGML_PERF
endif

main: common.h fundamentals.o ggml-cuda.o main.cpp
	$(CXX) $(DEFINES) -O0 -g -Wno-interference-size -L/usr/local/cuda-$(CUDA_VERSION)/lib64 -o main main.cpp fundamentals.o ggml-cuda.o -lpthread -lcublas -lcudart

fundamentals.o: fundamentals.h fundamentals.c
	$(CC) -O0 -g -DGGML_USE_K_QUANTS -c fundamentals.c

cuda-stubs.o: cuda-stubs.c
	$(CC) -O0 -g -c cuda-stubs.c

ggml-cuda.o: ggml-cuda.h ggml-cuda.cu
	$(NVCC) -O0 -g --forward-unknown-to-host-compiler -use_fast_math -Wno-deprecated-gpu-targets $(GENCODE_FLAGS) -DGGML_CUDA_DMMV_X=32 -DGGML_CUDA_MMV_Y=1 -DK_QUANTS_PER_ITERATION=2 -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 -I. -Icommon -D_XOPEN_SOURCE=600 -D_GNU_SOURCE -DNDEBUG -DGGML_USE_K_QUANTS -DGGML_USE_CUBLAS -I/usr/local/cuda-$(CUDA_VERSION)/include -std=c++11 -fPIC -O0 -Wall -Wextra -Wpedantic -Wcast-qual -Wno-unused-function -Wmissing-declarations -Wmissing-noreturn -pthread -Wno-pedantic -Xcompiler "-Wno-array-bounds -Wno-format-truncation -Wextra-semi -march=native -mtune=native" -c ggml-cuda.cu -o ggml-cuda.o

clean:
	rm -vf *.o main
