# g_scratch_buffer
"CUDA Scratch Staging" was shorthand for the two `for` loops in `llama_decode()` right after `ggml_allocator_alloc_graph()` that wire temporary GPU tensors into a single pre-allocated VRAM buffer (`g_scratch_buffer`) and upload CPU-prepared input arrays to the GPU before execution.

```cpp
ggml_allocator_alloc_graph(lctx->allocator, gf);

if (ggml_use_cublas()) {
  for (int i = 0; i < gf->n_leafs; i++) {
    ggml_tensor* node = gf->leafs[i];
    if (node->backend == GGML_BACKEND_GPU && node->extra == NULL) {
      ggml_cuda_assign_scratch_offset(node, (char*)node->data - (char*)lctx->buf_alloc.data);
      ggml_cuda_copy_to_device(node);
    }
  }

  for (int i = 0; i < gf->n_nodes; i++) {
    ggml_tensor* node = gf->nodes[i];
    if (node->backend == GGML_BACKEND_GPU && node->extra == NULL) {
      ggml_cuda_assign_scratch_offset(node, (char*)node->data - (char*)lctx->buf_alloc.data);
    }
  }
}
```

`ggml_cuda_assign_scratch_offset()` (in `ggml-cuda.cu`) allocates `g_scratch_buffer` if it is `nullptr`:
```cpp
  if (g_scratch_buffer == nullptr) {
    ggml_cuda_set_device(g_main_device);
    CUDA_CHECK(cudaMalloc(&g_scratch_buffer, g_scratch_size));
  }
```


### How the VRAM Scratch Mechanism Works

Instead of running a separate GPU memory allocator or calling `cudaMalloc` on every token, `ggml-cuda.cu` mirrors the CPU graph allocator's memory layout in four steps:

1. **Pre-sizing a 1-to-1 VRAM mirror (`g_scratch_buffer`):** During context creation, `ggml_allocator` measures the worst-case byte size (`alloc_size`) needed in `lctx->buf_alloc` for all temporary graph tensors, and `ggml_cuda_set_scratch_size(alloc_size)` reserves that exact capacity for a single contiguous `g_scratch_buffer` on `g_main_device`.
2. **Marking temporary GPU tensors (`extra == NULL`):** In `ggml-cuda.cu`, a GPU tensor stores its VRAM pointer(s) inside a `ggml_tensor_extra_gpu` struct attached to `tensor->extra`. During `llama_build_graph()`, temporary tensors are tagged via `ggml_cuda_assign_buffers_no_alloc()`, which sets `backend = GGML_BACKEND_GPU` (and recursively tags view/reshape/permute parents) but intentionally leaves `extra = NULL`.
3. **Mapping CPU allocator offsets into VRAM (`ggml_cuda_assign_scratch_offset`):** When `ggml_allocator_alloc_graph()` runs on the CPU, it assigns every temporary tensor—including GPU-tagged ones—an aligned pointer `node->data` inside `lctx->buf_alloc`, reusing freed blocks across layers. `llama_decode()` then computes each tensor's byte offset `(char*)node->data - (char*)lctx->buf_alloc.data` and passes it to `ggml_cuda_assign_scratch_offset()`, which grabs a struct from the `g_temp_tensor_extras` ring buffer and points `extra->data_device[g_main_device]` to `(char*)g_scratch_buffer + offset` (or, for `GGML_OP_VIEW` and in-place ops over existing GPU buffers like `kv_self`, directly to the parent's `data_device` pointer plus `view_offset`).
4. **Uploading ("staging") dynamic `leafs` vs. assigning `nodes`:** CPU-populated input `leafs` must have their bytes copied from host RAM into their newly assigned `g_scratch_buffer` offsets via `ggml_cuda_copy_to_device()`, whereas `nodes` only need the VRAM pointer assigned because CUDA kernels will write their values during `ggml_graph_compute()`.



---

### How Different Tensors Pass Through Those Two Loops

The condition `node->backend == GGML_BACKEND_GPU && node->extra == NULL` filters the graph so only per-step temporary GPU tensors touch `g_scratch_buffer`:

* **Model weights and offloaded `kv_self.k` / `kv_self.v` (in `gf->leafs`):** Skipped because `extra != NULL`—they already received dedicated persistent `cudaMalloc` buffers during model load (`ggml_cuda_transform_tensor`) or KV cache init (`ggml_cuda_assign_buffers_no_scratch`).
* **CPU-only inputs like `inp_tokens` and `KQ_scale` (in `gf->leafs`):** Skipped because `backend == GGML_BACKEND_CPU`.
* **Dynamic GPU inputs `KQ_mask`, `KQ_pos`, and `K_shift` (in `gf->leafs`):** Matched when `n_gpu_layers` exceeds `n_layer + 2`. `llama_build_graph()` wrote their values into `lctx->buf_alloc` (pinned host memory allocated via `cudaMallocHost`), so the first loop assigns their VRAM scratch offset **and** stages their data to VRAM once via `ggml_cuda_copy_to_device()`.
* **Intermediate activations and KV views (in `gf->nodes`):** Matched when offloaded. The second loop assigns their `g_scratch_buffer` offset (or `kv_self` view offset) with zero host-to-device copy.



---

### Why Staging `KQ_mask` and `KQ_pos` Upfront Matters

When a GPU operation consumes a tensor left on `GGML_BACKEND_CPU` (such as `inpL` at the CPU-to-GPU boundary layer), `ggml_cuda_op_flatten()` or `ggml_cuda_op_mul_mat()` dynamically pulls a temporary device buffer from `g_cuda_buffer_pool` and copies the tensor from host to device on the fly. Because `KQ_mask` and `KQ_pos` are shared across all 32 to 80 transformer layers, staging them once into `g_scratch_buffer` before `ggml_graph_compute()` avoids re-uploading the attention mask and position array to the GPU on every single layer.
