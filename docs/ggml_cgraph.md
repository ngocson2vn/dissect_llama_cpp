# ggml_cgraph
In `ggml_cgraph`, every tensor reachable from the output is partitioned into one of two flat pointer arrays: **`leafs`** hold input data, constants, and model weights that require no computation, while **`nodes`** hold operation results arranged in topological execution order.

The two arrays differ across graph construction, memory management, and execution:

| Property | `leafs` (`n_leafs`) | `nodes` (`n_nodes`) |
| --- | --- | --- |
| **Classification Rule** | `op == GGML_OP_NONE` and `grad == NULL` | `op != GGML_OP_NONE` or `grad != NULL` |
| **Role in the DAG** | Terminal data sources (weights, caches, runtime inputs) | Computed operations and tensor views |
| **Source Pointers (`src[]`)** | Always `NULL` (no parent dependencies) | Point to 1 or more parent `leafs` or `nodes` |
| **Default Debug Name** | `"leaf_%d"` if unnamed | `"node_%d"` if unnamed |
| **CPU/GPU Execution** | Never scheduled or executed | Executed sequentially from index `0` to `n_nodes - 1` |
| **CUDA Scratch Staging** | Assigned VRAM offset **and** copied Host-to-Device (if `extra == NULL`) | Assigned VRAM offset only (populated by GPU kernels)

 |

---

## 1. How `ggml_visit_parents()` Classifies Tensors

When `ggml_build_forward_impl()` builds or expands a `ggml_cgraph`, it runs a post-order depth-first search via `ggml_visit_parents()`. After recursively visiting all `src[]` parents of a tensor (and skipping already-seen tensors via `visited_hash_table`), it classifies the tensor with a single check:

```cpp
if (node->op == GGML_OP_NONE && node->grad == NULL) {
    // leaf: constant, weight, or input buffer
    cgraph->leafs[cgraph->n_leafs] = node;
    cgraph->n_leafs++;
} else {
    // node: operation (or trainable parameter with a gradient)
    cgraph->nodes[cgraph->n_nodes] = node;
    cgraph->grads[cgraph->n_nodes] = node->grad;
    cgraph->n_nodes++;
}

```

Every tensor created by `ggml_new_tensor()` starts with `op = GGML_OP_NONE` and `grad = NULL`. If it is passed directly as an input to other operations, it stays `GGML_OP_NONE` and lands in `leafs`. If a tensor is created by an operator function (such as `ggml_mul_mat()`, `ggml_rms_norm()`, or `ggml_view_3d()`), that function sets `result->op` to a specific `ggml_op` enum and links its inputs into `result->src[]`, placing it in `nodes`.

(Note on `grad == NULL`: during training, a trainable weight has `op == GGML_OP_NONE` but a non-null `grad` tensor; routing it into `nodes` lets the parallel `cgraph->grads[]` array track its gradient while `GGML_OP_NONE` acts as a no-op during the forward pass.)

---

## 2. Concrete Examples in `llama_build_graph()`

In your LLaMA forward pass, tensors divide into `leafs` and `nodes` as follows:

* **`gf->leafs` (Data Sources)**
* **Model weights:** `tok_embeddings`, per-layer `attn_norm`, `wq`, `wk`, `wv`, `wo`, `ffn_norm`, `w1`, `w2`, `w3`, plus final `output_norm` and `output`.
* **KV cache backing buffers:** The raw 1D `kv_self.k` and `kv_self.v` tensors allocated at context initialization.
* **Per-batch runtime inputs:** `inp_tokens` (when `batch.token` is used), `inpL` (only when raw float `batch.embd` is passed instead of token IDs), `KQ_scale`, `KQ_mask`, `KQ_pos`, and `K_shift`.


* **`gf->nodes` (Operations & Views)**
* **Math and copy ops:** `GET_ROWS` (`inpL` in token mode), `RMS_NORM`, `MUL`, `MUL_MAT`, `ROPE`, `CPY` (writing `Kcur` and `Vcur` into the KV cache), `SCALE`, `ADD`, `SOFT_MAX`, `CONT`, and `UNARY` (`SILU`).
* **Zero-copy view and shape ops:** Tensors produced by `ggml_view_1d/2d/3d` (`k`, `v`, `K`, `V`), `ggml_reshape_2d/3d`, `ggml_permute` (`Q`, `KQV_merged`), and `ggml_transpose` (`Vcur`) are **`nodes`, not `leafs**`. Even though their forward compute handlers are no-ops (`NOP`) that share memory with `view_src`, they carry non-zero `op` codes (`GGML_OP_VIEW`, `GGML_OP_RESHAPE`, `GGML_OP_PERMUTE`, `GGML_OP_TRANSPOSE`) so they participate in dependency ordering and reference counting.





---

## 3. How the Engine Uses Each Array After Graph Build

Once `llama_build_graph()` returns `gf`, three downstream stages rely on the `leafs` vs. `nodes` split:

* **Buffer Lifetime Management (`ggml_allocator_alloc_graph`):** The allocator walks `gf->nodes` in topological order, ensuring each node and its `src[]` parents have memory, then decrements parent reference counts (`n_children` and `n_views`) so intermediate `nodes` can be freed and reused immediately after their last consumer runs. External `leafs` like model weights and `kv_self` lie outside `allocator->data`, so `ggml_allocator_is_own()` returns `false` and the allocator never frees them.
* **CUDA Scratch Upload (`llama_decode`):** When `GGML_USE_CUBLAS` is active, `llama_decode()` loops over `gf->leafs` and `gf->nodes` differently. Any GPU-offloaded **leaf** without a permanent device buffer (`extra == NULL`, such as `KQ_mask` or `KQ_pos`) is assigned an offset in the CUDA scratch buffer **and** uploaded from host RAM via `ggml_cuda_copy_to_device()`. Any GPU-offloaded **node** with `extra == NULL` only receives a scratch offset—no host-to-device copy occurs because GPU kernels compute its contents dynamically.
* **Thread Planning & Execution (`ggml_graph_plan` & `ggml_graph_compute`):** Both functions iterate exclusively over `nodes` (`0` to `n_nodes - 1`) to assign thread counts (`n_tasks`) and run forward kernels. Because post-order DFS visits every `src[]` dependency before appending a node, executing `nodes` linearly from `0` to `n_nodes - 1` guarantees all parent `leafs` and upstream `nodes` are ready, landing `result_norm` at `nodes[n_nodes - 2]` and `result_output` at `nodes[n_nodes - 1]`.