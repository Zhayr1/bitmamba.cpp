#pragma once
#include <vector>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "bitmamba/tensor.h"
#include "bitmamba/lora.h"

namespace bitmamba {
    inline float silu(float x) { return x / (1.0f + expf(-x)); }
    inline float softplus(float x) { return logf(1.0f + expf(x)); }

    // Reusable 64-byte aligned scratchpad to eliminate all per-token heap allocations.
    struct ScratchBuffer {
        static constexpr int MAX_BATCH_TILE = 8;

        // Single-token buffers
        float*   x_norm        = nullptr; // max(d_inner, d_model)
        int8_t*  x_quant       = nullptr; // max_cols_padded
        float*   proj_out      = nullptr; // 2*d_inner + 3*n_heads
        float*   y             = nullptr; // d_inner
        float*   final_feat    = nullptr; // d_model
        float*   logits        = nullptr; // vocab_size

        // Batched prefill / PPL buffers (sized for MAX_BATCH_TILE tokens)
        float*   batch_cur_x   = nullptr; // MAX_BATCH_TILE * d_model
        float*   batch_next_x  = nullptr; // MAX_BATCH_TILE * d_model
        float*   batch_proj    = nullptr; // MAX_BATCH_TILE * proj_dim
        float*   batch_y       = nullptr; // MAX_BATCH_TILE * d_inner
        float*   batch_x_norm  = nullptr; // MAX_BATCH_TILE * max_cols_padded
        int8_t*  batch_x_quant = nullptr; // MAX_BATCH_TILE * max_cols_padded
        float*   batch_scale_x = nullptr; // MAX_BATCH_TILE
        int32_t* batch_sum_x   = nullptr; // MAX_BATCH_TILE
        float*   batch_logits  = nullptr; // MAX_BATCH_TILE * vocab_size

        // Deduplication stamp array for repetition penalty (O(1) per token, zero alloc)
        uint32_t* penalty_stamp = nullptr;
        uint32_t  current_stamp = 0;

        int max_cols_padded = 0;
        int vocab_size      = 0;

        ScratchBuffer() = default;
        ~ScratchBuffer() { release(); }

        ScratchBuffer(const ScratchBuffer&) = delete;
        ScratchBuffer& operator=(const ScratchBuffer&) = delete;

        void init(int d_model, int d_inner, int proj_dim, int vocab);
        void release();
    };

    // Core pointer-based kernels (zero allocation)
    void rms_norm_ptr(const float* x, const float* weight, int size, float* out);

    // Repack consecutive 2-bit packed bytes (4 weights/byte) into SIMD-striped 32-byte blocks (128 weights/block).
    void repack_row_to_striped(const uint8_t* src_packed, int cols, uint8_t* dst_striped);

    // Fast BitLinear GEMV (single token, optional runtime LoRA)
    void bitlinear_forward_ptr(const float* x, const Tensor& w, const Tensor& norm_w,
                               float* out, ScratchBuffer& scratch,
                               const LoraSlot* lora = nullptr, float lora_scale = 0.0f);

    // Fast batched BitLinear GEMM (T <= MAX_BATCH_TILE tokens, optional runtime LoRA)
    void bitlinear_forward_batch(const float* x_batch, int T, const Tensor& w, const Tensor& norm_w,
                                 float* out_batch, ScratchBuffer& scratch,
                                 const LoraSlot* lora = nullptr, float lora_scale = 0.0f);

    // Embedding lookup supporting FP32 (0), FP16 (4), and INT8-row (5)
    void embed_lookup(const Tensor& embed, int token, int d_model, float* out);

    // Vectorized AVX2/NEON Conv1D (ring-buffer) + SiLU + SSM step
    void mamba_ssm_conv_step(const float* proj_out,
                             int d_inner, int n_heads, int head_dim, int d_conv,
                             const float* conv1d_w_T, const float* conv1d_b,
                             const float* dt_bias, const float* A_neg, const float* D,
                             float* conv_state, int& conv_pos, float* ssm_state,
                             float* y_out);

    // Fast AVX2/NEON softmax + logprob helper
    void compute_softmax_rank_logprob(const float* logits, int vocab_size,
                                      int target_token, int& out_rank, float& out_log_prob);

    // Backward-compatible public APIs
    void rms_norm(const std::vector<float>& x, const Tensor& weight, std::vector<float>& out);

    void bitlinear_forward(const std::vector<float>& x,
                           const Tensor& w,
                           const Tensor& norm_w,
                           std::vector<float>& out,
                           const LoraSlot* lora = nullptr,
                           float lora_scale = 0.0f);

    void bitlinear_forward_batched(const float* X,
                                   int T,
                                   const Tensor& w,
                                   const Tensor& norm_w,
                                   float* OUT,
                                   const LoraSlot* lora = nullptr,
                                   float lora_scale = 0.0f);
}
