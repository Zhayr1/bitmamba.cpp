#pragma once
#include <vector>
#include <algorithm>
#include "bitmamba/tensor.h"
#include "bitmamba/kernels.h"
#include "bitmamba/lora.h"

namespace bitmamba {

    // ---------------------------------------------------------------------------
    // MambaState — runtime recurrent memory, separated from weights.
    // conv_state uses transposed ring-buffer layout [d_conv - 1][d_inner]
    // so channels along d_inner are contiguous for SIMD loads with zero shifting.
    // ---------------------------------------------------------------------------
    struct MambaState {
        std::vector<float> conv_state; // size: (d_conv - 1) * d_inner
        std::vector<float> ssm_state;  // size: d_inner
        int conv_pos = 0;

        void init(int d_inner, int d_conv) {
            conv_state.assign((size_t)(d_conv - 1) * d_inner, 0.0f);
            ssm_state.assign(d_inner, 0.0f);
            conv_pos = 0;
        }

        void reset() {
            std::fill(conv_state.begin(), conv_state.end(), 0.0f);
            std::fill(ssm_state.begin(), ssm_state.end(), 0.0f);
            conv_pos = 0;
        }
    };

    // ---------------------------------------------------------------------------
    // BitMambaBlock — weights only (no runtime state).
    // ---------------------------------------------------------------------------
    class BitMambaBlock {
    public:
        Tensor in_proj_norm, in_proj, conv1d_w, conv1d_b, dt_bias, A_log, D, out_proj_norm, out_proj;
        int d_model, d_inner, n_heads, head_dim, d_conv;

        // Precomputed at load time for fast vectorized SSM/Conv1D step
        std::vector<float> conv1d_w_T; // [d_conv][d_inner]
        std::vector<float> A_neg;      // -expf(A_log[h]), size n_heads

        void init_cache(int d_m, int heads, int expand = 2, int conv_k = 4);
        void prepare_weights();

        // Zero-allocation single-token step (supports RYS via external state + optional LoRA)
        void step_ptr(const float* u,
                      float* out_buffer,
                      MambaState& state,
                      ScratchBuffer& scratch,
                      const LoraSlot* lora_in_proj  = nullptr,
                      const LoraSlot* lora_out_proj = nullptr,
                      float lora_scale = 0.0f);

        // Batched prefill step for T <= MAX_BATCH_TILE tokens
        void step_batch(const float* u_batch,
                        int T,
                        float* out_batch,
                        MambaState& state,
                        ScratchBuffer& scratch,
                        const LoraSlot* lora_in_proj  = nullptr,
                        const LoraSlot* lora_out_proj = nullptr,
                        float lora_scale = 0.0f);

        // Backward-compatible wrappers
        void step(const std::vector<float>& u,
                  std::vector<float>& out_buffer,
                  MambaState& state,
                  const LoraSlot* lora_in_proj  = nullptr,
                  const LoraSlot* lora_out_proj = nullptr,
                  float lora_scale = 0.0f);

        void prefill_block(const float* X, int T, float* OUT,
                           float* proj_out_scratch,
                           float* y_scratch,
                           MambaState& state,
                           const LoraSlot* lora_in_proj,
                           const LoraSlot* lora_out_proj,
                           float lora_scale);
    };

} // namespace bitmamba
