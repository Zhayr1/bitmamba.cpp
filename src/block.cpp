#include "bitmamba/block.h"
#include "bitmamba/kernels.h"
#include <algorithm>
#include <cmath>

namespace bitmamba {

    void BitMambaBlock::init_cache(int d_m, int heads, int expand, int conv_k) {
        d_model  = d_m;
        n_heads  = heads;
        d_inner  = d_model * expand;
        head_dim = d_inner / n_heads;
        d_conv   = conv_k;
    }

    void BitMambaBlock::prepare_weights() {
        A_neg.resize(n_heads);
        const float* alog = A_log.fp32_ptr();
        for (int h = 0; h < n_heads; ++h) {
            A_neg[h] = -expf(alog[h]);
        }

        conv1d_w_T.resize((size_t)d_conv * d_inner);
        const float* cw = conv1d_w.fp32_ptr();
        for (int idx = 0; idx < d_inner; ++idx) {
            for (int k = 0; k < d_conv; ++k) {
                conv1d_w_T[(size_t)k * d_inner + idx] = cw[(size_t)idx * d_conv + k];
            }
        }
    }

    void BitMambaBlock::step_ptr(const float* u,
                                 float* out_buffer,
                                 MambaState& state,
                                 ScratchBuffer& scratch,
                                 const LoraSlot* lora_in_proj,
                                 const LoraSlot* lora_out_proj,
                                 float lora_scale) {
        bitlinear_forward_ptr(u, in_proj, in_proj_norm, scratch.proj_out, scratch,
                              lora_in_proj, lora_scale);

        mamba_ssm_conv_step(scratch.proj_out,
                            d_inner, n_heads, head_dim, d_conv,
                            conv1d_w_T.data(), conv1d_b.fp32_ptr(),
                            dt_bias.fp32_ptr(), A_neg.data(), D.fp32_ptr(),
                            state.conv_state.data(), state.conv_pos, state.ssm_state.data(),
                            scratch.y);

        bitlinear_forward_ptr(scratch.y, out_proj, out_proj_norm, out_buffer, scratch,
                              lora_out_proj, lora_scale);
    }

    void BitMambaBlock::step_batch(const float* u_batch,
                                   int T,
                                   float* out_batch,
                                   MambaState& state,
                                   ScratchBuffer& scratch,
                                   const LoraSlot* lora_in_proj,
                                   const LoraSlot* lora_out_proj,
                                   float lora_scale) {
        if (T <= 1) {
            if (T == 1) step_ptr(u_batch, out_batch, state, scratch, lora_in_proj, lora_out_proj, lora_scale);
            return;
        }

        bitlinear_forward_batch(u_batch, T, in_proj, in_proj_norm, scratch.batch_proj, scratch,
                                lora_in_proj, lora_scale);

        const int proj_dim = in_proj.rows;
        const float* cw_T  = conv1d_w_T.data();
        const float* cb    = conv1d_b.fp32_ptr();
        const float* dtb   = dt_bias.fp32_ptr();
        const float* aneg  = A_neg.data();
        const float* dptr  = D.fp32_ptr();

        for (int t = 0; t < T; ++t) {
            mamba_ssm_conv_step(scratch.batch_proj + (size_t)t * proj_dim,
                                d_inner, n_heads, head_dim, d_conv,
                                cw_T, cb, dtb, aneg, dptr,
                                state.conv_state.data(), state.conv_pos, state.ssm_state.data(),
                                scratch.batch_y + (size_t)t * d_inner);
        }

        bitlinear_forward_batch(scratch.batch_y, T, out_proj, out_proj_norm, out_batch, scratch,
                                lora_out_proj, lora_scale);
    }

    void BitMambaBlock::step(const std::vector<float>& u,
                             std::vector<float>& out_buffer,
                             MambaState& state,
                             const LoraSlot* lora_in_proj,
                             const LoraSlot* lora_out_proj,
                             float lora_scale) {
        ScratchBuffer tmp;
        tmp.init(d_model, d_inner, in_proj.rows, 1);
        step_ptr(u.data(), out_buffer.data(), state, tmp, lora_in_proj, lora_out_proj, lora_scale);
    }

    void BitMambaBlock::prefill_block(const float* X, int T, float* OUT,
                                      float* proj_out_scratch,
                                      float* y_scratch,
                                      MambaState& state,
                                      const LoraSlot* lora_in_proj,
                                      const LoraSlot* lora_out_proj,
                                      float lora_scale) {
        (void)proj_out_scratch;
        (void)y_scratch;
        ScratchBuffer tmp;
        tmp.init(d_model, d_inner, in_proj.rows, 1);
        int pos = 0;
        while (pos < T) {
            int tile = std::min(ScratchBuffer::MAX_BATCH_TILE, T - pos);
            step_batch(X + (size_t)pos * d_model, tile, OUT + (size_t)pos * d_model,
                       state, tmp, lora_in_proj, lora_out_proj, lora_scale);
            pos += tile;
        }
    }

} // namespace bitmamba
