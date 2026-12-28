#include "bitmamba/kernels.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <omp.h>

#if defined(__AVX2__)
  #define BM_ISA_X86 1
  #include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define BM_ISA_NEON 1
  #include <arm_neon.h>
#else
  #define BM_ISA_SCALAR 1
#endif

namespace bitmamba {

    // -----------------------------------------------------------------------
    // ScratchBuffer lifecycle
    // -----------------------------------------------------------------------
    void ScratchBuffer::init(int d_model, int d_inner, int proj_dim, int vocab) {
        release();
        int max_cols = std::max(d_model, d_inner);
        max_cols_padded = ((max_cols + 127) / 128) * 128;
        vocab_size = vocab;

        x_norm        = static_cast<float*>(aligned_alloc_64((size_t)max_cols_padded * sizeof(float)));
        x_quant       = static_cast<int8_t*>(aligned_alloc_64((size_t)max_cols_padded * sizeof(int8_t)));
        proj_out      = static_cast<float*>(aligned_alloc_64((size_t)proj_dim * sizeof(float)));
        y             = static_cast<float*>(aligned_alloc_64((size_t)d_inner * sizeof(float)));
        final_feat    = static_cast<float*>(aligned_alloc_64((size_t)d_model * sizeof(float)));
        logits        = static_cast<float*>(aligned_alloc_64((size_t)vocab * sizeof(float)));

        batch_cur_x   = static_cast<float*>(aligned_alloc_64((size_t)MAX_BATCH_TILE * d_model * sizeof(float)));
        batch_next_x  = static_cast<float*>(aligned_alloc_64((size_t)MAX_BATCH_TILE * d_model * sizeof(float)));
        batch_proj    = static_cast<float*>(aligned_alloc_64((size_t)MAX_BATCH_TILE * proj_dim * sizeof(float)));
        batch_y       = static_cast<float*>(aligned_alloc_64((size_t)MAX_BATCH_TILE * d_inner * sizeof(float)));
        batch_x_norm  = static_cast<float*>(aligned_alloc_64((size_t)MAX_BATCH_TILE * max_cols_padded * sizeof(float)));
        batch_x_quant = static_cast<int8_t*>(aligned_alloc_64((size_t)MAX_BATCH_TILE * max_cols_padded * sizeof(int8_t)));
        batch_scale_x = static_cast<float*>(aligned_alloc_64((size_t)MAX_BATCH_TILE * sizeof(float)));
        batch_sum_x   = static_cast<int32_t*>(aligned_alloc_64((size_t)MAX_BATCH_TILE * sizeof(int32_t)));
        batch_logits  = static_cast<float*>(aligned_alloc_64((size_t)MAX_BATCH_TILE * vocab * sizeof(float)));

        penalty_stamp = static_cast<uint32_t*>(aligned_alloc_64((size_t)vocab * sizeof(uint32_t)));
        if (penalty_stamp) std::memset(penalty_stamp, 0, (size_t)vocab * sizeof(uint32_t));
        current_stamp = 0;
    }

    void ScratchBuffer::release() {
        auto freep = [](auto*& p) { if (p) { aligned_free_64(p); p = nullptr; } };
        freep(x_norm);
        freep(x_quant);
        freep(proj_out);
        freep(y);
        freep(final_feat);
        freep(logits);
        freep(batch_cur_x);
        freep(batch_next_x);
        freep(batch_proj);
        freep(batch_y);
        freep(batch_x_norm);
        freep(batch_x_quant);
        freep(batch_scale_x);
        freep(batch_sum_x);
        freep(batch_logits);
        freep(penalty_stamp);
        max_cols_padded = 0;
        vocab_size = 0;
        current_stamp = 0;
    }

    // -----------------------------------------------------------------------
    // SIMD Helpers
    // -----------------------------------------------------------------------
#if BM_ISA_X86
    static inline float hsum_ps(__m256 v) {
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }

    static inline float hmax_ps(__m256 v) {
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 m = _mm_max_ps(lo, hi);
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        return _mm_cvtss_f32(m);
    }

    static inline int32_t hsum_epi32(__m256i v) {
        __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
        return _mm_cvtsi128_si32(s);
    }

    static inline int popcount32(unsigned x) {
#if defined(_MSC_VER)
        return (int)__popcnt(x);
#else
        return __builtin_popcount(x);
#endif
    }

    // Fast AVX2 exp(x) accurate to ~1e-6 for x in [-88, 88]
    static inline __m256 fast_exp_avx2(__m256 x) {
        const __m256 v_min = _mm256_set1_ps(-87.33654475f);
        const __m256 v_max = _mm256_set1_ps(88.37626266f);
        x = _mm256_max_ps(v_min, _mm256_min_ps(v_max, x));

        const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
        const __m256 ln2hi = _mm256_set1_ps(0.693359375f);
        const __m256 ln2lo = _mm256_set1_ps(-2.12194440e-4f);

        __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(fx, ln2hi, x);
        r = _mm256_fnmadd_ps(fx, ln2lo, r);

        __m256 p = _mm256_set1_ps(1.9875691500e-4f);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
        p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));

        __m256i emm0 = _mm256_cvttps_epi32(fx);
        emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
        emm0 = _mm256_slli_epi32(emm0, 23);
        return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
    }

    static inline __m256 fast_silu_avx2(__m256 x) {
        __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
        __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), fast_exp_avx2(neg_x));
        return _mm256_div_ps(x, denom);
    }

    // Unpack 32 striped bytes -> 4 x 32 unsigned bytes in {0, 1, 2} (representing {-1, 0, +1} + 1)
    static inline void unpack128_striped_x86(const uint8_t* p,
                                             __m256i& u0, __m256i& u1,
                                             __m256i& u2, __m256i& u3) {
        const __m256i mask3 = _mm256_set1_epi8(0x03);
        __m256i bytes = _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
        u0 = _mm256_and_si256(bytes, mask3);
        u1 = _mm256_and_si256(_mm256_srli_epi16(bytes, 2), mask3);
        u2 = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask3);
        u3 = _mm256_and_si256(_mm256_srli_epi16(bytes, 6), mask3);
    }

    // Dot-product accumulate 128 u8 weights ({0,1,2}) with 128 s8 activations.
    static inline __m256i dot128_u8s8_x86(__m256i acc,
                                          __m256i u0, __m256i u1, __m256i u2, __m256i u3,
                                          __m256i x0, __m256i x1, __m256i x2, __m256i x3) {
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
        acc = _mm256_dpbusd_epi32(acc, u0, x0);
        acc = _mm256_dpbusd_epi32(acc, u1, x1);
        acc = _mm256_dpbusd_epi32(acc, u2, x2);
        acc = _mm256_dpbusd_epi32(acc, u3, x3);
        return acc;
#else
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256i s0 = _mm256_maddubs_epi16(u0, x0);
        __m256i s1 = _mm256_maddubs_epi16(u1, x1);
        __m256i s2 = _mm256_maddubs_epi16(u2, x2);
        __m256i s3 = _mm256_maddubs_epi16(u3, x3);
        __m256i sum01 = _mm256_add_epi16(s0, s1);
        __m256i sum23 = _mm256_add_epi16(s2, s3);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(sum01, ones16));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(sum23, ones16));
        return acc;
#endif
    }
#endif

    // -----------------------------------------------------------------------
    // Load-time 2-bit weight repacking into SIMD-striped 32-byte blocks
    //
    // Standard layout: byte j holds cols [4j, 4j+1, 4j+2, 4j+3] in bit-pairs 0..3.
    // Striped layout (per 128-col block = 32 bytes):
    //   byte k (0..31) holds:
    //     bits 0..1: col (block*128 +  0 + k)
    //     bits 2..3: col (block*128 + 32 + k)
    //     bits 4..5: col (block*128 + 64 + k)
    //     bits 6..7: col (block*128 + 96 + k)
    // Padding cols >= actual_cols are encoded as 1 (value 0 in ternary).
    // -----------------------------------------------------------------------
    void repack_row_to_striped(const uint8_t* src_packed, int cols, uint8_t* dst_striped) {
        const int n_blocks = (cols + 127) / 128;
        auto get_w = [&](int c) -> uint8_t {
            if (c >= cols) return 1;
            return (src_packed[c >> 2] >> ((c & 3) * 2)) & 0x03;
        };

        for (int b = 0; b < n_blocks; ++b) {
            const int base = b * 128;
            uint8_t* dst = dst_striped + (size_t)b * 32;
            for (int k = 0; k < 32; ++k) {
                uint8_t w0 = get_w(base + k);
                uint8_t w1 = get_w(base + 32 + k);
                uint8_t w2 = get_w(base + 64 + k);
                uint8_t w3 = get_w(base + 96 + k);
                dst[k] = static_cast<uint8_t>(w0 | (w1 << 2) | (w2 << 4) | (w3 << 6));
            }
        }
    }

    // -----------------------------------------------------------------------
    // RMSNorm (pointer-based, zero alloc)
    // -----------------------------------------------------------------------
    void rms_norm_ptr(const float* x, const float* weight, int size, float* out) {
        float sum_sq = 0.0f;
        int i = 0;
#if BM_ISA_X86
        __m256 sum_vec = _mm256_setzero_ps();
        for (; i <= size - 8; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            sum_vec = _mm256_fmadd_ps(v, v, sum_vec);
        }
        sum_sq = hsum_ps(sum_vec);
        for (; i < size; ++i) sum_sq += x[i] * x[i];

        float rms = 1.0f / sqrtf(sum_sq / (float)size + 1e-6f);
        __m256 rms_vec = _mm256_set1_ps(rms);
        i = 0;
        for (; i <= size - 8; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, rms_vec), vw));
        }
        for (; i < size; ++i) out[i] = x[i] * rms * weight[i];
#elif BM_ISA_NEON
        float32x4_t sum_vec = vdupq_n_f32(0.0f);
        for (; i <= size - 4; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            sum_vec = vfmaq_f32(sum_vec, v, v);
        }
        sum_sq = vaddvq_f32(sum_vec);
        for (; i < size; ++i) sum_sq += x[i] * x[i];

        float rms = 1.0f / sqrtf(sum_sq / (float)size + 1e-6f);
        float32x4_t rms_vec = vdupq_n_f32(rms);
        i = 0;
        for (; i <= size - 4; i += 4) {
            float32x4_t vx = vld1q_f32(x + i);
            float32x4_t vw = vld1q_f32(weight + i);
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, rms_vec), vw));
        }
        for (; i < size; ++i) out[i] = x[i] * rms * weight[i];
#else
        for (; i < size; ++i) sum_sq += x[i] * x[i];
        float rms = 1.0f / sqrtf(sum_sq / (float)size + 1e-6f);
        for (i = 0; i < size; ++i) out[i] = x[i] * rms * weight[i];
#endif
    }

    // -----------------------------------------------------------------------
    // Fused RMSNorm + AbsMax + Vectorized INT8 Quantize + sum(x_q)
    // -----------------------------------------------------------------------
    static void rms_norm_and_quantize(const float* x, const float* norm_w,
                                      int cols, int padded_cols,
                                      float* x_norm, int8_t* x_quant,
                                      float& out_scale_x, int32_t& out_sum_x) {
        int i = 0;
        float sum_sq = 0.0f;
        float max_abs = 0.0f;
        int32_t sum_x = 0;

#if BM_ISA_X86
        __m256 v_sumsq = _mm256_setzero_ps();
        for (; i <= cols - 8; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            v_sumsq = _mm256_fmadd_ps(v, v, v_sumsq);
        }
        sum_sq = hsum_ps(v_sumsq);
        for (; i < cols; ++i) sum_sq += x[i] * x[i];

        const float rms = 1.0f / sqrtf(sum_sq / (float)cols + 1e-6f);
        const __m256 v_rms = _mm256_set1_ps(rms);
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 v_max = _mm256_setzero_ps();

        i = 0;
        for (; i <= cols - 8; i += 8) {
            __m256 xn = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), v_rms),
                                      _mm256_loadu_ps(norm_w + i));
            _mm256_storeu_ps(x_norm + i, xn);
            v_max = _mm256_max_ps(v_max, _mm256_and_ps(xn, abs_mask));
        }
        max_abs = hmax_ps(v_max);
        for (; i < cols; ++i) {
            float xn = x[i] * rms * norm_w[i];
            x_norm[i] = xn;
            float ax = fabsf(xn);
            if (ax > max_abs) max_abs = ax;
        }

        const float scale_x = 127.0f / (max_abs + 1e-5f);
        out_scale_x = scale_x;

        const __m256 v_sc = _mm256_set1_ps(scale_x);
        const __m256 v_lo = _mm256_set1_ps(-128.0f);
        const __m256 v_hi = _mm256_set1_ps(127.0f);
        __m256i v_sum = _mm256_setzero_si256();

        i = 0;
        for (; i <= cols - 32; i += 32) {
            auto q8 = [&](int off) -> __m256i {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x_norm + off), v_sc);
                v = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v));
                return _mm256_cvtps_epi32(_mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            };
            __m256i q0 = q8(i);
            __m256i q1 = q8(i + 8);
            __m256i q2 = q8(i + 16);
            __m256i q3 = q8(i + 24);

            v_sum = _mm256_add_epi32(v_sum, _mm256_add_epi32(_mm256_add_epi32(q0, q1),
                                                             _mm256_add_epi32(q2, q3)));

            __m256i p01 = _mm256_packs_epi32(q0, q1);
            __m256i p23 = _mm256_packs_epi32(q2, q3);
            __m256i p8  = _mm256_packs_epi16(p01, p23);
            p8 = _mm256_permutevar8x32_epi32(p8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_quant + i), p8);
        }
        sum_x = hsum_epi32(v_sum);
        for (; i < cols; ++i) {
            float v = x_norm[i] * scale_x;
            if (v > 127.0f) v = 127.0f;
            else if (v < -128.0f) v = -128.0f;
            int8_t q = static_cast<int8_t>(std::lrintf(v));
            x_quant[i] = q;
            sum_x += q;
        }
#elif BM_ISA_NEON
        float32x4_t v_sumsq = vdupq_n_f32(0.0f);
        for (; i <= cols - 4; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            v_sumsq = vfmaq_f32(v_sumsq, v, v);
        }
        sum_sq = vaddvq_f32(v_sumsq);
        for (; i < cols; ++i) sum_sq += x[i] * x[i];

        const float rms = 1.0f / sqrtf(sum_sq / (float)cols + 1e-6f);
        const float32x4_t v_rms = vdupq_n_f32(rms);
        float32x4_t v_max = vdupq_n_f32(0.0f);

        i = 0;
        for (; i <= cols - 4; i += 4) {
            float32x4_t xn = vmulq_f32(vmulq_f32(vld1q_f32(x + i), v_rms), vld1q_f32(norm_w + i));
            vst1q_f32(x_norm + i, xn);
            v_max = vmaxq_f32(v_max, vabsq_f32(xn));
        }
        max_abs = vmaxvq_f32(v_max);
        for (; i < cols; ++i) {
            float xn = x[i] * rms * norm_w[i];
            x_norm[i] = xn;
            float ax = fabsf(xn);
            if (ax > max_abs) max_abs = ax;
        }

        const float scale_x = 127.0f / (max_abs + 1e-5f);
        out_scale_x = scale_x;

        const float32x4_t v_sc = vdupq_n_f32(scale_x);
        const float32x4_t v_lo = vdupq_n_f32(-128.0f);
        const float32x4_t v_hi = vdupq_n_f32(127.0f);
        int32x4_t v_sum = vdupq_n_s32(0);

        i = 0;
        for (; i <= cols - 16; i += 16) {
            auto q4 = [&](int off) -> int32x4_t {
                float32x4_t v = vmulq_f32(vld1q_f32(x_norm + off), v_sc);
                v = vmaxq_f32(v_lo, vminq_f32(v_hi, v));
                return vcvtnq_s32_f32(v);
            };
            int32x4_t q0 = q4(i), q1 = q4(i + 4), q2 = q4(i + 8), q3 = q4(i + 12);
            v_sum = vaddq_s32(v_sum, vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
            int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(x_quant + i, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
        }
        sum_x = vaddvq_s32(v_sum);
        for (; i < cols; ++i) {
            float v = x_norm[i] * scale_x;
            if (v > 127.0f) v = 127.0f;
            else if (v < -128.0f) v = -128.0f;
            int8_t q = static_cast<int8_t>(std::lrintf(v));
            x_quant[i] = q;
            sum_x += q;
        }
#else
        for (i = 0; i < cols; ++i) sum_sq += x[i] * x[i];
        const float rms = 1.0f / sqrtf(sum_sq / (float)cols + 1e-6f);
        for (i = 0; i < cols; ++i) {
            float xn = x[i] * rms * norm_w[i];
            x_norm[i] = xn;
            float ax = fabsf(xn);
            if (ax > max_abs) max_abs = ax;
        }
        const float scale_x = 127.0f / (max_abs + 1e-5f);
        out_scale_x = scale_x;
        for (i = 0; i < cols; ++i) {
            float v = x_norm[i] * scale_x;
            if (v > 127.0f) v = 127.0f;
            else if (v < -128.0f) v = -128.0f;
            int8_t q = static_cast<int8_t>(std::lrintf(v));
            x_quant[i] = q;
            sum_x += q;
        }
#endif
        for (int p = cols; p < padded_cols; ++p) x_quant[p] = 0;
        out_sum_x = sum_x;
    }

    // -----------------------------------------------------------------------
    // Fast Single-Token GEMV over SIMD-striped 2-bit weights (4-row unrolled)
    // -----------------------------------------------------------------------
    static void gemv_striped(const int8_t* x_quant, int32_t sum_x, float scale_x,
                             const Tensor& w, float* out) {
        const int rows = w.rows;
        const int n_blocks = w.striped_cols / 128;
        const size_t row_bytes = (size_t)n_blocks * 32;
        const uint8_t* base = w.striped_packed.ptr;
        const float inv_total_scale = w.inv_scale / scale_x;

#if BM_ISA_X86
        const int rows4 = rows & ~3;

        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows4; r += 4) {
            const uint8_t* p0 = base + (size_t)r * row_bytes;
            const uint8_t* p1 = p0 + row_bytes;
            const uint8_t* p2 = p1 + row_bytes;
            const uint8_t* p3 = p2 + row_bytes;

            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256();
            __m256i acc3 = _mm256_setzero_si256();

            for (int b = 0; b < n_blocks; ++b) {
                const int8_t* xp = x_quant + b * 128;
                __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
                __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
                __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64));
                __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96));

                const size_t off = (size_t)b * 32;
                __m256i u0, u1, u2, u3;

                unpack128_striped_x86(p0 + off, u0, u1, u2, u3);
                acc0 = dot128_u8s8_x86(acc0, u0, u1, u2, u3, x0, x1, x2, x3);

                unpack128_striped_x86(p1 + off, u0, u1, u2, u3);
                acc1 = dot128_u8s8_x86(acc1, u0, u1, u2, u3, x0, x1, x2, x3);

                unpack128_striped_x86(p2 + off, u0, u1, u2, u3);
                acc2 = dot128_u8s8_x86(acc2, u0, u1, u2, u3, x0, x1, x2, x3);

                unpack128_striped_x86(p3 + off, u0, u1, u2, u3);
                acc3 = dot128_u8s8_x86(acc3, u0, u1, u2, u3, x0, x1, x2, x3);
            }

            out[r]     = (float)(hsum_epi32(acc0) - sum_x) * inv_total_scale;
            out[r + 1] = (float)(hsum_epi32(acc1) - sum_x) * inv_total_scale;
            out[r + 2] = (float)(hsum_epi32(acc2) - sum_x) * inv_total_scale;
            out[r + 3] = (float)(hsum_epi32(acc3) - sum_x) * inv_total_scale;
        }

        for (int r = rows4; r < rows; ++r) {
            const uint8_t* pr = base + (size_t)r * row_bytes;
            __m256i acc = _mm256_setzero_si256();
            for (int b = 0; b < n_blocks; ++b) {
                const int8_t* xp = x_quant + b * 128;
                __m256i u0, u1, u2, u3;
                unpack128_striped_x86(pr + (size_t)b * 32, u0, u1, u2, u3);
                acc = dot128_u8s8_x86(acc, u0, u1, u2, u3,
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(xp)),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32)),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64)),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96)));
            }
            out[r] = (float)(hsum_epi32(acc) - sum_x) * inv_total_scale;
        }
#elif BM_ISA_NEON
        (void)sum_x;
        const uint8x16_t m3 = vdupq_n_u8(3);
        const int8x16_t one = vdupq_n_s8(1);

        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            const uint8_t* pr = base + (size_t)r * row_bytes;
            int32x4_t acc = vdupq_n_s32(0);

            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* pb = pr + (size_t)b * 32;
                const int8_t*  xp = x_quant + b * 128;

                uint8x16_t blo = vld1q_u8(pb);
                uint8x16_t bhi = vld1q_u8(pb + 16);

                auto dot16 = [&](int8x16_t wv, const int8_t* xptr) {
                    int8x16_t xv = vld1q_s8(xptr);
#ifdef __ARM_FEATURE_DOTPROD
                    acc = vdotq_s32(acc, wv, xv);
#else
                    int16x8_t lo = vmull_s8(vget_low_s8(wv), vget_low_s8(xv));
                    int16x8_t hi = vmull_high_s8(wv, xv);
                    acc = vpadalq_s16(acc, lo);
                    acc = vpadalq_s16(acc, hi);
#endif
                };

                dot16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(blo, m3)), one), xp);
                dot16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bhi, m3)), one), xp + 16);
                dot16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(blo, 2), m3)), one), xp + 32);
                dot16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bhi, 2), m3)), one), xp + 48);
                dot16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(blo, 4), m3)), one), xp + 64);
                dot16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bhi, 4), m3)), one), xp + 80);
                dot16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(blo, 6), m3)), one), xp + 96);
                dot16(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bhi, 6), m3)), one), xp + 112);
            }
            out[r] = (float)vaddvq_s32(acc) * inv_total_scale;
        }
#else
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            const uint8_t* pr = base + (size_t)r * row_bytes;
            int32_t acc = 0;
            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* pb = pr + (size_t)b * 32;
                const int8_t* xp = x_quant + b * 128;
                for (int k = 0; k < 32; ++k) {
                    uint8_t byte = pb[k];
                    acc += (int)(byte & 3) * (int)xp[k];
                    acc += (int)((byte >> 2) & 3) * (int)xp[32 + k];
                    acc += (int)((byte >> 4) & 3) * (int)xp[64 + k];
                    acc += (int)((byte >> 6) & 3) * (int)xp[96 + k];
                }
            }
            out[r] = (float)(acc - sum_x) * inv_total_scale;
        }
#endif
    }

    void bitlinear_forward_ptr(const float* x, const Tensor& w, const Tensor& norm_w,
                               float* out, ScratchBuffer& scratch,
                               const LoraSlot* lora, float lora_scale) {
        float scale_x = 1.0f;
        int32_t sum_x = 0;
        rms_norm_and_quantize(x, norm_w.fp32_ptr(), w.cols, w.striped_cols,
                              scratch.x_norm, scratch.x_quant, scale_x, sum_x);
        gemv_striped(scratch.x_quant, sum_x, scale_x, w, out);
        if (lora && !lora->empty()) {
            apply_lora_delta(scratch.x_norm, *lora, lora_scale, out);
        }
    }

    // -----------------------------------------------------------------------
    // Batched GEMM: T <= MAX_BATCH_TILE tokens (register-unrolled for T=2..8)
    // -----------------------------------------------------------------------
    void bitlinear_forward_batch(const float* x_batch, int T, const Tensor& w, const Tensor& norm_w,
                                 float* out_batch, ScratchBuffer& scratch,
                                 const LoraSlot* lora, float lora_scale) {
        if (T <= 0) return;
        if (T == 1) {
            bitlinear_forward_ptr(x_batch, w, norm_w, out_batch, scratch, lora, lora_scale);
            return;
        }

        const int cols = w.cols;
        const int striped_cols = w.striped_cols;
        const int n_blocks = striped_cols / 128;
        const size_t row_bytes = (size_t)n_blocks * 32;
        const float* nw_ptr = norm_w.fp32_ptr();

        for (int t = 0; t < T; ++t) {
            rms_norm_and_quantize(x_batch + (size_t)t * cols, nw_ptr, cols, striped_cols,
                                  scratch.batch_x_norm + (size_t)t * cols,
                                  scratch.batch_x_quant + (size_t)t * striped_cols,
                                  scratch.batch_scale_x[t],
                                  scratch.batch_sum_x[t]);
        }

        const int rows = w.rows;
        const uint8_t* base = w.striped_packed.ptr;
        const int8_t* xq_base = scratch.batch_x_quant;

        float inv_scales_t[ScratchBuffer::MAX_BATCH_TILE];
        for (int t = 0; t < T; ++t) inv_scales_t[t] = w.inv_scale / scratch.batch_scale_x[t];

#if BM_ISA_X86
        auto run_batched_T = [&](auto tag) {
            constexpr int CT = decltype(tag)::value;
            if constexpr (CT <= 4) {
                const int rows2 = rows & ~1;
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < rows2; r += 2) {
                    const uint8_t* pr0 = base + (size_t)r * row_bytes;
                    const uint8_t* pr1 = base + (size_t)(r + 1) * row_bytes;
                    __m256i acc0[CT], acc1[CT];
                    for (int t = 0; t < CT; ++t) {
                        acc0[t] = _mm256_setzero_si256();
                        acc1[t] = _mm256_setzero_si256();
                    }
                    for (int b = 0; b < n_blocks; ++b) {
                        __m256i u0, u1, u2, u3, v0, v1, v2, v3;
                        unpack128_striped_x86(pr0 + (size_t)b * 32, u0, u1, u2, u3);
                        unpack128_striped_x86(pr1 + (size_t)b * 32, v0, v1, v2, v3);
                        for (int t = 0; t < CT; ++t) {
                            const int8_t* xp = xq_base + (size_t)t * striped_cols + b * 128;
                            __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp));
                            __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
                            __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64));
                            __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96));
                            acc0[t] = dot128_u8s8_x86(acc0[t], u0, u1, u2, u3, x0, x1, x2, x3);
                            acc1[t] = dot128_u8s8_x86(acc1[t], v0, v1, v2, v3, x0, x1, x2, x3);
                        }
                    }
                    for (int t = 0; t < CT; ++t) {
                        out_batch[(size_t)t * rows + r]     = (float)(hsum_epi32(acc0[t]) - scratch.batch_sum_x[t]) * inv_scales_t[t];
                        out_batch[(size_t)t * rows + r + 1] = (float)(hsum_epi32(acc1[t]) - scratch.batch_sum_x[t]) * inv_scales_t[t];
                    }
                }
                for (int r = rows2; r < rows; ++r) {
                    const uint8_t* pr = base + (size_t)r * row_bytes;
                    __m256i acc[CT];
                    for (int t = 0; t < CT; ++t) acc[t] = _mm256_setzero_si256();
                    for (int b = 0; b < n_blocks; ++b) {
                        __m256i u0, u1, u2, u3;
                        unpack128_striped_x86(pr + (size_t)b * 32, u0, u1, u2, u3);
                        for (int t = 0; t < CT; ++t) {
                            const int8_t* xp = xq_base + (size_t)t * striped_cols + b * 128;
                            acc[t] = dot128_u8s8_x86(acc[t], u0, u1, u2, u3,
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(xp)),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32)),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64)),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96)));
                        }
                    }
                    for (int t = 0; t < CT; ++t) {
                        out_batch[(size_t)t * rows + r] = (float)(hsum_epi32(acc[t]) - scratch.batch_sum_x[t]) * inv_scales_t[t];
                    }
                }
            } else {
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < rows; ++r) {
                    const uint8_t* pr = base + (size_t)r * row_bytes;
                    __m256i acc[CT];
                    for (int t = 0; t < CT; ++t) acc[t] = _mm256_setzero_si256();
                    for (int b = 0; b < n_blocks; ++b) {
                        __m256i u0, u1, u2, u3;
                        unpack128_striped_x86(pr + (size_t)b * 32, u0, u1, u2, u3);
                        for (int t = 0; t < CT; ++t) {
                            const int8_t* xp = xq_base + (size_t)t * striped_cols + b * 128;
                            acc[t] = dot128_u8s8_x86(acc[t], u0, u1, u2, u3,
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(xp)),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32)),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64)),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96)));
                        }
                    }
                    for (int t = 0; t < CT; ++t) {
                        out_batch[(size_t)t * rows + r] = (float)(hsum_epi32(acc[t]) - scratch.batch_sum_x[t]) * inv_scales_t[t];
                    }
                }
            }
        };
        switch (T) {
            case 2: run_batched_T(std::integral_constant<int, 2>{}); break;
            case 3: run_batched_T(std::integral_constant<int, 3>{}); break;
            case 4: run_batched_T(std::integral_constant<int, 4>{}); break;
            case 5: run_batched_T(std::integral_constant<int, 5>{}); break;
            case 6: run_batched_T(std::integral_constant<int, 6>{}); break;
            case 7: run_batched_T(std::integral_constant<int, 7>{}); break;
            case 8: run_batched_T(std::integral_constant<int, 8>{}); break;
            default: break;
        }
#elif BM_ISA_NEON
        const uint8x16_t m3 = vdupq_n_u8(3);
        const int8x16_t one = vdupq_n_s8(1);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            const uint8_t* pr = base + (size_t)r * row_bytes;
            int32x4_t acc[ScratchBuffer::MAX_BATCH_TILE];
            for (int t = 0; t < T; ++t) acc[t] = vdupq_n_s32(0);

            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* pb = pr + (size_t)b * 32;
                uint8x16_t blo = vld1q_u8(pb);
                uint8x16_t bhi = vld1q_u8(pb + 16);
                int8x16_t wv[8] = {
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(blo, m3)), one),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bhi, m3)), one),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(blo, 2), m3)), one),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bhi, 2), m3)), one),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(blo, 4), m3)), one),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bhi, 4), m3)), one),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(blo, 6), m3)), one),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bhi, 6), m3)), one)
                };
                for (int t = 0; t < T; ++t) {
                    const int8_t* xp = xq_base + (size_t)t * striped_cols + b * 128;
                    for (int k = 0; k < 8; ++k) {
                        int8x16_t xv = vld1q_s8(xp + k * 16);
#ifdef __ARM_FEATURE_DOTPROD
                        acc[t] = vdotq_s32(acc[t], wv[k], xv);
#else
                        int16x8_t lo = vmull_s8(vget_low_s8(wv[k]), vget_low_s8(xv));
                        int16x8_t hi = vmull_high_s8(wv[k], xv);
                        acc[t] = vpadalq_s16(acc[t], lo);
                        acc[t] = vpadalq_s16(acc[t], hi);
#endif
                    }
                }
            }
            for (int t = 0; t < T; ++t) {
                out_batch[(size_t)t * rows + r] = (float)vaddvq_s32(acc[t]) * inv_scales_t[t];
            }
        }
#else
        for (int t = 0; t < T; ++t) {
            gemv_striped(xq_base + (size_t)t * striped_cols,
                         scratch.batch_sum_x[t], scratch.batch_scale_x[t],
                         w, out_batch + (size_t)t * rows);
        }
#endif

        if (lora && !lora->empty()) {
            apply_lora_delta_batched(scratch.batch_x_norm, T, *lora, lora_scale, out_batch);
        }
    }

    // -----------------------------------------------------------------------
    // Embedding lookup supporting FP32 (0), FP16 (4), and INT8-row (5)
    // -----------------------------------------------------------------------
    static inline float fp16_to_fp32_scalar(uint16_t h) {
#if BM_ISA_X86 && defined(__F16C__)
        return _cvtsh_ss(h);
#else
        uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t f;
        if (exp == 0) {
            if (mant == 0) {
                f = sign;
            } else {
                exp = 1;
                while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
                mant &= 0x03FFu;
                f = sign | ((exp + 112) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            f = sign | 0x7F800000u | (mant << 13);
        } else {
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
        float out;
        std::memcpy(&out, &f, sizeof(float));
        return out;
#endif
    }

    void embed_lookup(const Tensor& embed, int token, int d_model, float* out) {
        if (embed.is_fp32()) {
            const float* src = embed.fp32_ptr() + (size_t)token * d_model;
            std::memcpy(out, src, (size_t)d_model * sizeof(float));
        } else if (embed.is_fp16()) {
            const uint16_t* src = embed.fp16_mmap + (size_t)token * d_model;
            int i = 0;
#if BM_ISA_X86 && defined(__F16C__)
            for (; i <= d_model - 8; i += 8) {
                __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                _mm256_storeu_ps(out + i, _mm256_cvtph_ps(h));
            }
#elif BM_ISA_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            for (; i <= d_model - 4; i += 4) {
                float16x4_t h = vreinterpret_f16_u16(vld1_u16(src + i));
                vst1q_f32(out + i, vcvt_f32_f16(h));
            }
#endif
            for (; i < d_model; ++i) out[i] = fp16_to_fp32_scalar(src[i]);
        } else if (embed.is_int8_row()) {
            const size_t stride = sizeof(float) + (size_t)d_model;
            const uint8_t* row = embed.int8_mmap + (size_t)token * stride;
            float scale;
            std::memcpy(&scale, row, sizeof(float));
            const int8_t* q = reinterpret_cast<const int8_t*>(row + sizeof(float));
            int i = 0;
#if BM_ISA_X86
            __m256 vs = _mm256_set1_ps(scale);
            for (; i <= d_model - 8; i += 8) {
                __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
                __m256i q32 = _mm256_cvtepi8_epi32(q8);
                _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vs));
            }
#endif
            for (; i < d_model; ++i) out[i] = (float)q[i] * scale;
        }
    }

    // -----------------------------------------------------------------------
    // Vectorized Conv1D (ring-buffer) + SiLU + SSM step
    // Operates single-threaded on ~16 KB in L1d (no OpenMP fork/join penalty).
    // -----------------------------------------------------------------------
    void mamba_ssm_conv_step(const float* proj_out,
                             int d_inner, int n_heads, int head_dim, int d_conv,
                             const float* conv1d_w_T, const float* conv1d_b,
                             const float* dt_bias, const float* A_neg, const float* D,
                             float* conv_state, int& conv_pos, float* ssm_state,
                             float* y_out) {
        const float* ptr_z  = proj_out;
        const float* ptr_x  = proj_out + d_inner;
        const float* ptr_B  = proj_out + 2 * d_inner;
        const float* ptr_C  = proj_out + 2 * d_inner + n_heads;
        const float* ptr_dt = proj_out + 2 * d_inner + 2 * n_heads;

        const int n_slots = d_conv - 1;
        const int slot0 = conv_pos;
        const int slot1 = (conv_pos + 1) % n_slots;
        const int slot2 = (conv_pos + 2) % n_slots;

        float* cs0 = conv_state + (size_t)slot0 * d_inner;
        const float* cs1 = conv_state + (size_t)slot1 * d_inner;
        const float* cs2 = conv_state + (size_t)slot2 * d_inner;

        const float* cw0 = conv1d_w_T;
        const float* cw1 = conv1d_w_T + d_inner;
        const float* cw2 = conv1d_w_T + (size_t)2 * d_inner;
        const float* cw3 = conv1d_w_T + (size_t)3 * d_inner;

        for (int h = 0; h < n_heads; ++h) {
            const float dt_val = softplus(ptr_dt[h] + dt_bias[h]);
            const float decay  = expf(A_neg[h] * dt_val);
            const float B_dt   = ptr_B[h] * dt_val;
            const float C_val  = ptr_C[h];

            const int base = h * head_dim;
            int d = 0;

#if BM_ISA_X86
            if (d_conv == 4) {
                const __m256 v_decay = _mm256_set1_ps(decay);
                const __m256 v_B_dt  = _mm256_set1_ps(B_dt);
                const __m256 v_C     = _mm256_set1_ps(C_val);

                for (; d <= head_dim - 8; d += 8) {
                    const int idx = base + d;
                    __m256 vx = _mm256_loadu_ps(ptr_x + idx);
                    __m256 conv = _mm256_loadu_ps(conv1d_b + idx);
                    conv = _mm256_fmadd_ps(_mm256_loadu_ps(cs0 + idx), _mm256_loadu_ps(cw0 + idx), conv);
                    conv = _mm256_fmadd_ps(_mm256_loadu_ps(cs1 + idx), _mm256_loadu_ps(cw1 + idx), conv);
                    conv = _mm256_fmadd_ps(_mm256_loadu_ps(cs2 + idx), _mm256_loadu_ps(cw2 + idx), conv);
                    conv = _mm256_fmadd_ps(vx, _mm256_loadu_ps(cw3 + idx), conv);

                    _mm256_storeu_ps(cs0 + idx, vx);

                    __m256 x_act = fast_silu_avx2(conv);
                    __m256 h_st  = _mm256_loadu_ps(ssm_state + idx);
                    h_st = _mm256_fmadd_ps(h_st, v_decay, _mm256_mul_ps(x_act, v_B_dt));
                    _mm256_storeu_ps(ssm_state + idx, h_st);

                    __m256 v_D = _mm256_loadu_ps(D + idx);
                    __m256 y_pre = _mm256_fmadd_ps(h_st, v_C, _mm256_mul_ps(x_act, v_D));
                    __m256 z_gate = fast_silu_avx2(_mm256_loadu_ps(ptr_z + idx));
                    _mm256_storeu_ps(y_out + idx, _mm256_mul_ps(y_pre, z_gate));
                }
            }
#endif
            for (; d < head_dim; ++d) {
                const int idx = base + d;
                const float input_x = ptr_x[idx];
                float conv_res = conv1d_b[idx];
                for (int k = 0; k < n_slots; ++k) {
                    int sl = (conv_pos + k) % n_slots;
                    conv_res += conv_state[(size_t)sl * d_inner + idx] * conv1d_w_T[(size_t)k * d_inner + idx];
                }
                conv_res += input_x * conv1d_w_T[(size_t)n_slots * d_inner + idx];
                cs0[idx] = input_x;

                const float x_act = silu(conv_res);
                ssm_state[idx] = ssm_state[idx] * decay + x_act * B_dt;
                y_out[idx] = (ssm_state[idx] * C_val + x_act * D[idx]) * silu(ptr_z[idx]);
            }
        }

        conv_pos = (conv_pos + 1) % n_slots;
    }

    // -----------------------------------------------------------------------
    // Fast Softmax Rank + LogProb (zero allocations)
    // -----------------------------------------------------------------------
    void compute_softmax_rank_logprob(const float* logits, int vocab_size,
                                      int target_token, int& out_rank, float& out_log_prob) {
        const float target_logit = logits[target_token];
        float max_l = logits[0];
        int rank = 0;
        int i = 0;

#if BM_ISA_X86
        __m256 vmax = _mm256_set1_ps(-1e30f);
        __m256 v_tgt = _mm256_set1_ps(target_logit);
        for (; i <= vocab_size - 8; i += 8) {
            __m256 v = _mm256_loadu_ps(logits + i);
            vmax = _mm256_max_ps(vmax, v);
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, v_tgt, _CMP_GT_OQ));
            if (mask) rank += popcount32((unsigned)mask);
        }
        max_l = hmax_ps(vmax);
        for (; i < vocab_size; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
            if (logits[i] > target_logit) ++rank;
        }

        __m256 v_max = _mm256_set1_ps(max_l);
        __m256 v_sum = _mm256_setzero_ps();
        i = 0;
        for (; i <= vocab_size - 8; i += 8) {
            __m256 e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(logits + i), v_max));
            v_sum = _mm256_add_ps(v_sum, e);
        }
        double sum_exp = (double)hsum_ps(v_sum);
        for (; i < vocab_size; ++i) sum_exp += (double)expf(logits[i] - max_l);
#else
        for (i = 0; i < vocab_size; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
            if (logits[i] > target_logit) ++rank;
        }
        double sum_exp = 0.0;
        for (i = 0; i < vocab_size; ++i) sum_exp += (double)expf(logits[i] - max_l);
#endif

        float target_prob = expf(target_logit - max_l) / (float)sum_exp;
        out_log_prob = logf(target_prob + 1e-10f);
        out_rank = rank;
    }

    // -----------------------------------------------------------------------
    // Backward-compatible public wrappers
    // -----------------------------------------------------------------------
    void rms_norm(const std::vector<float>& x, const Tensor& weight, std::vector<float>& out) {
        rms_norm_ptr(x.data(), weight.fp32_ptr(), (int)x.size(), out.data());
    }

    void bitlinear_forward(const std::vector<float>& x,
                           const Tensor& w,
                           const Tensor& norm_w,
                           std::vector<float>& out,
                           const LoraSlot* lora,
                           float lora_scale) {
        ScratchBuffer tmp;
        tmp.init(w.cols, w.cols, w.rows, 1);
        bitlinear_forward_ptr(x.data(), w, norm_w, out.data(), tmp, lora, lora_scale);
    }

    void bitlinear_forward_batched(const float* X,
                                   int T,
                                   const Tensor& w,
                                   const Tensor& norm_w,
                                   float* OUT,
                                   const LoraSlot* lora,
                                   float lora_scale) {
        ScratchBuffer tmp;
        tmp.init(w.cols, w.cols, w.rows, 1);
        int pos = 0;
        while (pos < T) {
            int tile = std::min(ScratchBuffer::MAX_BATCH_TILE, T - pos);
            bitlinear_forward_batch(X + (size_t)pos * w.cols, tile, w, norm_w,
                                    OUT + (size_t)pos * w.rows, tmp, lora, lora_scale);
            pos += tile;
        }
    }

} // namespace bitmamba
