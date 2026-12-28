#include "bitmamba/lora.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <omp.h>

#if defined(__AVX2__)
  #define BM_LORA_X86 1
  #include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define BM_LORA_NEON 1
  #include <arm_neon.h>
#endif

namespace bitmamba {

    static constexpr uint32_t MAGIC_LOR2  = 0x4C4F5232; // "LOR2" little-endian
    static constexpr uint32_t LORA_VERSION = 1;

    // ---------------------------------------------------------------------------
    // load_lora_bin
    // Reads the binary format produced by scripts/export_lora_bin.py.
    // ---------------------------------------------------------------------------
    void load_lora_bin(const std::string& path, LoraAdapter& adapter) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) {
            std::cerr << "Error: cannot open LoRA file: " << path << "\n";
            std::exit(1);
        }

        uint32_t magic = 0, version = 0, rank_u = 0, n_layers_u = 0, n_targets_u = 0;
        float alpha = 0.0f;
        f.read((char*)&magic,       sizeof(uint32_t));
        f.read((char*)&version,     sizeof(uint32_t));
        f.read((char*)&rank_u,      sizeof(uint32_t));
        f.read((char*)&alpha,       sizeof(float));
        f.read((char*)&n_layers_u,  sizeof(uint32_t));
        f.read((char*)&n_targets_u, sizeof(uint32_t));

        if (magic != MAGIC_LOR2) {
            std::cerr << "Error: bad LoRA magic 0x" << std::hex << magic
                      << " (expected 0x" << MAGIC_LOR2 << ")\n";
            std::exit(1);
        }
        if (version != LORA_VERSION) {
            std::cerr << "Error: unsupported LoRA version " << version << "\n";
            std::exit(1);
        }
        if (n_targets_u != LORA_N_TARGETS) {
            std::cerr << "Error: LoRA file has n_targets=" << n_targets_u
                      << " but this build expects " << LORA_N_TARGETS << " (W_in, W_out)\n";
            std::exit(1);
        }

        adapter.rank     = (int)rank_u;
        adapter.alpha    = alpha;
        adapter.scale    = alpha / (float)rank_u;
        adapter.n_layers = (int)n_layers_u;
        adapter.slots.resize(adapter.n_layers);

        for (int li = 0; li < adapter.n_layers; ++li) {
            for (int t = 0; t < LORA_N_TARGETS; ++t) {
                uint32_t layer_idx = 0, target_idx = 0, out_features = 0, in_features = 0, rank_check = 0;
                f.read((char*)&layer_idx,    sizeof(uint32_t));
                f.read((char*)&target_idx,   sizeof(uint32_t));
                f.read((char*)&out_features, sizeof(uint32_t));
                f.read((char*)&in_features,  sizeof(uint32_t));
                f.read((char*)&rank_check,   sizeof(uint32_t));

                if ((int)layer_idx != li || (int)target_idx != t) {
                    std::cerr << "Error: LoRA slot ordering mismatch at layer "
                              << li << " target " << t << " (got layer=" << layer_idx
                              << " target=" << target_idx << ")\n";
                    std::exit(1);
                }
                if ((int)rank_check != adapter.rank) {
                    std::cerr << "Error: LoRA rank mismatch at slot " << li << "/" << t
                              << " (got " << rank_check << ", header says " << adapter.rank << ")\n";
                    std::exit(1);
                }

                LoraSlot& slot = adapter.slots[li][t];
                slot.rank         = adapter.rank;
                slot.in_features  = (int)in_features;
                slot.out_features = (int)out_features;
                slot.A.resize((size_t)slot.rank * slot.in_features);
                slot.B.resize((size_t)slot.out_features * slot.rank);
                f.read((char*)slot.A.data(), slot.A.size() * sizeof(float));
                f.read((char*)slot.B.data(), slot.B.size() * sizeof(float));
            }
        }

        if (!f.good()) {
            std::cerr << "Error: LoRA file truncated or read failure\n";
            std::exit(1);
        }
        f.close();

        std::cerr << "[LoRA] Loaded " << adapter.n_layers << " layers x "
                  << LORA_N_TARGETS << " targets, rank=" << adapter.rank
                  << ", alpha=" << adapter.alpha
                  << ", scale=" << adapter.scale << "\n";
    }

    static inline float lora_dot_fp32(const float* a, const float* b, int n) {
        int i = 0;
#if BM_LORA_X86
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i <= n - 16; i += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        for (; i <= n - 8; i += 8) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        }
        __m128 hi = _mm256_extractf128_ps(acc0, 1);
        __m128 lo = _mm256_castps256_ps128(acc0);
        __m128 s  = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        float sum = _mm_cvtss_f32(s);
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
#elif BM_LORA_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (; i <= n - 8; i += 8) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        }
        float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
#else
        float sum = 0.0f;
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
#endif
    }

    // ---------------------------------------------------------------------------
    // apply_lora_delta: out += scale * (B @ (A @ x_norm))
    // ---------------------------------------------------------------------------
    void apply_lora_delta(const float* x_norm,
                          const LoraSlot& slot,
                          float scale,
                          float* out) {
        const int rank         = slot.rank;
        const int in_features  = slot.in_features;
        const int out_features = slot.out_features;
        const float* Adata = slot.A.data();
        const float* Bdata = slot.B.data();

        float a_stack[256];
        std::vector<float> a_heap;
        float* a_proj = (rank <= 256) ? a_stack : (a_heap.resize((size_t)rank), a_heap.data());

        for (int r = 0; r < rank; ++r) {
            a_proj[r] = scale * lora_dot_fp32(Adata + (size_t)r * in_features, x_norm, in_features);
        }

#if BM_LORA_X86
        if (rank == 16) {
            const __m256 vu0 = _mm256_loadu_ps(a_proj);
            const __m256 vu1 = _mm256_loadu_ps(a_proj + 8);
            #pragma omp parallel for schedule(static) if(out_features >= 4096)
            for (int o = 0; o < out_features; ++o) {
                const float* row = Bdata + (size_t)o * 16;
                __m256 p = _mm256_mul_ps(_mm256_loadu_ps(row), vu0);
                p = _mm256_fmadd_ps(_mm256_loadu_ps(row + 8), vu1, p);
                __m128 hi = _mm256_extractf128_ps(p, 1);
                __m128 lo = _mm256_castps256_ps128(p);
                __m128 s  = _mm_add_ps(lo, hi);
                s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                out[o] += _mm_cvtss_f32(s);
            }
            return;
        }
#endif
        #pragma omp parallel for schedule(static) if(out_features >= 4096)
        for (int o = 0; o < out_features; ++o) {
            out[o] += lora_dot_fp32(Bdata + (size_t)o * rank, a_proj, rank);
        }
    }

    // ---------------------------------------------------------------------------
    // apply_lora_delta_batched: amortizes reading B across all T tokens
    // ---------------------------------------------------------------------------
    void apply_lora_delta_batched(const float* X_norm,
                                  int T,
                                  const LoraSlot& slot,
                                  float scale,
                                  float* OUT) {
        if (T <= 0) return;
        if (T == 1) {
            apply_lora_delta(X_norm, slot, scale, OUT);
            return;
        }

        const int rank         = slot.rank;
        const int in_features  = slot.in_features;
        const int out_features = slot.out_features;
        const float* Adata = slot.A.data();
        const float* Bdata = slot.B.data();

        std::vector<float> A_proj((size_t)T * rank);
        for (int t = 0; t < T; ++t) {
            const float* xn_t = X_norm + (size_t)t * in_features;
            float* ap_t = A_proj.data() + (size_t)t * rank;
            for (int r = 0; r < rank; ++r) {
                ap_t[r] = scale * lora_dot_fp32(Adata + (size_t)r * in_features, xn_t, in_features);
            }
        }

#if BM_LORA_X86
        if (rank == 16) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < out_features; ++o) {
                const float* b_row = Bdata + (size_t)o * 16;
                const __m256 vb0 = _mm256_loadu_ps(b_row);
                const __m256 vb1 = _mm256_loadu_ps(b_row + 8);
                for (int t = 0; t < T; ++t) {
                    const float* ap = A_proj.data() + (size_t)t * 16;
                    __m256 p = _mm256_mul_ps(vb0, _mm256_loadu_ps(ap));
                    p = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(ap + 8), p);
                    __m128 hi = _mm256_extractf128_ps(p, 1);
                    __m128 lo = _mm256_castps256_ps128(p);
                    __m128 s  = _mm_add_ps(lo, hi);
                    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    OUT[(size_t)t * out_features + o] += _mm_cvtss_f32(s);
                }
            }
            return;
        }
#endif
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < out_features; ++o) {
            const float* b_row = Bdata + (size_t)o * rank;
            for (int t = 0; t < T; ++t) {
                OUT[(size_t)t * out_features + o] += lora_dot_fp32(b_row, A_proj.data() + (size_t)t * rank, rank);
            }
        }
    }

} // namespace bitmamba
