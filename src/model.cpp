#include "bitmamba/model.h"
#include "bitmamba/kernels.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>

#ifdef _WIN32
  #define NOMINMAX
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

namespace bitmamba {

    // -----------------------------------------------------------------------
    // Cross-platform MmapFile
    // -----------------------------------------------------------------------
    MmapFile::~MmapFile() { close(); }

    bool MmapFile::open(const std::string& path) {
        close();
#ifdef _WIN32
        HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz;
        if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0) { CloseHandle(hf); return false; }
        HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) { CloseHandle(hf); return false; }
        void* p = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!p) { CloseHandle(hm); CloseHandle(hf); return false; }
        hFile = hf;
        hMap  = hm;
        data  = static_cast<uint8_t*>(p);
        size  = static_cast<size_t>(fsz.QuadPart);
        return true;
#else
        int f = ::open(path.c_str(), O_RDONLY);
        if (f < 0) return false;
        struct stat st;
        if (fstat(f, &st) != 0 || st.st_size <= 0) { ::close(f); return false; }
        void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, f, 0);
        if (p == MAP_FAILED) { ::close(f); return false; }
        fd   = f;
        data = static_cast<uint8_t*>(p);
        size = (size_t)st.st_size;
        return true;
#endif
    }

    void MmapFile::close() {
#ifdef _WIN32
        if (data)  { UnmapViewOfFile(data); data = nullptr; }
        if (hMap)  { CloseHandle(static_cast<HANDLE>(hMap));  hMap  = nullptr; }
        if (hFile) { CloseHandle(static_cast<HANDLE>(hFile)); hFile = nullptr; }
        size = 0;
#else
        if (data && size > 0) { munmap(data, size); }
        if (fd >= 0) { ::close(fd); fd = -1; }
        data = nullptr;
        size = 0;
#endif
    }

    // -----------------------------------------------------------------------
    // Fast Logit-Threshold Sampling (avoids sorting 50k tail tokens)
    // -----------------------------------------------------------------------
    int BitMambaModel::sample_logits(float* logits, float temp,
                                     float min_p, float top_p, int top_k) {
        const int vocab_size = config.vocab_size;

        if (temp < 0.05f) {
            int best = 0;
            float max_l = logits[0];
            for (int i = 1; i < vocab_size; ++i) {
                if (logits[i] > max_l) { max_l = logits[i]; best = i; }
            }
            return best;
        }

        const float inv_temp = 1.0f / temp;
        float max_l = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
        }

        float cutoff = max_l - 15.0f * temp;
        if (min_p > 0.0f) {
            float min_p_cut = max_l + temp * logf(min_p);
            if (min_p_cut > cutoff) cutoff = min_p_cut;
        }

        sample_candidates_.clear();
        double sum_exp = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            if (logits[i] >= cutoff) {
                float p = expf((logits[i] - max_l) * inv_temp);
                sample_candidates_.push_back({i, p});
                sum_exp += p;
            }
        }
        if (sample_candidates_.empty()) return 0;

        const float inv_sum = (float)(1.0 / sum_exp);
        for (auto& c : sample_candidates_) c.val *= inv_sum;

        auto cmp_desc = [](const TokenProb& a, const TokenProb& b) { return a.val > b.val; };
        int n_probs = (int)sample_candidates_.size();
        if (top_k > 0 && top_k < n_probs && top_p >= 1.0f) {
            std::nth_element(sample_candidates_.begin(),
                             sample_candidates_.begin() + top_k,
                             sample_candidates_.end(), cmp_desc);
            n_probs = top_k;
            std::sort(sample_candidates_.begin(), sample_candidates_.begin() + n_probs, cmp_desc);
        } else {
            std::sort(sample_candidates_.begin(), sample_candidates_.end(), cmp_desc);
        }

        if (top_p < 1.0f) {
            double cs = 0.0;
            for (int i = 0; i < n_probs; ++i) {
                cs += sample_candidates_[i].val;
                if (cs >= top_p) { n_probs = i + 1; break; }
            }
        }
        if (top_k > 0 && top_k < n_probs) n_probs = top_k;

        double new_sum = 0.0;
        for (int i = 0; i < n_probs; ++i) new_sum += sample_candidates_[i].val;

        static thread_local std::mt19937 rng(
            (uint32_t)std::chrono::high_resolution_clock::now().time_since_epoch().count());
        std::uniform_real_distribution<double> dist(0.0, new_sum);
        double r = dist(rng);

        double cdf = 0.0;
        for (int i = 0; i < n_probs; ++i) {
            cdf += sample_candidates_[i].val;
            if (r < cdf) return sample_candidates_[i].id;
        }
        return sample_candidates_[n_probs - 1].id;
    }

    // -----------------------------------------------------------------------
    // BitMambaModel constructor
    // -----------------------------------------------------------------------
    BitMambaModel::BitMambaModel(const std::string& path,
                                 int repeat_start,
                                 int repeat_end,
                                 int repeat_count) {
        load_from_bin(path);
        current_x.resize(config.d_model);
        next_x.resize(config.d_model);

        int d_inner  = layers.empty() ? (config.d_model * 2) : layers[0].d_inner;
        int proj_dim = layers.empty() ? (2 * d_inner + 3 * config.n_heads) : layers[0].in_proj.rows;
        scratch.init(config.d_model, d_inner, proj_dim, config.vocab_size);
        sample_candidates_.reserve(1024);

        build_execution_path(repeat_start, repeat_end, repeat_count);
    }

    // -----------------------------------------------------------------------
    // build_execution_path (LLM Neuroanatomy / RYS)
    // -----------------------------------------------------------------------
    void BitMambaModel::build_execution_path(int repeat_start, int repeat_end,
                                             int repeat_count) {
        execution_path.clear();
        layer_states.clear();

        for (int i = 0; i < config.n_layers; ++i)
            execution_path.push_back(i);

        if (repeat_start >= 0 && repeat_end >= repeat_start
                && repeat_end < config.n_layers && repeat_count > 0) {
            auto insert_pos = execution_path.begin() + repeat_end + 1;
            for (int r = 0; r < repeat_count; ++r)
                for (int i = repeat_start; i <= repeat_end; ++i)
                    insert_pos = execution_path.insert(insert_pos, i) + 1;

            std::cerr << "[RYS] Execution path size: " << execution_path.size()
                      << " steps (layers " << repeat_start << "-"
                      << repeat_end << " x" << (repeat_count + 1) << ")\n";
        }

        layer_states.resize(execution_path.size());
        for (int i = 0; i < (int)execution_path.size(); ++i) {
            int li = execution_path[i];
            layer_states[i].init(layers[li].d_inner, layers[li].d_conv);
        }
    }

    // -----------------------------------------------------------------------
    // load_from_bin (mmap + demand-paged embed + parallel SIMD-striped repack)
    // -----------------------------------------------------------------------
    void BitMambaModel::load_from_bin(const std::string& path) {
        if (!mmap_file_.open(path)) {
            std::cerr << "Error: Cannot open/mmap file: " << path << "\n";
            exit(1);
        }

        const uint8_t* ptr = mmap_file_.data;
        const uint8_t* end = mmap_file_.data + mmap_file_.size;

        auto read_val = [&](auto& dst) {
            if (ptr + sizeof(dst) > end) {
                std::cerr << "Error: Unexpected EOF while reading model.\n";
                exit(1);
            }
            std::memcpy(&dst, ptr, sizeof(dst));
            ptr += sizeof(dst);
        };

        int magic;
        read_val(magic);
        if (magic != 0x42495432) {
            std::cerr << "Error: Wrong format (need Packed BitMamba-2 .bin)\n";
            exit(1);
        }
        read_val(config.vocab_size);
        read_val(config.d_model);
        read_val(config.n_layers);
        read_val(config.n_heads);

#ifndef _WIN32
        const size_t page_size = (size_t)sysconf(_SC_PAGESIZE);
        auto advise_random = [&](const uint8_t* start_ptr, size_t bytes) {
            size_t start_off = (size_t)(start_ptr - mmap_file_.data);
            size_t page_start = start_off & ~(page_size - 1);
            madvise(mmap_file_.data + page_start, (start_off - page_start) + bytes, MADV_RANDOM);
        };
#else
        auto advise_random = [&](const uint8_t*, size_t) {};
#endif

        auto read_tensor = [&](Tensor& t, bool is_embed) {
            int type;
            read_val(type);
            t.tensor_type = type;

            if (type == 2) {
                t.is_bitnet = true;
                read_val(t.rows);
                read_val(t.cols);
                read_val(t.scale);
                t.inv_scale = (t.scale != 0.0f) ? (1.0f / t.scale) : 1.0f;

                const size_t packed_cols = (size_t)((t.cols + 3) / 4);
                const size_t total_bytes = (size_t)t.rows * packed_cols;
                if (ptr + total_bytes > end) { std::cerr << "Error: Unexpected EOF (BitNet)\n"; exit(1); }

                t.striped_cols = ((t.cols + 127) / 128) * 128;
                const size_t row_striped_bytes = (size_t)(t.striped_cols / 128) * 32;
                t.striped_packed.allocate((size_t)t.rows * row_striped_bytes);

                const uint8_t* src_base = ptr;
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < t.rows; ++r) {
                    repack_row_to_striped(src_base + (size_t)r * packed_cols,
                                          t.cols,
                                          t.striped_packed.ptr + (size_t)r * row_striped_bytes);
                }
                ptr += total_bytes;
            } else if (type == 4) {
                t.is_bitnet = false;
                read_val(t.rows);
                read_val(t.cols);
                const size_t bytes = (size_t)t.rows * (size_t)t.cols * sizeof(uint16_t);
                if (ptr + bytes > end) { std::cerr << "Error: Unexpected EOF (FP16)\n"; exit(1); }
                t.fp16_mmap = reinterpret_cast<const uint16_t*>(ptr);
                if (is_embed) advise_random(ptr, bytes);
                ptr += bytes;
            } else if (type == 5) {
                t.is_bitnet = false;
                read_val(t.rows);
                read_val(t.cols);
                const size_t bytes = (size_t)t.rows * (sizeof(float) + (size_t)t.cols);
                if (ptr + bytes > end) { std::cerr << "Error: Unexpected EOF (INT8-row)\n"; exit(1); }
                t.int8_mmap = ptr;
                if (is_embed) advise_random(ptr, bytes);
                ptr += bytes;
            } else if (type == 0) {
                t.is_bitnet = false;
                int ndim;
                read_val(ndim);
                size_t total_size = 1;
                t.rows = 0; t.cols = 0;
                for (int i = 0; i < ndim; i++) {
                    int d;
                    read_val(d);
                    total_size *= (size_t)d;
                    if (i == 0) t.rows = d;
                    if (i == 1) t.cols = d;
                }
                const size_t bytes = total_size * sizeof(float);
                if (ptr + bytes > end) { std::cerr << "Error: Unexpected EOF (FP32)\n"; exit(1); }

                if (is_embed) {
                    t.fp32_mmap = reinterpret_cast<const float*>(ptr);
                    advise_random(ptr, bytes);
                } else {
                    t.data.resize(total_size);
                    std::memcpy(t.data.data(), ptr, bytes);
                }
                ptr += bytes;
            } else {
                std::cerr << "Error: Unsupported tensor type " << type << "\n";
                exit(1);
            }
        };

        read_tensor(embed, true);

#ifndef _WIN32
        const size_t after_embed_off = (size_t)(ptr - mmap_file_.data);
        size_t layers_page_start = (after_embed_off + page_size - 1) & ~(page_size - 1);
        if (layers_page_start < mmap_file_.size) {
            madvise(mmap_file_.data + layers_page_start,
                    mmap_file_.size - layers_page_start, MADV_SEQUENTIAL);
        }
#endif

        layers.resize(config.n_layers);
        for (int i = 0; i < config.n_layers; i++) {
            layers[i].init_cache(config.d_model, config.n_heads);
            read_tensor(layers[i].in_proj_norm,  false);
            read_tensor(layers[i].in_proj,       false);
            read_tensor(layers[i].conv1d_w,      false);
            read_tensor(layers[i].conv1d_b,      false);
            read_tensor(layers[i].dt_bias,       false);
            read_tensor(layers[i].A_log,         false);
            read_tensor(layers[i].D,             false);
            read_tensor(layers[i].out_proj_norm, false);
            read_tensor(layers[i].out_proj,      false);
            layers[i].prepare_weights();
        }
        read_tensor(norm_f,       false);
        read_tensor(lm_head_norm, false);
        read_tensor(lm_head,      false);

#ifndef _WIN32
        if (layers_page_start < mmap_file_.size) {
            madvise(mmap_file_.data + layers_page_start,
                    mmap_file_.size - layers_page_start, MADV_DONTNEED);
        }
#endif
    }

    // -----------------------------------------------------------------------
    // load_lora — load a .lora.bin file and validate shapes against this model
    // -----------------------------------------------------------------------
    void BitMambaModel::load_lora(const std::string& path) {
        load_lora_bin(path, lora);

        if (lora.n_layers != config.n_layers) {
            std::cerr << "Error: LoRA n_layers=" << lora.n_layers
                      << " does not match model n_layers=" << config.n_layers << "\n";
            std::exit(1);
        }
        for (int li = 0; li < config.n_layers; ++li) {
            const LoraSlot& sin  = lora.slots[li][LORA_TARGET_IN];
            const LoraSlot& sout = lora.slots[li][LORA_TARGET_OUT];
            if (sin.out_features != layers[li].in_proj.rows ||
                sin.in_features  != layers[li].in_proj.cols) {
                std::cerr << "Error: LoRA W_in shape mismatch at layer " << li << "\n";
                std::exit(1);
            }
            if (sout.out_features != layers[li].out_proj.rows ||
                sout.in_features  != layers[li].out_proj.cols) {
                std::cerr << "Error: LoRA W_out shape mismatch at layer " << li << "\n";
                std::exit(1);
            }
        }
        std::cerr << "[LoRA] Shape check passed for " << config.n_layers
                  << " layers (W_in + W_out)\n";
    }

    // -----------------------------------------------------------------------
    // Internal layer passes (honors RYS execution_path + optional LoRA)
    // -----------------------------------------------------------------------
    void BitMambaModel::run_layers_single(int token) {
        if (token < 0 || token >= config.vocab_size) token = 0;
        embed_lookup(embed, token, config.d_model, current_x.data());

        const int d_model = config.d_model;
        float* cur = current_x.data();
        float* nxt = next_x.data();

        for (int i = 0; i < (int)execution_path.size(); ++i) {
            int li = execution_path[i];
            const LoraSlot* lin  = lora.get(li, LORA_TARGET_IN);
            const LoraSlot* lout = lora.get(li, LORA_TARGET_OUT);
            layers[li].step_ptr(cur, nxt, layer_states[i], scratch, lin, lout, lora.scale);
            for (int j = 0; j < d_model; ++j) cur[j] += nxt[j];
        }
    }

    void BitMambaModel::run_layers_batch(const int32_t* tokens, int T) {
        const int d_model = config.d_model;
        float* cur = scratch.batch_cur_x;
        float* nxt = scratch.batch_next_x;

        for (int t = 0; t < T; ++t) {
            int tok = tokens[t];
            if (tok < 0 || tok >= config.vocab_size) tok = 0;
            embed_lookup(embed, tok, d_model, cur + (size_t)t * d_model);
        }

        const int total_elems = T * d_model;
        for (int i = 0; i < (int)execution_path.size(); ++i) {
            int li = execution_path[i];
            const LoraSlot* lin  = lora.get(li, LORA_TARGET_IN);
            const LoraSlot* lout = lora.get(li, LORA_TARGET_OUT);
            layers[li].step_batch(cur, T, nxt, layer_states[i], scratch, lin, lout, lora.scale);
            for (int j = 0; j < total_elems; ++j) cur[j] += nxt[j];
        }

        std::memcpy(current_x.data(), cur + (size_t)(T - 1) * d_model, (size_t)d_model * sizeof(float));
    }

    // -----------------------------------------------------------------------
    // Prefill APIs (skip lm_head & sampling completely)
    // -----------------------------------------------------------------------
    void BitMambaModel::prefill_step(int token) {
        run_layers_single(token);
    }

    void BitMambaModel::prefill_tokens(const int32_t* tokens, size_t count) {
        size_t pos = 0;
        while (pos < count) {
            int T = (int)std::min<size_t>(ScratchBuffer::MAX_BATCH_TILE, count - pos);
            if (T >= 2) {
                run_layers_batch(tokens + pos, T);
            } else {
                run_layers_single(tokens[pos]);
            }
            pos += (size_t)T;
        }
    }

    void BitMambaModel::prefill_sequence(const std::vector<int>& tokens) {
        if (tokens.empty()) return;
        prefill_tokens(tokens.data(), tokens.size());
    }

    // -----------------------------------------------------------------------
    // forward_step — single-token autoregressive decode (zero heap allocs)
    // -----------------------------------------------------------------------
    int BitMambaModel::forward_step(int token,
                                    const std::vector<int>& history,
                                    float penalty,
                                    float temp,
                                    float min_p,
                                    float top_p,
                                    int top_k) {
        run_layers_single(token);

        rms_norm_ptr(current_x.data(), norm_f.fp32_ptr(), config.d_model, scratch.final_feat);
        bitlinear_forward_ptr(scratch.final_feat, lm_head, lm_head_norm, scratch.logits, scratch);

        if (penalty != 1.0f && !history.empty()) {
            uint32_t stamp = ++scratch.current_stamp;
            if (stamp == 0) {
                std::memset(scratch.penalty_stamp, 0, (size_t)config.vocab_size * sizeof(uint32_t));
                stamp = ++scratch.current_stamp;
            }
            static constexpr int protected_tokens[4] = {50256, 198, 628, 13};
            for (int p : protected_tokens) {
                if (p < config.vocab_size) scratch.penalty_stamp[p] = stamp;
            }
            for (int past_token : history) {
                if (past_token >= 0 && past_token < config.vocab_size &&
                    scratch.penalty_stamp[past_token] != stamp) {
                    scratch.penalty_stamp[past_token] = stamp;
                    if (scratch.logits[past_token] > 0.0f) scratch.logits[past_token] /= penalty;
                    else scratch.logits[past_token] *= penalty;
                }
            }
        }

        return sample_logits(scratch.logits, temp, min_p, top_p, top_k);
    }

    // -----------------------------------------------------------------------
    // compute_log_prob — single-token rank + log-probability
    // -----------------------------------------------------------------------
    std::pair<int, float> BitMambaModel::compute_log_prob(int input_token,
                                                          int target_token) {
        run_layers_single(input_token);

        rms_norm_ptr(current_x.data(), norm_f.fp32_ptr(), config.d_model, scratch.final_feat);
        bitlinear_forward_ptr(scratch.final_feat, lm_head, lm_head_norm, scratch.logits, scratch);

        int rank = 0;
        float log_prob = 0.0f;
        compute_softmax_rank_logprob(scratch.logits, config.vocab_size, target_token, rank, log_prob);
        return {rank, log_prob};
    }

    // -----------------------------------------------------------------------
    // compute_sequence_log_prob — batched tiled evaluation for PPL / logprob
    // -----------------------------------------------------------------------
    double BitMambaModel::compute_sequence_log_prob(const int32_t* tokens, size_t count,
                                                    int window_size,
                                                    bool show_progress) {
        if (count < 2) return 0.0;
        const size_t total_steps = count - 1;
        const int d_model = config.d_model;
        const int vocab   = config.vocab_size;

        double total_lp = 0.0;
        size_t pos = 0;
        size_t next_progress = 100;

        while (pos < total_steps) {
            if (window_size > 0 && pos > 0 && (pos % (size_t)window_size) == 0) {
                reset_states();
            }

            size_t max_tile = std::min<size_t>(ScratchBuffer::MAX_BATCH_TILE, total_steps - pos);
            if (window_size > 0) {
                size_t dist_to_reset = (size_t)window_size - (pos % (size_t)window_size);
                max_tile = std::min(max_tile, dist_to_reset);
            }
            int T = (int)max_tile;

            if (T == 1) {
                auto [rank, lp] = compute_log_prob(tokens[pos], tokens[pos + 1]);
                (void)rank;
                total_lp += (double)lp;
            } else {
                run_layers_batch(tokens + pos, T);

                const float* nf = norm_f.fp32_ptr();
                for (int t = 0; t < T; ++t) {
                    rms_norm_ptr(scratch.batch_cur_x + (size_t)t * d_model,
                                 nf, d_model,
                                 scratch.batch_next_x + (size_t)t * d_model);
                }

                bitlinear_forward_batch(scratch.batch_next_x, T, lm_head, lm_head_norm,
                                        scratch.batch_logits, scratch);

                for (int t = 0; t < T; ++t) {
                    int rank = 0;
                    float lp = 0.0f;
                    compute_softmax_rank_logprob(scratch.batch_logits + (size_t)t * vocab,
                                                 vocab, tokens[pos + t + 1], rank, lp);
                    (void)rank;
                    total_lp += (double)lp;
                }
            }

            pos += (size_t)T;
            if (show_progress && pos >= next_progress) {
                std::cerr << "[INFO] Processed " << pos << "/" << total_steps
                          << " tokens. Current PPL: " << exp(-total_lp / (double)pos) << "\r";
                while (next_progress <= pos) next_progress += 100;
            }
        }

        return total_lp;
    }

    void BitMambaModel::reset_states() {
        for (auto& s : layer_states) {
            s.reset();
        }
    }

} // namespace bitmamba
