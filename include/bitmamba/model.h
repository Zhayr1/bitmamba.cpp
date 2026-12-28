#pragma once
#include <string>
#include <vector>
#include <utility>
#include <cstdint>
#include "bitmamba/config.h"
#include "bitmamba/tensor.h"
#include "bitmamba/block.h"
#include "bitmamba/kernels.h"
#include "bitmamba/lora.h"

namespace bitmamba {

    struct TokenProb { int id; float val; };

    // Cross-platform RAII read-only memory-mapped file (POSIX mmap / Windows MapViewOfFile)
    struct MmapFile {
        uint8_t* data = nullptr;
        size_t   size = 0;
#ifdef _WIN32
        void* hFile = nullptr;
        void* hMap  = nullptr;
#else
        int   fd    = -1;
#endif

        MmapFile() = default;
        ~MmapFile();

        MmapFile(const MmapFile&) = delete;
        MmapFile& operator=(const MmapFile&) = delete;

        bool open(const std::string& path);
        void close();
    };

    class BitMambaModel {
    public:
        Config config;
        Tensor embed, norm_f, lm_head_norm, lm_head;

        // Physical layers
        std::vector<BitMambaBlock> layers;

        // --- LLM Neuroanatomy / RYS ---
        std::vector<int>        execution_path;
        std::vector<MambaState> layer_states;

        // Working buffers (reused across all steps, zero per-token allocs)
        std::vector<float> current_x, next_x;
        ScratchBuffer scratch;

        // Optional LoRA adapter (populated by load_lora())
        LoraAdapter lora;

        BitMambaModel(const std::string& path,
                      int repeat_start = -1,
                      int repeat_end   = -1,
                      int repeat_count =  1);

        void load_from_bin(const std::string& path);
        void load_lora(const std::string& path);

        int forward_step(int token,
                         const std::vector<int>& history,
                         float penalty,
                         float temp,
                         float min_p,
                         float top_p,
                         int top_k);

        // Single-token prefill (skips lm_head & sampling)
        void prefill_step(int token);

        // Batched prefill (tiled 8-token GEMM, honors RYS & LoRA)
        void prefill_sequence(const std::vector<int>& tokens);
        void prefill_tokens(const int32_t* tokens, size_t count);

        // Single-token rank (0-indexed) and log-probability of target_token
        std::pair<int, float> compute_log_prob(int input_token, int target_token);

        // Batched tiled perplexity / logprob evaluation (honors RYS & LoRA)
        double compute_sequence_log_prob(const int32_t* tokens, size_t count,
                                         int window_size = 0,
                                         bool show_progress = false);

        void reset_states();

    private:
        MmapFile mmap_file_;
        std::vector<TokenProb> sample_candidates_;

        void build_execution_path(int repeat_start, int repeat_end, int repeat_count);
        void run_layers_single(int token);
        void run_layers_batch(const int32_t* tokens, int T);
        int  sample_logits(float* logits, float temp, float min_p, float top_p, int top_k);
    };

} // namespace bitmamba
