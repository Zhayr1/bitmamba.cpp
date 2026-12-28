#pragma once
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
  #include <malloc.h>
#endif

namespace bitmamba {

    inline void* aligned_alloc_64(size_t bytes) {
        if (bytes == 0) return nullptr;
#ifdef _WIN32
        return _aligned_malloc(bytes, 64);
#else
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0) return nullptr;
        return p;
#endif
    }

    inline void aligned_free_64(void* p) {
        if (!p) return;
#ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

    // RAII 64-byte aligned byte buffer for SIMD-striped packed weights.
    struct AlignedBytes {
        uint8_t* ptr  = nullptr;
        size_t   size = 0;

        AlignedBytes() = default;
        ~AlignedBytes() { release(); }

        AlignedBytes(const AlignedBytes&) = delete;
        AlignedBytes& operator=(const AlignedBytes&) = delete;

        AlignedBytes(AlignedBytes&& o) noexcept : ptr(o.ptr), size(o.size) {
            o.ptr = nullptr;
            o.size = 0;
        }
        AlignedBytes& operator=(AlignedBytes&& o) noexcept {
            if (this != &o) {
                release();
                ptr = o.ptr;
                size = o.size;
                o.ptr = nullptr;
                o.size = 0;
            }
            return *this;
        }

        void allocate(size_t n) {
            release();
            if (n > 0) {
                ptr = static_cast<uint8_t*>(aligned_alloc_64(n));
                size = n;
            }
        }

        void release() {
            if (ptr) {
                aligned_free_64(ptr);
                ptr = nullptr;
            }
            size = 0;
        }
    };

    // Tensor storage supporting:
    //   type 0: FP32 (owned std::vector<float> or zero-copy mmap view)
    //   type 2: BitNet 1.58-bit 2-bit packed (SIMD-striped 128-weight blocks)
    //   type 4: FP16 (zero-copy mmap view for compact embeddings)
    //   type 5: INT8 per-row quantized (zero-copy mmap view: [float scale | int8_t[cols]])
    struct Tensor {
        std::vector<float>   data;
        std::vector<uint8_t> packed_data;
        AlignedBytes         striped_packed;

        const float*    fp32_mmap = nullptr;
        const uint16_t* fp16_mmap = nullptr;
        const uint8_t*  int8_mmap = nullptr;

        int   rows         = 0;
        int   cols         = 0;
        int   striped_cols = 0;
        int   tensor_type  = 0;
        bool  is_bitnet    = false;
        float scale        = 1.0f;
        float inv_scale    = 1.0f;

        const float* fp32_ptr() const {
            return fp32_mmap ? fp32_mmap : data.data();
        }
        bool is_fp32()     const { return tensor_type == 0; }
        bool is_fp16()     const { return tensor_type == 4; }
        bool is_int8_row() const { return tensor_type == 5; }
    };

} // namespace bitmamba
