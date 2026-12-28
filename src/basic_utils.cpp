#include "bitmamba/utils.h"
#include <fstream>
#include <sstream>

#ifdef _WIN32
  #define NOMINMAX
  #include <windows.h>
  #include <psapi.h>
#elif defined(__APPLE__)
  #include <mach/mach.h>
  #include <sys/resource.h>
#else
  #include <sys/resource.h>
#endif

namespace bitmamba {

    double get_memory_usage_mb() {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS pmc;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            return (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
        }
        return 0.0;
#elif defined(__APPLE__)
        mach_task_basic_info info;
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                      reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
            return (double)info.resident_size / (1024.0 * 1024.0);
        }
        return 0.0;
#else
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line)) {
            if (line.substr(0, 6) == "VmRSS:") {
                std::istringstream iss(line.substr(6));
                long kb;
                iss >> kb;
                return kb / 1024.0;
            }
        }
        return 0.0;
#endif
    }

    double get_peak_memory_mb() {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS pmc;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
        }
        return get_memory_usage_mb();
#elif defined(__APPLE__)
        struct rusage ru;
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
            return (double)ru.ru_maxrss / (1024.0 * 1024.0); // macOS ru_maxrss is in bytes
        }
        return get_memory_usage_mb();
#else
        struct rusage ru;
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
            return (double)ru.ru_maxrss / 1024.0; // Linux ru_maxrss is in KB
        }
        return get_memory_usage_mb();
#endif
    }

    InferenceStats::InferenceStats() : total_tokens(0), total_time_ms(0), peak_memory_mb(0), initial_memory_mb(0) {}

    double InferenceStats::tokens_per_second() const {
        if (total_time_ms <= 0) return 0;
        return (total_tokens * 1000.0) / total_time_ms;
    }

    void InferenceStats::print_summary() const {
        std::cerr << "\n=== INFERENCE STATISTICS ===" << std::endl;
        std::cerr << std::fixed << std::setprecision(2);
        std::cerr << "Generated tokens: " << total_tokens << std::endl;
        std::cerr << "Total time: " << total_time_ms << " ms" << std::endl;
        std::cerr << "Speed: " << tokens_per_second() << " tokens/sec" << std::endl;
        std::cerr << "Initial RAM: " << initial_memory_mb << " MB" << std::endl;
        std::cerr << "Peak RAM: " << peak_memory_mb << " MB" << std::endl;
        std::cerr << "RAM used (inference): " << (peak_memory_mb - initial_memory_mb) << " MB" << std::endl;
        std::cerr << "===================================" << std::endl;
    }

}
