#include "wordcount_common.h"
#include <omp.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <filesystem>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <climits>
#include <cstring>

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <input_file> <full_output_file> <top_output_file> <num_threads> [top_n]"
                  << std::endl;
        return 1;
    }

    const char* input_file = argv[1];
    const char* full_output_file = argv[2];
    const char* top_output_file = argv[3];
    int num_threads = std::atoi(argv[4]);
    int top_n = (argc >= 6) ? std::atoi(argv[5]) : 20;

    if (num_threads < 1) num_threads = 1;
    omp_set_num_threads(num_threads);

    // Get file size
    std::error_code ec;
    size_t file_size = std::filesystem::file_size(input_file, ec);
    if (ec) {
        std::cerr << "Error: cannot stat " << input_file << std::endl;
        return 1;
    }

    // ========== READ PHASE ==========
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<char> buffer(file_size);
    {
        std::ifstream ifs(input_file, std::ios::binary);
        ifs.read(buffer.data(), file_size);
    }

    auto t1 = std::chrono::high_resolution_clock::now();

    // ========== COMPUTE PHASE (parallel) ==========
    // Compute partition boundaries for each thread
    std::vector<size_t> starts(num_threads), ends(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        size_t raw_start = file_size * t / num_threads;
        size_t raw_end = file_size * (t + 1) / num_threads;

        // Adjust start: find next separator boundary (non-alnum after alnum)
        if (t == 0) {
            starts[t] = 0;
        } else {
            // Move to next position after a non-alnum character
            // to ensure we don't split a word
            size_t pos = raw_start;
            // If we're in the middle of a word, skip to end of word
            while (pos < file_size && std::isalnum(static_cast<unsigned char>(buffer[pos]))) {
                ++pos;
            }
            starts[t] = pos;
        }

        if (t == num_threads - 1) {
            ends[t] = file_size;
        } else {
            size_t pos = raw_end;
            while (pos < file_size && std::isalnum(static_cast<unsigned char>(buffer[pos]))) {
                ++pos;
            }
            ends[t] = pos;
        }
    }

    // Thread-local maps
    std::vector<std::unordered_map<std::string, long long>> local_maps(num_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& my_map = local_maps[tid];
        my_map.reserve(1 << 16);

        size_t my_start = starts[tid];
        size_t my_end = ends[tid];
        size_t my_len = (my_start < my_end) ? (my_end - my_start) : 0;

        if (my_len > 0) {
            count_words(buffer.data() + my_start, my_len, my_map);
        }
    }

    auto t2 = std::chrono::high_resolution_clock::now();

    // Free buffer
    { std::vector<char>().swap(buffer); }

    // Collect per-thread stats before merge
    long long local_bytes_min = LLONG_MAX, local_bytes_max = 0;
    long long local_words_min = LLONG_MAX, local_words_max = 0;
    long long local_vocab_sum = 0;

    for (int t = 0; t < num_threads; ++t) {
        long long lb = static_cast<long long>(ends[t] - starts[t]);
        if (lb < local_bytes_min) local_bytes_min = lb;
        if (lb > local_bytes_max) local_bytes_max = lb;

        long long lw = 0;
        for (const auto& [w, c] : local_maps[t]) lw += c;
        if (lw < local_words_min) local_words_min = lw;
        if (lw > local_words_max) local_words_max = lw;

        local_vocab_sum += static_cast<long long>(local_maps[t].size());
    }

    // ========== MERGE PHASE ==========
    // Two-phase parallel merge:
    // Phase 1: Each thread partitions its local_map into num_threads buckets
    // Phase 2: Each thread merges all buckets assigned to it

    const int num_partitions = num_threads;
    std::hash<std::string> hasher;

    // Phase 1: partition (each thread works on its own local_map)
    // partitioned[src_thread][dest_partition] = vector of (word, count)
    std::vector<std::vector<std::vector<std::pair<std::string, long long>>>> partitioned(num_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        partitioned[tid].resize(num_partitions);
        for (auto& [word, count] : local_maps[tid]) {
            int owner = static_cast<int>(hasher(word) % static_cast<size_t>(num_partitions));
            partitioned[tid][owner].emplace_back(std::move(word), count);
        }
        local_maps[tid].clear();
    }
    { std::vector<std::unordered_map<std::string, long long>>().swap(local_maps); }

    // Phase 2: each thread merges its assigned partition from all source threads
    std::vector<std::unordered_map<std::string, long long>> partition_maps(num_partitions);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& my_map = partition_maps[tid];
        my_map.reserve(1 << 16);
        for (int src = 0; src < num_threads; ++src) {
            for (auto& [word, count] : partitioned[src][tid]) {
                my_map[word] += count;
            }
        }
    }
    { std::vector<std::vector<std::vector<std::pair<std::string, long long>>>>().swap(partitioned); }

    // Count totals
    long long total_words = 0;
    long long unique_words = 0;
    for (int p = 0; p < num_partitions; ++p) {
        for (const auto& [w, c] : partition_maps[p]) {
            total_words += c;
        }
        unique_words += static_cast<long long>(partition_maps[p].size());
    }

    auto t3 = std::chrono::high_resolution_clock::now();

    // ========== OUTPUT PHASE ==========
    // Collect all entries from partition maps
    std::vector<std::pair<std::string, long long>> sorted_freq;
    sorted_freq.reserve(unique_words);
    for (int p = 0; p < num_partitions; ++p) {
        for (auto& [word, count] : partition_maps[p]) {
            sorted_freq.emplace_back(std::move(word), count);
        }
    }
    { std::vector<std::unordered_map<std::string, long long>>().swap(partition_maps); }

    std::sort(sorted_freq.begin(), sorted_freq.end());

    // Write full output
    {
        std::ofstream ofs(full_output_file);
        for (const auto& [word, count] : sorted_freq) {
            ofs << word << '\t' << count << '\n';
        }
    }

    // Sort by count desc, word asc for top-N
    std::sort(sorted_freq.begin(), sorted_freq.end(),
              [](const auto& a, const auto& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });

    // Write top output
    {
        std::ofstream ofs(top_output_file);
        int n = std::min(top_n, static_cast<int>(sorted_freq.size()));
        for (int i = 0; i < n; ++i) {
            ofs << (i + 1) << '\t' << sorted_freq[i].first
                << '\t' << sorted_freq[i].second << '\n';
        }
    }

    auto t4 = std::chrono::high_resolution_clock::now();

    // ========== TIMING ==========
    double read_time = std::chrono::duration<double>(t1 - t0).count();
    double compute_time = std::chrono::duration<double>(t2 - t1).count();
    double merge_time = std::chrono::duration<double>(t3 - t2).count();
    double output_time = std::chrono::duration<double>(t4 - t3).count();
    double core_time = read_time + compute_time + merge_time;
    double total_time = read_time + compute_time + merge_time + output_time;

    // Summary
    std::cout << "OpenMP WordCount finished" << std::endl;
    std::cout << "Input file: " << input_file << std::endl;
    std::cout << "Threads: " << num_threads << std::endl;
    std::cout << "File size bytes: " << file_size << std::endl;
    std::cout << "Total words: " << total_words << std::endl;
    std::cout << "Unique words: " << unique_words << std::endl;
    std::cout << "Local bytes min/max: " << local_bytes_min << " / " << local_bytes_max << std::endl;
    std::cout << "Read time: " << read_time << " s" << std::endl;
    std::cout << "Compute time: " << compute_time << " s" << std::endl;
    std::cout << "Merge time: " << merge_time << " s" << std::endl;
    std::cout << "Output time: " << output_time << " s" << std::endl;
    std::cout << "Core time: " << core_time << " s" << std::endl;
    std::cout << "Total time: " << total_time << " s" << std::endl;
    std::cout << "Full output: " << full_output_file << std::endl;
    std::cout << "Top output: " << top_output_file << std::endl;

    // Machine-readable line
    printf("OPENMP_RESULT file_size_bytes=%zu num_threads=%d "
           "total_words=%lld unique_words=%lld "
           "local_bytes_min=%lld local_bytes_max=%lld "
           "local_words_min=%lld local_words_max=%lld "
           "local_vocab_avg=%lld "
           "read_time=%.9f compute_time=%.9f merge_time=%.9f "
           "output_time=%.9f core_time=%.9f total_time=%.9f\n",
           file_size, num_threads,
           total_words, unique_words,
           local_bytes_min, local_bytes_max,
           local_words_min, local_words_max,
           local_vocab_sum / num_threads,
           read_time, compute_time, merge_time,
           output_time, core_time, total_time);

    return 0;
}
