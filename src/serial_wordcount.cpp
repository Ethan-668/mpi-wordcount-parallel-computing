#include "wordcount_common.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <input_file> <full_output_file> <top_output_file> [top_n]"
                  << std::endl;
        return 1;
    }

    const char* input_file = argv[1];
    const char* full_output_file = argv[2];
    const char* top_output_file = argv[3];
    int top_n = (argc >= 5) ? std::atoi(argv[4]) : 20;

    if (top_n <= 0) {
        std::cerr << "Error: top_n must be positive" << std::endl;
        return 1;
    }

    // --- Read file ---
    auto t_start = std::chrono::high_resolution_clock::now();

    std::ifstream ifs(input_file, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        std::cerr << "Error: cannot open " << input_file << std::endl;
        return 1;
    }
    size_t file_size = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);

    std::vector<char> buffer(file_size);
    ifs.read(buffer.data(), static_cast<std::streamsize>(file_size));
    ifs.close();

    auto t_read_done = std::chrono::high_resolution_clock::now();

    // --- Compute word frequencies ---
    std::unordered_map<std::string, long long> freq;
    freq.reserve(1 << 20); // pre-allocate buckets for performance
    count_words(buffer.data(), file_size, freq);

    long long total_words = 0;
    for (const auto& [word, count] : freq) {
        total_words += count;
    }
    long long unique_words = static_cast<long long>(freq.size());

    auto t_compute_done = std::chrono::high_resolution_clock::now();

    // --- Output results ---

    // Build sorted vector for full output (alphabetical)
    std::vector<std::pair<std::string, long long>> sorted_freq(freq.begin(), freq.end());
    std::sort(sorted_freq.begin(), sorted_freq.end());

    // Write full output
    {
        std::ofstream ofs(full_output_file);
        if (!ofs.is_open()) {
            std::cerr << "Error: cannot write " << full_output_file << std::endl;
            return 1;
        }
        for (const auto& [word, count] : sorted_freq) {
            ofs << word << '\t' << count << '\n';
        }
    }

    // Build top-N (sort by count desc, then word asc)
    std::sort(sorted_freq.begin(), sorted_freq.end(),
              [](const std::pair<std::string, long long>& a,
                 const std::pair<std::string, long long>& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });

    // Write top output
    {
        std::ofstream ofs(top_output_file);
        if (!ofs.is_open()) {
            std::cerr << "Error: cannot write " << top_output_file << std::endl;
            return 1;
        }
        int n = std::min(top_n, static_cast<int>(sorted_freq.size()));
        for (int i = 0; i < n; ++i) {
            ofs << (i + 1) << '\t' << sorted_freq[i].first
                << '\t' << sorted_freq[i].second << '\n';
        }
    }

    auto t_output_done = std::chrono::high_resolution_clock::now();

    // --- Timing ---
    double read_time = std::chrono::duration<double>(t_read_done - t_start).count();
    double compute_time = std::chrono::duration<double>(t_compute_done - t_read_done).count();
    double output_time = std::chrono::duration<double>(t_output_done - t_compute_done).count();
    double core_time = read_time + compute_time;
    double total_time = read_time + compute_time + output_time;

    // --- Summary ---
    std::cout << "Serial WordCount finished" << std::endl;
    std::cout << "Input file: " << input_file << std::endl;
    std::cout << "File size bytes: " << file_size << std::endl;
    std::cout << "Total words: " << total_words << std::endl;
    std::cout << "Unique words: " << unique_words << std::endl;
    std::cout << "Read time: " << read_time << " s" << std::endl;
    std::cout << "Compute time: " << compute_time << " s" << std::endl;
    std::cout << "Output time: " << output_time << " s" << std::endl;
    std::cout << "Core time: " << core_time << " s" << std::endl;
    std::cout << "Total time: " << total_time << " s" << std::endl;
    std::cout << "Full output: " << full_output_file << std::endl;
    std::cout << "Top output: " << top_output_file << std::endl;

    // Machine-readable line for script parsing
    printf("SERIAL_RESULT file_size_bytes=%zu total_words=%lld unique_words=%lld "
           "read_time=%.9f compute_time=%.9f output_time=%.9f core_time=%.9f total_time=%.9f\n",
           file_size, total_words, unique_words,
           read_time, compute_time, output_time, core_time, total_time);

    return 0;
}
