#include "wordcount_common.h"
#include <mpi.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <filesystem>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <climits>
#include <cassert>
#include <sstream>

// Find the first '\n' at or after offset, return position after it.
// If no '\n' before EOF, return file_size.
static int64_t find_line_start_after(const char* filepath, int64_t offset, int64_t file_size) {
    if (offset >= file_size) return file_size;

    std::ifstream ifs(filepath, std::ios::binary);
    ifs.seekg(offset);

    char ch;
    int64_t pos = offset;
    while (ifs.get(ch)) {
        ++pos;
        if (ch == '\n') {
            return pos;
        }
    }
    return file_size;
}

// Serialize local freq map to "word\tcount\n" format
static std::string serialize_freq(const std::unordered_map<std::string, long long>& freq) {
    std::string result;
    // Reserve approximate space
    result.reserve(freq.size() * 16);
    for (const auto& [word, count] : freq) {
        result += word;
        result += '\t';
        result += std::to_string(count);
        result += '\n';
    }
    return result;
}

// Deserialize and merge into global freq map
static void deserialize_and_merge(const char* data, size_t length,
                                  std::unordered_map<std::string, long long>& global_freq) {
    size_t i = 0;
    while (i < length) {
        // Find tab
        size_t tab_pos = i;
        while (tab_pos < length && data[tab_pos] != '\t') ++tab_pos;
        if (tab_pos >= length) break;

        std::string word(data + i, tab_pos - i);

        // Find newline
        size_t nl_pos = tab_pos + 1;
        while (nl_pos < length && data[nl_pos] != '\n') ++nl_pos;

        long long count = std::stoll(std::string(data + tab_pos + 1, nl_pos - tab_pos - 1));
        global_freq[word] += count;

        i = nl_pos + 1;
    }
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc < 4) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0]
                      << " <input_file> <full_output_file> <top_output_file> [top_n]"
                      << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    const char* input_file = argv[1];
    const char* full_output_file = argv[2];
    const char* top_output_file = argv[3];
    int top_n = (argc >= 5) ? std::atoi(argv[4]) : 20;

    // Get file size (rank 0 then broadcast)
    int64_t file_size = 0;
    if (rank == 0) {
        std::error_code ec;
        file_size = static_cast<int64_t>(std::filesystem::file_size(input_file, ec));
        if (ec) {
            std::cerr << "Error: cannot stat " << input_file << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    MPI_Bcast(&file_size, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);

    // Compute raw partition boundaries
    int64_t raw_start = file_size * rank / nprocs;
    int64_t raw_end = file_size * (rank + 1) / nprocs;

    // Adjust to line boundaries
    int64_t adjusted_start;
    int64_t adjusted_end;

    if (rank == 0) {
        adjusted_start = 0;
    } else {
        adjusted_start = find_line_start_after(input_file, raw_start, file_size);
    }

    if (rank == nprocs - 1) {
        adjusted_end = file_size;
    } else {
        adjusted_end = find_line_start_after(input_file, raw_end, file_size);
    }

    int64_t local_bytes = 0;
    long long local_words = 0;
    long long local_vocab_size = 0;

    // ========== READ PHASE ==========
    MPI_Barrier(MPI_COMM_WORLD);
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<char> buffer;
    if (adjusted_start < adjusted_end) {
        local_bytes = adjusted_end - adjusted_start;
        buffer.resize(static_cast<size_t>(local_bytes));

        std::ifstream ifs(input_file, std::ios::binary);
        ifs.seekg(adjusted_start);
        ifs.read(buffer.data(), local_bytes);
        ifs.close();
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto t1 = std::chrono::high_resolution_clock::now();

    // ========== COMPUTE PHASE ==========
    std::unordered_map<std::string, long long> local_freq;
    if (!buffer.empty()) {
        local_freq.reserve(1 << 16);
        count_words(buffer.data(), buffer.size(), local_freq);

        for (const auto& [word, count] : local_freq) {
            local_words += count;
        }
        local_vocab_size = static_cast<long long>(local_freq.size());
    }
    // Free read buffer
    { std::vector<char>().swap(buffer); }

    MPI_Barrier(MPI_COMM_WORLD);
    auto t2 = std::chrono::high_resolution_clock::now();

    // ========== SERIALIZE PHASE ==========
    std::string serialized = serialize_freq(local_freq);
    // Free local_freq after serialization
    { std::unordered_map<std::string, long long>().swap(local_freq); }

    assert(serialized.size() < static_cast<size_t>(INT_MAX) &&
           "Serialized data exceeds INT_MAX");

    auto t3 = std::chrono::high_resolution_clock::now();

    // ========== GATHER PHASE ==========
    int local_ser_size = static_cast<int>(serialized.size());

    // Gather sizes to rank 0
    std::vector<int> recvcounts;
    if (rank == 0) recvcounts.resize(nprocs);
    MPI_Gather(&local_ser_size, 1, MPI_INT,
               recvcounts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Compute displacements and total size
    std::vector<int> displs;
    int64_t gather_bytes_total = 0;
    std::vector<char> recv_buffer;
    if (rank == 0) {
        displs.resize(nprocs);
        displs[0] = 0;
        for (int i = 1; i < nprocs; ++i) {
            displs[i] = displs[i - 1] + recvcounts[i - 1];
        }
        for (int i = 0; i < nprocs; ++i) {
            gather_bytes_total += recvcounts[i];
        }
        recv_buffer.resize(static_cast<size_t>(gather_bytes_total));
    }

    MPI_Gatherv(serialized.data(), local_ser_size, MPI_CHAR,
                recv_buffer.data(), recvcounts.data(), displs.data(), MPI_CHAR,
                0, MPI_COMM_WORLD);

    // Free serialized after gather
    { std::string().swap(serialized); }

    auto t4 = std::chrono::high_resolution_clock::now();

    // ========== MERGE & OUTPUT (rank 0 only) ==========
    double merge_time_val = 0.0;
    double output_time_val = 0.0;
    long long global_total_words = 0;
    long long global_unique_words = 0;

    if (rank == 0) {
        // Merge phase
        auto t_merge_start = std::chrono::high_resolution_clock::now();

        std::unordered_map<std::string, long long> global_freq;
        global_freq.reserve(1 << 18);

        for (int i = 0; i < nprocs; ++i) {
            const char* chunk = recv_buffer.data() + displs[i];
            size_t chunk_len = static_cast<size_t>(recvcounts[i]);
            deserialize_and_merge(chunk, chunk_len, global_freq);
        }
        // Free recv buffer
        { std::vector<char>().swap(recv_buffer); }

        for (const auto& [word, count] : global_freq) {
            global_total_words += count;
        }
        global_unique_words = static_cast<long long>(global_freq.size());

        auto t_merge_end = std::chrono::high_resolution_clock::now();
        merge_time_val = std::chrono::duration<double>(t_merge_end - t_merge_start).count();

        // Output phase
        auto t_output_start = std::chrono::high_resolution_clock::now();

        // Build sorted vector (alphabetical for full output)
        std::vector<std::pair<std::string, long long>> sorted_freq(
            global_freq.begin(), global_freq.end());
        std::sort(sorted_freq.begin(), sorted_freq.end());

        // Write full output
        {
            std::ofstream ofs(full_output_file);
            for (const auto& [word, count] : sorted_freq) {
                ofs << word << '\t' << count << '\n';
            }
        }

        // Sort by count desc, then word asc for top-N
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

        auto t_output_end = std::chrono::high_resolution_clock::now();
        output_time_val = std::chrono::duration<double>(t_output_end - t_output_start).count();
    }

    auto t5 = std::chrono::high_resolution_clock::now();

    // ========== TIMING SUMMARY ==========
    double read_time_local = std::chrono::duration<double>(t1 - t0).count();
    double compute_time_local = std::chrono::duration<double>(t2 - t1).count();
    double serialize_time_local = std::chrono::duration<double>(t3 - t2).count();
    double gather_time_local = std::chrono::duration<double>(t4 - t3).count();
    double total_time_local = std::chrono::duration<double>(t5 - t0).count();

    double read_time_max, compute_time_max, serialize_time_max, gather_time_max, total_time_max;
    MPI_Reduce(&read_time_local, &read_time_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&compute_time_local, &compute_time_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&serialize_time_local, &serialize_time_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&gather_time_local, &gather_time_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_time_local, &total_time_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Gather local stats for summary
    long long local_stats[3] = {local_bytes, local_words, local_vocab_size};
    std::vector<long long> all_stats;
    if (rank == 0) all_stats.resize(nprocs * 3);
    MPI_Gather(local_stats, 3, MPI_LONG_LONG,
               all_stats.data(), 3, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int64_t bytes_min = INT64_MAX, bytes_max = 0;
        long long words_min = LLONG_MAX, words_max = 0;
        long long vocab_sum = 0;

        for (int i = 0; i < nprocs; ++i) {
            int64_t lb = all_stats[i * 3];
            long long lw = all_stats[i * 3 + 1];
            long long lv = all_stats[i * 3 + 2];
            if (lb < bytes_min) bytes_min = lb;
            if (lb > bytes_max) bytes_max = lb;
            if (lw < words_min) words_min = lw;
            if (lw > words_max) words_max = lw;
            vocab_sum += lv;
        }

        double core_time = read_time_max + compute_time_max + serialize_time_max
                         + gather_time_max + merge_time_val;

        std::cout << "MPI WordCount finished" << std::endl;
        std::cout << "Input file: " << input_file << std::endl;
        std::cout << "Processes: " << nprocs << std::endl;
        std::cout << "File size bytes: " << file_size << std::endl;
        std::cout << "Global total words: " << global_total_words << std::endl;
        std::cout << "Global unique words: " << global_unique_words << std::endl;
        std::cout << "Local bytes min/max: " << bytes_min << " / " << bytes_max << std::endl;
        std::cout << "Local words min/max: " << words_min << " / " << words_max << std::endl;
        std::cout << "Local vocab avg: " << vocab_sum / nprocs << std::endl;
        std::cout << "Gather bytes: " << gather_bytes_total << std::endl;
        std::cout << "Read time: " << read_time_max << " s" << std::endl;
        std::cout << "Compute time: " << compute_time_max << " s" << std::endl;
        std::cout << "Serialize time: " << serialize_time_max << " s" << std::endl;
        std::cout << "Gather time: " << gather_time_max << " s" << std::endl;
        std::cout << "Merge time: " << merge_time_val << " s" << std::endl;
        std::cout << "Output time: " << output_time_val << " s" << std::endl;
        std::cout << "Core time: " << core_time << " s" << std::endl;
        std::cout << "Total time: " << total_time_max << " s" << std::endl;
        std::cout << "Full output: " << full_output_file << std::endl;
        std::cout << "Top output: " << top_output_file << std::endl;

        // Machine-readable line for script parsing
        printf("MPI_RESULT file_size_bytes=%ld num_processes=%d "
               "total_words=%lld unique_words=%lld "
               "local_bytes_min=%ld local_bytes_max=%ld "
               "local_words_min=%lld local_words_max=%lld "
               "local_vocab_avg=%lld gather_bytes=%ld "
               "read_time=%.9f compute_time=%.9f serialize_time=%.9f "
               "gather_time=%.9f merge_time=%.9f output_time=%.9f "
               "core_time=%.9f total_time=%.9f\n",
               (long)file_size, nprocs,
               global_total_words, global_unique_words,
               (long)bytes_min, (long)bytes_max,
               words_min, words_max,
               vocab_sum / nprocs, (long)gather_bytes_total,
               read_time_max, compute_time_max, serialize_time_max,
               gather_time_max, merge_time_val, output_time_val,
               core_time, total_time_max);
    }

    MPI_Finalize();
    return 0;
}
