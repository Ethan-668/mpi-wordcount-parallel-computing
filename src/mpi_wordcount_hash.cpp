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
#include <cstring>
#include <functional>

// Find the first '\n' at or after offset, return position after it.
static int64_t find_line_start_after(const char* filepath, int64_t offset, int64_t file_size) {
    if (offset >= file_size) return file_size;
    std::ifstream ifs(filepath, std::ios::binary);
    ifs.seekg(offset);
    char ch;
    int64_t pos = offset;
    while (ifs.get(ch)) {
        ++pos;
        if (ch == '\n') return pos;
    }
    return file_size;
}

// Binary serialize a single word+count into buffer
static void bin_serialize(std::vector<char>& buf, const std::string& word, long long count) {
    uint32_t wlen = static_cast<uint32_t>(word.size());
    size_t old_size = buf.size();
    buf.resize(old_size + sizeof(uint32_t) + wlen + sizeof(int64_t));
    char* ptr = buf.data() + old_size;
    std::memcpy(ptr, &wlen, sizeof(uint32_t));
    ptr += sizeof(uint32_t);
    std::memcpy(ptr, word.data(), wlen);
    ptr += wlen;
    int64_t c = static_cast<int64_t>(count);
    std::memcpy(ptr, &c, sizeof(int64_t));
}

// Binary deserialize and merge into freq map
static void bin_deserialize_merge(const char* data, size_t length,
                                  std::unordered_map<std::string, long long>& freq) {
    size_t pos = 0;
    while (pos + sizeof(uint32_t) <= length) {
        uint32_t wlen;
        std::memcpy(&wlen, data + pos, sizeof(uint32_t));
        pos += sizeof(uint32_t);
        if (pos + wlen + sizeof(int64_t) > length) break;
        std::string word(data + pos, wlen);
        pos += wlen;
        int64_t count;
        std::memcpy(&count, data + pos, sizeof(int64_t));
        pos += sizeof(int64_t);
        freq[word] += count;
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

    // Get file size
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

    // Compute partition boundaries
    int64_t raw_start = file_size * rank / nprocs;
    int64_t raw_end = file_size * (rank + 1) / nprocs;

    int64_t adjusted_start = (rank == 0) ? 0 :
        find_line_start_after(input_file, raw_start, file_size);
    int64_t adjusted_end = (rank == nprocs - 1) ? file_size :
        find_line_start_after(input_file, raw_end, file_size);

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
    { std::vector<char>().swap(buffer); }

    MPI_Barrier(MPI_COMM_WORLD);
    auto t2 = std::chrono::high_resolution_clock::now();

    // ========== PARTITION PHASE ==========
    std::hash<std::string> hasher;
    std::vector<std::vector<char>> send_buffers(nprocs);

    // Pre-reserve approximate space
    size_t approx_per_proc = (local_freq.size() / nprocs + 1) * 20;
    for (int i = 0; i < nprocs; ++i) {
        send_buffers[i].reserve(approx_per_proc);
    }

    for (const auto& [word, count] : local_freq) {
        int owner = static_cast<int>(hasher(word) % static_cast<size_t>(nprocs));
        bin_serialize(send_buffers[owner], word, count);
    }
    { std::unordered_map<std::string, long long>().swap(local_freq); }

    // Verify sizes
    for (int i = 0; i < nprocs; ++i) {
        assert(send_buffers[i].size() < static_cast<size_t>(INT_MAX));
    }

    auto t3 = std::chrono::high_resolution_clock::now();

    // ========== SHUFFLE PHASE (Alltoallv) ==========
    // Exchange sizes
    std::vector<int> send_counts(nprocs), recv_counts(nprocs);
    for (int i = 0; i < nprocs; ++i) {
        send_counts[i] = static_cast<int>(send_buffers[i].size());
    }
    MPI_Alltoall(send_counts.data(), 1, MPI_INT,
                 recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    // Compute displacements
    std::vector<int> send_displs(nprocs), recv_displs(nprocs);
    send_displs[0] = 0;
    recv_displs[0] = 0;
    for (int i = 1; i < nprocs; ++i) {
        send_displs[i] = send_displs[i - 1] + send_counts[i - 1];
        recv_displs[i] = recv_displs[i - 1] + recv_counts[i - 1];
    }
    int total_send = send_displs[nprocs - 1] + send_counts[nprocs - 1];
    int total_recv = recv_displs[nprocs - 1] + recv_counts[nprocs - 1];

    // Flatten send buffers
    std::vector<char> send_flat(total_send);
    for (int i = 0; i < nprocs; ++i) {
        if (!send_buffers[i].empty()) {
            std::memcpy(send_flat.data() + send_displs[i],
                       send_buffers[i].data(), send_buffers[i].size());
        }
    }
    { std::vector<std::vector<char>>().swap(send_buffers); }

    // Receive
    std::vector<char> recv_flat(total_recv);
    MPI_Alltoallv(send_flat.data(), send_counts.data(), send_displs.data(), MPI_CHAR,
                  recv_flat.data(), recv_counts.data(), recv_displs.data(), MPI_CHAR,
                  MPI_COMM_WORLD);
    { std::vector<char>().swap(send_flat); }

    auto t4 = std::chrono::high_resolution_clock::now();

    // ========== REDUCE PHASE ==========
    std::unordered_map<std::string, long long> owned_freq;
    owned_freq.reserve(1 << 16);
    bin_deserialize_merge(recv_flat.data(), recv_flat.size(), owned_freq);
    { std::vector<char>().swap(recv_flat); }

    auto t5 = std::chrono::high_resolution_clock::now();

    // ========== FINAL GATHER & OUTPUT (for correctness verification) ==========
    // Serialize owned_freq as text for final gather
    std::string owned_text;
    owned_text.reserve(owned_freq.size() * 16);
    for (const auto& [word, count] : owned_freq) {
        owned_text += word;
        owned_text += '\t';
        owned_text += std::to_string(count);
        owned_text += '\n';
    }

    int owned_text_size = static_cast<int>(owned_text.size());
    std::vector<int> final_recv_counts;
    if (rank == 0) final_recv_counts.resize(nprocs);
    MPI_Gather(&owned_text_size, 1, MPI_INT,
               final_recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> final_displs;
    int final_total = 0;
    std::vector<char> final_recv;
    if (rank == 0) {
        final_displs.resize(nprocs);
        final_displs[0] = 0;
        for (int i = 1; i < nprocs; ++i)
            final_displs[i] = final_displs[i - 1] + final_recv_counts[i - 1];
        final_total = final_displs[nprocs - 1] + final_recv_counts[nprocs - 1];
        final_recv.resize(final_total);
    }
    MPI_Gatherv(owned_text.data(), owned_text_size, MPI_CHAR,
                final_recv.data(), final_recv_counts.data(), final_displs.data(),
                MPI_CHAR, 0, MPI_COMM_WORLD);

    auto t6 = std::chrono::high_resolution_clock::now();

    // Compute owned stats
    long long owned_total_words = 0;
    for (const auto& [w, c] : owned_freq) owned_total_words += c;
    long long owned_vocab = static_cast<long long>(owned_freq.size());

    // Output phase (rank 0 only)
    double output_time_val = 0.0;
    long long global_total_words = 0;
    long long global_unique_words = 0;

    if (rank == 0) {
        auto t_out_start = std::chrono::high_resolution_clock::now();

        // Parse all received text into global sorted vector
        std::vector<std::pair<std::string, long long>> all_entries;
        all_entries.reserve(400000);

        size_t pos = 0;
        size_t len = static_cast<size_t>(final_total);
        const char* d = final_recv.data();
        while (pos < len) {
            size_t tab = pos;
            while (tab < len && d[tab] != '\t') ++tab;
            if (tab >= len) break;
            std::string word(d + pos, tab - pos);
            size_t nl = tab + 1;
            while (nl < len && d[nl] != '\n') ++nl;
            long long count = std::stoll(std::string(d + tab + 1, nl - tab - 1));
            all_entries.emplace_back(std::move(word), count);
            pos = nl + 1;
        }
        { std::vector<char>().swap(final_recv); }

        // Sort alphabetically
        std::sort(all_entries.begin(), all_entries.end());

        // Write full output
        {
            std::ofstream ofs(full_output_file);
            for (const auto& [word, count] : all_entries) {
                ofs << word << '\t' << count << '\n';
                global_total_words += count;
            }
            global_unique_words = static_cast<long long>(all_entries.size());
        }

        // Sort by count desc, word asc for top-N
        std::sort(all_entries.begin(), all_entries.end(),
                  [](const auto& a, const auto& b) {
                      if (a.second != b.second) return a.second > b.second;
                      return a.first < b.first;
                  });

        // Write top output
        {
            std::ofstream ofs(top_output_file);
            int n = std::min(top_n, static_cast<int>(all_entries.size()));
            for (int i = 0; i < n; ++i) {
                ofs << (i + 1) << '\t' << all_entries[i].first
                    << '\t' << all_entries[i].second << '\n';
            }
        }

        auto t_out_end = std::chrono::high_resolution_clock::now();
        output_time_val = std::chrono::duration<double>(t_out_end - t_out_start).count();
    }

    auto t7 = std::chrono::high_resolution_clock::now();

    // ========== TIMING ==========
    double read_time = std::chrono::duration<double>(t1 - t0).count();
    double compute_time = std::chrono::duration<double>(t2 - t1).count();
    double partition_time = std::chrono::duration<double>(t3 - t2).count();
    double shuffle_time = std::chrono::duration<double>(t4 - t3).count();
    double reduce_time = std::chrono::duration<double>(t5 - t4).count();
    double final_gather_time = std::chrono::duration<double>(t6 - t5).count();
    double total_time = std::chrono::duration<double>(t7 - t0).count();

    double read_max, compute_max, partition_max, shuffle_max, reduce_max;
    double final_gather_max, total_max;
    MPI_Reduce(&read_time, &read_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&compute_time, &compute_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&partition_time, &partition_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&shuffle_time, &shuffle_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&reduce_time, &reduce_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_gather_time, &final_gather_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_time, &total_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Gather stats
    long long stats[5] = {local_bytes, local_words, local_vocab_size, owned_total_words, owned_vocab};
    std::vector<long long> all_stats;
    if (rank == 0) all_stats.resize(nprocs * 5);
    MPI_Gather(stats, 5, MPI_LONG_LONG, all_stats.data(), 5, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    // Gather shuffle_bytes info
    long long local_shuffle_sent = total_send;
    long long total_shuffle_bytes = 0;
    MPI_Reduce(&local_shuffle_sent, &total_shuffle_bytes, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int64_t bytes_min = INT64_MAX, bytes_max = 0;
        long long words_min = LLONG_MAX, words_max = 0;
        long long vocab_sum = 0;
        long long owned_min = LLONG_MAX, owned_max = 0;
        long long owned_sum = 0;

        for (int i = 0; i < nprocs; ++i) {
            int64_t lb = all_stats[i * 5];
            long long lw = all_stats[i * 5 + 1];
            long long lv = all_stats[i * 5 + 2];
            long long ov = all_stats[i * 5 + 4];
            if (lb < bytes_min) bytes_min = lb;
            if (lb > bytes_max) bytes_max = lb;
            if (lw < words_min) words_min = lw;
            if (lw > words_max) words_max = lw;
            vocab_sum += lv;
            if (ov < owned_min) owned_min = ov;
            if (ov > owned_max) owned_max = ov;
            owned_sum += ov;
        }

        double core_time = read_max + compute_max + partition_max + shuffle_max + reduce_max;

        std::cout << "MPI Hash WordCount finished" << std::endl;
        std::cout << "Input file: " << input_file << std::endl;
        std::cout << "Processes: " << nprocs << std::endl;
        std::cout << "File size bytes: " << file_size << std::endl;
        std::cout << "Global total words: " << global_total_words << std::endl;
        std::cout << "Global unique words: " << global_unique_words << std::endl;
        std::cout << "Local bytes min/max: " << bytes_min << " / " << bytes_max << std::endl;
        std::cout << "Local words min/max: " << words_min << " / " << words_max << std::endl;
        std::cout << "Local vocab avg: " << vocab_sum / nprocs << std::endl;
        std::cout << "Shuffle bytes: " << total_shuffle_bytes << std::endl;
        std::cout << "Owned vocab min/max/avg: " << owned_min << " / " << owned_max
                  << " / " << owned_sum / nprocs << std::endl;
        std::cout << "Read time: " << read_max << " s" << std::endl;
        std::cout << "Compute time: " << compute_max << " s" << std::endl;
        std::cout << "Partition time: " << partition_max << " s" << std::endl;
        std::cout << "Shuffle time: " << shuffle_max << " s" << std::endl;
        std::cout << "Reduce time: " << reduce_max << " s" << std::endl;
        std::cout << "Final gather time: " << final_gather_max << " s" << std::endl;
        std::cout << "Output time: " << output_time_val << " s" << std::endl;
        std::cout << "Core time: " << core_time << " s" << std::endl;
        std::cout << "Total time: " << total_max << " s" << std::endl;
        std::cout << "Full output: " << full_output_file << std::endl;
        std::cout << "Top output: " << top_output_file << std::endl;

        // Machine-readable line
        printf("HASH_RESULT file_size_bytes=%ld num_processes=%d "
               "total_words=%lld unique_words=%lld "
               "local_bytes_min=%ld local_bytes_max=%ld "
               "local_words_min=%lld local_words_max=%lld "
               "local_vocab_avg=%lld shuffle_bytes=%lld "
               "owned_vocab_min=%lld owned_vocab_max=%lld owned_vocab_avg=%lld "
               "read_time=%.9f compute_time=%.9f partition_time=%.9f "
               "shuffle_time=%.9f reduce_time=%.9f "
               "final_gather_time=%.9f output_time=%.9f "
               "core_time=%.9f total_time=%.9f\n",
               (long)file_size, nprocs,
               global_total_words, global_unique_words,
               (long)bytes_min, (long)bytes_max,
               words_min, words_max,
               vocab_sum / nprocs, total_shuffle_bytes,
               owned_min, owned_max, owned_sum / nprocs,
               read_max, compute_max, partition_max,
               shuffle_max, reduce_max,
               final_gather_max, output_time_val,
               core_time, total_max);
    }

    MPI_Finalize();
    return 0;
}
