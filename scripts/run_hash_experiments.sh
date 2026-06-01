#!/bin/bash
# Batch experiment script for MPI Hash Alltoallv WordCount
set -e
cd /root/mpi_wordcount_experiment

DATASETS="small medium large"
PROCS="1 2 4 8 16"
TOP_N=20
REPEAT=3

mkdir -p results/full results/top results/logs

echo "=== Building hash version ==="
make hash 2>&1 | tail -2
echo ""

CSV="results/wordcount_hash_performance.csv"
echo "dataset,file_size_mb,num_processes,version,total_words,unique_words,local_bytes_min,local_bytes_max,local_words_min,local_words_max,local_vocab_avg,shuffle_bytes,owned_vocab_min,owned_vocab_max,owned_vocab_avg,read_time,compute_time,partition_time,shuffle_time,reduce_time,final_gather_time,output_time,core_time,total_time,serial_time,speedup,efficiency,correctness" > "$CSV"

parse_field() {
    local line="$1"
    local key="$2"
    echo "$line" | grep -oP "${key}=\K[^ ]+"
}

# Get serial times
declare -A SERIAL_TIME
SERIAL_TIME[small]=0.060922810
SERIAL_TIME[medium]=0.608152255
SERIAL_TIME[large]=2.606740876

# Check if serial baselines exist
for ds in $DATASETS; do
    if [ ! -f "results/full/serial_${ds}_full.txt" ]; then
        echo "Generating serial baseline for ${ds}..."
        ./bin/serial_wordcount "data/sized/${ds}.txt" "results/full/serial_${ds}_full.txt" "results/top/serial_${ds}_top20.txt" $TOP_N > /dev/null 2>&1
    fi
done

for ds in $DATASETS; do
    input="data/sized/${ds}.txt"
    serial_full="results/full/serial_${ds}_full.txt"
    serial_time="${SERIAL_TIME[$ds]}"

    for np in $PROCS; do
        full_out="results/full/hash_${ds}_np${np}_full.txt"
        top_out="results/top/hash_${ds}_np${np}_top20.txt"
        log="results/logs/hash_${ds}_np${np}.log"

        echo "=== Hash: ${ds}, np=${np} ==="

        MPI_FLAGS="--allow-run-as-root"
        if [ "$np" -gt 8 ]; then
            MPI_FLAGS="$MPI_FLAGS --oversubscribe"
        fi

        best_core=""
        best_output=""

        for run in $(seq 1 $REPEAT); do
            output=$(mpirun $MPI_FLAGS -np "$np" ./bin/mpi_wordcount_hash "$input" "$full_out" "$top_out" $TOP_N 2>&1)
            result_line=$(echo "$output" | grep "^HASH_RESULT")
            core=$(parse_field "$result_line" "core_time")

            if [ -z "$best_core" ] || [ "$(echo "$core < $best_core" | bc -l)" -eq 1 ]; then
                best_core="$core"
                best_output="$output"
            fi
        done

        echo "$best_output" > "$log"

        # Correctness check
        correctness=$(python3 scripts/check_correctness.py "$serial_full" "$full_out" 2>&1 || true)
        if echo "$correctness" | grep -q "^PASS"; then
            corr="PASS"
        else
            corr="FAIL"
            echo "  WARNING: correctness FAIL"
            echo "  $correctness"
        fi

        # Parse result
        result_line=$(echo "$best_output" | grep "^HASH_RESULT")
        file_size_bytes=$(parse_field "$result_line" "file_size_bytes")
        total_words=$(parse_field "$result_line" "total_words")
        unique_words=$(parse_field "$result_line" "unique_words")
        local_bytes_min=$(parse_field "$result_line" "local_bytes_min")
        local_bytes_max=$(parse_field "$result_line" "local_bytes_max")
        local_words_min=$(parse_field "$result_line" "local_words_min")
        local_words_max=$(parse_field "$result_line" "local_words_max")
        local_vocab_avg=$(parse_field "$result_line" "local_vocab_avg")
        shuffle_bytes=$(parse_field "$result_line" "shuffle_bytes")
        owned_vocab_min=$(parse_field "$result_line" "owned_vocab_min")
        owned_vocab_max=$(parse_field "$result_line" "owned_vocab_max")
        owned_vocab_avg=$(parse_field "$result_line" "owned_vocab_avg")
        read_time=$(parse_field "$result_line" "read_time")
        compute_time=$(parse_field "$result_line" "compute_time")
        partition_time=$(parse_field "$result_line" "partition_time")
        shuffle_time=$(parse_field "$result_line" "shuffle_time")
        reduce_time=$(parse_field "$result_line" "reduce_time")
        final_gather_time=$(parse_field "$result_line" "final_gather_time")
        output_time=$(parse_field "$result_line" "output_time")
        core_time="$best_core"
        total_time=$(parse_field "$result_line" "total_time")

        file_size_mb=$(echo "scale=2; $file_size_bytes / 1048576" | bc)
        speedup=$(echo "scale=6; $serial_time / $best_core" | bc)
        efficiency=$(echo "scale=6; $speedup / $np" | bc)

        echo "${ds},${file_size_mb},${np},hash_alltoallv,${total_words},${unique_words},${local_bytes_min},${local_bytes_max},${local_words_min},${local_words_max},${local_vocab_avg},${shuffle_bytes},${owned_vocab_min},${owned_vocab_max},${owned_vocab_avg},${read_time},${compute_time},${partition_time},${shuffle_time},${reduce_time},${final_gather_time},${output_time},${core_time},${total_time},${serial_time},${speedup},${efficiency},${corr}" >> "$CSV"

        echo "  core_time=${best_core} speedup=${speedup} efficiency=${efficiency} correctness=${corr}"
        echo ""
    done
done

echo "=== Hash experiments complete ==="
echo "CSV: $CSV"
echo "Total rows: $(tail -n +2 "$CSV" | wc -l)"
