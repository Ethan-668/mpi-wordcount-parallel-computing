#!/bin/bash
# Batch experiment script for OpenMP WordCount
set -e
cd /root/mpi_wordcount_experiment

DATASETS="small medium large"
THREADS="1 2 4 8 16"
TOP_N=20
REPEAT=3

mkdir -p results/full results/top results/logs

echo "=== Building openmp version ==="
make openmp 2>&1 | tail -2
echo ""

CSV="results/wordcount_openmp_performance.csv"
echo "dataset,file_size_mb,num_threads,version,total_words,unique_words,local_bytes_min,local_bytes_max,local_words_min,local_words_max,local_vocab_avg,read_time,compute_time,merge_time,output_time,core_time,total_time,serial_time,speedup,efficiency,correctness" > "$CSV"

parse_field() {
    local line="$1"
    local key="$2"
    echo "$line" | grep -oP "${key}=\K[^ ]+"
}

# Serial times
declare -A SERIAL_TIME
SERIAL_TIME[small]=0.060922810
SERIAL_TIME[medium]=0.608152255
SERIAL_TIME[large]=2.606740876

# Check serial baselines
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

    for t in $THREADS; do
        full_out="results/full/openmp_${ds}_t${t}_full.txt"
        top_out="results/top/openmp_${ds}_t${t}_top20.txt"
        log="results/logs/openmp_${ds}_t${t}.log"

        echo "=== OpenMP: ${ds}, threads=${t} ==="

        best_core=""
        best_output=""

        for run in $(seq 1 $REPEAT); do
            output=$(./bin/openmp_wordcount "$input" "$full_out" "$top_out" "$t" $TOP_N 2>&1)
            result_line=$(echo "$output" | grep "^OPENMP_RESULT")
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
        result_line=$(echo "$best_output" | grep "^OPENMP_RESULT")
        file_size_bytes=$(parse_field "$result_line" "file_size_bytes")
        total_words=$(parse_field "$result_line" "total_words")
        unique_words=$(parse_field "$result_line" "unique_words")
        local_bytes_min=$(parse_field "$result_line" "local_bytes_min")
        local_bytes_max=$(parse_field "$result_line" "local_bytes_max")
        local_words_min=$(parse_field "$result_line" "local_words_min")
        local_words_max=$(parse_field "$result_line" "local_words_max")
        local_vocab_avg=$(parse_field "$result_line" "local_vocab_avg")
        read_time=$(parse_field "$result_line" "read_time")
        compute_time=$(parse_field "$result_line" "compute_time")
        merge_time=$(parse_field "$result_line" "merge_time")
        output_time=$(parse_field "$result_line" "output_time")
        core_time="$best_core"
        total_time=$(parse_field "$result_line" "total_time")

        file_size_mb=$(echo "scale=2; $file_size_bytes / 1048576" | bc)
        speedup=$(echo "scale=6; $serial_time / $best_core" | bc)
        efficiency=$(echo "scale=6; $speedup / $t" | bc)

        echo "${ds},${file_size_mb},${t},openmp_shared_memory,${total_words},${unique_words},${local_bytes_min},${local_bytes_max},${local_words_min},${local_words_max},${local_vocab_avg},${read_time},${compute_time},${merge_time},${output_time},${core_time},${total_time},${serial_time},${speedup},${efficiency},${corr}" >> "$CSV"

        echo "  core_time=${best_core} speedup=${speedup} efficiency=${efficiency} correctness=${corr}"
        echo ""
    done
done

echo "=== OpenMP experiments complete ==="
echo "CSV: $CSV"
echo "Total rows: $(tail -n +2 "$CSV" | wc -l)"
