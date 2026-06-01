#!/bin/bash
# Batch experiment script for MPI WordCount
# Runs serial baseline and MPI experiments for all datasets and process counts

set -e

cd /root/mpi_wordcount_experiment

# Configuration
DATASETS="small medium large"
PROCS="1 2 4 8 16"
TOP_N=20
REPEAT=3  # Run each config multiple times, take the best core_time

# Directories
mkdir -p results/full results/top results/logs

# Build
echo "=== Building ==="
make clean
make all
echo ""

# CSV output
CSV="results/wordcount_performance.csv"
echo "dataset,file_size_mb,num_processes,total_words,unique_words,local_bytes_min,local_bytes_max,local_words_min,local_words_max,local_vocab_avg,gather_bytes,read_time,compute_time,serialize_time,gather_time,merge_time,total_time,serial_time,speedup,efficiency,correctness" > "$CSV"

# Parse key=value from SERIAL_RESULT or MPI_RESULT line
parse_field() {
    local line="$1"
    local key="$2"
    echo "$line" | grep -oP "${key}=\K[^ ]+"
}

# Run serial baselines
declare -A SERIAL_CORE_TIME

for ds in $DATASETS; do
    input="data/sized/${ds}.txt"
    full_out="results/full/serial_${ds}_full.txt"
    top_out="results/top/serial_${ds}_top20.txt"
    log="results/logs/serial_${ds}.log"

    echo "=== Serial baseline: ${ds} ==="

    best_core=""
    best_output=""

    for run in $(seq 1 $REPEAT); do
        output=$(./bin/serial_wordcount "$input" "$full_out" "$top_out" $TOP_N 2>&1)
        result_line=$(echo "$output" | grep "^SERIAL_RESULT")
        core=$(parse_field "$result_line" "core_time")

        # Keep best (minimum) core_time
        if [ -z "$best_core" ] || [ "$(echo "$core < $best_core" | bc -l)" -eq 1 ]; then
            best_core="$core"
            best_output="$output"
        fi
    done

    echo "$best_output" > "$log"
    SERIAL_CORE_TIME[$ds]="$best_core"
    echo "  core_time = ${best_core} s"
    echo ""
done

# Run MPI experiments
for ds in $DATASETS; do
    input="data/sized/${ds}.txt"
    serial_full="results/full/serial_${ds}_full.txt"
    serial_time="${SERIAL_CORE_TIME[$ds]}"

    for np in $PROCS; do
        full_out="results/full/mpi_${ds}_np${np}_full.txt"
        top_out="results/top/mpi_${ds}_np${np}_top20.txt"
        log="results/logs/mpi_${ds}_np${np}.log"

        echo "=== MPI: ${ds}, np=${np} ==="

        # Determine oversubscribe flag
        MPI_FLAGS="--allow-run-as-root"
        if [ "$np" -gt 8 ]; then
            MPI_FLAGS="$MPI_FLAGS --oversubscribe"
        fi

        best_core=""
        best_output=""

        for run in $(seq 1 $REPEAT); do
            output=$(mpirun $MPI_FLAGS -np "$np" ./bin/mpi_wordcount "$input" "$full_out" "$top_out" $TOP_N 2>&1)
            result_line=$(echo "$output" | grep "^MPI_RESULT")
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

        # Parse MPI result
        result_line=$(echo "$best_output" | grep "^MPI_RESULT")
        file_size_bytes=$(parse_field "$result_line" "file_size_bytes")
        total_words=$(parse_field "$result_line" "total_words")
        unique_words=$(parse_field "$result_line" "unique_words")
        local_bytes_min=$(parse_field "$result_line" "local_bytes_min")
        local_bytes_max=$(parse_field "$result_line" "local_bytes_max")
        local_words_min=$(parse_field "$result_line" "local_words_min")
        local_words_max=$(parse_field "$result_line" "local_words_max")
        local_vocab_avg=$(parse_field "$result_line" "local_vocab_avg")
        gather_bytes=$(parse_field "$result_line" "gather_bytes")
        read_time=$(parse_field "$result_line" "read_time")
        compute_time=$(parse_field "$result_line" "compute_time")
        serialize_time=$(parse_field "$result_line" "serialize_time")
        gather_time=$(parse_field "$result_line" "gather_time")
        merge_time=$(parse_field "$result_line" "merge_time")
        total_time=$(parse_field "$result_line" "total_time")

        # Compute derived fields
        file_size_mb=$(echo "scale=2; $file_size_bytes / 1048576" | bc)
        speedup=$(echo "scale=6; $serial_time / $best_core" | bc)
        efficiency=$(echo "scale=6; $speedup / $np" | bc)

        # Write CSV row
        echo "${ds},${file_size_mb},${np},${total_words},${unique_words},${local_bytes_min},${local_bytes_max},${local_words_min},${local_words_max},${local_vocab_avg},${gather_bytes},${read_time},${compute_time},${serialize_time},${gather_time},${merge_time},${total_time},${serial_time},${speedup},${efficiency},${corr}" >> "$CSV"

        echo "  core_time=${best_core} speedup=${speedup} efficiency=${efficiency} correctness=${corr}"
        echo ""
    done
done

echo "=== Experiment complete ==="
echo "CSV: $CSV"
echo "Total rows: $(tail -n +2 "$CSV" | wc -l)"
