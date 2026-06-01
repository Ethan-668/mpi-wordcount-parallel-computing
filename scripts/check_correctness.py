#!/usr/bin/env python3
"""Compare serial and MPI full word frequency output files for correctness."""

import sys


def load_freq(filepath):
    """Load word frequency file (word\\tcount per line) into a dict."""
    freq = {}
    with open(filepath, 'r') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                print(f"WARNING: malformed line in {filepath}: {line!r}")
                continue
            word, count = parts[0], int(parts[1])
            freq[word] = count
    return freq


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <serial_full_file> <mpi_full_file>")
        sys.exit(1)

    serial_file = sys.argv[1]
    mpi_file = sys.argv[2]

    serial_freq = load_freq(serial_file)
    mpi_freq = load_freq(mpi_file)

    serial_total = sum(serial_freq.values())
    mpi_total = sum(mpi_freq.values())
    serial_unique = len(serial_freq)
    mpi_unique = len(mpi_freq)

    errors = []

    if serial_total != mpi_total:
        errors.append(f"total_words mismatch: serial={serial_total} mpi={mpi_total}")

    if serial_unique != mpi_unique:
        errors.append(f"unique_words mismatch: serial={serial_unique} mpi={mpi_unique}")

    # Words in serial but not in mpi
    missing_in_mpi = set(serial_freq.keys()) - set(mpi_freq.keys())
    if missing_in_mpi:
        sample = sorted(missing_in_mpi)[:10]
        errors.append(f"words in serial but not in mpi ({len(missing_in_mpi)} total): {sample}")

    # Words in mpi but not in serial
    extra_in_mpi = set(mpi_freq.keys()) - set(serial_freq.keys())
    if extra_in_mpi:
        sample = sorted(extra_in_mpi)[:10]
        errors.append(f"words in mpi but not in serial ({len(extra_in_mpi)} total): {sample}")

    # Count mismatches
    count_mismatches = []
    for word in sorted(serial_freq.keys()):
        if word in mpi_freq and serial_freq[word] != mpi_freq[word]:
            count_mismatches.append((word, serial_freq[word], mpi_freq[word]))

    if count_mismatches:
        sample = count_mismatches[:10]
        details = [f"  {w}: serial={sc} mpi={mc}" for w, sc, mc in sample]
        errors.append(f"count mismatches ({len(count_mismatches)} total):\n" + "\n".join(details))

    if errors:
        print("FAIL")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)
    else:
        print("PASS")
        sys.exit(0)


if __name__ == "__main__":
    main()
