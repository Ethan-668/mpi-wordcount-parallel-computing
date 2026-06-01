#!/usr/bin/env python3
"""Generate experiment figures for MPI WordCount experiment."""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Paths
CSV_PATH = "results/wordcount_performance.csv"
FIGURES_DIR = "figures"
TOP_WORDS_FILE = "results/top/serial_large_top20.txt"
SUMMARY_PATH = "results/figure_summary.txt"

os.makedirs(FIGURES_DIR, exist_ok=True)

# Load data
df = pd.read_csv(CSV_PATH)

# Common style
COLORS = {'small': '#1f77b4', 'medium': '#ff7f0e', 'large': '#2ca02c'}
MARKERS = {'small': 'o', 'medium': 's', 'large': '^'}
DATASETS = ['small', 'medium', 'large']
PROCS = sorted(df['num_processes'].unique())


def save_fig(fig, name):
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# Figure 1: Runtime vs Number of Processes
# ============================================================
print("Generating wordcount_runtime.png ...")
fig, ax = plt.subplots(figsize=(8, 5))

for ds in DATASETS:
    subset = df[df['dataset'] == ds]
    ax.plot(subset['num_processes'], subset['total_time'],
            marker=MARKERS[ds], color=COLORS[ds], label=f"{ds} ({subset['file_size_mb'].iloc[0]:.0f} MB)",
            linewidth=2, markersize=7)

ax.set_xlabel('Number of Processes', fontsize=12)
ax.set_ylabel('Total Time (seconds)', fontsize=12)
ax.set_title('WordCount Runtime vs Number of Processes', fontsize=13)
ax.set_xticks(PROCS)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_xlim(0.5, 17)

save_fig(fig, 'wordcount_runtime.png')


# ============================================================
# Figure 2: Speedup
# ============================================================
print("Generating wordcount_speedup.png ...")
fig, ax = plt.subplots(figsize=(8, 5))

# Ideal speedup line
ax.plot(PROCS, PROCS, 'k--', linewidth=1.5, alpha=0.5, label='Ideal')

for ds in DATASETS:
    subset = df[df['dataset'] == ds]
    ax.plot(subset['num_processes'], subset['speedup'],
            marker=MARKERS[ds], color=COLORS[ds], label=f"{ds} ({subset['file_size_mb'].iloc[0]:.0f} MB)",
            linewidth=2, markersize=7)

ax.set_xlabel('Number of Processes', fontsize=12)
ax.set_ylabel('Speedup', fontsize=12)
ax.set_title('WordCount Speedup', fontsize=13)
ax.set_xticks(PROCS)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_xlim(0.5, 17)
ax.set_ylim(0, max(PROCS) + 1)

save_fig(fig, 'wordcount_speedup.png')


# ============================================================
# Figure 3: Parallel Efficiency
# ============================================================
print("Generating wordcount_efficiency.png ...")
fig, ax = plt.subplots(figsize=(8, 5))

for ds in DATASETS:
    subset = df[df['dataset'] == ds]
    ax.plot(subset['num_processes'], subset['efficiency'],
            marker=MARKERS[ds], color=COLORS[ds], label=f"{ds} ({subset['file_size_mb'].iloc[0]:.0f} MB)",
            linewidth=2, markersize=7)

ax.axhline(y=1.0, color='k', linestyle='--', linewidth=1.5, alpha=0.5, label='Ideal')
ax.set_xlabel('Number of Processes', fontsize=12)
ax.set_ylabel('Efficiency (Speedup / P)', fontsize=12)
ax.set_title('Parallel Efficiency', fontsize=13)
ax.set_xticks(PROCS)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_xlim(0.5, 17)
ax.set_ylim(0, 1.1)

save_fig(fig, 'wordcount_efficiency.png')


# ============================================================
# Figure 4: Time Breakdown (Large dataset, stacked bar)
# ============================================================
print("Generating wordcount_time_breakdown.png ...")
fig, ax = plt.subplots(figsize=(9, 5.5))

large_df = df[df['dataset'] == 'large'].sort_values('num_processes')
x = range(len(large_df))
width = 0.6

phases = ['read_time', 'compute_time', 'serialize_time', 'gather_time', 'merge_time']
phase_labels = ['Read', 'Compute', 'Serialize', 'Gather', 'Merge']
phase_colors = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f']

bottom = [0.0] * len(large_df)
for phase, label, color in zip(phases, phase_labels, phase_colors):
    values = large_df[phase].values
    ax.bar(x, values, width, bottom=bottom, label=label, color=color)
    bottom = [b + v for b, v in zip(bottom, values)]

ax.set_xlabel('Number of Processes', fontsize=12)
ax.set_ylabel('Time (seconds)', fontsize=12)
ax.set_title('Time Breakdown on Large Dataset (200 MB)', fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(large_df['num_processes'].values)
ax.legend(fontsize=10, loc='upper right')
ax.grid(True, alpha=0.3, axis='y')

save_fig(fig, 'wordcount_time_breakdown.png')


# ============================================================
# Figure 5: Computation vs Communication Cost
# ============================================================
print("Generating wordcount_comm_vs_compute.png ...")
fig, ax = plt.subplots(figsize=(8, 5))

for ds in ['medium', 'large']:
    subset = df[df['dataset'] == ds].sort_values('num_processes')
    comm_time = subset['gather_time'] + subset['merge_time']
    style = '-' if ds == 'large' else '--'

    ax.plot(subset['num_processes'], subset['compute_time'],
            marker='o', linestyle=style, color=COLORS[ds],
            linewidth=2, markersize=7, label=f"Compute ({ds})")
    ax.plot(subset['num_processes'], comm_time.values,
            marker='s', linestyle=style, color=COLORS[ds],
            linewidth=2, markersize=7, alpha=0.6, label=f"Comm ({ds})")

ax.set_xlabel('Number of Processes', fontsize=12)
ax.set_ylabel('Time (seconds)', fontsize=12)
ax.set_title('Computation vs Communication Cost', fontsize=13)
ax.set_xticks(PROCS)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0.5, 17)

save_fig(fig, 'wordcount_comm_vs_compute.png')


# ============================================================
# Figure 6: Top-20 Frequent Words
# ============================================================
print("Generating wordcount_top_words.png ...")

# Find top words file
top_file = TOP_WORDS_FILE
if not os.path.exists(top_file):
    top_file = "results/top/mpi_large_np16_top20.txt"

words = []
counts = []
with open(top_file, 'r') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) == 3:
            words.append(parts[1])
            counts.append(int(parts[2]))

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(len(words)), counts, color='#4e79a7', edgecolor='white', linewidth=0.5)
ax.set_xticks(range(len(words)))
ax.set_xticklabels(words, rotation=45, ha='right', fontsize=10)
ax.set_xlabel('Word', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Top-20 Frequent Words in Large Dataset', fontsize=13)
ax.grid(True, alpha=0.3, axis='y')

save_fig(fig, 'wordcount_top_words.png')


# ============================================================
# Figure Summary
# ============================================================
print("\nGenerating figure_summary.txt ...")

max_speedup_row = df.loc[df['speedup'].idxmax()]
summary_lines = [
    "WordCount Experiment - Figure Summary",
    "=" * 50,
    "",
    f"1. Maximum speedup: {max_speedup_row['speedup']:.2f}x",
    f"   Dataset: {max_speedup_row['dataset']} ({max_speedup_row['file_size_mb']:.0f} MB)",
    f"   Processes: {int(max_speedup_row['num_processes'])}",
    "",
    "2. Why small dataset saturates early:",
    "   - Serial compute time is only ~0.06s",
    "   - Merge time (0.018s at np=16) exceeds compute time (0.004s)",
    "   - Communication overhead dominates at small data scales",
    "   - gather_bytes grows from 512KB (np=1) to 1.5MB (np=16)",
    "",
    "3. Why large dataset achieves best speedup:",
    "   - Serial compute time is ~2.6s, providing large parallelizable portion",
    "   - Compute time scales well: 2.91s -> 0.21s (np=1 to np=16)",
    "   - Communication cost (0.28s at np=16) is still small relative to compute",
    "   - Better computation-to-communication ratio",
    "",
    "4. Why efficiency drops at 16 processes:",
    "   - Oversubscription: 16 processes on 8 physical cores",
    "   - gather_bytes grows linearly (each process sends full local vocab)",
    "   - merge_time grows: rank 0 must merge 16 separate frequency tables",
    "   - Serialization overhead from duplicate words across processes",
    "",
    "5. gather_bytes and merge_time growth:",
]

# Add gather_bytes data
for ds in DATASETS:
    subset = df[df['dataset'] == ds].sort_values('num_processes')
    gb_vals = subset['gather_bytes'].values
    mt_vals = subset['merge_time'].values
    summary_lines.append(f"   {ds}: gather_bytes {gb_vals[0]/1e6:.1f}MB -> {gb_vals[-1]/1e6:.1f}MB, "
                        f"merge_time {mt_vals[0]:.4f}s -> {mt_vals[-1]:.4f}s")

summary_lines.extend([
    "",
    "   This demonstrates that Gatherv + sequential merge is the bottleneck.",
    "   Tree-based reduction would reduce merge time from O(P*V) to O(log(P)*V).",
])

with open(SUMMARY_PATH, 'w') as f:
    f.write('\n'.join(summary_lines) + '\n')
print(f"  Saved: {SUMMARY_PATH}")

print("\nDone. All figures generated.")
