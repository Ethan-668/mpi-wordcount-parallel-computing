#!/usr/bin/env python3
"""Generate optimization comparison plots for all three WordCount versions."""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

os.chdir('/root/mpi_wordcount_experiment')
os.makedirs('figures', exist_ok=True)

plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 150

# Load data
gatherv_df = pd.read_csv('results/wordcount_performance.csv')
hash_df = pd.read_csv('results/wordcount_hash_performance.csv')
openmp_df = pd.read_csv('results/wordcount_openmp_performance.csv')
comp_df = pd.read_csv('results/wordcount_all_versions_comparison.csv')

DATASETS = ['small', 'medium', 'large']
PROCS = [1, 2, 4, 8, 16]
COLORS = {'gatherv': '#4e79a7', 'hash': '#e15759', 'openmp': '#59a14f'}
LABELS = {'gatherv': 'MPI Gatherv', 'hash': 'MPI Hash Alltoallv', 'openmp': 'OpenMP'}

def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(f'figures/{name}', bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: figures/{name}")


# ============================================================
# Figure 1: Core Time Comparison (all versions)
# ============================================================
print("Generating optimization_runtime_all_versions.png ...")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)

for idx, ds in enumerate(DATASETS):
    ax = axes[idx]
    g_sub = gatherv_df[gatherv_df['dataset'] == ds].sort_values('num_processes')
    h_sub = hash_df[hash_df['dataset'] == ds].sort_values('num_processes')
    o_sub = openmp_df[openmp_df['dataset'] == ds].sort_values('num_threads')

    # Gatherv core_time = read + compute + serialize + gather + merge
    g_core = g_sub['read_time'] + g_sub['compute_time'] + g_sub['serialize_time'] + g_sub['gather_time'] + g_sub['merge_time']

    ax.plot(PROCS, g_core.values, 'o-', color=COLORS['gatherv'], linewidth=2, markersize=6, label=LABELS['gatherv'])
    ax.plot(PROCS, h_sub['core_time'].values, 's-', color=COLORS['hash'], linewidth=2, markersize=6, label=LABELS['hash'])
    ax.plot(PROCS, o_sub['core_time'].values, '^-', color=COLORS['openmp'], linewidth=2, markersize=6, label=LABELS['openmp'])

    ax.set_xlabel('Parallel Units')
    ax.set_ylabel('Core Time (s)')
    ax.set_title(f'{ds.capitalize()} ({g_sub["file_size_mb"].iloc[0]:.0f} MB)')
    ax.set_xticks(PROCS)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

save_fig(fig, 'optimization_runtime_all_versions.png')


# ============================================================
# Figure 2: Speedup Comparison (all versions)
# ============================================================
print("Generating optimization_speedup_all_versions.png ...")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)

for idx, ds in enumerate(DATASETS):
    ax = axes[idx]
    c_sub = comp_df[comp_df['dataset'] == ds].sort_values('parallel_units')

    ax.plot(PROCS, c_sub['gatherv_speedup'].values, 'o-', color=COLORS['gatherv'], linewidth=2, markersize=6, label=LABELS['gatherv'])
    ax.plot(PROCS, c_sub['hash_speedup'].values, 's-', color=COLORS['hash'], linewidth=2, markersize=6, label=LABELS['hash'])
    ax.plot(PROCS, c_sub['openmp_speedup'].values, '^-', color=COLORS['openmp'], linewidth=2, markersize=6, label=LABELS['openmp'])
    ax.plot(PROCS, PROCS, 'k--', alpha=0.3, label='Ideal')

    ax.set_xlabel('Parallel Units')
    ax.set_ylabel('Speedup')
    ax.set_title(f'{ds.capitalize()} ({gatherv_df[gatherv_df["dataset"]==ds]["file_size_mb"].iloc[0]:.0f} MB)')
    ax.set_xticks(PROCS)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

save_fig(fig, 'optimization_speedup_all_versions.png')


# ============================================================
# Figure 3: Reduce/Merge Time Comparison
# ============================================================
print("Generating optimization_reduce_merge_compare.png ...")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)

for idx, ds in enumerate(DATASETS):
    ax = axes[idx]
    g_sub = gatherv_df[gatherv_df['dataset'] == ds].sort_values('num_processes')
    h_sub = hash_df[hash_df['dataset'] == ds].sort_values('num_processes')
    o_sub = openmp_df[openmp_df['dataset'] == ds].sort_values('num_threads')

    g_merge = g_sub['gather_time'].values + g_sub['merge_time'].values

    ax.plot(PROCS, g_merge, 'o-', color=COLORS['gatherv'], linewidth=2, markersize=6, label='Gatherv (gather+merge)')
    ax.plot(PROCS, h_sub['reduce_time'].values, 's-', color=COLORS['hash'], linewidth=2, markersize=6, label='Hash (reduce)')
    ax.plot(PROCS, o_sub['merge_time'].values, '^-', color=COLORS['openmp'], linewidth=2, markersize=6, label='OpenMP (merge)')

    ax.set_xlabel('Parallel Units')
    ax.set_ylabel('Time (s)')
    ax.set_title(f'{ds.capitalize()} - Merge/Reduce Phase')
    ax.set_xticks(PROCS)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

save_fig(fig, 'optimization_reduce_merge_compare.png')


# ============================================================
# Figure 4: Communication Cost
# ============================================================
print("Generating optimization_communication_cost.png ...")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)

for idx, ds in enumerate(DATASETS):
    ax = axes[idx]
    g_sub = gatherv_df[gatherv_df['dataset'] == ds].sort_values('num_processes')
    h_sub = hash_df[hash_df['dataset'] == ds].sort_values('num_processes')

    g_bytes = g_sub['gather_bytes'].values / 1e6
    h_bytes = h_sub['shuffle_bytes'].values / 1e6

    ax.plot(PROCS, g_bytes, 'o-', color=COLORS['gatherv'], linewidth=2, markersize=6, label='Gatherv gather_bytes')
    ax.plot(PROCS, h_bytes, 's-', color=COLORS['hash'], linewidth=2, markersize=6, label='Hash shuffle_bytes')
    ax.axhline(y=0, color=COLORS['openmp'], linestyle='--', linewidth=2, alpha=0.7, label='OpenMP (no MPI comm)')

    ax.set_xlabel('Parallel Units')
    ax.set_ylabel('Bytes (MB)')
    ax.set_title(f'{ds.capitalize()} - Communication Volume')
    ax.set_xticks(PROCS)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

save_fig(fig, 'optimization_communication_cost.png')


# ============================================================
# Figure 5: Efficiency Comparison
# ============================================================
print("Generating optimization_efficiency_all_versions.png ...")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)

for idx, ds in enumerate(DATASETS):
    ax = axes[idx]
    c_sub = comp_df[comp_df['dataset'] == ds].sort_values('parallel_units')

    ax.plot(PROCS, c_sub['gatherv_efficiency'].values, 'o-', color=COLORS['gatherv'], linewidth=2, markersize=6, label=LABELS['gatherv'])
    ax.plot(PROCS, c_sub['hash_efficiency'].values, 's-', color=COLORS['hash'], linewidth=2, markersize=6, label=LABELS['hash'])
    ax.plot(PROCS, c_sub['openmp_efficiency'].values, '^-', color=COLORS['openmp'], linewidth=2, markersize=6, label=LABELS['openmp'])
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3, label='Ideal')

    ax.set_xlabel('Parallel Units')
    ax.set_ylabel('Efficiency')
    ax.set_title(f'{ds.capitalize()} ({gatherv_df[gatherv_df["dataset"]==ds]["file_size_mb"].iloc[0]:.0f} MB)')
    ax.set_xticks(PROCS)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

save_fig(fig, 'optimization_efficiency_all_versions.png')

print("\nDone. All optimization figures generated.")
