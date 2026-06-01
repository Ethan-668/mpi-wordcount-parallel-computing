# 实验二：WordCount 算法实验

## （一）实验目的

本实验的目标是使用 MPI 实现并行 WordCount 词频统计算法，对大规模英文文本进行并行处理，并通过实验验证并行加速效果。在此基础上，进一步实现优化版本，对比不同全局归并策略和并行模型的性能差异。

具体学习目标包括：

1. 掌握文本数据的并行划分方法，理解按字节划分与行边界对齐的设计思路；
2. 理解局部统计与全局归并的并行计算模式，即各进程独立完成局部词频统计后，通过 MPI 通信将结果汇总进行合并；
3. 学习使用 MPI_Gatherv 处理变长数据的通信方式，理解其与定长 MPI_Gather 的区别；
4. 通过加速比和并行效率的实验分析，理解通信开销、归并瓶颈对并行性能的影响，加深对 Amdahl 定律的认识；
5. 通过实现 MPI Hash Alltoallv 分布式归并优化版本，理解如何消除集中式归并瓶颈；
6. 通过实现 OpenMP 共享内存版本，对比分布式内存模型与共享内存模型在单节点环境下的性能差异。

## （二）设计要求

### 2.1 功能要求

本实验要求实现一个完整的并行词频统计系统，包括：

1. 读取英文文本文件，按照指定分词规则进行分词和词频统计；
2. 实现串行 WordCount baseline，作为正确性验证标准和加速比计算基准；
3. 实现基于 MPI 的并行 WordCount（Gatherv + rank 0 集中归并版本）；
4. 实现 MPI Hash Alltoallv 分布式归并优化版本；
5. 实现 OpenMP 共享内存并行版本；
6. 对 small（5 MB）、medium（50 MB）、large（200 MB）三个规模的数据集进行测试；
7. 分别在 1、2、4、8、16 并行单元下运行各版本；
8. 输出完整词频结果文件、Top-N 高频词文件和性能 CSV；
9. 通过逐词比对验证所有并行版本结果与串行结果的一致性。

### 2.2 实验环境

| 项目 | 配置 |
|------|------|
| 云平台 | 华为云 ECS |
| 操作系统 | Ubuntu 22.04 LTS |
| CPU | 16 vCPUs（8 物理核 × 2 硬件线程） |
| 内存 | 约 32 GB |
| MPI 实现 | OpenMPI 4.1.2 |
| 编译器 | g++ 11.4，C++17 标准 |
| 脚本环境 | Python 3.10.12 |

### 2.3 数据集

数据来源为 enwik9 英文 Wikipedia 文本基准数据。预处理阶段去除了 XML 标签、Wiki 模板、语言链接和参考链接等格式噪声，保留正文中的大小写、标点、数字和换行结构。

| 数据集 | 文件名 | 文件大小 | 总词数 | 不同词数 |
|--------|--------|----------|--------|----------|
| small | small.txt | 5,243,474 bytes（约 5 MB） | 868,035 | 47,915 |
| medium | medium.txt | 52,429,433 bytes（约 50 MB） | 8,660,161 | 156,790 |
| large | large.txt | 209,715,369 bytes（约 200 MB） | 34,803,911 | 343,554 |

### 2.4 分词规则

| 规则 | 说明 |
|------|------|
| 单词组成 | 连续的字母（a-z, A-Z）和数字（0-9） |
| 分隔符 | 所有非字母非数字字符（空格、标点、换行等） |
| 大小写 | 统一转为小写 |
| 停用词 | 不删除 |
| 词干提取 | 不做 |

示例：输入 `Parallel-Computing 2026!`，分词结果为 `parallel`、`computing`、`2026`。

## （三）实验原理

### 3.1 WordCount 基本思想

WordCount 的基本流程为：读取文本 → 分词 → 统计词频 → 排序输出。对于每个输入文本，程序逐字符扫描，将连续的字母和数字识别为一个单词，统计每个单词出现的次数，最终按字典序或频率排序输出结果。

### 3.2 串行 baseline 原理

串行版本将整个文件一次性读入内存，调用统一的分词函数 `count_words` 进行逐字符扫描，使用 `std::unordered_map<std::string, long long>` 作为词频表。哈希表的平均插入和查询复杂度为 O(1)，因此串行版本的整体时间复杂度为 O(n)，其中 n 为文件字节数。

串行版本的 core_time 定义为 read_time + compute_time（不含结果文件写出时间），作为后续计算加速比的基准。

### 3.3 MPI 并行算法总体流程

MPI 并行版本的整体流程如下：

1. **文件划分**：根据文件大小和进程数，计算每个进程负责的字节范围，并调整到行边界；
2. **独立读取**：每个进程独立打开文件，seek 到自己的起始位置，只读取自己负责的文本块；
3. **局部统计**：每个进程调用共用的 `count_words` 函数，对本地文本块进行词频统计；
4. **序列化**：每个进程将局部词频表序列化为 `word\tcount\n` 格式的字符串；
5. **Gatherv 收集**：通过 MPI_Gatherv 将所有进程的序列化数据收集到 rank 0；
6. **全局归并**：rank 0 对收到的数据进行反序列化，将各进程的词频累加合并为全局词频表；
7. **输出结果**：rank 0 输出完整词频文件和 Top-N 高频词文件。

### 3.4 按字节划分与行边界对齐

#### 基础划分

每个进程的初始字节范围按以下公式计算：

```
raw_start = file_size × rank / nprocs
raw_end   = file_size × (rank + 1) / nprocs
```

这种划分保证各进程处理的字节数接近相等，实现负载均衡。

#### 行边界对齐

纯字节划分可能将一个单词切断在两个进程的边界上。为解决这一问题，采用行边界对齐策略：

- 对于非 rank 0 的进程：从 raw_start 位置向后扫描，找到第一个换行符 `\n`，取其后一字节作为 adjusted_start；
- 对于非最后一个 rank 的进程：从 raw_end 位置向后扫描，找到第一个换行符 `\n`，取其后一字节作为 adjusted_end；
- rank 0 的 adjusted_start 固定为 0；
- 最后一个 rank 的 adjusted_end 固定为 file_size。

关键性质：rank i 的 adjusted_end 和 rank i+1 的 adjusted_start 都从同一个 raw offset（即 `file_size × (i+1) / nprocs`）出发寻找换行符，因此两者的值相同，保证了相邻进程的文本块无缝衔接，既不会漏读也不会重读。

#### 空块处理

如果某个进程的 adjusted_start >= adjusted_end（可能在进程数远大于文件行数时出现），则该进程不读取文件，局部词频表为空，但仍参与后续的集合通信。

### 3.5 为什么不用 rank 0 读全文再 Scatter

另一种常见方案是由 rank 0 读取整个文件，再通过 MPI_Scatter 或 MPI_Scatterv 分发给各进程。本实验没有采用这种方案，原因如下：

1. rank 0 需要分配整个文件大小的内存缓冲区，对于 200 MB 文件会造成内存压力；
2. rank 0 的读取时间无法被并行化，成为 I/O 瓶颈；
3. Scatter 分发 200 MB 数据本身就需要可观的通信时间；
4. 每个进程独立 seek 读取可以利用操作系统的页缓存，多进程并发 I/O 在实践中效率更高。

### 3.6 局部统计

每个进程使用 `std::unordered_map<std::string, long long>` 存储局部词频。选择哈希表的原因是：

- 词频统计的核心操作是 `freq[word]++`，哈希表的平均插入和查询复杂度为 O(1)；
- 相比 `std::map`（基于红黑树，O(log n)），在大量插入场景下性能更优；
- 通过 `reserve` 预分配桶数，可以减少 rehash 开销。

### 3.7 全局归并

MPI 没有原生的"归约两个哈希表"操作，因此需要将局部词频表转换为可通信的字节流。本实验的归并方案为：

1. **序列化**：每个进程将局部 map 序列化为 `word\tcount\n` 格式的字符串。这种文本格式解析简单、调试方便；
2. **收集长度**：通过 MPI_Gather 将各进程的序列化数据长度收集到 rank 0；
3. **Gatherv 收集数据**：rank 0 根据各进程的数据长度计算位移数组，通过 MPI_Gatherv 收集所有序列化数据；
4. **反序列化合并**：rank 0 逐行解析收到的数据，对每个 `word\tcount` 对执行 `global_freq[word] += count`。

由于各进程的局部词汇量不同，序列化后的数据长度也不同，因此必须使用支持变长数据的 MPI_Gatherv 而非定长的 MPI_Gather。

### 3.8 计时与性能指标

程序记录以下分阶段计时：

| 指标 | 含义 |
|------|------|
| read_time | 文件读取耗时 |
| compute_time | 调用 count_words 进行词频统计的耗时 |
| serialize_time | 局部词频表序列化耗时 |
| gather_time | MPI_Gatherv 通信耗时 |
| merge_time | rank 0 反序列化与合并耗时 |
| total_time | 核心流程总耗时 |

各阶段之间插入 MPI_Barrier 同步，计时取所有进程的最大值，确保反映实际的并行执行时间。

性能指标定义：

- **加速比**：speedup = serial_time / parallel_total_time，其中 serial_time 为串行程序的 core_time（read_time + compute_time）
- **并行效率**：efficiency = speedup / num_processes

### 3.9 优化版本设计

#### 3.9.1 原 Gatherv 版本的瓶颈

基础 MPI 版本采用 Gatherv + rank 0 集中归并的方案。实验数据表明，当进程数增加到 16 时，rank 0 的 merge_time 已成为核心阶段中耗时最长的部分（large 数据集 np=16 时 merge_time = 0.268 s，占 core_time 的 53%）。这是因为：

1. 所有进程的局部词频表中存在大量重复词（如 the、of、and 等高频词每个进程都会统计到），进程越多，gather_bytes 越大；
2. 所有反序列化和哈希表合并工作都集中在 rank 0 一个进程上，无法并行化；
3. 文本格式序列化/反序列化本身有字符串解析和数值转换的 CPU 开销。

#### 3.9.2 MPI Hash Alltoallv 分布式归并优化

为消除 rank 0 集中归并瓶颈，设计了基于哈希分区的分布式归并方案。核心思想是：将全局词频表按 `hash(word) % P` 分成 P 个分区，每个进程只负责归并自己分区内的词频，从而将归并工作从 1 个进程扩展到 P 个进程并行完成。

算法流程：

1. **文件划分与局部统计**：与基础版本相同，按字节划分 + 行边界对齐，每进程独立 seek 读取并调用 count_words；
2. **Hash Partition**：每个进程对 local_freq 中的每个词计算 `owner = hash(word) % nprocs`，将词频项放入对应的 send bucket；
3. **二进制序列化**：每个 bucket 中的词频项按二进制格式编码：`[uint32_t word_len][word_len bytes word][int64_t count]`，避免文本格式的字符串转换开销；
4. **MPI_Alltoallv 交换**：先通过 MPI_Alltoall 交换各 bucket 的字节数，再通过 MPI_Alltoallv 完成变长字节流的全对全交换；
5. **Distributed Reduce**：每个进程反序列化收到的数据，对 `owned_global_freq[word] += count` 进行归并。此时每个进程负责 `hash(word) % P == rank` 的全局词频分区；
6. **结果收集**：为生成完整输出文件，各进程将 owned_global_freq 序列化为文本格式，通过 MPI_Gatherv 收集到 rank 0，rank 0 进行全局字典序排序后输出。

关键设计决策：

- 使用二进制序列化而非文本格式，省去 `std::to_string` 和 `std::stoll` 的转换开销；
- 使用 MPI_Alltoallv（全对全通信）而非 MPI_Gatherv（多对一通信），将通信负载分散到所有进程；
- core_time 定义为 `read_time + compute_time + partition_time + shuffle_time + reduce_time`，不包含最终为生成单文件结果而进行的完整结果收集和文件输出时间，以准确反映分布式归并算法本身的性能。

#### 3.9.3 OpenMP 共享内存优化版

作为对照，实现了基于 OpenMP 的共享内存并行版本。该版本不使用 MPI 消息通信，而是利用多线程共享地址空间的特性，直接在内存中完成归并。

算法流程：

1. **读取**：主线程将整个文件一次性读入内存缓冲区；
2. **划分**：按字节范围将缓冲区划分给 num_threads 个线程，每个线程的边界调整到单词边界（向后跳过当前正在进行的单词），保证不漏读、不重读；
3. **并行统计**：每个线程使用自己的 `thread-local unordered_map` 调用 count_words，无锁竞争；
4. **两阶段并行归并**：
   - Phase 1：每个线程将自己的 local_map 按 `hash(word) % P` 分成 P 个 bucket；
   - Phase 2：每个线程只合并属于自己分区的所有 bucket（来自所有线程），得到自己负责的全局词频分区；
5. **输出**：收集所有分区，按字典序排序后输出完整词频文件。

OpenMP 版本的优势在于完全消除了 MPI 序列化和网络通信开销，但仍然需要线程同步和共享内存归并。其 core_time 定义为 `read_time + compute_time + merge_time`。

## （四）实验（仿真）结果

### 4.1 正确性验证

对 3 个数据集 × 5 种进程数 = 15 组实验，将 MPI 并行输出的完整词频文件与串行 baseline 输出进行逐词比对。验证方法为：两个文件均按 word 字典序排列，使用 Python 脚本逐行比较每个单词及其计数值。

| 数据集 | np=1 | np=2 | np=4 | np=8 | np=16 |
|--------|------|------|------|------|-------|
| small | PASS | PASS | PASS | PASS | PASS |
| medium | PASS | PASS | PASS | PASS | PASS |
| large | PASS | PASS | PASS | PASS | PASS |

15 组实验全部通过正确性验证，说明按字节划分 + 行边界对齐的方案在所有测试条件下都能保证结果的完全正确。

### 4.2 高频词统计结果

以 large 数据集为例，Top-20 高频词如下图所示：

【插入图 1：wordcount_top_words.png —— Top-20 高频词统计图】

Top-5 高频词为 the（2,569,747 次）、of（1,313,917 次）、and（969,331 次）、in（885,272 次）、to（783,909 次），符合英文文本的 Zipf 分布规律，验证了数据集为真实英文文本且分词规则工作正常。

### 4.3 运行时间结果

【插入图 2：wordcount_runtime.png —— 运行时间随进程数变化图】

图 2 展示了三个数据集在不同进程数下的总运行时间。可以观察到：large 数据集的运行时间从 3.37 s（np=1）下降到 0.79 s（np=16），下降幅度最为显著；small 数据集在 np=4 之后运行时间基本持平。

### 4.4 加速比结果

【插入图 3：wordcount_speedup.png —— 加速比图】

图 3 展示了实际加速比与理想加速比（y = P）的对比。

| 数据集 | np=1 | np=2 | np=4 | np=8 | np=16 |
|--------|------|------|------|------|-------|
| small | 0.88 | 1.61 | 2.29 | 2.58 | 2.51 |
| medium | 0.87 | 1.59 | 2.70 | 3.82 | 4.80 |
| large | 0.83 | 1.62 | 2.99 | 4.09 | 5.12 |

主要观察：
- large 数据集在 16 进程下达到最大加速比 5.12×；
- medium 数据集 16 进程加速比为 4.80×；
- small 数据集最高加速比约 2.58×（np=8），之后趋于饱和；
- 数据规模越大，并行加速效果越明显。

### 4.5 并行效率结果

【插入图 4：wordcount_efficiency.png —— 并行效率图】

| 数据集 | np=2 | np=4 | np=8 | np=16 |
|--------|------|------|------|-------|
| small | 0.80 | 0.57 | 0.32 | 0.16 |
| medium | 0.79 | 0.67 | 0.48 | 0.30 |
| large | 0.81 | 0.75 | 0.51 | 0.32 |

所有数据集的并行效率都随进程数增加而下降，其中 large 数据集下降最慢，在 np=4 时仍保持 0.75 的较高效率。

### 4.6 双优化实验结果

在基础 MPI Gatherv 版本的基础上，进一步实现了 MPI Hash Alltoallv 分布式归并版本和 OpenMP 共享内存版本。两个优化版本均在 small / medium / large × 1 / 2 / 4 / 8 / 16 共 15 组配置下进行了测试，与串行 baseline 逐词比对全部 PASS（双优化实验共 30 组 correctness 全部通过）。

【插入图 7：optimization_runtime_all_versions.png —— 三版本运行时间对比图】

图 7 展示了三个版本在不同数据集和并行单元数下的 core_time 对比。可以观察到 MPI Hash Alltoallv 版本在所有并行单元数 ≥ 4 的场景下均为最快。

【插入图 8：optimization_speedup_all_versions.png —— 三版本加速比对比图】

图 8 展示了三个版本的加速比对比。三版本主要加速比数据如下：

| 数据集 | 并行单元 | Gatherv | Hash Alltoallv | OpenMP |
|--------|-------:|--------:|---------------:|-------:|
| small | 1 | 0.88 | 0.89 | 0.86 |
| small | 2 | 1.61 | 1.77 | 1.48 |
| small | 4 | 2.29 | 3.33 | 2.28 |
| small | 8 | 2.58 | 5.58 | 3.15 |
| small | 16 | 2.51 | 7.20 | 2.33 |
| medium | 1 | 0.87 | 0.83 | 0.81 |
| medium | 2 | 1.59 | 1.71 | 1.52 |
| medium | 4 | 2.70 | 3.27 | 2.59 |
| medium | 8 | 3.82 | 6.47 | 4.21 |
| medium | 16 | 4.80 | 12.42 | 4.63 |
| large | 1 | 0.83 | 0.82 | 0.81 |
| large | 2 | 1.62 | 1.65 | 1.52 |
| large | 4 | 2.99 | 3.36 | 2.74 |
| large | 8 | 4.09 | 6.79 | 4.73 |
| large | 16 | 5.12 | 11.61 | 5.82 |

主要观察：

- MPI Hash Alltoallv 版本最大 speedup 为 12.42×，出现在 medium 数据集 16 进程；
- OpenMP 版本在 large 数据集 16 线程时达到 5.82×，略优于 Gatherv baseline 的 5.12×；
- Hash 版本相比 Gatherv baseline 的最大提升比为 2.87×（small, np=16）；
- 在并行单元数 = 1 时，三个版本均略慢于纯串行 baseline，因为都有额外的框架开销。

## （五）结果分析与心得体会

### 5.1 分阶段耗时分析

【插入图 5：wordcount_time_breakdown.png —— Large 数据集分阶段耗时堆叠图】

图 5 以堆叠柱状图展示了 large 数据集在不同进程数下各阶段的耗时。可以观察到：

- compute_time 随进程数增加而显著下降（从 2.91 s 降到 0.21 s），体现了数据并行的加速效果；
- merge_time 随进程数增加而持续增长（从 0.06 s 增长到 0.27 s），逐渐成为主要耗时阶段；
- read_time 和 serialize_time 占比较小，不是主要瓶颈；
- np=16 时，merge_time 已成为核心阶段中耗时最长的部分，说明 rank 0 集中式归并逐渐成为瓶颈。

### 5.2 通信与计算 trade-off

【插入图 6：wordcount_comm_vs_compute.png —— 计算与通信耗时对比图】

图 6 将 compute_time 和 communication_time（gather_time + merge_time）画在同一坐标系中。可以观察到：

- compute_time 随进程数增加而下降；
- communication_time 随进程数增加而上升；
- large 数据集在 np=8 附近，两者接近相等。

这体现了并行计算中的核心矛盾：增加进程数可以降低计算时间，但同时增加了通信和归并开销。存在一个最优进程数，使得总时间最小。

### 5.3 为什么 large 数据集加速效果最好

large 数据集的串行 core_time 为 2.61 s，其中 compute_time 占绝大部分。根据 Amdahl 定律，可并行化部分占比越大，理论加速比上限越高。large 数据集的计算量充足，即使在 16 进程时通信和归并开销增长到 0.28 s，相对于原始计算量仍然可控，因此能获得较好的加速效果。

### 5.4 为什么 small 数据集在 8 进程后饱和

small 数据集的串行 compute_time 仅约 0.058 s。当进程数增加到 8 时，compute_time 已降到约 0.007 s，而 merge_time 达到约 0.015 s，已经超过 compute_time 本身。此时继续增加进程数，compute_time 的进一步下降已无法弥补通信和归并开销的增长，因此加速比趋于饱和甚至略有下降。

### 5.5 为什么 MPI 单进程比串行慢

MPI np=1 的加速比均小于 1（small 0.88、medium 0.87、large 0.83），即比纯串行版本更慢。这是因为 MPI 版本即使只有一个进程，仍然需要执行序列化、Gatherv 调用、反序列化和归并等额外步骤，这些开销在串行版本中不存在。

### 5.6 为什么 16 进程效率下降

16 进程时效率下降的原因是多方面的：

1. **超线程竞争**：实验服务器为 8 物理核 × 2 硬件线程，16 进程运行时每对进程共享物理核的执行单元，compute 阶段的实际吞吐量不到物理核数的两倍；
2. **gather_bytes 增长**：各进程的局部词表中存在大量重复词（如 the、of、and 等高频词每个进程都会统计到），进程越多，重复传输的词条越多。large 数据集的 gather_bytes 从 np=1 的 3.80 MB 增长到 np=16 的 13.06 MB；
3. **merge_time 增长**：rank 0 需要反序列化并合并 16 份局部词频表，工作量随进程数增加而增大。

### 5.7 与矩阵计算实验的差异

| 维度 | 矩阵计算实验 | WordCount 实验 |
|------|-------------|---------------|
| 数据结构 | 规则二维数组 | 非结构化文本 |
| 划分方式 | 按行均匀划分 | 按字节划分 + 行边界对齐 |
| 通信数据量 | 固定大小，可预测 | 变长，取决于局部词汇量 |
| 通信原语 | MPI_Scatter / MPI_Gather | MPI_Gatherv（变长） |
| 归并方式 | 简单拼接 | 哈希表合并 |
| 计算密度 | 高（矩阵乘法 O(n³)） | 低（线性扫描 O(n)） |
| 负载均衡 | 天然均衡 | 近似均衡（字节均匀但词数略有差异） |

WordCount 实验更能体现非结构化数据并行处理的特点：数据划分需要考虑边界正确性，通信量不可预测，归并过程复杂度较高。

### 5.8 扩展优化实验：不同全局归并策略对比

#### 5.8.1 Hash Alltoallv 为什么能显著降低归并时间

【插入图 9：optimization_reduce_merge_compare.png —— 归并/Reduce 时间对比图】

图 9 对比了三个版本的归并阶段耗时。以 large 数据集 np=16 为例：

| 版本 | 归并阶段耗时 |
|------|-------------|
| Gatherv baseline（gather + merge） | 0.284 s |
| Hash Alltoallv（reduce） | 0.008 s |
| OpenMP（merge） | 0.112 s |

Hash 版本的 reduce_time 相比 Gatherv 的 gather+merge 下降了 97%。原因在于：

1. Gatherv 版本中，rank 0 需要独自反序列化并合并 16 份局部词频表，工作量为 O(P × V_local)；
2. Hash 版本中，每个进程只负责全局词表的 1/P，归并工作量为 O(V_local)，且 P 个进程并行执行；
3. 二进制序列化避免了文本格式的字符串解析和数值转换开销。

#### 5.8.2 为什么 Hash 版本通信量更大但仍然更快

【插入图 10：optimization_communication_cost.png —— 通信量对比图】

图 10 展示了两个 MPI 版本的通信数据量对比。Hash 版本的 shuffle_bytes 始终大于 Gatherv 版本的 gather_bytes：

| 数据集 | np=16 Gatherv gather_bytes | np=16 Hash shuffle_bytes |
|--------|---------------------------|--------------------------|
| small | 1.51 MB | 2.83 MB |
| medium | 5.98 MB | 10.95 MB |
| large | 13.06 MB | 23.71 MB |

Hash 版本通信量约为 Gatherv 的 1.8 倍，但总体性能反而更快。这是因为：

1. Gatherv 是 P→1 的集中式通信，所有数据汇聚到 rank 0，rank 0 的接收带宽成为瓶颈；
2. Alltoallv 是 P→P 的分布式通信，每个进程同时发送和接收，通信负载分散到所有进程；
3. 在单节点共享内存环境下，Alltoallv 的实际通信时间与 Gatherv 相近（large np=16：Gatherv gather_time = 0.016 s，Hash shuffle_time ≈ 0.016 s）；
4. 真正的性能差异来自归并阶段：Gatherv 的 merge 是串行的，Hash 的 reduce 是并行的。

结论：优化的关键不是减少通信量，而是消除集中式归并瓶颈，将通信和归并分散到所有进程。

#### 5.8.3 为什么 OpenMP 虽然没有 MPI 通信却不一定最快

OpenMP 版本完全消除了 MPI 序列化和网络通信开销（通信量为 0），但在本实验环境下整体性能不如 MPI Hash Alltoallv 版本。原因包括：

1. **I/O 模式差异**：OpenMP 版本由主线程读取整个文件，而 MPI 版本各进程并行 seek 读取各自的文本块，后者可以更好地利用操作系统页缓存；
2. **归并开销**：OpenMP 的两阶段并行归并虽然比串行归并快，但仍涉及大量内存分配（Phase 1 中每个线程创建 P 个 bucket vector）和哈希计算；
3. **超线程竞争**：16 线程时，每对线程共享物理核的 L1/L2 缓存和执行单元，哈希表操作的随机内存访问模式导致缓存命中率下降；
4. **NUMA 效应**：虽然本实验服务器为单 socket，但大量线程同时访问共享内存时仍存在内存带宽竞争。

#### 5.8.4 三种方案的适用场景

| 方案 | 适用场景 | 优势 | 局限 |
|------|---------|------|------|
| MPI Gatherv + rank 0 归并 | 进程数少、词表小 | 实现简单，通信量小 | rank 0 归并成为瓶颈 |
| MPI Hash Alltoallv | 进程数多、词表大 | 归并完全并行化，可扩展性好 | 通信量较大，实现复杂 |
| OpenMP 共享内存 | 单节点、线程数适中 | 无序列化/通信开销 | 受限于内存带宽和缓存竞争 |

在本实验的数据规模和测试环境下（单节点、8 物理核、5-200 MB 文件），MPI Hash Alltoallv 版本在并行单元数较多时表现最好。

【插入图 11：optimization_efficiency_all_versions.png —— 三版本并行效率对比图】

图 11 展示了三个版本的并行效率随并行单元数的变化。Hash 版本在 large 数据集 np=8 时仍保持 0.85 的高效率，显著优于 Gatherv 的 0.51 和 OpenMP 的 0.59。

### 5.9 心得体会

通过本实验，我认识到并行程序并不是进程越多越快。对于 WordCount 这类非结构化文本处理任务，数据划分方式、边界处理策略、通信量和归并方案都会直接影响最终性能。

本实验不仅完成了基础并行 WordCount，还通过分阶段计时精确定位到集中式归并瓶颈，并进一步实现了基于哈希分区的分布式归并优化版本（MPI Hash Alltoallv）。同时，对比 OpenMP 共享内存版本后可以看出，并行程序性能不仅取决于是否减少通信，还取决于数据读取方式、归并策略、内存访问模式和硬件资源利用方式。

实验中几个关键设计决策值得总结：

1. 按字节划分 + 行边界对齐是一种简洁有效的文本并行划分方法，只需 O(1) 计算即可确定划分点，且负载均衡效果良好；
2. 每个进程独立 seek 读取避免了 rank 0 集中式 I/O 的瓶颈；
3. 逐词比对的正确性验证比仅看 Top Words 更加严格可靠；
4. 分阶段计时能够精确定位性能瓶颈，为后续优化提供方向；
5. 优化的关键在于识别串行瓶颈并将其并行化，而非简单地增加进程数；
6. 通信量增大不一定导致性能下降，关键是通信和计算的并行度是否提高；
7. 不同并行模型（MPI 分布式内存 vs OpenMP 共享内存）各有优劣，需要根据具体硬件环境和数据规模选择。

进一步改进方向包括：

1. **MPI + OpenMP 混合并行**：节点间使用 MPI 通信，节点内使用 OpenMP 多线程，结合两者优势；
2. **MPI-IO**：使用 MPI_File_read_at 进行集合 I/O，进一步优化多进程并发读取；
3. **更大规模测试**：在多节点集群上测试 Hash Alltoallv 版本的可扩展性，验证其在真正分布式环境下的优势。

## （六）附录：实验源代码

由于代码较长，附录仅列出核心代码片段。完整工程保存在 `/root/mpi_wordcount_experiment`。

### 附录 A：分词函数（wordcount_common.cpp）

```cpp
#include "wordcount_common.h"
#include <cctype>

void count_words(const char* text, size_t length,
                 std::unordered_map<std::string, long long>& freq) {
    std::string word;
    for (size_t i = 0; i < length; ++i) {
        unsigned char ch = static_cast<unsigned char>(text[i]);
        if (std::isalnum(ch)) {
            word += static_cast<char>(std::tolower(ch));
        } else {
            if (!word.empty()) {
                ++freq[word];
                word.clear();
            }
        }
    }
    if (!word.empty()) {
        ++freq[word];
    }
}
```

### 附录 B：文件划分与行边界对齐（mpi_wordcount.cpp 片段）

```cpp
// 从 offset 位置向后找第一个换行符，返回其后一字节的位置
static int64_t find_line_start_after(const char* filepath,
                                     int64_t offset, int64_t file_size) {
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

// 计算划分边界
int64_t raw_start = file_size * rank / nprocs;
int64_t raw_end   = file_size * (rank + 1) / nprocs;

int64_t adjusted_start = (rank == 0) ? 0 :
    find_line_start_after(input_file, raw_start, file_size);
int64_t adjusted_end = (rank == nprocs - 1) ? file_size :
    find_line_start_after(input_file, raw_end, file_size);
```

### 附录 C：序列化与 MPI_Gatherv（mpi_wordcount.cpp 片段）

```cpp
// 序列化局部词频表
static std::string serialize_freq(
        const std::unordered_map<std::string, long long>& freq) {
    std::string result;
    result.reserve(freq.size() * 16);
    for (const auto& [word, count] : freq) {
        result += word;
        result += '\t';
        result += std::to_string(count);
        result += '\n';
    }
    return result;
}

// Gatherv 收集变长数据
int local_ser_size = static_cast<int>(serialized.size());
std::vector<int> recvcounts;
if (rank == 0) recvcounts.resize(nprocs);
MPI_Gather(&local_ser_size, 1, MPI_INT,
           recvcounts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

std::vector<int> displs;
if (rank == 0) {
    displs.resize(nprocs);
    displs[0] = 0;
    for (int i = 1; i < nprocs; ++i)
        displs[i] = displs[i-1] + recvcounts[i-1];
    recv_buffer.resize(gather_bytes_total);
}
MPI_Gatherv(serialized.data(), local_ser_size, MPI_CHAR,
            recv_buffer.data(), recvcounts.data(), displs.data(),
            MPI_CHAR, 0, MPI_COMM_WORLD);
```

### 附录 D：全局归并（mpi_wordcount.cpp 片段）

```cpp
// 反序列化并合并到全局词频表
static void deserialize_and_merge(const char* data, size_t length,
        std::unordered_map<std::string, long long>& global_freq) {
    size_t i = 0;
    while (i < length) {
        size_t tab_pos = i;
        while (tab_pos < length && data[tab_pos] != '\t') ++tab_pos;
        if (tab_pos >= length) break;
        std::string word(data + i, tab_pos - i);

        size_t nl_pos = tab_pos + 1;
        while (nl_pos < length && data[nl_pos] != '\n') ++nl_pos;
        long long count = std::stoll(
            std::string(data + tab_pos + 1, nl_pos - tab_pos - 1));

        global_freq[word] += count;
        i = nl_pos + 1;
    }
}

// rank 0 合并所有进程的数据
for (int i = 0; i < nprocs; ++i) {
    const char* chunk = recv_buffer.data() + displs[i];
    size_t chunk_len = static_cast<size_t>(recvcounts[i]);
    deserialize_and_merge(chunk, chunk_len, global_freq);
}
```

### 附录 E：Hash Partition 与二进制序列化（mpi_wordcount_hash.cpp 片段）

```cpp
// 二进制序列化：[uint32_t word_len][word bytes][int64_t count]
static void bin_serialize(std::vector<char>& buf,
                          const std::string& word, long long count) {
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

// Hash Partition：按 hash(word) % nprocs 分桶
std::hash<std::string> hasher;
std::vector<std::vector<char>> send_buffers(nprocs);
for (const auto& [word, count] : local_freq) {
    int owner = static_cast<int>(hasher(word) % static_cast<size_t>(nprocs));
    bin_serialize(send_buffers[owner], word, count);
}
```

### 附录 F：MPI_Alltoallv 与 Distributed Reduce（mpi_wordcount_hash.cpp 片段）

```cpp
// 交换各 bucket 的字节数
std::vector<int> send_counts(nprocs), recv_counts(nprocs);
for (int i = 0; i < nprocs; ++i)
    send_counts[i] = static_cast<int>(send_buffers[i].size());
MPI_Alltoall(send_counts.data(), 1, MPI_INT,
             recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

// 计算位移，拼接发送缓冲区
std::vector<int> send_displs(nprocs), recv_displs(nprocs);
send_displs[0] = recv_displs[0] = 0;
for (int i = 1; i < nprocs; ++i) {
    send_displs[i] = send_displs[i-1] + send_counts[i-1];
    recv_displs[i] = recv_displs[i-1] + recv_counts[i-1];
}

// Alltoallv 交换变长字节流
MPI_Alltoallv(send_flat.data(), send_counts.data(),
              send_displs.data(), MPI_CHAR,
              recv_flat.data(), recv_counts.data(),
              recv_displs.data(), MPI_CHAR, MPI_COMM_WORLD);

// Distributed Reduce：每个进程只归并自己负责的分区
std::unordered_map<std::string, long long> owned_freq;
bin_deserialize_merge(recv_flat.data(), recv_flat.size(), owned_freq);
```

### 附录 G：OpenMP 两阶段并行归并（openmp_wordcount.cpp 片段）

```cpp
// Phase 1：每个线程将自己的 local_map 按 hash 分成 P 个 bucket
#pragma omp parallel
{
    int tid = omp_get_thread_num();
    partitioned[tid].resize(num_partitions);
    for (auto& [word, count] : local_maps[tid]) {
        int owner = static_cast<int>(
            hasher(word) % static_cast<size_t>(num_partitions));
        partitioned[tid][owner].emplace_back(std::move(word), count);
    }
}

// Phase 2：每个线程只合并属于自己分区的所有 bucket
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
```
