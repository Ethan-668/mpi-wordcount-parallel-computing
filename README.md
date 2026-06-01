# MPI WordCount Experiment

并行计算课程 - 实验二：WordCount 并行词频统计

## 实验目标

使用 MPI 实现并行词频统计，展示数据并行划分、局部统计和全局归并过程。

## 工程结构

```
├── Makefile
├── src/                  # 源代码
├── scripts/              # 辅助脚本
├── data/sized/           # 正式实验数据
├── results/              # 实验结果
├── figures/              # 图表
└── logs/                 # 运行日志
```

## 编译

```bash
make all      # 编译 serial 和 mpi
make serial   # 仅编译串行版本
make mpi      # 仅编译 MPI 版本
make clean    # 清理
```

## 运行

```bash
./bin/serial_wordcount <input_file>
mpirun -np <N> ./bin/mpi_wordcount <input_file>
```
