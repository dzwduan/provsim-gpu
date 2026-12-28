# ProvSim

[English](README.md) · 简体中文

ProvSim（Provenance-aware GPU Simulator）是一款单线程、轨迹驱动的 GPU 性能模拟器。它在 CPU 上回放 NVIDIA SASS 指令轨迹，估算内核执行周期，分析 Warp 调度、指令依赖、缓存访问和访存停顿。每个硬件参数都带有来源标签，便于区分实测值与模型假设。

**构建、测试和回放下面的示例都无需 CUDA 或 GPU。** 采集新轨迹时才需要 NVIDIA GPU、CUDA 和 NVBit。

## 运行速度与模拟精度

在 2026 年 8 月 23 日的测试中，ProvSim 相对 Accel-Sim 的**几何平均加速比约为 17 倍**。测试覆盖 5 个 Rodinia 应用，以及 GPT-2 和 BERT 的部分内核。加速比最低为 6.63 倍（GPT-2 的前两个内核），最高为 59.81 倍（Rodinia LUD）。

两个模拟器在同一台主机上依次运行，各自采集轨迹。表中耗时仅统计模拟回放的实际用时，不含轨迹采集和后处理。加速比为 Accel-Sim 耗时除以 ProvSim 耗时。

| 工作负载 | ProvSim（秒） | Accel-Sim（秒） | 加速比 | ProvSim MAPE | Accel-Sim MAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rodinia BFS | 0.46 | 9.70 | 21.09× | 5.66% | 33.03% |
| Rodinia Hotspot | 2.80 | 20.14 | 7.19× | 6.33% | 10.62% |
| Rodinia LUD | 0.16 | 9.57 | 59.81× | 4.20% | 19.94% |
| Rodinia NW | 0.17 | 8.05 | 47.35× | 4.57% | 2.21% |
| Rodinia Pathfinder | 0.10 | 2.31 | 23.10× | 6.36% | 36.26% |
| GPT-2 124M BF16（前 2 个内核） | 0.27 | 1.79 | 6.63× | 12.24% | 14.58% |
| BERT 注意力（3 个内核） | 46.50 | 322.26 | 6.93× | 37.43% | 124.55% |

MAPE 以 RTX 4090 实测周期数为基准，按每次内核启动计算模拟周期数的绝对百分比误差，再取平均值。**Accel-Sim 使用 RTX 3070 的时序配置**，通过本地修改支持 `sm_89` 轨迹。两者模拟的 GPU 型号不同，解读精度差异时需考虑这一限制。

以上数据来自 ProvSim（当时名为 `nvarchsim`，基于 `ec373fe`）与 Accel-Sim（基于 `e6dae74`）的历史版本。测试环境及工作负载范围详见[对比报告](docs/validation/accelsim-comparison-rtx4090-20260823.md)和[逐项数据](docs/validation/accelsim-comparison-rtx4090-20260823.csv)。

## 快速开始

请在仓库根目录执行命令。核心组件需要支持 C++17 的编译器、CMake 3.22 及以上版本、Python 3.9 及以上版本、Bash，以及 LZ4 和 zstd 的开发库。

在 Ubuntu 22.04 及以上版本中，使用 apt 安装依赖。

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake python3 liblz4-dev libzstd-dev
```

在 macOS 上，先安装 Xcode Command Line Tools，再通过 Homebrew 安装其余依赖。

```sh
brew install cmake python lz4 zstd
```

构建 Release 版本并运行可在 CPU 上执行的测试。

```sh
scripts/build-and-test.sh core build
```

脚本会关闭 CUDA 构建，将构建记录写入 `build/provenance.txt`，随后运行 CTest。测试项 `model-gpu-replay-driver` 会生成一份包含两次内核启动的 `sm_89` 合成轨迹。需要重新生成时，执行 `ctest --test-dir build -R '^model-gpu-replay-driver$' --output-on-failure` 即可。

## 检查并回放示例轨迹

检查工具会输出轨迹对应的架构和内存分配元数据。模拟器按顺序读取配置文件，模拟 RTX 4090 的全部 128 个 SM。

```sh
trace=build/tests/model/scratch/replay/full-gpu-pages.nvtrc
build/tools/nvtrc-inspect/nvtrc-inspect \
  --reader v2 --config config/trace_reader.txt "$trace"

build/tools/nvas-sim/nvas-sim \
  --reader v2 --full-gpu \
  --config config/trace_reader.txt \
  --config config/target_rtx4090.txt \
  --config config/memory_structure.txt \
  --config config/memory_latency.txt \
  --config config/sm_core.txt \
  --config config/sm_replay.txt \
  --config config/tensor_pipe.txt \
  --config config/run_sm89_full_gpu.txt \
  --report build/simulation.txt \
  --provenance-list build/parameters.tsv "$trace"

grep -E '^(sim\.finished|sim\.fault\.identifier|gpu\.ctas|gpu\.launches) =' build/simulation.txt
```

最后一条命令应输出以下四行，表示两次内核启动、共 131 个线程块（CTA）已完成回放，模拟器未报告故障。

```text
sim.finished = 1
sim.fault.identifier = none
gpu.ctas = 131
gpu.launches = 2
```

打开 `build/simulation.txt`，查看 `gpu.launch_0.cycles` 就能看到第一个内核的模拟周期数。`build/parameters.tsv` 列出了硬件参数的名称、取值、来源标签及配置文件行号。合成轨迹用于检查回放流程。真机对比数据见 [RTX 4090 工作负载报告](docs/validation/workload-summary-rtx4090.md)。

## 支持的目标

| GPU | 轨迹架构 | 适用范围 |
| --- | --- | --- |
| GeForce RTX 4090 | `sm_89` | 主要真机对比目标，含 128 个 SM |
| A800 | `sm_80` | 功能回放与模拟器吞吐量实验 |
| GeForce RTX 5090 | `sm_120` | 轨迹采集、解码与回放兼容性验证 |

一份轨迹只能包含一种指令架构，且需与所选配置匹配。A800 和 RTX 5090 的时序精度尚未验证。`--full-gpu` 会调度所有内核和线程块。追加 `--modeled-sm-count 1` 可用单个 SM 测试模拟器吞吐量，这类结果不参与精度评估。

## 工作负载与开发

以下命令可在本地列出应用和推理任务。外部程序、输入数据集和模型权重需另行准备。

```sh
python3 scripts/workload-campaign.py list
python3 scripts/inference-campaign.py list
```

- [构建与轨迹采集指南](docs/running.md) 介绍 CUDA、NVBit、目标选择、工作负载运行和远程构建。
- [BERT 轨迹复现指南](reproduce/bert-trace/README.md) 记录了复现实验所需的固定环境。
- [文档索引](docs/README.md) 收录架构设计、参数依据和各阶段验证报告。
- [贡献指南](CONTRIBUTING.md) 说明本地检查方法和参数来源要求。

C++ 库位于 `include/` 和 `src/`，命令行工具位于 `tools/`，模型与工作负载配置位于 `config/`。`tracer/` 和 `microbench/` 存放 CUDA 代码，`tests/` 包含测试与示例数据生成代码。为保持兼容，命令、环境变量和 C++ 标识符沿用原有的 `nvas-`、`NVARCHSIM_` 和 `nvarchsim` 命名。

## 参考文献与许可证

ProvSim 独立实现了以下论文中的部分设计。

- [Need for Speed: Experiences Building a Trustworthy System-Level GPU Simulator](https://research.nvidia.com/publication/2021-02_need-speed-experiences-building-trustworthy-system-level-gpu-simulator) (HPCA 2021)
- [Dissecting and Modeling the Architecture of Modern GPU Cores](https://doi.org/10.1145/3725843.3756041) (MICRO 2025)

ProvSim 采用 [Apache-2.0 许可证](LICENSE)。外部工具、论文和数据集遵循各自的许可条款。
