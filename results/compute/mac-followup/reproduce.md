# 本机复现

使用 [根目录环境](../../../README.md)。本次在 M5 Pro、64 GiB 统一内存的 Mac mini 上运行，Python 3.12.16、MLX 0.32.5、NumPy 2.5.5、tokenizers 0.23.3。正式计时单独运行，部分补充诊断曾与不计时的续训重叠。原始语料、冻结的同预算 BPE、四个控制行的旧检查点和 6,000 个训练窗口保存在本机，见[数据索引](../../../EXPERIMENTS.md)。代码与原文一律通过 Rust 0.4 或冻结 ByteLevel BPE 处理。Mac 上的模型使用 MLX，主干线性层使用 NVFP4，注意力、归一化、输出头和优化器采用混合精度。

## 评测顺序

1. [已有实验](../mac/reproduce.md)提供 A、D、B、S 的 71 号检查点与 B、S 的 173 号检查点。补齐缺少的 D、A 后，两种子都必须保存四份模型。复现旧检查点仍用 129,736 行。重训命令会覆盖同名 173 号检查点和训练记录。
2. [续文匹配](../../../scripts/mac_continuation.py)和[读法切换](../../../scripts/mac_resolution.py)均只读模型，记录固定样本的来源、逐对概率或预测距离和权重指纹。
3. [计时](../../../scripts/mac_raw_speed.py)用新建的 129,739 行模型，单独进行，避免其他训练影响耗时。五个模型同时驻留，依次进行训练步。只保留完整轮的统计。
4. [继续训练](../../../scripts/mac_extend.py)核验起点权重、训练数据和两套评测样本，用原检查点的行数与参数继续。每个实验臂写一份报告，已完成且脚本和起点匹配的报告会跳过。要重新运行可先将本目录的 extension 文件夹另存。
5. [配对统计](../../../scripts/mac_followup.py)每次读取现有结果重新计算。训练和计时可以分别复现，最终比较需要完整结果。

从仓库根目录运行。第一条训练命令只在缺少两份补测的检查点时需要执行。

```sh
export RAYON_NUM_THREADS=4
.venv/bin/python -m scripts.mac_train D A --steps 300 --batch 8 --seed 173
.venv/bin/python -m scripts.mac_continuation
.venv/bin/python -m scripts.mac_resolution
.venv/bin/python -m scripts.mac_alignment
.venv/bin/python -m scripts.mac_raw_speed
.venv/bin/python -m scripts.mac_width
.venv/bin/python -m scripts.mac_extend
.venv/bin/python -m scripts.mac_padding
.venv/bin/python -m scripts.mac_followup
.venv/bin/python -m unittest discover -s tests
```

## 统计口径

每条统一文本的损失按规范 ID 路径求和，除以 Unicode 码点数，排除 EOS、PAD。续文概率只对固定后缀打分。两组种子复用同一批测试文档。每个种子单独做 5,000 次域内配对重采样，按文档聚类预测损失和粒度切换，按文档对聚类续文选择，按同一原文的耗时之比评估吞吐差异。区间只覆盖抽样变化，不含不同模型初始化、不同机器或训练数据变动。代码文件可能来自同一软件包。

[paired.json](paired.json) 的三元数组依次是点估计、2.5% 和 97.5% 分位。损失差用 bit/码点，粒度切换成本用 bit/下一 ID。准确率差保留 0 到 1 量纲，时间比小于 1 代表分子耗时更短。复现原文需要本机缓存，发布的报告未附带原始语料或模型权重。
