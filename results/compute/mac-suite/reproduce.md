# 如何回放

在项目根目录使用 Apple Silicon 的 MLX 环境。实测为 M5 Pro 64 GiB，Python 3.12、MLX 0.32.5 和本机的 Rust 扩展。训练没有调用在线服务。词表和控制行由 Rust 提供，矩阵是已经过原文回放的 [Mac 配对窗口](../mac-data.json)，不会重新拟合词表。需要本机的 `runs/mac-preflight/{train,dev,test}.npz`、同目录的三份 `*-sources.json`、`runs/boundary/covered-bpe.json` 和 `runs/budget/corpus/test.jsonl`。公开的报告不含这些本地原文和权重。完整复跑建议预留 65 GB 可用空间。

## 已有记录

历史报告保留实验时的脚本指纹。项目更名后，[兼容性检查](../../../scripts/suite_compat.py) 只接受此次改名对应的三份脚本的确切版本，仍核对数据、参数和预测值。本地保留 100M 主对照的两组种子及优化器状态。学习率扫描、密集打包、跨规模验证和重复运行保留了逐步记录，重新生成权重需从头训练。

## 训练与汇总

```sh
.venv/bin/python -m unittest discover -s tests
caffeinate -i .venv/bin/python -u -m scripts.suite_train check main rates scale packed
.venv/bin/python -m scripts.suite_forecast
caffeinate -i .venv/bin/python -u -m scripts.suite_train holdout
.venv/bin/python -m scripts.suite_report
caffeinate -i .venv/bin/python -u -m scripts.suite_checks
```

[训练器](../../../scripts/suite_train.py) 按阶段顺序执行。每个配置名由参数规模、分支、种子、参考步数和学习率倍数组成。打包训练附加 packed 后缀。实际步数以记录中的 seconds 长度为准。每个 JSON 中有完整的损失、梯度范数、学习率、用时以及各次评测。大模型使用等计算进度，所以文件名里的 750 仅表示 100M 的参考日程。

- 已完成且配置与代码指纹一致的运行会跳过。训练中的运行从 `runs/mac-suite/` 下最近一个完整的 safetensors 检查点恢复。每次原子替换该配置的上一个存档，保留模型、AdamW 一二阶矩、更新计数、学习率与报告。输入没有在线随机打乱，也没有 dropout。增强由种子和冻结数据预先生成，恢复时重算后按更新计数定位。要独立重训请在新的工作副本中只保留此目录的 protocol.md 和 checks.md，使用新的空输出目录 `runs/mac-suite/`，保留上述输入文件。不要把已有的预测或报告当成一次新的复现。
- [外推脚本](../../../scripts/suite_forecast.py) 在训练 494M 前锁定 39M、100M 和 201M 的 dev 测量与两种预测。已有 494M 记录且缺失原始预测会拒绝注册。最高预算没有 39M，线性拟合只有两个输入点。所有预算来自同一学习曲线，相关性很强。
- [主汇总](../../../scripts/suite_report.py) 只依赖已完成的原始 JSON 与本地输入，不需要权重。[补充检查](../../../scripts/suite_checks.py) 顺序执行额外的 BPE 增强与同种子复跑，再汇总。重复分支使用独立的 repeat 子目录。三份汇总分别是 [summary.json](summary.json)、[paired.json](paired.json)、[checks.json](checks.json)。
- [验证恢复](resume.json) 检查 39M 从第 1 步恢复时所有张量逐个相等，再与不中断的第 2 步对比。第二步最大绝对差必须低于 1e-7。GPU 梯度累加可能受顺序影响，短程检查不保证 750 步位级一致。
- [输入增强](../../../scripts/suite_data.py) 只拆解能由直接字符 ID 完整还原、且不超出原宽度的位置。一个词片的首个预测目标保持原样，展开内部的标签置为 PAD，末字再预测下一原始 ID。两边都对每行检查原文可逆和非 PAD 标签序列逐个相等。常规评测一律按规范切分。[打包训练](../../../scripts/suite_packed.py) 去除目标为 PAD 的输入目标对，把其余监督对顺序排入 128 列。窗口末位预测 EOS，后一窗口以 BOS 预测首个 ID。不会增加 EOS 到 BOS 的目标。块内跨窗口不屏蔽注意力。
- [任务评分](../../../scripts/suite_tasks.py) 的续文边际为正确配对与交叉配对的条件对数概率和之差。算术每题比较相差 1 的两个单 ID 数字答案，相邻题正确选项相反。正确率平局给半分，边际越大越好。二选一 NLL 为各题 log(1 + exp(−边际)) 的平均值，越低越好。均匀二选一的 NLL 约 0.693，长续文的分数尤其受置信度影响。算术近于随机时不据此选择架构。
- 区间按各域独立进行 5000 次配对重采样，取 2.5% 和 97.5% 分位点。BPC 与展开测试按原始文档聚类，续文按文档对，算术按共享候选答案的相邻两题聚类。比较顺序均为左减右。测试用 192 个窗口、91 篇来源文档。展开试验为 382 处，覆盖 320 种共享词片。多个检验未做多重比较校正。
