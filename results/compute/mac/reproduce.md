# 本机复现

在仓库根目录的 Python 3.12 研究环境运行。实验使用 MLX 0.32.5、M5 Pro 16 核 GPU、64 GiB 统一内存。需要本地保留的 runs/budget/corpus 三个分区和 runs/boundary/covered-bpe.json。[语料及词表指纹](../mac-data.json)用于核对版本。以下命令重新生成本轮同名结果和检查点，模型文件留在 runs/mac-preflight。

当前脚本通过 [Rust 扩展](../../../rust/README.md) 编码，按[根目录说明](../../../README.md)安装。旧检查点沿用四个控制 ID。迁移后，训练、开发、测试三个分区的 6,384 个窗口及来源索引与原文件逐字节一致。四个已训练模型的回放数值与旧报告一致。

## 自然文本与单字读出

```sh
.venv/bin/python -m scripts.mac_natural
.venv/bin/python -m scripts.mac_bpe_parts
.venv/bin/python -m scripts.mac_train B S P A D --steps 300 --batch 8 --seed 71
.venv/bin/python -m scripts.mac_linear --seed 71
```

每个窗口先取原文，分别编码，两边都能容纳才定稿。每连续三条来自中文维基、英文网页和 Python 各一条，内部顺序随机。每臂前 2,400 段训练，192 段评估来自 91 份留出文档。训练段落末尾加边界 EOS，评估每码点损失去掉 EOS 和 PAD。词表拟合时可能已经见过模型短训中没有出现的词片。

## 精读和干预

```sh
for seed in 71 173
do
  .venv/bin/python -m scripts.mac_read B S P learn guided word soft softword --seed "$seed" --steps 240
  .venv/bin/python -m scripts.mac_read soft --seed "$seed" --steps 240 --vary
done
.venv/bin/python -m scripts.mac_transfer
.venv/bin/python -m scripts.mac_phrasing
```

训练样本取 800 条基础记录，随机采样问题做单 ID 预测。原任务评估与变位任务评估都用同 100 条留出基础记录，整词、数字和交换干预成组计分。表内 71 和 173 是读出器初始化和采样种子，统一使用 71 的预训练词表。每份 JSON 保留熟悉值和新值结果，模型自主、强制正确、随机位置分开。训练和评估脚本详见[精读报告](reading.md)。

## 跳读、完整更新和第二次短训

```sh
.venv/bin/python -m scripts.mac_train fixed learned --steps 300 --batch 8 --seed 71
.venv/bin/python -m scripts.mac_train B S fixed learned A --steps 12 --batch 4 --large
.venv/bin/python -m scripts.mac_train learned B --steps 12 --batch 8 --large
.venv/bin/python -m scripts.mac_parity --checkpoints 300x8
.venv/bin/python -m scripts.mac_train P S B --steps 300 --batch 8 --seed 173
.venv/bin/python -m scripts.mac_linear --seed 173
.venv/bin/python -m scripts.mac_compare
.venv/bin/python -m scripts.mac_timing
.venv/bin/python -m scripts.mac_runtime
.venv/bin/python -m unittest discover -s tests -p 'test_mac*.py' -v
```

首次固定跳读训练与其他 GPU 评测有重叠。173 号种子的 S 也和改写检查有短暂重叠。等时开发集近似排除固定跳读，173 号不作等时结论。训练步耗时以单独运行的 mac_timing 为准，同轮各组交错次序、预热四轮后计十二轮，计完整优化器更新，输入已在设备。mac_runtime 使用六个开发前缀，每次实际更新 KV，按参考 ID 继续喂入，并求完整词表 argmax。它测的是逐步执行成本，不评自由生成质量。缓存大小按层累计的有效位置计算，实际内存另受分配方式影响。
