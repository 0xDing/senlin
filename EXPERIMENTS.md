# Senlin 实验与验证

## 从全新仓库验证分词器

在仓库根目录使用 uv、Python 3.12 和 Rust 1.88 或更高版本。以下检查只用内置词表和测试样本，无需 GPU、训练原文或模型权重。

```sh
uv sync --locked
cargo build --release --locked --manifest-path rust/Cargo.toml
cargo test --release --locked --manifest-path rust/Cargo.toml
.venv/bin/python -m unittest discover -s tests -p 'test_tokenizer.py'
PYTHONPATH=src:. .venv/bin/python rust/verify.py
```

[兼容性检查](rust/verify.py) 用 Python 参考包 `senlin-tokenizer`（`senlin_tokenizer`）核对 Rust 扩展 `senlin-tokenizer-rs`（`senlin_tokenizer_rs`）的文本 ID，覆盖全部 Unicode 标量、直接词片和组合文本，并检查命令行往返。可选的 [CPU 训练接口测试](rust/verify_training.py) 额外需要 PyTorch。

```sh
uv run --locked --with 'torch>=2.4' python rust/verify_training.py -v
```

新模型使用 [Rust 接口](rust/README.md) 的 `model_vocab_size` 和 `special_tokens` 确定嵌入表行数与控制 ID。回放随机切分时保留词表指纹和原始 ID。

## 阅读结果与复跑研究

仓库提供报告和数据指纹。研究用的 `runs/` 原文、BPE 词表、配对窗口和模型检查点没有随仓库发布。指纹可核对已有输入，无法还原缺失数据。

| 研究问题 | 结果与入口 | 额外输入 |
|---|---|---|
| 默认词表如何影响边界与覆盖？ | [词表审计](results/boundary/README.md) · [词表指纹](results/boundary/coverage-fit.json) | `rust/verify.py --panels` 需要 `runs/boundary/` 与 `runs/diversity/` 下的原始样本 |
| CPU 编解码和组批有多快？ | [单文档](rust/benchmark.py)（[结果](rust/benchmark-m5-pro.json)） · [训练批次](rust/benchmark_training.py)（[结果](rust/benchmark-training-m5-pro.json)） | 两者均需 `runs/budget/corpus/dev.jsonl`。单文档对照还需 `runs/boundary/covered-bpe.json`，组批需要 PyTorch |
| 同一批原文下，BPE 与 Unigram 如何影响训练和续文匹配？ | [100M 主对照](results/compute/mac-suite/README.md) · [复跑说明](results/compute/mac-suite/reproduce.md) | Apple Silicon Mac 与 MLX、配对窗口和来源索引、原始测试文本及同预算 BPE。断点续训还需相应检查点 |

历史实验还包括[字符读出和跳读](results/compute/mac/README.md)、[同原文吞吐与续训](results/compute/mac-followup/README.md)和[训练预算估算](results/compute/nvfp4-budget.html)。旧检查点使用 129,736 行，仅用于复现早期实验。

100M 实验从[配对窗口](scripts/mac_natural.py)开始，按[数据清单](results/compute/mac-data.json)核对两种切分对应的原文，再进行[输入处理](scripts/suite_data.py)、[训练](scripts/suite_train.py)和[任务评分](scripts/suite_tasks.py)。从头生成窗口需要 `runs/budget/corpus/` 下的 train、dev、test 三份 JSONL 和上述 BPE 词表。

跨分词器比较采用每个原文码点的比特数。96 对续文中只有 8 对代码，各次训练复用同一批题。64 道中英合成加减题只测二选一，不能代表数学推理能力。小规模结果和单机计时均不宜外推到大模型。
