# Senlin · 森林

**Experimental Unicode Unigram tokenizer with a shared vocabulary for characters and longer pieces.**

Senlin 是一个**实验性**的无损分词器，面向中文、英文和代码。我们想知道，模型通常把一段文字当作整体读，必要时能否展开到单字，同时保留对上下文的理解？

用项目名就能试一次。内置词表可以把 `森林` 编成一个 ID，也可以分别表示 `森` 和 `林`。两条路径还原出的原文完全相同。

```python
from senlin_tokenizer_rs import Tokenizer

t = Tokenizer()
whole = t.encode("森林")                   # [56556]
chars = t.encode("森") + t.encode("林")    # [17531, 17390]
assert t.decode(whole) == t.decode(chars) == "森林"
```

默认编码器在整段输入上用动态规划选择一条确定的 Unigram 路径。上例显式构造了另一种读法。模型能否按任务自主切换粒度、分配算力，仍是开放的研究问题。

## 快速开始

从源码运行需要 Python 3.12、[uv](https://docs.astral.sh/uv/) 和 [Rust](https://rustup.rs/) 1.88 或以上版本。构建 Rust 扩展还需 C++ 编译器。内置词表随仓库提供，不需要训练数据、模型权重或 GPU。

```sh
git clone https://github.com/0xDing/senlin.git
cd senlin
uv sync --locked
uv run --locked python -c 'from senlin_tokenizer_rs import Tokenizer; print(Tokenizer().encode("森林"))'
```

只想试试分词和还原，可以用无第三方依赖的 Python 参考实现。从仓库根目录执行以下命令。

```sh
printf '森林' | PYTHONPATH=src python3 -m senlin_tokenizer
printf '[17531,17390]' | PYTHONPATH=src python3 -m senlin_tokenizer --decode
```

## 选择接口

| 用途 | 包 | 入口 |
|---|---|---|
| Rust 库与命令行 | [senlin-tokenizer-rs](rust/README.md) | `senlin_tokenizer_rs::Tokenizer`、`senlin-tokenizer-rs` |
| Python 训练与批处理 | [senlin-tokenizer-rs](rust/README.md) | `from senlin_tokenizer_rs import Tokenizer` |
| 纯 Python 文本编解码 | [senlin-tokenizer](src/senlin_tokenizer/tokenizer.py) | `from senlin_tokenizer import Tokenizer` |

Rust 版提供词表训练、文档打包、对话模板和采样轨迹回放。纯 Python 版用于校验文本 ID。两者共享[同一份词表](src/senlin_tokenizer/pieces.json)，均保留大小写、空白、换行和 Unicode 原始形式。

## 模型接入

- 词表有 129,732 个文本 ID，其中 71,488 个单码点和 56,132 个多码点词片可以直接表示。词片最长 8 个 Unicode 标量。
- 其余 2,112 行组成两段式回退，未直接收录的码点用两个 ID 表示。ID 0 有效，截断时必须保留完整的回退对。
- 使用 Rust 接口的 `t.model_vocab_size` 分配嵌入和输出层，内置词表含控制 ID 共 129,739 行。控制编号从 `t.special_tokens` 读取。
- 同一文本可能对应多条 ID 序列。训练和回放时保存词表指纹 `t.fingerprint` 及原始 ID，解码再编码可能改变切分。

## 实验进展

在这轮 100M 密集打包实验中，Senlin 每秒处理的原文码点比同词表预算的 ByteBPE 少约 7.3%。少量逐字输入增强在小规模续文选择上出现积极信号，但换种子和相同配置复跑都有波动。目前没有足够证据判断充分预训练后的对话质量。接口和词表仍可能随实验调整。

[实验索引与验证命令](EXPERIMENTS.md) · [词表与 BPE 对照](results/boundary/README.md) · [多分辨率实验](results/compute/mac-suite/README.md)
