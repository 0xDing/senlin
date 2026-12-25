# Senlin · Rust 库、命令行和 Python 扩展

[English](README.md) · 简体中文

Senlin 是实验性的 Unicode Unigram 分词器。三种接口共用 Rust 实现，默认嵌入[参考词表](../src/senlin_tokenizer/pieces.json)。未收录的 Unicode 标量用两个 ID 表示，因此生僻字也能无损还原。

以下命令在完整仓库的根目录执行，使用 POSIX shell。源码构建需要 Rust 1.88+ 和 C++ 编译器，后者用于构建词表训练依赖 `esaxx_fast`。

## 命令行

```sh
cargo build --release --locked --manifest-path rust/Cargo.toml
cli=rust/target/release/senlin-tokenizer-rs
printf '新西兰𠮷' | "$cli"
# [83297,130,2039]
printf '[83297,130,2039]' | "$cli" --decode
# 新西兰𠮷
```

编码读取标准输入中的全部 UTF-8 文本，换行也会参与编码。解码读取 JSON 数组，只接受文本 ID。

## Rust 库

在调用方的 `Cargo.toml` 中添加路径依赖，路径相对于该文件。默认构建无需 Python。

```toml
[dependencies]
senlin-tokenizer-rs = { path = "../senlin/rust" }
```

```rust
use senlin_tokenizer_rs::Tokenizer;

fn main() {
    let t = Tokenizer::new();
    let ids = t.encode("新西兰𠮷");
    assert_eq!(ids, [83297, 130, 2039]);
    assert_eq!(t.decode(&ids).unwrap(), "新西兰𠮷");
}
```

`Tokenizer::from_file(path)` 可加载自训词表。克隆分词器时共享只读词表，每次编码独立搜索分词路径。批处理、对话模板和训练接口分别见 [BatchOptions](src/batch.rs)、[ChatTemplate](src/chat.rs) 和 [Trainer](src/trainer.rs)。

## Python 扩展

使用 CPython 3.12+。安装时 pip 会通过 maturin 构建扩展。以下示例沿用同一个虚拟环境。

```sh
python3.12 -m venv rust/.venv
. rust/.venv/bin/activate
python -m pip install ./rust
```

```python
from senlin_tokenizer_rs import Tokenizer

t = Tokenizer()
docs = ["新西兰", "New Zealand", "𠮷"]
assert t.decode_batch(t.encode_batch_ids(docs)) == docs
assert t.vocab_size == 129732
assert t.model_vocab_size == 129739
```

`vocab_size` 只计文本 ID。模型的嵌入层和输出头应使用 `model_vocab_size`，控制 ID 从 `t.special_tokens` 读取。普通文本不会触发控制 ID。解码含控制 ID 的序列时，可传入 `skip_special_tokens=True`。`t.with_special_tokens(["critic"])` 返回新对象，已有 ID 保持不变。

### 预训练批次

默认返回 Python 列表。数组和张量输出可在安装时选用 `python -m pip install './rust[numpy]'` 或 `python -m pip install './rust[torch]'`。下例使用 PyTorch。

```python
batch = t.encode_batch(
    docs, add_special_tokens=True, pack=True, max_length=16,
    padding="max_length", return_tensors="pt",
)
assert batch["input_ids"].shape == (1, 16)
assert batch["cu_seqlens"].tolist() == [0, 3, 7, 11]
assert batch.causal_mask().shape == (1, 1, 16, 16)
```

- `pack=True` 按顺序拼接完整文档，放不下就另起一行。单篇超过 `max_length` 时默认报错。需要保留全文时请先分段，分段可能改变边界附近的 ID。
- `truncation=True` 允许截断，保留请求的 BOS、EOS 和完整的双 ID 回退字符。组合音标或多字符 emoji 仍可能被拆开。`padding_side` 和 `truncation_side` 默认均为 `"right"`。
- `padding=True` 补齐到批内最长行，`padding="max_length"` 补到指定长度。使用 `return_tensors="np"` 或 `"pt"` 时，逐位置字段未补齐时为一维，补齐后为二维。

| 字段 | 含义 |
|---|---|
| `input_ids`、`attention_mask` | 输入 ID 和有效位置，掩码只排除补齐位 |
| `sequence_ids`、`position_ids` | 原文档序号和文档内从零开始的位置，补齐位的文档序号为 -1 |
| `labels`、`loss_mask` | 与输入对齐的目标和监督位置，文档首位、补齐位和非监督位的标签为 -100 |
| `row_offsets` | 含补齐位的物理行累积偏移 |
| `cu_seqlens` | 去掉补齐位后各非空文档的累积偏移 |

**拼接时要隔离文档。** 单独使用 `attention_mask` 和普通因果注意力会让后文读取前文。短序列可给 PyTorch SDPA 传 `attn_mask=batch.causal_mask()`，真值表示允许读取。长序列可去掉补齐位，配合 `cu_seqlens` 使用变长注意力内核，避免构造稠密矩阵。

计算下一 ID 的预测损失时只移位一次。模型内部会移位时直接传 `labels`。手写损失时逐行比较 `logits[:, :-1]` 和 `labels[:, 1:]`，忽略 -100。

### 对话模板与采样回放

```python
messages = [{"role": "user", "content": "New Zealand 的中文名？"}]
prompt = t.apply_chat_template(messages, add_generation_prompt=True, return_loss_mask=False)
sampled = [17165, 20666, 14872]
assert t.decode(sampled) == "新西兰" and t.encode("新西兰") == [83297]
answer = {"role": "assistant", "ids": sampled}
example = t.apply_chat_template([*messages, answer])
assert example["input_ids"] == [*prompt, *sampled, t.special_tokens["eos"]]
sft = t.collate([example], padding=True)
```

模板以 BOS 开始，每条消息依次写入角色 ID、正文和 EOS。正文二选一，`content` 接受文本，`ids` 保留原始采样路径，不含角色标记和 EOS。默认只监督助手正文及其 EOS，可用 `supervised_roles` 调整。设置 `max_length` 后优先移除最早的完整轮次，首条系统消息和最新一轮仍放不下时会报错。

已有完整轨迹时直接用 `t.collate([{"input_ids": full_ids, "loss_mask": targets}])`。输入需未补齐且回退字符完整。掩码用布尔值或 0/1 标出监督目标。`collate` 不追加 EOS，也不截断或重新编码。

## 训练与保存词表

命令行逐行读取 UTF-8 训练样本，保留换行。沿用上面的 `cli` 变量。

```sh
printf '新西兰 Kiwi 新西兰\nKiwi 🥝\n' | "$cli" --train rust/target/sample.json --coverage observed --vocab-size 2600
printf '新西兰' | "$cli" --vocab rust/target/sample.json
```

Python 也能训练、保存和校验词表。

```python
fitted = Tokenizer.train(
    ["新西兰 Kiwi 新西兰", "Kiwi 🥝"] * 8, vocab_size=2600, coverage="observed"
)
path = "rust/target/fitted.json"
fitted.save(path)
loaded = Tokenizer.from_file(path, expected_sha256=fitted.fingerprint)
assert loaded.encode("新西兰") == fitted.encode("新西兰")
```

`vocab_size` 是包含 2,112 个回退 ID 的上限。默认 `coverage="release"` 保留内置词表中的单字符、样本字符和 ASCII。小词表可用 `"observed"`，只保留样本字符和 ASCII。训练时去重后的文本块和拟合工作区需放入内存，建议选取有代表性的训练集样本。

**词表文件和 SHA-256 应随模型检查点一起保存。** 重复拟合可能产生不同分数。重载同一文件能保留 ID 和指纹。更换词表后需要重新训练对应的模型参数。

## 验证

完成上述 CLI 构建和 Python 扩展安装后执行。最后一项需要安装 `torch` 可选依赖，在 CPU 上检查注意力、梯度、参数更新和采样回放。

```sh
cargo test --release --locked --manifest-path rust/Cargo.toml
PYTHONPATH=src:. python rust/verify.py
python -I rust/verify_training.py -v
```

[兼容性检查](verify.py)使用仓库根项目的纯 Python 参考实现（包名 `senlin-tokenizer`，模块名 `senlin_tokenizer`），覆盖所有合法 Unicode 标量、内置直接词片和组合样例。
