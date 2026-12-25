# Senlin for Rust and Python

English · [简体中文](README.zh-CN.md)

Senlin is an experimental Unicode Unigram tokenizer. The Rust library, CLI, and Python extension share one implementation and embed the [reference vocabulary](../src/senlin_tokenizer/pieces.json). Each Unicode scalar missing from the vocabulary maps to a pair of IDs, so even rare characters round-trip exactly.

Run the shell commands from the repository root in a POSIX shell. Building from source requires Rust 1.88+ and a C++ compiler for the vocabulary trainer’s `esaxx_fast` dependency.

## Command line

```sh
cargo build --release --locked --manifest-path rust/Cargo.toml
cli=rust/target/release/senlin-tokenizer-rs
printf '新西兰𠮷' | "$cli"
# [83297,130,2039]
printf '[83297,130,2039]' | "$cli" --decode
# 新西兰𠮷
```

The encoder reads all UTF-8 text from standard input, including newlines. The decoder accepts a JSON array of text IDs.

## Rust library

Add a path dependency to your project’s `Cargo.toml`. Adjust the path relative to that file. The default build needs no Python installation.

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

Use `Tokenizer::from_file(path)` to load a custom vocabulary. Clones share the immutable vocabulary, and each encoding call has its own search state. See [BatchOptions](src/batch.rs), [ChatTemplate](src/chat.rs), and [Trainer](src/trainer.rs) for the Rust training APIs.

## Python extension

Use CPython 3.12 or later. pip builds the extension with maturin. Keep the environment active for the remaining examples.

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

`vocab_size` counts text IDs. Size the embedding and output layers with `model_vocab_size` and read control IDs from `t.special_tokens`. Plain text never produces control IDs. To decode a sequence containing them, pass `skip_special_tokens=True`. Calling `t.with_special_tokens(["critic"])` returns a new tokenizer and preserves existing IDs.

### Pretraining batches

The default output uses Python lists. For arrays or tensors, install the corresponding extra with `python -m pip install './rust[numpy]'` or `python -m pip install './rust[torch]'`. This example uses PyTorch.

```python
batch = t.encode_batch(
    docs, add_special_tokens=True, pack=True, max_length=16,
    padding="max_length", return_tensors="pt",
)
assert batch["input_ids"].shape == (1, 16)
assert batch["cu_seqlens"].tolist() == [0, 3, 7, 11]
assert batch.causal_mask().shape == (1, 1, 16, 16)
```

- `pack=True` packs whole documents in order, starting a new row when necessary. A document longer than `max_length` raises an error by default. Split long documents upstream to retain all text. Splitting can change IDs near the boundary.
- `truncation=True` preserves requested BOS and EOS markers and keeps fallback pairs intact. It may split combining sequences or multi-scalar emoji. Both `padding_side` and `truncation_side` default to `"right"`.
- `padding=True` pads to the longest row. Use `padding="max_length"` for a fixed width. With `return_tensors="np"` or `"pt"`, per-token fields are flat without padding and two-dimensional with padding.

| Fields | Meaning |
|---|---|
| `input_ids`, `attention_mask` | Token IDs and a mask that excludes padding only |
| `sequence_ids`, `position_ids` | Source document index and zero-based position within it. Padding has document index -1 |
| `labels`, `loss_mask` | Targets and supervision mask aligned with the input. Document starts, padding, and unsupervised positions have label -100 |
| `row_offsets` | Cumulative row lengths including padding |
| `cu_seqlens` | Cumulative lengths of nonempty documents after removing padding |

**Keep packed documents isolated.** Ordinary causal attention with `attention_mask` lets later documents attend to earlier ones. For short sequences, pass `attn_mask=batch.causal_mask()` to PyTorch SDPA. A true value allows attention. For long sequences, remove padding and pass `cu_seqlens` to a variable-length attention kernel to avoid a dense mask.

Shift targets exactly once for next-token prediction. Pass `labels` directly if the model shifts them internally. For a manual loss on padded batches, compare `logits[:, :-1]` with `labels[:, 1:]` and ignore -100.

### Chat templates and replaying sampled IDs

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

The template starts with BOS and adds a role ID, body, and EOS for each message. Supply either `content` for text or `ids` for the exact sampled body, excluding role and EOS markers. By default, only assistant bodies and their EOS contribute to the loss. Change this with `supervised_roles`. With `max_length`, the template drops the oldest complete turns first and raises an error if the initial system message and latest turn still exceed the limit.

For a recorded sequence, use `t.collate([{"input_ids": full_ids, "loss_mask": targets}])`. Supply unpadded IDs with complete fallback pairs and a boolean or 0/1 target mask. Collation preserves the sequence without adding EOS, truncating, or re-encoding.

## Train and save a vocabulary

The CLI reads one UTF-8 training record per line, preserving newlines. Reuse the `cli` variable from above.

```sh
printf '新西兰 Kiwi 新西兰\nKiwi 🥝\n' | "$cli" --train rust/target/sample.json --coverage observed --vocab-size 2600
printf '新西兰' | "$cli" --vocab rust/target/sample.json
```

You can also train, save, and verify a vocabulary in Python.

```python
fitted = Tokenizer.train(
    ["新西兰 Kiwi 新西兰", "Kiwi 🥝"] * 8, vocab_size=2600, coverage="observed"
)
path = "rust/target/fitted.json"
fitted.save(path)
loaded = Tokenizer.from_file(path, expected_sha256=fitted.fingerprint)
assert loaded.encode("新西兰") == fitted.encode("新西兰")
```

`vocab_size` caps the number of text IDs, including 2,112 fallback IDs. The default `coverage="release"` retains all single characters in the embedded vocabulary, observed characters, and ASCII. For smaller vocabularies, `"observed"` keeps only observed characters and ASCII. Use a representative sample that leaves room in memory for both deduplicated text chunks and the trainer’s workspace.

**Save the vocabulary file and its SHA-256 digest with each model checkpoint.** Repeated training runs can produce different scores. Reloading the same file preserves IDs and the fingerprint. Changing the vocabulary requires retraining the affected model parameters.

## Verification

Build the CLI and install the Python extension first. The last command requires the `torch` extra and checks attention, gradients, parameter updates, and sample replay on CPU.

```sh
cargo test --release --locked --manifest-path rust/Cargo.toml
PYTHONPATH=src:. python rust/verify.py
python -I rust/verify_training.py -v
```

The [compatibility check](verify.py) compares the Rust implementation with the repository’s pure Python reference (package `senlin-tokenizer`, module `senlin_tokenizer`) across all Unicode scalar values, every direct vocabulary entry, and mixed sequences.
