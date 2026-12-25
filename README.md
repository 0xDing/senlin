# Senlin · 森林

**English** · [简体中文](README.zh-CN.md)

Senlin is an **experimental, lossless Unicode Unigram tokenizer** for Chinese, English, and code. It gives individual characters and longer pieces a place in the same vocabulary.

The name means *forest* in Chinese. It also makes a useful test case. Senlin can represent `森林` with one ID or spell it out with two character IDs. Both sequences decode to exactly the same text.

```python
from senlin_tokenizer_rs import Tokenizer

t = Tokenizer()
whole = t.encode("森林")                  # [56556]
chars = t.encode("森") + t.encode("林")   # [17531, 17390]
assert t.decode(whole) == t.decode(chars) == "森林"
```

By default, `encode` uses dynamic programming to find a single best segmentation across the input. The example constructs the character sequence explicitly. Our research asks whether a language model can switch between these readings while retaining what it learned from context. Choosing when to switch and how much computation to spend remains an open problem.

## Quick start

The vocabulary ships with the repository. You can try the pure Python reference implementation with Python 3.12 or later, without installing dependencies.

```sh
git clone https://github.com/0xDing/senlin.git
cd senlin
printf '森林' | PYTHONPATH=src python3 -m senlin_tokenizer
# [56556]
printf '[17531,17390]' | PYTHONPATH=src python3 -m senlin_tokenizer --decode
# 森林
```

For batch encoding, vocabulary training, or model integration, build the Rust extension. You'll need [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs/) 1.88 or later, and a C++ compiler. Run these commands from the repository root.

```sh
uv sync --locked
uv run --locked python -c 'from senlin_tokenizer_rs import Tokenizer; print(Tokenizer().encode("森林"))'
```

## Interfaces

| Use case | Package | Entry point |
|---|---|---|
| Rust library and CLI | [senlin-tokenizer-rs](rust/README.md) | `senlin_tokenizer_rs::Tokenizer`, `senlin-tokenizer-rs` |
| Python training and batching | [senlin-tokenizer-rs](rust/README.md) | `from senlin_tokenizer_rs import Tokenizer` |
| Pure Python reference | [senlin-tokenizer](src/senlin_tokenizer/tokenizer.py) | `from senlin_tokenizer import Tokenizer` |

Both implementations share the [same vocabulary](src/senlin_tokenizer/pieces.json) and preserve case, whitespace, line endings, and the original Unicode sequence. The [Rust and Python guide](rust/README.md) covers document packing, chat templates, sampling replay, and training a vocabulary.

## Using Senlin with a model

- **Text IDs.** The built-in vocabulary has 129,732 text IDs. It directly represents 71,488 individual Unicode scalar values and 56,132 longer pieces. Each piece spans at most eight scalars.
- **Fallback.** The remaining 2,112 IDs encode any uncovered scalar as a pair. ID 0 is valid. Keep pairs intact when truncating a sequence.
- **Embedding size.** Use `t.model_vocab_size` for the embedding and output layers. The default is 129,739 rows, including seven control IDs. Read those IDs from `t.special_tokens`.
- **Replay.** Save the vocabulary fingerprint (`t.fingerprint`) and the original token IDs. Decoding and re-encoding a sampled sequence can change its segmentation.

## Research status

In a [100M-parameter training experiment](results/compute/mac-suite/README.md) with packed sequences, Senlin processed about 7.3% fewer source characters per second than a byte-level BPE tokenizer with the same vocabulary budget. Occasionally expanding a piece into characters during training showed promise on a 96-pair continuation task. Results varied across seeds and even across runs with the same seed.

These short runs leave the effect on fully trained chat models unresolved. The vocabulary and APIs may change as work continues.

[Verification and experiments](EXPERIMENTS.md) · [Vocabulary and BPE comparison](results/boundary/README.md) · [Multi-resolution experiments](results/compute/mac-suite/README.md)

The research reports are in Chinese.
