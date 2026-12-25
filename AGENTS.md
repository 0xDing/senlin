# Senlin 分词实验

- 后续实验优先用 `rust/`。Python 训练脚本通过 `senlin_tokenizer_rs` 调用 Rust，纯 Python 的 `senlin_tokenizer` 用于验证兼容性。
- 新模型通过 `model_vocab_size` 和 `special_tokens` 读取布局。仅复现已有 Mac 检查点时沿用 `scripts/mac_codec.py` 的四个控制 ID。
- 实验入口与验证命令见 [EXPERIMENTS.md](EXPERIMENTS.md)。
