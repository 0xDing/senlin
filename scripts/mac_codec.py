"""Frozen input layout of the Mac pilot. New models use Tokenizer.model_vocab_size."""

import json
from pathlib import Path

from senlin_tokenizer_rs import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((ROOT / "results/boundary/coverage-fit.json").read_bytes())
TOKENIZER = Tokenizer()
if TOKENIZER.fingerprint != INVENTORY["sha256"]:
    raise ValueError("Mac checkpoints require the original embedded vocabulary")
BOS, EOS, PAD, ASK = (
    TOKENIZER.special_tokens[k] for k in ("bos", "eos", "pad", "assistant")
)
# These checkpoints predate the system, user and tool rows.
V = ASK + 1
if TOKENIZER.vocab_size != BOS or (BOS, EOS, PAD, ASK) != (
    129732,
    129733,
    129734,
    129735,
):
    raise ValueError("Incompatible Mac checkpoint layout")


class ByteBPE:
    """Same-budget control. Recover bytes even when a piece ends mid-scalar."""

    def __init__(self, path):
        from tokenizers import Tokenizer as BpeTokenizer

        self.tokenizer = BpeTokenizer.from_file(str(path))
        self.vocab_size = self.tokenizer.get_vocab_size()
        if self.vocab_size != BOS or self.tokenizer.get_added_tokens_decoder():
            raise ValueError("Expected the frozen text-only ByteLevel BPE")

        # Invert the ByteLevel alphabet. Non-printing bytes map to U+0100 onward.
        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        alphabet = {chr(i): i for i in visible}
        missing = sorted(set(range(256)) - set(visible))
        alphabet.update({chr(256 + j): i for j, i in enumerate(missing)})
        self.pieces = [
            bytes(alphabet[c] for c in self.tokenizer.id_to_token(i))
            for i in range(self.vocab_size)
        ]

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode_bytes(self, ids):
        return b"".join(self.pieces[i] for i in ids)
