"""Unicode Unigram tokenizer and causal training batches."""

import itertools

from . import _native

__all__ = ["Batch", "Tokenizer"]


def _rows(texts):
    if isinstance(texts, (str, bytes)):
        raise TypeError("Expected an iterable of documents, not one document")
    return texts if isinstance(texts, (list, tuple)) else list(texts)


def _as_list(row):
    return row.tolist() if hasattr(row, "tolist") else row


def _ids(row):
    values = list(_as_list(row))
    if any(type(i) is not int or not 0 <= i < 2**32 for i in values):
        raise ValueError("Invalid text ID")
    return values


def _options(
    padding,
    padding_side,
    max_length,
    pack,
    truncation=False,
    truncation_side="right",
    add_special_tokens=False,
):
    if padding is True:
        padding = "longest"
    elif padding is False:
        padding = "none"
    if padding not in ("none", "longest", "max_length"):
        raise ValueError("padding must be a bool, 'longest' or 'max_length'")
    if max_length is not None and (type(max_length) is not int or max_length <= 0):
        raise ValueError("max_length must be a positive integer")
    if type(truncation) is not bool or truncation_side not in ("left", "right"):
        raise ValueError("Use boolean truncation and 'left' or 'right' truncation_side")
    return {
        "padding": padding,
        "padding_side": padding_side,
        "max_length": max_length,
        "pack": pack,
        "truncation": truncation_side if truncation else None,
        "add_special_tokens": add_special_tokens,
    }


class Batch(dict):
    """Token-aligned labels. Use causal_mask() for packed SDPA, or cu_seqlens after unpadding."""

    def causal_mask(self):
        """Build a dense [batch,1,time,time] allow-mask only when requested."""
        ids = self["sequence_ids"]
        if getattr(ids, "ndim", None) != 2:
            raise ValueError("Use padding=True and return_tensors='np' or 'pt'")
        allowed = (ids[:, :, None] == ids[:, None, :]) & (ids[:, :, None] >= 0)
        if hasattr(allowed, "tril"):
            return allowed.tril()[:, None]
        import numpy as np

        return np.tril(allowed)[:, None]


def _batch(call, rows, options, tensors):
    if tensors not in (None, "np", "pt"):
        raise ValueError("return_tensors must be None, 'np' or 'pt'")
    if tensors is not None:
        __import__("numpy")
    if tensors == "pt":
        import torch
    result = Batch(call(rows, options, tensors is not None))
    offsets = result["row_offsets"]
    n = len(offsets) - 1
    for key, values in result.items():
        if key not in ("row_offsets", "cu_seqlens"):
            if tensors is None:
                values = [values[i:j] for i, j in itertools.pairwise(offsets)]
            elif options["padding"] != "none":
                width = (
                    len(values) // n
                    if n
                    else (
                        options["max_length"]
                        if options["padding"] == "max_length"
                        else 0
                    )
                )
                values = values.reshape((n, width))
        result[key] = torch.from_numpy(values) if tensors == "pt" else values
    return result


class Tokenizer:
    """By default use the pinned 0.3.0 text vocabulary and seven control IDs."""

    def __init__(self, *, _core=None):
        self._core = _native.Tokenizer() if _core is None else _core

    @classmethod
    def from_file(cls, path, *, expected_sha256=None):
        """Load a v1 vocabulary, optionally checking it against a checkpoint."""
        core = _native.Tokenizer.from_file(path)
        if expected_sha256 is not None and core.fingerprint != expected_sha256:
            raise ValueError("Vocabulary fingerprint mismatch")
        return cls(_core=core)

    @classmethod
    def train(cls, texts, vocab_size=129732, *, coverage="release"):
        """Fit a bounded sample. vocab_size caps text IDs including fallback IDs."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("Expected an iterable of documents")
        return cls(_core=_native.Tokenizer.train(texts, vocab_size, coverage))

    def save(self, path):
        self._core.save(path)

    def with_special_tokens(self, names):
        """Return a new tokenizer. Text encoding never emits control IDs."""
        return type(self)(_core=self._core.with_special_tokens(_rows(names)))

    @property
    def vocab_size(self):
        return self._core.vocab_size

    @property
    def model_vocab_size(self):
        return self._core.model_vocab_size

    @property
    def special_tokens(self):
        return self._core.special_tokens

    @property
    def fingerprint(self):
        return self._core.fingerprint

    def encode(self, text):
        return self._core.encode(text)

    def decode(self, ids, *, skip_special_tokens=False):
        return self._core.decode(_as_list(ids), skip_special_tokens)

    def encode_batch_ids(self, texts):
        """Return one list of raw text IDs per document in input order."""
        return self._core.encode_batch_ids(_rows(texts))

    def decode_batch(self, ids, *, skip_special_tokens=False):
        rows = (_as_list(row) for row in ids)
        return self._core.decode_batch(rows, skip_special_tokens)

    def encode_batch(
        self,
        texts,
        *,
        padding=False,
        padding_side="right",
        truncation=False,
        truncation_side="right",
        max_length=None,
        add_special_tokens=False,
        pack=False,
        return_tensors=None,
    ):
        """Build causal pretraining rows. Unpadded tensor outputs use flat buffers with row_offsets."""
        options = _options(
            padding,
            padding_side,
            max_length,
            pack,
            truncation,
            truncation_side,
            add_special_tokens,
        )
        return _batch(self._core.batch, _rows(texts), options, return_tensors)

    def apply_chat_template(
        self,
        messages,
        *,
        add_generation_prompt=False,
        return_loss_mask=True,
        max_length=None,
        supervised_roles=("assistant",),
    ):
        """Pass content strings or original text IDs excluding the role and EOS markers."""
        rows = []
        for msg in messages:
            if ("content" in msg) == ("ids" in msg):
                raise ValueError("Provide exactly one of content or ids")
            if "content" in msg and not isinstance(msg["content"], str):
                raise TypeError("content must be Unicode text")
            rows.append(
                (msg["role"], msg["content"] if "content" in msg else _ids(msg["ids"]))
            )
        ids, mask = self._core.chat(
            rows, _rows(supervised_roles), add_generation_prompt, max_length
        )
        return {"input_ids": ids, "loss_mask": mask} if return_loss_mask else ids

    def collate(
        self,
        examples,
        *,
        padding=False,
        padding_side="right",
        max_length=None,
        pack=False,
        return_tensors=None,
    ):
        """Batch unpadded ID streams and optional per-token loss masks without re-encoding."""
        rows = [
            (_as_list(ex["input_ids"]), _as_list(ex.get("loss_mask")))
            for ex in examples
        ]
        options = _options(padding, padding_side, max_length, pack)
        return _batch(self._core.collate, rows, options, return_tensors)
