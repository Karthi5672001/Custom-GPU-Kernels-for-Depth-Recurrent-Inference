"""GGUF GPT-2-style BPE tokenizer for Inkling 2 Mini.

Mirrors llama.cpp semantics for this checkpoint
(``tokenizer.ggml.model=gpt2``, ``tokenizer.ggml.pre=inkling2``):
GPT4O pre-tokenization regex, byte-level BPE with ``ignore_merges``
(whole pre-token vocab hit short-circuits merges), no BOS insertion
(``add_bos_token=0``).  Validated against ``llama-tokenize.exe``.
"""

from __future__ import annotations

import regex

# llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O pattern (adapted o200k regex).
_GPT4O_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*"
    r"((?=[\p{L}\p{M}])([^A-Z]))+"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+"
    r"((?=[\p{L}\p{M}])([^A-Z]))*"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_PRE_TOKENIZER = regex.compile(_GPT4O_PATTERN)


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class GGUFTokenizer:
    """Byte-level BPE tokenizer built from GGUF tokenizer metadata."""

    def __init__(self, metadata: dict):
        tokens = metadata["tokenizer.ggml.tokens"]
        merges = metadata["tokenizer.ggml.merges"]
        token_type = metadata.get("tokenizer.ggml.token_type")
        self._tokens = [str(t) for t in tokens]
        self._token_types = (
            [int(t) for t in token_type]
            if token_type is not None
            else [1] * len(self._tokens)
        )
        self._token_to_id = {t: i for i, t in enumerate(self._tokens)}
        self._merges: dict[tuple[str, str], int] = {}
        for rank, line in enumerate(merges):
            first, second = str(line).split(" ", 1)
            self._merges[(first, second)] = rank
        self._b2u = _bytes_to_unicode()
        self._u2b = {v: k for k, v in self._b2u.items()}
        self._eos = int(metadata.get("tokenizer.ggml.eos_token_id", 200006))
        self._bos = metadata.get("tokenizer.ggml.bos_token_id")
        self._add_bos = bool(metadata.get("tokenizer.ggml.add_bos_token", 0))
        self.vocab_size = len(self._tokens)

    @classmethod
    def from_loader(cls, loader) -> "GGUFTokenizer":
        return cls(loader.tokenizer_metadata())

    @property
    def eos_token_id(self) -> int:
        return self._eos

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if self._add_bos and self._bos is not None:
            ids.append(int(self._bos))
        for match in _PRE_TOKENIZER.finditer(text):
            ids.extend(self._encode_piece(match.group(0)))
        return ids

    def _encode_piece(self, piece: str) -> list[int]:
        mapped = "".join(self._b2u[b] for b in piece.encode("utf-8"))
        hit = self._token_to_id.get(mapped)
        if hit is not None:
            return [hit]
        word = list(mapped)
        while len(word) > 1:
            best_pair = None
            best_rank = None
            for i in range(len(word) - 1):
                rank = self._merges.get((word[i], word[i + 1]))
                if rank is not None and (
                    best_rank is None or rank < best_rank
                ):
                    best_rank = rank
                    best_pair = (word[i], word[i + 1])
            if best_pair is None:
                break
            merged = []
            i = 0
            while i < len(word):
                if (
                    i < len(word) - 1
                    and (word[i], word[i + 1]) == best_pair
                ):
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        out: list[int] = []
        for tok in word:
            tid = self._token_to_id.get(tok)
            if tid is not None:
                out.append(tid)
            else:
                # Byte fallback (full byte vocab makes this rare).
                for ch in tok:
                    single = self._token_to_id.get(ch)
                    if single is not None:
                        out.append(single)
        return out

    def token_bytes(self, token_id: int) -> bytes:
        """Raw bytes for one token (special tokens as UTF-8 text)."""
        piece = self._tokens[int(token_id)]
        if self._token_types[int(token_id)] >= 3:
            return piece.encode("utf-8", errors="replace")
        out = bytearray()
        for ch in piece:
            b = self._u2b.get(ch)
            if b is None:
                out.extend(ch.encode("utf-8", errors="replace"))
            else:
                out.append(b)
        return bytes(out)

    def decode(self, token_ids) -> str:
        buf = bytearray()
        for tid in token_ids:
            buf.extend(self.token_bytes(int(tid)))
        return bytes(buf).decode("utf-8", errors="replace")


__all__ = ["GGUFTokenizer"]
