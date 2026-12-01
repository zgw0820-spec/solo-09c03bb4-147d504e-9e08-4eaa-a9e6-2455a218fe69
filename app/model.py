"""Fixed, built-in word-vector model.

The model is intentionally tiny and self-contained:

* Tokenisation splits text into Latin words / numbers and individual CJK
  characters.  Whitespace and punctuation are separators, not tokens.
* A built-in vocabulary maps common maintenance-domain words to dedicated
  rows of a fixed embedding table.  Every other token is mapped, with a
  stable (process-independent) hash, into a reserved set of OOV rows.  This
  keeps the model fixed while making sure arbitrary pasted text still has a
  usable vector.
* The embedding table is generated once from a fixed seed, so the same
  token always has the same vector in every process and after every restart.

A batch forward pass takes a padded int64 array ``ids`` (B x L) plus a
boolean/float mask and returns, for every row, the *sum* of its valid token
vectors together with the number of valid tokens.  Documents are reduced
from these per-chunk sums, which makes chunked inference exactly equal to
one-shot inference over all tokens.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Latin words/numbers, Japanese/Korean syllables, and individual CJK
# ideographs.  Punctuation and whitespace are deliberately not tokens.
_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_]+"
    r"|[぀-ヿ㐀-䶿一-鿿가-힯]"
)

_MODEL_SEED = 0x5EED_2026
_OOV_BUCKETS = 8192

# A small built-in "fault ticket" vocabulary.  It is not required for
# correctness (OOV hashing covers everything), but it gives the demo stable,
# recognisable vectors for typical ticket language.
_KNOWN_EN = """
abnormal alarm bearing blade bolt cable check circuit clean coil compressor
cooling current damage detect device diagnosis display drain emergency error
exhaust failure fan fault filter flow fuse gasket gauge gear grease heat
hydraulic inspect inspection install leak level line load lubricant machine
maintenance meter moisture monitor motor mount noise oil operation operator
overheat overload pipe pipeline pressure pump radiator relay repair replace
replacement reset restart sensor service shutdown site smell smoke speed
starter steam switch symptom temperature test thermal ticket tighten valve
vibration voltage warning water wear wire wiring
""".split()

_KNOWN_CJK = list(
    "设备故障温度压力泵阀电机报警检查更换维修异常停机线路电流电压轴承泄漏"
    "振动噪音过热冷却风机管道滤芯润滑油传感器控制器开关电源接地短路断路"
    "检修保养运行现场工单处理故障原因分析更换部件记录测试结果正常复位重启"
    "故障现象排查紧急抢修备注说明位置编号日期时间人员确认完成待处理"
)


@dataclass(frozen=True)
class TokenizedText:
    tokens: list[str]
    ids: list[int]


class FixedEmbeddingModel:
    """A fixed embedding lookup table generated from a constant seed."""

    def __init__(self, dim: int = 64) -> None:
        if dim <= 0:
            raise ValueError("embedding dimension must be positive")
        self.dim = int(dim)
        self.oov_buckets = _OOV_BUCKETS

        vocab: list[str] = []
        seen: set[str] = set()

        def add(token: str) -> None:
            token = token.lower()
            if token and token not in seen:
                seen.add(token)
                vocab.append(token)

        for word in _KNOWN_EN:
            add(word)
        for char in _KNOWN_CJK:
            add(char)

        self.vocab: dict[str, int] = {token: i for i, token in enumerate(vocab)}
        self.known_vocab_size = len(vocab)

        rng = np.random.default_rng(_MODEL_SEED)
        total_rows = self.known_vocab_size + self.oov_buckets
        # float32 is plenty for a demo and matches a compact inference model.
        self.embeddings = (
            rng.standard_normal((total_rows, self.dim), dtype=np.float32) * 0.25
        )
        # Frozen: inference never mutates the table.
        self.embeddings.setflags(write=False)

    @property
    def table_rows(self) -> int:
        return int(self.embeddings.shape[0])

    def tokenize(self, text: str) -> list[str]:
        tokens = _TOKEN_RE.findall(text)
        # Latin tokens are case-insensitive; CJK tokens are unchanged.
        return [token.lower() if token[0].isascii() else token for token in tokens]

    def _oov_index(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest, "little") % self.oov_buckets
        return self.known_vocab_size + bucket

    def token_id(self, token: str) -> int:
        row = self.vocab.get(token)
        if row is not None:
            return row
        return self._oov_index(token)

    def encode(self, text: str) -> TokenizedText:
        tokens = self.tokenize(text)
        return TokenizedText(tokens=tokens, ids=[self.token_id(t) for t in tokens])

    def chunk(self, ids: Sequence[int], chunk_tokens: int) -> list[list[int]]:
        if chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be positive")
        return [
            list(ids[start : start + chunk_tokens])
            for start in range(0, len(ids), chunk_tokens)
        ]

    def forward(
        self, ids: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """One batched forward pass.

        ``ids`` and ``mask`` are both (B, L).  Returns per-row vector sums
        in float64 and per-row valid-token counts.  All rows of different
        tickets/chunks are computed in the same NumPy operation.
        """

        if ids.shape != mask.shape or ids.ndim != 2:
            raise ValueError("ids and mask must both be 2-D with equal shapes")
        vectors = self.embeddings[ids]  # (B, L, D)
        vectors = vectors * mask[:, :, None].astype(vectors.dtype)
        sums = vectors.sum(axis=1, dtype=np.float64)
        counts = mask.sum(axis=1, dtype=np.int64)
        return sums, counts

    def mean_vector(self, ids: Sequence[int]) -> np.ndarray | None:
        """Reference one-shot computation used by tests and diagnostics."""
        if not ids:
            return None
        return self.embeddings[np.asarray(ids, dtype=np.int64)].astype(
            np.float64
        ).mean(axis=0)
