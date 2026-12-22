"""Step 2: local multilingual embeddings and near-duplicate clustering."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from src.config import Settings
from src.schemas import FeedbackItem

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

Embedder = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class Cluster:
    cluster_id: int
    member_ids: tuple[str, ...]  # input order; the first is the canonical item

    @property
    def canonical_id(self) -> str:
        return self.member_ids[0]

    @property
    def volume(self) -> int:
        return len(self.member_ids)


@lru_cache(maxsize=1)
def load_model(name: str) -> SentenceTransformer:
    # Imported here because it pulls in PyTorch, which is slow to load.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed(texts: Sequence[str], model_name: str) -> np.ndarray:
    """Unit-length embeddings. The default model reads only the first 128 tokens."""
    return load_model(model_name).encode(
        list(texts), normalize_embeddings=True, show_progress_bar=False
    )


def cluster_items(
    items: Sequence[FeedbackItem], settings: Settings, embedder: Embedder | None = None
) -> list[Cluster]:
    """Group near-duplicates. Every item lands in exactly one cluster, so volume is kept.

    - Items merge only within one `source`: the same complaint about two products
      is two issues.
    - Complete linkage means every pair in a cluster meets the threshold, so a chain
      of loosely similar items cannot grow into one cluster.
    """
    if not items:
        return []
    texts = [item.raw_text for item in items]
    vectors = np.asarray(embedder(texts) if embedder else embed(texts, settings.embedding_model))

    by_source: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        by_source.setdefault(item.source, []).append(index)

    groups: list[list[int]] = []
    for indices in by_source.values():
        if len(indices) == 1:
            groups.append(indices)
            continue
        subset = vectors[indices]
        distances = np.clip(1 - subset @ subset.T, 0, 2)
        labels = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="complete",
            # sklearn merges strictly below the threshold; the epsilon includes equality.
            distance_threshold=1 - settings.dedup_similarity_threshold + 1e-6,
        ).fit_predict(distances)
        members: dict[int, list[int]] = {}
        for index, label in zip(indices, labels):
            members.setdefault(int(label), []).append(index)
        groups.extend(members.values())

    groups.sort(key=lambda group: group[0])
    return [
        Cluster(cluster_id=number, member_ids=tuple(items[i].source_id for i in group))
        for number, group in enumerate(groups)
    ]
