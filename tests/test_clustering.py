import json

import numpy as np
import pytest

from src.clustering import cluster_items
from src.config import ROOT


def unit(*degrees):
    radians = np.radians(degrees)
    return np.column_stack([np.cos(radians), np.sin(radians)])


def cluster(items, vectors, settings):
    return [c.member_ids for c in cluster_items(items, settings, lambda texts: vectors)]


def test_duplicates_merge_and_volume_is_kept(feedback, settings):
    items = [feedback(i) for i in "ABCD"]
    clusters = cluster_items(items, settings, lambda texts: unit(0, 90, 10, 5))
    assert [c.member_ids for c in clusters] == [("A", "C", "D"), ("B",)]
    assert [c.volume for c in clusters] == [3, 1]
    assert clusters[0].canonical_id == "A"


def test_similar_items_do_not_chain(feedback, settings):
    # Neighbors are 40 degrees apart (0.77), but the ends are 80 degrees apart (0.17).
    groups = cluster([feedback(i) for i in "ABC"], unit(0, 40, 80), settings)
    assert len(groups) == 2


def test_sources_never_merge(feedback, settings):
    items = [feedback("A", source="Careem"), feedback("B", source="Tabby")]
    assert cluster(items, unit(0, 0), settings) == [("A",), ("B",)]


def test_empty_input(settings):
    assert cluster_items([], settings) == []


def test_real_model_merges_every_labeled_duplicate(feedback, settings):
    """Records what the default threshold does. Six pairs is a small sample."""
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(settings.embedding_model, "config.json"), str):
        pytest.skip("embedding model is not downloaded")
    cases = json.loads((ROOT / "evals/golden_dataset.json").read_text(encoding="utf-8"))["cases"]
    items = [feedback(c["id"], c["raw_text"], c["source"]) for c in cases]
    clusters = cluster_items(items, settings)
    cluster_of = {i: c.cluster_id for c in clusters for i in c.member_ids}
    split = [
        c["id"]
        for c in cases
        if c["is_duplicate_of"] and cluster_of[c["id"]] != cluster_of[c["is_duplicate_of"]]
    ]
    assert split == []
    assert sum(c.volume for c in clusters) == 40
