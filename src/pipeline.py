"""Run steps 1 to 5 end to end. The app and the eval runner share this entry point."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import anthropic

from src.brief import build_brief
from src.clustering import Cluster, Embedder, cluster_items
from src.extraction import (
    SEVERITY_PROMPT,
    ExtractionResult,
    extract_feedback,
    unify_clusters,
)
from src.schemas import FeedbackItem, MorningBrief
from src.telemetry import RunLog, RunTotals


@dataclass(frozen=True)
class PipelineResult:
    brief: MorningBrief
    clusters: list[Cluster]
    extraction: ExtractionResult
    raw_extraction: ExtractionResult  # before clusters were unified; the same if they were not
    totals: RunTotals


def run_pipeline(
    items: Sequence[FeedbackItem],
    dataset: str,
    client: anthropic.Anthropic,
    log: RunLog,
    embedder: Embedder | None = None,
    *,
    extraction_model: str | None = None,
    writer_model: str | None = None,
    prompt: str = SEVERITY_PROMPT,
    thinking: bool = False,
    one_label_per_cluster: bool = False,
) -> PipelineResult:
    """Create a new `RunLog` for each run: its clock starts when it is created.

    The app uses the defaults: Haiku extraction and Sonnet summaries. The other options are
    for the benchmark. `one_label_per_cluster` gives near-duplicates one theme and severity.
    """
    try:
        clusters = cluster_items(items, log.settings, embedder)
        cluster_ids = {i: cluster.cluster_id for cluster in clusters for i in cluster.member_ids}
        raw = extract_feedback(items, cluster_ids, client, log, extraction_model, prompt, thinking)
        extraction = unify_clusters(raw) if one_label_per_cluster else raw
        brief = build_brief(items, extraction, client, log, dataset, writer_model)
    finally:
        totals = log.finish(items=len(items))
    return PipelineResult(brief, clusters, extraction, raw, totals)
