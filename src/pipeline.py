"""Run steps 1 to 5 end to end. The app and the eval runner share this entry point."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import anthropic

from src.brief import build_brief
from src.clustering import Cluster, Embedder, cluster_items
from src.extraction import ExtractionResult, extract_feedback
from src.schemas import FeedbackItem, MorningBrief
from src.telemetry import RunLog, RunTotals


@dataclass(frozen=True)
class PipelineResult:
    brief: MorningBrief
    clusters: list[Cluster]
    extraction: ExtractionResult
    totals: RunTotals


def run_pipeline(
    items: Sequence[FeedbackItem],
    dataset: str,
    client: anthropic.Anthropic,
    log: RunLog,
    embedder: Embedder | None = None,
) -> PipelineResult:
    """Create a new `RunLog` for each run: its clock starts when it is created."""
    try:
        clusters = cluster_items(items, log.settings, embedder)
        cluster_ids = {i: cluster.cluster_id for cluster in clusters for i in cluster.member_ids}
        extraction = extract_feedback(items, cluster_ids, client, log)
        brief = build_brief(items, extraction, client, log, dataset)
    finally:
        totals = log.finish(items=len(items))
    return PipelineResult(brief, clusters, extraction, totals)
