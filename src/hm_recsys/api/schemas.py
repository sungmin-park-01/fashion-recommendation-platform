from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class Recommendation(BaseModel):
    article_id: str
    rank: int
    ranking_score: float
    sources: list[str]
    is_fallback: bool


class Recommendations(BaseModel):
    user_id: str
    model_version: str
    strategy: Literal["hybrid", "popularity"]
    fallback_used: bool
    requested_k: int
    returned_count: int
    recommendations: list[Recommendation]
    latency_ms: float


class SimilarItem(BaseModel):
    article_id: str
    rank: int
    similarity: float


class SimilarItems(BaseModel):
    item_id: str
    model_version: str
    returned_count: int
    similar_items: list[SimilarItem]
    latency_ms: float


class Ready(BaseModel):
    status: Literal["ready"]
    model_loaded: bool
    model_version: str


class ModelInfo(BaseModel):
    model_version: str
    snapshot_id: str
    model_type: str
    retrieval_sources: list[str]
    ranking_model: str
    feature_count: int
    candidate_k: int
    model_cutoff: str
    bundle_schema_version: int
    model_loaded_at: datetime
