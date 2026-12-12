"""Data contracts for hydrofoil carbon-wing candidate intake."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IntakeConfig:
    """Configuration boundaries for causal filtering and shard assignment."""

    causal_cutoff_ts: int = 1735689600
    shard_count: int = 4
    min_wind_knots: float = 5.0
    max_wind_knots: float = 55.0
    min_area_cm2: float = 250.0
    max_area_cm2: float = 2500.0

    def validate(self) -> None:
        if self.shard_count < 1:
            raise ValueError("shard_count must be >= 1")
        if self.min_wind_knots <= 0.0 or self.max_wind_knots <= self.min_wind_knots:
            raise ValueError("invalid wind_knots range")
        if self.min_area_cm2 <= 0.0 or self.max_area_cm2 <= self.min_area_cm2:
            raise ValueError("invalid front_wing_area_cm2 range")


@dataclass(frozen=True)
class RawFoilCandidate:
    """Unvalidated candidate hydrofoil carbon-wing record for a windsurfing query."""

    query_id: str
    race_class: str
    foil_sku: str
    query_seq: int
    catalog_ts: int
    front_wing_area_cm2: float
    aspect_ratio: float
    stabilizer_shim_deg: float
    wind_knots: float
    rider_weight_kg: float
    lift_drag_ratio: float
    chord_camber_pct: float
    takeoff_knots: float
    cavitation_risk: float = 0.1
    in_stock: bool = True
    is_padding: bool = False
    batch_key: str = "default-batch"
    label_relevance: float = 0.5

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RawFoilCandidate:
        return cls(
            query_id=str(payload["query_id"]),
            race_class=str(payload["race_class"]),
            foil_sku=str(payload["foil_sku"]),
            query_seq=int(payload["query_seq"]),
            catalog_ts=int(payload["catalog_ts"]),
            front_wing_area_cm2=float(payload["front_wing_area_cm2"]),
            aspect_ratio=float(payload["aspect_ratio"]),
            stabilizer_shim_deg=float(payload["stabilizer_shim_deg"]),
            wind_knots=float(payload["wind_knots"]),
            rider_weight_kg=float(payload["rider_weight_kg"]),
            lift_drag_ratio=float(payload["lift_drag_ratio"]),
            chord_camber_pct=float(payload["chord_camber_pct"]),
            takeoff_knots=float(payload["takeoff_knots"]),
            cavitation_risk=float(payload.get("cavitation_risk", 0.1)),
            in_stock=bool(payload.get("in_stock", True)),
            is_padding=bool(payload.get("is_padding", False)),
            batch_key=str(payload.get("batch_key", "default-batch")),
            label_relevance=float(payload.get("label_relevance", 0.5)),
        )


@dataclass(frozen=True)
class CanonicalFoilCandidate:
    """Validated, canonically keyed and shard-routed hydrofoil candidate."""

    query_id: str
    race_class: str
    foil_sku: str
    query_seq: int
    catalog_ts: int
    shard_id: int
    batch_key: str
    front_wing_area_cm2: float
    aspect_ratio: float
    stabilizer_shim_deg: float
    wind_knots: float
    rider_weight_kg: float
    lift_drag_ratio: float
    chord_camber_pct: float
    takeoff_knots: float
    cavitation_risk: float
    label_relevance: float

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.race_class, self.foil_sku, self.query_seq)

    @property
    def sort_key(self) -> tuple[str, str, int, str]:
        return (self.race_class, self.foil_sku, self.query_seq, self.query_id)

    @property
    def bucket_key(self) -> str:
        return f"{self.race_class}::{self.query_id}"


@dataclass(frozen=True)
class IntakeReport:
    """Summary of an intake validation and shard-routing pass."""

    accepted: tuple[CanonicalFoilCandidate, ...]
    dropped_causal: int
    dropped_masked: int
    dropped_non_finite: int
    dropped_bounds: int
    dropped_duplicate: int
    shard_histogram: dict[int, int]
