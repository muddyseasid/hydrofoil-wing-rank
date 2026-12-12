"""Intake validation, causal cutoff enforcement, and canonical shard routing."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable

from hydrofoil_wing_rank.foil_cand_intake.contracts import (
    CanonicalFoilCandidate,
    IntakeConfig,
    IntakeReport,
    RawFoilCandidate,
)


def canonical_shard_for_key(
    race_class: str,
    foil_sku: str,
    query_seq: int,
    shard_count: int,
) -> int:
    """Route a canonical candidate key deterministically across shards."""
    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    token = f"{race_class.strip()}|{foil_sku.strip()}|{int(query_seq)}".encode("utf-8")
    digest = hashlib.blake2b(token, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % shard_count


class FoilCandidateIntakeService:
    """Filters, validates, and routes hydrofoil carbon-wing candidates."""

    def __init__(self, config: IntakeConfig | None = None) -> None:
        self._config = config or IntakeConfig()
        self._config.validate()

    @property
    def config(self) -> IntakeConfig:
        return self._config

    def _has_finite_numerics(self, cand: RawFoilCandidate) -> bool:
        numeric_fields = (
            cand.front_wing_area_cm2,
            cand.aspect_ratio,
            cand.stabilizer_shim_deg,
            cand.wind_knots,
            cand.rider_weight_kg,
            cand.lift_drag_ratio,
            cand.chord_camber_pct,
            cand.takeoff_knots,
            cand.cavitation_risk,
            cand.label_relevance,
        )
        for value in numeric_fields:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            if not math.isfinite(float(value)):
                return False
        return True

    def _within_physical_bounds(self, cand: RawFoilCandidate) -> bool:
        cfg = self._config
        if not (cfg.min_area_cm2 <= cand.front_wing_area_cm2 <= cfg.max_area_cm2):
            return False
        if not (cfg.min_wind_knots <= cand.wind_knots <= cfg.max_wind_knots):
            return False
        if not (3.0 <= cand.aspect_ratio <= 22.0):
            return False
        if not (-6.0 <= cand.stabilizer_shim_deg <= 6.0):
            return False
        if not (35.0 <= cand.rider_weight_kg <= 150.0):
            return False
        if not (0.0 <= cand.cavitation_risk <= 1.5):
            return False
        if not (0.0 <= cand.label_relevance <= 1.0):
            return False
        if cand.query_seq < 0:
            return False
        if not cand.query_id.strip() or not cand.race_class.strip() or not cand.foil_sku.strip():
            return False
        return True

    def ingest(
        self,
        raw_candidates: Iterable[RawFoilCandidate],
        cutoff_ts: int | None = None,
        batch_key_override: str | None = None,
    ) -> IntakeReport:
        """Validate, filter, deduplicate, and canonically order candidates."""
        effective_cutoff = (
            self._config.causal_cutoff_ts if cutoff_ts is None else int(cutoff_ts)
        )
        dropped_causal = 0
        dropped_masked = 0
        dropped_non_finite = 0
        dropped_bounds = 0
        dropped_duplicate = 0

        dedup_map: dict[tuple[str, str, int, str], CanonicalFoilCandidate] = {}

        for raw in raw_candidates:
            if raw.is_padding or not raw.in_stock:
                dropped_masked += 1
                continue
            if not self._has_finite_numerics(raw):
                dropped_non_finite += 1
                continue
            if int(raw.catalog_ts) > effective_cutoff:
                dropped_causal += 1
                continue
            if not self._within_physical_bounds(raw):
                dropped_bounds += 1
                continue

            race_class = raw.race_class.strip()
            foil_sku = raw.foil_sku.strip()
            query_id = raw.query_id.strip()
            query_seq = int(raw.query_seq)
            shard_id = canonical_shard_for_key(
                race_class=race_class,
                foil_sku=foil_sku,
                query_seq=query_seq,
                shard_count=self._config.shard_count,
            )
            b_key = (
                batch_key_override
                if batch_key_override is not None
                else raw.batch_key.strip() or "default-batch"
            )
            canonical = CanonicalFoilCandidate(
                query_id=query_id,
                race_class=race_class,
                foil_sku=foil_sku,
                query_seq=query_seq,
                catalog_ts=int(raw.catalog_ts),
                shard_id=shard_id,
                batch_key=b_key,
                front_wing_area_cm2=float(raw.front_wing_area_cm2),
                aspect_ratio=float(raw.aspect_ratio),
                stabilizer_shim_deg=float(raw.stabilizer_shim_deg),
                wind_knots=float(raw.wind_knots),
                rider_weight_kg=float(raw.rider_weight_kg),
                lift_drag_ratio=float(raw.lift_drag_ratio),
                chord_camber_pct=float(raw.chord_camber_pct),
                takeoff_knots=float(raw.takeoff_knots),
                cavitation_risk=float(raw.cavitation_risk),
                label_relevance=float(raw.label_relevance),
            )
            dedup_key = canonical.sort_key
            existing = dedup_map.get(dedup_key)
            if existing is None:
                dedup_map[dedup_key] = canonical
            else:
                dropped_duplicate += 1
                # Keep the earliest causal catalog timestamp deterministically.
                if canonical.catalog_ts < existing.catalog_ts:
                    dedup_map[dedup_key] = canonical

        ordered = tuple(sorted(dedup_map.values(), key=lambda c: c.sort_key))
        histogram: dict[int, int] = {
            sid: 0 for sid in range(self._config.shard_count)
        }
        for item in ordered:
            histogram[item.shard_id] = histogram.get(item.shard_id, 0) + 1

        return IntakeReport(
            accepted=ordered,
            dropped_causal=dropped_causal,
            dropped_masked=dropped_masked,
            dropped_non_finite=dropped_non_finite,
            dropped_bounds=dropped_bounds,
            dropped_duplicate=dropped_duplicate,
            shard_histogram=histogram,
        )

    def partition_by_shard(
        self,
        candidates: Iterable[CanonicalFoilCandidate],
    ) -> dict[int, tuple[CanonicalFoilCandidate, ...]]:
        """Group canonical candidates by deterministic shard identifier."""
        grouped: dict[int, list[CanonicalFoilCandidate]] = {
            sid: [] for sid in range(self._config.shard_count)
        }
        for cand in candidates:
            grouped.setdefault(cand.shard_id, []).append(cand)
        return {
            sid: tuple(sorted(items, key=lambda c: c.sort_key))
            for sid, items in sorted(grouped.items())
        }
