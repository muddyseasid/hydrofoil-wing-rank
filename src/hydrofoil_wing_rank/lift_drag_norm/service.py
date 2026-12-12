"""Shifted exact rational feature normalization with zero-variance guards."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Iterable

from hydrofoil_wing_rank.foil_cand_intake.contracts import CanonicalFoilCandidate
from hydrofoil_wing_rank.lift_drag_norm.contracts import (
    BucketNormStats,
    NormBatchOutput,
    NormalizedFoilFeature,
    ShiftedMomentState,
)

_QUANT_12 = Decimal("0.000000000001")


def _to_exact_fraction(value: float) -> Fraction:
    """Convert float measurement to exact compact rational representation."""
    return Fraction(Decimal(f"{float(value):.12f}"))


def _fraction_to_decimal_12(value: Fraction) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 34
        dec = Decimal(value.numerator) / Decimal(value.denominator)
        return dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)


def _fraction_sqrt_decimal(value: Fraction) -> Decimal:
    if value <= 0:
        return Decimal("0.000000000000")
    with localcontext() as ctx:
        ctx.prec = 34
        dec = Decimal(value.numerator) / Decimal(value.denominator)
        return dec.sqrt().quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)


def _rebase_moment(state: ShiftedMomentState, new_anchor: Fraction) -> ShiftedMomentState:
    """Shift exact sufficient statistics to a new reference anchor."""
    if state.count == 0 or state.anchor == new_anchor:
        return state
    delta = state.anchor - new_anchor
    n_frac = Fraction(state.count)
    new_sum = state.sum_delta + n_frac * delta
    new_sum_sq = (
        state.sum_sq_delta
        + Fraction(2) * delta * state.sum_delta
        + n_frac * delta * delta
    )
    return ShiftedMomentState(
        count=state.count,
        anchor=new_anchor,
        sum_delta=new_sum,
        sum_sq_delta=new_sum_sq,
    )


def merge_shifted_moments(
    left: ShiftedMomentState,
    right: ShiftedMomentState,
    target_anchor: Fraction | None = None,
) -> ShiftedMomentState:
    """Merge two exact shifted moment states without precision loss."""
    if left.count == 0:
        return right if target_anchor is None else _rebase_moment(right, target_anchor)
    if right.count == 0:
        return left if target_anchor is None else _rebase_moment(left, target_anchor)
    anchor = target_anchor if target_anchor is not None else min(left.anchor, right.anchor)
    l_rebased = _rebase_moment(left, anchor)
    r_rebased = _rebase_moment(right, anchor)
    return ShiftedMomentState(
        count=l_rebased.count + r_rebased.count,
        anchor=anchor,
        sum_delta=l_rebased.sum_delta + r_rebased.sum_delta,
        sum_sq_delta=l_rebased.sum_sq_delta + r_rebased.sum_sq_delta,
    )


def _build_moment(values: list[Fraction]) -> ShiftedMomentState:
    if not values:
        return ShiftedMomentState.empty()
    anchor = values[0]
    sum_d = Fraction(0)
    sum_sq = Fraction(0)
    for val in values:
        diff = val - anchor
        sum_d += diff
        sum_sq += diff * diff
    return ShiftedMomentState(
        count=len(values),
        anchor=anchor,
        sum_delta=sum_d,
        sum_sq_delta=sum_sq,
    )


def _moment_mean_var(state: ShiftedMomentState) -> tuple[Fraction, Fraction, bool]:
    if state.count == 0:
        return Fraction(0), Fraction(0), True
    n_frac = Fraction(state.count)
    mean_delta = state.sum_delta / n_frac
    mean_val = state.anchor + mean_delta
    if state.count < 2:
        return mean_val, Fraction(0), True
    raw_var = (state.sum_sq_delta - state.sum_delta * mean_delta) / n_frac
    if raw_var <= 0:
        return mean_val, Fraction(0), True
    return mean_val, raw_var, False


def _compute_z_score(value: Fraction, mean_val: Fraction, var_val: Fraction, is_zero_var: bool) -> float:
    if is_zero_var or var_val <= 0:
        return 0.0
    std_dec = _fraction_sqrt_decimal(var_val)
    if std_dec == 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 34
        diff_frac = value - mean_val
        diff_dec = Decimal(diff_frac.numerator) / Decimal(diff_frac.denominator)
        z_dec = (diff_dec / std_dec).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        return float(z_dec)


class LiftDragNormalizer:
    """First-valid-candidate anchored normalizer supporting batch & shard merges."""

    def __init__(self, version_epoch: int = 0) -> None:
        self._version_epoch = int(version_epoch)
        self._staged_by_batch: dict[str, list[CanonicalFoilCandidate]] = {}

    @property
    def version_epoch(self) -> int:
        return self._version_epoch

    def reset_for_version(self, new_version_epoch: int) -> None:
        """Atomically wipe staged candidates and advance the normalization fence."""
        self._staged_by_batch.clear()
        self._version_epoch = int(new_version_epoch)

    def stage_candidates(
        self,
        candidates: Iterable[CanonicalFoilCandidate],
        batch_key: str,
        version_epoch: int | None = None,
    ) -> int:
        """Stage canonical candidates into the active normalization window."""
        if version_epoch is not None and int(version_epoch) != self._version_epoch:
            raise ValueError(
                f"stale version_epoch={version_epoch}, active={self._version_epoch}"
            )
        items = list(candidates)
        if not items:
            return 0
        bucket = self._staged_by_batch.setdefault(batch_key, [])
        bucket.extend(items)
        return len(items)

    def retract_batch(self, batch_key: str) -> int:
        """Remove staged candidates belonging to a revoked batch."""
        removed = self._staged_by_batch.pop(batch_key, [])
        return len(removed)

    def _canonical_staged_candidates(self) -> tuple[CanonicalFoilCandidate, ...]:
        dedup: dict[tuple[str, str, int, str], CanonicalFoilCandidate] = {}
        for batch_items in self._staged_by_batch.values():
            for cand in batch_items:
                existing = dedup.get(cand.sort_key)
                if existing is None or cand.catalog_ts < existing.catalog_ts:
                    dedup[cand.sort_key] = cand
        return tuple(sorted(dedup.values(), key=lambda c: c.sort_key))

    def finalize_staged(
        self,
        expected_buckets: Iterable[str] = (),
    ) -> NormBatchOutput:
        """Normalize all staged candidates using canonical first-valid anchors."""
        return self.normalize_candidates(
            self._canonical_staged_candidates(),
            expected_buckets=expected_buckets,
        )

    def normalize_candidates(
        self,
        candidates: Iterable[CanonicalFoilCandidate],
        expected_buckets: Iterable[str] = (),
    ) -> NormBatchOutput:
        """Compute exact offset-invariant z-scores grouped by (race_class, query_id)."""
        ordered = tuple(sorted(candidates, key=lambda c: c.sort_key))
        grouped: dict[str, list[CanonicalFoilCandidate]] = {}
        for cand in ordered:
            grouped.setdefault(cand.bucket_key, []).append(cand)

        empty_buckets_list: list[str] = []
        for req_bucket in sorted(set(expected_buckets)):
            if req_bucket not in grouped or not grouped[req_bucket]:
                empty_buckets_list.append(req_bucket)

        bucket_stats: dict[str, BucketNormStats] = {}
        normalized_items: list[NormalizedFoilFeature] = []

        for b_key in sorted(grouped.keys()):
            members = grouped[b_key]
            # Anchor is deterministically the first-valid candidate in canonical key order.
            ld_vals = [_to_exact_fraction(m.lift_drag_ratio) for m in members]
            camber_vals = [_to_exact_fraction(m.chord_camber_pct) for m in members]
            takeoff_vals = [_to_exact_fraction(m.takeoff_knots) for m in members]

            m_ld = _build_moment(ld_vals)
            m_camber = _build_moment(camber_vals)
            m_takeoff = _build_moment(takeoff_vals)

            mean_ld, var_ld, zv_ld = _moment_mean_var(m_ld)
            mean_cb, var_cb, zv_cb = _moment_mean_var(m_camber)
            mean_to, var_to, zv_to = _moment_mean_var(m_takeoff)

            bucket_stats[b_key] = BucketNormStats(
                bucket_key=b_key,
                count=len(members),
                anchor_ld=str(_fraction_to_decimal_12(m_ld.anchor)),
                anchor_camber=str(_fraction_to_decimal_12(m_camber.anchor)),
                anchor_takeoff=str(_fraction_to_decimal_12(m_takeoff.anchor)),
                mean_ld=float(_fraction_to_decimal_12(mean_ld)),
                std_ld=float(_fraction_sqrt_decimal(var_ld)),
                mean_camber=float(_fraction_to_decimal_12(mean_cb)),
                std_camber=float(_fraction_sqrt_decimal(var_cb)),
                mean_takeoff=float(_fraction_to_decimal_12(mean_to)),
                std_takeoff=float(_fraction_sqrt_decimal(var_to)),
                zero_var_flags=(zv_ld, zv_cb, zv_to),
                version_epoch=self._version_epoch,
            )

            for cand, f_ld, f_cb, f_to in zip(members, ld_vals, camber_vals, takeoff_vals):
                normalized_items.append(
                    NormalizedFoilFeature(
                        candidate_key=cand.canonical_key,
                        query_id=cand.query_id,
                        race_class=cand.race_class,
                        foil_sku=cand.foil_sku,
                        query_seq=cand.query_seq,
                        shard_id=cand.shard_id,
                        batch_key=cand.batch_key,
                        z_lift_drag=_compute_z_score(f_ld, mean_ld, var_ld, zv_ld),
                        z_chord_camber=_compute_z_score(f_cb, mean_cb, var_cb, zv_cb),
                        z_takeoff_speed=_compute_z_score(f_to, mean_to, var_to, zv_to),
                        shim_angle_deg=cand.stabilizer_shim_deg,
                        wind_knots=cand.wind_knots,
                        cavitation_risk=cand.cavitation_risk,
                        label_relevance=cand.label_relevance,
                        version_epoch=self._version_epoch,
                    )
                )

        normalized_items.sort(key=lambda f: f.sort_key)
        return NormBatchOutput(
            features=tuple(normalized_items),
            bucket_stats=bucket_stats,
            empty_buckets=tuple(empty_buckets_list),
            version_epoch=self._version_epoch,
        )
