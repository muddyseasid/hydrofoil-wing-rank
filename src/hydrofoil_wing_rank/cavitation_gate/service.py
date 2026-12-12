"""Cross-batch cavitation drift gate with overflow-safe shard reliability weights."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import math
from typing import Iterable

from hydrofoil_wing_rank.cavitation_gate.contracts import (
    CavitationGateConfig,
    GateDecision,
    ShardHealthStatus,
    StalledFoilRecord,
)
from hydrofoil_wing_rank.foil_cand_intake.contracts import CanonicalFoilCandidate
from hydrofoil_wing_rank.wing_shard_scorer.contracts import ShardScoreSummary

_QUANT_12 = Decimal("0.000000000001")
_MIN_EXP_ARG = -700.0
_ROBUST_Z_CONSISTENCY = Fraction("0.6745")


def safe_softmax_weights(
    logits_by_id: dict[int, float],
    temperature: float = 1.0,
) -> dict[int, float]:
    """Compute overflow/underflow-safe normalized weights via maximum shifting."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    if not logits_by_id:
        return {}
    ordered_ids = sorted(logits_by_id.keys())
    scaled: dict[int, float] = {}
    for sid in ordered_ids:
        raw = float(logits_by_id[sid])
        if not math.isfinite(raw):
            raise ValueError(f"non-finite logit for shard {sid}")
        scaled[sid] = raw / temperature

    max_logit = max(scaled.values())
    exps: dict[int, float] = {}
    total = 0.0
    for sid in ordered_ids:
        shifted = scaled[sid] - max_logit
        val = 0.0 if shifted < _MIN_EXP_ARG else math.exp(shifted)
        exps[sid] = val
        total += val

    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / float(len(ordered_ids))
        return {sid: round(uniform, 12) for sid in ordered_ids}

    weights: dict[int, float] = {}
    for sid in ordered_ids:
        w_dec = Decimal(f"{exps[sid] / total:.16f}").quantize(
            _QUANT_12, rounding=ROUND_HALF_EVEN
        )
        weights[sid] = float(w_dec)

    # Rebalance rounding residual deterministically onto the highest-weight shard.
    residual = Decimal("1.000000000000") - sum(
        Decimal(f"{weights[sid]:.12f}") for sid in ordered_ids
    )
    if residual != 0:
        anchor_sid = max(ordered_ids, key=lambda s: (weights[s], -s))
        adjusted = Decimal(f"{weights[anchor_sid]:.12f}") + residual
        weights[anchor_sid] = float(adjusted.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN))
    return weights


def _to_frac(value: float) -> Fraction:
    return Fraction(Decimal(f"{float(value):.12f}"))


def _frac_to_float_12(value: Fraction) -> float:
    with localcontext() as ctx:
        ctx.prec = 34
        dec = Decimal(value.numerator) / Decimal(value.denominator)
        return float(dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN))


def _fraction_median(sorted_values: list[Fraction]) -> Fraction:
    """Median of an already-sorted non-empty list of exact Fractions."""
    count = len(sorted_values)
    mid = count // 2
    if count % 2 == 1:
        return sorted_values[mid]
    return (sorted_values[mid - 1] + sorted_values[mid]) / Fraction(2)


class CavitationGateService:
    """Monitors cavitation stall drift, weights active shards, and fences versions."""

    def __init__(
        self,
        config: CavitationGateConfig | None = None,
        version_epoch: int = 0,
    ) -> None:
        self._config = config or CavitationGateConfig()
        self._config.validate()
        self._version_epoch = int(version_epoch)
        self._baseline_samples: list[Fraction] = []
        self._quarantine_strikes: dict[int, int] = {}

    @property
    def config(self) -> CavitationGateConfig:
        return self._config

    @property
    def version_epoch(self) -> int:
        return self._version_epoch

    def advance_version(self, next_version_epoch: int) -> None:
        """Advance the active policy version epoch without wiping healthy baseline."""
        if int(next_version_epoch) < self._version_epoch:
            raise ValueError("cannot move version_epoch backward without rollback reset")
        self._version_epoch = int(next_version_epoch)

    def reset_for_version(self, new_version_epoch: int) -> None:
        """Atomically wipe drift baseline and quarantine state on version rollback."""
        self._baseline_samples.clear()
        self._quarantine_strikes.clear()
        self._version_epoch = int(new_version_epoch)

    def screen_candidates(
        self,
        candidates: Iterable[CanonicalFoilCandidate],
        version_epoch: int,
    ) -> tuple[StalledFoilRecord, ...]:
        """Mark individual stalled / gross-corruption foils from raw candidates.

        Runs BEFORE feature normalization so that removing a marked foil also
        removes its influence on bucket means/variances and therefore on every
        downstream z-score, score, rank, and weight update. Two deterministic
        signals are used per candidate:

        1. direct cavitation-stall threshold breach on the foil's own risk reading;
        2. a robust median/MAD extreme-measurement rule on the raw scoring columns
           (lift-to-drag, chord camber, takeoff speed), which stays resistant to
           the bad value itself inflating the scale (unlike mean/std z-scores).

        The check is linear in candidate count and deterministic on canonical
        sort order. Whole-shard quarantine in :meth:`evaluate_shards` remains as
        the cross-batch backstop for shard-wide drift.
        """
        if int(version_epoch) != self._version_epoch:
            raise ValueError(
                f"cavitation gate fence rejected epoch={version_epoch}, active={self._version_epoch}"
            )
        ordered = tuple(sorted(candidates, key=lambda c: c.sort_key))
        if not ordered:
            return ()

        threshold = self._config.effective_foil_stall_threshold
        robust_cutoff = float(self._config.extreme_feature_z)

        # Per-bucket robust scale statistics for the unbounded scoring columns.
        column_fields = (
            ("z_lift_drag_source", "lift_drag_ratio"),
            ("z_chord_camber_source", "chord_camber_pct"),
            ("z_takeoff_speed_source", "takeoff_knots"),
        )
        robust_scale: dict[tuple[str, str], dict[str, tuple[Fraction, Fraction]]] = {}
        if robust_cutoff > 0.0:
            buckets: dict[str, list[CanonicalFoilCandidate]] = {}
            for cand in ordered:
                buckets.setdefault(cand.bucket_key, []).append(cand)
            for bucket_key, members in buckets.items():
                scales: dict[str, tuple[Fraction, Fraction]] = {}
                for _label, field_name in column_fields:
                    values = sorted(_to_frac(getattr(c, field_name)) for c in members)
                    median = _fraction_median(values)
                    deviations = sorted(abs(v - median) for v in values)
                    mad = _fraction_median(deviations)
                    scales[field_name] = (median, mad)
                robust_scale[bucket_key] = scales

        records: list[StalledFoilRecord] = []
        for cand in ordered:
            reasons: list[str] = []
            evidence: dict[str, float] = {
                "cavitation_risk": round(float(cand.cavitation_risk), 12),
                "stall_risk_threshold": threshold,
            }
            cav = float(cand.cavitation_risk)
            if cav >= threshold:
                reasons.append("cavitation_stall")

            if robust_cutoff > 0.0:
                scales = robust_scale.get(cand.bucket_key, {})
                for _label, field_name in column_fields:
                    median, mad = scales[field_name]
                    if mad <= 0:
                        # Constant (zero-spread) column: no robust scale to judge
                        # deviations; constant rigging conditions are healthy.
                        continue
                    value = _to_frac(getattr(cand, field_name))
                    # Robust z with the standard 0.6745 consistency factor.
                    robust_z = float((value - median) / (_ROBUST_Z_CONSISTENCY * mad))
                    evidence[field_name + "_robust_z"] = round(robust_z, 6)
                    if abs(robust_z) >= robust_cutoff:
                        reasons.append("extreme_measurement_outlier")
                        evidence[field_name + "_median"] = _frac_to_float_12(median)
                        evidence[field_name + "_mad"] = _frac_to_float_12(mad)
                evidence["extreme_feature_z"] = robust_cutoff

            if reasons:
                primary = "cavitation_stall" if "cavitation_stall" in reasons else reasons[0]
                records.append(
                    StalledFoilRecord(
                        race_class=cand.race_class,
                        foil_sku=cand.foil_sku,
                        query_seq=int(cand.query_seq),
                        query_id=cand.query_id,
                        shard_id=int(cand.shard_id),
                        reason="+".join(dict.fromkeys(reasons)) or primary,
                        cavitation_risk=cav,
                        evidence=evidence,
                    )
                )
        return tuple(records)

    def commit_healthy_baseline(self, decision: GateDecision) -> int:
        """Commit the healthy cavitation samples implied by an existing decision.

        This lets the orchestration evaluate the gate exactly once per batch (the
        decision already increments per-shard strike counters) and later persist the
        sliding baseline without re-evaluating the same summaries a second time.
        Returns the number of baseline samples appended.
        """
        healthy = [
            _to_frac(status.mean_cavitation_risk)
            for status in decision.shard_statuses
            if not status.quarantined
        ]
        if healthy:
            self._baseline_samples.extend(healthy)
            if len(self._baseline_samples) > 128:
                self._baseline_samples = self._baseline_samples[-128:]
        return len(healthy)

    def _baseline_mean_std(self) -> tuple[float, float]:
        if not self._baseline_samples:
            return 0.0, 0.0
        anchor = self._baseline_samples[0]
        count = len(self._baseline_samples)
        sum_d = Fraction(0)
        sum_sq = Fraction(0)
        for sample in self._baseline_samples:
            diff = sample - anchor
            sum_d += diff
            sum_sq += diff * diff
        n_frac = Fraction(count)
        mean_d = sum_d / n_frac
        mean_val = anchor + mean_d
        with localcontext() as ctx:
            ctx.prec = 34
            mean_f = float(
                (Decimal(mean_val.numerator) / Decimal(mean_val.denominator)).quantize(
                    _QUANT_12, rounding=ROUND_HALF_EVEN
                )
            )
            if count < 2:
                return mean_f, 0.0
            var_val = (sum_sq - sum_d * mean_d) / n_frac
            if var_val <= 0:
                return mean_f, 0.0
            std_f = float(
                (Decimal(var_val.numerator) / Decimal(var_val.denominator))
                .sqrt()
                .quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
            )
            return mean_f, std_f

    def evaluate_shards(
        self,
        shard_summaries: Iterable[ShardScoreSummary],
        version_epoch: int,
        commit_baseline: bool = True,
    ) -> GateDecision:
        """Evaluate shard cavitation risk, compute weights, and quarantine outliers."""
        if int(version_epoch) != self._version_epoch:
            raise ValueError(
                f"cavitation gate fence rejected epoch={version_epoch}, active={self._version_epoch}"
            )
        ordered = sorted(shard_summaries, key=lambda s: s.shard_id)
        if not ordered:
            return GateDecision(
                version_epoch=self._version_epoch,
                evaluated_shards=0,
                quarantined_shards=(),
                shard_weights={},
                shard_statuses=(),
                gate_passed=True,
                drift_alert=False,
            )

        base_mean, base_std = self._baseline_mean_std()
        active_logits: dict[int, float] = {}
        quarantined_ids: list[int] = []
        raw_assessments: list[tuple[ShardScoreSummary, float, bool, str]] = []
        drift_alert = False

        for summary in ordered:
            mean_cav = float(summary.mean_cavitation_risk)
            max_cav = float(summary.max_cavitation_risk)
            if len(self._baseline_samples) >= 2:
                denom = max(base_std, 0.05)
                drift_z = max(0.0, (mean_cav - base_mean) / denom)
            else:
                drift_z = 0.0

            stall_breach = (
                max_cav >= self._config.stall_risk_threshold
                or mean_cav >= self._config.stall_risk_threshold
            )
            drift_breach = drift_z >= self._config.drift_z_threshold
            is_faulty = stall_breach or drift_breach

            if is_faulty:
                strikes = self._quarantine_strikes.get(summary.shard_id, 0) + 1
                self._quarantine_strikes[summary.shard_id] = strikes
                quarantined = strikes >= self._config.quarantine_consecutive_limit
                if drift_breach:
                    drift_alert = True
                reason = (
                    "cavitation_stall_threshold"
                    if stall_breach
                    else "cross_batch_cavitation_drift"
                )
            else:
                self._quarantine_strikes[summary.shard_id] = 0
                quarantined = False
                reason = "healthy"

            if quarantined:
                quarantined_ids.append(summary.shard_id)
            else:
                # Higher reliability logit for lower cavitation risk and higher mean score.
                logit = (
                    float(summary.mean_score)
                    - 2.0 * mean_cav
                    - 0.5 * drift_z
                )
                active_logits[summary.shard_id] = logit

            raw_assessments.append((summary, round(drift_z, 6), quarantined, reason))

        active_weights = safe_softmax_weights(
            active_logits, temperature=self._config.softmax_temperature
        )

        statuses: list[ShardHealthStatus] = []
        all_weights: dict[int, float] = {}
        healthy_cav_samples: list[Fraction] = []
        for summary, drift_z, quarantined, reason in raw_assessments:
            weight = 0.0 if quarantined else active_weights.get(summary.shard_id, 0.0)
            all_weights[summary.shard_id] = weight
            if not quarantined:
                healthy_cav_samples.append(_to_frac(summary.mean_cavitation_risk))
            statuses.append(
                ShardHealthStatus(
                    shard_id=summary.shard_id,
                    mean_cavitation_risk=summary.mean_cavitation_risk,
                    max_cavitation_risk=summary.max_cavitation_risk,
                    drift_score=drift_z,
                    reliability_weight=weight,
                    quarantined=quarantined,
                    reason=reason,
                )
            )

        if commit_baseline and healthy_cav_samples:
            self._baseline_samples.extend(healthy_cav_samples)
            # Keep bounded sliding baseline window for O(1) memory overhead.
            if len(self._baseline_samples) > 128:
                self._baseline_samples = self._baseline_samples[-128:]

        gate_passed = len(active_logits) > 0
        return GateDecision(
            version_epoch=self._version_epoch,
            evaluated_shards=len(ordered),
            quarantined_shards=tuple(sorted(quarantined_ids)),
            shard_weights=all_weights,
            shard_statuses=tuple(statuses),
            gate_passed=gate_passed,
            drift_alert=drift_alert,
        )
