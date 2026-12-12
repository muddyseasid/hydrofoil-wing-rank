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
)
from hydrofoil_wing_rank.wing_shard_scorer.contracts import ShardScoreSummary

_QUANT_12 = Decimal("0.000000000001")
_MIN_EXP_ARG = -700.0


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
