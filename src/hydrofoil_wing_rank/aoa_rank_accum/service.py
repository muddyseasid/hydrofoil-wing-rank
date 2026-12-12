"""Pairwise margin gradient accumulator with L2 clipping and rollback fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import hashlib
import math
from typing import Iterable

from hydrofoil_wing_rank.aoa_rank_accum.contracts import (
    AoAAccumConfig,
    StagedGradientSummary,
    WeightUpdateSnapshot,
)
from hydrofoil_wing_rank.wing_shard_scorer.contracts import RankedFoilEntry

_QUANT_12 = Decimal("0.000000000001")
_WEIGHT_DIM = 5
_SCALE_INT = 10 ** 12


def _to_frac(value: float) -> Fraction:
    return Fraction(Decimal(f"{float(value):.12f}"))


def _scaled_12_text(text: str) -> int:
    """Parse a canonical fixed-12-decimal string into integer units of 1e-12."""
    raw = str(text).strip()
    sign = 1
    if raw[:1] in ("+", "-"):
        if raw[0] == "-":
            sign = -1
        raw = raw[1:]
    if "." in raw:
        whole, frac = raw.split(".", 1)
        frac = (frac + "0" * 12)[:12]
    else:
        whole, frac = raw, "0" * 12
    return sign * (int(whole or "0") * _SCALE_INT + int(frac or "0"))


def _scaled_12(value: float) -> int:
    """Return the exact 12-decimal readout of a float as integer units of 1e-12.

    This mirrors :func:`_to_frac`'s canonical ``f"{value:.12f}"`` conversion so
    pairwise hot loops can accumulate exact integer sums instead of constructing
    millions of intermediate ``Fraction`` objects.
    """
    return _scaled_12_text(f"{float(value):.12f}")


def _frac_to_float_12(value: Fraction) -> float:
    with localcontext() as ctx:
        ctx.prec = 34
        dec = Decimal(value.numerator) / Decimal(value.denominator)
        return float(dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN))


def _l2_norm_decimal(vec: list[Fraction]) -> Decimal:
    sq_sum = Fraction(0)
    for item in vec:
        sq_sum += item * item
    if sq_sum <= 0:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = 34
        dec_sq = Decimal(sq_sum.numerator) / Decimal(sq_sum.denominator)
        return dec_sq.sqrt()


class AoARankAccumulator:
    """Accumulates exact pairwise margin gradients across micro-batches."""

    def __init__(
        self,
        initial_weights: tuple[float, float, float, float, float] = (
            0.42,
            0.18,
            0.22,
            0.12,
            0.35,
        ),
        config: AoAAccumConfig | None = None,
        version_epoch: int = 0,
    ) -> None:
        self._config = config or AoAAccumConfig()
        self._config.validate()
        if len(initial_weights) != _WEIGHT_DIM:
            raise ValueError("initial_weights must have length 5")
        self._weights: list[Fraction] = [_to_frac(w) for w in initial_weights]
        self._version_epoch = int(version_epoch)
        self._step_index = 0
        self._staged_by_batch: dict[str, list[RankedFoilEntry]] = {}

    @property
    def version_epoch(self) -> int:
        return self._version_epoch

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def current_weights(self) -> tuple[float, float, float, float, float]:
        vals = tuple(_frac_to_float_12(w) for w in self._weights)
        return (vals[0], vals[1], vals[2], vals[3], vals[4])

    def staged_batch_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._staged_by_batch.keys()))

    def stage_entries(
        self,
        entries: Iterable[RankedFoilEntry],
        batch_key: str,
        version_epoch: int,
    ) -> int:
        """Stage ranked candidates for pairwise gradient accumulation."""
        if int(version_epoch) != self._version_epoch:
            raise ValueError(
                f"version fence rejected epoch={version_epoch}, active={self._version_epoch}"
            )
        items = list(entries)
        if not items:
            return 0
        bucket = self._staged_by_batch.setdefault(batch_key, [])
        bucket.extend(items)
        return len(items)

    def retract_batch(self, batch_key: str) -> int:
        """Remove staged entries belonging to a revoked batch."""
        removed = self._staged_by_batch.pop(batch_key, [])
        return len(removed)

    def rollback_to_version(
        self,
        new_version_epoch: int,
        restored_weights: tuple[float, float, float, float, float],
        restored_step_index: int = 0,
    ) -> int:
        """Atomically wipe staged buffers, restore weights, and advance fence."""
        if len(restored_weights) != _WEIGHT_DIM:
            raise ValueError("restored_weights must have length 5")
        wiped_count = sum(len(v) for v in self._staged_by_batch.values())
        self._staged_by_batch.clear()
        self._weights = [_to_frac(w) for w in restored_weights]
        self._version_epoch = int(new_version_epoch)
        self._step_index = max(0, int(restored_step_index))
        return wiped_count

    def _canonical_staged_entries(self) -> list[RankedFoilEntry]:
        dedup: dict[tuple[str, str, int, str], RankedFoilEntry] = {}
        for b_key in sorted(self._staged_by_batch.keys()):
            for entry in self._staged_by_batch[b_key]:
                key = (entry.race_class, entry.foil_sku, entry.query_seq, entry.query_id)
                dedup[key] = entry
        return [dedup[k] for k in sorted(dedup.keys())]

    def _compute_exact_gradients(self) -> tuple[list[Fraction], int, int]:
        entries = self._canonical_staged_entries()

        # Pre-convert each entry's canonical 12-decimal values once. Pairwise
        # accumulation then runs on exact integer units of 1e-12, which is
        # numerically identical to summing the per-pair Fractions but avoids
        # millions of Decimal/Fraction constructions on thousand-wing batches.
        prepped: list[tuple[RankedFoilEntry, int, int, tuple[int, ...]]] = []
        grouped: dict[tuple[str, str], list[int]] = {}
        for idx, entry in enumerate(entries):
            rel_scaled = _scaled_12(entry.label_relevance)
            score_scaled = _scaled_12_text(entry.score_exact_str)
            vec_scaled = tuple(_scaled_12(dim) for dim in entry.feature_vector)
            prepped.append((entry, rel_scaled, score_scaled, vec_scaled))
            grouped.setdefault((entry.query_id, entry.race_class), []).append(idx)

        margin_scaled = _scaled_12(self._config.margin)
        min_gap_scaled = _scaled_12(self._config.min_relevance_gap)
        grad_int = [0 for _ in range(_WEIGHT_DIM)]
        total_pairs = 0
        active_pairs = 0

        for group_key in sorted(grouped.keys()):
            member_idx = grouped[group_key]
            count = len(member_idx)
            for i in range(count):
                fi = member_idx[i]
                _, f_rel, _, f_vec = prepped[fi]
                for j in range(i + 1, count):
                    si = member_idx[j]
                    _, s_rel, s_score, s_vec = prepped[si]
                    rel_diff = f_rel - s_rel
                    if abs(rel_diff) < min_gap_scaled:
                        continue
                    if rel_diff > 0:
                        winner_idx, loser_idx = fi, si
                        w_score = prepped[winner_idx][2]
                        l_score = prepped[loser_idx][2]
                        w_vec = prepped[winner_idx][3]
                        l_vec = prepped[loser_idx][3]
                    else:
                        winner_idx, loser_idx = si, fi
                        w_score, l_score = s_score, prepped[fi][2]
                        w_vec, l_vec = s_vec, f_vec
                    total_pairs += 1
                    hinge_scaled = margin_scaled - (w_score - l_score)
                    if hinge_scaled > 0:
                        active_pairs += 1
                        for dim in range(_WEIGHT_DIM):
                            # grad_sum[dim] -= winner_feature - loser_feature
                            grad_int[dim] -= w_vec[dim] - l_vec[dim]

        if total_pairs > 0:
            denom_scaled = _SCALE_INT * total_pairs
            grad_avg = [Fraction(grad_int[dim], denom_scaled) for dim in range(_WEIGHT_DIM)]
        else:
            grad_avg = [Fraction(0) for _ in range(_WEIGHT_DIM)]
        return grad_avg, total_pairs, active_pairs

    def _clip_gradient(
        self, grad: list[Fraction]
    ) -> tuple[list[Fraction], float, float, bool]:
        raw_norm_dec = _l2_norm_decimal(grad)
        raw_norm = float(raw_norm_dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN))
        clip_limit = Decimal(f"{self._config.l2_clip_norm:.12f}")
        if raw_norm_dec <= clip_limit or raw_norm_dec == 0:
            return grad, raw_norm, raw_norm, False
        with localcontext() as ctx:
            ctx.prec = 34
            scale_dec = (clip_limit / raw_norm_dec).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        scale_frac = Fraction(scale_dec)
        clipped = [g * scale_frac for g in grad]
        clipped_norm = float(
            _l2_norm_decimal(clipped).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        )
        return clipped, raw_norm, clipped_norm, True

    def summarize_staged(self) -> StagedGradientSummary:
        """Inspect staged pairwise gradients without modifying weights."""
        grad, total_pairs, active_pairs = self._compute_exact_gradients()
        clipped, raw_norm, clipped_norm, was_clipped = self._clip_gradient(grad)
        grad_floats = tuple(_frac_to_float_12(g) for g in clipped)
        return StagedGradientSummary(
            staged_pairs=total_pairs,
            active_margin_pairs=active_pairs,
            staged_batches=self.staged_batch_keys(),
            raw_l2_norm=raw_norm,
            clipped_l2_norm=clipped_norm,
            was_clipped=was_clipped,
            grad_vector=(
                grad_floats[0],
                grad_floats[1],
                grad_floats[2],
                grad_floats[3],
                grad_floats[4],
            ),
            version_epoch=self._version_epoch,
        )

    def apply_staged_update(self, next_version_epoch: int | None = None) -> WeightUpdateSnapshot:
        """Apply clipped pairwise gradient step with regatta decay and clear buffer."""
        grad, total_pairs, _ = self._compute_exact_gradients()
        clipped, raw_norm, clipped_norm, _ = self._clip_gradient(grad)

        decay_denom = 1.0 + self._config.regatta_decay * float(self._step_index)
        eff_lr = float(
            Decimal(f"{self._config.base_lr / decay_denom:.12f}").quantize(
                _QUANT_12, rounding=ROUND_HALF_EVEN
            )
        )
        lr_frac = _to_frac(eff_lr)
        wd_frac = _to_frac(self._config.weight_decay)

        updated: list[Fraction] = []
        for idx in range(_WEIGHT_DIM):
            w_cur = self._weights[idx]
            w_next = w_cur - lr_frac * (clipped[idx] + wd_frac * w_cur)
            # Keep finite quantized rational representation so weights stay compact.
            w_quant = _to_frac(_frac_to_float_12(w_next))
            if not math.isfinite(float(w_quant)):
                raise RuntimeError("non-finite weight update detected")
            updated.append(w_quant)

        self._weights = updated
        self._step_index += 1
        if next_version_epoch is not None:
            self._version_epoch = int(next_version_epoch)
        self._staged_by_batch.clear()

        weights_tuple = self.current_weights
        digest_src = "|".join(f"{w:.12f}" for w in weights_tuple) + f"|{self._step_index}"
        digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()

        return WeightUpdateSnapshot(
            step_index=self._step_index,
            version_epoch=self._version_epoch,
            effective_lr=eff_lr,
            weights=weights_tuple,
            grad_norm_before_clip=raw_norm,
            grad_norm_after_clip=clipped_norm,
            pairs_used=total_pairs,
            commit_digest=digest,
        )
