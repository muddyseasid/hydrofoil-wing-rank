"""Stdlib ThreadingHTTPServer API and socket-free request dispatcher."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from hydrofoil_wing_rank.foil_cand_intake import RawFoilCandidate
from hydrofoil_wing_rank.pipeline import HydrofoilRankPipeline
from hydrofoil_wing_rank.wing_parity_probe import (
    WingParityProbeService,
    build_synthetic_regatta_candidates,
)

ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service health and active version epoch"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP API route catalog"},
    {"method": "POST", "path": "/api/v1/foils/rank-batch", "description": "Ingest and rank a hydrofoil candidate micro-batch"},
    {"method": "GET", "path": "/api/v1/foils/ledger", "description": "Inspect SQLite WAL version ledger and module fences"},
    {"method": "POST", "path": "/api/v1/foils/rollback", "description": "Roll back active ranking policy to a prior version epoch"},
    {"method": "POST", "path": "/api/v1/foils/parity", "description": "Execute six-mode batch-invariance parity audit"},
)


class HydrofoilApiDispatcher:
    """Pure in-memory HTTP route dispatcher testable without live sockets."""

    def __init__(
        self,
        pipeline: HydrofoilRankPipeline,
        parity_probe: WingParityProbeService | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._probe = parity_probe or WingParityProbeService()

    def _parse_json_body(self, body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        try:
            decoded = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON request body must be an object")
        return decoded

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_body)."""
        verb = method.upper()
        path = urlparse(raw_path).path

        if verb == "GET" and path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "hydrofoil-wing-rank",
                "active_epoch": self._pipeline.active_epoch,
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTES)}

        if verb == "GET" and path == "/api/v1/foils/ledger":
            return HTTPStatus.OK, self._pipeline.ledger_snapshot()

        if verb == "POST" and path == "/api/v1/foils/rank-batch":
            try:
                payload = self._parse_json_body(body_bytes)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    raise ValueError("batch_key is required")
                raw_items = payload.get("candidates")
                if not isinstance(raw_items, list) or not raw_items:
                    raise ValueError("candidates must be a non-empty list")
                candidates = [RawFoilCandidate.from_dict(item) for item in raw_items]
                expected_epoch = payload.get("expected_epoch")
                top_k = payload.get("top_k")
                cutoff_ts = payload.get("cutoff_ts")
                result = self._pipeline.ingest_and_rank_batch(
                    batch_key=batch_key,
                    raw_candidates=candidates,
                    expected_epoch=None if expected_epoch is None else int(expected_epoch),
                    top_k=None if top_k is None else int(top_k),
                    cutoff_ts=None if cutoff_ts is None else int(cutoff_ts),
                )
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

            status_map = {
                "committed": HTTPStatus.OK,
                "idempotent_replay": HTTPStatus.OK,
                "conflict": HTTPStatus.CONFLICT,
                "stale_version": HTTPStatus.CONFLICT,
            }
            return status_map.get(result.status, HTTPStatus.OK), result.to_dict()

        if verb == "POST" and path == "/api/v1/foils/rollback":
            try:
                payload = self._parse_json_body(body_bytes)
                if "target_epoch" not in payload:
                    raise ValueError("target_epoch is required")
                outcome = self._pipeline.rollback_to_epoch(int(payload["target_epoch"]))
            except (TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            return HTTPStatus.OK, outcome.to_dict()

        if verb == "POST" and path == "/api/v1/foils/parity":
            try:
                payload = self._parse_json_body(body_bytes)
                top_k = int(payload.get("top_k", 5))
                if "candidates" in payload and isinstance(payload["candidates"], list):
                    cands = [RawFoilCandidate.from_dict(x) for x in payload["candidates"]]
                else:
                    count = int(payload.get("count", 18))
                    cands = list(build_synthetic_regatta_candidates(count=max(6, min(count, 200))))
                parity = self._probe.verify_six_mode_parity(cands, top_k=top_k)
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            return HTTPStatus.OK, parity.to_dict()

        return HTTPStatus.NOT_FOUND, {"error": f"route not found: {verb} {path}"}


def create_http_server(
    host: str,
    port: int,
    pipeline: HydrofoilRankPipeline,
    parity_probe: WingParityProbeService | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    dispatcher = HydrofoilApiDispatcher(pipeline=pipeline, parity_probe=parity_probe)

    class _Handler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_len) if content_len > 0 else b""
            code, payload = dispatcher.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, int(port)), _Handler)
