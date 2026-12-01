"""Persistent JSON tuning database, shape/model fingerprinting & regression detector."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _scope_suffix(model_id: str = "", quant_format: str = "", kv_dtype: str = "fp16") -> str:
    if not model_id and not quant_format and kv_dtype == "fp16":
        return ""
    return f":model={model_id}:quant={quant_format}:kv={kv_dtype}"


def shape_fingerprint(
    op: str,
    arch: str,
    shape: tuple[int, ...],
    dtype: str,
    *,
    model_id: str = "",
    quant_format: str = "",
    kv_dtype: str = "fp16",
) -> str:
    """Return a deterministic short fingerprint for an autotuned kernel configuration."""
    raw = f"{op}:{arch}:{'x'.join(str(d) for d in shape)}:{dtype}{_scope_suffix(model_id, quant_format, kv_dtype)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class TuningRecord:
    """Persisted autotuning result for one kernel shape and optional model/quant/KV scope."""

    op: str
    arch: str
    shape: tuple[int, ...]
    dtype: str
    tile_shape: tuple[int, int, int]
    occupancy: int
    pipeline_stages: int
    latency_ms: float
    verified: bool = True
    fingerprint: str = ""
    model_id: str = ""
    quant_format: str = ""
    kv_dtype: str = "fp16"
    extra_config: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        if not self.fingerprint:
            object.__setattr__(
                self,
                "fingerprint",
                shape_fingerprint(
                    self.op,
                    self.arch,
                    self.shape,
                    self.dtype,
                    model_id=self.model_id,
                    quant_format=self.quant_format,
                    kv_dtype=self.kv_dtype,
                ),
            )


def _record_key(
    op: str,
    arch: str,
    shape: tuple[int, ...],
    dtype: str,
    *,
    model_id: str = "",
    quant_format: str = "",
    kv_dtype: str = "fp16",
) -> str:
    shape_str = "x".join(str(d) for d in shape)
    return f"{op}:{arch}:{shape_str}:{dtype}{_scope_suffix(model_id, quant_format, kv_dtype)}"


class TuningDatabase:
    """JSON-backed persistent database for tuned CuTile kernel configurations & history."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = (
            Path(path)
            if path is not None
            else Path.home() / ".cache" / "cutile_forge" / "autotune.json"
        )
        self._records: dict[str, TuningRecord] = {}
        self.benchmark_history: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return

        if "records" in raw and isinstance(raw["records"], dict):
            rec_map: dict[str, Any] = raw["records"]
            hist = raw.get("history", [])
            if isinstance(hist, list):
                self.benchmark_history = list(hist)
        else:
            rec_map = raw

        for key, item in rec_map.items():
            self._records[key] = TuningRecord(
                op=str(item["op"]),
                arch=str(item["arch"]),
                shape=tuple(int(x) for x in item["shape"]),
                dtype=str(item["dtype"]),
                tile_shape=(
                    int(item["tile_shape"][0]),
                    int(item["tile_shape"][1]),
                    int(item["tile_shape"][2]),
                ),
                occupancy=int(item["occupancy"]),
                pipeline_stages=int(item["pipeline_stages"]),
                latency_ms=float(item["latency_ms"]),
                verified=bool(item.get("verified", True)),
                fingerprint=str(item.get("fingerprint", "")),
                model_id=str(item.get("model_id", "")),
                quant_format=str(item.get("quant_format", "")),
                kv_dtype=str(item.get("kv_dtype", "fp16")),
                extra_config=dict(item.get("extra_config", {})),
            )

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "records": {k: asdict(v) for k, v in self._records.items()},
            "history": self.benchmark_history,
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def lookup(
        self,
        op: str,
        arch: str,
        shape: tuple[int, ...],
        dtype: str = "float16",
        *,
        model_id: str = "",
        quant_format: str = "",
        kv_dtype: str = "fp16",
    ) -> TuningRecord | None:
        """Retrieve a cached `TuningRecord` if present."""
        key = _record_key(
            op,
            arch,
            shape,
            dtype,
            model_id=model_id,
            quant_format=quant_format,
            kv_dtype=kv_dtype,
        )
        return self._records.get(key)

    def save(self, record: TuningRecord) -> None:
        """Persist `record` to memory and disk, appending an entry to `benchmark_history`."""
        key = _record_key(
            record.op,
            record.arch,
            record.shape,
            record.dtype,
            model_id=record.model_id,
            quant_format=record.quant_format,
            kv_dtype=record.kv_dtype,
        )
        self._records[key] = record
        self.benchmark_history.append(
            {
                "timestamp": round(time.time(), 3),
                "fingerprint": record.fingerprint,
                "key": key,
                "tile_shape": list(record.tile_shape),
                "latency_ms": record.latency_ms,
                "verified": record.verified,
                "model_id": record.model_id,
                "quant_format": record.quant_format,
                "kv_dtype": record.kv_dtype,
            }
        )
        self._flush()

    def delete(
        self,
        op: str,
        arch: str,
        shape: tuple[int, ...],
        dtype: str = "float16",
        *,
        model_id: str = "",
        quant_format: str = "",
        kv_dtype: str = "fp16",
    ) -> bool:
        """Delete a persisted tuning record if present."""
        key = _record_key(
            op,
            arch,
            shape,
            dtype,
            model_id=model_id,
            quant_format=quant_format,
            kv_dtype=kv_dtype,
        )
        existed = key in self._records
        if existed:
            del self._records[key]
            self.benchmark_history.append(
                {"timestamp": round(time.time(), 3), "event": "rollback_delete", "key": key}
            )
            self._flush()
        return existed

    def detect_regression(
        self,
        op: str,
        arch: str,
        shape: tuple[int, ...],
        dtype: str,
        new_ms: float,
        threshold_pct: float = 15.0,
        *,
        model_id: str = "",
        quant_format: str = "",
        kv_dtype: str = "fp16",
    ) -> tuple[bool, float]:
        """Check whether `new_ms` regresses beyond `threshold_pct` over recorded baseline."""
        rec = self.lookup(
            op,
            arch,
            shape,
            dtype,
            model_id=model_id,
            quant_format=quant_format,
            kv_dtype=kv_dtype,
        )
        if rec is None or rec.latency_ms <= 0.0:
            return False, 0.0
        delta_pct = ((new_ms - rec.latency_ms) / rec.latency_ms) * 100.0
        return delta_pct > threshold_pct, round(delta_pct, 2)

    def all_records(self) -> list[TuningRecord]:
        return list(self._records.values())

    def clear(self) -> None:
        self._records.clear()
        self.benchmark_history.clear()
        if self.path.exists():
            self.path.unlink()
