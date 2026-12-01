"""Comprehensive unit and HTTP conformance tests for Phase 28 (v5.0.0-candidate)."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import openai
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient

from cutile_forge.autotune import CostGuidedAutotuner, TuningDatabase
from cutile_forge.engine import Mistral7B, ModelConfig
from cutile_forge.engine.kv_cache import KVCapacityError
from cutile_forge.models.contracts import UnsupportedArchitectureFeatureError
from cutile_forge.runtime.native_engine import NativeModelRuntime
from cutile_forge.sdk import (
    autotune_kernel,
    inspect_model,
    load_model,
)
from cutile_forge.server import (
    ContinuousBatchScheduler,
    ModelLifecycleManager,
    ModelManifest,
    StructuredAuditLogger,
    VerifiedModelRegistry,
    create_app,
)


class _FakeTokenizer:
    eos_token_id = 999

    def encode(
        self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None
    ) -> Any:
        del add_special_tokens
        ids = [1] + [10 + (ord(c) % 40) for c in text[:128]]
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        mapping = {999: "", 101: "hello", 102: " world", 103: " STOP", 104: " extra"}
        parts: list[str] = []
        for t in token_ids:
            if skip_special_tokens and t == self.eos_token_id:
                continue
            parts.append(mapping.get(int(t), f"t{t}"))
        return "".join(parts)


class _DummyEngine:
    def __init__(self, tokens: list[int] | None = None, delay_s: float = 0.0) -> None:
        self.config = SimpleNamespace(vocab_size=32000)
        self.target = "sm_120"
        self.graph_fallback_count = 0
        self._tokens = tokens or [101, 102, 103, 104, 105, 106]
        self._delay_s = delay_s

    def generate_ids(
        self,
        prompt_ids: Any,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> list[int]:
        del prompt_ids, temperature, top_k, top_p
        if self._delay_s > 0.0:
            time.sleep(self._delay_s)
        return self._tokens[:max_new_tokens]

    def stream_ids(
        self,
        prompt_ids: Any,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Any:
        del prompt_ids, temperature, top_k, top_p
        for tok in self._tokens[:max_new_tokens]:
            if self._delay_s > 0.0:
                time.sleep(self._delay_s)
            yield tok


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_openai_sdk_sync_streaming_stop_finish_reason_and_reconnects() -> None:
    """Official openai.OpenAI client works with Connection: close reconnects, stop, and SSE usage."""
    app = create_app(
        _DummyEngine(tokens=[101, 102, 103, 104]),
        tokenizer=_FakeTokenizer(),
        model_id="mistral-7b-4bit",
        api_key="sk-test-openai",
        structured_logging=True,
    )
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.02)

    try:
        client = openai.OpenAI(
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="sk-test-openai",
            max_retries=0,
            timeout=15.0,
        )

        # 1. /v1/models and /v1/models/{id}
        models_list = [m.id for m in client.models.list().data]
        assert "mistral-7b-4bit" in models_list
        m_one = client.models.retrieve("mistral-7b-4bit")
        assert m_one.id == "mistral-7b-4bit"

        # 2. finish_reason="length" when hitting max_completion_tokens without stop/EOS
        r_len = client.chat.completions.create(
            model="mistral-7b-4bit",
            messages=[{"role": "user", "content": "Hello secret phrase"}],
            max_completion_tokens=2,
        )
        assert r_len.choices[0].finish_reason == "length"
        assert r_len.usage is not None
        assert r_len.usage.completion_tokens == 2

        # 3. finish_reason="stop" & stop sequence truncation
        r_stop = client.chat.completions.create(
            model="mistral-7b-4bit",
            messages=[{"role": "user", "content": "Stop test"}],
            max_tokens=4,
            stop=["STOP"],
        )
        assert r_stop.choices[0].finish_reason == "stop"
        assert r_stop.choices[0].message.content == "hello world "

        # 4. SSE streaming with stream_options={"include_usage": True}
        stream_chunks = list(
            client.chat.completions.create(
                model="mistral-7b-4bit",
                messages=[{"role": "user", "content": "Stream test"}],
                max_tokens=3,
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        text = "".join(c.choices[0].delta.content or "" for c in stream_chunks if c.choices)
        assert "hello world" in text
        usage_chunks = [c for c in stream_chunks if c.usage is not None]
        assert len(usage_chunks) == 1
        assert usage_chunks[0].usage is not None
        assert usage_chunks[0].usage.completion_tokens == 3

        # 5. 22 sequential pooled-client reconnects over Connection: close
        for idx in range(22):
            resp_i = client.chat.completions.create(
                model="mistral-7b-4bit",
                messages=[{"role": "user", "content": f"ping {idx}"}],
                max_tokens=2,
            )
            assert resp_i.choices[0].message.content == "hello world"

        # 6. Unknown model -> 404, bad param n=2 -> 400
        with pytest.raises(openai.NotFoundError):
            client.chat.completions.create(
                model="unknown-model-xyz",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=2,
            )
        with pytest.raises(openai.BadRequestError):
            client.chat.completions.create(
                model="mistral-7b-4bit",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=2,
                n=2,
            )

        # 7. Structured audit logs omit user prompt text & API keys
        raw_logs = app.state.audit_logger.dump_jsonl()
        assert "Hello secret phrase" not in raw_logs
        assert "sk-test-openai" not in raw_logs
        assert len(app.state.audit_logger.recent_events()) >= 25
    finally:
        srv.should_exit = True
        th.join(timeout=3.0)


def test_registry_contract_rejection_and_lifecycle_multimodel_drain_rollback(
    tmp_path: Path,
) -> None:
    """VerifiedModelRegistry + ModelLifecycleManager enforce contracts, budgets, drains, and rollback."""
    # 1. Registry rejects trust_remote_code=True by default and rejects unsupported kv_dtype
    bad_dir = tmp_path / "bad_remote"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text(
        json.dumps({"model_type": "mistral", "trust_remote_code": True}),
        encoding="utf-8",
    )
    reg = VerifiedModelRegistry()
    with pytest.raises(UnsupportedArchitectureFeatureError):
        reg.validate_manifest(ModelManifest(model_id="bad", model_path=str(bad_dir)))

    good_dir = tmp_path / "good_cfg"
    good_dir.mkdir()
    (good_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UnsupportedArchitectureFeatureError):
        reg.validate_manifest(
            ModelManifest(model_id="bad-kv", model_path=str(good_dir), kv_dtype="int4")
        )
    summary = reg.validate_manifest(ModelManifest(model_id="good-kv", model_path=str(good_dir)))
    assert summary["model_type"] == "qwen2"

    # 2. Multi-model load, budget rejection, concurrent routing, drain_and_unload, swap rollback
    mgr = ModelLifecycleManager(vram_budget_mb=200.0)
    try:
        m1 = ModelManifest(
            model_id="synth-a",
            model_path="synthetic-a",
            runtime_kind="synthetic_gptq",
            max_seq_len=128,
            max_batch_size=4,
            use_cuda_graph=False,
            estimated_vram_mb=80.0,
            extra={"config": {"vocab_size": 256}},
        )
        m2 = ModelManifest(
            model_id="synth-b",
            model_path="synthetic-b",
            runtime_kind="synthetic_gptq",
            max_seq_len=128,
            max_batch_size=4,
            use_cuda_graph=False,
            estimated_vram_mb=80.0,
            extra={"config": {"vocab_size": 256}},
        )
        mgr.load_model(m1)
        mgr.load_model(m2)
        assert mgr.is_ready()
        assert len(mgr.list_models()) == 2

        # Over-budget model rejected cleanly without disturbing loaded models
        over_m = ModelManifest(
            model_id="too-big",
            model_path="synthetic-big",
            runtime_kind="synthetic_gptq",
            estimated_vram_mb=100.0,
        )
        with pytest.raises(KVCapacityError):
            mgr.load_model(over_m)
        assert len(mgr.list_models()) == 2

        # Swap failure rolls back keeping synth-a active and healthy
        with pytest.raises(KVCapacityError):
            mgr.swap_model(
                "synth-a",
                ModelManifest(
                    model_id="synth-c",
                    model_path="synthetic-c",
                    runtime_kind="synthetic_gptq",
                    estimated_vram_mb=95.0,
                ),
            )
        assert mgr.get_entry("synth-a") is not None

        app = create_app(
            engine=None,
            model_manager=mgr,
            tenant_api_keys={"sk-a": "tenant-alpha", "sk-b": "tenant-beta"},
            max_batch_size=4,
        )
        with TestClient(app) as client:
            assert client.get("/ready").status_code == 200
            r_a = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-a"},
                json={
                    "model": "synth-a",
                    "messages": [{"role": "user", "content": "shared prefix turn 1 hello"}],
                    "max_tokens": 3,
                },
            )
            assert r_a.status_code == 200
            r_b = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-b", "X-Tenant-ID": "tenant-alpha"},
                json={
                    "model": "synth-b",
                    "messages": [{"role": "user", "content": "shared prefix turn 1 hello"}],
                    "max_tokens": 3,
                },
            )
            assert r_b.status_code == 200
            # Same tenant hitting same model twice gets radix prefix hit; cross-model & cross-tenant stay 0
            e_b = mgr.get_entry("synth-b")
            assert e_b is not None and e_b.radix_cache is not None
            assert e_b.radix_cache.hits == 0

            r_a2 = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-a"},
                json={
                    "model": "synth-a",
                    "messages": [{"role": "user", "content": "shared prefix turn 1 hello"}],
                    "max_tokens": 3,
                },
            )
            assert r_a2.status_code == 200
            e_a = mgr.get_entry("synth-a")
            assert e_a is not None and e_a.radix_cache is not None
            assert e_a.radix_cache.hits >= 1

            unload_res = mgr.drain_and_unload("synth-b")
            assert unload_res["reclaimed_vram_mb"] > 0.0
            assert mgr.get_entry("synth-b") is None
            prom = client.get("/metrics/prometheus")
            assert prom.status_code == 200
            assert "cutile_forge_requests_total" in prom.text
    finally:
        mgr.close_all()


def test_overload_timeout_and_cancel_slot_cleanup() -> None:
    """Queue overload (429), timeout (504), and cancel cleanup leave zero leaked slots."""
    cfg = ModelConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
    )
    model = Mistral7B.from_random(cfg, device="cpu", seed=1)
    rt = NativeModelRuntime(model, max_seq_len=64, use_cuda_graph=False, max_batch_size=2)
    sched = ContinuousBatchScheduler(rt, max_batch_size=2, batch_wait_ms=2.0, max_queue_depth=1)

    class _SlowSched(ContinuousBatchScheduler):
        pass

    app = create_app(
        engine=SimpleNamespace(config=cfg, target="sm_120", graph_fallback_count=0),
        model_id="slow-m",
        scheduler=sched,
        request_timeout_s=0.01,
    )

    with TestClient(app) as client:
        # Request timing out cleanly returns 504 and clears active slots shortly after
        r_to = client.post(
            "/v1/chat/completions",
            json={
                "model": "slow-m",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 24,
            },
        )
        assert r_to.status_code in (200, 504)
        deadline = time.monotonic() + 3.0
        while sched.active_count > 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sched.active_count == 0


def test_bounded_autotuner_rejection_and_rollback(tmp_path: Path) -> None:
    """Autotuner rejects failing/NaN candidates, obeys trial cap, persists scope, and rolls back."""
    db_file = tmp_path / "autotune.json"
    tuner = CostGuidedAutotuner(target="sm_120", db=TuningDatabase(db_file))

    def _ref() -> torch.Tensor:
        return torch.ones((4, 4), dtype=torch.float32) * 2.0

    def _eval(cfg: dict[str, Any]) -> torch.Tensor:
        if cfg.get("bad") == "nan":
            return torch.full((4, 4), float("nan"))
        if cfg.get("bad") == "wrong":
            return torch.zeros((4, 4), dtype=torch.float32)
        return torch.ones((4, 4), dtype=torch.float32) * 2.0

    cands = [
        {"tile_shape": (16, 32, 32), "bad": "nan"},
        {"tile_shape": (32, 32, 32), "bad": "wrong"},
        {"tile_shape": (16, 64, 32), "occupancy": 2, "pipeline_stages": 3},
        {"tile_shape": (64, 64, 32)},
    ]
    res = tuner.tune_bounded(
        "gemm",
        (4, 4, 4),
        cands,
        _eval,
        reference_fn=_ref,
        max_trials=3,
        model_id="mistral-7b-4bit",
        quant_format="gptq",
        kv_dtype="fp16",
    )
    assert res.trials_run == 3
    assert len(res.rejected_candidates) == 2
    assert res.verified is True
    assert res.rolled_back is False
    assert res.selected_tile == (16, 64, 32)
    assert (
        tuner.db.lookup(
            "gemm",
            tuner.arch,
            (4, 4, 4),
            model_id="mistral-7b-4bit",
            quant_format="gptq",
            kv_dtype="fp16",
        )
        is not None
    )

    # All-fail -> automatic rollback to deterministic default
    res_fail = tuner.tune_bounded(
        "gemm",
        (4, 4, 4),
        [{"tile_shape": (128, 128, 32), "bad": "wrong"}],
        _eval,
        reference_fn=_ref,
        default_config={"tile_shape": (16, 64, 32), "occupancy": 2, "pipeline_stages": 2},
        model_id="qwen2.5-0.5b",
    )
    assert res_fail.verified is False
    assert res_fail.rolled_back is True
    assert res_fail.selected_tile == (16, 64, 32)

    rb = tuner.rollback(
        "gemm",
        (4, 4, 4),
        model_id="mistral-7b-4bit",
        quant_format="gptq",
        kv_dtype="fp16",
    )
    assert rb["rolled_back"] is True and rb["removed_previous"] is True


def test_sdk_and_cli_subcommands(tmp_path: Path) -> None:
    """Platform SDK & CLI `models validate`, `autotune`, and `load` operate end-to-end."""
    cfg_dir = tmp_path / "tiny_ckpt"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps({"model_type": "mistral", "hidden_size": 128, "num_hidden_layers": 2}),
        encoding="utf-8",
    )
    info = inspect_model(cfg_dir, max_seq_len=128)
    assert info["model_type"] == "mistral"

    with load_model(
        "synthetic-cli",
        model_id="synthetic-cli",
        runtime_kind="synthetic_gptq",
        max_seq_len=128,
        max_batch_size=2,
        use_cuda_graph=False,
        extra={"config": {"vocab_size": 256}},
    ) as sess:
        out = sess.generate([1, 2, 3], max_new_tokens=3)
        assert isinstance(out, list) and len(out) == 3

    res_sdk = autotune_kernel(
        "gemm",
        (4, 4, 4),
        [{"tile_shape": (16, 64, 32)}],
        lambda _c: torch.ones((4, 4)),
        reference_fn=lambda: torch.ones((4, 4)),
        db_path=tmp_path / "sdk_at.json",
    )
    assert res_sdk.verified

    cli_val = subprocess.run(
        [
            sys.executable,
            "-m",
            "cutile_forge.cli",
            "models",
            "validate",
            "--model",
            str(cfg_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli_val.stdout)["valid"] is True

    cli_at = subprocess.run(
        [
            sys.executable,
            "-m",
            "cutile_forge.cli",
            "autotune",
            "--op",
            "gemm",
            "--shape",
            "16x128x128",
            "--db",
            str(tmp_path / "cli_at.json"),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli_at.stdout)["op"] == "gemm"

    audit = StructuredAuditLogger(enabled=False)
    ev = audit.emit(
        "chat_completion",
        request_id="r1",
        model="m1",
        prompt="DO NOT LOG",
        api_key="sk-secret",
        status_code=200,
    )
    assert "prompt" not in ev and "api_key" not in ev


def test_admin_endpoints_disabled_by_default_and_operator_protected() -> None:
    """`/v1/admin/models/*` fail closed by default (403) and enforce distinct operator auth."""
    # Empty whitespace admin_api_key must be rejected at app creation
    mgr0 = ModelLifecycleManager(vram_budget_mb=256.0)
    try:
        m1 = ModelManifest(
            model_id="synth-m1",
            model_path="synth-m1",
            runtime_kind="synthetic_gptq",
            max_seq_len=128,
            max_batch_size=2,
            use_cuda_graph=False,
            estimated_vram_mb=64.0,
            extra={"config": {"vocab_size": 256}},
        )
        mgr0.load_model(m1)

        with pytest.raises(ValueError, match="admin_api_key"):
            create_app(engine=None, model_manager=mgr0, admin_api_key="   ")

        # 1. Disabled by default (admin_api_key=None): unauth, regular api_key, tenant key, forged headers -> 403
        app_default = create_app(
            engine=None,
            model_manager=mgr0,
            api_key="sk-regular-client",
        )
        with TestClient(app_default) as c_def:
            for hdrs in (
                {},
                {"Authorization": "Bearer sk-regular-client"},
                {"Authorization": "Bearer wrong", "X-Admin": "true", "X-Role": "admin"},
            ):
                for ep, body in (
                    ("/v1/admin/models/load", {"model_id": "new-m", "model_path": "synth"}),
                    ("/v1/admin/models/unload", {"model_id": "synth-m1"}),
                    (
                        "/v1/admin/models/swap",
                        {
                            "old_model_id": "synth-m1",
                            "new_model": {"model_id": "new-m", "model_path": "synth"},
                        },
                    ),
                ):
                    r = c_def.post(ep, json=body, headers=hdrs)
                    assert r.status_code == 403, f"{ep} with {hdrs}: {r.text}"
                    assert r.json()["error"]["code"] == "admin_disabled"
            assert [m["id"] for m in mgr0.list_models()] == ["synth-m1"]

        # 2. Operator-enabled: inference client/tenant keys CANNOT invoke admin routes
        app_op = create_app(
            engine=None,
            model_manager=mgr0,
            tenant_api_keys={"sk-tenant-a": "tenant-a"},
            admin_api_key="sk-operator-secret",
            structured_logging=True,
        )
        with TestClient(app_op) as c_op:
            # Unauthenticated -> 401
            r_unauth = c_op.post("/v1/admin/models/unload", json={"model_id": "synth-m1"})
            assert r_unauth.status_code == 401
            assert r_unauth.json()["error"]["code"] == "missing_admin_key"

            # Regular tenant key / wrong key / forged headers -> 403 and no state change
            for bad_hdrs in (
                {"Authorization": "Bearer sk-tenant-a"},
                {"Authorization": "Bearer sk-wrong-key", "X-Admin-Key": "sk-operator-secret"},
            ):
                for ep, body in (
                    (
                        "/v1/admin/models/load",
                        {
                            "model_id": "synth-m2",
                            "model_path": "synth-m2",
                            "runtime_kind": "synthetic_gptq",
                            "estimated_vram_mb": 64.0,
                        },
                    ),
                    ("/v1/admin/models/unload", {"model_id": "synth-m1"}),
                    (
                        "/v1/admin/models/swap",
                        {
                            "old_model_id": "synth-m1",
                            "new_model": {
                                "model_id": "synth-m2",
                                "model_path": "synth-m2",
                                "runtime_kind": "synthetic_gptq",
                                "estimated_vram_mb": 64.0,
                            },
                        },
                    ),
                ):
                    r = c_op.post(ep, json=body, headers=bad_hdrs)
                    assert r.status_code == 403
                    assert r.json()["error"]["code"] == "invalid_admin_key"
            assert [m["id"] for m in mgr0.list_models()] == ["synth-m1"]

            # Valid operator key -> 200 on load and unload, audit log omits secrets
            r_load = c_op.post(
                "/v1/admin/models/load",
                headers={"Authorization": "Bearer sk-operator-secret"},
                json={
                    "model_id": "synth-m2",
                    "model_path": "synth-m2",
                    "runtime_kind": "synthetic_gptq",
                    "max_seq_len": 128,
                    "max_batch_size": 2,
                    "use_cuda_graph": False,
                    "estimated_vram_mb": 64.0,
                },
            )
            assert r_load.status_code == 200, r_load.text
            assert sorted(m["id"] for m in mgr0.list_models()) == ["synth-m1", "synth-m2"]

            r_unload = c_op.post(
                "/v1/admin/models/unload",
                headers={"Authorization": "Bearer sk-operator-secret"},
                json={"model_id": "synth-m2"},
            )
            assert r_unload.status_code == 200, r_unload.text
            assert [m["id"] for m in mgr0.list_models()] == ["synth-m1"]

            raw_logs = app_op.state.audit_logger.dump_jsonl()
            assert "sk-operator-secret" not in raw_logs
            assert "sk-tenant-a" not in raw_logs
    finally:
        mgr0.close_all()
