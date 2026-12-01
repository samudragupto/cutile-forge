"""Phase 28 pre-fix failing repros for Stage 28A/28B/28C gaps on v4.2.0 baseline."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from cutile_forge.autotune import CostGuidedAutotuner
from cutile_forge.server.app import create_app
from cutile_forge.server.scheduler import ContinuousBatchScheduler


class _DummyEngine:
    def __init__(self) -> None:
        self.config = SimpleNamespace(vocab_size=32000)
        self.target = "sm_120"
        self.graph_fallback_count = 0

    def generate_ids(
        self,
        prompt_ids: Any,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> list[int]:
        del prompt_ids, temperature, top_k, top_p
        return [101 + i for i in range(max_new_tokens)]


def test_repro_openai_request_params_and_finish_reason_length() -> None:
    """Repro 1: OpenAI stop/max_completion_tokens/stream_options & finish_reason='length' fail."""
    app = create_app(_DummyEngine(), model_id="mistral-7b-4bit")
    client = TestClient(app)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "mistral-7b-4bit",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_completion_tokens": 4,
            "stop": ["NEVER"],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["usage"]["completion_tokens"] == 4
    # Reaches max_completion_tokens without EOS/stop -> OpenAI requires 'length', not hardcoded 'stop'
    assert body["choices"][0]["finish_reason"] == "length"


def test_repro_unknown_model_routing_and_ready_endpoint() -> None:
    """Repro 2: Unknown model routes silently to default engine and /ready is missing."""
    app = create_app(_DummyEngine(), model_id="mistral-7b-4bit")
    client = TestClient(app)

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200

    r_unknown = client.post(
        "/v1/chat/completions",
        json={
            "model": "does-not-exist",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 4,
        },
    )
    assert r_unknown.status_code == 404


def test_repro_model_registry_lifecycle_drain_unload_and_rollback() -> None:
    """Repro 3: Revision-pinned VerifiedModelRegistry & ModelLifecycleManager are missing."""
    from cutile_forge.server.model_manager import (  # type: ignore[import-not-found]
        ModelLifecycleManager,
        ModelManifest,
        VerifiedModelRegistry,
    )

    assert VerifiedModelRegistry is not None
    assert ModelLifecycleManager is not None
    assert ModelManifest is not None


def test_repro_fp16_runtime_slot_batching_and_scheduler_prefix_reuse() -> None:
    """Repro 4: NativeFP16DecoderRuntime lacks slot batching and scheduler lacks prefix skip."""
    import inspect

    from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime

    assert hasattr(NativeFP16DecoderRuntime, "prefill_into_slots")
    assert hasattr(NativeFP16DecoderRuntime, "decode_slots_step")
    sig = inspect.signature(ContinuousBatchScheduler.__init__)
    assert "radix_cache" in sig.parameters
    assert "gpu_lock" in sig.parameters


def test_repro_scheduler_request_timeout_and_queue_budget() -> None:
    """Repro 5: create_app / ContinuousBatchScheduler lack queue depth and timeout enforcement."""
    import inspect

    sig_app = inspect.signature(create_app)
    sig_sched = inspect.signature(ContinuousBatchScheduler.__init__)
    assert "request_timeout_s" in sig_app.parameters
    assert "max_queue_depth" in sig_app.parameters
    assert "max_queue_depth" in sig_sched.parameters


def test_repro_bounded_autotuner_model_keying_and_rollback() -> None:
    """Repro 6: CostGuidedAutotuner lacks bounded tune/rollback & StructuredAuditLogger is missing."""
    from cutile_forge.server.observability import (  # type: ignore[import-not-found]
        StructuredAuditLogger,
    )

    assert StructuredAuditLogger is not None
    assert hasattr(CostGuidedAutotuner, "tune_bounded")
    assert hasattr(CostGuidedAutotuner, "rollback")
