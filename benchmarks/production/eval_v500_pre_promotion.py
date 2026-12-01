"""Pre-promotion v5.0.0 wheel smoke, end-to-end admin authorization, and container status audit."""

from __future__ import annotations

import gc
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx
import openai
import torch
import uvicorn

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/var/tmp/arrhat_models/hf_cache")

from cutile_forge.server import ModelLifecycleManager, ModelManifest, create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "benchmarks" / "validation_artifacts" / "v5.0.0"
VENV_PY = Path(sys.executable)
MISTRAL_PATH = Path("/home/arrhat/models/mistral_7b_4bit")
QWEN_REPO = "Qwen/Qwen2.5-0.5B"


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 240,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _check_clean_500_wheel() -> dict[str, Any]:
    """Build `cutile_forge-5.0.0` wheel from clean commit, install outside repo, and smoke GPU."""
    dirty = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True
    ).strip()
    assert dirty == "", f"Worktree must be clean before v5.0.0 wheel smoke, got:\n{dirty}"

    with tempfile.TemporaryDirectory(prefix="cutile_v500_wheel_") as tmp_str:
        tmp = Path(tmp_str)
        wheel_dir = tmp / "wheels"
        inst_dir = tmp / "site"
        wheel_dir.mkdir(parents=True, exist_ok=True)
        inst_dir.mkdir(parents=True, exist_ok=True)

        b_res = _run(
            [
                str(VENV_PY),
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                ".",
                "-w",
                str(wheel_dir),
            ],
            cwd=REPO_ROOT,
            timeout=180,
        )
        wheels = sorted(wheel_dir.glob("cutile_forge-5.0.0-*.whl"))
        assert (
            b_res.returncode == 0 and len(wheels) == 1
        ), f"5.0.0 wheel build failed: {b_res.stderr}"
        whl = wheels[0]

        with zipfile.ZipFile(whl) as zf:
            meta_names = [n for n in zf.namelist() if n.endswith("dist-info/METADATA")]
            assert len(meta_names) == 1
            meta_txt = zf.read(meta_names[0]).decode("utf-8")
            assert "Version: 5.0.0" in meta_txt

        i_res = _run(
            [
                str(VENV_PY),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--target",
                str(inst_dir),
                str(whl),
            ],
            cwd=tmp,
            timeout=120,
        )
        assert i_res.returncode == 0, f"Wheel install failed: {i_res.stderr}"

        env_clean = dict(os.environ)
        venv_site = str(
            Path(sys.executable).resolve().parent.parent / "lib" / "python3.12" / "site-packages"
        )
        env_clean["PYTHONPATH"] = f"{inst_dir}:{venv_site}"
        env_clean["HF_HUB_OFFLINE"] = "1"
        env_clean["HF_HOME"] = "/var/tmp/arrhat_models/hf_cache"
        cli_bin = str(inst_dir / "bin" / "cutile-forge")

        imp_res = _run(
            [
                str(VENV_PY),
                "-c",
                "import cutile_forge, json; print(json.dumps({'file': cutile_forge.__file__, 'version': cutile_forge.__version__}))",
            ],
            cwd=tmp,
            env=env_clean,
        )
        assert imp_res.returncode == 0, imp_res.stderr
        imp_info = json.loads(imp_res.stdout.strip())
        assert str(inst_dir) in imp_info["file"]
        assert imp_info["version"] == "5.0.0"

        help_res = _run([cli_bin, "--help"], cwd=tmp, env=env_clean)
        assert help_res.returncode == 0

        val_res = _run(
            [cli_bin, "models", "validate", "--model", str(MISTRAL_PATH), "--json"],
            cwd=tmp,
            env=env_clean,
        )
        assert val_res.returncode == 0, val_res.stderr + val_res.stdout
        assert json.loads(val_res.stdout)["valid"] is True

        doc_res = _run([cli_bin, "doctor", "--require-gpu", "--json"], cwd=tmp, env=env_clean)
        assert doc_res.returncode == 0, doc_res.stderr + doc_res.stdout
        assert json.loads(doc_res.stdout)["ok"] is True

        load_res = _run(
            [
                cli_bin,
                "load",
                "--model",
                QWEN_REPO,
                "--max-seq-len",
                "512",
                "--max-batch-size",
                "4",
                "--prompt",
                "Explain CUDA kernels briefly:",
                "--max-tokens",
                "8",
                "--json",
            ],
            cwd=tmp,
            env=env_clean,
            timeout=180,
        )
        assert load_res.returncode == 0, load_res.stderr + load_res.stdout
        load_json = json.loads(load_res.stdout)

        port = _free_port()
        srv_proc = subprocess.Popen(
            [
                cli_bin,
                "serve",
                "--model",
                str(MISTRAL_PATH),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--native-runtime",
                "--max-batch-size",
                "8",
                "--max-prompt-tokens",
                "512",
                "--log-json",
            ],
            cwd=str(tmp),
            env=env_clean,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                if srv_proc.poll() is not None:
                    out, err = srv_proc.communicate()
                    raise RuntimeError(f"5.0.0 wheel server exited early: {out}\n{err}")
                try:
                    r_ready = httpx.get(f"http://127.0.0.1:{port}/ready", timeout=2.0)
                    if r_ready.status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("5.0.0 wheel server did not become ready within 120s")

            health_json = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5.0).json()
            assert health_json["version"] == "5.0.0"

            oai = openai.OpenAI(
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="unused",
                timeout=30.0,
                max_retries=0,
            )
            sync_resp = oai.chat.completions.create(
                model="mistral-7b-4bit",
                messages=[{"role": "user", "content": "Hello v5.0.0"}],
                max_tokens=8,
            )
            sync_text = sync_resp.choices[0].message.content or ""
            stream_chunks = list(
                oai.chat.completions.create(
                    model="mistral-7b-4bit",
                    messages=[{"role": "user", "content": "Stream v5.0.0"}],
                    max_tokens=6,
                    stream=True,
                    stream_options={"include_usage": True},
                )
            )
            stream_text = "".join(
                c.choices[0].delta.content or "" for c in stream_chunks if c.choices
            )
            usage_chunks = [c for c in stream_chunks if c.usage is not None]
            assert len(usage_chunks) == 1

            # Admin routes must fail closed (403 admin_disabled) by default on CLI serve too
            r_admin_def = httpx.post(
                f"http://127.0.0.1:{port}/v1/admin/models/unload",
                json={"model_id": "mistral-7b-4bit"},
                timeout=5.0,
            )
            assert r_admin_def.status_code == 403
            assert r_admin_def.json()["error"]["code"] == "admin_disabled"
        finally:
            srv_proc.terminate()
            srv_proc.wait(timeout=15)

        _clear_cuda()
        return {
            "status": "PASS",
            "wheel_name": whl.name,
            "metadata_version": "5.0.0",
            "imported_file": imp_info["file"],
            "imported_version": imp_info["version"],
            "health_version": health_json["version"],
            "cli_load_qwen": load_json,
            "openai_sync_reply": sync_text,
            "openai_stream_reply": stream_text,
            "default_admin_disabled_status": r_admin_def.status_code,
        }


def _check_admin_protection_e2e_gpu() -> dict[str, Any]:
    """Verify end-to-end GPU HTTP authorization on `/v1/admin/models/{load,unload,swap}`."""
    _clear_cuda()
    mgr = ModelLifecycleManager(vram_budget_mb=16384.0, target="sm_120", batch_wait_ms=2.0)
    qwen_manifest = ModelManifest(
        model_id="qwen2.5-0.5b",
        model_path=QWEN_REPO,
        runtime_kind="native_fp16",
        max_seq_len=512,
        max_batch_size=8,
        use_cuda_graph=True,
    )
    mgr.load_model(qwen_manifest)

    # 1. Default server (admin_api_key=None): unauth & client keys cannot mutate state (403 admin_disabled)
    app_def = create_app(
        engine=None,
        model_manager=mgr,
        api_key="sk-client-inference",
        structured_logging=True,
    )
    p1 = _free_port()
    srv1 = uvicorn.Server(uvicorn.Config(app_def, host="127.0.0.1", port=p1, log_level="error"))
    t1 = threading.Thread(target=srv1.run, daemon=True)
    t1.start()
    while not srv1.started:
        time.sleep(0.02)

    default_statuses: dict[str, int] = {}
    try:
        for label, hdrs in (
            ("unauthenticated", {}),
            ("regular_api_key", {"Authorization": "Bearer sk-client-inference"}),
            ("forged_admin_header", {"Authorization": "Bearer wrong", "X-Admin": "true"}),
        ):
            r = httpx.post(
                f"http://127.0.0.1:{p1}/v1/admin/models/unload",
                json={"model_id": "qwen2.5-0.5b"},
                headers=hdrs,
                timeout=10.0,
            )
            default_statuses[label] = r.status_code
            assert r.status_code == 403 and r.json()["error"]["code"] == "admin_disabled"
        assert [m["id"] for m in mgr.list_models()] == ["qwen2.5-0.5b"]
    finally:
        srv1.should_exit = True
        t1.join(timeout=5.0)

    # 2. Operator-enabled server (`admin_api_key="sk-op-v500"`): tenant/client/wrong rejected; operator allowed
    app_op = create_app(
        engine=None,
        model_manager=mgr,
        tenant_api_keys={"sk-tenant-a": "tenant_a"},
        admin_api_key="sk-op-v500",
        structured_logging=True,
    )
    p2 = _free_port()
    srv2 = uvicorn.Server(uvicorn.Config(app_op, host="127.0.0.1", port=p2, log_level="error"))
    t2 = threading.Thread(target=srv2.run, daemon=True)
    t2.start()
    while not srv2.started:
        time.sleep(0.02)

    try:
        r_missing = httpx.post(
            f"http://127.0.0.1:{p2}/v1/admin/models/unload",
            json={"model_id": "qwen2.5-0.5b"},
            timeout=10.0,
        )
        r_tenant = httpx.post(
            f"http://127.0.0.1:{p2}/v1/admin/models/load",
            headers={"Authorization": "Bearer sk-tenant-a"},
            json={"model_id": "rogue", "model_path": str(MISTRAL_PATH)},
            timeout=10.0,
        )
        r_wrong = httpx.post(
            f"http://127.0.0.1:{p2}/v1/admin/models/swap",
            headers={"Authorization": "Bearer sk-wrong-op", "X-Admin-Key": "sk-op-v500"},
            json={
                "old_model_id": "qwen2.5-0.5b",
                "new_model": {"model_id": "rogue", "model_path": str(MISTRAL_PATH)},
            },
            timeout=10.0,
        )
        assert r_missing.status_code == 401
        assert r_tenant.status_code == 403
        assert r_wrong.status_code == 403
        assert [m["id"] for m in mgr.list_models()] == ["qwen2.5-0.5b"]

        # Valid operator key unloads Qwen2.5-0.5B and re-loads it on live GPU server
        r_op_unload = httpx.post(
            f"http://127.0.0.1:{p2}/v1/admin/models/unload",
            headers={"Authorization": "Bearer sk-op-v500"},
            json={"model_id": "qwen2.5-0.5b", "timeout_s": 30.0},
            timeout=60.0,
        )
        assert r_op_unload.status_code == 200
        assert httpx.get(f"http://127.0.0.1:{p2}/ready", timeout=5.0).status_code == 503

        r_op_load = httpx.post(
            f"http://127.0.0.1:{p2}/v1/admin/models/load",
            headers={"Authorization": "Bearer sk-op-v500"},
            json={
                "model_id": "qwen2.5-0.5b",
                "model_path": QWEN_REPO,
                "runtime_kind": "native_fp16",
                "max_seq_len": 512,
                "max_batch_size": 8,
                "use_cuda_graph": True,
            },
            timeout=120.0,
        )
        assert r_op_load.status_code == 200
        assert httpx.get(f"http://127.0.0.1:{p2}/ready", timeout=5.0).status_code == 200

        oai = openai.OpenAI(
            base_url=f"http://127.0.0.1:{p2}/v1",
            api_key="sk-tenant-a",
            max_retries=0,
            timeout=30.0,
        )
        comp = oai.chat.completions.create(
            model="qwen2.5-0.5b",
            messages=[{"role": "user", "content": "Say hello cleanly."}],
            max_tokens=8,
        )
        assert comp.choices[0].finish_reason in ("length", "stop")

        logs_dump = app_op.state.audit_logger.dump_jsonl()
        assert "sk-op-v500" not in logs_dump
        assert "sk-tenant-a" not in logs_dump
        assert "Say hello cleanly" not in logs_dump

        return {
            "status": "PASS",
            "default_disabled_statuses": default_statuses,
            "operator_missing_status": r_missing.status_code,
            "tenant_key_rejected_status": r_tenant.status_code,
            "wrong_key_swap_rejected_status": r_wrong.status_code,
            "operator_unload_status": r_op_unload.status_code,
            "operator_load_status": r_op_load.status_code,
            "reloaded_inference_reply": comp.choices[0].message.content,
            "secret_or_prompt_leaks_in_audit": 0,
        }
    finally:
        srv2.should_exit = True
        t2.join(timeout=5.0)
        mgr.close_all()
        _clear_cuda()


def _check_sanctioned_container_runtime() -> dict[str, Any]:
    """Check only sanctioned container paths on this host without bypassing permissions."""
    docker_bin = shutil.which("docker")
    podman_bin = shutil.which("podman")
    newuidmap_bin = shutil.which("newuidmap")
    nvidia_ctk = shutil.which("nvidia-ctk")
    nvidia_ccli = shutil.which("nvidia-container-cli")

    docker_reason = "docker binary not installed"
    if docker_bin is not None:
        d_info = _run([docker_bin, "info"], cwd=REPO_ROOT, timeout=15)
        docker_reason = (d_info.stderr or d_info.stdout).strip().splitlines()[-1]

    user_sock = Path(f"/run/user/{os.getuid()}/docker.sock")
    return {
        "container_deployment_status": "UNVALIDATED",
        "daemon_execution_status": "BLOCKED",
        "reason": docker_reason,
        "sanctioned_probes": {
            "docker_binary": docker_bin,
            "podman_binary": podman_bin,
            "newuidmap_binary": newuidmap_bin,
            "nvidia_ctk": nvidia_ctk,
            "nvidia_container_cli": nvidia_ccli,
            "user_docker_socket_exists": user_sock.exists(),
        },
        "note": "No authorized GPU-capable container runtime/daemon is available on this host without escalation; wheel smoke or CI image publish does not establish container runtime support.",
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    head_sha = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    tree_sha = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD:cutile_forge"], text=True
    ).strip()

    report: dict[str, Any] = {
        "tested_source_sha": head_sha,
        "cutile_forge_tree_sha": tree_sha,
        "target_version": "5.0.0",
        "wheel_500_smoke": _check_clean_500_wheel(),
        "admin_protection_e2e_gpu": _check_admin_protection_e2e_gpu(),
        "container_runtime": _check_sanctioned_container_runtime(),
    }
    out_path = ARTIFACTS_DIR / "v500_pre_promotion_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
