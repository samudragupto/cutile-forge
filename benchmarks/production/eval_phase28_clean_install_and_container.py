"""Phase 28 clean wheel build, isolated venv CLI/SDK/GPU smoke, and container runtime check."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "benchmarks" / "validation_artifacts" / "v5.0.0"
VENV_PY = Path(sys.executable)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "commit": subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "cutile_forge_tree": subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD:cutile_forge"], text=True
        ).strip(),
    }

    with tempfile.TemporaryDirectory(prefix="cutile_p28_wheel_") as tmp_str:
        tmp = Path(tmp_str)
        wheel_dir = tmp / "wheels"
        inst_dir = tmp / "site"
        wheel_dir.mkdir(parents=True, exist_ok=True)
        inst_dir.mkdir(parents=True, exist_ok=True)

        # 1. Build wheel cleanly from repo root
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
        wheels = sorted(wheel_dir.glob("cutile_forge-*.whl"))
        assert b_res.returncode == 0 and len(wheels) == 1, f"Wheel build failed: {b_res.stderr}"
        whl = wheels[0]

        # 2. Install built wheel into an isolated target directory (no editable link to source)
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
        assert i_res.returncode == 0, f"Wheel target install failed: {i_res.stderr}"

        env_clean = dict(os.environ)
        venv_site = str(
            Path(sys.executable).resolve().parent.parent / "lib" / "python3.12" / "site-packages"
        )
        env_clean["PYTHONPATH"] = f"{inst_dir}:{venv_site}"
        env_clean["HF_HUB_OFFLINE"] = "1"
        env_clean["HF_HOME"] = "/var/tmp/arrhat_models/hf_cache"
        cli_bin = str(inst_dir / "bin" / "cutile-forge")

        # 3. Verify package loads from inst_dir (not editable source tree) + run CLI checks from /tmp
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
        assert (
            str(inst_dir) in imp_info["file"]
        ), f"Expected isolated wheel path, got {imp_info['file']}"

        help_res = _run([cli_bin, "--help"], cwd=tmp, env=env_clean)
        assert help_res.returncode == 0
        for subcmd in ("serve", "models", "load", "autotune"):
            assert subcmd in help_res.stdout

        val_res = _run(
            [
                cli_bin,
                "models",
                "validate",
                "--model",
                "/home/arrhat/models/mistral_7b_4bit",
                "--json",
            ],
            cwd=tmp,
            env=env_clean,
        )
        assert val_res.returncode == 0, val_res.stderr + val_res.stdout
        val_json = json.loads(val_res.stdout)
        assert val_json["valid"] is True

        doc_res = _run([cli_bin, "doctor", "--require-gpu", "--json"], cwd=tmp, env=env_clean)
        assert doc_res.returncode == 0, doc_res.stderr + doc_res.stdout
        doc_json = json.loads(doc_res.stdout)
        assert doc_json["ok"] is True

        # 4. Real GPU `cutile-forge load` smoke using Qwen2.5-0.5B from isolated wheel
        load_res = _run(
            [
                cli_bin,
                "load",
                "--model",
                "Qwen/Qwen2.5-0.5B",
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

        # 5. Live GPU `cutile-forge serve` subprocess queried via official openai client
        port = _free_port()
        srv_proc = subprocess.Popen(
            [
                cli_bin,
                "serve",
                "--model",
                "/home/arrhat/models/mistral_7b_4bit",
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
        openai_reply = ""
        try:
            import httpx
            import openai

            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                if srv_proc.poll() is not None:
                    out, err = srv_proc.communicate()
                    raise RuntimeError(f"Server exited early ({srv_proc.returncode}): {out}\n{err}")
                try:
                    r = httpx.get(f"http://127.0.0.1:{port}/ready", timeout=2.0)
                    if r.status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Clean wheel server did not become ready within 120s")

            cli_oai = openai.OpenAI(
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="unused",
                timeout=30.0,
                max_retries=0,
            )
            comp = cli_oai.chat.completions.create(
                model="mistral-7b-4bit",
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=8,
            )
            openai_reply = comp.choices[0].message.content or ""
            assert comp.choices[0].finish_reason in ("length", "stop")
        finally:
            srv_proc.terminate()
            srv_proc.wait(timeout=15)

        report["clean_wheel_install"] = {
            "status": "PASS",
            "wheel_name": whl.name,
            "imported_file": imp_info["file"],
            "package_version": imp_info["version"],
            "validate_mistral": val_json,
            "doctor_ok": doc_json["ok"],
            "cli_load_qwen": load_json,
            "live_serve_openai_reply_len": len(openai_reply),
        }

    # 6. Check container runtime status cleanly without bypassing permissions
    docker_bin = shutil.which("docker")
    compose_exists = (REPO_ROOT / "docker-compose.yml").exists()
    dockerfile_exists = (REPO_ROOT / "Dockerfile").exists()
    container_info: dict[str, Any] = {
        "dockerfile_present": dockerfile_exists,
        "docker_compose_present": compose_exists,
        "docker_binary": docker_bin,
    }
    if docker_bin is None:
        container_info["status"] = "BLOCKED"
        container_info["reason"] = "docker CLI binary not installed"
    else:
        d_res = _run([docker_bin, "info"], cwd=REPO_ROOT, timeout=15)
        if d_res.returncode == 0:
            container_info["status"] = "AVAILABLE"
        else:
            container_info["status"] = "BLOCKED"
            container_info["reason"] = (d_res.stderr or d_res.stdout).strip().splitlines()[-1]
    report["container_runtime"] = container_info

    out_path = ARTIFACTS_DIR / "phase28_clean_install_and_container.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
