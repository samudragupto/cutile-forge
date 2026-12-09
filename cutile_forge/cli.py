"""Unified CLI entrypoint (`cutile-forge serve`, `bench`, `doctor`, and `inspect`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class _NativeServingAdapter:
    """Adapter exposing `InferenceEngine`-compatible serving methods atop `NativeModelRuntime`."""

    def __init__(self, runtime: Any, target: str = "sm_120") -> None:
        self.runtime = runtime
        self.config = runtime.config
        self.target = target
        self.radix_cache = None

    @property
    def graph_fallback_count(self) -> int:
        return int(getattr(self.runtime, "graph_fallback_count", 0))

    def _to_ids(self, prompt_ids: Any) -> list[int]:
        if hasattr(prompt_ids, "tolist"):
            raw = prompt_ids.tolist()
            return [int(x) for x in (raw[0] if raw and isinstance(raw[0], list) else raw)]
        return [int(x) for x in prompt_ids]

    def generate_ids(
        self,
        prompt_ids: Any,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> list[int]:
        ids = self._to_ids(prompt_ids)
        out, _ = self.runtime.generate(ids, max_new_tokens=max_new_tokens, sync_interval=16)
        return list(out)

    def generate_batch(
        self,
        prompts: list[Any],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> list[list[int]]:
        batch_ids = [self._to_ids(p) for p in prompts]
        outs, _ = self.runtime.generate_batch(batch_ids, max_new_tokens=max_new_tokens)
        return [list(o) for o in outs]

    def stream_ids(
        self,
        prompt_ids: Any,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Iterator[int]:
        import torch

        ids = self._to_ids(prompt_ids)
        p_t = torch.tensor([ids], dtype=torch.long, device=self.runtime.device)
        tok_t = self.runtime.prefill(p_t)
        yield int(tok_t.item())
        pos = len(ids)
        for _ in range(max(0, max_new_tokens - 1)):
            tok_t = self.runtime.decode_step(tok_t, pos=pos)
            pos += 1
            yield int(tok_t.item())


def main() -> None:
    parser = argparse.ArgumentParser(prog="cutile-forge", description="CuTileForge CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start OpenAI-compatible inference server")
    serve_p.add_argument("--model", type=Path, required=True)
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--target", default="sm_120")
    serve_p.add_argument("--api-key", default=None)
    serve_p.add_argument(
        "--tenant-api-key",
        action="append",
        default=None,
        help="Repeatable TENANT_ID=API_KEY pair enabling isolated server-side prefix caching",
    )
    serve_p.add_argument("--max-concurrent", type=int, default=64)
    serve_p.add_argument("--max-batch-size", type=int, default=64)
    serve_p.add_argument("--batch-wait-ms", type=float, default=2.0)
    serve_p.add_argument("--max-prompt-tokens", type=int, default=2048)
    serve_p.add_argument("--native-runtime", action="store_true")
    serve_p.add_argument(
        "--extra-model",
        action="append",
        default=None,
        help="Repeatable ID=PATH (or PATH) additional model to co-host on this single GPU",
    )
    serve_p.add_argument("--vram-budget-gb", type=float, default=16.0)
    serve_p.add_argument("--max-queue-depth", type=int, default=None)
    serve_p.add_argument("--request-timeout-s", type=float, default=60.0)
    serve_p.add_argument(
        "--enable-chunked-prefill",
        action="store_true",
        help="Opt-in decode-first chunked prefill (disabled by default; trades TTFT p99 for lower active-decode ITL)",
    )
    serve_p.add_argument("--prefill-chunk-size", type=int, default=256)
    serve_p.add_argument("--max-num-batched-tokens", type=int, default=512)
    serve_p.add_argument(
        "--admin-api-key",
        default=None,
        help="Operator bearer token enabling /v1/admin/models/{load,unload,swap} (disabled by default)",
    )
    serve_p.add_argument("--log-json", action="store_true")

    bench_p = sub.add_parser("bench", help="Run CuTileForge benchmark suite")
    bench_p.add_argument("target_suite", nargs="?", default=None, help="Optional suite: release")
    bench_p.add_argument("--model", type=Path, default=Path("/home/arrhat/models/mistral_7b_4bit"))
    bench_p.add_argument("--output", type=Path, default=Path("benchmarks/results_5090"))
    bench_p.add_argument("--target", default="sm_120")
    bench_p.add_argument("--gpu", default="rtx5090")
    bench_p.add_argument("--micro-only", action="store_true")
    bench_p.add_argument("--soak-seconds", type=int, default=60)
    bench_p.add_argument("--bench-set", choices=["quick", "full"], default="quick")

    reg_p = sub.add_parser("regress", help="Run 8-model production correctness regression suite")
    reg_p.add_argument("--tier", choices=["fast", "full"], default="fast")
    reg_p.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/validation_artifacts/v3.2.0/phase15_regression"),
    )
    reg_p.add_argument("--max-tokens", type=int, default=256)
    reg_p.add_argument("--num-prompts", type=int, default=5)
    reg_p.add_argument("--target", default="sm_120")

    doc_p = sub.add_parser("doctor", help="Diagnose CUDA, cuda.tile, and system compatibility")
    doc_p.add_argument("--json", action="store_true", help="Emit structured JSON report")
    doc_p.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail if CUDA GPU or cuda.tile is unavailable",
    )

    insp_p = sub.add_parser("inspect", help="Inspect TFG fusion, HBM traffic & buffer reuse")
    insp_p.add_argument("--seq-len", type=int, default=256)
    insp_p.add_argument("--target", default="sm_120")
    insp_p.add_argument("--json", action="store_true", help="Emit JSON report")

    imp_p = sub.add_parser(
        "import-hardware-report",
        help="Validate and import an external hardware report (e.g., RTX 4060, multi-GPU)",
    )
    imp_p.add_argument("path", type=Path, help="Path to manifest.json or artifact directory")
    imp_p.add_argument(
        "--dest",
        type=Path,
        default=Path("benchmarks/validation_artifacts/imported_hardware"),
        help="Destination directory for imported reports",
    )
    imp_p.add_argument(
        "--update-matrix",
        type=Path,
        default=None,
        help="Optional HARDWARE_SUPPORT_MATRIX.md path to update on successful import",
    )

    models_p = sub.add_parser(
        "models", help="Inspect and validate verified offline model checkpoints"
    )
    models_sub = models_p.add_subparsers(dest="models_action", required=True)
    models_list_p = models_sub.add_parser("list", help="List validated local checkpoint candidates")
    models_list_p.add_argument("--path", type=Path, default=Path("/home/arrhat/models"))
    models_list_p.add_argument("--json", action="store_true")

    models_val_p = models_sub.add_parser("validate", help="Validate model contract & revision pin")
    models_val_p.add_argument("--model", required=True, help="Local path or offline HF repo ID")
    models_val_p.add_argument("--model-id", default=None)
    models_val_p.add_argument("--revision", default="main")
    models_val_p.add_argument("--max-seq-len", type=int, default=1024)
    models_val_p.add_argument("--max-batch-size", type=int, default=16)
    models_val_p.add_argument("--kv-dtype", default="fp16")
    models_val_p.add_argument("--allow-remote-code", action="store_true")
    models_val_p.add_argument("--json", action="store_true")

    load_p = sub.add_parser("load", help="Validate, load, warm up, smoke-test, and unload a model")
    load_p.add_argument("--model", required=True)
    load_p.add_argument("--model-id", default=None)
    load_p.add_argument("--revision", default="main")
    load_p.add_argument("--max-seq-len", type=int, default=1024)
    load_p.add_argument("--max-batch-size", type=int, default=16)
    load_p.add_argument("--kv-dtype", default="fp16")
    load_p.add_argument("--vram-budget-gb", type=float, default=16.0)
    load_p.add_argument("--prompt", default="Hello")
    load_p.add_argument("--max-tokens", type=int, default=8)
    load_p.add_argument("--allow-remote-code", action="store_true")
    load_p.add_argument("--json", action="store_true")

    auto_p = sub.add_parser(
        "autotune", help="Run or roll back persistent bounded kernel autotuning"
    )
    auto_p.add_argument("--op", choices=["gemm", "quant_gemm"], default="gemm")
    auto_p.add_argument("--shape", default="16x4096x4096", help="MxNxK tuple like 16x4096x4096")
    auto_p.add_argument("--dtype", default="float16")
    auto_p.add_argument("--model-id", default="")
    auto_p.add_argument("--quant-format", default="gptq")
    auto_p.add_argument("--kv-dtype", default="fp16")
    auto_p.add_argument("--target", default="sm_120")
    auto_p.add_argument("--db", type=Path, default=None)
    auto_p.add_argument("--benchmark-gpu", action="store_true")
    auto_p.add_argument("--rollback", action="store_true")
    auto_p.add_argument("--json", action="store_true")

    args = parser.parse_args()
    target = getattr(args, "target", None)
    if target is not None:
        os.environ["CUTILE_ARCH"] = target

    if args.command == "inspect":
        from cutile_forge.forge.codegen import compile_tfg
        from cutile_forge.forge.fusion_graph import build_mistral_layer_tfg
        from cutile_forge.vision import inspect_compilation

        orig = build_mistral_layer_tfg(0, seq_len=args.seq_len)
        graph = build_mistral_layer_tfg(0, seq_len=args.seq_len)
        compiled = compile_tfg(graph, target=args.target, run_passes=True)
        summary = inspect_compilation(orig, compiled)
        print(json.dumps(summary.to_dict(), indent=2) if args.json else summary.to_markdown())
        return

    if args.command == "doctor":
        from cutile_forge.doctor import run_diagnostics

        report = run_diagnostics(require_gpu=args.require_gpu)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.format_text())
        sys.exit(0 if report.ok else 1)

    if args.command == "serve":
        import uvicorn

        from cutile_forge.engine import InferenceEngine, Mistral7B, ModelConfig
        from cutile_forge.engine.config import GPUConfig
        from cutile_forge.engine.weight_loader import load_gptq_weights
        from cutile_forge.server import ModelLifecycleManager, ModelManifest, create_app

        tenant_keys: dict[str, str] | None = None
        if args.tenant_api_key:
            tenant_keys = {}
            for spec in args.tenant_api_key:
                if "=" not in spec:
                    raise ValueError(
                        f"Invalid --tenant-api-key {spec!r}; expected TENANT_ID=API_KEY"
                    )
                t_id, t_key = spec.split("=", 1)
                if not t_id or not t_key:
                    raise ValueError("TENANT_ID and API_KEY in --tenant-api-key must be non-empty")
                tenant_keys[t_key] = t_id

        if args.extra_model:
            mgr = ModelLifecycleManager(
                vram_budget_mb=float(args.vram_budget_gb) * 1024.0,
                target=args.target,
                max_queue_depth=args.max_queue_depth,
                batch_wait_ms=args.batch_wait_ms,
            )
            primary_id = args.model.name
            mgr.load_model(
                ModelManifest(
                    model_id=primary_id,
                    model_path=str(args.model),
                    max_seq_len=max(512, args.max_prompt_tokens),
                    max_batch_size=args.max_batch_size,
                    use_cuda_graph=bool(args.native_runtime),
                    enable_chunked_prefill=bool(args.enable_chunked_prefill),
                    prefill_chunk_size=args.prefill_chunk_size,
                    max_num_batched_tokens=args.max_num_batched_tokens,
                )
            )
            for extra_spec in args.extra_model:
                if "=" in extra_spec:
                    ex_id, ex_path = extra_spec.split("=", 1)
                else:
                    ex_path = extra_spec
                    ex_id = Path(ex_path).name or extra_spec
                mgr.load_model(
                    ModelManifest(
                        model_id=ex_id.strip(),
                        model_path=ex_path.strip(),
                        max_seq_len=max(512, args.max_prompt_tokens),
                        max_batch_size=min(16, args.max_batch_size),
                        use_cuda_graph=True,
                        enable_chunked_prefill=bool(args.enable_chunked_prefill),
                        prefill_chunk_size=args.prefill_chunk_size,
                        max_num_batched_tokens=args.max_num_batched_tokens,
                    )
                )
            app = create_app(
                engine=None,
                model_id=primary_id,
                max_batch_size=args.max_batch_size,
                batch_wait_ms=args.batch_wait_ms,
                api_key=args.api_key,
                tenant_api_keys=tenant_keys,
                max_concurrent_requests=args.max_concurrent,
                max_prompt_tokens=args.max_prompt_tokens,
                model_manager=mgr,
                request_timeout_s=args.request_timeout_s,
                max_queue_depth=args.max_queue_depth,
                structured_logging=args.log_json,
                admin_api_key=args.admin_api_key,
                enable_chunked_prefill=bool(args.enable_chunked_prefill),
                prefill_chunk_size=args.prefill_chunk_size,
                max_num_batched_tokens=args.max_num_batched_tokens,
            )
            try:
                uvicorn.run(
                    app, host=args.host, port=args.port, timeout_keep_alive=60, access_log=False
                )
            finally:
                mgr.close_all()
            return

        tok = None
        if (args.model / "config.json").exists():
            from transformers import AutoTokenizer

            weights = load_gptq_weights(args.model, device="cuda", pin_ddr5=False)
            model = Mistral7B(
                weights=weights,
                gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False),
                device="cuda",
            )
            tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        else:
            if not args.model.exists():
                raise FileNotFoundError(f"Model directory not found: {args.model}")
            model = Mistral7B.from_random(ModelConfig(num_hidden_layers=4), device="cuda")

        if args.native_runtime:
            import torch

            from cutile_forge.runtime import NativeModelRuntime

            req_seq = max(512, args.max_prompt_tokens + 256)
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                bytes_per_slot_tok = (
                    model.config.num_hidden_layers
                    * model.config.num_key_value_heads
                    * model.config.head_dim
                    * 4
                )
                max_fit_seq = int(
                    (free_b * 0.78) // max(1, args.max_batch_size * bytes_per_slot_tok)
                )
                if max_fit_seq >= 512:
                    req_seq = min(req_seq, max_fit_seq)
            rt = NativeModelRuntime(
                model,
                max_seq_len=req_seq,
                use_cuda_graph=True,
                max_batch_size=args.max_batch_size,
            )
            # Pre-capture batch buckets up to args.max_batch_size for first context bucket
            if rt.use_cuda_graph and rt._all_layers_on_gpu:
                first_ctx = rt.context_buckets[0]
                for b_cap in (1, 2, 4, 8, 16, 32, 64):
                    if b_cap <= args.max_batch_size:
                        ws = rt._get_or_create_workspace(b_cap)
                        _ = rt._capture_full_step_graph(ws, first_ctx)
            engine: Any = _NativeServingAdapter(rt, target=args.target)
        else:
            engine = InferenceEngine(model, target=args.target)
        app = create_app(
            engine,
            tokenizer=tok,
            model_id=args.model.name,
            max_batch_size=args.max_batch_size,
            batch_wait_ms=args.batch_wait_ms,
            api_key=args.api_key,
            tenant_api_keys=tenant_keys,
            max_concurrent_requests=args.max_concurrent,
            max_prompt_tokens=args.max_prompt_tokens,
            request_timeout_s=args.request_timeout_s,
            max_queue_depth=args.max_queue_depth,
            structured_logging=args.log_json,
            admin_api_key=args.admin_api_key,
            enable_chunked_prefill=bool(args.enable_chunked_prefill),
            prefill_chunk_size=args.prefill_chunk_size,
            max_num_batched_tokens=args.max_num_batched_tokens,
        )
        uvicorn.run(app, host=args.host, port=args.port, timeout_keep_alive=60, access_log=False)
    elif args.command == "bench":
        import importlib

        if args.target_suite == "release":
            old_argv = sys.argv
            sys.argv = [
                "run_release_validation.py",
                "--model-dir",
                str(args.model),
                "--soak-seconds",
                str(args.soak_seconds),
                "--bench-set",
                args.bench_set,
            ]
            try:
                importlib.import_module("benchmarks.production.run_release_validation").main()
            finally:
                sys.argv = old_argv
        else:
            run_all = importlib.import_module("benchmarks.run_all").run_all

            run_all(
                model_dir=args.model,
                output_dir=args.output,
                micro_only=args.micro_only,
                target=args.target,
                gpu=args.gpu,
            )
    elif args.command == "regress":
        from cutile_forge.regress import run_regression_suite

        reg_report = run_regression_suite(
            tier=args.tier,
            output_dir=args.output,
            num_prompts=args.num_prompts,
            greedy_tokens=args.max_tokens,
        )
        print(reg_report.format_markdown())
        sys.exit(0 if reg_report.all_non_native_or_pass else 1)
    elif args.command == "import-hardware-report":
        from cutile_forge.hardware_reports import import_hardware_report

        result = import_hardware_report(
            report_path=args.path,
            dest_dir=args.dest,
            matrix_path=args.update_matrix,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "models":
        from cutile_forge.sdk.platform import inspect_model

        if args.models_action == "list":
            root = args.path
            found: list[dict[str, Any]] = []
            if root.exists():
                for sub_dir in sorted(root.iterdir()):
                    if sub_dir.is_dir() and (sub_dir / "config.json").exists():
                        try:
                            info = inspect_model(sub_dir)
                            info["status"] = "valid"
                        except Exception as exc:
                            info = {
                                "model_id": sub_dir.name,
                                "resolved_path": str(sub_dir),
                                "status": f"rejected: {exc}",
                            }
                        found.append(info)
            if args.json:
                print(json.dumps({"models": found}, indent=2))
            else:
                for item in found:
                    print(
                        f"{item.get('model_id')} | {item.get('status')} | "
                        f"type={item.get('model_type', '-')} | est_vram_mb={item.get('estimated_vram_mb', '-')}"
                    )
        elif args.models_action == "validate":
            try:
                val_summary = inspect_model(
                    args.model,
                    model_id=args.model_id,
                    revision=args.revision,
                    max_seq_len=args.max_seq_len,
                    max_batch_size=args.max_batch_size,
                    kv_dtype=args.kv_dtype,
                    allow_remote_code=args.allow_remote_code,
                )
                val_summary["valid"] = True
                print(
                    json.dumps(val_summary, indent=2)
                    if args.json
                    else f"VALID: {val_summary['model_id']}"
                )
            except Exception as exc:
                err_out = {"valid": False, "model": str(args.model), "error": str(exc)}
                print(json.dumps(err_out, indent=2) if args.json else f"INVALID: {exc}")
                sys.exit(1)
    elif args.command == "load":
        from cutile_forge.sdk.platform import load_model

        with load_model(
            args.model,
            model_id=args.model_id,
            revision=args.revision,
            max_seq_len=args.max_seq_len,
            max_batch_size=args.max_batch_size,
            kv_dtype=args.kv_dtype,
            vram_budget_mb=float(args.vram_budget_gb) * 1024.0,
            allow_remote_code=args.allow_remote_code,
        ) as session:
            gen = session.generate(args.prompt, max_new_tokens=args.max_tokens)
            payload = {
                "model_id": session.model_id,
                "revision": session.revision,
                "loaded_vram_mb": round(session.loaded_vram_mb, 2),
                "output_preview": str(gen)[:120],
            }
            print(json.dumps(payload, indent=2) if args.json else f"Loaded {payload}")
    elif args.command == "autotune":
        from cutile_forge.autotune import CostGuidedAutotuner, TuningDatabase

        shape = tuple(int(d) for d in args.shape.lower().split("x"))
        if len(shape) != 3:
            raise ValueError(f"Expected MxNxK --shape, got {args.shape!r}")
        db = TuningDatabase(args.db) if args.db else TuningDatabase()
        tuner = CostGuidedAutotuner(target=args.target, db=db)
        if args.rollback:
            rb = tuner.rollback(
                args.op,
                shape,
                dtype=args.dtype,
                model_id=args.model_id,
                quant_format=args.quant_format if args.op == "quant_gemm" else "",
                kv_dtype=args.kv_dtype,
                default_config={"tile_shape": [16, 64, 32], "occupancy": 2, "pipeline_stages": 2},
            )
            print(json.dumps(rb, indent=2) if args.json else f"Rolled back: {rb}")
        elif args.op == "quant_gemm":
            rec = tuner.tune_quantized_gemm(
                shape[0],
                shape[1],
                shape[2],
                quant_format=args.quant_format or "gptq",
                benchmark_on_gpu=args.benchmark_gpu,
            )
            res = {
                "op": rec.op,
                "arch": rec.arch,
                "shape": list(rec.shape),
                "tile_shape": list(rec.tile_shape),
                "latency_ms": rec.latency_ms,
                "verified": rec.verified,
                "fingerprint": rec.fingerprint,
            }
            print(json.dumps(res, indent=2) if args.json else f"Autotuned: {res}")
        else:
            rec = tuner.tune_gemm(
                shape[0],
                shape[1],
                shape[2],
                dtype=args.dtype,
                benchmark_on_gpu=args.benchmark_gpu,
            )
            res = {
                "op": rec.op,
                "arch": rec.arch,
                "shape": list(rec.shape),
                "tile_shape": list(rec.tile_shape),
                "latency_ms": rec.latency_ms,
                "verified": rec.verified,
                "fingerprint": rec.fingerprint,
            }
            print(json.dumps(res, indent=2) if args.json else f"Autotuned: {res}")


if __name__ == "__main__":
    main()
