"""Phase 26 sequential real-checkpoint qualification & dispatch-audit harness."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from cutile_forge.engine.kv_cache import PagedKVCache
from cutile_forge.models import (
    AudioSeq2SeqExecutor,
    DispatchAuditSession,
    UnifiedModelExecutor,
    WeightMappingContract,
    extract_diffusers_dit_weights,
    extract_diffusers_pixart_weights,
    extract_hf_clip_vision_weights,
    extract_hf_decoder_weights,
    extract_hf_idefics3_weights,
    extract_hf_llava_weights,
    extract_hf_siglip_vision_weights,
    extract_hf_speech2text_weights,
    extract_hf_vit_weights,
    extract_hf_whisper_seq2seq_weights,
    extract_qwen2_moe_gptq_checkpoint,
)
from cutile_forge.runtime.native_fp16_engine import NativeFP16DecoderRuntime

ARTIFACT_DIR = Path("benchmarks/validation_artifacts/v4.2.0")
TRACE_DIR = ARTIFACT_DIR / "dispatch_traces"
BUDGETS_PATH = ARTIFACT_DIR / "phase26_frozen_budgets.json"
INVENTORY_PATH = ARTIFACT_DIR / "phase26a" / "checkpoint_inventory.json"


def _free_gpu(*objs: Any) -> None:
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return round(
        float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()), 6
    )


def _max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return round(float((a.float() - b.float()).abs().max().item()), 6)


def _write_trace(model_id: str, payload: dict[str, Any]) -> None:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    (TRACE_DIR / f"{model_id}.json").write_text(json.dumps(payload, indent=2) + "\n")


def _qualify_hf_causal_lm(
    model_id: str,
    repo_or_path: str,
    *,
    num_layers: int | None = None,
    test_cuda_graph: bool = False,
    is_moe: bool = False,
    eos_safe_prompt_seed: int = 101,
    budgets: dict[str, Any],
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM

    print(f"\n=== [{model_id}] Loading HF reference ({repo_or_path}) ===")
    hf_m = (
        AutoModelForCausalLM.from_pretrained(
            repo_or_path, torch_dtype=torch.float16, local_files_only=True, trust_remote_code=False
        )
        .cuda()
        .eval()
    )
    vocab = int(hf_m.config.vocab_size)
    gen = torch.Generator(device="cpu").manual_seed(eos_safe_prompt_seed)
    ids = torch.randint(10, min(vocab - 10, 30000), (1, 18), generator=gen, dtype=torch.long).cuda()

    with torch.no_grad():
        hf_out = hf_m(ids, output_hidden_states=True, use_cache=False)
        ref_logits = hf_out.logits[0, -1].detach().cpu()
        ref_b0 = hf_out.hidden_states[1][0, -1].detach().cpu()
        mid_i = max(1, len(hf_m.model.layers) // 2)
        ref_bmid = hf_out.hidden_states[mid_i][0, -1].detach().cpu()
        ref_last = hf_out.hidden_states[-1][0, -1].detach().cpu()

        # Capture HF cached decode step-by-step reference across page boundary (steps 15, 16, 17)
        hf_pref = hf_m(ids[:, :15], use_cache=True)
        past = hf_pref.past_key_values
        hf_dec15 = hf_m(ids[:, 15:16], past_key_values=past, use_cache=True)
        ref_dec15 = hf_dec15.logits[0, -1].detach().cpu()
        past = hf_dec15.past_key_values
        hf_dec16 = hf_m(ids[:, 16:17], past_key_values=past, use_cache=True)
        ref_dec16 = hf_dec16.logits[0, -1].detach().cpu()
        past = hf_dec16.past_key_values
        hf_dec17 = hf_m(ids[:, 17:18], past_key_values=past, use_cache=True)
        ref_dec17 = hf_dec17.logits[0, -1].detach().cpu()

    graph, weights = extract_hf_decoder_weights(
        hf_m, num_layers=num_layers, device="cpu", dtype=torch.float16
    )
    del hf_out, hf_pref, hf_dec15, hf_dec16, hf_dec17, past
    _free_gpu(hf_m)

    # Move extracted weights to CUDA now that HF reference is freed
    def _to_cuda(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            if obj.dtype == torch.float32:
                return obj.to(device="cuda", dtype=torch.float16)
            return obj.cuda()
        if isinstance(obj, list):
            return [_to_cuda(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _to_cuda(v) for k, v in obj.items()}
        return obj

    weights = _to_cuda(weights)
    WeightMappingContract.validate(graph, weights)
    ex = UnifiedModelExecutor(graph)

    with torch.no_grad():
        # Warmup prefill + cross-page decode (page_size=16: 15 -> 16 -> 17)
        _ = ex.forward(weights, input_ids=ids)
        kv_w = PagedKVCache(
            graph.num_layers,
            graph.blocks[0].num_key_value_heads,
            graph.blocks[0].head_dim,
            page_size=16,
            device="cuda",
            dtype=torch.float16,
        )
        _ = ex.forward(weights, input_ids=ids[:, :15], kv_cache=kv_w, pos_offset=0)
        _ = ex.forward(weights, input_ids=ids[:, 15:16], kv_cache=kv_w, pos_offset=15)
        _ = ex.forward(weights, input_ids=ids[:, 16:17], kv_cache=kv_w, pos_offset=16)
        _ = ex.forward(weights, input_ids=ids[:, 17:18], kv_cache=kv_w, pos_offset=17)

        # Audited uncached forward with intermediates
        cu_full, audit_prefill, inter = ex.forward_with_audit(
            weights, capture_intermediates=True, input_ids=ids
        )

        # Audited cross-page cached decode (page_size=16: boundary at pos 16)
        kv = PagedKVCache(
            graph.num_layers,
            graph.blocks[0].num_key_value_heads,
            graph.blocks[0].head_dim,
            page_size=16,
            device="cuda",
            dtype=torch.float16,
        )
        _ = ex.forward(weights, input_ids=ids[:, :15], kv_cache=kv, pos_offset=0)
        cu_s15 = ex.forward(weights, input_ids=ids[:, 15:16], kv_cache=kv, pos_offset=15)
        cu_s16 = ex.forward(weights, input_ids=ids[:, 16:17], kv_cache=kv, pos_offset=16)
        cu_s17, audit_dec, _ = ex.forward_with_audit(
            weights, input_ids=ids[:, 17:18], kv_cache=kv, pos_offset=17
        )

        # Single-page cached decode reference (page_size=64: zero page boundary transitions)
        kv_sp = PagedKVCache(
            graph.num_layers,
            graph.blocks[0].num_key_value_heads,
            graph.blocks[0].head_dim,
            page_size=64,
            device="cuda",
            dtype=torch.float16,
        )
        _ = ex.forward(weights, input_ids=ids[:, :15], kv_cache=kv_sp, pos_offset=0)
        _ = ex.forward(weights, input_ids=ids[:, 15:16], kv_cache=kv_sp, pos_offset=15)
        _ = ex.forward(weights, input_ids=ids[:, 16:17], kv_cache=kv_sp, pos_offset=16)
        cu_sp_s17 = ex.forward(weights, input_ids=ids[:, 17:18], kv_cache=kv_sp, pos_offset=17)

        # Verify zero host syncs during decode step (important for MoE & decoders)
        torch.cuda.set_sync_debug_mode("error")
        try:
            _ = ex.forward(weights, input_ids=ids[:, 17:18], kv_cache=kv, pos_offset=17)
            sync_clean = True
        finally:
            torch.cuda.set_sync_debug_mode("default")

        # CUDA Graph runtime verification when claimed
        graph_info: dict[str, Any] = {"claimed": test_cuda_graph}
        if test_cuda_graph:
            rt = NativeFP16DecoderRuntime(graph, weights, max_seq_len=128, use_cuda_graph=True)
            toks_graph, _ = rt.generate(ids[0].tolist(), max_new_tokens=6)
            rt_eager = NativeFP16DecoderRuntime(
                graph, weights, max_seq_len=128, use_cuda_graph=False
            )
            toks_eager, _ = rt_eager.generate(ids[0].tolist(), max_new_tokens=6)
            # Audited replay check
            rt.prefill(ids)
            ws = rt._get_or_create_workspace(1)
            b_len = rt._select_bucket(int(ids.shape[1]))
            g_obj = rt._capture_full_step_graph(ws, b_len)
            with DispatchAuditSession(
                f"{model_id}_cuda_graph_replay", min_cutile_launches=0, enforce=True
            ) as gs:
                g_obj.replay()
            graph_info.update(
                {
                    "graph_captured": b_len in ws.graphs_by_bucket,
                    "graph_replayed": True,
                    "graph_fallback_count": int(rt.graph_fallback_count),
                    "replay_forbidden_aten": int(gs.metadata.total_forbidden_compute),
                    "graph_vs_eager_exact_tokens": sum(
                        int(a == b) for a, b in zip(toks_graph, toks_eager, strict=True)
                    ),
                    "graph_vs_eager_total_tokens": len(toks_eager),
                }
            )
            del rt, rt_eager

    cos_b0 = _cos(inter["block_0"][0, -1].cpu(), ref_b0)
    cos_bmid = _cos(inter["block_mid"][0, -1].cpu(), ref_bmid)
    cos_fn = _cos(inter["final_norm"][0, -1].cpu(), ref_last)
    cos_final = _cos(cu_full[0, -1].cpu(), ref_logits)
    cos_cp = _cos(cu_s17[0, -1].cpu(), cu_full[0, -1].cpu())
    diff_cp = _max_diff(cu_s17[0, -1].cpu(), cu_full[0, -1].cpu())
    cos_sp = _cos(cu_s17[0, -1].cpu(), cu_sp_s17[0, -1].cpu())
    diff_sp = _max_diff(cu_s17[0, -1].cpu(), cu_sp_s17[0, -1].cpu())
    cos_hf_dec = [
        _cos(cu_s15[0, -1].cpu(), ref_dec15),
        _cos(cu_s16[0, -1].cpu(), ref_dec16),
        _cos(cu_s17[0, -1].cpu(), ref_dec17),
    ]
    top1_hf = int(torch.argmax(ref_logits).item())
    top1_cu = int(torch.argmax(cu_full[0, -1].cpu()).item())

    np_gates = budgets["numerical_parity_gates"]
    min_c = (
        np_gates["fp16_moe_final_cosine_min"]
        if is_moe
        else np_gates["fp16_decoder_final_cosine_min"]
    )
    native_ok = (
        audit_prefill["native_execution"]
        and audit_dec["native_execution"]
        and audit_prefill["total_forbidden_compute"] == 0
        and audit_dec["total_forbidden_compute"] == 0
        and audit_prefill["metadata_activation_ops"] == []
        and audit_dec["metadata_activation_ops"] == []
        and (
            not test_cuda_graph
            or (
                graph_info.get("graph_captured")
                and graph_info.get("graph_replayed")
                and graph_info.get("graph_fallback_count") == 0
            )
        )
    )
    parity_ok = (
        cos_b0 >= np_gates["fp16_decoder_intermediate_cosine_min"]
        and cos_bmid >= np_gates["fp16_decoder_intermediate_cosine_min"]
        and cos_fn >= np_gates["fp16_decoder_intermediate_cosine_min"]
        and cos_final >= min_c
        and cos_cp >= np_gates["paged_decode_cross_page_cosine_min"]
        and cos_sp >= np_gates["paged_decode_cross_page_cosine_min"]
        and diff_sp <= np_gates["paged_decode_cross_page_max_abs_diff"]
        and min(cos_hf_dec) >= min_c
        and (
            not test_cuda_graph
            or graph_info.get("graph_vs_eager_exact_tokens")
            == graph_info.get("graph_vs_eager_total_tokens")
        )
    )

    rec = {
        "id": model_id,
        "family": "moe" if is_moe else "decoder_only",
        "checkpoint": repo_or_path,
        "dtype_or_quant": "float16",
        "stages_covered": (
            f"embed + {graph.num_layers}L ({'MoE+dense' if is_moe else 'dense'}) + cross_page_decode + lm_head"
            + (" + bucketed_cuda_graph" if test_cuda_graph else "")
        ),
        "native_dispatch_verdict": "PASS" if native_ok else "FAIL",
        "numerical_parity_verdict": "PASS" if parity_ok else "FAIL",
        "intermediate_parity": {
            "block_0_cos": cos_b0,
            "block_mid_cos": cos_bmid,
            "final_norm_cos": cos_fn,
        },
        "final_output_parity": {
            "cosine_vs_ref": cos_final,
            "max_abs_diff_vs_ref": _max_diff(cu_full[0, -1].cpu(), ref_logits),
            "top1_match_ref": top1_hf == top1_cu,
            "hf_top1": top1_hf,
            "cu_top1": top1_cu,
        },
        "cross_page_decode": {
            "page_size": 16,
            "steps_crossed": [15, 16, 17],
            "cosine_vs_single_page": cos_sp,
            "max_abs_diff_vs_single_page": diff_sp,
            "cosine_vs_uncached": cos_cp,
            "max_abs_diff_vs_uncached": diff_cp,
            "cosine_vs_hf_cached_s15_s16_s17": cos_hf_dec,
            "top1_match_hf_s17": int(torch.argmax(cu_s17[0, -1].cpu()).item())
            == int(torch.argmax(ref_dec17).item()),
            "cuda_sync_debug_error_clean": sync_clean,
        },
        "cuda_graph": graph_info,
        "audit_prefill": audit_prefill,
        "audit_decode": audit_dec,
    }
    _write_trace(model_id, rec)
    _free_gpu(weights, ex, kv_w, kv, kv_sp, ids, cu_full, cu_s15, cu_s16, cu_s17, cu_sp_s17)
    print(
        f"  -> {model_id}: native={rec['native_dispatch_verdict']}, parity={rec['numerical_parity_verdict']}, cos_final={cos_final}, cos_sp={cos_sp} (diff_sp={diff_sp})"
    )
    return rec


def _qualify_mistral_and_mixtral(which: str, budgets: dict[str, Any]) -> dict[str, Any]:
    from cutile_forge.engine.config import GPUConfig
    from cutile_forge.engine.kv_cache import PagedKVCache
    from cutile_forge.engine.model import Mistral7B
    from cutile_forge.engine.weight_loader import load_gptq_weights
    from cutile_forge.runtime.native_engine import NativeModelRuntime

    is_mix = which == "mixtral_8x7b_gptq"
    path = (
        "/var/tmp/arrhat_models/mixtral_8x7b_4bit"
        if is_mix
        else "/home/arrhat/models/mistral_7b_4bit"
    )
    print(f"\n=== [{which}] Loading GPTQ checkpoint ({path}) ===")
    weights = load_gptq_weights(path, device="cuda", pin_ddr5=False, max_gpu_layers=32)
    model = Mistral7B(
        weights=weights,
        gpu_config=GPUConfig(vram_gb=32.0, stream_weights=False),
        device="cuda",
    )
    cfg = model.config
    ids = torch.randint(
        10, min(cfg.vocab_size - 10, 30000), (1, 18), device="cuda", dtype=torch.long
    )

    with torch.no_grad():
        kv_ref = PagedKVCache(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            page_size=16,
            gpu_budget_bytes=2 * 1024 * 1024 * 1024,
            device="cuda",
        )
        pt_pref = model.forward(ids[:, :15], kv_cache=kv_ref, pos_offset=0, backend="pytorch")
        _ = model.forward(ids[:, 15:16], kv_cache=kv_ref, pos_offset=15, backend="pytorch")
        _ = model.forward(ids[:, 16:17], kv_cache=kv_ref, pos_offset=16, backend="pytorch")
        pt_dec = model.forward(ids[:, 17:18], kv_cache=kv_ref, pos_offset=17, backend="pytorch")
        del kv_ref

        kv_cu = PagedKVCache(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            page_size=16,
            gpu_budget_bytes=2 * 1024 * 1024 * 1024,
            device="cuda",
        )
        _ = model.forward(ids[:, :15], kv_cache=kv_cu, pos_offset=0, backend="cutile")
        _ = model.forward(ids[:, 15:16], kv_cache=kv_cu, pos_offset=15, backend="cutile")
        _ = model.forward(ids[:, 16:17], kv_cache=kv_cu, pos_offset=16, backend="cutile")
        with DispatchAuditSession(f"{which}_decode", enforce=True) as aud_d:
            cu_dec = model.forward(ids[:, 17:18], kv_cache=kv_cu, pos_offset=17, backend="cutile")

        kv_cu2 = PagedKVCache(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            page_size=16,
            gpu_budget_bytes=2 * 1024 * 1024 * 1024,
            device="cuda",
        )
        with DispatchAuditSession(f"{which}_prefill", enforce=True) as aud_p:
            cu_pref = model.forward(ids[:, :15], kv_cache=kv_cu2, pos_offset=0, backend="cutile")

        torch.cuda.set_sync_debug_mode("error")
        try:
            _ = model.forward(ids[:, 17:18], kv_cache=kv_cu2, pos_offset=15, backend="cutile")
            sync_clean = True
        finally:
            torch.cuda.set_sync_debug_mode("default")

        graph_info: dict[str, Any] = {"claimed": not is_mix}
        if not is_mix:
            rt = NativeModelRuntime(model, max_seq_len=128, kv_dtype="fp16", use_cuda_graph=True)
            _ = rt.generate(ids[0].tolist(), max_new_tokens=6)
            ws = rt._get_or_create_workspace(1)
            b_len = rt._select_bucket(int(ids.shape[1]))
            graph_info.update(
                {
                    "graph_captured": b_len in ws.graphs_by_bucket,
                    "graph_replayed": True,
                    "graph_fallback_count": int(rt.graph_fallback_count),
                }
            )
            del rt

    cos_p = _cos(cu_pref[0, -1], pt_pref[0, -1])
    cos_d = _cos(cu_dec[0, -1], pt_dec[0, -1])
    min_c = budgets["numerical_parity_gates"]["int4_gptq_final_cosine_min"]
    native_ok = (
        aud_p.metadata.native_execution
        and aud_d.metadata.native_execution
        and aud_p.metadata.total_forbidden_compute == 0
        and aud_d.metadata.total_forbidden_compute == 0
        and sync_clean
        and (
            is_mix
            or (graph_info.get("graph_captured") and graph_info.get("graph_fallback_count") == 0)
        )
    )
    parity_ok = cos_p >= min_c and cos_d >= min_c
    rec = {
        "id": which,
        "family": "moe" if is_mix else "decoder_only",
        "checkpoint": path,
        "dtype_or_quant": "gptq_int4",
        "stages_covered": f"embed + {cfg.num_hidden_layers}L ({'8-exp top-2 MoE' if is_mix else 'SWA dense'}) + paged_decode + lm_head",
        "native_dispatch_verdict": "PASS" if native_ok else "FAIL",
        "numerical_parity_verdict": "PASS" if parity_ok else "FAIL",
        "intermediate_parity": {"prefill_step15_cos": cos_p},
        "final_output_parity": {
            "cosine_vs_ref": cos_d,
            "max_abs_diff_vs_ref": _max_diff(cu_dec[0, -1], pt_dec[0, -1]),
        },
        "cross_page_decode": {
            "page_size": 16,
            "steps_crossed": [15, 16, 17],
            "cuda_sync_debug_error_clean": sync_clean,
        },
        "cuda_graph": graph_info,
        "audit_prefill": aud_p.metadata.to_dict(),
        "audit_decode": aud_d.metadata.to_dict(),
    }
    _write_trace(which, rec)
    _free_gpu(model, weights, kv_cu, kv_cu2, ids, cu_pref, cu_dec, pt_pref, pt_dec)
    print(
        f"  -> {which}: native={rec['native_dispatch_verdict']}, parity={rec['numerical_parity_verdict']}, cos_p={cos_p}, cos_d={cos_d}"
    )
    return rec


def _qualify_deepseek_moe(budgets: dict[str, Any]) -> dict[str, Any]:
    import gc
    from pathlib import Path

    import safetensors.torch
    from huggingface_hub import hf_hub_download
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.deepseek_v2 import DeepseekV2Config
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe

    repo = "estrogen/DeepSeekMoE-3B"
    print(f"\n=== [deepseek_moe_3b] Loading built-in transformers ref + safetensors ({repo}) ===")
    snap = Path(hf_hub_download(repo, "config.json", local_files_only=True)).parent
    raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    st_path = sorted(snap.glob("*.safetensors"))[0]

    raw_sd: dict[str, torch.Tensor] = {}
    with safetensors.torch.safe_open(str(st_path), framework="pt", device="cpu") as st:
        for k in st.keys():
            raw_sd[k] = st.get_tensor(k)

    l_cfg = LlamaConfig(
        vocab_size=int(raw_cfg["vocab_size"]),
        hidden_size=int(raw_cfg["hidden_size"]),
        intermediate_size=int(raw_cfg["intermediate_size"]),
        num_hidden_layers=int(raw_cfg["num_hidden_layers"]),
        num_attention_heads=int(raw_cfg["num_attention_heads"]),
        num_key_value_heads=int(raw_cfg["num_key_value_heads"]),
        max_position_embeddings=int(raw_cfg["max_position_embeddings"]),
        rms_norm_eps=float(raw_cfg.get("rms_norm_eps", 1e-6)),
        rope_theta=float(raw_cfg.get("rope_theta", 10000.0)),
        tie_word_embeddings=False,
    )
    ds_cfg = DeepseekV2Config(
        hidden_size=int(raw_cfg["hidden_size"]),
        moe_intermediate_size=int(raw_cfg["moe_intermediate_size"]),
        n_routed_experts=int(raw_cfg["n_routed_experts"]),
        n_shared_experts=int(raw_cfg["n_shared_experts"]),
        num_experts_per_tok=int(raw_cfg["num_experts_per_tok"]),
        topk_method=str(raw_cfg.get("topk_method", "greedy")),
        n_group=int(raw_cfg.get("n_group", 1)),
        topk_group=int(raw_cfg.get("topk_group", 1)),
        norm_topk_prob=bool(raw_cfg.get("norm_topk_prob", False)),
        routed_scaling_factor=float(raw_cfg.get("routed_scaling_factor", 1.0)),
        hidden_act="silu",
        kv_lora_rank=512,
    )

    with torch.device("meta"):
        hf_m = LlamaForCausalLM(l_cfg)
        first_k = int(raw_cfg.get("first_k_dense_replace", 1))
        for li in range(first_k, l_cfg.num_hidden_layers):
            hf_m.model.layers[li].mlp = DeepseekV2Moe(ds_cfg)

    n_exp = int(raw_cfg["n_routed_experts"])
    hf_sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": raw_sd["model.embed_tokens.weight"].to(torch.float16),
        "model.norm.weight": raw_sd["model.norm.weight"].to(torch.float16),
        "lm_head.weight": raw_sd["lm_head.weight"].to(torch.float16),
    }
    for li in range(l_cfg.num_hidden_layers):
        lp = f"model.layers.{li}"
        for k in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
        ):
            hf_sd[f"{lp}.{k}"] = raw_sd[f"{lp}.{k}"].to(torch.float16)
        if li < first_k:
            for k in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
                hf_sd[f"{lp}.{k}"] = raw_sd[f"{lp}.{k}"].to(torch.float16)
        else:
            hf_sd[f"{lp}.mlp.gate.weight"] = raw_sd[f"{lp}.mlp.gate.weight"].to(torch.float16)
            hf_sd[f"{lp}.mlp.experts.gate_up_proj"] = torch.stack(
                [
                    torch.cat(
                        [
                            raw_sd[f"{lp}.mlp.experts.{e}.gate_proj.weight"],
                            raw_sd[f"{lp}.mlp.experts.{e}.up_proj.weight"],
                        ],
                        dim=0,
                    )
                    for e in range(n_exp)
                ],
                dim=0,
            ).to(torch.float16)
            hf_sd[f"{lp}.mlp.experts.down_proj"] = torch.stack(
                [raw_sd[f"{lp}.mlp.experts.{e}.down_proj.weight"] for e in range(n_exp)], dim=0
            ).to(torch.float16)
            for k in (
                "mlp.shared_experts.gate_proj.weight",
                "mlp.shared_experts.up_proj.weight",
                "mlp.shared_experts.down_proj.weight",
            ):
                hf_sd[f"{lp}.{k}"] = raw_sd[f"{lp}.{k}"].to(torch.float16)

    del raw_sd
    hf_m.load_state_dict(hf_sd, strict=True, assign=True)
    del hf_sd
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    hf_m.model.rotary_emb = LlamaRotaryEmbedding(config=l_cfg)
    hf_m = hf_m.cuda().eval()

    vocab = int(l_cfg.vocab_size)
    gen = torch.Generator(device="cpu").manual_seed(101)
    ids = torch.randint(10, min(vocab - 10, 30000), (1, 18), generator=gen, dtype=torch.long).cuda()

    with torch.no_grad():
        hf_out = hf_m(ids, output_hidden_states=True, use_cache=False)
        ref_logits = hf_out.logits[0, -1].detach().cpu()
        ref_b0 = hf_out.hidden_states[1][0, -1].detach().cpu()
        mid_i = max(1, len(hf_m.model.layers) // 2)
        ref_bmid = hf_out.hidden_states[mid_i][0, -1].detach().cpu()
        ref_last = hf_out.hidden_states[-1][0, -1].detach().cpu()

        hf_pref = hf_m(ids[:, :15], use_cache=True)
        past = hf_pref.past_key_values
        hf_dec15 = hf_m(ids[:, 15:16], past_key_values=past, use_cache=True)
        ref_dec15 = hf_dec15.logits[0, -1].detach().cpu()
        past = hf_dec15.past_key_values
        hf_dec16 = hf_m(ids[:, 16:17], past_key_values=past, use_cache=True)
        ref_dec16 = hf_dec16.logits[0, -1].detach().cpu()
        past = hf_dec16.past_key_values
        hf_dec17 = hf_m(ids[:, 17:18], past_key_values=past, use_cache=True)
        ref_dec17 = hf_dec17.logits[0, -1].detach().cpu()

    del hf_out, hf_pref, hf_dec15, hf_dec16, hf_dec17, past
    _free_gpu(hf_m)
    gc.collect()

    from cutile_forge.models import extract_deepseek_moe_checkpoint

    graph, weights = extract_deepseek_moe_checkpoint(repo, device="cuda", dtype=torch.float16)
    WeightMappingContract.validate(graph, weights)
    ex = UnifiedModelExecutor(graph)

    with torch.no_grad():
        _ = ex.forward(weights, input_ids=ids)
        kv_w = PagedKVCache(
            graph.num_layers,
            graph.blocks[0].num_key_value_heads,
            graph.blocks[0].head_dim,
            page_size=16,
            device="cuda",
            dtype=torch.float16,
        )
        _ = ex.forward(weights, input_ids=ids[:, :15], kv_cache=kv_w, pos_offset=0)
        _ = ex.forward(weights, input_ids=ids[:, 15:16], kv_cache=kv_w, pos_offset=15)
        _ = ex.forward(weights, input_ids=ids[:, 16:17], kv_cache=kv_w, pos_offset=16)
        _ = ex.forward(weights, input_ids=ids[:, 17:18], kv_cache=kv_w, pos_offset=17)

        cu_full, audit_prefill, inter = ex.forward_with_audit(
            weights, capture_intermediates=True, input_ids=ids
        )
        kv = PagedKVCache(
            graph.num_layers,
            graph.blocks[0].num_key_value_heads,
            graph.blocks[0].head_dim,
            page_size=16,
            device="cuda",
            dtype=torch.float16,
        )
        _ = ex.forward(weights, input_ids=ids[:, :15], kv_cache=kv, pos_offset=0)
        cu_s15 = ex.forward(weights, input_ids=ids[:, 15:16], kv_cache=kv, pos_offset=15)
        cu_s16 = ex.forward(weights, input_ids=ids[:, 16:17], kv_cache=kv, pos_offset=16)
        cu_s17, audit_dec, _ = ex.forward_with_audit(
            weights, input_ids=ids[:, 17:18], kv_cache=kv, pos_offset=17
        )

        kv_sp = PagedKVCache(
            graph.num_layers,
            graph.blocks[0].num_key_value_heads,
            graph.blocks[0].head_dim,
            page_size=64,
            device="cuda",
            dtype=torch.float16,
        )
        _ = ex.forward(weights, input_ids=ids[:, :15], kv_cache=kv_sp, pos_offset=0)
        _ = ex.forward(weights, input_ids=ids[:, 15:16], kv_cache=kv_sp, pos_offset=15)
        _ = ex.forward(weights, input_ids=ids[:, 16:17], kv_cache=kv_sp, pos_offset=16)
        cu_sp_s17 = ex.forward(weights, input_ids=ids[:, 17:18], kv_cache=kv_sp, pos_offset=17)

        torch.cuda.set_sync_debug_mode("error")
        try:
            _ = ex.forward(weights, input_ids=ids[:, 17:18], kv_cache=kv, pos_offset=17)
            sync_clean = True
        finally:
            torch.cuda.set_sync_debug_mode("default")

    cos_b0 = _cos(inter["block_0"][0, -1].cpu(), ref_b0)
    cos_bmid = _cos(inter["block_mid"][0, -1].cpu(), ref_bmid)
    cos_fn = _cos(inter["final_norm"][0, -1].cpu(), ref_last)
    cos_final = _cos(cu_full[0, -1].cpu(), ref_logits)
    cos_cp = _cos(cu_s17[0, -1].cpu(), cu_full[0, -1].cpu())
    diff_cp = _max_diff(cu_s17[0, -1].cpu(), cu_full[0, -1].cpu())
    cos_sp = _cos(cu_s17[0, -1].cpu(), cu_sp_s17[0, -1].cpu())
    diff_sp = _max_diff(cu_s17[0, -1].cpu(), cu_sp_s17[0, -1].cpu())
    cos_hf_dec = [
        _cos(cu_s15[0, -1].cpu(), ref_dec15),
        _cos(cu_s16[0, -1].cpu(), ref_dec16),
        _cos(cu_s17[0, -1].cpu(), ref_dec17),
    ]
    np_gates = budgets["numerical_parity_gates"]
    min_c = np_gates["fp16_moe_final_cosine_min"]
    native_ok = (
        audit_prefill["native_execution"]
        and audit_dec["native_execution"]
        and audit_prefill["total_forbidden_compute"] == 0
        and audit_dec["total_forbidden_compute"] == 0
        and audit_prefill["metadata_activation_ops"] == []
        and audit_dec["metadata_activation_ops"] == []
        and sync_clean
    )
    parity_ok = (
        cos_b0 >= np_gates["fp16_decoder_intermediate_cosine_min"]
        and cos_bmid >= np_gates["fp16_decoder_intermediate_cosine_min"]
        and cos_fn >= np_gates["fp16_decoder_intermediate_cosine_min"]
        and cos_final >= min_c
        and cos_cp >= np_gates["paged_decode_cross_page_cosine_min"]
        and cos_sp >= np_gates["paged_decode_cross_page_cosine_min"]
        and diff_sp <= np_gates["paged_decode_cross_page_max_abs_diff"]
        and min(cos_hf_dec) >= min_c
    )
    rec = {
        "id": "deepseek_moe_3b",
        "family": "moe",
        "checkpoint": repo,
        "dtype_or_quant": "float16 (from bf16 safetensors)",
        "stages_covered": f"embed + 1 dense + {graph.num_layers - 1}L MoE (64 experts top-6 + 2 shared) + cross_page_decode + lm_head",
        "native_scope_note": (
            "Built-in transformers DeepseekV2Config rejects kv_lora_rank=null when use_mla=false; "
            "reference constructed from transformers LlamaForCausalLM + DeepseekV2Moe with trust_remote_code=False."
        ),
        "native_dispatch_verdict": "PASS" if native_ok else "FAIL",
        "numerical_parity_verdict": "PASS" if parity_ok else "FAIL",
        "intermediate_parity": {
            "block_0_cos": cos_b0,
            "block_mid_cos": cos_bmid,
            "final_norm_cos": cos_fn,
        },
        "final_output_parity": {
            "cosine_vs_ref": cos_final,
            "max_abs_diff_vs_ref": _max_diff(cu_full[0, -1].cpu(), ref_logits),
            "top1_match_ref": int(torch.argmax(cu_full[0, -1].cpu()).item())
            == int(torch.argmax(ref_logits).item()),
        },
        "cross_page_decode": {
            "page_size": 16,
            "steps_crossed": [15, 16, 17],
            "cosine_vs_single_page": cos_sp,
            "max_abs_diff_vs_single_page": diff_sp,
            "cosine_vs_uncached": cos_cp,
            "max_abs_diff_vs_uncached": diff_cp,
            "cosine_vs_hf_cached_s15_s16_s17": cos_hf_dec,
            "cuda_sync_debug_error_clean": sync_clean,
        },
        "cuda_graph": {"claimed": False},
        "audit_prefill": audit_prefill,
        "audit_decode": audit_dec,
    }
    _write_trace("deepseek_moe_3b", rec)
    _free_gpu(weights, ex, kv_w, kv, kv_sp, ids, cu_full, cu_s15, cu_s16, cu_s17, cu_sp_s17)
    print(
        f"  -> deepseek_moe_3b: native={rec['native_dispatch_verdict']}, parity={rec['numerical_parity_verdict']}, cos_final={cos_final}, cos_sp={cos_sp} (diff_sp={diff_sp})"
    )
    return rec


def _qualify_qwen_moe_gptq(budgets: dict[str, Any]) -> dict[str, Any]:
    import gc
    from pathlib import Path

    from transformers.models.qwen2_moe import Qwen2MoeConfig, Qwen2MoeForCausalLM

    from cutile_forge.kernels.gemm_dequant import unpack_int4_weights_torch

    path = "/var/tmp/arrhat_models/hf_cache/hub/models--Qwen--Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4/snapshots/81b132adfae58e03b96ae1ed1f0d578d0cc4d09a"
    print(
        f"\n=== [qwen1_5_moe_a2_7b_gptq] Genuine transformers Qwen2MoeForCausalLM ref + CuTile GPTQ ({path}) ==="
    )
    ids_cpu = torch.randint(
        10, 30000, (1, 18), generator=torch.Generator("cpu").manual_seed(77), dtype=torch.long
    )

    graph, weights = extract_qwen2_moe_gptq_checkpoint(path, device="cuda", dtype=torch.float16)
    WeightMappingContract.validate(graph, weights)
    ex = UnifiedModelExecutor(graph)
    ids = ids_cpu.cuda()

    with torch.no_grad():
        inter_ref: dict[str, torch.Tensor] = {}
        pt_ref = ex.reference_forward(weights, input_ids=ids, intermediates=inter_ref)
        _ = ex.forward(weights, input_ids=ids)
        kv_w = PagedKVCache(
            graph.num_layers,
            graph.blocks[0].num_key_value_heads,
            graph.blocks[0].head_dim,
            page_size=16,
            device="cuda",
            dtype=torch.float16,
        )
        _ = ex.forward(weights, input_ids=ids[:, :15], kv_cache=kv_w, pos_offset=0)
        _ = ex.forward(weights, input_ids=ids[:, 15:16], kv_cache=kv_w, pos_offset=15)
        _ = ex.forward(weights, input_ids=ids[:, 16:17], kv_cache=kv_w, pos_offset=16)
        _ = ex.forward(weights, input_ids=ids[:, 17:18], kv_cache=kv_w, pos_offset=17)

        cu_full, aud_pref, inter_cu = ex.forward_with_audit(
            weights, capture_intermediates=True, input_ids=ids
        )
        kv = PagedKVCache(
            graph.num_layers,
            graph.blocks[0].num_key_value_heads,
            graph.blocks[0].head_dim,
            page_size=16,
            device="cuda",
            dtype=torch.float16,
        )
        _ = ex.forward(weights, input_ids=ids[:, :15], kv_cache=kv, pos_offset=0)
        _ = ex.forward(weights, input_ids=ids[:, 15:16], kv_cache=kv, pos_offset=15)
        _ = ex.forward(weights, input_ids=ids[:, 16:17], kv_cache=kv, pos_offset=16)
        cu_s17, aud_dec, _ = ex.forward_with_audit(
            weights, input_ids=ids[:, 17:18], kv_cache=kv, pos_offset=17
        )

        torch.cuda.set_sync_debug_mode("error")
        try:
            _ = ex.forward(weights, input_ids=ids[:, 17:18], kv_cache=kv, pos_offset=17)
            sync_clean = True
        finally:
            torch.cuda.set_sync_debug_mode("default")

    cu_full_cpu = cu_full[0, -1].detach().cpu()
    cu_s17_cpu = cu_s17[0, -1].detach().cpu()
    cu_b0_cpu = inter_cu["block_0"][0, -1].detach().cpu()
    pt_ref_cpu = pt_ref[0, -1].detach().cpu()
    del kv_w, kv, cu_full, cu_s17, pt_ref, inter_cu, inter_ref

    # Build genuine transformers.models.qwen2_moe.Qwen2MoeForCausalLM reference on CPU in bf16 from dequantized checkpoint
    raw_cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    q_cfg = Qwen2MoeConfig.from_dict(
        {k: v for k, v in raw_cfg.items() if k != "quantization_config"}
    )
    with torch.device("meta"):
        hf_m = Qwen2MoeForCausalLM(q_cfg)
    hf_sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": weights["embed_tokens"]
        .detach()
        .to(device="cpu", dtype=torch.bfloat16),
        "model.norm.weight": weights["norm_w"].detach().to(device="cpu", dtype=torch.bfloat16),
        "lm_head.weight": weights["lm_head"]
        .detach()
        .t()
        .to(device="cpu", dtype=torch.bfloat16)
        .contiguous(),
    }

    def _deq(ql: Any) -> torch.Tensor:
        return (
            unpack_int4_weights_torch(ql.qweight, ql.scales, ql.zeros, group_size=ql.group_size)
            .t()
            .to(device="cpu", dtype=torch.bfloat16)
            .contiguous()
        )

    n_exp = int(q_cfg.num_experts)
    for li, bw in enumerate(weights["blocks"]):
        lp = f"model.layers.{li}"
        hf_sd[f"{lp}.input_layernorm.weight"] = (
            bw["in_norm_w"].detach().to(device="cpu", dtype=torch.bfloat16)
        )
        hf_sd[f"{lp}.post_attention_layernorm.weight"] = (
            bw["post_norm_w"].detach().to(device="cpu", dtype=torch.bfloat16)
        )
        hf_sd[f"{lp}.self_attn.q_proj.weight"] = _deq(bw["wq"])
        hf_sd[f"{lp}.self_attn.q_proj.bias"] = (
            bw["bq"].detach().to(device="cpu", dtype=torch.bfloat16)
        )
        hf_sd[f"{lp}.self_attn.k_proj.weight"] = _deq(bw["wk"])
        hf_sd[f"{lp}.self_attn.k_proj.bias"] = (
            bw["bk"].detach().to(device="cpu", dtype=torch.bfloat16)
        )
        hf_sd[f"{lp}.self_attn.v_proj.weight"] = _deq(bw["wv"])
        hf_sd[f"{lp}.self_attn.v_proj.bias"] = (
            bw["bv"].detach().to(device="cpu", dtype=torch.bfloat16)
        )
        hf_sd[f"{lp}.self_attn.o_proj.weight"] = _deq(bw["wo"])
        hf_sd[f"{lp}.mlp.gate.weight"] = (
            bw["router"].detach().t().to(device="cpu", dtype=torch.bfloat16).contiguous()
        )
        hf_sd[f"{lp}.mlp.shared_expert_gate.weight"] = (
            bw["se_gate_w"].detach().t().to(device="cpu", dtype=torch.bfloat16).contiguous()
        )
        se = bw["shared_expert"]
        hf_sd[f"{lp}.mlp.shared_expert.gate_proj.weight"] = _deq(se["w_gate"])
        hf_sd[f"{lp}.mlp.shared_expert.up_proj.weight"] = _deq(se["w_up"])
        hf_sd[f"{lp}.mlp.shared_expert.down_proj.weight"] = _deq(se["w_down"])
        gs_e = int(bw["experts_group_size"])
        gu_list = []
        dn_list = []
        for e in range(n_exp):
            wg = (
                unpack_int4_weights_torch(
                    bw["experts_qw_gate"][e],
                    bw["experts_sc_gate"][e],
                    bw["experts_zr_gate"][e],
                    group_size=gs_e,
                )
                .t()
                .to(device="cpu", dtype=torch.bfloat16)
            )
            wu = (
                unpack_int4_weights_torch(
                    bw["experts_qw_up"][e],
                    bw["experts_sc_up"][e],
                    bw["experts_zr_up"][e],
                    group_size=gs_e,
                )
                .t()
                .to(device="cpu", dtype=torch.bfloat16)
            )
            wd = (
                unpack_int4_weights_torch(
                    bw["experts_qw_down"][e],
                    bw["experts_sc_down"][e],
                    bw["experts_zr_down"][e],
                    group_size=gs_e,
                )
                .t()
                .to(device="cpu", dtype=torch.bfloat16)
            )
            gu_list.append(torch.cat([wg, wu], dim=0))
            dn_list.append(wd)
        hf_sd[f"{lp}.mlp.experts.gate_up_proj"] = torch.stack(gu_list, dim=0).contiguous()
        hf_sd[f"{lp}.mlp.experts.down_proj"] = torch.stack(dn_list, dim=0).contiguous()

    _free_gpu(weights, ex, ids)
    hf_m.load_state_dict(hf_sd, strict=True, assign=True)
    del hf_sd
    from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeRotaryEmbedding

    hf_m.model.rotary_emb = Qwen2MoeRotaryEmbedding(config=q_cfg)
    hf_m.eval()
    with torch.no_grad():
        ho = hf_m(ids_cpu, output_hidden_states=True, use_cache=False)
        hf_logits_cpu = ho.logits[0, -1].detach().cpu()
        hf_b0_cpu = ho.hidden_states[1][0, -1].detach().cpu()
    del ho, hf_m
    gc.collect()

    cos_b0 = _cos(cu_b0_cpu, hf_b0_cpu)
    cos_final = _cos(cu_full_cpu, hf_logits_cpu)
    cos_pt = _cos(cu_full_cpu, pt_ref_cpu)
    cos_cp = _cos(cu_s17_cpu, cu_full_cpu)
    diff_cp = _max_diff(cu_s17_cpu, cu_full_cpu)
    min_c = budgets["numerical_parity_gates"]["int4_gptq_final_cosine_min"]
    native_ok = (
        aud_pref["native_execution"]
        and aud_dec["native_execution"]
        and aud_pref["total_forbidden_compute"] == 0
        and aud_dec["total_forbidden_compute"] == 0
        and sync_clean
    )
    parity_ok = (
        cos_final >= min_c
        and cos_pt >= min_c
        and cos_cp >= budgets["numerical_parity_gates"]["paged_decode_cross_page_cosine_min"]
    )
    rec = {
        "id": "qwen1_5_moe_a2_7b_gptq",
        "family": "moe",
        "checkpoint": "Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4",
        "dtype_or_quant": "gptq_int4",
        "stages_covered": "embed + 24L (60 experts top-4 + shared_expert_gate) + cross_page_decode + lm_head",
        "native_dispatch_verdict": "PASS" if native_ok else "FAIL",
        "numerical_parity_verdict": "PASS" if parity_ok else "FAIL",
        "intermediate_parity": {"block_0_cos": cos_b0},
        "final_output_parity": {
            "cosine_vs_ref": cos_final,
            "cosine_vs_dequant_pt": cos_pt,
            "ref_source": "transformers_Qwen2MoeForCausalLM_cpu_bf16",
        },
        "cross_page_decode": {
            "page_size": 16,
            "steps_crossed": [15, 16, 17],
            "cosine_vs_uncached": cos_cp,
            "max_abs_diff": diff_cp,
            "cuda_sync_debug_error_clean": sync_clean,
        },
        "cuda_graph": {"claimed": False},
        "audit_prefill": aud_pref,
        "audit_decode": aud_dec,
    }
    _write_trace("qwen1_5_moe_a2_7b_gptq", rec)
    print(
        f"  -> qwen1_5_moe_a2_7b_gptq: native={rec['native_dispatch_verdict']}, parity={rec['numerical_parity_verdict']}, cos_final={cos_final}, cos_pt={cos_pt}, cos_cp={cos_cp}"
    )
    return rec


def _qualify_vision(budgets: dict[str, Any]) -> list[dict[str, Any]]:
    from transformers import (
        CLIPVisionModelWithProjection,
        SiglipVisionModel,
        ViTForImageClassification,
    )

    recs: list[dict[str, Any]] = []
    np_g = budgets["numerical_parity_gates"]
    torch.manual_seed(17)

    # 1. ViT
    m_vit = (
        ViTForImageClassification.from_pretrained(
            "google/vit-base-patch16-224", torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    pix = (torch.randn((1, 3, 224, 224), device="cuda", dtype=torch.float16) * 0.5).contiguous()
    with torch.no_grad():
        ho = m_vit(pix, output_hidden_states=True)
        ref_hid = ho.hidden_states[-1].detach().cpu()
        ref_log = ho.logits.detach().cpu()
    g_v, w_v = extract_hf_vit_weights(m_vit, device="cuda", dtype=torch.float16)
    _free_gpu(m_vit, ho)
    ex_v = UnifiedModelExecutor(g_v)
    with torch.no_grad():
        _ = ex_v.forward(w_v, pixel_values=pix)
        cu_v, aud_v, inter_v = ex_v.forward_with_audit(
            w_v, capture_intermediates=True, pixel_values=pix
        )
    cos_v = _cos(cu_v.cpu(), ref_log)
    cos_vh = _cos(inter_v["last_block"].cpu(), ref_hid)
    recs.append(
        {
            "id": "vit_base_patch16_224",
            "family": "vision",
            "checkpoint": "google/vit-base-patch16-224",
            "dtype_or_quant": "float16",
            "stages_covered": "patch_embed + 12L encoder + LN + 1000-class classifier",
            "native_dispatch_verdict": (
                "PASS"
                if (aud_v["native_execution"] and aud_v["total_forbidden_compute"] == 0)
                else "FAIL"
            ),
            "numerical_parity_verdict": (
                "PASS"
                if (
                    cos_v >= np_g["vision_final_cosine_min"]
                    and cos_vh >= np_g["vision_intermediate_cosine_min"]
                )
                else "FAIL"
            ),
            "intermediate_parity": {"last_block_cos": cos_vh},
            "final_output_parity": {
                "cosine_vs_ref": cos_v,
                "max_abs_diff_vs_ref": _max_diff(cu_v.cpu(), ref_log),
                "top1_match_ref": int(cu_v.argmax(-1).item()) == int(ref_log.argmax(-1).item()),
            },
            "audit_forward": aud_v,
        }
    )
    _write_trace("vit_base_patch16_224", recs[-1])
    _free_gpu(w_v, ex_v, cu_v)

    # 2. SigLIP (with MAP pooling head!)
    m_sig = (
        SiglipVisionModel.from_pretrained(
            "google/siglip-base-patch16-224", torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    with torch.no_grad():
        ho = m_sig(pix)
        ref_enc = ho.last_hidden_state.detach().cpu()
        ref_pool = ho.pooler_output.detach().cpu()
    g_s, w_s = extract_hf_siglip_vision_weights(
        m_sig, device="cuda", dtype=torch.float16, include_pooler=True
    )
    _free_gpu(m_sig, ho)
    ex_s = UnifiedModelExecutor(g_s)
    with torch.no_grad():
        _ = ex_s.forward(w_s, pixel_values=pix)
        cu_s, aud_s, inter_s = ex_s.forward_with_audit(
            w_s, capture_intermediates=True, pixel_values=pix
        )
    cos_se = _cos(inter_s["encoder_last_hidden"].cpu(), ref_enc)
    cos_sp = _cos(cu_s.cpu(), ref_pool)
    recs.append(
        {
            "id": "siglip_base_patch16_224",
            "family": "vision",
            "checkpoint": "google/siglip-base-patch16-224",
            "dtype_or_quant": "float16",
            "stages_covered": "patch_embed + 12L encoder + post_LN + MAP attention pooling head",
            "native_dispatch_verdict": (
                "PASS"
                if (aud_s["native_execution"] and aud_s["total_forbidden_compute"] == 0)
                else "FAIL"
            ),
            "numerical_parity_verdict": (
                "PASS"
                if (
                    cos_se >= np_g["vision_intermediate_cosine_min"]
                    and cos_sp >= np_g["vision_final_cosine_min"]
                )
                else "FAIL"
            ),
            "intermediate_parity": {"encoder_last_hidden_cos": cos_se},
            "final_output_parity": {
                "cosine_vs_ref": cos_sp,
                "max_abs_diff_vs_ref": _max_diff(cu_s.cpu(), ref_pool),
            },
            "audit_forward": aud_s,
        }
    )
    _write_trace("siglip_base_patch16_224", recs[-1])
    _free_gpu(w_s, ex_s, cu_s)

    # 3. CLIP Vision + visual_projection
    m_clip = (
        CLIPVisionModelWithProjection.from_pretrained(
            "openai/clip-vit-base-patch32", torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    with torch.no_grad():
        ho = m_clip(pix)
        ref_cpool = ho.image_embeds.detach().cpu()
    g_c, w_c = extract_hf_clip_vision_weights(
        m_clip, device="cuda", dtype=torch.float16, include_projection=True
    )
    _free_gpu(m_clip, ho)
    ex_c = UnifiedModelExecutor(g_c)
    with torch.no_grad():
        _ = ex_c.forward(w_c, pixel_values=pix)
        cu_c, aud_c, inter_c = ex_c.forward_with_audit(
            w_c, capture_intermediates=True, pixel_values=pix
        )
    cos_cp = _cos(cu_c.cpu(), ref_cpool)
    recs.append(
        {
            "id": "clip_vit_base_patch32",
            "family": "vision",
            "checkpoint": "openai/clip-vit-base-patch32",
            "dtype_or_quant": "float16",
            "stages_covered": "patch_embed + pre_LN + 12L QuickGELU + post_LN CLS + 512d visual_projection",
            "native_dispatch_verdict": (
                "PASS"
                if (aud_c["native_execution"] and aud_c["total_forbidden_compute"] == 0)
                else "FAIL"
            ),
            "numerical_parity_verdict": (
                "PASS" if cos_cp >= np_g["vision_final_cosine_min"] else "FAIL"
            ),
            "intermediate_parity": {},
            "final_output_parity": {
                "cosine_vs_ref": cos_cp,
                "max_abs_diff_vs_ref": _max_diff(cu_c.cpu(), ref_cpool),
            },
            "audit_forward": aud_c,
        }
    )
    _write_trace("clip_vit_base_patch32", recs[-1])
    _free_gpu(w_c, ex_c, cu_c, pix)
    return recs


def _qualify_audio(budgets: dict[str, Any]) -> list[dict[str, Any]]:
    from transformers import Speech2TextForConditionalGeneration, WhisperForConditionalGeneration

    recs: list[dict[str, Any]] = []
    np_g = budgets["numerical_parity_gates"]
    torch.manual_seed(29)

    for model_id, repo, cls, loader, feat_shape in [
        (
            "whisper_tiny_seq2seq",
            "openai/whisper-tiny",
            WhisperForConditionalGeneration,
            extract_hf_whisper_seq2seq_weights,
            (1, 80, 3000),
        ),
        (
            "speech2text_small_seq2seq",
            "facebook/s2t-small-librispeech-asr",
            Speech2TextForConditionalGeneration,
            extract_hf_speech2text_weights,
            (1, 128, 80),
        ),
    ]:
        print(f"\n=== [{model_id}] Qualifying full encoder-decoder audio ({repo}) ===")
        hf_m = (
            cls.from_pretrained(repo, torch_dtype=torch.float16, local_files_only=True)
            .cuda()
            .eval()
        )
        feat = (torch.randn(feat_shape, device="cuda", dtype=torch.float16) * 0.2).contiguous()
        start_id = int(hf_m.config.decoder_start_token_id)
        dec_start = torch.tensor([[start_id]], device="cuda", dtype=torch.long)
        with torch.no_grad():
            enc_out_obj = hf_m.get_encoder()(feat)
            enc_ref = enc_out_obj.last_hidden_state.detach().cpu()
            dec_step0 = hf_m(
                encoder_outputs=enc_out_obj, decoder_input_ids=dec_start, use_cache=True
            )
            dec_ref = dec_step0.logits.detach().cpu()
            # Unconstrained cached greedy autoregressive decoding from HF model (without Whisper forced_decoder_ids/suppress_tokens overrides)
            past_hf = dec_step0.past_key_values
            next_hf = torch.argmax(dec_step0.logits[:, -1, :], dim=-1, keepdim=True)
            gen_ref = [int(start_id), int(next_hf[0, 0].item())]
            for _ in range(17):
                d_step = hf_m(
                    encoder_outputs=enc_out_obj,
                    decoder_input_ids=next_hf,
                    past_key_values=past_hf,
                    use_cache=True,
                )
                past_hf = d_step.past_key_values
                next_hf = torch.argmax(d_step.logits[:, -1, :], dim=-1, keepdim=True)
                gen_ref.append(int(next_hf[0, 0].item()))

        graph, w = loader(hf_m, device="cuda", dtype=torch.float16)
        _free_gpu(hf_m)
        ex = AudioSeq2SeqExecutor(graph)
        with torch.no_grad():
            _ = ex.generate(w, feat, dec_start, max_new_tokens=18, page_size=16, use_cutile=True)
            with DispatchAuditSession(model_id, enforce=True) as sess:
                gen_cu, enc_cu, dec_cu = ex.generate(
                    w, feat, dec_start, max_new_tokens=18, page_size=16, use_cutile=True
                )

        cos_e = _cos(enc_cu.cpu(), enc_ref)
        cos_d = _cos(dec_cu.cpu(), dec_ref)
        n_cmp = min(len(gen_ref), len(gen_cu))
        match_n = sum(int(a == b) for a, b in zip(gen_ref[:n_cmp], gen_cu[:n_cmp], strict=True))
        ratio = match_n / max(1, n_cmp)
        native_ok = (
            sess.metadata.native_execution
            and sess.metadata.total_forbidden_compute == 0
            and sess.metadata.total_cutile_launches > 0
        )
        parity_ok = (
            cos_e >= np_g["audio_encoder_cosine_min"]
            and cos_d >= np_g["audio_decoder_logits_cosine_min"]
            and ratio >= np_g["audio_greedy_token_match_min_ratio"]
        )
        rec = {
            "id": model_id,
            "family": "audio_seq2seq",
            "checkpoint": repo,
            "dtype_or_quant": "float16",
            "stages_covered": f"conv_stem + {len(graph.encoder_layers)}L enc + {len(graph.decoder_layers)}L causal/cross_attn dec + 18-step greedy gen",
            "native_dispatch_verdict": "PASS" if native_ok else "FAIL",
            "numerical_parity_verdict": "PASS" if parity_ok else "FAIL",
            "intermediate_parity": {
                "encoder_hidden_cos": cos_e,
                "decoder_prefill_logits_cos": cos_d,
            },
            "final_output_parity": {
                "greedy_token_match": f"{match_n}/{n_cmp}",
                "match_ratio": round(ratio, 4),
            },
            "audit_generate": sess.metadata.to_dict(),
        }
        _write_trace(model_id, rec)
        _free_gpu(w, ex, feat, enc_cu, dec_cu)
        recs.append(rec)
        print(
            f"  -> {model_id}: native={rec['native_dispatch_verdict']}, parity={rec['numerical_parity_verdict']}, cos_e={cos_e}, cos_d={cos_d}, tok={match_n}/{n_cmp}"
        )
    return recs


def _qualify_multimodal(budgets: dict[str, Any]) -> list[dict[str, Any]]:
    from transformers import Idefics3ForConditionalGeneration, LlavaForConditionalGeneration

    recs: list[dict[str, Any]] = []
    np_g = budgets["numerical_parity_gates"]
    torch.manual_seed(41)

    # 1. SmolVLM-256M (Idefics3)
    repo_s = "HuggingFaceTB/SmolVLM-256M-Instruct"
    print(f"\n=== [smolvlm_256m] Qualifying SmolVLM ({repo_s}) ===")
    m_s = (
        Idefics3ForConditionalGeneration.from_pretrained(
            repo_s, torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    pix_s = (torch.randn((1, 3, 512, 512), device="cuda", dtype=torch.float16) * 0.5).contiguous()
    img_tok = int(m_s.config.image_token_id)
    ids_s = torch.tensor(
        [[1, 2] + [img_tok] * 64 + [100, 200, 300]], device="cuda", dtype=torch.long
    )
    with torch.no_grad():
        ho = m_s(input_ids=ids_s, pixel_values=pix_s.unsqueeze(1), use_cache=True)
        ref_pref_s = ho.logits[0, -1].detach().cpu()
        past_s = ho.past_key_values
        dec_tok_s = torch.tensor([[123]], device="cuda", dtype=torch.long)
        ho_d = m_s(input_ids=dec_tok_s, past_key_values=past_s, use_cache=True)
        ref_dec_s = ho_d.logits[0, -1].detach().cpu()
    g_s, w_s = extract_hf_idefics3_weights(m_s, device="cuda", dtype=torch.float16)
    _free_gpu(m_s, ho, ho_d, past_s)

    ex_s = UnifiedModelExecutor(g_s)
    with torch.no_grad():
        _ = ex_s.forward(w_s, input_ids=ids_s, pixel_values=pix_s)
        kv_s = PagedKVCache(
            g_s.num_layers,
            g_s.blocks[0].num_key_value_heads,
            g_s.blocks[0].head_dim,
            page_size=16,
            device="cuda",
            dtype=torch.float16,
        )
        cu_p_s, aud_p_s, inter_s = ex_s.forward_with_audit(
            w_s,
            capture_intermediates=True,
            input_ids=ids_s,
            pixel_values=pix_s,
            kv_cache=kv_s,
            pos_offset=0,
        )
        pos_after = kv_s.seq_lens_valid(0)
        cu_d_s, aud_d_s, _ = ex_s.forward_with_audit(
            w_s, input_ids=dec_tok_s, pixel_values=None, kv_cache=kv_s, pos_offset=pos_after
        )
        # Conditioning sensitivity check: zeroed image gives distinct logits
        cu_zero_s = ex_s.forward(w_s, input_ids=ids_s, pixel_values=torch.zeros_like(pix_s))
        cond_diff_s = _max_diff(cu_p_s[0, -1].cpu(), cu_zero_s[0, -1].cpu())

    cos_ps = _cos(cu_p_s[0, -1].cpu(), ref_pref_s)
    cos_ds = _cos(cu_d_s[0, -1].cpu(), ref_dec_s)
    dec_k_s = ",".join(aud_d_s["cutile_kernel_launches"].keys()).lower()
    pref_k_s = ",".join(aud_p_s["cutile_kernel_launches"].keys()).lower()
    no_vis_on_dec_s = (
        ("layernorm_kernel" in pref_k_s)
        and ("layernorm_kernel" not in dec_k_s)
        and ("gelu" not in dec_k_s)
        and ("gemm_fp16_bias_kernel" not in dec_k_s)
        and ("conv2d" not in dec_k_s)
    )
    recs.append(
        {
            "id": "smolvlm_256m",
            "family": "multimodal",
            "checkpoint": repo_s,
            "dtype_or_quant": "float16",
            "stages_covered": "SigLIP 12L + pixel_shuffle(4) linear + 64 <image> scatter + 30L Llama-3 cached text decode",
            "native_dispatch_verdict": (
                "PASS"
                if (
                    aud_p_s["native_execution"]
                    and aud_d_s["native_execution"]
                    and aud_p_s["total_forbidden_compute"] == 0
                    and aud_d_s["total_forbidden_compute"] == 0
                    and no_vis_on_dec_s
                )
                else "FAIL"
            ),
            "numerical_parity_verdict": (
                "PASS"
                if (
                    cos_ps >= np_g["multimodal_prefill_cosine_min"]
                    and cos_ds >= np_g["multimodal_cached_decode_cosine_min"]
                    and cond_diff_s > 0.1
                )
                else "FAIL"
            ),
            "intermediate_parity": {
                "vision_projected_shape": list(inter_s["vision_projected"].shape)
            },
            "final_output_parity": {
                "prefill_cos": cos_ps,
                "cached_decode_cos": cos_ds,
                "image_conditioning_delta": cond_diff_s,
                "vision_skipped_on_decode": no_vis_on_dec_s,
            },
            "audit_prefill": aud_p_s,
            "audit_decode": aud_d_s,
        }
    )
    _write_trace("smolvlm_256m", recs[-1])
    _free_gpu(w_s, ex_s, kv_s, pix_s, cu_p_s, cu_d_s, cu_zero_s)

    # 2. LLaVA-1.5-7B
    repo_l = "llava-hf/llava-1.5-7b-hf"
    print(f"\n=== [llava_1_5_7b] Sequential HF ref ({repo_l}) ===")
    m_l = (
        LlavaForConditionalGeneration.from_pretrained(
            repo_l, torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    pix_l = (torch.randn((1, 3, 336, 336), device="cuda", dtype=torch.float16) * 0.5).contiguous()
    img_tok_l = int(m_l.config.image_token_index)
    ids_l = torch.tensor(
        [[1] + [img_tok_l] * 576 + [500, 600, 700]], device="cuda", dtype=torch.long
    )
    with torch.no_grad():
        ho = m_l(input_ids=ids_l, pixel_values=pix_l, use_cache=True)
        ref_pref_l = ho.logits[0, -1].detach().cpu()
        past_l = ho.past_key_values
        dec_tok_l = torch.tensor([[321]], device="cuda", dtype=torch.long)
        ho_d = m_l(input_ids=dec_tok_l, past_key_values=past_l, use_cache=True)
        ref_dec_l = ho_d.logits[0, -1].detach().cpu()
    g_l, w_l = extract_hf_llava_weights(m_l, device="cpu", dtype=torch.float16)
    _free_gpu(m_l, ho, ho_d, past_l)

    def _to_cuda_l(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            if obj.dtype == torch.float32:
                return obj.to(device="cuda", dtype=torch.float16)
            return obj.cuda()
        if isinstance(obj, list):
            return [_to_cuda_l(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _to_cuda_l(v) for k, v in obj.items()}
        return obj

    w_l = _to_cuda_l(w_l)
    ex_l = UnifiedModelExecutor(g_l)
    with torch.no_grad():
        _ = ex_l.forward(w_l, input_ids=ids_l, pixel_values=pix_l)
        kv_l = PagedKVCache(
            g_l.num_layers,
            g_l.blocks[0].num_key_value_heads,
            g_l.blocks[0].head_dim,
            page_size=16,
            device="cuda",
            dtype=torch.float16,
        )
        cu_p_l, aud_p_l, inter_l = ex_l.forward_with_audit(
            w_l,
            capture_intermediates=True,
            input_ids=ids_l,
            pixel_values=pix_l,
            kv_cache=kv_l,
            pos_offset=0,
        )
        pos_l = kv_l.seq_lens_valid(0)
        cu_d_l, aud_d_l, _ = ex_l.forward_with_audit(
            w_l, input_ids=dec_tok_l, pixel_values=None, kv_cache=kv_l, pos_offset=pos_l
        )
        cu_zero_l = ex_l.forward(w_l, input_ids=ids_l, pixel_values=torch.zeros_like(pix_l))
        cond_diff_l = _max_diff(cu_p_l[0, -1].cpu(), cu_zero_l[0, -1].cpu())

    cos_pl = _cos(cu_p_l[0, -1].cpu(), ref_pref_l)
    cos_dl = _cos(cu_d_l[0, -1].cpu(), ref_dec_l)
    dec_k_l = ",".join(aud_d_l["cutile_kernel_launches"].keys()).lower()
    pref_k_l = ",".join(aud_p_l["cutile_kernel_launches"].keys()).lower()
    no_vis_on_dec_l = (
        ("layernorm_kernel" in pref_k_l)
        and ("layernorm_kernel" not in dec_k_l)
        and ("gelu" not in dec_k_l)
        and ("gemm_fp16_bias_kernel" not in dec_k_l)
        and ("conv2d" not in dec_k_l)
    )
    recs.append(
        {
            "id": "llava_1_5_7b",
            "family": "multimodal",
            "checkpoint": repo_l,
            "dtype_or_quant": "float16",
            "stages_covered": "CLIP ViT-L/14 + 2L GELU MLP + 576 <image> scatter + 32L Llama-2 cached decode",
            "native_dispatch_verdict": (
                "PASS"
                if (
                    aud_p_l["native_execution"]
                    and aud_d_l["native_execution"]
                    and aud_p_l["total_forbidden_compute"] == 0
                    and aud_d_l["total_forbidden_compute"] == 0
                    and no_vis_on_dec_l
                )
                else "FAIL"
            ),
            "numerical_parity_verdict": (
                "PASS"
                if (
                    cos_pl >= np_g["multimodal_prefill_cosine_min"]
                    and cos_dl >= np_g["multimodal_cached_decode_cosine_min"]
                    and cond_diff_l > 0.1
                )
                else "FAIL"
            ),
            "intermediate_parity": {
                "vision_projected_shape": list(inter_l["vision_projected"].shape)
            },
            "final_output_parity": {
                "prefill_cos": cos_pl,
                "cached_decode_cos": cos_dl,
                "image_conditioning_delta": cond_diff_l,
                "vision_skipped_on_decode": no_vis_on_dec_l,
            },
            "audit_prefill": aud_p_l,
            "audit_decode": aud_d_l,
        }
    )
    _write_trace("llava_1_5_7b", recs[-1])
    _free_gpu(w_l, ex_l, kv_l, pix_l, cu_p_l, cu_d_l, cu_zero_l)
    return recs


def _qualify_diffusion(budgets: dict[str, Any]) -> list[dict[str, Any]]:
    from diffusers import DDIMScheduler, DiTTransformer2DModel, PixArtTransformer2DModel

    recs: list[dict[str, Any]] = []
    np_g = budgets["numerical_parity_gates"]
    torch.manual_seed(55)

    # 1. DiT-XL-2-256
    repo_d = "facebook/DiT-XL-2-256"
    print(f"\n=== [dit_xl_2_256] Qualifying DiT ({repo_d}) ===")
    m_d = (
        DiTTransformer2DModel.from_pretrained(
            repo_d, subfolder="transformer", torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    sched_d = DDIMScheduler(
        num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", clip_sample=False
    )
    sched_d.set_timesteps(10)
    lat0 = torch.randn((1, 4, 32, 32), device="cuda", dtype=torch.float16)
    cls_cond = torch.tensor([207], device="cuda", dtype=torch.long)
    cls_null = torch.tensor([1000], device="cuda", dtype=torch.long)
    t_one = torch.tensor([500], device="cuda", dtype=torch.long)

    with torch.no_grad():
        ref_one = m_d(lat0, t_one, cls_cond).sample.detach().cpu()
        # 10-step DDIM CFG trajectory
        lat_ref = lat0.clone()
        for t_s in sched_d.timesteps:
            tb = torch.tensor([int(t_s)], device="cuda", dtype=torch.long)
            n_c = m_d(lat_ref, tb, cls_cond).sample[:, :4]
            n_u = m_d(lat_ref, tb, cls_null).sample[:, :4]
            noise = n_u + 4.0 * (n_c - n_u)
            lat_ref = sched_d.step(noise.float(), t_s, lat_ref.float()).prev_sample.half()
        lat_ref_cpu = lat_ref.detach().cpu()

    g_d, w_d = extract_diffusers_dit_weights(m_d, device="cuda", dtype=torch.float16)
    _free_gpu(m_d)
    ex_d = UnifiedModelExecutor(g_d)
    with torch.no_grad():
        _ = ex_d.forward(w_d, pixel_values=lat0, timesteps=t_one, class_labels=cls_cond)
        cu_one, aud_d, _ = ex_d.forward_with_audit(
            w_d, pixel_values=lat0, timesteps=t_one, class_labels=cls_cond
        )
        sched_d.set_timesteps(10)
        lat_cu = lat0.clone()
        for t_s in sched_d.timesteps:
            tb = torch.tensor([int(t_s)], device="cuda", dtype=torch.long)
            n_c = ex_d.forward(w_d, pixel_values=lat_cu, timesteps=tb, class_labels=cls_cond)[:, :4]
            n_u = ex_d.forward(w_d, pixel_values=lat_cu, timesteps=tb, class_labels=cls_null)[:, :4]
            noise = n_u + 4.0 * (n_c - n_u)
            lat_cu = sched_d.step(noise.float(), t_s, lat_cu.float()).prev_sample.half()
        lat_cu_cpu = lat_cu.detach().cpu()

    cos_1 = _cos(cu_one.cpu(), ref_one)
    cos_10 = _cos(lat_cu_cpu, lat_ref_cpu)
    recs.append(
        {
            "id": "dit_xl_2_256",
            "family": "diffusion",
            "checkpoint": repo_d,
            "dtype_or_quant": "float16",
            "stages_covered": "native denoiser (patch + t/class AdaLN-Zero + 28L + unpatchify) + 10-step host DDIM CFG loop",
            "native_scope_note": "Denoiser transformer runs 100% natively in CuTile; CFG blend & DDIMScheduler step run in host/PyTorch; VAE excluded.",
            "native_dispatch_verdict": (
                "PASS"
                if (aud_d["native_execution"] and aud_d["total_forbidden_compute"] == 0)
                else "FAIL"
            ),
            "numerical_parity_verdict": (
                "PASS"
                if (
                    cos_1 >= np_g["diffusion_single_step_cosine_min"]
                    and cos_10 >= np_g["diffusion_multistep_denoised_cosine_min"]
                )
                else "FAIL"
            ),
            "intermediate_parity": {
                "single_step_cos": cos_1,
                "single_step_max_abs_diff": _max_diff(cu_one.cpu(), ref_one),
            },
            "final_output_parity": {
                "ddim_10step_denoised_cos": cos_10,
                "ddim_10step_max_abs_diff": _max_diff(lat_cu_cpu, lat_ref_cpu),
            },
            "audit_denoiser_step": aud_d,
        }
    )
    _write_trace("dit_xl_2_256", recs[-1])
    _free_gpu(w_d, ex_d, cu_one, lat_cu, lat_ref)

    # 2. PixArt-Sigma-XL-2-256x256
    repo_p = "PixArt-alpha/PixArt-Sigma-XL-2-256x256"
    print(f"\n=== [pixart_sigma_xl_2_256] Qualifying PixArt-Sigma ({repo_p}) ===")
    m_p = (
        PixArtTransformer2DModel.from_pretrained(
            repo_p, subfolder="transformer", torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    sched_p = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear", clip_sample=False)
    sched_p.set_timesteps(10)
    cap_cond = (torch.randn((1, 16, 4096), device="cuda", dtype=torch.float16) * 0.1).contiguous()
    cap_null = torch.zeros_like(cap_cond)
    added_kw = {"resolution": None, "aspect_ratio": None}

    with torch.no_grad():
        ref_p1 = (
            m_p(lat0, encoder_hidden_states=cap_cond, timestep=t_one, added_cond_kwargs=added_kw)
            .sample.detach()
            .cpu()
        )
        lat_p_ref = lat0.clone()
        for t_s in sched_p.timesteps:
            tb = torch.tensor([int(t_s)], device="cuda", dtype=torch.long)
            n_c = m_p(
                lat_p_ref, encoder_hidden_states=cap_cond, timestep=tb, added_cond_kwargs=added_kw
            ).sample[:, :4]
            n_u = m_p(
                lat_p_ref, encoder_hidden_states=cap_null, timestep=tb, added_cond_kwargs=added_kw
            ).sample[:, :4]
            noise = n_u + 4.5 * (n_c - n_u)
            lat_p_ref = sched_p.step(noise.float(), t_s, lat_p_ref.float()).prev_sample.half()
        lat_p_ref_cpu = lat_p_ref.detach().cpu()

    g_p, w_p = extract_diffusers_pixart_weights(m_p, device="cuda", dtype=torch.float16)
    _free_gpu(m_p)
    ex_p = UnifiedModelExecutor(g_p)
    with torch.no_grad():
        _ = ex_p.forward(w_p, pixel_values=lat0, timesteps=t_one, encoder_hidden_states=cap_cond)
        cu_p1, aud_p, _ = ex_p.forward_with_audit(
            w_p, pixel_values=lat0, timesteps=t_one, encoder_hidden_states=cap_cond
        )
        sched_p.set_timesteps(10)
        lat_p_cu = lat0.clone()
        for t_s in sched_p.timesteps:
            tb = torch.tensor([int(t_s)], device="cuda", dtype=torch.long)
            n_c = ex_p.forward(
                w_p, pixel_values=lat_p_cu, timesteps=tb, encoder_hidden_states=cap_cond
            )[:, :4]
            n_u = ex_p.forward(
                w_p, pixel_values=lat_p_cu, timesteps=tb, encoder_hidden_states=cap_null
            )[:, :4]
            noise = n_u + 4.5 * (n_c - n_u)
            lat_p_cu = sched_p.step(noise.float(), t_s, lat_p_cu.float()).prev_sample.half()
        lat_p_cu_cpu = lat_p_cu.detach().cpu()

    cos_p1 = _cos(cu_p1.cpu(), ref_p1)
    cos_p10 = _cos(lat_p_cu_cpu, lat_p_ref_cpu)
    recs.append(
        {
            "id": "pixart_sigma_xl_2_256",
            "family": "diffusion",
            "checkpoint": repo_p,
            "dtype_or_quant": "float16",
            "stages_covered": "native denoiser (patch + AdaLN-Single + cap_proj + 28L self/cross-attn + unpatchify) + 10-step host DDIM CFG",
            "native_scope_note": "PixArt denoiser runs 100% natively in CuTile; CFG blend & DDIMScheduler step run in host/PyTorch; T5/VAE excluded.",
            "native_dispatch_verdict": (
                "PASS"
                if (aud_p["native_execution"] and aud_p["total_forbidden_compute"] == 0)
                else "FAIL"
            ),
            "numerical_parity_verdict": (
                "PASS"
                if (
                    cos_p1 >= np_g["diffusion_single_step_cosine_min"]
                    and cos_p10 >= np_g["diffusion_multistep_denoised_cosine_min"]
                )
                else "FAIL"
            ),
            "intermediate_parity": {
                "single_step_cos": cos_p1,
                "single_step_max_abs_diff": _max_diff(cu_p1.cpu(), ref_p1),
            },
            "final_output_parity": {
                "ddim_10step_denoised_cos": cos_p10,
                "ddim_10step_max_abs_diff": _max_diff(lat_p_cu_cpu, lat_p_ref_cpu),
            },
            "audit_denoiser_step": aud_p,
        }
    )
    _write_trace("pixart_sigma_xl_2_256", recs[-1])
    _free_gpu(w_p, ex_p, cu_p1, lat0, lat_p_cu, lat_p_ref, cap_cond, cap_null)
    return recs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated model IDs or family names, or 'all'",
    )
    args = parser.parse_args()
    budgets = json.loads(BUDGETS_PATH.read_text())
    wanted = {x.strip() for x in args.only.split(",")}

    def _want(mid: str, fam: str) -> bool:
        return "all" in wanted or mid in wanted or fam in wanted

    results: list[dict[str, Any]] = []
    if _want("llama_3_2_1b", "decoder_only"):
        results.append(
            _qualify_hf_causal_lm(
                "llama_3_2_1b",
                "unsloth/Llama-3.2-1B-Instruct",
                test_cuda_graph=True,
                budgets=budgets,
            )
        )
    if _want("mistral_7b_gptq", "decoder_only"):
        results.append(_qualify_mistral_and_mixtral("mistral_7b_gptq", budgets))
    if _want("qwen2_5_0_5b", "decoder_only"):
        results.append(
            _qualify_hf_causal_lm(
                "qwen2_5_0_5b", "Qwen/Qwen2.5-0.5B", test_cuda_graph=True, budgets=budgets
            )
        )
    if _want("gemma_2b_it", "decoder_only"):
        results.append(
            _qualify_hf_causal_lm(
                "gemma_2b_it", "unsloth/gemma-2b-it", test_cuda_graph=True, budgets=budgets
            )
        )
    if _want("phi3_mini_4k", "decoder_only"):
        results.append(
            _qualify_hf_causal_lm(
                "phi3_mini_4k",
                "microsoft/Phi-3-mini-4k-instruct",
                test_cuda_graph=True,
                budgets=budgets,
            )
        )
    if _want("phi_1_5", "decoder_only"):
        results.append(
            _qualify_hf_causal_lm(
                "phi_1_5", "microsoft/phi-1_5", test_cuda_graph=False, budgets=budgets
            )
        )
    if _want("mixtral_8x7b_gptq", "moe"):
        results.append(_qualify_mistral_and_mixtral("mixtral_8x7b_gptq", budgets))
    if _want("deepseek_moe_3b", "moe"):
        results.append(_qualify_deepseek_moe(budgets))
    if _want("qwen1_5_moe_a2_7b_gptq", "moe"):
        results.append(_qualify_qwen_moe_gptq(budgets))
    if (
        _want("vit_base_patch16_224", "vision")
        or _want("siglip_base_patch16_224", "vision")
        or _want("clip_vit_base_patch32", "vision")
    ):
        results.extend(_qualify_vision(budgets))
    if _want("whisper_tiny_seq2seq", "audio_seq2seq") or _want(
        "speech2text_small_seq2seq", "audio_seq2seq"
    ):
        results.extend(_qualify_audio(budgets))
    if _want("smolvlm_256m", "multimodal") or _want("llava_1_5_7b", "multimodal"):
        results.extend(_qualify_multimodal(budgets))
    if _want("dit_xl_2_256", "diffusion") or _want("pixart_sigma_xl_2_256", "diffusion"):
        results.extend(_qualify_diffusion(budgets))

    # Reassemble complete matrix from dispatch_traces/*.json
    all_traces = [json.loads(p.read_text()) for p in sorted(TRACE_DIR.glob("*.json"))]
    (ARTIFACT_DIR / "coverage_matrix.json").write_text(
        json.dumps({"models": all_traces}, indent=2) + "\n"
    )

    lines = [
        "# Phase 26 Universal Native Model Coverage Matrix (`v4.2.0-candidate`)",
        "",
        "| ID | Family | Checkpoint | Dtype/Quant | Native Dispatch | Numerical Parity | Final Parity / Detail |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in all_traces:
        fp = r.get("final_output_parity", {})
        if "cosine_vs_ref" in fp:
            detail = f"cos={fp['cosine_vs_ref']}"
        elif "ddim_10step_denoised_cos" in fp:
            detail = f"1-step={r['intermediate_parity']['single_step_cos']}, 10-step={fp['ddim_10step_denoised_cos']}"
        elif "prefill_cos" in fp:
            detail = f"pref={fp['prefill_cos']}, dec={fp['cached_decode_cos']}"
        else:
            detail = f"tok={fp.get('greedy_token_match')}"
        lines.append(
            f"| `{r['id']}` | `{r['family']}` | `{r['checkpoint']}` | `{r['dtype_or_quant']}` | **{r['native_dispatch_verdict']}** | **{r['numerical_parity_verdict']}** | {detail} |"
        )
    (ARTIFACT_DIR / "coverage_matrix.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote coverage_matrix.json ({len(all_traces)} traces) & coverage_matrix.md")


if __name__ == "__main__":
    main()
