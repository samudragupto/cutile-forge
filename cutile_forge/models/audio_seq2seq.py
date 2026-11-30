"""Native CuTile encoder-decoder audio IR & executor (Whisper, Speech2Text)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F

from cutile_forge.engine.kv_cache import PagedKVCache
from cutile_forge.kernels import (
    cutile_conv2d,
    cutile_ew_add,
    cutile_gather,
    cutile_gelu,
    cutile_gelu_erf,
    cutile_gemm_fp16,
    cutile_glu,
    cutile_layernorm,
    cutile_quick_gelu,
    cutile_relu,
    cutile_scale,
    cutile_silu,
    fused_attention_gqa,
)
from cutile_forge.models.model_graph import BlockStage, ViTEncoderBlock


@dataclass
class Seq2SeqDecoderBlock(BlockStage):
    """Causal self-attention + encoder cross-attention + FFN decoder block."""

    mlp_dim: int = 1536
    num_attention_heads: int = 6
    head_dim: int = 64
    layer_norm_eps: float = 1e-5
    activation: Literal["gelu_erf", "relu", "gelu", "silu"] = "gelu_erf"
    qkv_bias: bool = True


@dataclass
class AudioSeq2SeqGraph:
    """Declarative encoder-decoder audio model graph (Whisper, Speech2Text)."""

    name: str
    family: Literal["whisper", "speech_to_text"]
    d_model: int
    vocab_size: int
    num_mel_bins: int
    max_source_positions: int
    max_target_positions: int
    encoder_layers: list[ViTEncoderBlock] = field(default_factory=list)
    decoder_layers: list[Seq2SeqDecoderBlock] = field(default_factory=list)
    encoder_embed_scale: float = 1.0
    decoder_embed_scale: float = 1.0
    pos_offset_base: int = 0
    layer_norm_eps: float = 1e-5
    activation: Literal["gelu_erf", "relu", "gelu", "silu"] = "gelu_erf"
    tie_word_embeddings: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_layers(self) -> int:
        return len(self.encoder_layers) + len(self.decoder_layers)


class AudioSeq2SeqExecutor:
    """Portable CuTile (CUDA) / PyTorch (CPU) executor for encoder-decoder audio models."""

    def __init__(self, graph: AudioSeq2SeqGraph) -> None:
        self.graph = graph

    def _ln(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        eps: float,
        use_cutile: bool,
    ) -> torch.Tensor:
        if use_cutile and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return cutile_layernorm(x, w, bias=b, eps=eps)
        return F.layer_norm(
            x.float(),
            (x.shape[-1],),
            w.float(),
            b.float() if b is not None else None,
            eps,
        ).to(x.dtype)

    def _linear(
        self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, use_cutile: bool
    ) -> torch.Tensor:
        prefix = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        if use_cutile and x_2d.is_cuda and x_2d.dtype == torch.float16 and w.dtype == torch.float16:
            out = cutile_gemm_fp16(x_2d, w, bias=b)
        else:
            out = torch.matmul(x_2d.float(), w.float()).to(x.dtype)
            if b is not None:
                out = out + b
        return out.view(*prefix, w.shape[-1])

    def _act(self, x: torch.Tensor, kind: str, use_cutile: bool) -> torch.Tensor:
        if use_cutile and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            if kind == "relu":
                return cutile_relu(x)
            if kind == "gelu_erf":
                return cutile_gelu_erf(x)
            if kind == "quick_gelu":
                return cutile_quick_gelu(x)
            return cutile_gelu(x) if kind == "gelu" else cutile_silu(x)
        if kind == "relu":
            return F.relu(x.float()).to(x.dtype)
        if kind == "gelu_erf":
            return F.gelu(x.float(), approximate="none").to(x.dtype)
        if kind == "gelu":
            return F.gelu(x.float(), approximate="tanh").to(x.dtype)
        return F.silu(x.float()).to(x.dtype)

    def _embed(self, ids: torch.Tensor, table: torch.Tensor, use_cutile: bool) -> torch.Tensor:
        if (
            use_cutile
            and table.is_cuda
            and table.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            return cutile_gather(table, ids)
        return F.embedding(ids, table)

    def _add(self, a: torch.Tensor, b: torch.Tensor, use_cutile: bool) -> torch.Tensor:
        if use_cutile and a.is_cuda and a.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return cutile_ew_add(a, b)
        return a + b

    def _scale(self, x: torch.Tensor, factor: float, use_cutile: bool) -> torch.Tensor:
        if abs(factor - 1.0) < 1e-6:
            return x
        if use_cutile and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return cutile_scale(x, factor)
        return (x.float() * factor).to(x.dtype)

    def _conv1d(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        *,
        stride: int,
        padding: int,
        use_cutile: bool,
    ) -> torch.Tensor:
        if use_cutile and x.is_cuda and x.dtype == torch.float16:
            return cutile_conv2d(
                x.unsqueeze(2),
                w.unsqueeze(2),
                bias=b,
                stride=(1, stride),
                padding=(0, padding),
            ).squeeze(2)
        return F.conv1d(
            x.float(),
            w.float(),
            bias=b.float() if b is not None else None,
            stride=stride,
            padding=padding,
        ).to(x.dtype)

    def encode(
        self,
        weights: dict[str, Any],
        input_features: torch.Tensor,
        *,
        use_cutile: bool = True,
    ) -> torch.Tensor:
        """Run full audio encoder returning `(B, S_enc, D)` hidden states."""
        g = self.graph
        st = weights["audio_embed"]

        if g.family == "whisper":
            # input_features: (B, n_mels, T)
            c1 = self._conv1d(
                input_features,
                st["conv1_w"],
                st["conv1_b"],
                stride=1,
                padding=1,
                use_cutile=use_cutile,
            )
            a1 = self._act(c1.transpose(1, 2).contiguous(), g.activation, use_cutile).transpose(
                1, 2
            )
            c2 = self._conv1d(
                a1, st["conv2_w"], st["conv2_b"], stride=2, padding=1, use_cutile=use_cutile
            )
            x = self._act(c2.transpose(1, 2).contiguous(), g.activation, use_cutile)
            x = self._add(x, st["pos_embed"][: x.shape[1], :].unsqueeze(0).expand_as(x), use_cutile)
        else:
            # speech_to_text Conv1dSubsampler: input_features (B, T, n_mels) -> transpose (B, n_mels, T)
            h_in = input_features.transpose(1, 2).contiguous()
            pad1 = int(st["conv1_w"].shape[-1]) // 2
            pad2 = int(st["conv2_w"].shape[-1]) // 2
            h1 = self._conv1d(
                h_in, st["conv1_w"], st["conv1_b"], stride=2, padding=pad1, use_cutile=use_cutile
            )
            h1 = cutile_glu(h1, dim=1) if use_cutile else F.glu(h1.float(), dim=1).to(h1.dtype)
            h2 = self._conv1d(
                h1, st["conv2_w"], st["conv2_b"], stride=2, padding=pad2, use_cutile=use_cutile
            )
            h2 = cutile_glu(h2, dim=1) if use_cutile else F.glu(h2.float(), dim=1).to(h2.dtype)
            x = h2.transpose(1, 2).contiguous()
            x = self._scale(x, g.encoder_embed_scale, use_cutile)
            # Speech2TextSinusoidalPositionalEmbedding uses padding_idx=1 -> valid positions start at index 2
            pos_slice = st["pos_embed"][g.pos_offset_base : g.pos_offset_base + x.shape[1], :]
            x = self._add(x, pos_slice.unsqueeze(0).expand_as(x), use_cutile)

        for blk, bw in zip(g.encoder_layers, weights["encoder_blocks"], strict=True):
            bsz, s_enc, d = x.shape
            h = self._ln(x, bw["ln1_w"], bw.get("ln1_b"), blk.layer_norm_eps, use_cutile)
            qkv = self._linear(h, bw["wqkv"], bw.get("bqkv"), use_cutile)
            q, k, v = qkv.view(bsz, s_enc, 3, blk.num_attention_heads, blk.head_dim).unbind(dim=2)
            qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if use_cutile and x.is_cuda and x.dtype == torch.float16:
                attn = fused_attention_gqa(qh, kh, vh, causal=False)
            else:
                attn = F.scaled_dot_product_attention(
                    qh.float(), kh.float(), vh.float(), is_causal=False
                ).to(x.dtype)
            attn_flat = attn.transpose(1, 2).contiguous().view(bsz, s_enc, d)
            x = self._add(
                x, self._linear(attn_flat, bw["wo"], bw.get("bo"), use_cutile), use_cutile
            )

            h2 = self._ln(x, bw["ln2_w"], bw.get("ln2_b"), blk.layer_norm_eps, use_cutile)
            m1 = self._act(
                self._linear(h2, bw["fc1_w"], bw.get("fc1_b"), use_cutile),
                blk.activation,
                use_cutile,
            )
            m2 = self._linear(m1, bw["fc2_w"], bw.get("fc2_b"), use_cutile)
            x = self._add(x, m2, use_cutile)

        return self._ln(
            x, weights["enc_norm_w"], weights.get("enc_norm_b"), g.layer_norm_eps, use_cutile
        )

    def build_cross_kv_cache(
        self,
        weights: dict[str, Any],
        encoder_hidden: torch.Tensor,
        *,
        use_cutile: bool = True,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Pre-project encoder cross-attention `(K, V)` tensors for all decoder layers."""
        bsz, s_enc, _ = encoder_hidden.shape
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk, dw in zip(self.graph.decoder_layers, weights["decoder_blocks"], strict=True):
            kc = self._linear(encoder_hidden, dw["cross_wk"], dw.get("cross_bk"), use_cutile)
            vc = self._linear(encoder_hidden, dw["cross_wv"], dw.get("cross_bv"), use_cutile)
            k4 = (
                kc.view(bsz, s_enc, blk.num_attention_heads, blk.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            v4 = (
                vc.view(bsz, s_enc, blk.num_attention_heads, blk.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            cross_kv.append((k4, v4))
        return cross_kv

    def decode(
        self,
        weights: dict[str, Any],
        decoder_input_ids: torch.Tensor,
        encoder_hidden: torch.Tensor | None = None,
        *,
        cross_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        self_kv_cache: PagedKVCache | None = None,
        pos_offset: int = 0,
        use_cutile: bool = True,
    ) -> torch.Tensor:
        """Run Seq2Seq decoder returning `(B, S_dec, vocab_size)` logits."""
        g = self.graph
        if cross_kv_cache is None:
            if encoder_hidden is None:
                raise ValueError("Either encoder_hidden or cross_kv_cache is required")
            cross_kv_cache = self.build_cross_kv_cache(
                weights, encoder_hidden, use_cutile=use_cutile
            )

        bsz, s_dec = decoder_input_ids.shape
        if pos_offset + s_dec > g.max_target_positions:
            raise ValueError(
                f"Decoder position {pos_offset + s_dec} > max_target_positions={g.max_target_positions}"
            )

        dec_emb = self._embed(decoder_input_ids, weights["dec_embed_tokens"], use_cutile)
        dec_emb = self._scale(dec_emb, g.decoder_embed_scale, use_cutile)
        pos_start = g.pos_offset_base + pos_offset
        pos_slice = weights["dec_pos_embed"][pos_start : pos_start + s_dec, :]
        x = self._add(dec_emb, pos_slice.unsqueeze(0).expand_as(dec_emb), use_cutile)

        for l_idx, (blk, dw, (k_cross, v_cross)) in enumerate(
            zip(g.decoder_layers, weights["decoder_blocks"], cross_kv_cache, strict=True)
        ):
            # 1. Causal self-attention
            h_sa = self._ln(x, dw["sa_ln_w"], dw.get("sa_ln_b"), blk.layer_norm_eps, use_cutile)
            q = self._linear(h_sa, dw["sa_wq"], dw.get("sa_bq"), use_cutile)
            k = self._linear(h_sa, dw["sa_wk"], dw.get("sa_bk"), use_cutile)
            v = self._linear(h_sa, dw["sa_wv"], dw.get("sa_bv"), use_cutile)
            q4 = q.view(bsz, s_dec, blk.num_attention_heads, blk.head_dim).transpose(1, 2)
            k4 = k.view(bsz, s_dec, blk.num_attention_heads, blk.head_dim).transpose(1, 2)
            v4 = v.view(bsz, s_dec, blk.num_attention_heads, blk.head_dim).transpose(1, 2)
            if self_kv_cache is not None:
                self_kv_cache.update(l_idx, k4, v4)
                k_sa, v_sa = self_kv_cache.get_kv(l_idx)
            else:
                k_sa, v_sa = k4, v4
            if use_cutile and x.is_cuda and x.dtype == torch.float16:
                sa_out = fused_attention_gqa(q4, k_sa, v_sa, causal=True)
            else:
                s_kv = k_sa.shape[2]
                sc = torch.matmul(q4.float(), k_sa.float().transpose(-1, -2)) / math.sqrt(
                    blk.head_dim
                )
                qp = torch.arange(s_dec, device=x.device).view(s_dec, 1) + (s_kv - s_dec)
                kp = torch.arange(s_kv, device=x.device).view(1, s_kv)
                sc = sc.masked_fill(~(qp >= kp).view(1, 1, s_dec, s_kv), float("-inf"))
                sa_out = torch.matmul(torch.softmax(sc, dim=-1), v_sa.float()).to(x.dtype)
            sa_flat = sa_out.transpose(1, 2).contiguous().view(bsz, s_dec, g.d_model)
            x = self._add(
                x, self._linear(sa_flat, dw["sa_wo"], dw.get("sa_bo"), use_cutile), use_cutile
            )

            # 2. Encoder-decoder cross-attention (causal=False, S_dec != S_enc)
            h_ca = self._ln(x, dw["ca_ln_w"], dw.get("ca_ln_b"), blk.layer_norm_eps, use_cutile)
            qc = (
                self._linear(h_ca, dw["cross_wq"], dw.get("cross_bq"), use_cutile)
                .view(bsz, s_dec, blk.num_attention_heads, blk.head_dim)
                .transpose(1, 2)
            )
            if use_cutile and x.is_cuda and x.dtype == torch.float16:
                ca_out = fused_attention_gqa(qc, k_cross, v_cross, causal=False)
            else:
                ca_out = F.scaled_dot_product_attention(
                    qc.float(), k_cross.float(), v_cross.float(), is_causal=False
                ).to(x.dtype)
            ca_flat = ca_out.transpose(1, 2).contiguous().view(bsz, s_dec, g.d_model)
            x = self._add(
                x, self._linear(ca_flat, dw["cross_wo"], dw.get("cross_bo"), use_cutile), use_cutile
            )

            # 3. FFN
            h_ffn = self._ln(x, dw["ffn_ln_w"], dw.get("ffn_ln_b"), blk.layer_norm_eps, use_cutile)
            m1 = self._act(
                self._linear(h_ffn, dw["fc1_w"], dw.get("fc1_b"), use_cutile),
                blk.activation,
                use_cutile,
            )
            m2 = self._linear(m1, dw["fc2_w"], dw.get("fc2_b"), use_cutile)
            x = self._add(x, m2, use_cutile)

        x = self._ln(
            x, weights["dec_norm_w"], weights.get("dec_norm_b"), g.layer_norm_eps, use_cutile
        )
        return self._linear(x, weights["lm_head"], weights.get("lm_head_b"), use_cutile)

    @torch.inference_mode()
    def generate(
        self,
        weights: dict[str, Any],
        input_features: torch.Tensor,
        decoder_start_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        eos_token_id: int | None = None,
        page_size: int = 16,
        use_cutile: bool = True,
    ) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        """Run full encode -> cached cross-KV -> autoregressive cached greedy decode."""
        g = self.graph
        enc_hidden = self.encode(weights, input_features, use_cutile=use_cutile)
        cross_kv = self.build_cross_kv_cache(weights, enc_hidden, use_cutile=use_cutile)
        b0 = g.decoder_layers[0]
        kv_self = PagedKVCache(
            num_layers=len(g.decoder_layers),
            num_kv_heads=b0.num_attention_heads,
            head_dim=b0.head_dim,
            page_size=page_size,
            device=input_features.device,
            dtype=input_features.dtype,
        )
        cur_ids = decoder_start_ids.to(input_features.device)
        first_logits = self.decode(
            weights,
            cur_ids,
            cross_kv_cache=cross_kv,
            self_kv_cache=kv_self,
            pos_offset=0,
            use_cutile=use_cutile,
        )
        next_tok = torch.argmax(first_logits[:, -1, :], dim=-1, keepdim=True)
        out_ids = [int(t) for t in cur_ids[0].tolist()] + [int(next_tok[0, 0].item())]
        pos = int(cur_ids.shape[1])

        for _ in range(max(0, max_new_tokens - 1)):
            if eos_token_id is not None and out_ids[-1] == eos_token_id:
                break
            step_logits = self.decode(
                weights,
                next_tok,
                cross_kv_cache=cross_kv,
                self_kv_cache=kv_self,
                pos_offset=pos,
                use_cutile=use_cutile,
            )
            next_tok = torch.argmax(step_logits[:, -1, :], dim=-1, keepdim=True)
            out_ids.append(int(next_tok[0, 0].item()))
            pos += 1
        return out_ids, enc_hidden, first_logits


__all__ = ["AudioSeq2SeqExecutor", "AudioSeq2SeqGraph", "Seq2SeqDecoderBlock"]
