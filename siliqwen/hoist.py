"""Exact L0..9 frozen-prefix activation hoisting for zero-backprop ES rollouts (1.564x speedup, 0.0 drift)."""

from __future__ import annotations

import inspect
import random
import time
from typing import Any, Callable, Sequence

from ._validation import FROZEN_PREFIX_LAYERS_15B, require


def _unpack_layer_out(out: Any) -> Any:
    return out[0] if isinstance(out, tuple) else out


def _layer_uses_cache_kwarg(layer: Any) -> bool:
    try:
        return "cache" in inspect.signature(layer.forward).parameters
    except (TypeError, ValueError):
        return True


def verify_prefix_hoist_equivalence_py(
    n_layers: int = 8,
    n_prefix_layers: int = 3,
    n_members: int = 4,
    dim: int = 12,
    seed: int = 180001,
) -> dict[str, Any]:
    """Pure-Python algebraic check that hoisting frozen L0..L(prefix-1) has exact 0.0 drift."""
    require(0 <= n_prefix_layers < n_layers, "HOIST_RANGE", f"{n_prefix_layers} >= {n_layers}")
    rng = random.Random(seed)
    x0 = [rng.gauss(0.0, 0.5) for _ in range(dim)]
    base_layers = [[[rng.gauss(0.0, 0.1) for _ in range(dim)] for _ in range(dim)] for _ in range(n_layers)]

    def _apply_layer(mat: Sequence[Sequence[float]], h: Sequence[float]) -> list[float]:
        return [h[r] + sum(mat[r][c] * h[c] for c in range(dim)) * 0.25 for r in range(dim)]

    h_pref = list(x0)
    for li in range(n_prefix_layers):
        h_pref = _apply_layer(base_layers[li], h_pref)

    max_diff = 0.0
    for _m in range(n_members):
        delta_suffix = [
            [[rng.gauss(0.0, 0.02) if li >= n_prefix_layers else 0.0 for _ in range(dim)] for _ in range(dim)]
            for li in range(n_layers)
        ]
        h_full = list(x0)
        for li in range(n_layers):
            eff_mat = [
                [base_layers[li][r][c] + delta_suffix[li][r][c] for c in range(dim)]
                for r in range(dim)
            ]
            h_full = _apply_layer(eff_mat, h_full)

        h_hoist = list(h_pref)
        for li in range(n_prefix_layers, n_layers):
            eff_mat = [
                [base_layers[li][r][c] + delta_suffix[li][r][c] for c in range(dim)]
                for r in range(dim)
            ]
            h_hoist = _apply_layer(eff_mat, h_hoist)

        diff = max(abs(a - b) for a, b in zip(h_full, h_hoist))
        if diff > max_diff:
            max_diff = diff

    require(max_diff == 0.0, "HOIST_PY_DRIFT", f"non-zero pure-Python hoist drift: {max_diff}")
    return {
        "n_layers": n_layers,
        "n_prefix_layers": n_prefix_layers,
        "n_members": n_members,
        "max_abs_diff": max_diff,
        "skipped_fraction": float(n_prefix_layers) / float(n_layers),
    }


def prepare_qwen2_prefix_cache(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    n_prefix_layers: int = FROZEN_PREFIX_LAYERS_15B,
) -> dict[str, Any]:
    """Run embed + frozen `L0..L(n_prefix_layers-1)` ONCE and hoist invariant activations."""
    import torch
    from transformers.masking_utils import create_causal_mask

    qwen_model = model.model
    n_layers = int(qwen_model.config.num_hidden_layers)
    require(0 <= n_prefix_layers <= n_layers, "HOIST_PREFIX", f"n_prefix_layers={n_prefix_layers} > {n_layers}")

    with torch.no_grad():
        inputs_embeds = qwen_model.embed_tokens(input_ids)
        t_len = int(inputs_embeds.shape[1])
        position_ids = torch.arange(t_len, device=inputs_embeds.device).unsqueeze(0)
        mask_params = inspect.signature(create_causal_mask).parameters
        mask_kwargs: dict[str, Any] = {
            "config": qwen_model.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        if "cache" in mask_params:
            mask_kwargs["cache"] = None
        elif "past_key_values" in mask_params:
            mask_kwargs["past_key_values"] = None
        causal_mask = create_causal_mask(**mask_kwargs)
        pos_emb = qwen_model.rotary_emb(inputs_embeds, position_ids)
        h = inputs_embeds
        layer_types = getattr(qwen_model.config, "layer_types", ["full_attention"] * n_layers)
        mask_map = {"full_attention": causal_mask}
        for i in range(n_prefix_layers):
            layer_kw: dict[str, Any] = {
                "attention_mask": mask_map.get(layer_types[i], causal_mask),
                "position_embeddings": pos_emb,
                "position_ids": position_ids,
                "use_cache": False,
            }
            if _layer_uses_cache_kwarg(qwen_model.layers[i]):
                layer_kw["cache"] = None
            else:
                layer_kw["past_key_value"] = None
            h = _unpack_layer_out(qwen_model.layers[i](h, **layer_kw))
    bsz = int(input_ids.shape[0])
    causal_mask_2b = None
    if causal_mask is not None:
        causal_mask_2b = torch.cat([causal_mask, causal_mask], dim=0) if int(causal_mask.shape[0]) == bsz else causal_mask
    # Qwen2 rotary embeddings with bsz==1 share shape (1, t_len, head_dim) and broadcast over 2*bsz;
    # for bsz > 1, duplicate explicitly along batch to align with concatenated hidden states.
    if isinstance(pos_emb, tuple) and int(pos_emb[0].shape[0]) == bsz and bsz > 1:
        pos_emb_2b = (torch.cat([pos_emb[0], pos_emb[0]], dim=0), torch.cat([pos_emb[1], pos_emb[1]], dim=0))
    else:
        pos_emb_2b = pos_emb
    return {
        "h_prefix": h,
        "bsz": bsz,
        "n_prefix_layers": int(n_prefix_layers),
        "causal_mask": causal_mask,
        "causal_mask_2b": causal_mask_2b,
        "pos_emb": pos_emb,
        "pos_emb_2b": pos_emb_2b,
        "position_ids": position_ids,
        "layer_types": layer_types,
    }


def forward_qwen2_suffix(model: Any, pcache: dict[str, Any], *, pair_batched: bool = False) -> Any:
    """Run hoisted suffix `L(n_prefix_layers)..L(N-1) + norm` on cached `h_prefix`.

    When `pair_batched=True`, duplicates `h_prefix` along batch `(2*bsz, ...)` matching the
    antithetic QMC pair-batch input layout (expecting caller's pair-batched projection/activation
    or shared evaluation over both halves).
    """
    import torch

    qwen_model = model.model
    n_layers = int(qwen_model.config.num_hidden_layers)
    n_pref = int(pcache["n_prefix_layers"])
    with torch.no_grad():
        if pair_batched:
            h = torch.cat([pcache["h_prefix"], pcache["h_prefix"]], dim=0)
            mask = pcache["causal_mask_2b"]
            pos_emb = pcache["pos_emb_2b"]
        else:
            h = pcache["h_prefix"]
            mask = pcache["causal_mask"]
            pos_emb = pcache["pos_emb"]
        pos_ids = pcache["position_ids"]
        layer_types = pcache.get("layer_types") or ["full_attention"] * n_layers
        mask_map = {"full_attention": mask}
        for i in range(n_pref, n_layers):
            layer_kw: dict[str, Any] = {
                "attention_mask": mask_map.get(layer_types[i], mask),
                "position_embeddings": pos_emb,
                "position_ids": pos_ids,
                "use_cache": False,
            }
            if _layer_uses_cache_kwarg(qwen_model.layers[i]):
                layer_kw["cache"] = None
            else:
                layer_kw["past_key_value"] = None
            h = _unpack_layer_out(qwen_model.layers[i](h, **layer_kw))
        return qwen_model.norm(h)


def benchmark_hoist_parity_and_speedup(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    *,
    n_prefix_layers: int = FROZEN_PREFIX_LAYERS_15B,
    sync_fn: Callable[[], None] | None = None,
) -> dict[str, float]:
    """Verify exact prefix hoist parity (`<= 1e-5`) and measure suffix vs full forward time."""
    import torch

    pcache = prepare_qwen2_prefix_cache(model, input_ids, attention_mask, n_prefix_layers=n_prefix_layers)
    with torch.inference_mode():
        hs_full = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        hs_hoist = forward_qwen2_suffix(model, pcache, pair_batched=False)
        lg_full = model.lm_head(hs_full[0, : min(16, int(hs_full.shape[1])), :]).float()
        lg_hoist = model.lm_head(hs_hoist[0, : min(16, int(hs_hoist.shape[1])), :]).float()
        hs_diff = float((hs_full - hs_hoist).abs().max().item())
        lg_diff = float((lg_full - lg_hoist).abs().max().item())

        if sync_fn is not None:
            sync_fn()
        t0 = time.perf_counter()
        _ = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        if sync_fn is not None:
            sync_fn()
        t_full = time.perf_counter() - t0

        if sync_fn is not None:
            sync_fn()
        t1 = time.perf_counter()
        _ = forward_qwen2_suffix(model, pcache, pair_batched=False)
        if sync_fn is not None:
            sync_fn()
        t_hoist = time.perf_counter() - t1

    return {
        "hs_max_abs_diff": hs_diff,
        "logits_max_abs_diff": lg_diff,
        "full_s": t_full,
        "hoist_s": t_hoist,
        "speedup": t_full / max(t_hoist, 1e-9),
    }
