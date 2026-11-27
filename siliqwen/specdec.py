"""S171 FP16 Fail-Fast two-stage lossless speculative decoding runner + pure-Python verifier."""

from __future__ import annotations

import inspect
import time
from typing import Any, Callable, Sequence

from ._validation import require


def fp16_vs_bf16_ulp_at_magnitude(magnitude: float) -> dict[str, float]:
    """Compute exact IEEE-754 mantissa ULP sizes for FP16 (10-bit) vs BF16 (7-bit) near `magnitude`."""
    import math

    ax = abs(float(magnitude))
    require(ax > 0.0 and math.isfinite(ax), "ULP_MAG", f"invalid magnitude: {magnitude}")
    exp = math.floor(math.log2(ax))
    return {
        "magnitude": ax,
        "fp16_ulp": math.ldexp(1.0, exp - 10),
        "bf16_ulp": math.ldexp(1.0, exp - 7),
        "bf16_over_fp16_ratio": 8.0,
    }


def _argmax_deterministic(logits: Sequence[float]) -> tuple[int, float]:
    require(len(logits) >= 2, "LOGITS_LEN", "need at least 2 vocab logits")
    best_i = 0
    best_v = float(logits[0])
    second_v = float("-inf")
    for idx in range(1, len(logits)):
        v = float(logits[idx])
        if v > best_v:
            second_v = best_v
            best_v = v
            best_i = idx
        elif v > second_v:
            second_v = v
    return best_i, best_v - second_v


def simulate_fail_fast_speculative_py(
    draft_logits_fn: Callable[[Sequence[int]], list[float]],
    target_logits_fn: Callable[[Sequence[int]], list[float]],
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int,
    draft_k: int = 6,
    fail_fast_margin: float | None = 2.0,
) -> dict[str, Any]:
    """Pure-Python deterministic lossless Fail-Fast speculative decoder vs target-only greedy baseline."""
    require(len(prompt_ids) >= 1 and max_new_tokens >= 1 and draft_k >= 1, "SPEC_ARGS", "invalid args")

    # Reference target-only greedy sequence
    ref_seq = list(prompt_ids)
    ref_emitted: list[int] = []
    for _ in range(max_new_tokens):
        nxt, _ = _argmax_deterministic(target_logits_fn(ref_seq))
        ref_emitted.append(nxt)
        ref_seq.append(nxt)

    # Speculative decoding with optional fail-fast margin truncation
    cur_seq = list(prompt_ids)
    first_tok, _ = _argmax_deterministic(target_logits_fn(cur_seq))
    cur_seq.append(first_tok)
    emitted: list[int] = [first_tok]
    total_drafted = 0
    total_accepted = 0
    total_rounds = 0
    early_truncs = 0

    while len(emitted) < max_new_tokens:
        rem = max_new_tokens - len(emitted)
        k_max_round = min(draft_k, rem)
        draft_toks: list[int] = []
        draft_seq = list(cur_seq)
        for d_idx in range(k_max_round):
            d_tok, margin = _argmax_deterministic(draft_logits_fn(draft_seq))
            draft_toks.append(d_tok)
            draft_seq.append(d_tok)
            if fail_fast_margin is not None and d_idx < k_max_round - 1 and margin < fail_fast_margin:
                early_truncs += 1
                break

        k_eff = len(draft_toks)
        total_drafted += k_eff
        total_rounds += 1

        # Verify [cur_seq] and prefixes [cur_seq + draft_toks[:j]] in one target pass equivalent
        t_preds: list[int] = []
        for j in range(k_eff + 1):
            pred_j, _ = _argmax_deterministic(target_logits_fn(cur_seq + draft_toks[:j]))
            t_preds.append(pred_j)

        n_acc = 0
        while n_acc < k_eff and t_preds[n_acc] == draft_toks[n_acc]:
            n_acc += 1
        total_accepted += n_acc

        for j in range(n_acc):
            if len(emitted) < max_new_tokens:
                emitted.append(draft_toks[j])
                cur_seq.append(draft_toks[j])
        if n_acc < k_eff:
            corr = t_preds[n_acc]
            if len(emitted) < max_new_tokens:
                emitted.append(corr)
                cur_seq.append(corr)
        else:
            bonus = t_preds[k_eff]
            if len(emitted) < max_new_tokens:
                emitted.append(bonus)
                cur_seq.append(bonus)

    exact_match = emitted == ref_emitted
    require(exact_match, "SPEC_MISMATCH", f"speculative mismatch: {emitted} != {ref_emitted}")
    return {
        "tokens": emitted,
        "ref_tokens": ref_emitted,
        "exact_match": exact_match,
        "drafted": total_drafted,
        "accepted": total_accepted,
        "rounds": total_rounds,
        "early_truncs": early_truncs,
        "acceptance_rate": float(total_accepted) / float(max(1, total_drafted)),
    }


class CudaGraphCausalRunner:
    """Zero-allocation replay StaticCache + explicit 4D causal mask CUDAGraph runner (FP16 recommended)."""

    def __init__(
        self,
        model: Any,
        max_cache_len: int,
        q_lens: tuple[int, ...],
        device: Any,
        mask_dtype: Any = None,
        warmup_seq_len: int = 4,
    ) -> None:
        import torch
        from transformers import StaticCache

        if mask_dtype is None:
            mask_dtype = torch.float16
        require(int(warmup_seq_len) >= 1, "SPEC_WARMUP_LEN", f"warmup_seq_len must be >= 1, got {warmup_seq_len}")
        require(len(q_lens) >= 1 and all(int(q) >= 1 for q in q_lens), "SPEC_QLENS", f"invalid q_lens={q_lens}")
        max_ql = max(int(q) for q in q_lens)
        require(
            int(warmup_seq_len) + max_ql <= int(max_cache_len),
            "SPEC_CACHE_CAP",
            f"warmup_seq_len({warmup_seq_len}) + max(q_lens)({max_ql}) > max_cache_len({max_cache_len})",
        )

        self.model = model
        self.max_cache_len = int(max_cache_len)
        self.warmup_seq_len = int(warmup_seq_len)
        self.device = device
        self.cache = StaticCache(config=model.config, max_cache_len=self.max_cache_len)
        require(
            hasattr(self.cache, "layers"),
            "SPEC_CACHE_API",
            "StaticCache must expose .layers (requires transformers>=5.0,<6.0)",
        )
        self.arange_k = torch.arange(self.max_cache_len, device=device, dtype=torch.long).view(
            1, 1, 1, self.max_cache_len
        )
        self.neg_inf_val = float(torch.finfo(mask_dtype).min)
        self.neg_inf = torch.tensor(self.neg_inf_val, dtype=mask_dtype, device=device)
        self.zero_m = torch.tensor(0.0, dtype=mask_dtype, device=device)
        self.graphs: dict[int, dict[str, Any]] = {}
        try:
            self._cache_kwarg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        except (TypeError, ValueError):
            self._cache_kwarg = "cache"

        dummy = torch.ones((1, self.warmup_seq_len), dtype=torch.long, device=device)
        pos0 = torch.arange(self.warmup_seq_len, device=device, dtype=torch.long)
        with torch.no_grad():
            _ = self.model(dummy, **{self._cache_kwarg: self.cache}, cache_position=pos0, use_cache=True)
        torch.cuda.synchronize(device)

        cap_stream = torch.cuda.Stream(device=device)
        for ql_raw in q_lens:
            ql = int(ql_raw)
            s_in = torch.zeros((1, ql), dtype=torch.long, device=device)
            s_offsets = torch.arange(ql, dtype=torch.long, device=device)
            s_pos = torch.arange(self.warmup_seq_len, self.warmup_seq_len + ql, dtype=torch.long, device=device)
            s_pos2d = s_pos.unsqueeze(0)
            s_le = torch.empty((1, 1, ql, self.max_cache_len), dtype=torch.bool, device=device)
            torch.le(self.arange_k, s_pos.view(1, 1, ql, 1), out=s_le)
            s_mask = torch.where(s_le, self.zero_m, self.neg_inf).contiguous()
            with torch.no_grad():
                with torch.cuda.stream(cap_stream):
                    for _ in range(2):
                        self.set_seq_len(self.warmup_seq_len)
                        _ = self.model(
                            s_in,
                            cache_position=s_pos,
                            position_ids=s_pos2d,
                            attention_mask=s_mask,
                            use_cache=True,
                            **{self._cache_kwarg: self.cache},
                        )
                cap_stream.synchronize()
                self.set_seq_len(self.warmup_seq_len)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=cap_stream):
                    out = self.model(
                        s_in,
                        cache_position=s_pos,
                        position_ids=s_pos2d,
                        attention_mask=s_mask,
                        use_cache=True,
                        **{self._cache_kwarg: self.cache},
                    )
                    logits = out.logits
                cap_stream.synchronize()
            self.graphs[ql] = {
                "graph": g,
                "s_in": s_in,
                "s_offsets": s_offsets,
                "s_pos": s_pos,
                "s_le": s_le,
                "s_mask": s_mask,
                "logits": logits,
            }
        self.cache.reset()
        torch.cuda.synchronize(device)

    def set_seq_len(self, seq_len: int) -> None:
        for layer in self.cache.layers:
            if hasattr(layer, "cumulative_length"):
                if isinstance(layer.cumulative_length, int):
                    layer.cumulative_length = int(seq_len)
                else:
                    layer.cumulative_length.fill_(int(seq_len))

    def prefill(self, prompt_ids: Any) -> Any:
        import torch

        self.cache.reset()
        seq_len = int(prompt_ids.shape[1])
        require(1 <= seq_len < self.max_cache_len, "SPEC_PREFILL_LEN", f"seq_len={seq_len} >= {self.max_cache_len}")
        pos = torch.arange(seq_len, device=self.device, dtype=torch.long)
        with torch.no_grad():
            out = self.model(
                prompt_ids,
                cache_position=pos,
                position_ids=pos.unsqueeze(0),
                use_cache=True,
                **{self._cache_kwarg: self.cache},
            )
        return out.logits

    def step_graph(self, token_ids_2d: Any, start_pos: int) -> Any:
        import torch

        ql = int(token_ids_2d.shape[1])
        require(ql in self.graphs, "SPEC_QLEN", f"uncaptured q_len={ql}; expected one of {tuple(self.graphs)}")
        pos_i = int(start_pos)
        require(0 <= pos_i and pos_i + ql <= self.max_cache_len, "SPEC_POS_RANGE", f"pos={pos_i}, ql={ql}, max={self.max_cache_len}")
        self.set_seq_len(pos_i)
        entry = self.graphs[ql]
        entry["s_in"].copy_(token_ids_2d)
        if ql == 1:
            entry["s_pos"].fill_(pos_i)
        else:
            torch.add(entry["s_offsets"], pos_i, out=entry["s_pos"])
        torch.le(self.arange_k, entry["s_pos"].view(1, 1, ql, 1), out=entry["s_le"])
        entry["s_mask"].fill_(self.neg_inf_val)
        entry["s_mask"].masked_fill_(entry["s_le"], 0.0)
        entry["graph"].replay()
        return entry["logits"]


def run_target_only_baseline(target_runner: CudaGraphCausalRunner, prompt_ids: Any, n_new: int, device: Any) -> tuple[list[int], float, float]:
    """Execute target-only CUDAGraph greedy decoding."""
    import torch

    l0 = int(prompt_ids.shape[1])
    tok_buf = torch.empty((1, 1), dtype=torch.long, device=device)
    torch.cuda.synchronize(device)
    t_all0 = time.perf_counter()
    with torch.no_grad():
        logits0 = target_runner.prefill(prompt_ids)
        first_tok = int(logits0[0, -1].argmax().item())
        torch.cuda.synchronize(device)
        t_dec0 = time.perf_counter()

        emitted: list[int] = [first_tok]
        cur_pos = l0
        for _ in range(n_new - 1):
            tok_buf.fill_(emitted[-1])
            lg = target_runner.step_graph(tok_buf, cur_pos)
            emitted.append(int(lg[0, -1].argmax().item()))
            cur_pos += 1
    torch.cuda.synchronize(device)
    t_end = time.perf_counter()
    return emitted, (t_end - t_dec0), (t_end - t_all0)


def run_fail_fast_speculative_decode(
    draft_runner: CudaGraphCausalRunner,
    target_runner: CudaGraphCausalRunner,
    prompt_ids: Any,
    n_new: int,
    *,
    draft_k: int = 6,
    fail_fast_margin: float | None = 2.0,
    device: Any,
) -> dict[str, Any]:
    """Two-stage lossless CUDAGraph speculative decoding with Fail-Fast margin truncation."""
    import torch

    l0 = int(prompt_ids.shape[1])
    tok1_buf = torch.empty((1, 1), dtype=torch.long, device=device)
    tok2_buf = torch.empty((1, 2), dtype=torch.long, device=device)
    ver_bufs = {q: torch.empty((1, q), dtype=torch.long, device=device) for q in range(2, draft_k + 2)}

    torch.cuda.synchronize(device)
    t_all0 = time.perf_counter()
    with torch.no_grad():
        t_lg0 = target_runner.prefill(prompt_ids)
        _ = draft_runner.prefill(prompt_ids)
        last_verified = int(t_lg0[0, -1].argmax().item())
        torch.cuda.synchronize(device)
        t_dec0 = time.perf_counter()

        emitted: list[int] = [last_verified]
        cur_len = l0
        draft_pending: list[int] = [last_verified]
        draft_cache_len = l0
        total_drafted = 0
        total_accepted = 0
        total_rounds = 0
        total_early_truncs = 0

        while len(emitted) < n_new:
            rem = n_new - len(emitted)
            k_max_round = min(draft_k, rem)
            if k_max_round <= 0:
                break

            draft_toks: list[int] = []
            for d_idx in range(k_max_round):
                if d_idx == 0:
                    if len(draft_pending) == 1:
                        tok1_buf.fill_(draft_pending[0])
                        d_lg = draft_runner.step_graph(tok1_buf, draft_cache_len)
                        draft_cache_len += 1
                    else:
                        tok2_buf[0, 0] = draft_pending[0]
                        tok2_buf[0, 1] = draft_pending[1]
                        d_lg = draft_runner.step_graph(tok2_buf, draft_cache_len)
                        draft_cache_len += 2
                else:
                    tok1_buf.fill_(draft_toks[-1])
                    d_lg = draft_runner.step_graph(tok1_buf, draft_cache_len)
                    draft_cache_len += 1

                last_d_lg = d_lg[0, -1]
                if fail_fast_margin is not None and d_idx < k_max_round - 1:
                    top2_v, top2_i = torch.topk(last_d_lg, 2)
                    d_tok = int(top2_i[0].item())
                    margin = float((top2_v[0] - top2_v[1]).item())
                    draft_toks.append(d_tok)
                    if margin < fail_fast_margin:
                        total_early_truncs += 1
                        break
                else:
                    draft_toks.append(int(last_d_lg.argmax().item()))

            k_eff = len(draft_toks)
            total_drafted += k_eff
            total_rounds += 1

            vb = ver_bufs[k_eff + 1]
            vb[0, 0] = last_verified
            for j, dt in enumerate(draft_toks):
                vb[0, j + 1] = dt
            v_lg = target_runner.step_graph(vb, cur_len)
            t_preds = v_lg[0].argmax(dim=-1).tolist()

            n_acc = 0
            while n_acc < k_eff and t_preds[n_acc] == draft_toks[n_acc]:
                n_acc += 1
            total_accepted += n_acc

            if n_acc < k_eff:
                for j in range(n_acc):
                    if len(emitted) < n_new:
                        emitted.append(draft_toks[j])
                corr_tok = int(t_preds[n_acc])
                if len(emitted) < n_new:
                    emitted.append(corr_tok)
                new_len = cur_len + 1 + n_acc
                cur_len = new_len
                draft_cache_len = new_len
                target_runner.set_seq_len(new_len)
                draft_runner.set_seq_len(new_len)
                last_verified = corr_tok
                draft_pending = [corr_tok]
            else:
                for dt in draft_toks:
                    if len(emitted) < n_new:
                        emitted.append(dt)
                bonus_tok = int(t_preds[k_eff])
                if len(emitted) < n_new:
                    emitted.append(bonus_tok)
                cur_len = cur_len + k_eff + 1
                draft_cache_len = cur_len - 1
                last_verified = bonus_tok
                draft_pending = [draft_toks[-1], bonus_tok]

    torch.cuda.synchronize(device)
    t_end = time.perf_counter()
    return {
        "tokens": emitted,
        "decode_s": t_end - t_dec0,
        "total_s": t_end - t_all0,
        "drafted": total_drafted,
        "accepted": total_accepted,
        "rounds": total_rounds,
        "early_truncs": total_early_truncs,
    }


def run_fail_fast_speculative_eager(
    draft_model: Any,
    target_model: Any,
    prompt_ids: Any,
    n_new: int,
    *,
    draft_k: int = 6,
    fail_fast_margin: float | None = 2.0,
) -> dict[str, Any]:
    """CPU/GPU eager Fail-Fast speculative decode (mirrors CUDAGraph flow without CUDA dependency)."""
    import torch

    def _draft_fn(seq: Sequence[int]) -> list[float]:
        inp = torch.tensor([list(seq)], dtype=torch.long, device=prompt_ids.device)
        with torch.no_grad():
            return draft_model(inp, use_cache=False).logits[0, -1].float().tolist()

    def _target_fn(seq: Sequence[int]) -> list[float]:
        inp = torch.tensor([list(seq)], dtype=torch.long, device=prompt_ids.device)
        with torch.no_grad():
            return target_model(inp, use_cache=False).logits[0, -1].float().tolist()

    return simulate_fail_fast_speculative_py(
        _draft_fn,
        _target_fn,
        [int(t) for t in prompt_ids[0].tolist()],
        max_new_tokens=n_new,
        draft_k=draft_k,
        fail_fast_margin=fail_fast_margin,
    )
