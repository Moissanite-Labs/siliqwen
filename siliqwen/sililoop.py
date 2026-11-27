"""EXPERIMENTAL Opt-In SiliLoop (Track S182d): Laminar-Basin K=1..3 Recurrence (L12..18, rho < 0.6180).

Status: EXPERIMENTAL_STAGE0_SPEC (pure-Python + PyTorch algebraic / guard / zero-init checks
verified; live 1.5B GPU training benchmarks are NOT yet run — Law 4 scope disclosure).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Sequence

from ._validation import (
    GOLDEN_RATIO_CONJ,
    HIDDEN_SIZE_15B,
    N_LAYERS_15B,
    SILILOOP_CORE_END,
    SILILOOP_CORE_START,
    require,
)

EXPERIMENTAL_STATUS = "EXPERIMENTAL_STAGE0_SPEC"


@dataclasses.dataclass(frozen=True)
class SiliLoopConfig:
    """Validated opt-in configuration for SiliLoop laminar-basin recurrence."""

    enabled: bool = False
    core_start: int = SILILOOP_CORE_START
    core_end: int = SILILOOP_CORE_END
    num_passes: int = 1
    gate_rank: int = 16
    gate_names: tuple[str, ...] = ("q", "k", "v", "mlp")
    rho_max: float = GOLDEN_RATIO_CONJ
    step_ratio_max: float = 1.5
    exit_cos_min: float = 0.75
    n_total_layers: int = N_LAYERS_15B
    hidden_size: int = HIDDEN_SIZE_15B

    def __post_init__(self) -> None:
        require(0 <= self.core_start < self.core_end <= self.n_total_layers, "LOOP_CORE", "invalid core range")
        require(1 <= self.num_passes <= 3, "LOOP_PASSES", f"num_passes must be in 1..3, got {self.num_passes}")
        require(self.gate_rank > 0 and (self.gate_rank % 4) == 0, "LOOP_RANK", f"invalid gate_rank={self.gate_rank}")
        require(len(self.gate_names) >= 1, "LOOP_GATES", "need >= 1 gate name")
        require(0.0 < self.rho_max <= GOLDEN_RATIO_CONJ + 1e-12, "LOOP_RHO", f"rho_max={self.rho_max} > 0.6180")
        require(0.0 < self.step_ratio_max <= 1.5, "LOOP_STEP_RATIO", f"step_ratio_max={self.step_ratio_max} > 1.5")

    @property
    def core_len(self) -> int:
        return int(self.core_end - self.core_start)

    @property
    def effective_depth(self) -> int:
        if not self.enabled or self.num_passes == 1:
            return int(self.n_total_layers)
        return int(self.n_total_layers + (self.num_passes - 1) * self.core_len)


def g3_noise_amplification(rho: float) -> float:
    """Return S96 3-pass noise amplification factor `G_3(rho) = 1 + rho + rho^2`."""
    require(rho >= 0.0, "G3_NEG", f"spectral radius must be non-negative, got {rho}")
    return 1.0 + float(rho) + float(rho) * float(rho)


def sililoop_param_budget(
    *,
    hidden_size: int = HIDDEN_SIZE_15B,
    core_start: int = SILILOOP_CORE_START,
    core_end: int = SILILOOP_CORE_END,
    gate_rank: int = 16,
    n_gates: int = 4,
    num_passes: int = 2,
    n_total_layers: int = N_LAYERS_15B,
    kv_heads: int = 2,
    head_dim: int = 128,
    seq_len: int = 4096,
) -> dict[str, Any]:
    """Compute exact controller parameter count, BF16 bytes, and per-pass KV growth."""
    require(0 <= core_start < core_end <= n_total_layers, "BUDGET_CORE", "invalid core span")
    require(1 <= num_passes <= 3 and gate_rank > 0 and n_gates >= 1, "BUDGET_ARGS", "invalid budget arguments")
    core_len = core_end - core_start
    # Per gate: down_proj [r, 2h] + forget [h, r] + gain [h, r] = 4*r*h, plus 2*h RMSNorm params
    gate_params = core_len * n_gates * 4 * gate_rank * hidden_size
    norm_params = core_len * n_gates * 2 * hidden_size
    query_params = core_len * n_gates * hidden_size
    total_params = gate_params + norm_params + query_params
    bf16_bytes = total_params * 2
    kv_per_layer_per_tok = 2 * kv_heads * head_dim * 2  # BF16 K+V
    extra_kv_bytes = (num_passes - 1) * core_len * seq_len * kv_per_layer_per_tok
    return {
        "experimental_status": EXPERIMENTAL_STATUS,
        "core_layers": core_len,
        "effective_depth": n_total_layers + (num_passes - 1) * core_len,
        "extra_bulk_params": 0,
        "gate_proj_params": gate_params,
        "norm_params": norm_params,
        "query_params": query_params,
        "controller_params": total_params,
        "controller_bf16_bytes": bf16_bytes,
        "extra_kv_bytes_at_seq": extra_kv_bytes,
    }


def _l2_norm(xs: Sequence[float]) -> float:
    return math.sqrt(sum(float(v) * float(v) for v in xs))


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    require(len(a) == len(b) and len(a) > 0, "COS_LEN", "mismatched vector lengths")
    na = _l2_norm(a)
    nb = _l2_norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return sum(float(x) * float(y) for x, y in zip(a, b)) / (na * nb)


def check_loop_contraction_py(
    prev_h: Sequence[float],
    cur_h: Sequence[float],
    *,
    prev_delta: Sequence[float] | None = None,
    cur_delta: Sequence[float] | None = None,
    config: SiliLoopConfig | None = None,
) -> dict[str, Any]:
    """Evaluate S76/S96 contraction proxy, S164 step ratio (< 3/2), and L18 sign-flip guard."""
    cfg = config or SiliLoopConfig(enabled=True, num_passes=2)
    require(len(prev_h) == len(cur_h) and len(prev_h) > 0, "LOOP_VEC_LEN", "hidden state shape mismatch")

    diff = [float(b) - float(a) for a, b in zip(prev_h, cur_h)]
    prev_norm = max(_l2_norm(prev_h), 1e-12)
    step_ratio = _l2_norm(diff) / prev_norm
    exit_cos = _cosine_sim(prev_h, cur_h)

    rho_proxy = 0.0
    if prev_delta is not None and cur_delta is not None:
        require(len(prev_delta) == len(cur_delta) == len(prev_h), "LOOP_DELTA_LEN", "delta shape mismatch")
        pd_norm = _l2_norm(prev_delta)
        if pd_norm > 1e-12:
            rho_proxy = _l2_norm(cur_delta) / pd_norm

    g3_val = g3_noise_amplification(rho_proxy)
    step_ok = step_ratio < cfg.step_ratio_max
    cos_ok = exit_cos >= cfg.exit_cos_min
    rho_ok = rho_proxy <= cfg.rho_max
    admissible = bool(step_ok and cos_ok and rho_ok)
    return {
        "admissible": admissible,
        "action": "CONTINUE" if admissible else "DAMP_OR_HALT",
        "step_ratio": step_ratio,
        "exit_cosine": exit_cos,
        "rho_proxy": rho_proxy,
        "g3_bound": g3_val,
        "step_ok": step_ok,
        "cos_ok": cos_ok,
        "rho_ok": rho_ok,
    }


def build_sililoop_torch_modules() -> tuple[type[Any], type[Any]]:
    """Lazily construct PyTorch `SiliLoopMessageGate` and `SiliLoopCore` `nn.Module` classes."""
    import torch
    import torch.nn as nn

    class SiliLoopMessageGate(nn.Module):
        """Zero-initialized BF16 rank-r tanh controller with Riccati spectral bound."""

        def __init__(
            self,
            hidden_size: int,
            gate_rank: int = 16,
            eps: float = 1e-6,
            *,
            seed: int = 182400,
            dtype: Any = None,
        ) -> None:
            super().__init__()
            ctrl_dt = torch.bfloat16 if dtype is None else dtype
            self.hidden_size = int(hidden_size)
            self.gate_rank = int(gate_rank)
            self.eps = float(eps)
            self.norm_h = nn.RMSNorm(self.hidden_size, eps=self.eps, dtype=ctrl_dt)
            self.norm_m = nn.RMSNorm(self.hidden_size, eps=self.eps, dtype=ctrl_dt)
            self.down_proj = nn.Linear(2 * self.hidden_size, self.gate_rank, bias=False, dtype=ctrl_dt)
            self.forget_gate_proj = nn.Linear(self.gate_rank, self.hidden_size, bias=False, dtype=ctrl_dt)
            self.gain_gate_proj = nn.Linear(self.gate_rank, self.hidden_size, bias=False, dtype=ctrl_dt)
            with torch.no_grad():
                gen = torch.Generator(device=self.down_proj.weight.device).manual_seed(int(seed))
                nn.init.normal_(
                    self.down_proj.weight,
                    mean=0.0,
                    std=1.0 / math.sqrt(float(2 * self.hidden_size)),
                    generator=gen,
                )
                self.forget_gate_proj.weight.zero_()
                self.gain_gate_proj.weight.zero_()

        def spectral_contraction_bound(self) -> float:
            """Return ||W_forget||_2 * ||W_down||_2 RiccatiDecoupling gain product."""
            with torch.no_grad():
                s_f = float(torch.linalg.matrix_norm(self.forget_gate_proj.weight.float(), ord=2).item())
                s_d = float(torch.linalg.matrix_norm(self.down_proj.weight.float(), ord=2).item())
                return s_f * s_d

        def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            ctrl_dt = self.down_proj.weight.dtype
            h_c = h.to(ctrl_dt)
            m_c = m.to(ctrl_dt)
            cat = torch.cat([self.norm_h(h_c), self.norm_m(m_c)], dim=-1)
            z = self.down_proj(cat)
            forget = torch.tanh(self.forget_gate_proj(z)).to(h.dtype)
            gain = torch.tanh(self.gain_gate_proj(z)).to(h.dtype)
            return (1.0 - forget) * h + gain * m

    class SiliLoopCore(nn.Module):
        """Experimental K=1..3 recurrent mid-stack core with P223c O(1) 1-pass frame collapse."""

        def __init__(self, layers: Sequence[nn.Module], config: SiliLoopConfig) -> None:
            super().__init__()
            require(len(layers) == config.core_len, "LOOP_LAYER_COUNT", f"{len(layers)} != {config.core_len}")
            self.config = config
            self.layers = nn.ModuleList(list(layers))
            self.message_query = nn.Parameter(
                torch.zeros((config.core_len, len(config.gate_names), config.hidden_size), dtype=torch.bfloat16)
            )
            self.gates = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            SiliLoopMessageGate(
                                config.hidden_size,
                                config.gate_rank,
                                seed=182400 + li * len(config.gate_names) + gi,
                            )
                            for gi, _ in enumerate(config.gate_names)
                        ]
                    )
                    for li in range(config.core_len)
                ]
            )

        def forward(self, h_pre: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
            # K=1 or disabled: exact 0.0-drift bypass matching standard non-looped pass.
            if (not self.config.enabled) or self.config.num_passes == 1:
                h = h_pre
                for layer in self.layers:
                    out = layer(h)
                    h = out[0] if isinstance(out, tuple) else out
                return h, {"passes_run": 1, "bypassed": True, "frame_count": 1, "contraction_log": []}

            # O(1) persistent frame collapse: keep 1 static h_pre + 1 rotating prev_pass_states
            prev_states: list[torch.Tensor] = []
            h = h_pre
            for layer in self.layers:
                out = layer(h)
                h = out[0] if isinstance(out, tuple) else out
                prev_states.append(h)

            contraction_log: list[dict[str, Any]] = []
            prev_exit = prev_states[-1]
            prev_delta: torch.Tensor | None = None

            for p_idx in range(1, self.config.num_passes):
                h = h_pre
                next_states: list[torch.Tensor] = []
                for li, layer in enumerate(self.layers):
                    m_prev = prev_states[li]
                    for g_i, gate in enumerate(self.gates[li]):
                        q_scale = torch.sigmoid(self.message_query[li, g_i]).to(h.dtype).view(1, 1, -1)
                        h = gate(h, m_prev * q_scale)
                    out = layer(h)
                    h = out[0] if isinstance(out, tuple) else out
                    next_states.append(h)

                cur_exit = next_states[-1]
                cur_delta = cur_exit.float() - prev_exit.float()
                guard = check_loop_contraction_py(
                    prev_exit.detach().float().reshape(-1).tolist(),
                    cur_exit.detach().float().reshape(-1).tolist(),
                    prev_delta=prev_delta.detach().float().reshape(-1).tolist() if prev_delta is not None else None,
                    cur_delta=cur_delta.detach().float().reshape(-1).tolist() if prev_delta is not None else None,
                    config=self.config,
                )
                guard["pass_index"] = p_idx + 1
                contraction_log.append(guard)
                if not guard["admissible"]:
                    # S164 projective carry damping on contraction violation
                    h = 0.55 * prev_exit + 0.45 * cur_exit
                    return h, {
                        "passes_run": p_idx + 1,
                        "bypassed": False,
                        "frame_count": 2,
                        "damped_halt": True,
                        "contraction_log": contraction_log,
                    }
                prev_states = next_states
                prev_delta = cur_delta
                prev_exit = cur_exit

            return prev_exit, {
                "passes_run": self.config.num_passes,
                "bypassed": False,
                "frame_count": 2,
                "damped_halt": False,
                "contraction_log": contraction_log,
            }

    return SiliLoopMessageGate, SiliLoopCore
