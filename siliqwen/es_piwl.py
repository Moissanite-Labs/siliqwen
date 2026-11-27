"""In-loop +0 B FT_PIWL, 87K native continuous valves, Plastic_PhiD_QMC, LOO-ROLL, and Protected FisherGate."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from ._validation import require
from .quant import (
    a16_nearest_py,
    a16_nearest_torch,
    build_c16_codewords_py,
    check_a16_syndrome_errors,
    check_a16_syndrome_py,
    w_to_x,
    y_to_w,
)

QMC_BLOCK_DIM = 64
VALVE_RMS_FLOOR = 0.05
LORA_SCALE = 0.25


def plastic_ratio_float(dim: int = QMC_BLOCK_DIM) -> float:
    """Solve `x^(dim + 1) - x - 1 = 0` for the generalized d-dimensional plastic ratio."""
    require(dim >= 1, "PLASTIC_DIM", f"dim must be >= 1, got {dim}")
    x = 1.15
    for _ in range(40):
        f = x ** (dim + 1) - x - 1.0
        df = float(dim + 1) * (x ** dim) - 1.0
        x -= f / df
    return x


def eta_schedule(it: int, n_iters: int, eta_max: float, eta_min: float) -> float:
    """Cosine learning-rate schedule across `[1, n_iters]`."""
    if n_iters <= 1:
        return float(eta_min)
    frac = max(0.0, min(1.0, float(it - 1) / float(n_iters - 1)))
    return float(eta_min) + 0.5 * (float(eta_max) - float(eta_min)) * (1.0 + math.cos(math.pi * frac))


def coarse_kl_top_tail_py(p_probs: Sequence[float], q_logits: Sequence[float], top_k: int = 8) -> float:
    """Pure-Python non-negative coarse top-K + residual-tail KL(P || Q)."""
    require(len(p_probs) == len(q_logits) and len(p_probs) > top_k, "KL_LEN", "invalid p/q length")
    s_p = sum(float(x) for x in p_probs)
    require(s_p > 0.0, "KL_PSUM", "p_probs sum must be positive")
    p_norm = [max(float(x) / s_p, 1e-15) for x in p_probs]
    max_z = max(float(z) for z in q_logits)
    exps = [math.exp(float(z) - max_z) for z in q_logits]
    z_sum = sum(exps)
    q_norm = [e / z_sum for e in exps]

    top_idx = sorted(range(len(p_norm)), key=lambda i: (-p_norm[i], i))[:top_k]
    p_sum_top = sum(p_norm[i] for i in top_idx)
    q_sum_top = sum(q_norm[i] for i in top_idx)
    p_tail = max(1.0 - p_sum_top, 1e-12)
    q_tail = max(1.0 - q_sum_top, 1e-12)

    kl = 0.0
    for i in top_idx:
        kl += p_norm[i] * (math.log(p_norm[i]) - math.log(max(q_norm[i], 1e-12)))
    kl += p_tail * (math.log(p_tail) - math.log(q_tail))
    return max(0.0, kl)


def mixed_flagship_fitness(
    gt_cd: float,
    ver_cd: float,
    pkl_cd: float,
    gt_gsm: float,
    ver_gsm: float,
    pkl_gsm: float,
    wt2_kl: float,
    *,
    base_gsm: float,
    w_cd: float = 0.6,
    w_gsm: float = 0.4,
    beta_ver: float = 0.25,
    beta_kl: float = 0.35,
    lambda_gsm_hinge: float = 4.0,
    beta_wt2_kl: float = 1.0,
) -> float:
    """Balanced OOD-safe fitness applied identically across ES pair scoring and single validation."""
    gsm_excess = max(0.0, float(gt_gsm) - float(base_gsm))
    cd_obj = -float(gt_cd) + float(beta_ver) * float(ver_cd) - float(beta_kl) * float(pkl_cd)
    gsm_obj = (
        -float(gt_gsm)
        + float(beta_ver) * float(ver_gsm)
        - float(beta_kl) * float(pkl_gsm)
        - float(lambda_gsm_hinge) * gsm_excess
    )
    return float(w_cd) * cd_obj + float(w_gsm) * gsm_obj - float(beta_wt2_kl) * max(0.0, float(wt2_kl))


def cal_selection_score(cd_cal: float, gsm_cal: float, base_gsm_cal: float, wt2val_kl: float = 0.0) -> float:
    """Disjoint calibration score for seed/arm selection without test leakage."""
    return float(cd_cal) + 8.0 * max(0.0, float(gsm_cal) - float(base_gsm_cal)) + 2.0 * max(0.0, float(wt2val_kl) - 0.05)


def ood_clamp_decision(
    *,
    step: int,
    cd_cal: float,
    gsm_cal: float,
    wt2val_kl: float,
    best_cd_cal: float,
    base_gsm_cal: float,
    cd_tol: float = 0.005,
    gsm_tol: float = 0.003,
    wt2_cap: float = 0.10,
    record_only_steps: Sequence[int] = (0, 4),
) -> dict[str, Any]:
    """OOD + WikiText-2 trust clamp keeping early EF settling steps record-only."""
    cd_ok = cd_cal <= (best_cd_cal + cd_tol)
    gsm_ok = gsm_cal <= (base_gsm_cal + gsm_tol)
    wt2_ok = wt2val_kl <= wt2_cap
    admissible = bool(cd_ok and gsm_ok and wt2_ok)
    if int(step) in set(record_only_steps):
        action = "RECORD_ONLY"
        should_rollback = False
    elif admissible:
        action = "SAVE_BEST" if cd_cal < best_cd_cal else "KEEP_BEST"
        should_rollback = False
    else:
        action = "ROLLBACK_OOD_OR_WT2"
        should_rollback = True
    return {
        "step": int(step),
        "cd_ok": cd_ok,
        "gsm_ok": gsm_ok,
        "wt2_ok": wt2_ok,
        "admissible": admissible,
        "action": action,
        "should_rollback": should_rollback,
        "eta_mult_after": 0.5 if should_rollback else 1.0,
    }


def _ndtri_acklam(p: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF for p in (0, 1)."""
    require(0.0 < p < 1.0, "NDTRI_RANGE", f"p must lie in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def _gram_schmidt_orthonormal_cols(mat: list[list[float]]) -> list[list[float]]:
    """Return thin QR orthonormal column basis Q (`rows x cols`) via modified Gram-Schmidt."""
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    q_cols: list[list[float]] = []
    for c in range(cols):
        v = [float(mat[r][c]) for r in range(rows)]
        for prev in q_cols:
            dot = sum(v[r] * prev[r] for r in range(rows))
            for r in range(rows):
                v[r] -= dot * prev[r]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > 1e-12:
            q_cols.append([x / norm for x in v])
    out = [[0.0] * len(q_cols) for _ in range(rows)]
    for j, col in enumerate(q_cols):
        for r in range(rows):
            out[r][j] = col[r]
    return out


def generate_plastic_phid_qmc_block_py(
    numel: int,
    n_pairs: int,
    seed: int,
    d_blk: int = QMC_BLOCK_DIM,
) -> list[list[float]]:
    """Pure-Python Plastic_PhiD_QMC generator producing `(n_pairs, numel)` blocks with L2=sqrt(d_blk)."""
    require(numel > 0 and n_pairs > 0 and d_blk >= 2, "QMC_ARGS", "invalid numel/n_pairs/d_blk")
    rng = random.Random(int(seed) & 0x7FFFFFFF)
    phi_d = plastic_ratio_float(d_blk)
    alphas = [math.pow(phi_d, -(j + 1)) for j in range(d_blk)]
    n_blocks = (numel + d_blk - 1) // d_blk
    u0 = [[rng.random() for _ in range(d_blk)] for _ in range(n_blocks)]

    # Seeded orthogonal rotation Q on R^{d_blk}
    g_mat = [[rng.gauss(0.0, 1.0) for _ in range(d_blk)] for _ in range(d_blk)]
    q_mat = _gram_schmidt_orthonormal_cols(g_mat)
    require(len(q_mat[0]) == d_blk, "QMC_RANK", "orthogonal rotation rank deficiency")

    out: list[list[float]] = []
    target_norm = math.sqrt(float(d_blk))
    for k in range(1, n_pairs + 1):
        flat: list[float] = []
        for b_idx in range(n_blocks):
            z = [
                _ndtri_acklam(min(1.0 - 1e-6, max(1e-6, (u0[b_idx][j] + float(k) * alphas[j]) % 1.0)))
                for j in range(d_blk)
            ]
            z_rot = [sum(z[i] * q_mat[i][c] for i in range(d_blk)) for c in range(d_blk)]
            norm = max(math.sqrt(sum(v * v for v in z_rot)), 1e-12)
            scale = target_norm / norm
            flat.extend(v * scale for v in z_rot)
        out.append(flat[:numel])
    return out


def ft_piwl_step_py(
    y_cur16: Sequence[int],
    scale: float,
    dw16: Sequence[float],
    ef_cur16: Sequence[float],
    codewords: Sequence[tuple[int, ...]] | None = None,
    *,
    rail_limit: int | None = None,
) -> dict[str, Any]:
    """Pure-Python 16-weight in-loop FT_PIWL step with optional rail anti-windup."""
    require(len(y_cur16) == 16 and len(dw16) == 16 and len(ef_cur16) == 16, "PIWL_LEN", "expected 16 elements")
    require(check_a16_syndrome_py(y_cur16), "PIWL_CUR_SYN", "input y_cur16 violates A_16 SECDED")
    require(scale > 0.0, "PIWL_SCALE", f"scale must be > 0, got {scale}")
    cws = codewords if codewords is not None else build_c16_codewords_py()

    w_cur = [float(y_cur16[i]) * float(scale) for i in range(16)]
    target = [w_cur[i] + float(dw16[i]) + float(ef_cur16[i]) for i in range(16)]
    x_scaled = [t / float(scale) for t in target]
    y_new = a16_nearest_py(x_scaled, cws)
    if rail_limit is not None:
        lim = abs(int(rail_limit))
        y_clamped = [max(-lim, min(lim, int(v))) for v in y_new]
        if not check_a16_syndrome_py(y_clamped):
            # Fallback to current valid codeword if clamping breaks parity
            y_clamped = [int(v) for v in y_cur16]
        y_new = y_clamped
    require(check_a16_syndrome_py(y_new), "PIWL_SYN_PY", "committed block violates A_16 SECDED")
    w_new = [float(y_new[i]) * float(scale) for i in range(16)]
    ef_new: list[float] = []
    for i in range(16):
        err = target[i] - w_new[i]
        # FT_PIWL conditional anti-windup: freeze integrator on rail saturation against same-sign error
        if rail_limit is not None:
            lim = abs(int(rail_limit))
            sat_hi = y_new[i] >= lim and err > 0.0
            sat_lo = y_new[i] <= -lim and err < 0.0
            if sat_hi or sat_lo:
                ef_new.append(float(ef_cur16[i]))
                continue
        ef_new.append(err)
    return {"y_new": y_new, "w_new": w_new, "ef_new": ef_new}


def loo_roll_estimator_py(
    rewards: Sequence[float],
    epsilons: Sequence[Sequence[float]],
    sigma: float,
) -> list[float]:
    """P223a LOO-ROLL single-eval leave-one-out ES gradient estimator (halves MSE on quadratics)."""
    n_pop = len(rewards)
    require(n_pop >= 2 and len(epsilons) == n_pop, "LOO_N", "LOO-ROLL requires n_pop >= 2 matching rewards/epsilons")
    require(sigma > 0.0, "LOO_SIGMA", f"sigma must be > 0, got {sigma}")
    dim = len(epsilons[0])
    total_r = sum(float(r) for r in rewards)
    inv_nm1 = 1.0 / float(n_pop - 1)
    scale = 1.0 / (float(sigma) * float(n_pop))
    grad = [0.0] * dim
    for i in range(n_pop):
        require(len(epsilons[i]) == dim, "LOO_DIM", "inconsistent epsilon dimension")
        r_i = float(rewards[i])
        loo_mean = (total_r - r_i) * inv_nm1
        adv = (r_i - loo_mean) * scale
        for j in range(dim):
            grad[j] += adv * float(epsilons[i][j])
    return grad


def project_nullspace_qr_py(delta_w: Sequence[Sequence[float]], x_keep: Sequence[Sequence[float]]) -> list[list[float]]:
    """Project `delta_w [m, k]` orthogonally onto ker(x_keep) via exact QR nullspace `I - U U^T`."""
    require(len(x_keep) > 0 and len(delta_w) > 0, "QR_EMPTY", "delta_w and x_keep must be non-empty")
    k_dim = len(delta_w[0])
    require(len(x_keep[0]) == k_dim, "QR_DIM", "column dimension mismatch")
    cols_mat = [[float(x_keep[r][c]) for r in range(len(x_keep))] for c in range(k_dim)]
    u_basis = _gram_schmidt_orthonormal_cols(cols_mat)  # [k_dim, r_eff]
    r_eff = len(u_basis[0]) if u_basis else 0
    out: list[list[float]] = []
    for row in delta_w:
        proj_coeffs = [sum(float(row[c]) * u_basis[c][j] for c in range(k_dim)) for j in range(r_eff)]
        out.append([
            float(row[c]) - sum(proj_coeffs[j] * u_basis[c][j] for j in range(r_eff))
            for c in range(k_dim)
        ])
    return out


def _lat_meta(mod: Any) -> dict[str, Any]:
    import torch

    m_r, k_c = int(mod.out_features), int(mod.in_features)
    g_sz = int(mod.group_size)
    scales_g = mod.scales_fp16_bits.view(torch.float16).to(torch.float32).unsqueeze(-1).contiguous()
    colscale = None if mod.colscale_fp32_bits is None else mod.colscale_fp32_bits.view(torch.float32)
    perm_in = None if mod.perm_in is None else mod.perm_in.to(torch.long)
    inv_perm = None
    if perm_in is not None:
        inv_perm = torch.empty_like(perm_in)
        inv_perm[perm_in] = torch.arange(k_c, device=perm_in.device, dtype=torch.long)
    return {
        "m": m_r,
        "k": k_c,
        "scales_g": scales_g,
        "colscale": colscale,
        "perm_in": perm_in,
        "inv_perm": inv_perm,
        "rotation": str(mod.rotation),
        "group_size": g_sz,
        "k_bits": int(mod.k_bits),
    }


class FTPiwlState:
    """In-loop +0 B discrete FT_PIWL with CPU-resident int16 `y_cur` and FP32 error-feedback `EF_l`.

    When `repack_buffers=True` (default), `commit()`, `load_snapshot_cpu()`, and `restore()` repack
    `qquot`/`qham11`/`qov_*` buffers immediately so updates persist across dequant-cache clears.
    Setting `repack_buffers=False` skips buffer repacking during search rollouts until `sync_packed_buffers()`
    is called explicitly (clearing the cache before syncing would otherwise read the older packed buffers).
    """

    def __init__(
        self,
        mod_map: dict[str, Any],
        names: Sequence[str],
        tools: dict[str, Any],
        device: Any,
        ef_init: dict[str, Any] | None = None,
        *,
        repack_buffers: bool = True,
    ) -> None:
        import torch

        from .modeling_siliquant import unpack_a16_integers

        self.mod_map = mod_map
        self.names = list(names)
        self.tools = tools
        self.device = device
        self.is_cuda = getattr(device, "type", str(device)) == "cuda"
        self.repack_buffers = bool(repack_buffers)
        self.meta = {n: _lat_meta(mod_map[n]) for n in self.names}
        self.y0_cpu: dict[str, Any] = {}
        self.y_cur_cpu: dict[str, Any] = {}
        self.ef_cpu: dict[str, Any] = {}
        for n in self.names:
            mod = mod_map[n]
            y32, syn = unpack_a16_integers(
                mod.qquot,
                mod.qham11,
                out_features=mod.out_features,
                in_features=mod.in_features,
                k_bits=mod.k_bits,
                qov_rowptr=mod.qov_rowptr,
                qov_col=mod.qov_col,
                qov_val=mod.qov_val,
                verify_syndrome=True,
            )
            require(int(syn) == 0, "PIWL_INIT_SYN", f"{syn} syndrome errors in {n}")
            y16 = y32.to(dtype=torch.int16, device="cpu")
            self.y0_cpu[n] = y16
            y_cur = y16.clone()
            if ef_init and n in ef_init:
                ef_t = ef_init[n].detach().to(device="cpu", dtype=torch.float32).clone()
            else:
                ef_t = torch.zeros((self.meta[n]["m"], self.meta[n]["k"]), device="cpu", dtype=torch.float32)
            if self.is_cuda:
                y_cur = y_cur.pin_memory()
                ef_t = ef_t.pin_memory()
            self.y_cur_cpu[n] = y_cur
            self.ef_cpu[n] = ef_t
            del y32

    def _sync_module_packed_buffers(self, name: str, y_dev_i32: Any) -> None:
        """Repack adapted `A_16` integer lattice codewords back into `SiliquantLinear` buffers."""
        import torch

        from .modeling_siliquant import pack_a16_tensor

        mod = self.mod_map[name]
        scales_fp16 = mod.scales_fp16_bits.view(torch.float16)
        colscale_f32 = mod.colscale_fp32_bits.view(torch.float32) if mod.colscale_fp32_bits is not None else None
        buffers, layer_meta = pack_a16_tensor(
            y_dev_i32,
            scales_fp16,
            group_size=mod.group_size,
            rotation=mod.rotation,
            colscale_f32=colscale_f32,
            perm_in=mod.perm_in,
            k_bits=mod.k_bits,
        )
        dev = mod.qquot.device
        mod.register_buffer("qquot", buffers["qquot"].to(device=dev))
        mod.register_buffer("qham11", buffers["qham11"].to(device=dev))
        n_ov = int(layer_meta["n_overflow"])
        mod.n_overflow = n_ov
        if n_ov > 0:
            mod.register_buffer("qov_rowptr", buffers["qov_rowptr"].to(device=dev))
            mod.register_buffer("qov_col", buffers["qov_col"].to(device=dev))
            mod.register_buffer("qov_val", buffers["qov_val"].to(device=dev))
        else:
            mod.register_buffer("qov_rowptr", None)
            mod.register_buffer("qov_col", None)
            mod.register_buffer("qov_val", None)
        mod._syndrome_verified = True

    def sync_packed_buffers(self, names: Sequence[str] | None = None) -> None:
        """Synchronize packed module buffers with current `y_cur_cpu` across `names`."""
        import torch

        target_names = self.names if names is None else list(names)
        with torch.no_grad():
            for n in target_names:
                y_dev = self.y_cur_cpu[n].to(device=self.device, dtype=torch.int32)
                self._sync_module_packed_buffers(n, y_dev)
                del y_dev

    def commit(
        self,
        names: Sequence[str],
        a0: dict[str, Any],
        b0: dict[str, Any],
        da: dict[str, Any],
        db: dict[str, Any],
    ) -> dict[str, Any]:
        """Commit accepted rank-4 LoRA ES update directly into A_16 codewords (`+0 B` sidecar)."""
        import torch

        h4 = self.tools["h4"]
        acc_dw2 = 0.0
        move2 = 0.0
        ef2 = 0.0
        flips = 0
        tot = 0
        syn = 0
        with torch.no_grad():
            for n in names:
                meta = self.meta[n]
                dw = LORA_SCALE * (db[n] @ (a0[n] + da[n]) + b0[n] @ da[n])
                y_dev = self.y_cur_cpu[n].to(device=self.device, dtype=torch.int32)
                ef_dev = self.ef_cpu[n].to(device=self.device, dtype=torch.float32)
                w_cur = y_to_w(y_dev, meta, h4)
                target = w_cur + dw + ef_dev
                x_rows = w_to_x(target, meta, h4).reshape(-1, 16)
                y_rows = y_dev.reshape(-1, 16)
                idx = ((x_rows - y_rows.float()).abs().amax(dim=1) >= 0.499).nonzero(as_tuple=True)[0]
                if int(idx.numel()) > 0:
                    y_sub = a16_nearest_torch(x_rows[idx], self.tools)
                    syn += int(check_a16_syndrome_errors(y_sub))
                    y_new_rows = y_rows.clone()
                    y_new_rows[idx] = y_sub
                    y_new32 = y_new_rows.reshape(meta["m"], meta["k"])
                    w_new = y_to_w(y_new32, meta, h4)
                    ef_new = target - w_new
                    mv = w_new - w_cur
                    move2 += float((mv * mv).sum(dtype=torch.float64).item())
                    flips += int((y_new32 != y_dev).sum().item())
                    self.y_cur_cpu[n].copy_(y_new32.to(device="cpu", dtype=torch.int16))
                    mod = self.mod_map[n]
                    if self.repack_buffers:
                        self._sync_module_packed_buffers(n, y_new32)
                    mod._cached_weight = w_new.to(torch.bfloat16)
                    mod._cached_key = (self.device, torch.bfloat16)
                else:
                    ef_new = dw + ef_dev
                self.ef_cpu[n].copy_(ef_new.to(device="cpu", dtype=torch.float32))
                acc_dw2 += float((dw * dw).sum(dtype=torch.float64).item())
                ef2 += float((ef_new * ef_new).sum(dtype=torch.float64).item())
                tot += int(y_dev.numel())
                del dw, y_dev, w_cur, ef_dev, target, x_rows, y_rows, idx, ef_new
        require(syn == 0, "PIWL_SYNDROME", f"{syn} committed blocks violate SECDED")
        return {
            "accepted_dw_fro": math.sqrt(acc_dw2),
            "snapped_move_fro": math.sqrt(move2),
            "ef_residual_fro": math.sqrt(ef2),
            "step_int_flip_frac": flips / float(max(tot, 1)),
            "committed_syndrome_errors": syn,
        }

    def snapshot_cpu(self) -> dict[str, Any]:
        max_abs = max(int(t.abs().max().item()) for t in self.y_cur_cpu.values())
        require(max_abs <= 32767, "Y_INT16_RANGE", f"max_abs={max_abs}")
        return {
            "y": {n: t.clone() for n, t in self.y_cur_cpu.items()},
            "ef": {n: t.clone() for n, t in self.ef_cpu.items()},
        }

    def load_snapshot_cpu(self, snap: dict[str, Any]) -> None:
        import torch

        h4 = self.tools["h4"]
        with torch.no_grad():
            for n in self.names:
                self.y_cur_cpu[n].copy_(snap["y"][n])
                self.ef_cpu[n].copy_(snap["ef"][n])
                y_dev = self.y_cur_cpu[n].to(device=self.device, dtype=torch.int32)
                mod = self.mod_map[n]
                if self.repack_buffers:
                    self._sync_module_packed_buffers(n, y_dev)
                mod._cached_weight = y_to_w(y_dev, self.meta[n], h4).to(torch.bfloat16)
                mod._cached_key = (self.device, torch.bfloat16)
                del y_dev

    def flip_frac(self) -> float:
        flips = 0
        tot = 0
        for n in self.names:
            flips += int((self.y_cur_cpu[n] != self.y0_cpu[n]).sum().item())
            tot += int(self.y0_cpu[n].numel())
        return flips / float(max(tot, 1))

    def restore(self) -> None:
        import torch

        h4 = self.tools["h4"]
        with torch.no_grad():
            for n in self.names:
                y0_dev = self.y0_cpu[n].to(device=self.device, dtype=torch.int32)
                self.y_cur_cpu[n].copy_(self.y0_cpu[n])
                self.ef_cpu[n].zero_()
                mod = self.mod_map[n]
                if self.repack_buffers:
                    self._sync_module_packed_buffers(n, y0_dev)
                mod._cached_weight = y_to_w(y0_dev, self.meta[n], h4).to(torch.bfloat16)
                mod._cached_key = (self.device, torch.bfloat16)
                del y0_dev


class ValveState:
    """Native continuous BF16 valve state (`RMSNorm gamma` + `q/k/v.bias`) with FP32 EF."""

    def __init__(self, model: Any, layers: Sequence[int], device: Any) -> None:
        import torch

        self.device = device
        self.modules: dict[str, Any] = {}
        self.kinds: dict[str, str] = {}
        self.param_ref: dict[str, Any] = {}
        self.v0_cpu: dict[str, Any] = {}
        self.ef: dict[str, Any] = {}
        self.rms_scales: dict[str, float] = {}
        for l_idx in layers:
            layer = model.model.layers[l_idx]
            pref = f"model.layers.{l_idx}"
            entries = [
                (f"{pref}.input_layernorm.weight", layer.input_layernorm, layer.input_layernorm.weight, "norm"),
                (
                    f"{pref}.post_attention_layernorm.weight",
                    layer.post_attention_layernorm,
                    layer.post_attention_layernorm.weight,
                    "norm",
                ),
                (f"{pref}.self_attn.q_proj.bias", layer.self_attn.q_proj, layer.self_attn.q_proj.bias, "bias"),
                (f"{pref}.self_attn.k_proj.bias", layer.self_attn.k_proj, layer.self_attn.k_proj.bias, "bias"),
                (f"{pref}.self_attn.v_proj.bias", layer.self_attn.v_proj, layer.self_attn.v_proj.bias, "bias"),
            ]
            for vn, mod, param, kind in entries:
                require(param is not None, "VALVE_NONE", f"missing parameter {vn}")
                self.modules[vn] = mod
                self.kinds[vn] = kind
                self.param_ref[vn] = param
                self.v0_cpu[vn] = param.detach().to(device="cpu", dtype=torch.bfloat16).clone()
                self.ef[vn] = torch.zeros_like(param.data, device=device, dtype=torch.float32)
                rms = float(param.detach().float().pow(2).mean().sqrt().item())
                self.rms_scales[vn] = max(rms, VALVE_RMS_FLOOR)
        self.names = list(self.param_ref.keys())

    def total_params(self) -> int:
        """Return total number of continuous scalar valve parameters."""
        return sum(int(self.param_ref[vn].numel()) for vn in self.names)

    def commit(self, dv_map: dict[str, Any]) -> dict[str, float]:
        """Commit continuous FP32 update + EF_valve onto BF16 parameters."""
        import torch

        move2 = 0.0
        ef2 = 0.0
        with torch.no_grad():
            for vn in self.names:
                p = self.param_ref[vn]
                w_cur = p.data.float()
                target = w_cur + dv_map[vn].to(device=self.device, dtype=torch.float32) + self.ef[vn]
                w_new_bf16 = target.to(torch.bfloat16)
                self.ef[vn] = target - w_new_bf16.float()
                p.data.copy_(w_new_bf16)
                mv = w_new_bf16.float() - w_cur
                move2 += float((mv * mv).sum().item())
                ef2 += float((self.ef[vn] * self.ef[vn]).sum().item())
        return {"valve_move_fro": math.sqrt(move2), "valve_ef_fro": math.sqrt(ef2)}

    def snapshot_cpu(self) -> dict[str, Any]:
        import torch

        return {
            "v": {vn: self.param_ref[vn].detach().to(device="cpu", dtype=torch.bfloat16).clone() for vn in self.names},
            "ef": {vn: self.ef[vn].detach().to(device="cpu", dtype=torch.float32).clone() for vn in self.names},
        }

    def load_snapshot_cpu(self, snap: dict[str, Any]) -> None:
        import torch

        with torch.no_grad():
            for vn in self.names:
                self.param_ref[vn].data.copy_(snap["v"][vn].to(device=self.device, dtype=torch.bfloat16))
                self.ef[vn].copy_(snap["ef"][vn].to(device=self.device, dtype=torch.float32))

    def restore(self) -> None:
        import torch

        with torch.no_grad():
            for vn in self.names:
                self.param_ref[vn].data.copy_(self.v0_cpu[vn].to(device=self.device))
                self.ef[vn].zero_()


def generate_plastic_phid_qmc_block(
    shape: tuple[int, ...],
    n_pairs: int,
    seed_val: int,
    device: Any,
    alphas_f64: Any = None,
    d_blk: int = QMC_BLOCK_DIM,
) -> Any:
    """PyTorch Plastic_PhiD_QMC generator producing `(n_pairs, *shape)` blocks with L2=sqrt(d_blk)."""
    import torch

    numel = 1
    for d in shape:
        numel *= int(d)
    n_blocks = (numel + d_blk - 1) // d_blk
    if alphas_f64 is None:
        phi_d = plastic_ratio_float(d_blk)
        alphas_f64 = torch.tensor([math.pow(phi_d, -(j + 1)) for j in range(d_blk)], device=device, dtype=torch.float64)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed_val) & 0x7FFFFFFF)
    u0 = torch.rand((1, n_blocks, d_blk), generator=gen, device=device, dtype=torch.float64)
    q_raw = torch.randn((d_blk, d_blk), generator=gen, device=device, dtype=torch.float32)
    q_mat, r_mat = torch.linalg.qr(q_raw, mode="reduced")
    signs = torch.where(torch.diag(r_mat) >= 0.0, 1.0, -1.0)
    q_orth = q_mat * signs.unsqueeze(0)
    k_idx = torch.arange(1, n_pairs + 1, device=device, dtype=torch.float64).view(n_pairs, 1, 1)
    pts = torch.remainder(u0 + k_idx * alphas_f64.view(1, 1, d_blk), 1.0).clamp(1e-6, 1.0 - 1e-6)
    z = math.sqrt(2.0) * torch.erfinv(2.0 * pts - 1.0).to(torch.float32)
    z_rot = z @ q_orth
    norms = z_rot.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    z_unit = z_rot * (math.sqrt(float(d_blk)) / norms)
    return z_unit.reshape(n_pairs, n_blocks * d_blk)[:, :numel].reshape((n_pairs, *shape)).contiguous()


def generate_plastic_phid_lora_es_noise(
    lora_names: Sequence[str],
    active_idx: Sequence[int],
    shapes_map: dict[str, tuple[int, int]],
    *,
    iter_seed: int,
    n_pairs: int,
    rank: int,
    device: Any,
    d_blk: int = QMC_BLOCK_DIM,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate paired Plastic_PhiD_QMC perturbations `(ea_map, eb_map)` for rank-r LoRA ES."""
    import torch

    phi_d = plastic_ratio_float(d_blk)
    alphas = torch.tensor([math.pow(phi_d, -(j + 1)) for j in range(d_blk)], device=device, dtype=torch.float64)
    ea_map: dict[str, Any] = {}
    eb_map: dict[str, Any] = {}
    with torch.no_grad():
        for l_idx in active_idx:
            n = lora_names[l_idx]
            m_r, k_c = shapes_map[n]
            sd_a = (iter_seed + l_idx * 9973 + 29) & 0x7FFFFFFF
            sd_b = (iter_seed + l_idx * 9973 + 100003) & 0x7FFFFFFF
            ea_map[n] = generate_plastic_phid_qmc_block((rank, k_c), n_pairs, sd_a, device, alphas, d_blk=d_blk)
            eb_map[n] = generate_plastic_phid_qmc_block((m_r, rank), n_pairs, sd_b, device, alphas, d_blk=d_blk)
    return ea_map, eb_map


def generate_valve_phid_noise(
    valve_state: ValveState,
    *,
    iter_seed: int,
    n_pairs: int,
    device: Any,
    d_blk: int = QMC_BLOCK_DIM,
) -> dict[str, Any]:
    """Generate RMS-scaled Plastic_PhiD_QMC perturbations for native BF16 continuous valves."""
    import torch

    phi_d = plastic_ratio_float(d_blk)
    alphas = torch.tensor([math.pow(phi_d, -(j + 1)) for j in range(d_blk)], device=device, dtype=torch.float64)
    ev_map: dict[str, Any] = {}
    with torch.no_grad():
        for idx, vn in enumerate(valve_state.names):
            shape = tuple(int(d) for d in valve_state.param_ref[vn].shape)
            sd_v = (iter_seed + idx * 10099 + 77711) & 0x7FFFFFFF
            raw = generate_plastic_phid_qmc_block(shape, n_pairs, sd_v, device, alphas, d_blk=d_blk)
            ev_map[vn] = raw * float(valve_state.rms_scales[vn])
    return ev_map


def project_nullspace_qr_torch(delta_w: Any, x_keep: Any) -> Any:
    """Project `delta_w [m, k]` orthogonally onto ker(x_keep [n, k]) via reduced QR."""
    import torch

    with torch.no_grad():
        q_mat, _ = torch.linalg.qr(x_keep.float().T, mode="reduced")
        dw_f = delta_w.float()
        return (dw_f - (dw_f @ q_mat) @ q_mat.T).to(delta_w.dtype)


def loo_roll_estimator_torch(rewards: Any, epsilons: Any, sigma: float) -> Any:
    """PyTorch LOO-ROLL single-evaluation ES gradient estimator."""
    import torch

    r = rewards.float()
    n_pop = int(r.shape[0])
    require(n_pop >= 2 and int(epsilons.shape[0]) == n_pop, "LOO_TORCH_N", "need >= 2 members")
    require(sigma > 0.0, "LOO_SIGMA", f"sigma must be > 0, got {sigma}")
    r_tot = r.sum()
    loo_mean = (r_tot - r) / float(n_pop - 1)
    weights = (r - loo_mean) / (float(sigma) * float(n_pop))
    view_shape = (n_pop,) + (1,) * (epsilons.ndim - 1)
    return (epsilons.float() * weights.view(view_shape)).sum(dim=0)
