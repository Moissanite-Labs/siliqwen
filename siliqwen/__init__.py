"""SiliQwen 3.0: 0-bpw k_bias + H_8 x Had.16.3 KV cache, Sloane Had.16.3 + U-1, MXFP8, SECDED, IRIS, & SiliQwen stack."""

from __future__ import annotations

from typing import Any

from ._validation import SiliQwenError, require
from .canonical_reduce import canonical_tree_dot_f32, canonical_tree_rmsnorm_f32, canonical_tree_sum_f32
from .es_piwl import (
    cal_selection_score,
    coarse_kl_top_tail_py,
    eta_schedule,
    ft_piwl_step_py,
    generate_plastic_phid_qmc_block_py,
    loo_roll_estimator_py,
    mixed_flagship_fitness,
    ood_clamp_decision,
    plastic_ratio_float,
    project_nullspace_qr_py,
)
from .gauges import verify_gauge_group_algebra_py
from .hoist import verify_prefix_hoist_equivalence_py
from .mxfp8 import compute_l0_l27_cliff_bpw_stats, quantize_dequant_mxfp8_block32_py
from .quant import (
    a16_nearest_py,
    build_c16_codewords_py,
    check_a16_syndrome_py,
    make_quad_lpt_perm_py,
    make_quad_snake_perm_py,
    quantize_a16_group_ball_py,
)
from .sililoop import (
    EXPERIMENTAL_STATUS as SILILOOP_EXPERIMENTAL_STATUS,
    SiliLoopConfig,
    check_loop_contraction_py,
    g3_noise_amplification,
    sililoop_param_budget,
)
from .specdec import fp16_vs_bf16_ulp_at_magnitude, simulate_fail_fast_speculative_py
from .v2_u1 import (
    block_h4_matrix_q,
    evaluate_v2_verdict,
    had163_matrix_q,
    iris_accum_word_py,
    iris_finalize_fmix32_py,
    iris_fmix32_py,
    render_v2_report,
    secded72_decode_heal_u64,
    secded72_encode_u64,
    verify_bos_sequences,
    verify_orthogonal_q,
)
from .verify_v2 import SiliQwen2VerifyPreloadError, validate_slqw_header_and_metadata, verify_release_bundle_pre_load
from .v3_kv import (
    EXPECTED_CONFIG_PARITY as V3_EXPECTED_CONFIG_PARITY,
    compute_qwen2_v3_arena_bytes,
    prove_h8_had163_and_kbias_exact_q,
    prove_kv_bpw_and_arena_exact_q,
    verify_bartleby_config_parity,
    verify_bundle as verify_v3_bundle,
    verify_slqw_container as verify_v3_slqw_container,
)

__version__ = "3.0.0"

__all__ = [
    "__version__",
    "SiliQwenError",
    "require",
    "canonical_tree_sum_f32",
    "canonical_tree_dot_f32",
    "canonical_tree_rmsnorm_f32",
    "check_a16_syndrome_py",
    "build_c16_codewords_py",
    "a16_nearest_py",
    "quantize_a16_group_ball_py",
    "make_quad_lpt_perm_py",
    "make_quad_snake_perm_py",
    "quantize_dequant_mxfp8_block32_py",
    "compute_l0_l27_cliff_bpw_stats",
    "verify_gauge_group_algebra_py",
    "verify_prefix_hoist_equivalence_py",
    "plastic_ratio_float",
    "eta_schedule",
    "coarse_kl_top_tail_py",
    "mixed_flagship_fitness",
    "cal_selection_score",
    "ood_clamp_decision",
    "generate_plastic_phid_qmc_block_py",
    "ft_piwl_step_py",
    "loo_roll_estimator_py",
    "project_nullspace_qr_py",
    "fp16_vs_bf16_ulp_at_magnitude",
    "simulate_fail_fast_speculative_py",
    "SILILOOP_EXPERIMENTAL_STATUS",
    "SiliLoopConfig",
    "g3_noise_amplification",
    "sililoop_param_budget",
    "check_loop_contraction_py",
    "had163_matrix_q",
    "block_h4_matrix_q",
    "verify_orthogonal_q",
    "secded72_encode_u64",
    "secded72_decode_heal_u64",
    "iris_fmix32_py",
    "iris_accum_word_py",
    "iris_finalize_fmix32_py",
    "verify_bos_sequences",
    "evaluate_v2_verdict",
    "render_v2_report",
    "SiliQwen2VerifyPreloadError",
    "validate_slqw_header_and_metadata",
    "verify_release_bundle_pre_load",
    "V3_EXPECTED_CONFIG_PARITY",
    "compute_qwen2_v3_arena_bytes",
    "prove_h8_had163_and_kbias_exact_q",
    "prove_kv_bpw_and_arena_exact_q",
    "verify_bartleby_config_parity",
    "verify_v3_bundle",
    "verify_v3_slqw_container",
    "SiliquantConfig",
    "SiliquantForCausalLM",
    "SiliquantLinear",
    "SiliquantMXFP8Linear",
]

_LAZY_MODELING_EXPORTS = {
    "SiliquantConfig": (".configuration_siliquant", "SiliquantConfig"),
    "SiliquantForCausalLM": (".modeling_siliquant", "SiliquantForCausalLM"),
    "SiliquantLinear": (".modeling_siliquant", "SiliquantLinear"),
    "SiliquantMXFP8Linear": (".modeling_siliquant", "SiliquantMXFP8Linear"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MODELING_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_MODELING_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
