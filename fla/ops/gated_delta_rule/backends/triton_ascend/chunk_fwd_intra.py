# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""chunk_gated_delta_rule_fwd_intra adapted for triton-ascend on Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
from fla.ops.utils import prepare_chunk_indices, solve_tril
from fla.ops.utils.op import exp2
from fla.ops.utils.triton_ascend.solve_tril import (
    _launch_solve_tril_kernel,
    _merge_16x16_to_64x64_inverse_tile_npu,
    solve_tril_16x16_kernel_npu,
)
from fla.utils import ascend_compile_kwargs, input_guard, is_ascend_950
from fla.utils.ascend_ub_manager import get_npu_properties


@triton.jit(do_not_specialize=['T', 'task_num', 'num_core'])
def merge_wy_fwd_kernel(
    k, v, beta, g, raw, diagonal, A, w, u, T, task_num, num_core,
    H: tl.constexpr, BT: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
):
    rows = tl.arange(0, BT)
    for task in tl.range(tl.program_id(0), task_num, num_core):
        chunk = (task // H).to(tl.int64)
        head = (task % H).to(tl.int64)
        tokens = chunk * BT + rows
        matrix_offsets = (tokens[:, None] * H + head) * BT + rows[None, :]
        # Merge leaves the block-upper triangle unwritten. Store zeros in A's dtype
        # before the reload, or those lanes stay uninitialized.
        upper_blocks = rows[:, None] // 16 < rows[None, :] // 16
        tl.store(
            A + matrix_offsets,
            tl.zeros([BT, BT], dtype=tl.float32).to(A.dtype.element_ty),
            upper_blocks,
        )
        _merge_16x16_to_64x64_inverse_tile_npu(
            A=raw, Ai=A, Ad=diagonal, cu_seqlens=None, chunk_indices=None,
            T=T, H=H, BT=BT, IS_VARLEN=False, i_t=chunk, i_bh=head,
        )
        # complete the rounded inverse stores before WY reads them in the same program.
        tl.debug_barrier()
        inverse = tl.load(A + matrix_offsets)
        gate_offsets = tokens * H + head
        betas = tl.load(beta + gate_offsets)
        gates = exp2(tl.load(g + gate_offsets).to(tl.float32))
        for slab in range(tl.cdiv(V, BV)):
            cols = slab * BV + tl.arange(0, BV)
            offsets = (tokens[:, None] * H + head) * V + cols[None, :]
            values = tl.load(v + offsets)
            weighted = (values * betas[:, None]).to(values.dtype)
            output = tl.dot(inverse, weighted, allow_tf32=False)
            tl.store(u + offsets, output.to(u.dtype.element_ty))
        for slab in range(tl.cdiv(K, BK)):
            cols = slab * BK + tl.arange(0, BK)
            offsets = (tokens[:, None] * H + head) * K + cols[None, :]
            keys = tl.load(k + offsets)
            weighted = keys * betas[:, None]
            weighted = weighted * gates[:, None]
            output = tl.dot(inverse, weighted.to(keys.dtype), allow_tf32=False)
            tl.store(w + offsets, output.to(w.dtype.element_ty))


def _merge_wy_fwd(k, v, beta, g, raw):
    # Same head index is the key head and the value head. Anything else uses solve_tril + WY.
    B, T, H, K = k.shape
    V = v.shape[-1]
    if (
        beta is None or g is None or B != 1 or v.shape != (B, T, H, V) or K != V
        or triton.next_power_of_2(K) != K or raw.shape != (B, T, H, 64)
        or beta.shape != (B, T, H) or g.shape != (B, T, H)
    ):
        return None
    diagonal = torch.empty((1, T, H, 16), device=k.device, dtype=torch.float32)
    _launch_solve_tril_kernel(
        solve_tril_16x16_kernel_npu,
        NT=T // 64,
        bh_total=H,
        sub_chunks=4,
        kernel_kwargs=dict(
            A=raw, Ai=diagonal, cu_seqlens=None, chunk_indices=None, T=T,
            H=H, BT=64, IS_VARLEN=False, NT_OFFSET=0, BH_OFFSET=0,
        ),
    )
    A = torch.empty_like(raw, dtype=k.dtype)
    w, u = torch.empty_like(k), torch.empty_like(v)
    num_core = get_npu_properties()['num_aicore']
    merge_wy_fwd_kernel[(num_core,)](
        k, v, beta, g, raw, diagonal, A, w, u, T, (T // 64) * H, num_core,
        H=H, BT=64, K=K, V=V, BK=K, BV=V,
        **ascend_compile_kwargs(),
    )
    return w, u, A


@register(chunk_gated_delta_rule_fwd_intra, backend=TritonAscendBackend)
@input_guard
def chunk_gated_delta_rule_fwd_intra_npu(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if chunk_size not in (16, 32, 64):
        raise ValueError(f'`chunk_size` must be 16, 32, or 64, got {chunk_size}.')

    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    # keep the Gram and diagonal solve separate to bound UB and preserve SIMT scheduling.
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=BT,
        output_dtype=torch.float32,
    )
    # replay already amortizes launches and favors the separate pipelines.
    if (
        is_ascend_950 and cu_seqlens is None and BT == 64 and k.shape[0] == 1
        and 512 <= k.shape[1] <= 1024 and k.shape[1] % 64 == 0
        and k.shape == v.shape and k.shape[-1] == 128
        and k.dtype == v.dtype == torch.bfloat16 and g is not None and beta is not None
        and g.shape == beta.shape == k.shape[:3]
        and not torch.npu.is_current_stream_capturing()
    ):
        merged = _merge_wy_fwd(k, v, beta, g, A)
        if merged is not None:
            return merged
    A = solve_tril(
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=k.dtype,
    )
    w, u = chunk_gated_delta_rule_fwd_wy(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return w, u, A
