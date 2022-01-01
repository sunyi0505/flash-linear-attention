# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Ascend fused recurrent Triadic GDN.

The stock kernel keeps a resident ``[BE, BK, BV]`` fp32 state. ``BV`` stays at
least 8, so an ``E=16, K=256`` block is several ``[16, 256, 8]`` copies and
does not fit in UB. Each V column is an independent ``[E, K]``
state, so this kernel keeps that slice as a 2D tile.

Five fp32 copies of that tile (state, joint key, joint query, and both
products) have to stay under 75% of the device UB. The spill kernel also
keeps ``kk·qq`` and the decay broadcast live, so its panels are sized for
seven copies. When the full tile does not
fit, or a ragged store would unroll more than ``_MAX_BE_TILE`` rows, ``E`` and
then ``K`` are split. Each spilled step is its own launch: the launch reads
only the state stored by the previous launch, never a store it just issued.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.triadic_gdn.fused_recurrent import fused_recurrent_triadic_gdn_fwd
from fla.ops.utils.op import exp
from fla.utils import ascend_compile_kwargs, input_guard
from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM, get_ub_manager

_UB_SAFETY = 0.75
# b_h, b_kk, b_qq, and the two products h*kk / h*qq.
_RESIDENT_COPIES = 5
# Spill also keeps kk·qq and the exp(g) broadcast beside those five.
_SPILL_COPIES = 7
# Resident stores and the ragged spill path unroll at most this many columns.
_MAX_BK_TILE = 256
# Ragged E tiles unroll one row at a time. Keep that unroll bounded.
_MAX_BE_TILE = 128


def _tile_bytes(be: int, bk: int, copies: int) -> int:
    return be * bk * 4 * copies


def _select_state_tiles(be: int, bk: int, *, exact: bool) -> tuple[int, int, bool]:
    """Pick ``(BE_TILE, BK_TILE, spill)``.

    The resident kernel keeps the whole padded state in UB. A ragged final-state
    store unrolls one row per ``BE`` lane, so a non-exact tile taller than
    ``_MAX_BE_TILE`` spills instead. Otherwise shrink ``K`` down to a row that
    fits, then take the tallest ``E`` tile that still fits beside it.
    ``spill`` is false only when the resident tile is the full padded state.
    """
    budget = int(get_ub_manager().ub_capacity_bytes * _UB_SAFETY)
    if _tile_bytes(be, bk, _RESIDENT_COPIES) <= budget and bk <= _MAX_BK_TILE and (exact or be <= _MAX_BE_TILE):
        return be, bk, False
    bk_tile = min(bk, _MAX_BK_TILE)
    while bk_tile > 1 and _tile_bytes(1, bk_tile, _SPILL_COPIES) > budget:
        bk_tile //= 2
    be_tile = min(be, _MAX_BE_TILE)
    while be_tile > 1 and _tile_bytes(be_tile, bk_tile, _SPILL_COPIES) > budget:
        be_tile //= 2
    return be_tile, bk_tile, True


def _seed_state(
    like: torch.Tensor,
    n: int,
    h: int,
    e: int,
    k: int,
    v: int,
    initial_state: torch.Tensor | None,
) -> torch.Tensor:
    state = like.new_empty(n, h, e, k, v, dtype=torch.float32)
    if initial_state is None:
        state.zero_()
    else:
        # Resident loads cast in the kernel. The spill path copies on the host.
        state.copy_(initial_state.to(dtype=torch.float32))
    return state


@triton.jit
def _store_live_cols(ptr, row, o_k, K: tl.constexpr, V: tl.constexpr):
    """Store ``row[0:K]`` with stride ``V``.

    Masked stores still form addresses for ``k >= K``, and those land on the next
    row. Chunks below are compile-time prefixes of ``[0, K)``, so every lane is
    in range. Padded lanes are not stored. ``K <= 256``.
    """
    for group in tl.static_range(8):
        if (group + 1) * 32 <= K:
            cols = group * 32 + tl.arange(0, 32)
            vals = tl.gather(row, cols, axis=0)
            tl.store(ptr + cols * V, vals.to(ptr.dtype.element_ty))
    for i_k in tl.static_range(32):
        col = (K // 32) * 32 + i_k
        if col < K:
            val = tl.sum(tl.where(o_k == col, row, 0.0))
            tl.store(ptr + col * V, val.to(ptr.dtype.element_ty))


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'task_offset'])
def fused_recurrent_triadic_gdn_fwd_kernel_npu(
    q,
    k,
    v,
    k2,
    q2,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    scale,
    T,
    task_offset,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    BK: tl.constexpr,
    BE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    # Live columns are stored in 32-wide chunks, eight of which cover K <= 256.
    tl.static_assert(BK <= 256)
    tl.static_assert(K <= BK)
    tl.static_assert(E <= BE)
    pid = tl.program_id(0).to(tl.int64) + task_offset
    i_v = pid % V
    i_nh = pid // V
    i_n, i_h = i_nh // H, i_nh % H

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n * T
    o_e = tl.arange(0, BE)
    o_k = tl.arange(0, BK)
    mask_e = o_e < E
    mask_k = o_k < K
    mask_h = mask_e[:, None] & mask_k[None, :]

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * H + i_h) * V + i_v
    p_k2 = k2 + (bos * H + i_h) * E + o_e
    p_q2 = q2 + (bos * H + i_h) * E + o_e
    p_g = g + (bos * H + i_h) * E + o_e
    p_beta = beta + bos * H + i_h
    p_o = o + (bos * H + i_h) * V + i_v

    b_h = tl.zeros([BE, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        # Masked 2D loads that index past E or K fault on Ascend and come back as NaN.
        # Clamp onto the live rectangle, then drop the padded lanes.
        e_idx = tl.minimum(o_e, E - 1)
        k_idx = tl.minimum(o_k, K - 1)
        p_h0 = h0 + i_nh * E * K * V + e_idx[:, None] * K * V + k_idx[None, :] * V + i_v
        b_h = tl.where(mask_h, tl.load(p_h0).to(tl.float32), 0.0)

    for _ in tl.range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32) * scale
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v).to(tl.float32)
        b_k2 = tl.load(p_k2, mask=mask_e, other=0).to(tl.float32)
        b_q2 = tl.load(p_q2, mask=mask_e, other=0).to(tl.float32)
        b_g = tl.load(p_g, mask=mask_e, other=0).to(tl.float32)
        b_beta = tl.load(p_beta).to(tl.float32)

        b_h = b_h * exp(b_g)[:, None]
        b_kk = b_k2[:, None] * b_k[None, :]
        b_v = b_beta * (b_v - tl.sum(b_h * b_kk))
        b_h = b_h + b_kk * b_v
        b_qq = b_q2[:, None] * b_q[None, :]
        b_o = tl.sum(b_h * b_qq)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty))

        p_q += H * K
        p_k += H * K
        p_v += H * V
        p_k2 += H * E
        p_q2 += H * E
        p_g += H * E
        p_beta += H
        p_o += H * V

    if STORE_FINAL_STATE:
        if E == BE and K == BK:
            p_ht = ht + i_nh * E * K * V + o_e[:, None] * K * V + o_k[None, :] * V + i_v
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty))
        else:
            # No masked 2D store: padded columns address the next row.
            for i_e in tl.static_range(BE):
                if i_e < E:
                    row = tl.sum(tl.where(o_e[:, None] == i_e, b_h, 0.0), 0)
                    _store_live_cols(ht + i_nh * E * K * V + i_e * K * V + i_v, row, o_k, K, V)


@triton.jit
def _load_state_tile(
    state,
    i_nh,
    i_v,
    e0,
    k0,
    o_e,
    o_k,
    E: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BE_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    RECT: tl.constexpr,
):
    """Load one ``[BE_TILE, BK_TILE]`` state tile. Out-of-range lanes are zero."""
    interior = RECT
    if not RECT:
        if e0 + BE_TILE <= E:
            if k0 + BK_TILE <= K:
                interior = True
    if interior:
        p = state + i_nh * E * K * V + (e0 + o_e)[:, None] * K * V + (k0 + o_k)[None, :] * V + i_v
        return tl.load(p).to(tl.float32)
    e_global = e0 + o_e
    k_global = k0 + o_k
    mask = (e_global < E)[:, None] & (k_global < K)[None, :]
    e_idx = tl.minimum(e_global, tl.maximum(E - 1, 0))
    k_idx = tl.minimum(k_global, tl.maximum(K - 1, 0))
    p = state + i_nh * E * K * V + e_idx[:, None] * K * V + k_idx[None, :] * V + i_v
    return tl.where(mask, tl.load(p).to(tl.float32), 0.0)


@triton.jit
def _store_state_tile(
    state,
    b_h,
    i_nh,
    i_v,
    e0,
    k0,
    o_e,
    o_k,
    E: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BE_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    K_EDGE: tl.constexpr,
    RECT: tl.constexpr,
):
    """Store one state tile. Partial edges store only live rows and columns."""
    base = state + i_nh * E * K * V + i_v
    if RECT:
        p = base + (e0 + o_e)[:, None] * K * V + (k0 + o_k)[None, :] * V
        tl.store(p, b_h.to(p.dtype.element_ty))
    elif e0 + BE_TILE <= E:
        if k0 + BK_TILE <= K:
            p = base + (e0 + o_e)[:, None] * K * V + (k0 + o_k)[None, :] * V
            tl.store(p, b_h.to(p.dtype.element_ty))
        else:
            for i_e in tl.static_range(BE_TILE):
                row = tl.sum(tl.where(o_e[:, None] == i_e, b_h, 0.0), 0)
                _store_live_cols(base + (e0 + i_e) * K * V + k0 * V, row, o_k, K_EDGE, V)
    else:
        for i_e in tl.static_range(BE_TILE):
            if e0 + i_e < E:
                row = tl.sum(tl.where(o_e[:, None] == i_e, b_h, 0.0), 0)
                ptr = base + (e0 + i_e) * K * V + k0 * V
                if k0 + BK_TILE <= K:
                    tl.store(ptr + o_k * V, row.to(ptr.dtype.element_ty))
                else:
                    _store_live_cols(ptr, row, o_k, K_EDGE, V)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'task_offset', 'time_idx'])
def fused_recurrent_triadic_gdn_fwd_kernel_npu_tiled(
    q,
    k,
    v,
    k2,
    q2,
    g,
    beta,
    o,
    state,
    cu_seqlens,
    scale,
    T,
    task_offset,
    time_idx,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    BK_TILE: tl.constexpr,
    BE_TILE: tl.constexpr,
    NE: tl.constexpr,
    NK: tl.constexpr,
    K_EDGE: tl.constexpr,
    RECT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """One recurrent step over UB-sized ``[BE_TILE, BK_TILE]`` panels.

    The delta couples every row, so the step reduces every decayed panel before
    writing the rank-1 update. Both passes load the state left by the previous
    launch. A store issued here is not read again until the next launch: on
    Ascend, reloading a just-stored global tile can return the pre-store value.
    """
    tl.static_assert(BK_TILE <= 256)
    tl.static_assert(BE_TILE >= 1)
    tl.static_assert(BE_TILE <= 128)
    pid = tl.program_id(0).to(tl.int64) + task_offset
    i_v = pid % V
    i_nh = pid // V
    i_n, i_h = i_nh // H, i_nh % H

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seqlen = eos - bos
    else:
        bos, seqlen = i_n * T, T
    if time_idx < seqlen:
        step = bos + time_idx
        o_e = tl.arange(0, BE_TILE)
        o_k = tl.arange(0, BK_TILE)

        p_q = q + (step * H + i_h) * K + o_k
        p_k = k + (step * H + i_h) * K + o_k
        p_v = v + (step * H + i_h) * V + i_v
        p_k2 = k2 + (step * H + i_h) * E + o_e
        p_q2 = q2 + (step * H + i_h) * E + o_e
        p_g = g + (step * H + i_h) * E + o_e
        p_beta = beta + step * H + i_h
        p_o = o + (step * H + i_h) * V + i_v

        b_v = tl.load(p_v).to(tl.float32)
        b_beta = tl.load(p_beta).to(tl.float32)
        # Output uses the decayed state plus the rank-1 term, so it does not
        # need the updated panels. sum(kk * qq) = (k2 · q2) (k · q).
        acc = 0.0
        acc_o = 0.0
        dot_kq = 0.0
        for i_e in tl.range(0, NE):
            e0 = i_e * BE_TILE
            mask_e = e0 + o_e < E
            b_k2 = tl.load(p_k2 + e0, mask=mask_e, other=0).to(tl.float32)
            b_q2 = tl.load(p_q2 + e0, mask=mask_e, other=0).to(tl.float32)
            b_g = tl.load(p_g + e0, mask=mask_e, other=0).to(tl.float32)
            for i_k in tl.range(0, NK):
                k0 = i_k * BK_TILE
                mask_k = (k0 + o_k) < K
                b_k = tl.load(p_k + k0, mask=mask_k, other=0).to(tl.float32)
                b_q = tl.load(p_q + k0, mask=mask_k, other=0).to(tl.float32) * scale
                b_h = _load_state_tile(
                    state, i_nh, i_v, e0, k0, o_e, o_k, E, K, V, BE_TILE, BK_TILE, RECT,
                )
                b_h = b_h * exp(b_g)[:, None]
                b_kk = b_k2[:, None] * b_k[None, :]
                b_qq = b_q2[:, None] * b_q[None, :]
                acc += tl.sum(b_h * b_kk)
                acc_o += tl.sum(b_h * b_qq)
                dot_kq += tl.sum(b_kk * b_qq)
        b_v = b_beta * (b_v - acc)
        tl.store(p_o, (acc_o + b_v * dot_kq).to(p_o.dtype.element_ty))

        for i_e in tl.range(0, NE):
            e0 = i_e * BE_TILE
            mask_e = e0 + o_e < E
            b_k2 = tl.load(p_k2 + e0, mask=mask_e, other=0).to(tl.float32)
            b_g = tl.load(p_g + e0, mask=mask_e, other=0).to(tl.float32)
            for i_k in tl.range(0, NK):
                k0 = i_k * BK_TILE
                b_k = tl.load(p_k + k0, mask=(k0 + o_k) < K, other=0).to(tl.float32)
                b_h = _load_state_tile(
                    state, i_nh, i_v, e0, k0, o_e, o_k, E, K, V, BE_TILE, BK_TILE, RECT,
                )
                b_h = b_h * exp(b_g)[:, None]
                b_h = b_h + (b_k2[:, None] * b_k[None, :]) * b_v
                _store_state_tile(
                    state, b_h, i_nh, i_v, e0, k0, o_e, o_k, E, K, V, BE_TILE, BK_TILE, K_EDGE, RECT,
                )


def fused_recurrent_triadic_gdn_fwd_verifier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[bool, str | None]:
    del scale, output_final_state
    tensors = [q, k, v, k2, q2, g, beta]
    if initial_state is not None:
        tensors.append(initial_state)
    if cu_seqlens is not None:
        tensors.append(cu_seqlens)
    if any(not isinstance(t, torch.Tensor) or t.device.type != 'npu' for t in tensors):
        return False, 'triadic_gdn Ascend recurrent requires NPU tensors'
    return True, None


@register(
    fused_recurrent_triadic_gdn_fwd,
    backend=TritonAscendBackend,
    verifier=fused_recurrent_triadic_gdn_fwd_verifier,
)
@input_guard
def fused_recurrent_triadic_gdn_fwd_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    o = torch.empty_like(v)
    if E < 1 or K < 1:
        o.zero_()
        final_state = _seed_state(q, N, H, E, K, V, initial_state) if output_final_state else None
        return o, final_state

    BE = triton.next_power_of_2(E)
    BK = triton.next_power_of_2(K)
    be_tile, bk_tile, spill = _select_state_tiles(BE, BK, exact=(E == BE and K == BK))
    task_num = N * H * V
    compile_kwargs = ascend_compile_kwargs()
    if not spill:
        final_state = q.new_empty(N, H, E, K, V, dtype=torch.float32) if output_final_state else None
        kwargs = dict(
            q=q,
            k=k,
            v=v,
            k2=k2,
            q2=q2,
            g=g,
            beta=beta,
            o=o,
            h0=initial_state,
            ht=final_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
            T=T,
            H=H,
            K=K,
            V=V,
            E=E,
            BK=BK,
            BE=BE,
            **compile_kwargs,
        )
        kernel = fused_recurrent_triadic_gdn_fwd_kernel_npu
        for task_offset in range(0, task_num, ASCEND_MAX_GRID_DIM):
            count = min(ASCEND_MAX_GRID_DIM, task_num - task_offset)
            kernel[(count,)](task_offset=task_offset, **kwargs)
    else:
        # The whole [E, K] state does not fit in UB. Keep it in global memory and
        # step through the panels selected above. Empty sequences stay at the seed.
        # One launch per step: the next launch reads this launch's stores only
        # after the runtime has finished them.
        final_state = _seed_state(q, N, H, E, K, V, initial_state)
        k_last = K % bk_tile
        if cu_seqlens is None:
            n_steps = T
        elif N == 0:
            n_steps = 0
        else:
            n_steps = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        kwargs = dict(
            q=q,
            k=k,
            v=v,
            k2=k2,
            q2=q2,
            g=g,
            beta=beta,
            o=o,
            state=final_state,
            cu_seqlens=cu_seqlens,
            scale=scale,
            T=T,
            H=H,
            K=K,
            V=V,
            E=E,
            BK_TILE=bk_tile,
            BE_TILE=be_tile,
            NE=triton.cdiv(E, be_tile),
            NK=triton.cdiv(K, bk_tile),
            K_EDGE=k_last if k_last != 0 else bk_tile,
            RECT=(E % be_tile == 0) and (K % bk_tile == 0),
            **compile_kwargs,
        )
        kernel = fused_recurrent_triadic_gdn_fwd_kernel_npu_tiled
        for time_idx in range(n_steps):
            for task_offset in range(0, task_num, ASCEND_MAX_GRID_DIM):
                count = min(ASCEND_MAX_GRID_DIM, task_num - task_offset)
                kernel[(count,)](task_offset=task_offset, time_idx=time_idx, **kwargs)
    return o, final_state if output_final_state else None
