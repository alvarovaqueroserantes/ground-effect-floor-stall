"""Fixed-size float64 Triton solve/inverse kernel for the experimental IMM CUDA path."""

# ruff: noqa: PLR0917

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton


@triton.jit
def _weighted_grams(
    d_ptr,
    stiff_ptr,
    secant_ptr,
    tangent_ptr,
    gr_ptr,
    dforce_ptr,
    output_ptr,
    BLOCK: tl.constexpr,
    CORNERS: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    j = tl.arange(0, BLOCK)
    corner = tl.arange(0, CORNERS)
    di = tl.load(
        d_ptr + corner[None, None, :] * 7 + i[:, None, None],
        (corner[None, None, :] < 4) & (i[:, None, None] < 7),
        0.0,
    )
    dj = tl.load(
        d_ptr + corner[None, None, :] * 7 + j[None, :, None],
        (corner[None, None, :] < 4) & (j[None, :, None] < 7),
        0.0,
    )
    stiff = tl.load(stiff_ptr + corner, corner < 4, 0.0)
    secant = tl.load(secant_ptr + corner, corner < 4, 0.0)
    tangent = tl.load(tangent_ptr + corner, corner < 4, 0.0)
    kmat = tl.sum(di * dj * stiff[None, None, :], axis=2)
    rmat = tl.sum(di * dj * secant[None, None, :], axis=2)
    rtan = tl.sum(di * dj * tangent[None, None, :], axis=2)

    gi = tl.load(
        gr_ptr + corner[None, None, :] * 7 + i[:, None, None],
        (corner[None, None, :] < 3) & (i[:, None, None] < 7),
        0.0,
    )
    gj = tl.load(
        gr_ptr + corner[None, None, :] * 7 + j[None, :, None],
        (corner[None, None, :] < 3) & (j[None, :, None] < 7),
        0.0,
    )
    dforce = tl.load(dforce_ptr + corner, corner < 3, 0.0)
    fq = -tl.sum(gi * gj * dforce[None, None, :], axis=2)

    mask = (i[:, None] < 7) & (j[None, :] < 7)
    tl.store(output_ptr + i[:, None] * 7 + j[None, :], kmat, mask)
    tl.store(output_ptr + 49 + i[:, None] * 7 + j[None, :], rmat, mask)
    tl.store(output_ptr + 98 + i[:, None] * 7 + j[None, :], rtan, mask)
    tl.store(output_ptr + 147 + i[:, None] * 7 + j[None, :], fq, mask)


@triton.jit
def _ldlt_status(matrix_ptr, status_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    lower = tl.zeros((BLOCK, BLOCK), tl.float64)
    diagonal = tl.zeros((BLOCK,), tl.float64)
    failed = tl.full((), 0, tl.int32)

    for pivot in tl.static_range(N):
        # LDLᵀ stores only the strict lower triangle; L has an implicit unit diagonal.
        pivot_row = tl.sum(tl.where(row[:, None] == pivot, lower, 0.0), axis=0) + (col == pivot).to(tl.float64)
        prior_energy = tl.sum(tl.where(col < pivot, pivot_row * pivot_row * diagonal, 0.0), axis=0)
        matrix_diag = tl.load(matrix_ptr + pivot * N + pivot)
        pivot_value = matrix_diag - prior_energy
        good = pivot_value > 0.0
        failed = tl.maximum(failed, (~good).to(tl.int32))
        safe_pivot = tl.where(good, pivot_value, 1.0)
        diagonal = tl.where(row == pivot, pivot_value, diagonal)

        column_values = tl.load(matrix_ptr + row * N + pivot, row < N, 0.0)
        prior_cross = tl.sum(
            tl.where(col[None, :] < pivot, lower * pivot_row[None, :] * diagonal[None, :], 0.0), axis=1
        )
        l_column = (column_values - prior_cross) / safe_pivot
        lower = tl.where((row[:, None] > pivot) & (col[None, :] == pivot), l_column[:, None], lower)
    tl.store(status_ptr, failed)


@triton_op("adtfs::fused_imm_weighted_grams", mutates_args={})
def fused_imm_weighted_grams(
    d: Tensor, stiff: Tensor, secant: Tensor, tangent: Tensor, gr: Tensor, dforce: Tensor
) -> Tensor:
    """Fuse four fixed 7x7 weighted Gram matrices used by one IMM Newton iterate."""
    if d.shape != (4, 7) or gr.shape != (3, 7):
        raise ValueError("expected suspension (4, 7) and region (3, 7) geometry")
    result = torch.empty((4, 7, 7), dtype=d.dtype, device=d.device)
    wrap_triton(_weighted_grams)[(1,)](d, stiff, secant, tangent, gr, dforce, result, 8, 4)
    return result


@triton_op("adtfs::fixed14_ldlt_status", mutates_args={})
def fixed14_ldlt_status(matrix: Tensor) -> Tensor:
    """Return 0 iff a symmetric 14x14 matrix has positive LDLᵀ pivots."""
    if matrix.shape != (14, 14) or matrix.dtype != torch.float64:
        raise ValueError("fixed14_ldlt_status requires a 14x14 float64 matrix")
    status = torch.empty((), dtype=torch.int32, device=matrix.device)
    wrap_triton(_ldlt_status)[(1,)](matrix, status, 14, 16)
    return status


@triton.jit
def _schur_solve(
    matrix_ptr,
    rhs_ptr,
    inverse_ptr,
    solution_ptr,
    status_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    col = tl.arange(0, WIDTH)
    inner = tl.arange(0, BLOCK)
    # The Newton matrix has block form [[I, B], [C, D]], with diagonal B.
    # Solve through the 7x7 Schur complement S = D - C B.
    bdiag = tl.load(matrix_ptr + row * N + (7 + row), row < 7, 0.0)
    bdiag_cols = tl.load(matrix_ptr + col * N + (7 + col), col < 7, 0.0)
    cmat = tl.load(
        matrix_ptr + (7 + row[:, None]) * N + col[None, :],
        (row[:, None] < 7) & (col[None, :] < 7),
        0.0,
    )
    dmat = tl.load(
        matrix_ptr + (7 + row[:, None]) * N + (7 + col[None, :]), (row[:, None] < 7) & (col[None, :] < 7), 0.0
    )
    c_product = tl.load(
        matrix_ptr + (7 + row[:, None]) * N + inner[None, :],
        (row[:, None] < 7) & (inner[None, :] < 7),
        0.0,
    )
    schur = dmat - cmat * bdiag_cols[None, :]
    rhs_top = tl.load(rhs_ptr + row, row < 7, 0.0)
    rhs_top_cols = tl.load(rhs_ptr + col, col < 7, 0.0)
    rhs_bottom = tl.load(rhs_ptr + 7 + row, row < 7, 0.0)
    reduced_rhs = rhs_bottom - tl.sum(cmat * rhs_top_cols[None, :], axis=1)
    identity = ((col[None, :] >= 7) & (col[None, :] < 14) & (col[None, :] - 7 == row[:, None])).to(tl.float64)
    augmented = tl.where(col[None, :] < 7, schur, tl.where(col[None, :] < 14, identity, 0.0))
    augmented = tl.where(col[None, :] == 14, reduced_rhs[:, None], augmented)
    singular = tl.full((), 0, tl.int32)

    for pivot_col in tl.static_range(7):
        column = tl.sum(tl.where(col[None, :] == pivot_col, augmented, 0.0), axis=1)
        candidates = tl.where(row >= pivot_col, tl.abs(column), float("-inf"))
        pivot_row = tl.argmax(candidates, axis=0)
        current_row = tl.sum(tl.where(row[:, None] == pivot_col, augmented, 0.0), axis=0)
        swap_row = tl.sum(tl.where(row[:, None] == pivot_row, augmented, 0.0), axis=0)
        swapped = tl.where(
            row[:, None] == pivot_col,
            swap_row[None, :],
            tl.where(row[:, None] == pivot_row, current_row[None, :], augmented),
        )
        normalized_row = tl.sum(tl.where(row[:, None] == pivot_col, swapped, 0.0), axis=0)
        pivot = tl.sum(tl.where(col == pivot_col, normalized_row, 0.0), axis=0)
        singular = tl.maximum(singular, (tl.abs(pivot) < 1.0e-30).to(tl.int32))
        safe_pivot = tl.where(tl.abs(pivot) < 1.0e-30, 1.0, pivot)
        normalized_row = normalized_row / safe_pivot
        factors = tl.sum(tl.where(col[None, :] == pivot_col, swapped, 0.0), axis=1)
        reduced = swapped - factors[:, None] * normalized_row[None, :]
        augmented = tl.where(row[:, None] == pivot_col, normalized_row[None, :], reduced)

    sinv = tl.zeros((BLOCK, BLOCK), tl.float64)
    z = tl.sum(tl.where(col[None, :] == 14, augmented, 0.0), axis=1)
    for j in tl.static_range(7):
        inverse_col = tl.sum(tl.where(col[None, :] == 7 + j, augmented, 0.0), axis=1)
        sinv = tl.where((tl.arange(0, BLOCK)[None, :] == j), inverse_col[:, None], sinv)
    sinv_c = tl.sum(sinv[:, None, :] * tl.trans(c_product)[None, :, :], axis=2)
    ii = tl.arange(0, BLOCK)
    jj = tl.arange(0, BLOCK)
    tl.store(
        inverse_ptr + ii[:, None] * N + jj[None, :],
        (ii[:, None] == jj[None, :]).to(tl.float64) + bdiag[:, None] * sinv_c,
        (ii[:, None] < 7) & (jj[None, :] < 7),
    )
    tl.store(
        inverse_ptr + ii[:, None] * N + (7 + jj[None, :]), -bdiag[:, None] * sinv, (ii[:, None] < 7) & (jj[None, :] < 7)
    )
    tl.store(inverse_ptr + (7 + ii[:, None]) * N + jj[None, :], -sinv_c, (ii[:, None] < 7) & (jj[None, :] < 7))
    tl.store(inverse_ptr + (7 + ii[:, None]) * N + (7 + jj[None, :]), sinv, (ii[:, None] < 7) & (jj[None, :] < 7))
    tl.store(solution_ptr + row, rhs_top - bdiag * z, row < 7)
    tl.store(solution_ptr + 7 + row, z, row < 7)
    tl.store(status_ptr, singular)


@triton.jit
def _schur_solve_only(
    matrix_ptr,
    rhs_ptr,
    solution_ptr,
    status_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    col = tl.arange(0, WIDTH)
    bdiag_cols = tl.load(matrix_ptr + col * N + (7 + col), col < 7, 0.0)
    cmat = tl.load(
        matrix_ptr + (7 + row[:, None]) * N + col[None, :],
        (row[:, None] < 7) & (col[None, :] < 7),
        0.0,
    )
    dmat = tl.load(
        matrix_ptr + (7 + row[:, None]) * N + (7 + col[None, :]),
        (row[:, None] < 7) & (col[None, :] < 7),
        0.0,
    )
    schur = dmat - cmat * bdiag_cols[None, :]
    rhs_top = tl.load(rhs_ptr + row, row < 7, 0.0)
    rhs_top_cols = tl.load(rhs_ptr + col, col < 7, 0.0)
    rhs_bottom = tl.load(rhs_ptr + 7 + row, row < 7, 0.0)
    reduced_rhs = rhs_bottom - tl.sum(cmat * rhs_top_cols[None, :], axis=1)
    augmented = tl.where(col[None, :] < 7, schur, tl.where(col[None, :] == 7, reduced_rhs[:, None], 0.0))
    singular = tl.full((), 0, tl.int32)

    for pivot_col in tl.static_range(7):
        column = tl.sum(tl.where(col[None, :] == pivot_col, augmented, 0.0), axis=1)
        candidates = tl.where(row >= pivot_col, tl.abs(column), float("-inf"))
        pivot_row = tl.argmax(candidates, axis=0)
        current_row = tl.sum(tl.where(row[:, None] == pivot_col, augmented, 0.0), axis=0)
        swap_row = tl.sum(tl.where(row[:, None] == pivot_row, augmented, 0.0), axis=0)
        swapped = tl.where(
            row[:, None] == pivot_col,
            swap_row[None, :],
            tl.where(row[:, None] == pivot_row, current_row[None, :], augmented),
        )
        normalized_row = tl.sum(tl.where(row[:, None] == pivot_col, swapped, 0.0), axis=0)
        pivot = tl.sum(tl.where(col == pivot_col, normalized_row, 0.0), axis=0)
        singular = tl.maximum(singular, (tl.abs(pivot) < 1.0e-30).to(tl.int32))
        safe_pivot = tl.where(tl.abs(pivot) < 1.0e-30, 1.0, pivot)
        normalized_row = normalized_row / safe_pivot
        factors = tl.sum(tl.where(col[None, :] == pivot_col, swapped, 0.0), axis=1)
        reduced = swapped - factors[:, None] * normalized_row[None, :]
        augmented = tl.where(row[:, None] == pivot_col, normalized_row[None, :], reduced)

    z = tl.sum(tl.where(col[None, :] == 7, augmented, 0.0), axis=1)
    bdiag = tl.load(matrix_ptr + row * N + (7 + row), row < 7, 0.0)
    solution = rhs_top - bdiag * z
    tl.store(solution_ptr + row, solution, row < 7)
    tl.store(solution_ptr + 7 + row, z, row < 7)
    tl.store(status_ptr, singular)


@triton.jit
def _schur_lu_solve_only(
    matrix_ptr,
    rhs_ptr,
    solution_ptr,
    status_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    col = tl.arange(0, WIDTH)
    bdiag_cols = tl.load(matrix_ptr + col * N + (7 + col), col < 7, 0.0)
    cmat = tl.load(
        matrix_ptr + (7 + row[:, None]) * N + col[None, :],
        (row[:, None] < 7) & (col[None, :] < 7),
        0.0,
    )
    dmat = tl.load(
        matrix_ptr + (7 + row[:, None]) * N + (7 + col[None, :]),
        (row[:, None] < 7) & (col[None, :] < 7),
        0.0,
    )
    schur = dmat - cmat * bdiag_cols[None, :]
    rhs_top = tl.load(rhs_ptr + row, row < 7, 0.0)
    rhs_top_cols = tl.load(rhs_ptr + col, col < 7, 0.0)
    rhs_bottom = tl.load(rhs_ptr + 7 + row, row < 7, 0.0)
    reduced_rhs = rhs_bottom - tl.sum(cmat * rhs_top_cols[None, :], axis=1)
    augmented = tl.where(col[None, :] < 7, schur, tl.where(col[None, :] == 7, reduced_rhs[:, None], 0.0))
    singular = tl.full((), 0, tl.int32)

    # Partial-pivot LU retains L below the diagonal and U above it, then back-substitutes.
    for pivot_col in tl.static_range(7):
        column = tl.sum(tl.where(col[None, :] == pivot_col, augmented, 0.0), axis=1)
        candidates = tl.where((row >= pivot_col) & (row < 7), tl.abs(column), float("-inf"))
        pivot_row = tl.argmax(candidates, axis=0)
        current_row = tl.sum(tl.where(row[:, None] == pivot_col, augmented, 0.0), axis=0)
        swap_row = tl.sum(tl.where(row[:, None] == pivot_row, augmented, 0.0), axis=0)
        swapped = tl.where(
            row[:, None] == pivot_col,
            swap_row[None, :],
            tl.where(row[:, None] == pivot_row, current_row[None, :], augmented),
        )
        pivot_values = tl.sum(tl.where(row[:, None] == pivot_col, swapped, 0.0), axis=0)
        pivot = tl.sum(tl.where(col == pivot_col, pivot_values, 0.0), axis=0)
        singular = tl.maximum(singular, (tl.abs(pivot) < 1.0e-30).to(tl.int32))
        safe_pivot = tl.where(tl.abs(pivot) < 1.0e-30, 1.0, pivot)
        factors = tl.sum(tl.where(col[None, :] == pivot_col, swapped, 0.0), axis=1) / safe_pivot
        reduced = swapped - factors[:, None] * pivot_values[None, :]
        below = (row[:, None] > pivot_col) & (row[:, None] < 7)
        augmented = tl.where(
            below,
            tl.where(col[None, :] == pivot_col, factors[:, None], tl.where(col[None, :] > pivot_col, reduced, swapped)),
            swapped,
        )

    schur_solution = tl.zeros((BLOCK,), tl.float64)
    for back_step in tl.static_range(7):
        pivot_col = 6 - back_step
        current_row = tl.sum(tl.where(row[:, None] == pivot_col, augmented, 0.0), axis=0)
        diagonal = tl.sum(tl.where(col == pivot_col, current_row, 0.0), axis=0)
        rhs_value = tl.sum(tl.where(col == 7, current_row, 0.0), axis=0)
        upper_energy = tl.sum(tl.where((col > pivot_col) & (col < 7), current_row * schur_solution, 0.0), axis=0)
        safe_diagonal = tl.where(tl.abs(diagonal) < 1.0e-30, 1.0, diagonal)
        value = (rhs_value - upper_energy) / safe_diagonal
        schur_solution = tl.where(row == pivot_col, value, schur_solution)

    bdiag = tl.load(matrix_ptr + row * N + (7 + row), row < 7, 0.0)
    solution_top = rhs_top - bdiag * schur_solution
    tl.store(solution_ptr + row, solution_top, row < 7)
    tl.store(solution_ptr + 7 + row, schur_solution, row < 7)
    tl.store(status_ptr, singular)


@triton_op("adtfs::fixed14_schur_inverse_solve", mutates_args={})
def fixed14_inverse_solve(matrix: Tensor, rhs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Invert and solve the Newton block matrix with identity/diagonal top blocks."""
    if matrix.shape != (14, 14) or rhs.shape != (14,):
        raise ValueError("fixed14_inverse_solve requires shapes (14, 14) and (14,)")
    if matrix.dtype != torch.float64 or rhs.dtype != torch.float64:
        raise TypeError("fixed14_inverse_solve requires float64 inputs")
    inverse = torch.empty_like(matrix)
    solution = torch.empty_like(rhs)
    status = torch.empty((), dtype=torch.int32, device=matrix.device)
    wrap_triton(_schur_solve)[(1,)](matrix, rhs, inverse, solution, status, 14, 8, 16)
    return inverse, solution, status


@triton_op("adtfs::fixed14_schur_solve", mutates_args={})
def fixed14_schur_solve(matrix: Tensor, rhs: Tensor) -> tuple[Tensor, Tensor]:
    """Solve the Newton block matrix without forming its inverse."""
    if matrix.shape != (14, 14) or rhs.shape != (14,):
        raise ValueError("fixed14_schur_solve requires shapes (14, 14) and (14,)")
    if matrix.dtype != torch.float64 or rhs.dtype != torch.float64:
        raise TypeError("fixed14_schur_solve requires float64 inputs")
    solution = torch.empty_like(rhs)
    status = torch.empty((), dtype=torch.int32, device=matrix.device)
    wrap_triton(_schur_solve_only)[(1,)](matrix, rhs, solution, status, 14, 8, 8)
    return solution, status


@triton_op("adtfs::fixed14_schur_lu_solve", mutates_args={})
def fixed14_schur_lu_solve(matrix: Tensor, rhs: Tensor) -> tuple[Tensor, Tensor]:
    """Solve the Newton block matrix using partial-pivot LU on its 7x7 Schur block."""
    if matrix.shape != (14, 14) or rhs.shape != (14,):
        raise ValueError("fixed14_schur_lu_solve requires shapes (14, 14) and (14,)")
    if matrix.dtype != torch.float64 or rhs.dtype != torch.float64:
        raise TypeError("fixed14_schur_lu_solve requires float64 inputs")
    solution = torch.empty_like(rhs)
    status = torch.empty((), dtype=torch.int32, device=matrix.device)
    wrap_triton(_schur_lu_solve_only)[(1,)](matrix, rhs, solution, status, 14, 8, 8)
    return solution, status
