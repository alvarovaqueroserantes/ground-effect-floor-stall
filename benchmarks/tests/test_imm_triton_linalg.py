from __future__ import annotations

import pytest
import torch

from benchmarks.spikes.gpu_guard import GpuLock, default_lock_path
from benchmarks.spikes.imm_triton_linalg import (
    fixed14_inverse_solve,
    fixed14_ldlt_status,
    fixed14_schur_lu_solve,
    fixed14_schur_solve,
    fused_imm_weighted_grams,
)


@pytest.mark.gpu
def test_fixed14_schur_solve_matches_torch_linalg() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    lock = GpuLock(default_lock_path(), owner="latency-lane", purpose="fixed14 Schur solver test")
    lock.acquire()
    try:
        device = torch.device("cuda:0")
        dtype = torch.float64
        eye = torch.eye(14, device=device, dtype=dtype)
        generator = torch.Generator(device=device).manual_seed(20261003)
        d = torch.randn((4, 7), device=device, dtype=dtype, generator=generator)
        gr = torch.randn((3, 7), device=device, dtype=dtype, generator=generator)
        stiff, secant, tangent = (torch.rand(4, device=device, dtype=dtype, generator=generator) for _ in range(3))
        dforce = torch.randn(3, device=device, dtype=dtype, generator=generator)
        grams = fused_imm_weighted_grams(d, stiff, secant, tangent, gr, dforce)
        torch.cuda.synchronize()
        references = (
            d.T @ (stiff[:, None] * d),
            d.T @ (secant[:, None] * d),
            d.T @ (tangent[:, None] * d),
            -(gr.T @ (dforce[:, None] * gr)),
        )
        for actual, expected in zip(grams, references, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)

        positive_definite = torch.randn((14, 14), device=device, dtype=dtype, generator=generator)
        positive_definite = positive_definite.T @ positive_definite + 1.0e-3 * eye
        indefinite_positive_diagonal = eye.clone()
        indefinite_positive_diagonal[0, 1] = 2.0
        indefinite_positive_diagonal[1, 0] = 2.0
        for matrix in (positive_definite, indefinite_positive_diagonal):
            status = fixed14_ldlt_status(matrix)
            _, torch_status = torch.linalg.cholesky_ex(matrix)
            torch.cuda.synchronize()
            assert (status.item() > 0) == (torch_status.item() > 0)
        assert fixed14_ldlt_status(positive_definite).item() == 0
        assert fixed14_ldlt_status(indefinite_positive_diagonal).item() > 0

        for _ in range(8):
            matrix = eye.clone()
            matrix[:7, 7:] = torch.diag(torch.randn(7, device=device, dtype=dtype, generator=generator) * 0.2)
            matrix[7:, :7] = torch.randn((7, 7), device=device, dtype=dtype, generator=generator) * 0.2
            matrix[7:, 7:] += torch.randn((7, 7), device=device, dtype=dtype, generator=generator) * 0.1
            rhs = torch.randn(14, device=device, dtype=dtype, generator=generator)

            inverse, solution, status = fixed14_inverse_solve(matrix, rhs)
            solved, solve_status = fixed14_schur_solve(matrix, rhs)
            lu_solved, lu_status = fixed14_schur_lu_solve(matrix, rhs)
            torch.cuda.synchronize()

            assert status.item() == 0
            assert solve_status.item() == 0
            assert lu_status.item() == 0
            torch.testing.assert_close(inverse, torch.linalg.inv(matrix), rtol=1e-11, atol=1e-12)
            torch.testing.assert_close(solution, torch.linalg.solve(matrix, rhs), rtol=1e-11, atol=1e-12)
            torch.testing.assert_close(solved, solution, rtol=1e-11, atol=1e-12)
            torch.testing.assert_close(lu_solved, solution, rtol=1e-11, atol=1e-12)
    finally:
        lock.release()
