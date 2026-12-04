"""PyTorch implementation of the IMM prototype tick for the CUDA-graph comparator (M1 latency spike).

The algorithm is the one of :mod:`benchmarks.spikes.imm_kernel` with data-dependent control flow replaced by tensor
selections (``torch.where``, ``cholesky_ex`` info masks) so that one tick can be captured by ``torch.cuda.CUDAGraph``
and replayed at batch size 1 (``realtime-08``). Newton always performs 6 corrections followed by a final
factorization, which matches the numba worst-case variant (``fixed_iters=True``). All state lives in preallocated
tensors that are updated in place, so a captured graph replays with static memory addresses.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from benchmarks.spikes import imm_kernel as k


class TorchTick:
    """Static-buffer tick on one device and dtype; ``step()`` advances the replay by one input row."""

    def __init__(self, par: np.ndarray, geo: np.ndarray, rows: np.ndarray, device: str, dtype: torch.dtype) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.p = [float(v) for v in par]
        opts: dict[str, Any] = {"device": self.device, "dtype": dtype}
        self.rows = torch.as_tensor(rows, **opts)
        self.n_rows = int(rows.shape[0])
        self.d = torch.as_tensor(geo[k.G_CORNER : k.G_CORNER + k.NCORNER], **opts)
        self.gr = torch.as_tensor(geo[k.G_REGION : k.G_REGION + k.NREG], **opts)
        self.grear = torch.as_tensor(geo[k.G_REAR], **opts)
        self.a_front = self.d[0] - self.d[1]
        self.a_rear = self.d[2] - self.d[3]
        masses = [k.mass_of(i, par) for i in range(k.NQ)]
        self.minv = torch.as_tensor([1.0 / m for m in masses], **opts)
        self.kw = torch.as_tensor(par[k.P_KW : k.P_KW + 4], **opts)
        self.del0 = torch.as_tensor(par[k.P_DEL0 : k.P_DEL0 + 4], **opts)
        self.dt0 = torch.as_tensor(par[k.P_DT0 : k.P_DT0 + 4], **opts)
        self.h0r = torch.as_tensor(par[k.P_H0R : k.P_H0R + 3], **opts)
        self.cza = torch.as_tensor(par[k.P_CZA : k.P_CZA + 3], **opts)
        self.loss = torch.as_tensor(par[k.P_LOSS : k.P_LOSS + 3], **opts)
        self.hs = torch.as_tensor(par[k.P_HS : k.P_HS + 3], **opts)
        self.rm = [float(v) for v in par[k.P_RM : k.P_RM + 3]]
        self.qd = torch.as_tensor(par[k.P_QD : k.P_QD + k.NX], **opts)
        self.xs = torch.as_tensor(par[k.P_XS : k.P_XS + k.NX], **opts)
        self.winv = 1.0 / (self.xs * self.xs)
        self.par_damp = torch.as_tensor(
            [par[k.P_CPARZ], par[k.P_CPARTH], par[k.P_CPARPH]] + [par[k.P_CTYRE]] * 4, **opts
        )
        # 0-d tensors: torch.where on two Python floats would return the default dtype (float32).
        self.cb1, self.cb2, self.vkb, self.cr1, self.cr2, self.vkr, self.catt, self.csep = (
            torch.tensor(par[i], **opts)
            for i in (k.P_CB1, k.P_CB2, k.P_VKB, k.P_CR1, k.P_CR2, k.P_VKR, k.P_CATT, k.P_CSEP)
        )
        self.gh_nodes = torch.as_tensor(k.GH_NODES, **opts)
        self.gh_weights = torch.as_tensor(k.GH_WEIGHTS, **opts)
        self.eye = torch.eye(k.NX, **opts)
        cmat = torch.zeros((k.NREG, k.NX), **opts)
        cmat[:, : k.NQ] = -self.gr
        self.cmat = cmat
        self.c_front = torch.zeros(k.NX, **opts)
        self.c_front[: k.NQ] = self.gr[2]
        self.c_rear = torch.zeros(k.NX, **opts)
        self.c_rear[: k.NQ] = self.grear
        # Constant tensors used inside step(): assigning Python scalars into CUDA tensors there would copy host to
        # device, which is not permitted while a CUDA graph is being captured.
        grav = torch.zeros(k.NQ, **opts)
        grav[k.IZ] = par[k.P_G] * par[k.P_MS]
        grav[k.IZU : k.IZU + 4] = par[k.P_G] * par[k.P_MU]
        self.grav = grav
        zu_embed = torch.zeros((k.NQ, 4), **opts)
        zu_embed[k.IZU : k.IZU + 4, :] = torch.eye(4, **opts)
        self.zu_embed = zu_embed
        self.e_th = torch.zeros(k.NQ, **opts)
        self.e_th[k.ITH] = 1.0
        self.e_ph = torch.zeros(k.NQ, **opts)
        self.e_ph[k.IPH] = 1.0
        self.zero = torch.zeros((), **opts)
        self.one = torch.ones((), **opts)
        self.zeros_q = torch.zeros(k.NQ, **opts)
        self.zeros_reg_q = torch.zeros((k.NREG, k.NQ), **opts)
        # Mutable state (in-place updates only).
        self.x = torch.zeros(k.NX, **opts)
        self.dxp = torch.zeros(k.NX, **opts)
        self.P = torch.zeros((k.NX, k.NX), **opts)
        self.off = torch.zeros((k.NREG, k.NX), **opts)
        self.mu = torch.zeros(k.NREG, **opts)
        self.xatt = torch.zeros(k.NREG, **opts)
        self.llr = torch.zeros(k.NREG, **opts)
        self.cus = torch.zeros(k.NREG, **opts)
        self.df = torch.zeros(k.NREG, **opts)
        self.nis = torch.zeros((), **opts)
        self.emit = torch.zeros(k.N_EMIT, **opts)
        self.chol_fail = torch.zeros((), device=self.device, dtype=torch.int64)
        self.linalg_fail = torch.zeros((), device=self.device, dtype=torch.int64)
        self.triton_solve: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
        self.triton_inverse: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
        self.triton_cholesky: Callable[..., torch.Tensor] | None = None
        self.fused_gram: Callable[..., torch.Tensor] | None = None
        self.row_idx = torch.zeros(1, device=self.device, dtype=torch.int64)

    # ------------------------------------------------------------------------------------------------ state I/O

    def load_state(self, st: np.ndarray, p: np.ndarray, off: np.ndarray, row0: int) -> None:
        """Copy a numba filter state (``imm_kernel`` layout) into the static tensors."""
        with torch.no_grad():
            self.x.copy_(torch.as_tensor(st[k.S_X : k.S_X + k.NX]))
            self.dxp.copy_(torch.as_tensor(st[k.S_DXP : k.S_DXP + k.NX]))
            self.P.copy_(torch.as_tensor(p))
            self.off.copy_(torch.as_tensor(off))
            self.mu.copy_(torch.as_tensor(st[k.S_MU : k.S_MU + k.NREG]))
            self.xatt.copy_(torch.as_tensor(st[k.S_XATT : k.S_XATT + k.NREG]))
            self.llr.copy_(torch.as_tensor(st[k.S_LLR : k.S_LLR + k.NREG]))
            self.cus.copy_(torch.as_tensor(st[k.S_CUS : k.S_CUS + k.NREG]))
            self.df.copy_(torch.as_tensor(st[k.S_DF : k.S_DF + k.NREG]))
            self.nis.fill_(float(st[k.S_NIS]))
            self.emit.zero_()
            self.chol_fail.zero_()
            self.linalg_fail.zero_()
            self.row_idx.fill_(row0)

    def state_numpy(self) -> dict[str, np.ndarray]:
        return {
            "x": self.x.detach().cpu().double().numpy(),
            "P": self.P.detach().cpu().double().numpy(),
            "off": self.off.detach().cpu().double().numpy(),
            "mu": self.mu.detach().cpu().double().numpy(),
            "emit": self.emit.detach().cpu().double().numpy(),
        }

    # ------------------------------------------------------------------------------------------------ primitives

    @staticmethod
    def _ramp(u: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        s = torch.sqrt(u * u + eps * eps)
        r = torch.where(u >= 0, 0.5 * (u + s), 0.5 * eps * eps / (s - u))
        return r, 0.5 * (1.0 + u / s)

    @staticmethod
    def _ramp_potential(u: torch.Tensor, eps: float, k1: float, k2: float) -> torch.Tensor:
        e2 = eps * eps
        s = torch.sqrt(u * u + e2)
        ups = torch.where(u >= 0, u + s, e2 / (s - u))
        i1 = 0.5 * (0.5 * u * u + 0.5 * (u * s + e2 * torch.log(ups)))
        i2 = 0.25 * (2.0 * u * u * u / 3.0 + e2 * u + 2.0 * s * s * s / 3.0)
        return k1 * i1 + k2 * i2

    def _symmetrize_upper(self, m: torch.Tensor) -> torch.Tensor:
        upper = torch.triu(m)
        return upper + torch.triu(m, diagonal=1).transpose(0, 1)

    # ------------------------------------------------------------------------------------------------ physics

    def _deflections(self, q: torch.Tensor) -> torch.Tensor:
        return self.d @ q + self.del0

    def _spring(self, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.p
        r, dr = self._ramp(delta - p[k.P_GAPP], p[k.P_EPSP])
        force = self.kw * delta + p[k.P_KP] * r + p[k.P_KP2] * r * r
        stiff = self.kw + (p[k.P_KP] + 2.0 * p[k.P_KP2] * r) * dr
        return force, stiff

    def _energy_difference(self, x: torch.Tensor, xn: torch.Tensor, road: torch.Tensor) -> torch.Tensor:
        p = self.p
        dp = xn[k.IP :] - x[k.IP :]
        sp = xn[k.IP :] + x[k.IP :]
        dh = torch.sum(0.5 * dp * sp * self.minv)
        d0 = self._deflections(x[: k.NQ])
        d1 = self._deflections(xn[: k.NQ])
        dh = dh + torch.sum(0.5 * self.kw * (d1 - d0) * (d1 + d0))
        dh = dh + torch.sum(
            self._ramp_potential(d1 - p[k.P_GAPP], p[k.P_EPSP], p[k.P_KP], p[k.P_KP2])
            - self._ramp_potential(d0 - p[k.P_GAPP], p[k.P_EPSP], p[k.P_KP], p[k.P_KP2])
        )
        t0 = self.dt0 + road - x[k.IZU : k.IZU + 4]
        t1 = self.dt0 + road - xn[k.IZU : k.IZU + 4]
        dh = dh + torch.sum(
            self._ramp_potential(t1, p[k.P_EPST], p[k.P_KT1], p[k.P_KT2])
            - self._ramp_potential(t0, p[k.P_EPST], p[k.P_KT1], p[k.P_KT2])
        )
        a0 = d0[0] - d0[1]
        a1 = d1[0] - d1[1]
        dh = dh + 0.5 * p[k.P_KARBF] * (a1 - a0) * (a1 + a0)
        a0 = d0[2] - d0[3]
        a1 = d1[2] - d1[3]
        dh = dh + 0.5 * p[k.P_KARBR] * (a1 - a0) * (a1 + a0)
        dz = xn[k.IZ] - x[k.IZ]
        dzu = torch.sum(xn[k.IZU : k.IZU + 4] - x[k.IZU : k.IZU + 4])
        return dh + p[k.P_G] * (p[k.P_MS] * dz + p[k.P_MU] * dzu)

    def _damper(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bump = v >= 0
        c1 = torch.where(bump, self.cb1, self.cr1)
        c2 = torch.where(bump, self.cb2, self.cr2)
        vk = torch.where(bump, self.vkb, self.vkr)
        av = torch.abs(v)
        below = av <= vk
        secant = torch.where(below, c1, (c1 * vk + c2 * (av - vk)) / torch.maximum(av, vk))
        tangent = torch.where(below, c1, c2)
        return secant, tangent

    def _linearize(self, xm: torch.Tensor, row: torch.Tensor, attach: torch.Tensor) -> tuple[torch.Tensor, ...]:
        p = self.p
        q = xm[: k.NQ]
        delta = self._deflections(q)
        force, stiff = self._spring(delta)
        arb_f = p[k.P_KARBF] * (delta[0] - delta[1])
        arb_r = p[k.P_KARBR] * (delta[2] - delta[3])
        force = force + torch.stack([arb_f, -arb_f, arb_r, -arb_r])
        grad_q = self.d.transpose(0, 1) @ force
        road = row[k.I_ZR : k.I_ZR + 4]
        rt, drt = self._ramp(self.dt0 + road - q[k.IZU : k.IZU + 4], p[k.P_EPST])
        tyre_force = p[k.P_KT1] * rt + p[k.P_KT2] * rt * rt
        tyre_stiff = (p[k.P_KT1] + 2.0 * p[k.P_KT2] * rt) * drt
        grad_q = grad_q - self.zu_embed @ tyre_force + self.grav
        vel = xm[k.IP :] * self.minv
        susp_v = self.d @ vel
        secant, tangent = self._damper(susp_v)
        speed = row[k.I_V]
        qdyn = 0.5 * p[k.P_RHO] * speed * speed
        gap = self.h0r + self.gr @ q
        rr, drr = self._ramp(gap - p[k.P_HMIN], 0.1 * p[k.P_HMIN])
        denom = p[k.P_HMIN] + rr + p[k.P_HOFF]
        shape = (p[k.P_HREF] + p[k.P_HOFF]) / denom
        dshape = -shape / denom * drr
        f_att = qdyn * self.cza * shape
        mix = 1.0 - self.loss * (1.0 - attach)
        region_force = f_att * mix
        dforce = qdyn * self.cza * dshape * mix
        fx = -(self.gr.transpose(0, 1) @ region_force)
        fx = fx + (-p[k.P_MS] * p[k.P_HPITCH] * row[k.I_AX]) * self.e_th
        fx = fx + (p[k.P_MS] * p[k.P_HROLL] * row[k.I_AY]) * self.e_ph
        if self.fused_gram is None:
            kmat = (self.d.transpose(0, 1) * stiff) @ self.d
            rmat = (self.d.transpose(0, 1) * secant) @ self.d + torch.diag(self.par_damp)
            rtan = (self.d.transpose(0, 1) * tangent) @ self.d + torch.diag(self.par_damp)
            fq = -(self.gr.transpose(0, 1) * dforce) @ self.gr
        else:
            grams = self.fused_gram(self.d, stiff, secant, tangent, self.gr, dforce)
            kmat, rmat, rtan, fq = (
                grams[0],
                grams[1] + torch.diag(self.par_damp),
                grams[2] + torch.diag(self.par_damp),
                grams[3],
            )
        kmat = kmat + p[k.P_KARBF] * torch.outer(self.a_front, self.a_front)
        kmat = kmat + p[k.P_KARBR] * torch.outer(self.a_rear, self.a_rear)
        kmat = kmat + torch.diag(self.zu_embed @ tyre_stiff)
        grad = torch.cat([grad_q, vel])
        return grad, kmat, rmat, rtan, fx, fq, self.loss * f_att, road

    def _gonzalez(self, x: torch.Tensor, row: torch.Tensor, attach: torch.Tensor) -> tuple[torch.Tensor, ...]:
        p = self.p
        dt = p[k.P_DT]
        half = 0.5 * dt
        xn = x + self.dxp
        minv_half = torch.diag(-half * self.minv)
        lu = piv = df = None
        for it in range(k.MAX_NEWTON + 1):
            xm = 0.5 * (x + xn)
            ddx = xn - x
            gm, kmat, rmat, rtan, fx, fq, df, road = self._linearize(xm, row, attach)
            wnorm = torch.sum(ddx * ddx * self.winv)
            gdot = torch.sum(gm * ddx)
            ok = wnorm > 1e-30
            coef = torch.where(
                ok, (self._energy_difference(x, xn, road) - gdot) / torch.where(ok, wnorm, self.one), self.zero
            )
            g = gm + coef * ddx * self.winv
            g_q = g[: k.NQ]
            g_p = g[k.IP :]
            res = torch.cat([ddx[: k.NQ] - dt * g_p, ddx[k.IP :] - dt * (-g_q - rmat @ g_p + fx)])
            top = torch.cat([self.eye[: k.NQ, : k.NQ], minv_half], dim=1)
            bottom = torch.cat([half * (kmat - fq), self.eye[: k.NQ, : k.NQ] + half * rtan * self.minv], dim=1)
            amat = torch.cat([top, bottom], dim=0)
            if self.triton_solve is None:
                lu, piv, _ = torch.linalg.lu_factor_ex(amat)
            else:
                if it == k.MAX_NEWTON:
                    if self.triton_inverse is None:
                        raise RuntimeError("Triton inverse kernel is required at the final Newton iteration")
                    lu, corr, solve_status = self.triton_inverse(amat, -res)
                else:
                    corr, solve_status = self.triton_solve(amat, -res)
                self.linalg_fail.add_(solve_status.to(torch.int64))
            if it == k.MAX_NEWTON:
                break
            if self.triton_solve is None:
                corr = torch.linalg.lu_solve(lu, piv, -res.unsqueeze(1)).squeeze(1)
            xn = xn + corr
        return xn, lu, piv, df  # type: ignore[return-value]

    # ------------------------------------------------------------------------------------------------ filter

    def step(self) -> None:
        """One tick, fully in place (capturable)."""
        p = self.p
        dt = p[k.P_DT]
        row = torch.index_select(self.rows, 0, self.row_idx).squeeze(0)
        x = self.x
        # --- mode prediction (Gauss-Hermite hazards, mixing, lag)
        speed = torch.clamp(row[k.I_V], min=1.0)
        lam0 = p[k.P_C0] * p[k.P_KENV] * speed / p[k.P_LF]
        rice_pref = p[k.P_SZDR] / (2.0 * math.pi * p[k.P_SZR])
        zeta_shift = (
            p[k.P_BTH] * x[k.ITH] - p[k.P_BPH] * torch.abs(x[k.IPH]) + p[k.P_BRE] * torch.log(speed / p[k.P_V0])
        )
        var = torch.sum((self.cmat @ self.P) * self.cmat, dim=1)
        sd = torch.sqrt(torch.clamp(var, min=0.0))
        mean_bar = -self.h0r + self.cmat @ x
        dmean = torch.sum(self.cmat * self.off, dim=1)
        zeta_s = -self.hs + zeta_shift
        zeta_r = zeta_s - p[k.P_BAND]
        ws = p[k.P_WS]
        mu = self.mu
        mean_att = mean_bar - mu * dmean
        mean_stl = mean_bar + (1.0 - mu) * dmean
        nodes = math.sqrt(2.0) * sd.unsqueeze(1) * self.gh_nodes.unsqueeze(0)
        z_a = mean_att.unsqueeze(1) + nodes
        zs = zeta_s.unsqueeze(1)
        zr = zeta_r.unsqueeze(1)
        band = torch.sigmoid((z_a - zr) / ws) * torch.sigmoid((zs - z_a) / ws)
        t_rice = (zs - z_a) / p[k.P_SZR]
        rice = rice_pref * torch.exp(-0.5 * t_rice * t_rice)
        lam_as = p[k.P_LSW] * torch.sigmoid((z_a - zs) / ws) + (lam0 + rice) * band
        pi_as = torch.sum(self.gh_weights * -torch.expm1(-lam_as * dt), dim=1) / math.sqrt(math.pi)
        z_s = mean_stl.unsqueeze(1) + nodes
        lam_sa = p[k.P_LSW] * torch.sigmoid((zr - z_s) / ws)
        pi_sa = torch.sum(self.gh_weights * -torch.expm1(-lam_sa * dt), dim=1) / math.sqrt(math.pi)
        mu_a = 1.0 - mu
        mu_pred = torch.clamp(mu_a * pi_as + mu * (1.0 - pi_sa), p[k.P_MUMIN], 1.0 - p[k.P_MUMIN])
        scale = mu_a * mu * ((1.0 - pi_sa - pi_as) / mu_pred - (pi_sa - (1.0 - pi_as)) / (1.0 - mu_pred))
        off = self.off * scale.unsqueeze(1)
        target = 1.0 - mu_pred
        c_lag = torch.where(target > self.xatt, self.catt, self.csep)
        tau = c_lag * p[k.P_LF] / speed
        xatt = target + (self.xatt - target) * torch.exp(-dt / tau)
        mu = mu_pred
        # --- mechanical predict
        xn, lu, piv, df = self._gonzalez(x, row, xatt)
        dxp = xn - x
        if self.triton_solve is None:
            phi = 2.0 * torch.linalg.lu_solve(lu, piv, self.eye) - self.eye
        else:
            phi = 2.0 * lu - self.eye
        off = off @ phi.transpose(0, 1)
        off = off + torch.cat([self.zeros_reg_q, dt * df.unsqueeze(1) * self.gr], dim=1)
        pmat = self._symmetrize_upper(phi @ self.P @ phi.transpose(0, 1)) + torch.diag(self.qd)
        # --- three sequential scalar Joseph updates
        xk = xn
        llr = self.llr
        cus = self.cus
        nis = self.zero
        zeros_p = self.zeros_q
        for m in range(k.NMEAS):
            delta = self._deflections(xk[: k.NQ])
            if m == 0:
                h = torch.cat([self.d[0], zeros_p])
                ypred = delta[0]
            elif m == 1:
                h = torch.cat([self.d[3], zeros_p])
                ypred = delta[3]
            else:
                force, stiff = self._spring(delta)
                h = torch.cat([stiff[0] * self.d[0], zeros_p])
                ypred = force[0]
            u = pmat @ h
            s = torch.dot(h, u) + self.rm[m]
            gain = u / s
            pmat = self._symmetrize_upper(
                pmat - torch.outer(gain, u) - torch.outer(u, gain) + s * torch.outer(gain, gain)
            )
            innov = row[k.I_Y + m] - ypred
            xk = xk + gain * innov
            nis = nis + innov * innov / s
            dproj = off @ h
            nu_a = innov + mu * dproj
            nu_s = innov - (1.0 - mu) * dproj
            ell = (nu_a * nu_a - nu_s * nu_s) / (2.0 * s)
            off = off - dproj.unsqueeze(1) * gain.unsqueeze(0)
            llr = llr + ell
            cus = torch.clamp(cus + ell - p[k.P_CUSUM], min=0.0)
            mu_new = torch.clamp(torch.sigmoid(torch.log(mu / (1.0 - mu)) + ell), p[k.P_MUMIN], 1.0 - p[k.P_MUMIN])
            xk = xk + torch.sum((mu_new - mu).unsqueeze(1) * off, dim=0)
            mu = mu_new
        # --- positive-definiteness check with jitter
        if self.triton_cholesky is None:
            _, info = torch.linalg.cholesky_ex(pmat)
        else:
            info = self.triton_cholesky(pmat)
        failed = info > 0
        jitter = torch.where(failed, p[k.P_JIT] * torch.trace(pmat) / k.NX, self.zero)
        pmat = pmat + jitter * self.eye
        # --- emit
        emit = torch.stack(
            [
                self.h0r[2] + torch.dot(self.c_front, xk),
                torch.sqrt(torch.clamp(self.c_front @ pmat @ self.c_front, min=0.0)),
                p[k.P_H0RR] + torch.dot(self.c_rear, xk),
                torch.sqrt(torch.clamp(self.c_rear @ pmat @ self.c_rear, min=0.0)),
                mu[0],
                mu[1],
                mu[2],
                torch.sum(mu * df),
                nis,
                torch.max(cus),
            ]
        )
        # --- in-place state write-back
        self.x.copy_(xk)
        self.dxp.copy_(dxp)
        self.P.copy_(pmat)
        self.off.copy_(off)
        self.mu.copy_(mu)
        self.xatt.copy_(xatt)
        self.llr.copy_(llr)
        self.cus.copy_(cus)
        self.df.copy_(df)
        self.nis.copy_(nis)
        self.emit.copy_(emit)
        self.chol_fail.add_(failed.to(torch.int64))
        self.row_idx.add_(1)
        self.row_idx.remainder_(self.n_rows)


def count_cuda_kernels(tick: TorchTick, *, warmup_steps: int = 3) -> dict[str, Any]:
    """Profile one eager ``step()`` on CUDA and count kernel launches and GPU-side events.

    A captured CUDA graph replays the kernels recorded during capture, so the eager count is the per-tick kernel count
    of the replayed graph. ``tick`` state advances by ``warmup_steps + 1`` rows.
    """
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    with torch.no_grad():
        for _ in range(warmup_steps):
            tick.step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            tick.step()
            torch.cuda.synchronize()
    events = prof.events()
    device_events = [e for e in events if e.device_type == DeviceType.CUDA]
    launches = [e for e in events if e.name in {"cudaLaunchKernel", "cuLaunchKernel"}]
    memcpy = [e for e in events if e.name in {"cudaMemcpy", "cudaMemcpyAsync"}]
    synchronize = [e for e in events if e.name in {"cudaStreamSynchronize", "cudaDeviceSynchronize"}]
    return {
        "method": "torch.profiler (CPU+CUDA activities) around one eager step after warm-up steps",
        "cuda_kernel_launches": len(launches),
        "gpu_device_events": len(device_events),
        "cuda_memcpy_calls": len(memcpy),
        "cuda_synchronize_calls": len(synchronize),
        "profiled_step_device_time_us": float(sum(e.self_device_time_total for e in device_events)),
    }
