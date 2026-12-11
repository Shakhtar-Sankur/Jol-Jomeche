# The Living Twin's water engine: Surakkha's engine (surakkha/engine.py), the same scheme step for step, written as
# whole-grid PyTorch operations so it runs on a GPU (or on a CPU, for checking).
#
# Shallow water in the local-inertial form (Bates, Horritt and Fewtrell 2010; stability limit of de Almeida and Bates
# 2013) on a 20 m grid, buildings as porosity (Sanders, Schubert and Gallegos 2008). Per step: face discharges from the
# water-surface slope with Manning friction and one-way gates at the river; outflows scaled so no cell gives more than
# it holds; continuity with rain and losses (soaking, drains, canals, the river); water leaving at the model's edge.
# Double precision throughout, like the original.
import torch

G = 9.81


class FloodGPU:
    def __init__(self, z, phi, n, soak, chan, dx=20.0, drain_mm_h=0.0, alpha=0.7, dt_max=10.0, river=None, stage=None,
                 open_edges=False, device=None, drain_grid_mm_h=None):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        T = lambda a, dt=torch.float64: torch.as_tensor(a, dtype=dt, device=dev)
        self.dev = dev
        self.z = T(z); self.phi = torch.clamp(T(phi), min=0.05); self.n = T(n); self.soak = T(soak)
        self.chan = T(chan, torch.bool)
        self.river = torch.zeros_like(self.chan) if river is None else T(river, torch.bool)
        self.stage, self.open_edges = stage, open_edges
        self.dx, self.alpha, self.dt_max = float(dx), alpha, dt_max
        # drains: one rate everywhere (as Surakkha), or a grid of rates, one per cell (for scenarios)
        self.drain = (T(drain_grid_mm_h) if drain_grid_mm_h is not None else torch.full_like(self.z, drain_mm_h)) / 1000.0 / 3600.0
        H, W = self.z.shape
        self.h = torch.zeros_like(self.z); self.qx = torch.zeros((H, W + 1), dtype=torch.float64, device=dev)
        self.qy = torch.zeros((H + 1, W), dtype=torch.float64, device=dev)
        self.lost = torch.zeros_like(self.z); self.hmax = torch.zeros_like(self.z); self.wet_s = torch.zeros_like(self.z)
        self.rained, self.t = 0.0, 0.0
        # face geometry that never changes
        self.psi_x = torch.minimum(self.phi[:, :-1], self.phi[:, 1:]); self.psi_y = torch.minimum(self.phi[:-1, :], self.phi[1:, :])
        self.nn_x = 0.5 * (self.n[:, :-1] + self.n[:, 1:]); self.nn_y = 0.5 * (self.n[:-1, :] + self.n[1:, :])
        self.cell_area_phi = self.phi * self.dx * self.dx
        # the model's edge: each edge cell and its neighbour one step inside
        edge = torch.zeros((H, W), dtype=torch.bool, device=dev); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        bi, bj = torch.nonzero(edge, as_tuple=True)
        self.bi, self.bj = bi, bj
        self.ni, self.nj = bi.clamp(1, H - 2), bj.clamp(1, W - 2)

    def volume(self):
        return float((torch.where(self.river, 0.0, self.h) * self.phi).sum() * self.dx * self.dx)

    def _face(self, q, zl, zr, hl, hr, nn, rl, rr, dt):
        el, er = zl + hl, zr + hr
        hf = torch.maximum(el, er) - torch.maximum(zl, zr)
        wet = hf > 1e-4
        hs = torch.where(wet, hf, torch.ones_like(hf))
        qn = (q - G * hs * dt * (er - el) / self.dx) / (1.0 + G * dt * nn * nn * q.abs() / hs ** (7.0 / 3.0))
        qn = torch.where(wet, qn, torch.zeros_like(qn))
        gate = (rl & (qn > 0)) | (rr & (qn < 0))            # the river never flows into the city
        return torch.where(gate, torch.zeros_like(qn), qn)

    def _step(self, r, dt):
        z, h, phi, dx = self.z, self.h, self.phi, self.dx
        # 1. faces
        qx_i = self._face(self.qx[:, 1:-1], z[:, :-1], z[:, 1:], h[:, :-1], h[:, 1:], self.nn_x, self.river[:, :-1], self.river[:, 1:], dt)
        qy_i = self._face(self.qy[1:-1, :], z[:-1, :], z[1:, :], h[:-1, :], h[1:, :], self.nn_y, self.river[:-1, :], self.river[1:, :], dt)
        # 2. limit outflows so no cell gives more water than it holds
        out = torch.zeros_like(h)
        out[:, 1:] += torch.clamp(-qx_i, min=0) * self.psi_x
        out[:, :-1] += torch.clamp(qx_i, min=0) * self.psi_x
        out[1:, :] += torch.clamp(-qy_i, min=0) * self.psi_y
        out[:-1, :] += torch.clamp(qy_i, min=0) * self.psi_y
        have, want = h * phi * dx, out * dt
        scale = torch.where((want <= have) | (want <= 0), torch.ones_like(h), have / torch.where(want > 0, want, torch.ones_like(want)))
        qx_i = qx_i * torch.where(qx_i > 0, scale[:, :-1], scale[:, 1:])
        qy_i = qy_i * torch.where(qy_i > 0, scale[:-1, :], scale[1:, :])
        self.qx[:, 1:-1] = qx_i; self.qy[1:-1, :] = qy_i
        # 3. continuity, rain, losses
        fx, fy = qx_i * self.psi_x, qy_i * self.psi_y
        net = torch.zeros_like(h)
        net[:, 1:] += fx; net[:, :-1] -= fx; net[1:, :] += fy; net[:-1, :] -= fy
        v = h * self.cell_area_phi + net * dx * dt + r * dt * dx * dx
        gone = torch.where(self.river, v - h * self.cell_area_phi,
                           torch.where(self.chan, v, torch.minimum(v, (self.soak + self.drain) * dt * dx * dx)))
        v = v - gone
        self.lost += gone
        self.h = v / self.cell_area_phi
        # 4. the model's edge: water leaves as uniform flow down the local ground slope, never faster
        if self.open_edges:
            bi, bj, ni, nj = self.bi, self.bj, self.ni, self.nj
            hb, hn = self.h[bi, bj], self.h[ni, nj]
            ok = (~self.river[bi, bj]) & (hb > 1e-4)
            slope = torch.clamp((z[ni, nj] + hn - z[bi, bj] - hb) / dx, min=1e-3)
            q = torch.clamp(hb, min=0) ** (5.0 / 3.0) * slope ** 0.5 / self.n[bi, bj]
            pa = phi[bi, bj] * dx * dx
            vout = torch.where(ok, torch.minimum(q * dx * phi[bi, bj] * dt, hb * pa), torch.zeros_like(hb))
            self.h[bi, bj] = hb - vout / pa
            self.lost[bi, bj] += vout

    def step(self, rain_mm_h, until):
        """Advance to time `until` (s) with constant rain: one rate (mm/h) or a grid of rates, one per cell."""
        r = torch.as_tensor(rain_mm_h, dtype=torch.float64, device=self.dev) / 1000.0 / 3600.0
        r = torch.broadcast_to(r, self.h.shape).clone()
        r_sum = float(r.sum())
        land = ~self.river
        has_river = bool(self.river.any())
        while self.t < until - 1e-9:
            if self.stage is not None and has_river:
                self.h = torch.where(self.river, torch.clamp(self.stage(self.t) - self.z, min=0.0), self.h)
            hm = float(torch.where(land, self.h, torch.zeros_like(self.h)).max()) if has_river else float(self.h.max())
            dt = min(self.dt_max, self.alpha * self.dx / (G * max(hm, 1e-3)) ** 0.5, until - self.t)
            self._step(r, dt)
            self.rained += r_sum * dt * self.dx * self.dx
            self.hmax = torch.maximum(self.hmax, torch.where(land, self.h, torch.zeros_like(self.h)))
            self.wet_s += dt * ((self.h > 0.10) & land)
            self.t += dt
