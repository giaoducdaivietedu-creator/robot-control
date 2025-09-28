# utils/action_smoother.py
# New: HC/T+H spectral smoother (DCT-II analysis, DCT-III synthesis; last-sample pickoff)
import numpy as np
from scipy.fft import dct, idct

class HCSmoother:
    def __init__(self,
                 action_dim: int,
                 W: int = 32,
                 p: int = 2,
                 gamma: float = 0.18,
                 delta: float = 0.02,
                 rho: float = 0.25,        # top-fraction subject to cap
                 cap_c: float = 0.85,      # cap value in (0,1)
                 adaptive: bool = True,
                 eta: float = 0.6,
                 sigma2: float = 1e-2,
                 ema_alpha: float = 0.9):
        assert W >= 8 and W % 2 == 0
        self.D = action_dim
        self.W = W
        self.p = p
        self.gamma = gamma
        self.delta = delta
        self.rho = rho
        self.cap_c = cap_c
        self.adaptive = adaptive
        self.eta = eta
        self.sigma2 = sigma2
        self.ema_alpha = float(ema_alpha)

        # Ring buffer [D, W]
        self.buf = np.zeros((action_dim, W), dtype=np.float64)
        self._len = 0

        # Hann window, normalized so DC passes ~1 at last sample
        n = np.arange(W, dtype=np.float64)
        w = 0.5 - 0.5 * np.cos(2 * np.pi * n / (W - 1))
        self.w = w / (w.sum() / W)

        # Neumann Laplacian eigenvalues for DCT-II grid
        k = np.arange(W, dtype=np.float64)
        lam = 2.0 - 2.0 * np.cos(np.pi * k / W)
        self.lam_p = lam ** p
        self.lam_2p = lam ** (2 * p)

        # Decision-directed PSD estimate
        self.psd_ema = np.zeros((action_dim, W), dtype=np.float64)

        # Precompute indices for cap
        self.k_cap = int((1.0 - self.rho) * W)

    def reset(self):
        self.buf.fill(0.0)
        self._len = 0
        self.psd_ema.fill(0.0)

    def _gain_per_row(self, Xrow: np.ndarray) -> np.ndarray:
        # Prior
        G_prior = 1.0 / (1.0 + self.gamma * self.lam_p + self.delta * self.lam_2p)
        if not self.adaptive:
            G = G_prior.copy()
        else:
            # Decision-directed Sxx (EMA)
            self.psd_ema_row = self.ema_alpha * self.psd_ema_row + (1 - self.ema_alpha) * (Xrow ** 2)
            G_wien = self.psd_ema_row / (self.psd_ema_row + self.sigma2)
            G = self.eta * G_wien + (1.0 - self.eta) * G_prior

        # Hard cap on the very top end (optional)
        if self.k_cap < self.W:
            G[self.k_cap:] = np.minimum(G[self.k_cap:], self.cap_c)

        # Monotone non-increasing projection (light isotonic)
        for t in range(1, self.W):
            if G[t] > G[t - 1]:
                G[t] = G[t - 1]
        return G

    def __call__(self, a_raw: np.ndarray) -> np.ndarray:
        # Shift and push
        self.buf = np.roll(self.buf, -1, axis=1)
        self.buf[:, -1] = a_raw
        self._len = min(self._len + 1, self.W)

        # Not enough history yet → pass-through (light clip is fine)
        if self._len < self.W:
            return np.clip(a_raw, -1.0, 1.0)

        # Windowed analysis
        xw = self.buf * self.w  # (D, W)
        X = dct(xw, type=2, norm='ortho', axis=1)

        # Row-wise gains (keep EMA per row)
        Y = np.empty_like(X)
        for i in range(self.D):
            self.psd_ema_row = self.psd_ema[i]
            G = self._gain_per_row(X[i])
            self.psd_ema[i] = self.psd_ema_row
            Y[i] = G * X[i]

        # Synthesis and last-sample pickoff (online)
        y = idct(Y, type=2, norm='ortho', axis=1)   # (D, W)
        a_sm = np.clip(y[:, -1], -1.0, 1.0)
        return a_sm
