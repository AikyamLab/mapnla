"""The AV-map and the AR-map: ridge regression in closed form on unit-length activation pairs, and the two null maps."""
import numpy as np
import torch

from .config import SEED


def unit(a):
    a = np.asarray(a, np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def ridge(Xt, Yt, Xv, Yv, grid):
    """W, xm, ym of the centred ridge Y ~ (X - xm) W + ym on unit rows, with lambda chosen by the mean validation cosine.
    Returns (W [d_in, d_out], xm, ym, lambda, {lambda: validation cosine})."""
    Xt, Yt, Xv, Yv = unit(Xt), unit(Yt), unit(Xv), unit(Yv)
    xm, ym = Xt.mean(0), Yt.mean(0); A = Xt - xm; C = A.T @ A; B = A.T @ (Yt - ym)
    fit = lambda lam: np.linalg.solve(C + lam * np.eye(C.shape[0]), B)
    val = {lam: float((unit((Xv - xm) @ fit(lam) + ym) * Yv).sum(1).mean()) for lam in grid}
    lam = max(val, key=val.get)
    return fit(lam), xm, ym, lam, val


class AVMap:
    """z = v W^T + b on the unit donor vector v, with W [d_out, d_in] in float32, as the AV reads it."""

    def __init__(self, W, b):
        self.W, self.b = np.asarray(W, np.float32), np.asarray(b, np.float32)

    @classmethod
    def fit(cls, Xt, Yt, Xv, Yv, grid):
        W, xm, ym, lam, val = ridge(Xt, Yt, Xv, Yv, grid)
        return cls(W.T, ym - xm @ W), lam, val

    @classmethod
    def unaligned(cls, d_in, d_out):
        """The unaligned NLA: the donor vector unchanged, truncated or zero-padded to the AV's width."""
        W = np.zeros((d_out, d_in), np.float32); n = min(d_in, d_out); W[:n, :n] = np.eye(n)
        return cls(W, np.zeros(d_out))

    def __call__(self, v):
        W, b = (torch.as_tensor(x, device=v.device) for x in (self.W, self.b))
        return v @ W.T + b

    def save(self, path, **info):
        np.savez(path, W=self.W, b=self.b, **info)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["W"], z["b"])


class ARMap:
    """h = (unit(a) - xm) W + ym: an AR output back to the donor's activation space."""

    def __init__(self, W, xm, ym):
        self.W, self.xm, self.ym = (np.asarray(x, np.float32) for x in (W, xm, ym))

    @classmethod
    def fit(cls, Xt, Yt, Xv, Yv, grid):
        W, xm, ym, lam, val = ridge(Xt, Yt, Xv, Yv, grid)
        return cls(W, xm, ym), lam, val

    def __call__(self, A, device="cuda"):
        T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)
        p = T(A); p = p / p.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        with torch.no_grad():
            return ((p - T(self.xm)) @ T(self.W) + T(self.ym)).float().cpu().numpy()

    def save(self, path, **info):
        np.savez(path, W=self.W, xm=self.xm, ym=self.ym, **info)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["W"], z["xm"], z["ym"])


def random_direction(seed, width):
    """Unit Gaussian direction of one region, seeded by the region's index (float32, as the VLM receives it)."""
    u = np.random.default_rng(seed).standard_normal(width).astype(np.float32)
    return u / max(np.linalg.norm(u), 1e-12)


class RawAR:
    """The unaligned NLA's route back: the raw AR output, unchanged (the donor shares the NLA's width)."""

    def __call__(self, A):
        return np.asarray(A, np.float32)


def null_maps(Xt, Yt, Xv, Yv, grid, fitted):
    """The two null-map controls of object recognition. Shuffled: the same fit after permuting the training and validation targets.
    Random: the fitted map's singular values with random orthonormal singular vectors, and a bias that puts the training mean on the target mean."""
    rng = np.random.default_rng(SEED)
    pt, pv = rng.permutation(len(Yt)), rng.permutation(len(Yv))
    shuffled, lam, _ = AVMap.fit(Xt, np.asarray(Yt)[pt], Xv, np.asarray(Yv)[pv], grid)
    W = fitted.W.T.astype(np.float64); S = np.linalg.svd(W, compute_uv=False); k = len(S)
    U = np.linalg.qr(rng.standard_normal((W.shape[0], k)))[0]; V = np.linalg.qr(rng.standard_normal((W.shape[1], k)))[0]
    Wr = (U * S) @ V.T
    random = AVMap(Wr.T, unit(Yt).mean(0) - unit(Xt).mean(0) @ Wr)
    return shuffled, random, lam
