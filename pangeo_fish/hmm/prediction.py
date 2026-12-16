from dataclasses import dataclass, field
from typing import Any

import dask.array as da
import numpy as np
import scipy.ndimage
import torch
from tlz.functoolz import curry
from xarray.namedarray._typing import _arrayfunction_or_api as _ArrayLike
from xdggs.grid import DGGSInfo


def gaussian_filter(X, sigma, **kwargs):
    if isinstance(X, da.Array) and X.npartitions > 1:
        import dask_image.ndfilters

        return dask_image.ndfilters.gaussian_filter(X, sigma=sigma, **kwargs)
    elif isinstance(X, da.Array):
        return X.map_blocks(
            scipy.ndimage.gaussian_filter,
            sigma=sigma,
            meta=np.array((), dtype=X.dtype),
            **kwargs,
        )
    else:
        return scipy.ndimage.gaussian_filter(X, sigma=sigma, **kwargs)


@dataclass
class Predictor:
    def predict(self, X, *, mask=None):
        pass


@dataclass
class Gaussian2DCartesian(Predictor):
    sigma: float
    truncate: float = 4.0
    filter_kwargs: dict[str, Any] = field(
        default_factory=lambda: {"mode": "constant", "cval": 0}
    )

    def predict(self, X, *, mask=None):
        filtered = gaussian_filter(X, sigma=self.sigma, **self.filter_kwargs)

        if mask is None:
            return filtered

        return np.where(mask, filtered, 0)


@dataclass
class Gaussian1DHealpix(Predictor):
    cell_ids: _ArrayLike
    grid_info: DGGSInfo

    sigma: float
    truncate: float = 4.0
    kernel_size: int | None = None
    weights_threshold: float | None = None

    pad_kwargs: dict[str, Any] = field(
        default_factory=lambda: {"mode": "constant", "constant_value": 0}
    )
    optimize_convolution: bool = True

    def __post_init__(self):
        import healpix_convolution as hc
        import healpix_convolution.padding
        import opt_einsum

        ring = hc.kernels.gaussian.compute_ring(
            self.grid_info.level, self.sigma, self.truncate, self.kernel_size
        )
        self.padder = hc.padding.pad(
            self.cell_ids, grid_info=self.grid_info, ring=ring, **self.pad_kwargs
        )
        self.new_cell_ids, self.kernel = hc.kernels.gaussian_kernel(
            self.cell_ids,
            grid_info=self.grid_info,
            sigma=self.sigma,
            truncate=self.truncate,
            kernel_size=self.kernel_size,
            weights_threshold=self.weights_threshold,
        )

        if self.optimize_convolution:
            self.convolve = opt_einsum.contract_expression(
                "...a,ba->...b", self.padder.cell_ids.shape, self.kernel, constants=[1]
            )
        else:
            from healpix_convolution.convolution import convolve

            self.convolve = curry(convolve, kernel=self.kernel)

    def predict(self, X, *, mask=None):
        padded = self.padder.apply(X)
        filtered = self.convolve(padded)

        if mask is None:
            return filtered

        return np.where(mask, filtered, 0)


import warnings


@dataclass
class Foscat1DHealpix(Predictor):
    cell_ids: _ArrayLike
    grid_info: DGGSInfo

    sigma: float  # en radians
    kernel_size: int | None = None
    max_kernel_size: int | None = 33

    def __post_init__(self):
        import foscat.SphericalStencil as sc

        nside = 2**self.grid_info.level

        # # sigma_opt: convert sigma (radians) to pixels
        sigma_opt = (
            self.sigma / np.sqrt(np.pi)
        ) * nside  # sometimes add a 3* next to pi

        radius = int(
            np.ceil(3 * sigma_opt)
        )  # truncation at 3 sigma, independent of the factor removed above
        kernel_size = 2 * radius + 1

        if self.max_kernel_size is not None and kernel_size > self.max_kernel_size:
            warnings.warn(
                f"kernel_size truncated from {kernel_size} to {self.max_kernel_size} "
                f"(sigma_opt={sigma_opt:.2f}): the actual Gaussian kernel will be truncated, "
                f"so the effective sigma will be smaller than requested for this sigma.",
                RuntimeWarning,
            )
            kernel_size = self.max_kernel_size
            kernel_size -= 1 - kernel_size % 2

        self.kernel_size = kernel_size
        # self.kernel_size = 33#

        self.stencil = sc.SphericalStencil(
            nside, int(self.kernel_size), cell_ids=self.cell_ids
        )

        xx, yy = np.meshgrid(
            np.arange(self.kernel_size) - self.kernel_size // 2,
            np.arange(self.kernel_size) - self.kernel_size // 2,
        )
        W = np.exp(-(xx**2 + yy**2) / (sigma_opt**2))
        W = W / W.sum()

        self.W_tensor = self.stencil.to_tensor(W).reshape(1, 1, self.kernel_size**2)

    def _ensure_bcp(self, arr: np.ndarray):
        """
        Ensure (B, C, P).
        """
        n_cells = self.cell_ids.shape[0]
        a = np.array(arr)
        if a.ndim == 1:
            return a.reshape(1, 1, -1), ("1d", a.shape)
        if a.ndim == 2:
            # cas (B, P)
            if a.shape[1] == n_cells:
                return a.reshape(a.shape[0], 1, a.shape[1]), ("2d_bp", a.shape)
            # cas (P, something) improbable : si first dim correspond à n_cells -> (1,1,P)
            if a.shape[0] == n_cells:
                return a.reshape(1, 1, a.shape[0]), ("2d_p?", a.shape)
            # fallback
            return a.reshape(1, 1, -1), ("2d_fallback", a.shape)
        if a.ndim == 3:
            return a, ("3d", a.shape)
        raise ValueError(f"Unsupported input ndim={a.ndim} for convolution")

    def _restore_shape(self, out: np.ndarray, original_info):
        """
        `out` (of shape (B,C,P)) to 1D
        """
        kind, orig_shape = original_info
        B, C, P = out.shape
        if kind == "1d":
            # renvoyer (P,)
            return out.reshape(
                P,
            )
        if kind == "2d_bp":
            # origine (B, P)
            return out.reshape(orig_shape[0], orig_shape[1])
        if kind == "2d_fallback":
            return out.reshape(1, P)
        # 3d : conserver
        return out

    def predict(self, X, mask=None):

        bcp, original_info = self._ensure_bcp(X)
        im_t = self.stencil.to_tensor(bcp)

        out_t = self.stencil.Convol_torch(im_t, self.W_tensor)
        out_np = self.stencil.to_numpy(out_t)

        filtered = self._restore_shape(out_np, original_info)
        if mask is not None:
            filtered = np.where(mask, filtered, 0)
        return filtered


@dataclass
@dataclass
class UpDownGaussian1DHealpix(Predictor):
    cell_ids: _ArrayLike
    grid_info: DGGSInfo

    sigma: float  # in radians
    kernel_sz: int | None = None  # nominal kernel size (fine resolution)
    max_compact_kernel_sz: int = (
        7  # upper bound on the compact kernel (coarse resolution)
    )
    ellipsoid: str = None
    device: str = "cpu"
    dtype: any = torch.float32

    def __post_init__(self):
        import healpix_geo.nested as hpg_n
        from healpix_analyse import LargeConv

        nside = 2**self.grid_info.level

        # --- sigma_opt: sigma (radians) -> fine grid pixels ---
        sigma_opt = (self.sigma / np.sqrt(np.pi)) * nside  # 3*
        radius = int(np.ceil(3 * sigma_opt))
        if self.kernel_sz is None:
            self.kernel_sz = 2 * radius + 1
        if self.ellipsoid is None:
            self.ellipsoid = self.cell_ids.attrs.get("ellipsoid")
        # --- 1. Build the multi-resolution operator ---
        self.layer = LargeConv(
            level=self.grid_info.level,
            in_channels=1,
            out_channels=1,
            kernel_sz=self.kernel_sz,
            max_compact_kernel_sz=self.max_compact_kernel_sz,
            cell_ids=self.cell_ids,
            ellipsoid=self.ellipsoid,
            weight_norm="l1",
            up_norm="col_l1",
            device=self.device,
            dtype=self.dtype,
        )

        coarse_nside = self.layer.coarse_nside
        k = self.layer.compact_kernel_sz
        n_cells = len(self.cell_ids)
        centre_index = n_cells // 2

        # --- 2. Measure the blur introduced by Down/Up alone (compact kernel = identity impulse) ---
        identity_kernel = np.zeros((1, 1, k * k), dtype=np.float32)
        identity_kernel[0, 0, k * k // 2] = 1.0
        self.layer.set_compact_kernel(
            identity_kernel, bias=np.zeros(1, dtype=np.float32), requires_grad=False
        )

        impulse = np.zeros(n_cells, dtype=np.float32)
        impulse[centre_index] = 1.0
        response_downup_only = self.layer(impulse)

        # lon, lat = hp.pix2ang(nside, self.cell_ids, nest=True, lonlat=True)  # degrees
        lon, lat = hpg_n.healpix_to_lonlat(
            self.cell_ids, self.grid_info.level, ellipsoid=self.layer.ellipsoid
        )

        sigma_downup_deg = self._measure_effective_sigma(
            response_downup_only, lon, lat, centre_index
        )
        sigma_downup_rad = np.radians(sigma_downup_deg)

        # --- 3. Residual in quadrature (everything in radians) ---
        residual2 = self.sigma**2 - sigma_downup_rad**2
        if residual2 <= 0:
            # Down/Up already blurs more than requested: near-pointwise compact kernel
            warnings.warn(
                f"Requested sigma ({self.sigma:.2e} rad) is less than or equal to the "
                f"intrinsic blur of Down/Up ({sigma_downup_rad:.2e} rad) for this geometry. "
                f"The compact kernel will be nearly pointwise; the effective blur will be "
                f"dominated by Down/Up and cannot be reduced further.",
                RuntimeWarning,
            )
            sigma_residual_rad = 0.0
        else:
            sigma_residual_rad = np.sqrt(residual2)

        # --- 4. Convert the residual (radians) -> coarse grid pixels ---
        sigma_compact = (sigma_residual_rad / np.sqrt(np.pi)) * coarse_nside
        sigma_compact = max(sigma_compact, 1e-6)  # avoid division by 0 in the kernel

        # --- 5. Build the actual compact Gaussian kernel ---
        xx, yy = np.meshgrid(
            np.arange(k) - k // 2,
            np.arange(k) - k // 2,
        )
        W = np.exp(-(xx**2 + yy**2) / (sigma_compact**2))
        W = W / W.sum()
        W = W.reshape(1, 1, k**2).astype(np.float32)

        self.layer.set_compact_kernel(
            W, bias=np.zeros(1, dtype=np.float32), requires_grad=False
        )

        # kept for diagnostics / debugging afterwards
        self.sigma_downup_rad = sigma_downup_rad
        self.sigma_compact_px = sigma_compact

    @staticmethod
    def _measure_effective_sigma(response, lon, lat, centre_index):
        # lon, lat en degrés (lonlat=True)
        c_lon, c_lat = lon[centre_index], lat[centre_index]
        dlon = ((lon - c_lon + 180.0) % 360.0) - 180.0
        dlat = lat - c_lat
        r2 = dlon**2 + dlat**2
        w = np.abs(response)
        w = w / w.sum()
        sigma2 = np.sum(w * r2) / 2.0
        return np.sqrt(sigma2)

    def _ensure_bcp(self, arr):
        n_cells = self.cell_ids.shape[0]
        a = np.array(arr)
        if a.ndim == 1:
            return a.reshape(1, 1, -1), ("1d", a.shape)
        if a.ndim == 2:
            if a.shape[1] == n_cells:
                return a.reshape(a.shape[0], 1, a.shape[1]), ("2d_bp", a.shape)
            if a.shape[0] == n_cells:
                return a.reshape(1, 1, a.shape[0]), ("2d_p?", a.shape)
            return a.reshape(1, 1, -1), ("2d_fallback", a.shape)
        if a.ndim == 3:
            return a, ("3d", a.shape)
        raise ValueError(f"Unsupported input ndim={a.ndim} for convolution")

    def _restore_shape(self, out, original_info):
        kind, orig_shape = original_info
        B, C, P = out.shape
        if kind == "1d":
            return out.reshape(
                P,
            )
        if kind == "2d_bp":
            return out.reshape(orig_shape[0], orig_shape[1])
        if kind == "2d_fallback":
            return out.reshape(1, P)
        return out

    def predict(self, X, mask=None):
        bcp, original_info = self._ensure_bcp(X)
        out = self.layer(bcp)
        out_np = out if isinstance(out, np.ndarray) else out.detach().cpu().numpy()

        filtered = self._restore_shape(out_np, original_info)
        if mask is not None:
            filtered = np.where(mask, filtered, 0)
        return filtered


import numpy as np
import scipy.sparse as sp
import healpix_geo.nested as hgn
from dataclasses import dataclass

from pangeo_fish.hmm.decode import get_neighbours



def build_diffusion_operator(neighbours, kappa):
    """
    Matrice creuse symétrique, colonnes et lignes sommant à 1 (flux nul).
    """
    if not 0 < kappa <= 1 / 8:
        raise ValueError(f"kappa doit être dans ]0, 1/8], reçu {kappa}")

    n, k = neighbours.shape
    flat = neighbours.ravel()
    valid = flat >= 0
    rows = np.repeat(np.arange(n), k)[valid]
    cols = flat[valid]

    off = sp.csr_matrix((np.full(rows.size, kappa), (rows, cols)), shape=(n, n))
    degree = np.bincount(rows, minlength=n)
    diag = sp.diags(1.0 - kappa * degree)

    return (off + diag).tocsr()

def build_diffusion_operator_adaptive(neighbours, K):
    """
    Sparse symmetric operator from per-edge weights K (N, 8).
    neighbours: (N, 8) indices in cell_ids, -1 outside the domain.
    K: (N, 8) edge weights, zero where neighbours is -1.
    """
    N = neighbours.shape[0]
    valid = neighbours >= 0
    rows = np.repeat(np.arange(N), 8)[valid.ravel()]
    cols = neighbours.ravel()[valid.ravel()]
    vals = K.ravel()[valid.ravel()]

    diag = 1.0 - K.sum(axis=1)
    if diag.min() < 0:
        raise ValueError("row sum > 1: increase n")

    rows = np.concatenate([rows, np.arange(N)])
    cols = np.concatenate([cols, np.arange(N)])
    vals = np.concatenate([vals, diag])

    return sp.csr_matrix((vals, (rows, cols)), shape=(N, N))

@dataclass
class DiffusionHealpix:
    cell_ids: np.ndarray
    grid_info: object
    sigma: float                      # en radians
    variance_per_kappa: float = 7.9   # en unités de cellules, mesuré sur HEALPix niveau 10
    adaptive: bool = False            # expérimental, sans gain pour l'instant
    n_steps: int = field(init=False)
    kappa: float = field(init=False)

    def __post_init__(self):
        level = self.grid_info.level
        self.neighbours = get_neighbours(self.cell_ids, level)

        if self.adaptive:
            from pangeo_fish.hmm.decode import adaptive_edges
            nb, valid, K, n = adaptive_edges(self.cell_ids, level, self.sigma, ellipsoid="sphere")
            self.n_steps = n
            self.kappa = None
            self.operator = build_diffusion_operator_adaptive(nb, K)
            return

        pix_rad = np.sqrt(4 * np.pi / (12 * (2**level) ** 2))
        sigma_cells = self.sigma / pix_rad

        self.n_steps = int(np.ceil(1.2 * 8 * sigma_cells**2 / self.variance_per_kappa))
        self.kappa = sigma_cells**2 / (self.n_steps * self.variance_per_kappa)
        if not 0 < self.kappa <= 1 / 8:
            raise ValueError(f"kappa doit être dans ]0, 1/8], reçu {self.kappa}")
        self.operator = build_diffusion_operator(self.neighbours, self.kappa)

    def predict(self, X, *, mask=None):
        # mask ignoré : les murs sont dans la matrice (flux nul)
        state = np.asarray(X, dtype=float)
        for _ in range(self.n_steps):
            state = self.operator @ state
        return state

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import torch
from healpix_analyse.convol import HealPixConv  


@dataclass
class DiffusionHealpixConv:
    cell_ids: np.ndarray
    grid_info: object
    sigma: float                      # en radians
    variance_per_kappa: float = 7.98  # provisoire, à recalibrer pour HealPixConv
    n_steps: int = field(init=False)
    kappa: float = field(init=False)
    ellipsoid : str = "sphere"
    def __post_init__(self):
        level = self.grid_info.level
        nside = 2**level
        pix_rad = np.sqrt(4 * np.pi / (12 * nside**2))
        sigma_cells = self.sigma / pix_rad

        self.n_steps = int(np.ceil(1.2 * 8 * sigma_cells**2 / self.variance_per_kappa))
        self.kappa = sigma_cells**2 / (self.n_steps * self.variance_per_kappa)
        if not 0 < self.kappa <= 1 / 8:
            raise ValueError(f"kappa doit être dans ]0, 1/8], reçu {self.kappa}")

        self.conv = HealPixConv(
            level=level,
            in_channels=1,
            out_channels=1,
            kernel_sz=3,
            n_gauges=1,
            gauge_type="phi",
            cell_ids=self.cell_ids,
            nest=True,
            use_norm=False,
            ellipsoid=self.ellipsoid,
            dtype=torch.float64,
            cache_dir=None,
        )

        # Noyau fixe : 1 - 8κ au centre, κ sur les 8 voisins (ordre p = ligne*3 + colonne)
        W = np.full((3, 3), self.kappa)
        W[1, 1] = 1 - 8 * self.kappa
        with torch.no_grad():
            self.conv.weight.copy_(torch.as_tensor(W.reshape(1, 1, 1, 9), dtype=torch.float64))
            self.conv.bias.zero_()
        self.conv.weight.requires_grad_(False)
        self.conv.bias.requires_grad_(False)

        self.col_sum = self._column_sums()

    def _column_sums(self):
        """Masse totale envoyée par chaque pixel, calculée à partir des buffers réels."""
        conv = self.conv
        K, P = conv.K, conv.P

        so = conv._sort_order.cpu().numpy()                      # position triée -> indice cell_ids
        pos = conv._pos_safe[:, 0, :].cpu().numpy()              # [4, K*P]
        wn = conv._w_norm[:, 0, :].cpu().numpy()                 # [4, K*P]
        kern = np.tile(conv.weight.detach()[0, 0, 0, :].cpu().numpy(), K)  # [K*P]

        vals = (wn * kern[None, :]).ravel()
        rows = np.tile(np.repeat(np.arange(K), P), 4)            # sortie k
        cols = so[pos.ravel()]                                   # source j

        M = sp.csr_matrix((vals, (rows, cols)), shape=(K, K))
        c = np.asarray(M.sum(axis=0)).ravel()
        if np.any(c <= 0):
            raise ValueError("pixel sans masse sortante : vérifier cell_ids et le noyau")
        return c

    def predict(self, X, mask=None):
        # mask ignoré : les murs sont traités par la convolution et les colonnes normalisées
        x = np.asarray(X, dtype=np.float64).reshape(-1)
        with torch.no_grad():
            for _ in range(self.n_steps):
                x = self.conv(x / self.col_sum)
        return x