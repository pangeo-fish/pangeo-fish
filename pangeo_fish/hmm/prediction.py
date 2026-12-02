import re
from dataclasses import dataclass, field
from typing import Any

import dask.array as da
import numpy as np
import scipy.ndimage
import torch
from tlz.functoolz import curry
from xarray.namedarray._typing import _arrayfunction_or_api as _ArrayLike
from xdggs.grid import DGGSInfo

from pangeo_fish.dggs import canonical_ellipsoid, resolve_ellipsoid
from pangeo_fish.hmm.legacy_radians import legacy_km_to_radians
from pangeo_fish.lengths import length_to_km


def _predictor_ellipsoid(ellipsoid, cell_ids, grid_info):
    """The ellipsoid a predictor works on.

    In order: the explicit argument, the ellipsoid recorded in ``grid_info``
    (the usual call passes numpy ``cell_ids``, which have no attributes), and
    the attribute of ``cell_ids``. A grid that records none gets the default
    ellipsoid, with a :class:`~pangeo_fish.dggs.MissingEllipsoidWarning`.
    """
    if ellipsoid is None:
        ellipsoid = getattr(grid_info, "ellipsoid", None)
    if ellipsoid is None:
        attrs = getattr(cell_ids, "attrs", {})
        ellipsoid = attrs.get("ellipsoid") or None
    if ellipsoid is None:
        return resolve_ellipsoid(None, stacklevel=3)
    return canonical_ellipsoid(ellipsoid)


def _is_wgs84(ellipsoid):
    """Whether ``ellipsoid`` is WGS84, as a name or as the parameters of xdggs 0.7."""
    try:
        return canonical_ellipsoid(ellipsoid) == "WGS84"
    except (ValueError, TypeError):
        return False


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


def _layer_adjoint(layer, values):
    """Apply the transpose of a linear torch layer to ``values``.

    ``values`` has the shape the layer expects (``[B, C, N]``). The transpose is the
    vector-Jacobian product of the layer, so it is exact for every linear layer
    (the layers used here have no bias and no normalisation).
    """
    values = np.asarray(values)
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.zeros(
            values.shape, dtype=layer.dtype, device=layer.device, requires_grad=True
        )
        y = layer(x)
        cotangent = torch.as_tensor(values, dtype=y.dtype, device=y.device)
        (adjoint,) = torch.autograd.grad(y, x, grad_outputs=cotangent.reshape(y.shape))
    return adjoint.detach().cpu().numpy()


@dataclass
class Predictor:
    """Movement model: ``predict`` moves probability mass one time step forward.

    ``predict(X)`` computes ``A @ X`` where ``A[i, j]`` is the weight of moving from
    cell ``j`` to cell ``i``. The backward pass of the smoother needs the transpose,
    ``A.T @ X``. A predictor whose operator is not symmetric defines it as
    ``predict_backward``. A predictor without a ``predict_backward`` method is
    treated as symmetric (``A.T == A``): :func:`pangeo_fish.hmm.filter.backward`
    then applies ``predict`` in the backward pass.
    """

    def predict(self, X, *, mask=None):
        pass


@dataclass
class Gaussian2DCartesian(Predictor):
    """Gaussian filter on a regular x/y grid. ``sigma`` is in pixels, not km."""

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
    """Gaussian filter of ``healpix-convolution`` (``conv_method="HealpixConv"``).

    Legacy path (issues #258, #259 and #270): the backend only knows radians on a
    sphere, so ``sigma`` (km) is converted with
    :py:mod:`pangeo_fish.hmm.legacy_radians`, exact on a sphere and an
    approximation on WGS84.
    Replacement in ``healpix_analyse``: ``GaussianHealpixAnalyse``
    (``gaussian_filter_operator(sigma_m=)``).
    """

    cell_ids: _ArrayLike
    grid_info: DGGSInfo

    sigma: float  # in km per time step
    truncate: float = 4.0
    kernel_size: int | None = None
    weights_threshold: float | None = None

    pad_kwargs: dict[str, Any] = field(
        default_factory=lambda: {"mode": "constant", "constant_value": 0}
    )
    optimize_convolution: bool = True
    ellipsoid: Any = None

    def __post_init__(self):
        self.sigma = length_to_km(self.sigma, "sigma")  # km: numbers or pint
        import healpix_convolution as hc
        import healpix_convolution.padding
        import opt_einsum

        self.ellipsoid = _predictor_ellipsoid(
            self.ellipsoid, self.cell_ids, self.grid_info
        )
        # healpix-convolution works in radians
        self.sigma_rad = float(legacy_km_to_radians(self.sigma, self.ellipsoid))
        ring = hc.kernels.gaussian.compute_ring(
            self.grid_info.level, self.sigma_rad, self.truncate, self.kernel_size
        )
        self.padder = hc.padding.pad(
            self.cell_ids, grid_info=self.grid_info, ring=ring, **self.pad_kwargs
        )
        self.new_cell_ids, self.kernel = hc.kernels.gaussian_kernel(
            self.cell_ids,
            grid_info=self.grid_info,
            sigma=self.sigma_rad,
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

    def predict_backward(self, X, *, mask=None):
        """Transpose of ``predict`` (transposed kernel, padding dropped)."""
        from healpix_convolution.padding import ConstantPadding

        padder = self.padder
        if not isinstance(padder, ConstantPadding) or padder.constant_value != 0:
            raise NotImplementedError(
                "predict_backward needs zero constant padding; "
                f"got {type(self.padder).__name__}."
            )
        if not hasattr(self, "_kernel_T"):
            # transposed kernel in CSR form, built once
            self._kernel_T = self.kernel.to_scipy_sparse().T.tocsr()
            n_padded = self.padder.cell_ids.shape[0]
            inserted = np.asarray(self.padder.insert_indices)
            # np.insert places the values at insert_indices + (rank among inserts)
            positions = inserted + np.arange(inserted.size)
            self._kept = np.delete(np.arange(n_padded), positions)

        if hasattr(X, "compute"):
            X = X.compute()
        X = np.asarray(X)
        flat = X.reshape(-1, X.shape[-1])
        padded = (self._kernel_T @ flat.T).T
        adjoint = padded[:, self._kept].reshape(*X.shape[:-1], -1)
        if mask is None:
            return adjoint

        return np.where(mask, adjoint, 0)


import warnings


@dataclass
class GaussianHealpixAnalyse(Predictor):
    """Gaussian movement kernel from ``healpix_analyse``, built once per sigma.

    The weights are computed once (``gaussian_filter_operator``) and applied at
    every time step with ``apply_filter_operator``.  ``sigma`` is in km per time
    step; ``healpix_analyse`` takes metres, so it is multiplied by 1000 (no
    radius is involved).
    ``normalization="full_disc"`` (default) reproduces the zero padding of
    ``Gaussian1DHealpix`` (mass that leaves the domain is lost);
    ``"source"`` conserves the total mass of the input.

    With ``land_barrier=True`` the non-ocean cells (``blocked_cells``, a
    list of cell ids) are passed to the operator: the kernel is then measured
    through water and no mass crosses land.
    """

    cell_ids: _ArrayLike
    grid_info: DGGSInfo

    sigma: float  # in km per time step
    truncate: float = 4.0
    normalization: str = "full_disc"
    width_rule: str = "matched"
    land_barrier: bool = False
    blocked_cells: Any = None

    def __post_init__(self):
        self.sigma = length_to_km(self.sigma, "sigma")  # km: numbers or pint
        from healpix_analyse import gaussian_filter_operator

        if self.normalization not in ("full_disc", "source"):
            raise ValueError(
                f'Unknown normalization "{self.normalization}". '
                'Expected "full_disc" or "source".'
            )
        if self.land_barrier and self.blocked_cells is None:
            raise ValueError(
                "land_barrier=True needs blocked_cells (the ids of the non-ocean cells)."
            )

        ellipsoid = getattr(self.grid_info, "ellipsoid", None)
        if ellipsoid is not None and not _is_wgs84(ellipsoid):
            raise NotImplementedError(
                "GaussianHealpixAnalyse supports the WGS84 ellipsoid only; "
                f"got {ellipsoid!r}."
            )

        self.operator = gaussian_filter_operator(
            np.asarray(self.cell_ids),
            self.grid_info.level,
            sigma_m=self.sigma * 1000.0,  # km to metres
            ellipsoid="WGS84",
            truncate=self.truncate,
            normalization=self.normalization,
            width_rule=self.width_rule,
            blocked_cells=(
                np.asarray(self.blocked_cells) if self.land_barrier else None
            ),
        )

    def predict(self, X, *, mask=None):
        from healpix_analyse import apply_filter_operator

        if hasattr(X, "compute"):
            X = X.compute()
        X = np.asarray(X)
        filtered = apply_filter_operator(X, *self.operator)
        if np.issubdtype(X.dtype, np.floating):
            filtered = filtered.astype(X.dtype, copy=False)

        if mask is None:
            return filtered

        return np.where(mask, filtered, 0)

    def predict_backward(self, X, *, mask=None):
        """Transpose of ``predict``, from the transposed sparse operator."""
        from healpix_analyse import apply_filter_operator
        from scipy.sparse import csr_matrix

        if not hasattr(self, "_adjoint"):
            indptr, indices, weights, size = self.operator
            self._adjoint = csr_matrix(
                (weights, indices, indptr), shape=(len(indptr) - 1, size)
            ).T.tocsr()
        adjoint = self._adjoint

        if hasattr(X, "compute"):
            X = X.compute()
        X = np.asarray(X)
        filtered = apply_filter_operator(
            X, adjoint.indptr, adjoint.indices, adjoint.data, adjoint.shape[1]
        )
        if np.issubdtype(X.dtype, np.floating):
            filtered = filtered.astype(X.dtype, copy=False)

        if mask is None:
            return filtered

        return np.where(mask, filtered, 0)


@dataclass
class GaussianMixedHealpixAnalyse(Predictor):
    """Gaussian movement kernel on a mixed-level grid, from ``healpix_analyse``.

    The operators come from a :py:class:`pangeo_fish.hmm.mixed.MixedWaterKernels`,
    which builds one per sigma and keeps a bounded number of them. The predictor
    holds no operator itself, so the memory stays bounded by that cache.

    The state is a probability MASS per leaf, not a density. The operator moves
    mass in proportion to leaf area times wet fraction, and the weights that leave
    one leaf sum to one: the total mass is conserved. Mass on a blocked leaf and NaN
    are dropped, as in the uniform predictor, so an initial distribution must be
    built as mass per leaf and must not sit on blocked leaves.

    ``sigma`` is in km per time step. ``predict`` computes ``A @ X`` and
    ``predict_backward`` ``A.T @ X``, with the transpose from the library. This
    predictor runs on the CPU only.

    Every term is on the leaves of ``kernels.leaf_set`` in the same order. An
    ``xarray`` argument with a ``zuniq`` coordinate is checked against it before
    any computation and never reordered; a plain array is taken as given.
    """

    kernels: Any
    sigma: float  # in km per time step

    def __post_init__(self):
        self.sigma = length_to_km(self.sigma, "sigma")  # km: numbers or pint

    def _check_terms(self, X, mask):
        from pangeo_fish.mixed import check_same_leaves

        for term, name in ((X, "X"), (mask, "mask")):
            coords = getattr(term, "coords", None)
            if coords is not None and "zuniq" in coords:
                check_same_leaves(
                    self.kernels.leaf_set, term, names=("the kernel leaf set", name)
                )

    def _apply(self, operator, X, mask):
        from healpix_analyse import apply_filter_operator

        if hasattr(X, "compute"):
            X = X.compute()
        X = np.asarray(X)
        filtered = apply_filter_operator(X, *operator)
        if np.issubdtype(X.dtype, np.floating):
            filtered = filtered.astype(X.dtype, copy=False)
        if mask is None:
            return filtered
        return np.where(np.asarray(mask), filtered, 0)

    def predict(self, X, *, mask=None):
        self._check_terms(X, mask)  # before any operator is built
        return self._apply(self.kernels.operator(self.sigma), X, mask)

    def predict_backward(self, X, *, mask=None):
        """Transpose of ``predict``."""
        self._check_terms(X, mask)
        return self._apply(self.kernels.transpose(self.sigma), X, mask)


@dataclass
@dataclass
class OldUpDownGaussian1DHealpix(Predictor):
    """Previous Down/Up predictor, kept for comparison.

    Legacy path (issues #258, #259 and #270): the backend only knows radians on a
    sphere, so ``sigma`` (km) is converted with
    :py:mod:`pangeo_fish.hmm.legacy_radians`, exact on a sphere and an
    approximation on WGS84.
    Replacement in ``healpix_analyse``: ``LargeConv.from_gaussian(sigma_m=)``.
    """

    cell_ids: _ArrayLike
    grid_info: DGGSInfo

    sigma: float  # in km per time step
    kernel_sz: int | None = None  # nominal kernel size (fine resolution)
    max_compact_kernel_sz: int = (
        7  # upper bound on the compact kernel (coarse resolution)
    )
    ellipsoid: str = None
    device: str = "cpu"
    dtype: any = torch.float32

    def __post_init__(self):
        self.sigma = length_to_km(self.sigma, "sigma")  # km: numbers or pint
        import healpix_geo.nested as hpg_n
        from healpix_analyse import LargeConv

        nside = 2**self.grid_info.level

        self.ellipsoid = _predictor_ellipsoid(
            self.ellipsoid, self.cell_ids, self.grid_info
        )
        self.sigma_rad = float(legacy_km_to_radians(self.sigma, self.ellipsoid))

        # --- sigma_opt: sigma (radians) -> fine grid pixels ---
        sigma_opt = (self.sigma_rad / np.sqrt(np.pi)) * nside  # 3*
        radius = int(np.ceil(3 * sigma_opt))
        if self.kernel_sz is None:
            self.kernel_sz = 2 * radius + 1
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
        residual2 = self.sigma_rad**2 - sigma_downup_rad**2
        if residual2 <= 0:
            # Down/Up already blurs more than requested: near-pointwise compact kernel
            warnings.warn(
                f"Requested sigma ({self.sigma_rad:.2e} rad) is less than or equal to "
                "the "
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

    def predict_backward(self, X, mask=None):
        """Transpose of ``predict`` (vector-Jacobian product of the linear layer)."""
        bcp, original_info = self._ensure_bcp(X)
        filtered = self._restore_shape(_layer_adjoint(self.layer, bcp), original_info)
        if mask is not None:
            filtered = np.where(mask, filtered, 0)
        return filtered

    def check_impulse_response(self, centre_index=None):
        """Diagnostic: apply the filter to a Dirac and measure the effective sigma.

        Returns a dict with the requested and measured sigma (radians), their
        ratio, and the total mass of the response.
        """
        import healpix_geo.nested as hpg_n

        n = len(self.cell_ids)
        c = n // 2 if centre_index is None else int(centre_index)

        x = np.zeros(n, dtype=np.float32)
        x[c] = 1.0
        resp = np.asarray(self.predict(x)).ravel()

        lon, lat = hpg_n.healpix_to_lonlat(
            np.asarray(self.cell_ids),
            self.grid_info.level,
            ellipsoid=self.layer.ellipsoid,
        )

        # drop float32 noise so it does not count as weight at large distances
        resp_clean = np.clip(resp, 0.0, None)
        resp_clean[resp_clean < 1e-6 * resp_clean.max()] = 0.0

        s_measured = self._effective_sigma(resp_clean, lon, lat, c)
        return {
            "sigma_requested": self.sigma_rad,
            "sigma_measured": s_measured,
            "ratio": s_measured / self.sigma_rad,
            "mass": float(resp.sum()),
            "sigma_downup": self.sigma_downup_rad,
            "n_levels": self.layer.n_levels,
            "cap_used": self.max_compact_kernel_sz_used,
        }


from healpix_analyse import LargeConv


@dataclass
class UpDownGaussian1DHealpix(Predictor):
    """Gaussian filter on a HEALPix patch, built on a multi-resolution LargeConv.

    Legacy path (issues #258, #259 and #270): the backend only knows radians on a
    sphere, so ``sigma`` (km) is converted with
    :py:mod:`pangeo_fish.hmm.legacy_radians`, exact on a sphere and an
    approximation on WGS84.
    Replacement in ``healpix_analyse``: ``LargeGaussianHealpixAnalyse``
    (``LargeConv.from_gaussian(sigma_m=)``, the hand-made calibration here is what
    ``gaussian_plan`` does).

    The target blur ``sigma`` (km per time step,
    converted to radians with
    the radius of the ellipsoid) is split in quadrature
    between the intrinsic blur
    of the Down/Up operators and a compact Gaussian
    kernel applied at the
    coarse resolution.
    """

    cell_ids: _ArrayLike
    grid_info: DGGSInfo

    sigma: float  # target standard deviation, in km per time step
    kernel_sz: int | None = None  # nominal kernel size (fine resolution)
    max_compact_kernel_sz: int = 7  # starting cap on the compact kernel size
    max_compact_kernel_sz_cap: int = 15  # upper bound for the cap search
    ellipsoid: str | None = None
    device: str = "cpu"
    dtype: torch.dtype = torch.float32

    # Single place for the radians -> pixels conversion.
    # To be validated against the step actually used by HealPixConv.
    @staticmethod
    def _rad_to_px(x_rad, nside):
        return x_rad * nside / np.sqrt(np.pi / 3)

    def _build_layer(self, max_k):

        return LargeConv(
            level=self.grid_info.level,
            in_channels=1,
            out_channels=1,
            kernel_sz=self.kernel_sz,
            max_compact_kernel_sz=max_k,
            cell_ids=self.cell_ids,
            ellipsoid=self.ellipsoid,
            weight_norm="l1",
            up_norm="col_l1",
            device=self.device,
            dtype=self.dtype,
        )

    def _measure_downup(self, layer):
        """Measure the blur (radians) introduced by Down/Up alone."""
        import healpix_geo.nested as hpg_n

        k, n = layer.compact_kernel_sz, len(self.cell_ids)
        c = n // 2  # index of the (assumed) central pixel

        # Identity compact kernel: only Down/Up acts on the impulse
        ident = np.zeros((1, 1, k * k), np.float32)
        ident[0, 0, k * k // 2] = 1.0
        layer.set_compact_kernel(
            ident, bias=np.zeros(1, np.float32), requires_grad=False
        )

        impulse = np.zeros(n, np.float32)
        impulse[c] = 1.0
        resp = layer(impulse)
        resp = resp if isinstance(resp, np.ndarray) else resp.detach().cpu().numpy()

        lon, lat = hpg_n.healpix_to_lonlat(
            self.cell_ids, self.grid_info.level, ellipsoid=layer.ellipsoid
        )
        return self._effective_sigma(resp.ravel(), lon, lat, c)  # radians

    @staticmethod
    def _effective_sigma(resp, lon, lat, c):
        """Effective per-axis sigma (radians) of a response around pixel ``c``.

        lon, lat are in degrees. Uses the true angular distance (haversine-like)
        so that no latitude correction is needed.
        """
        lo, la = np.radians(lon), np.radians(lat)
        cosd = np.sin(la[c]) * np.sin(la) + np.cos(la[c]) * np.cos(la) * np.cos(
            lo - lo[c]
        )
        d2 = np.arccos(np.clip(cosd, -1, 1)) ** 2  # squared angular distance
        w = np.abs(resp)
        w = w / w.sum()
        return np.sqrt(np.sum(w * d2) / 2.0)  # per-axis sigma

    def __post_init__(self):
        self.sigma = length_to_km(self.sigma, "sigma")  # km: numbers or pint
        nside = 2**self.grid_info.level

        self.ellipsoid = _predictor_ellipsoid(
            self.ellipsoid, self.cell_ids, self.grid_info
        )
        self.sigma_rad = float(legacy_km_to_radians(self.sigma, self.ellipsoid))

        # Nominal fine-resolution kernel size: radius = 3 * sigma (in pixels)
        if self.kernel_sz is None:
            sigma_px = self._rad_to_px(self.sigma_rad, nside)
            self.kernel_sz = 2 * int(np.ceil(3 * sigma_px)) + 1

        # Increasing caps: keep the first one whose Down/Up blur is below sigma.
        # A larger cap means fewer levels, hence less parasitic blur.
        caps = sorted(
            {
                self.max_compact_kernel_sz,
                *range(
                    self.max_compact_kernel_sz,
                    self.max_compact_kernel_sz_cap + 1,
                    2,
                ),
            }
        )
        for cap in caps:
            layer = self._build_layer(cap)
            s_du = self._measure_downup(layer)
            if s_du < self.sigma_rad:
                break
        else:
            warnings.warn(
                f"Requested sigma ({self.sigma_rad:.2e} rad) is lower than or equal to "
                f"the minimal Down/Up blur ({s_du:.2e} rad), even with "
                f"max_compact_kernel_sz={caps[-1]}. This is a genuine limit of "
                f"the geometry: the compact kernel will be nearly pointwise and "
                f"the effective blur is dominated by Down/Up.",
                RuntimeWarning,
            )
        self.layer = layer

        # --- Compact Gaussian kernel (residual blur, in quadrature) ---
        residual = np.sqrt(max(self.sigma_rad**2 - s_du**2, 0.0))
        sigma_c = max(
            self._rad_to_px(residual, layer.coarse_nside), 1e-6
        )  # avoid division by zero
        k = layer.compact_kernel_sz
        if 3 * sigma_c > k // 2:
            warnings.warn(
                "Compact kernel too small: the Gaussian is truncated.",
                RuntimeWarning,
            )

        x = np.arange(k) - k // 2
        xx, yy = np.meshgrid(x, x)
        W = np.exp(-(xx**2 + yy**2) / (2 * sigma_c**2))
        W = (W / W.sum()).reshape(1, 1, k * k).astype(np.float32)
        layer.set_compact_kernel(W, bias=np.zeros(1, np.float32), requires_grad=False)

        # Kept for diagnostics / debugging
        self.sigma_downup_rad = s_du
        self.sigma_compact_px = sigma_c
        self.max_compact_kernel_sz_used = cap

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
            return out.reshape(P)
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

    def predict_backward(self, X, mask=None):
        """Transpose of ``predict`` (vector-Jacobian product of the linear layer)."""
        bcp, original_info = self._ensure_bcp(X)
        out_np = _layer_adjoint(self.layer, bcp)

        filtered = self._restore_shape(out_np, original_info)
        if mask is not None:
            filtered = np.where(mask, filtered, 0)
        return filtered

    def check_impulse_response(self, centre_index=None):
        """Diagnostic: apply the filter to a Dirac and measure the effective sigma.

        Returns a dict with the requested and measured sigma (radians), their
        ratio, and the total mass of the response.
        """
        import healpix_geo.nested as hpg_n

        n = len(self.cell_ids)
        c = n // 2 if centre_index is None else int(centre_index)

        x = np.zeros(n, dtype=np.float32)
        x[c] = 1.0
        resp = np.asarray(self.predict(x)).ravel()

        lon, lat = hpg_n.healpix_to_lonlat(
            np.asarray(self.cell_ids),
            self.grid_info.level,
            ellipsoid=self.layer.ellipsoid,
        )

        # drop float32 noise so it does not count as weight at large distances
        resp_clean = np.clip(resp, 0.0, None)
        resp_clean[resp_clean < 1e-6 * resp_clean.max()] = 0.0

        s_measured = self._effective_sigma(resp_clean, lon, lat, c)
        return {
            "sigma_requested": self.sigma_rad,
            "sigma_measured": s_measured,
            "ratio": s_measured / self.sigma_rad,
            "mass": float(resp.sum()),
            "sigma_downup": self.sigma_downup_rad,
            "n_levels": self.layer.n_levels,
            "cap_used": self.max_compact_kernel_sz_used,
        }


# Fallback for FFTGaussian1DHealpix when `max_sigma` is unknown: the limit of the
# former fixed cap (129 pixels, 3 sigma) at level 10, about 136 km per step.
_DEFAULT_MAX_SIGMA_RAD = 64 / 3 * np.sqrt(np.pi / 3) / 2**10


@dataclass
class FFTGaussian1DHealpix(Predictor):
    """Gaussian filter on a HEALPix patch, using a tangent-plane FFT convolution.

    Legacy path (issues #258, #259 and #270): the backend only knows radians on a
    sphere, so ``sigma`` (km) is converted with
    :py:mod:`pangeo_fish.hmm.legacy_radians`, exact on a sphere and an
    approximation on WGS84.
    Replacement in ``healpix_analyse``: none for ``HealPixFFTConv`` (its
    ``set_gaussian`` takes pixels or radians); ``HealPixGeoFFT(units="m")`` takes
    metres but works on one base face, on the sphere.
    """

    cell_ids: _ArrayLike
    grid_info: DGGSInfo

    sigma: float  # standard deviation, in km per time step
    truncate: float = 5.0  # kernel radius, in multiples of sigma
    kernel_size: int | None = None
    # Largest sigma the fish can reach in one step (km), from the maximum
    # speed; optimize_pdf passes it. With max_kernel_size=None, the kernel cap is
    # truncate * max_sigma expressed in pixels of the current level, so no sigma
    # within the optimiser's bounds is ever capped.
    max_sigma: float | None = None
    # An int sets the cap directly instead.
    max_kernel_size: int | None = None
    pixel_size_rad: float | None = None  # projected pixel size; None = nominal
    ellipsoid: str | None = None
    max_patch_radius_deg: float = 10.0
    device: str = "cpu"
    dtype: torch.dtype = torch.float64
    # "conservative" (default: a normalised kernel keeps the sum over the
    # cells) or "average"; passed to HealPixFFTConv.
    projection: str = "conservative"

    def __post_init__(self):
        self.sigma = length_to_km(self.sigma, "sigma")  # km: numbers or pint
        if self.max_sigma is not None:
            self.max_sigma = length_to_km(self.max_sigma, "max_sigma", min_bare_km=0)
        from healpix_analyse import HealPixFFTConv

        if self.projection not in ("average", "conservative"):
            raise ValueError(
                f'Unknown projection "{self.projection}". '
                'Expected "average" or "conservative".'
            )

        level = self.grid_info.level
        nside = 2**level
        np_dtype = np.float64 if self.dtype == torch.float64 else np.float32
        self.ellipsoid = _predictor_ellipsoid(
            self.ellipsoid, self.cell_ids, self.grid_info
        )
        self.sigma_rad = float(legacy_km_to_radians(self.sigma, self.ellipsoid))

        # Projected pixel size, passed explicitly to LocalFFT so that the
        # radians -> pixels conversion is exact in the projected plane.
        if self.pixel_size_rad is None:
            self.pixel_size_rad = np.sqrt(np.pi / 3) / nside  # nominal pixel side

        # sigma in projected pixels (no sqrt(pi) factor: pixel size is explicit)
        sigma_px = self.sigma_rad / self.pixel_size_rad
        if sigma_px < 0.5:
            warnings.warn(
                f"sigma ({self.sigma:.2e} km) is below half a pixel "
                f"({0.5 * self.pixel_size_rad:.2e} rad, "
                f"{0.5 * self.pixel_size_rad * self.sigma / self.sigma_rad:.2e} km): "
                "the filter is nearly a Dirac.",
                RuntimeWarning,
            )

        # Truncation at `truncate` sigma. 3 sigma drops ~1% of the 2-D Gaussian,
        # so the cost jumps each time the radius gains a pixel; 5 sigma makes
        # those jumps negligible.
        if self.kernel_size is not None:
            kernel_size = int(self.kernel_size)
            kernel_size += 1 - kernel_size % 2  # keep it odd
        else:
            radius = int(np.ceil(self.truncate * sigma_px))
            kernel_size = 2 * radius + 1
        if self.max_kernel_size is None:
            max_sigma = (
                float(legacy_km_to_radians(self.max_sigma, self.ellipsoid))
                if self.max_sigma
                else _DEFAULT_MAX_SIGMA_RAD
            )
            max_radius = int(np.ceil(self.truncate * max_sigma / self.pixel_size_rad))
            self.max_kernel_size = 2 * max_radius + 1
        if kernel_size > self.max_kernel_size:
            warnings.warn(
                f"kernel_size truncated from {kernel_size} to {self.max_kernel_size} "
                f"(sigma_px={sigma_px:.2f}): the effective sigma will be smaller "
                f"than requested.",
                RuntimeWarning,
            )
            kernel_size = self.max_kernel_size
            kernel_size -= 1 - kernel_size % 2  # keep it odd
        self.kernel_size = kernel_size

        try:
            self.layer = HealPixFFTConv(
                level,
                1,
                1,
                self.kernel_size,
                cell_ids=self.cell_ids,
                ellipsoid=self.ellipsoid,
                max_patch_radius_deg=self.max_patch_radius_deg,
                pixel_size_rad=self.pixel_size_rad,
                device=self.device,
                dtype=self.dtype,
                projection=self.projection,
            )
        except ValueError as err:
            match = re.search(r"patch radius is ([0-9.eE+-]+) degrees", str(err))
            if match is None:
                raise
            raise ValueError(
                f"FFTConv cannot handle this domain: its radius is "
                f"{float(match.group(1)):.1f} degrees, above the limit of "
                f"{self.max_patch_radius_deg:g} degrees (one tangent plane). "
                "Either use a smaller bounding box, or use conv_method="
                '"HealpixAnalyseLargeConv", which has no such limit but deviates '
                "from the direct sum by up to about 10 % on the demo tag."
            ) from err

        # Gaussian kernel: exp(-r^2 / (2 sigma^2)), normalised to sum 1
        x = np.arange(self.kernel_size) - self.kernel_size // 2
        xx, yy = np.meshgrid(x, x)
        W = np.exp(-(xx**2 + yy**2) / (2 * max(sigma_px, 1e-6) ** 2))
        W = (W / W.sum()).astype(np_dtype).reshape(1, 1, self.kernel_size**2)

        self.layer.set_kernel(W, bias=np.zeros(1, np_dtype), requires_grad=False)
        self.sigma_px = sigma_px  # kept for diagnostics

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
            return out.reshape(P)
        if kind == "2d_bp":
            return out.reshape(orig_shape[0], orig_shape[1])
        if kind == "2d_fallback":
            return out.reshape(1, P)
        return out

    # def predict(self, X, mask=None):
    #     bcp, original_info = self._ensure_bcp(X)
    #     with torch.no_grad():
    #         out = self.layer(bcp.astype(np.float32))
    #     out_np = out if isinstance(out, np.ndarray) else out.detach().cpu().numpy()

    #     filtered = self._restore_shape(out_np, original_info)
    #     if mask is not None:
    #         filtered = np.where(mask, filtered, 0)
    #     return filtered
    def predict(self, X, mask=None):
        bcp, original_info = self._ensure_bcp(X)
        with torch.no_grad():
            out = self.layer(bcp)  # pas de cast float32
        out_np = out if isinstance(out, np.ndarray) else out.detach().cpu().numpy()
        filtered = self._restore_shape(out_np, original_info)

        filtered = np.maximum(filtered, 0.0)  # bruit négatif de la FFT
        filtered[filtered < 1e-12 * filtered.max()] = 0.0  # bruit relatif, à ajuster
        if mask is not None:
            filtered = np.where(mask, filtered, 0)
        return filtered

    def predict_backward(self, X, mask=None):
        """Transpose of ``predict`` (vector-Jacobian product of the linear layer).

        The kernel is symmetric but the conservative projection onto the tangent
        plane is not, so the operator is not symmetric. Negative round-off of the FFT
        is clipped to zero, as in ``predict``.
        """
        bcp, original_info = self._ensure_bcp(X)
        out_np = _layer_adjoint(self.layer, bcp)
        filtered = self._restore_shape(out_np, original_info)

        filtered = np.maximum(filtered, 0.0)  # negative round-off of the FFT
        if mask is not None:
            filtered = np.where(mask, filtered, 0)
        return filtered


@dataclass
class LargeGaussianHealpixAnalyse(Predictor):
    """Large-sigma Gaussian built with ``LargeConv.from_gaussian`` (healpix-analyse).

    The width ``sigma`` (km per time step, one-axis RMS) is calibrated by
    ``gaussian_plan``: it chooses the number of Down/Up levels and the compact
    kernel so that the measured response has width ``sigma``.  The layer is
    not mass conserving (total roughly 0.92 to 1.05) and pads with zeros at
    the edge of the domain.  Below a minimum width between 2 and 3 cells (it
    depends on the patch) there is no solution and a ValueError is raised; use
    ``GaussianHealpixAnalyse`` for small sigma.  There is also a maximum width:
    a quarter of the distance from the calibration cell to the border of the
    calibration patch (about 31 cells at level 10 with ``patch_depth=8``, about
    twice that with ``patch_depth=9``).  Above it a ValueError is raised.
    WGS84 only.
    """

    cell_ids: _ArrayLike
    grid_info: DGGSInfo

    sigma: float  # in km per time step
    max_levels: int | None = None
    patch_depth: int = 8
    device: str = "cpu"
    dtype: torch.dtype = torch.float32

    def __post_init__(self):
        self.sigma = length_to_km(self.sigma, "sigma")  # km: numbers or pint
        from healpix_analyse import LargeConv

        ellipsoid = getattr(self.grid_info, "ellipsoid", None)
        if ellipsoid is not None and not _is_wgs84(ellipsoid):
            raise NotImplementedError(
                "LargeGaussianHealpixAnalyse supports the WGS84 ellipsoid only; "
                f"got {ellipsoid!r}."
            )
        level = self.grid_info.level
        try:
            self.layer = LargeConv.from_gaussian(
                level,
                sigma_m=self.sigma * 1000.0,  # km to metres
                cell_ids=np.asarray(self.cell_ids),
                max_levels=self.max_levels,
                patch_depth=self.patch_depth,
                ellipsoid="WGS84",
                device=self.device,
                dtype=self.dtype,
            )
        except ValueError as err:
            if "too wide" in str(err):
                advice = (
                    'conv_method="FFTConv" is an alternative if the domain fits '
                    "in a radius of 10 degrees."
                )
                if self.patch_depth < level:
                    advice = (
                        "patch_depth is an argument of LargeGaussianHealpixAnalyse "
                        "(a larger value makes the first build slower). " + advice
                    )
            else:
                advice = 'Use conv_method="HealpixAnalyseConv" for small sigma.'
            raise ValueError(
                f"HealpixAnalyseLargeConv cannot build sigma={self.sigma:.3g} km "
                f"at level {level}: {err}. {advice}"
            ) from err

    def predict(self, X, *, mask=None):
        if hasattr(X, "compute"):
            X = X.compute()
        X = np.asarray(X)
        with torch.no_grad():
            out = self.layer(X.reshape(1, 1, -1))
        out = out if isinstance(out, np.ndarray) else out.detach().cpu().numpy()
        filtered = out.reshape(X.shape)
        if np.issubdtype(X.dtype, np.floating):
            filtered = filtered.astype(X.dtype, copy=False)
        if mask is None:
            return filtered
        return np.where(mask, filtered, 0)

    def predict_backward(self, X, *, mask=None):
        """Transpose of ``predict`` (vector-Jacobian product of the linear layer)."""
        if hasattr(X, "compute"):
            X = X.compute()
        X = np.asarray(X)
        out = _layer_adjoint(self.layer, X.reshape(1, 1, -1))
        filtered = out.reshape(X.shape)
        if np.issubdtype(X.dtype, np.floating):
            filtered = filtered.astype(X.dtype, copy=False)
        if mask is None:
            return filtered
        return np.where(mask, filtered, 0)
