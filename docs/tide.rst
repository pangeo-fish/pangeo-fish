.. _tide-methods:

Tidal evidence in the Complete demo
===================================

Choose ``tide_method`` in **Study settings** at the top of the
`Complete demo notebook
<https://github.com/pangeo-fish/pangeo-fish/blob/main/notebooks/pangeo-fish-complete-demo.ipynb>`_.

.. code-block:: python

    tide_method = (
        "healpix"  # Tide shape on each cell, model error tide_sigma_m (default)
    )
    # tide_method = "pedersen"  # Pedersen et al. (2008) tide likelihood
    # tide_method = "harmonic"  # swimming fish (multi-day harmonic constants)

``healpix`` and ``pedersen`` predict the tide on the HMM cells from local
harmonic constants and use the depth-based tide flags of
:func:`pangeo_fish.tide.detect_tide`; ``harmonic`` (see `Swimming fish:
multi-day harmonic constants`_) uses all the depth samples. TPXO9
[Egbert2002]_ is the default tide model. Section 7 downloads it from Ifremer, and
``tide_model_source`` can point to a local copy of the same TMD3 NetCDF file.
All the methods need `pyfes <https://github.com/CNES/aviso-fes>`_ [PyFES]_ in the
notebook kernel's environment. Install it from conda-forge:

.. code-block:: console

   conda install -c conda-forge pyfes

PyPI only has a source distribution of pyfes, so
``python -m pip install -e '.[notebooks,tide]'`` compiles it; use it only when a
C++ build toolchain is available.

Using FES2022b
--------------

Obtain ``FES2022b_OceanTide_NSgrid.nc`` from AVISO+ and select these values in
the Complete demo's Study settings.

.. code-block:: python

    tide_method = "healpix"  # or "pedersen"
    tide_model = "fes2022b"
    tide_model_source = "/path/to/FES2022b_OceanTide_NSgrid.nc"
    ellipsoid = "WGS84"

PyFES applies the native six-node LGP2 interpolation to the complex
constituents at the HMM cell centres. Cells outside the native
mesh have missing constants. For example, the native mesh reaches the lower
Scheldt estuary near Bath, while the release site at Temse is outside its
coverage. The demo uses the ocean tide elevation constituents from the file.

See the `AVISO FES product page
<https://www.aviso.altimetry.fr/index.php?id=1279>`_ and
the `AVISO data license
<https://aviso.altimetry.fr/en/data/data-access/fileadmin/documents/data/License_Aviso.pdf>`_
for access and attribution. Cite the data set [FES2022]_ with the credit line
required by AVISO: "The FES2022 Tide product was funded by CNES, produced by
LEGOS, NOVELTIS and CLS and made freely available by AVISO", and the model
description [Lyard2026]_.

Reading precomputed FES2022b constants
--------------------------------------

A precomputed store contains the real and imaginary parts of the harmonic
constants in metres at nested WGS84 HEALPix cell centres. It must cover every
candidate cell at the run's HEALPix level. Cells outside FES2022b's native mesh
remain in the store with missing values.

Start the kernel with AWS credentials configured for the bucket. For a named
profile, set ``AWS_PROFILE`` to its name in the environment before starting
Jupyter or Papermill. Replace the example URI and endpoint with your own values
and set the HEALPix level to match your store.

.. code-block:: python

    tide_method = "healpix"  # or "pedersen"
    tide_model = "fes2022b"
    ellipsoid = "WGS84"
    refinement_level = 10
    tide_model_source = None
    tide_constants_store = "s3://<bucket>/<prefix>/ocean-tide-constants.zarr"
    tide_s3_endpoint = "https://s3.example.org"

The option also accepts a local Zarr path. Use ``tide_constituents`` to select
a list of waves on either FES2022b path, or leave it as ``None`` for all waves.
The level, ellipsoid, indexing scheme and candidate cell IDs must match.
To return to the local native NetCDF, clear ``tide_constants_store`` and set
``tide_model_source`` as above.

To prepare a store for a different study grid, pass the candidate cell IDs
with their DGGS attributes to ``fes2022b_constants_to_healpix`` and write the
result with ``write_harmonic_constants``. Set ``chunk_constituents=1`` for
independent reads by constituent. Include the AVISO citation, licence,
product version and interpolation method in the store metadata.

The ``healpix`` likelihood
--------------------------

:func:`pangeo_fish.tide_healpix.still_tag_tide_likelihood` obtains the complex
harmonic constants at the HMM cell centres by interpolation or by reading
precomputed FES2022b constants. PyFES supplies the astronomical arguments and
nodal corrections at the observation times. The observations and the tide
predictions are averaged over the same sample times within each hour, and one
likelihood per HMM step is computed on the HMM grid. The steps are those of the
HMM (:doc:`time-steps`): a day labelled ``T`` (midnight) covers
``[T, T + 1 day)``, the step of a daily model labelled by its start. Earlier
versions used the centred ``(T - 12 h, T + 12 h]``, half a day off: daily runs
made before this change shift by half a step and must be recomputed.

The likelihood fits an unknown mean depth per cell and per day, so it uses the
shape of the tide in the depth record and not the absolute depth. The demo
supplies absolute depth evidence through its separate bathymetry PDF. The errors
are independent with the standard deviation ``tide_sigma_m`` (the error of the
tide model, surge and sensor, not the variability of the depth within an hour).
``tide_min_samples`` sets the minimum number of valid hourly means for a day to
contribute; a day with fewer gets a uniform tide PDF.

Hourly HMM steps. With ``time_step="1h"`` the window is the step, which holds one
hourly mean (below ``tide_min_samples``): the tide term has no evidence. Use
``window="25h"`` (a window separate from the step, centred on it) and ``steps``
(the HMM steps; without it the steps are made from ``time_step`` the same way). Overlapping windows count each sample in about ``window / step`` steps, so
``overlap="temper"`` (default) multiplies the log-likelihood of each step by
``step / window``. See :doc:`time-steps`. ``tide.compute_tide_likelihoods`` and
``leaf_terms.tide_term`` pass ``window``, ``overlap`` and ``steps`` on to both
methods.

The ``pedersen`` likelihood
---------------------------

``tide_method = "pedersen"`` is a port of the tide likelihood of the HMM
geolocation toolbox of DTU [Pedersen2008]_. The MATLAB source is
in ``datalik/datalikelihood.m`` and ``datalik/datalikparam.m`` of
`cliu3/hmm_smast <https://github.com/cliu3/hmm_smast/blob/dev/datalik/datalikelihood.m>`_
(ver. 0.52, 2008). The implementation is
:func:`pangeo_fish.tide_healpix.pedersen_tide_likelihood`; its docstring lists
every departure from the MATLAB.

For each window of the depth record in which the tide detection finds a tide,
the depth samples ``y`` are one Gaussian vector around the depth predicted at
cell ``c``, ``mu_c(t) = D_c + eta_c(t)``. ``D_c`` is the mean water depth of the
cell from GEBCO (positive down, referenced to mean sea level) and ``eta_c`` the
tide elevation from the harmonic constants of the cell with the nodal
corrections of pyfes. The covariance does not depend on the cell: white noise
(0.2 m), a correlated term with the rmse of the tide fit of the window and a
memory of 6.67 h, and a constant 10 m standard deviation on the mean depth.
A day labelled ``T`` uses the best-fitting tidal window whose centre lies in
``[T, T + 1 day)``. The windows are chosen over the whole record, best fit
first, among the windows with at least ``min_fraction`` of their samples, and
two days share at most ``max_overlap_hours`` (1 h) of samples: with 25 h
windows the centres are at least 24 h apart (the MATLAB takes the best 10 h
window of each calendar day and does not check overlaps). A day can thus be
left without a window when the best windows of the days around it are close
to it. A day without a tidal
window gets a uniform tide PDF:
the bathymetry PDF of the demo already says that the fish cannot be where the
seabed is shallower than its deepest depth. ``non_tidal="bathymetry"`` restores
the bathymetry-only likelihood of the MATLAB, which then counts the bathymetry
twice; ``merge_tide_with_total`` keeps it on those days (``has_pdf_tide``, stored by earlier versions as
``has_likelihood``). The other days stay NaN in the ``pdf_tide`` of the run and
``combine_emission_pdf`` makes them neutral, like for every other term.

With ``window`` (``"25h"``; replaces ``window_hours``) and ``steps`` the
likelihood has one output step per HMM step instead of one window per day label:
every step that contains a ``tide_found`` flag (for example the ``tide_found`` of
``still_tag_tide_likelihood`` on the same steps) is evaluated on the window
centred on the centre of the step, if it holds at least ``min_fraction`` of the
expected samples. Windows may overlap (``max_overlap_hours`` is not used) and each
log-likelihood is multiplied by ``step / window`` (``overlap="temper"``, default;
``"none"`` for no scaling). Without ``window`` the selection above is unchanged.

The ``tide_found`` of ``still_tag_tide_likelihood`` is labelled at the start of each
step, while that of ``detect_tide`` is labelled at the centre of its 25 h window:
``tide_found_at`` (``"auto"``: step labels if every time of the flags is a label of
the output steps) says which, and a flag at the start of a step stands for the window
centred on the centre of the step, in both modes. With ``freq``, a window holds the
means (at their mean time) of the whole record, as in the still-tag likelihood.
"auto" reads flags whose times are ALL step labels as step-labelled: pass
``tide_found_at="centre"`` for ``detect_tide`` flags on an index that happens to
coincide with the step labels (e.g. hourly flags on hourly steps), else the window
moves by half a step. The steps end at the last ``freq`` mean, as in the still-tag
likelihood: with a ``freq`` coarser than the sampling (e.g. ``"3h"``) the record
may give one step fewer than the raw samples would.

The error parameters are those of the MATLAB code and have not been calibrated
for this package:

- the 10 m standard deviation on the mean depth (``depth_offset_sd``) makes the
  absolute depth almost uninformative inside a tidal window, as in the MATLAB;
- the correlated error uses the rmse of the window fit of ``detect_tide``, which
  the detection thresholds keep below 0.42 m;
- ``bathy_variance`` (only used with ``non_tidal="bathymetry"``) defaults to
  the 20 m\ :sup:`2` debug value of the MATLAB source;
- ``D_c`` assumes that GEBCO refers to mean sea level, which may not hold near
  the coast.

Swimming fish: multi-day harmonic constants
-------------------------------------------

The ``healpix`` and ``pedersen`` likelihoods assume that, within a window of
about a day, the tag depth follows the water level of one cell: a tag lying
still on the seabed. A fish that swims up and down by several metres hides the
tide at that scale, but the tide often shows over several days
(pangeo-fish#418). :func:`pangeo_fish.tide_healpix.harmonic_tide_likelihood`
uses it:

- in a window of several days (``window="5D"``, centred on each HMM step, the
  overlapping windows tempered by ``step / window``), the hourly means of the
  depth are fitted with ``constituents`` (``M2``, ``K1``, ``M4`` by default);
- the complex ``M2`` constant ``T`` of the tag and its standard error ``s``
  (moving-block bootstrap of the residuals, or least squares with AR(1) noise
  taken at the constituent frequency) are compared with the tide of each cell **fitted the
  same way on the same window**. The cell's predicted tide (all the constituents
  of the constants) goes through the same least squares, so a constituent that
  the window cannot separate from M2 (S2 below 14.8 days) is aliased in the tag
  and in the cells alike;
- the fish damps the tide, or adds to it with vertical moves locked to the tide,
  so the cell's constant ``C`` is scaled by its best gain ``g >= 0`` (bounded by
  ``max_gain`` when given):
  ``log L_c = -0.5 min_g |T - g C_c|^2 / (s^2 + (|T| model_phase_sd)^2)``.
  With the gain free this is a likelihood of the phase only: any cell with some
  tide can match the amplitude of the tag. ``max_gain`` is the only amplitude
  constraint; set it where cells with very little tide (near an amphidromic
  point, far up a river) must not match a large tag signal;
- only windows with ``|T| / s >= min_snr`` (default 3) are evidence; the others
  get a uniform pdf.

On a leaf set, :func:`pangeo_fish.leaf_terms.tide_term` with ``method="harmonic"``
calls it with the water leaves as ``ocean_mask`` and fills the leaves without
constants as for the other methods.

On the regular grid, ``tide.compute_tide_likelihoods(depth, constants, "harmonic",
harmonic_kwargs=...)`` computes it with the other stored methods (``"still"``,
``"pedersen"``) and ``tide.write_tide_terms`` stores it, as ``pdf_tide_harmonic`` or
as the ``pdf_tide`` the HMM uses (``tide_method="harmonic"``). It needs neither a
water column nor the ``tide_found`` of the still-tag computation. It takes the
``time_step`` and ``steps`` of ``still_kwargs`` so that the labels agree, but only
when they are set there and not already in ``harmonic_kwargs``: otherwise it keeps
its own ``time_step`` (``"1h"``; the still-tag default is ``"1D"``). It does not
take the ``window``: its own default is ``"5D"``, set it in ``harmonic_kwargs``.

In the Complete demo, ``tide_method = "harmonic"`` computes it on the daily
steps of the tide store, from all the depth samples (not only the windows that
``detect_tide`` flags). Its other options go in ``tide_harmonic_kwargs``, for
example:

.. code-block:: python

    tide_method = "harmonic"
    tide_harmonic_kwargs = {"window": "7D", "max_gain": 1.5}

``time_step`` and ``steps`` cannot be set there: the demo's tide store has
fixed daily steps. ``tide_sigma_m`` and ``tide_min_samples`` are not used.

- A record shorter than the window (5 days by default) has no full window: the
  tide term is then uniform on every day and ``tide_found`` is 0, without any
  other message. Check ``tide_found`` (or shorten ``window``) for short records.
- Only the tide term ignores ``detect_tide``. The behaviour flags
  ``behav_found``, and with them the second sigma of
  ``sigma_split = "tide_behaviour"``, still come from ``detect_tide``, whatever
  the tide method. A fish that never rests on the bottom may get no day with
  the second sigma.

Where the tide phase grows along a coast, one phase can match places far
apart: the movement model, not this term, separates them. A fish that stays
near the surface carries no tide in its depth, and the term then gives no
evidence.

Comparing the two methods
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * -
     - ``healpix`` (default)
     - ``pedersen``
   * - Data used
     - Hourly means of the depth and of the predicted tide.
     - Raw samples of the flagged windows (one 25 h window per day).
   * - Mean depth
     - Unknown, fitted for every cell and day. Absolute depth comes from the
       bathymetry PDF only.
     - Mean water depth of the cell from GEBCO, with a 10 m standard deviation:
       weak absolute depth evidence.
   * - Errors
     - Independent, standard deviation ``tide_sigma_m``.
     - Time-correlated (white noise, AR(1) with a 6.67 h memory, constant
       offset). One Cholesky factor per window, log space.
   * - Days without a flagged window
     - Uniform.
     - Uniform (``non_tidal="bathymetry"``: the MATLAB bathymetry-only
       likelihood).
   * - Origin
     - Written for this package.
     - Published method [Pedersen2008]_, ported from its MATLAB code.
   * - Known weaknesses
     - Biased towards cells with a small tidal amplitude when the fish is not
       lying still on the bottom (the observed amplitude is then smaller than
       the predicted one).
     - Sensitive to the datum of the bathymetry; error parameters not
       calibrated. Memory grows with (samples per window) x (cells).

Which method should I use?
--------------------------

- Use ``healpix`` (the default) when the bathymetry is uncertain, for example
  near the coast or in estuaries: it does not depend on the datum of the
  bathymetry, because it fits the mean depth.
- Use ``pedersen`` when you want results that can be compared with the published
  method or with the MATLAB toolbox, and the bathymetry is reliable.
- Neither method has been validated against a tag with a known track. When you
  rely on the tide evidence, run both and compare them (see
  `Comparing the outputs`_).
- Both methods rely on ``detect_tide`` to find the windows in which the fish is
  lying still on the bottom. For a fish that does not do so, no window is
  flagged, the tide PDF is uniform on every day, and the choice between them
  makes no difference. Check ``tide_found`` first.
- Use ``harmonic`` for a fish that swims up and down and rarely lies on the
  bottom (see `Swimming fish: multi-day harmonic constants`_). It does not use
  ``detect_tide`` and does not suffer from the small-amplitude bias of
  ``healpix``, but it uses the phase only, so it cannot separate places with
  the same M2 phase.

Tide detection
--------------

:func:`pangeo_fish.tide.detect_tide` slides a window of 25 h (about two M2
cycles; never shorter than 12.42 h) along the pressure record. In each window it
removes a linear trend, fits an M2 harmonic, and flags the window when the R² on
the detrended series is above 0.85, the residual RMS is below 0.42 m and the
amplitude lies between 0.6 and 5 m. The thresholds are those of the MATLAB
``tidebehavextr.m`` [Pedersen2008]_. Each flag is stored at the centre of its
window, so the first and last 12.5 h have no flag. Gaps in the record are kept
as gaps, so a window always spans 25 h, and a window with fewer than 80 % of its
samples is not flagged. The ``behav_found`` variable is the same fit with
relaxed thresholds, not a separate behaviour classifier.

Limits of the detection:

- **Micro-tidal areas are not detected.** The amplitude must be at least 0.6 m,
  so an M2 amplitude below that (for example in the Baltic or the
  Mediterranean) gives no flag.
- **Only a fish lying still on the bottom is flagged.** In synthetic records,
  a still fish under M2 and S2 is flagged in every window, whereas a linear
  ascent, a sine or square diel migration and noise are never flagged. These
  tests do not cover real tags: a fish that follows the tide in the water
  column, or rarely touches the bottom, may get no flagged window.
- **Results of earlier versions differ.** The detection window was 10 h
  (16 h for ``behav_found``) and flags were stored at the start of the window,
  and the tide PDF of day ``T`` used ``[T, T + 24 h)``. The window is now 25 h,
  flags are centred, and the day is the HMM step ``[T, T + 1 day)`` (it was
  ``(T - 12 h, T + 12 h]`` in the versions between), so a run made before this
  change is not reproduced.

Comparing the outputs
---------------------

Set a different ``scratch_root`` for each run. Section 7 displays the selected
method and its daily tide PDF. Both methods write ``tide_pdf_healpix.zarr``
with a ``pdf`` variable. Section 8 writes the combined temperature, acoustic,
bathymetry and tide PDF to ``combined.zarr``.

Match both ``time`` and ``cell_ids`` when comparing runs. Renormalize over
the common wet cells if you want to compare how the two methods distribute
probability over the same area. Comparing the combined PDFs shows how much of
that difference remains after including the other evidence.

Checks that fail loudly
-----------------------

The tide helpers stop or warn instead of silently changing the evidence:

- ``merge_tide_with_total`` keeps every cell and day of the total emission.
  Cells without harmonic constants (or, for ``pedersen``, without a water
  depth), cells absent from the tide grid and days absent from the tide store
  get a neutral constant factor, and so do days without a flagged window
  (``1 / n_cells``). They are unknown, not impossible. The neutral factor of a
  day with only some cells missing is the mean of its available tide values.
  A warning reports the counts. ``initial``, ``final`` and ``mask`` are not
  modified.
- ``convert_lon_360_to_180`` raises ``ValueError`` when the ``bbox`` lies outside
  the tide file (the demo TPXO subset only covers the North Sea and the
  Channel), and warns with the clipped extent when it is only partly covered.
- The pressure record must be in dbar or m: ``prepare_pressure`` (and so
  ``detect_tide``) raises if the ``units`` attribute of the variable says
  otherwise (Pa, hPa, mbar, ...). Both ``prepare_pressure`` and
  ``tide_behav_extr`` raise if the values are impossible for a depth (above
  3000 or below -50). ``tide_behav_extr`` only sees a ``units`` attribute when
  it is set on the DataFrame passed to it (``df.attrs["units"]``). A record
  without a ``units`` attribute in a unit of a similar magnitude (for example
  kPa) is not detected.
- ``tide_sigma_m`` is only used by ``tide_method = "healpix"``. With
  ``"pedersen"`` or ``"harmonic"`` the demo warns (via ``check_tide_sigma``)
  when it differs from the default of 2.0, which these methods do not read.

References
----------

.. [Pedersen2008] Pedersen, M. W., Righton, D., Thygesen, U. H., Andersen, K. H.
   and Madsen, H. (2008). Geolocation of North Sea cod (*Gadus morhua*) using
   hidden Markov models and behavioural switching. *Can. J. Fish. Aquat. Sci.*
   65, 2367-2377. `doi:10.1139/f08-144 <https://doi.org/10.1139/f08-144>`_
.. [Egbert2002] Egbert, G. D. and Erofeeva, S. Y. (2002). Efficient inverse
   modeling of barotropic ocean tides. *J. Atmos. Oceanic Technol.* 19(2),
   183-204.
   `doi <https://doi.org/10.1175/1520-0426(2002)019%3C0183:EIMOBO%3E2.0.CO;2>`__
.. [FES2022] CNES (2024). FES2022 (Finite Element Solution) Ocean Tide
   (Version 2022) [Data set]. CNES.
   `doi:10.24400/527896/A01-2024.004 <https://doi.org/10.24400/527896/A01-2024.004>`_
.. [Lyard2026] Lyard, F. H., Carrère, L., Fouchet, E., Cancet, M., Ferrari, R.,
   Dabat, M.-L., Skandrani, C., Greenberg, D., Allain, D., Dibarboure, G. and
   Picot, N. (2026). FES2022 global tide atlas: a step towards SWOT-compliant
   tidal corrections. *EGUsphere* [preprint, in review for Ocean Science].
   `doi:10.5194/egusphere-2026-6805 <https://doi.org/10.5194/egusphere-2026-6805>`_
.. [PyFES] PyFES: ocean tide prediction software, CNES.
   https://github.com/CNES/aviso-fes (no DOI; cite the release used).
