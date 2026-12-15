API Reference
=============


Migrating from the legacy CLI and grid helpers
----------------------------------------------

The ``pangeo-fish`` command and ``python -m pangeo_fish`` entry point were removed.
Use the Python helpers and the demo notebook for current workflows. The
`archive/old-cli <https://github.com/pangeo-fish/pangeo-fish/tree/archive/old-cli>`_
tag preserves the old command.

Use :func:`pangeo_fish.helpers.regrid_dataset_hpresample` in place of
``regrid_dataset``. The ``reshape_to_2d`` helper and
``pangeo_fish.healpy`` module were removed. Pass longitude and latitude in
degrees to :func:`pangeo_fish.acoustic.buffer_points_cells` in place of
Cartesian ``positions``.


High-level Functions
--------------------


.. currentmodule:: pangeo_fish.helpers
.. autosummary::
   :toctree: generated

   to_healpix
   create_cluster
   load_tag
   update_stations
   plot_tag
   list_reference_models
   load_model
   regular_grid_from_2d_lat_lon
   compute_diff
   open_diff_dataset
   regrid_dataset_hpresample
   estimate_refinement_costs
   compute_emission_pdf
   compute_acoustic_pdf
   combine_pdfs
   normalize_pdf
   optimize_pdf
   plot_trajectories
   open_distributions
   plot_distributions
   render_frames
   render_distributions
   credible_region
   credible_region_table
   cell_areas_km2
   plot_credible_track
   plot_credible_sheet


Currents
--------

.. currentmodule:: pangeo_fish.currents
.. autosummary::
   :toctree: generated

   max_current_speed
   drift_bounds


Diagnostics
-----------

.. currentmodule:: pangeo_fish.diagnostics
.. autosummary::
   :toctree: generated

   check_boundary_mass
   check_event_position
   diagnose_depth_vs_bathymetry


I/O
---

.. currentmodule:: pangeo_fish.io
.. autosummary::
   :toctree: generated

   open_tag
   write_tag
   open_copernicus_catalog
   open_copernicus_zarr
   prepare_dataset
   save_trajectories
   read_trajectories
   save_html_hvplot
   tz_convert


Time steps
----------

.. currentmodule:: pangeo_fish.time_steps
.. autosummary::
   :toctree: generated

   hmm_time_steps
   step_bounds
   step_bins
   reshape_by_steps
   product_time_label


Behaviour Segments
------------------

.. currentmodule:: pangeo_fish.segments
.. autosummary::
   :toctree: generated

   read_segments
   segments_to_dataset
   segments_from_dataset
   step_intervals
   predictor_index_from_segments
   use_flags
   apply_segment_evidence
   movement_limits_from_segments
   stamp_segments
   write_segments
   open_segments


Drift backtrack of a floating tag
---------------------------------

.. currentmodule:: pangeo_fish.drift
.. autosummary::
   :toctree: generated

   fetch_drift_forcing
   prepare_drift_forcing
   start_cells
   backtrack_drift
   particles_on_leaves


ETN Archival Data
-----------------

.. currentmodule:: pangeo_fish.etn_archival
.. autosummary::
   :toctree: generated

   open_etn_archival
   read_etn_animals


ETN Acoustic Detections
-----------------------

.. currentmodule:: pangeo_fish.etn_acoustic
.. autosummary::
   :toctree: generated

   find_etn_acoustic_detections


Grid Manipulation
-----------------

.. currentmodule:: pangeo_fish
.. autosummary::
   :toctree: generated

   grid.center_longitude


Emission Computations
---------------------

.. currentmodule:: pangeo_fish
.. autosummary::
   :toctree: generated

   acoustic.buffer_points_cells
   acoustic.emission_probability
   pdf.normal
   pdf.combine_emission_pdf
   pdf.neutralize_missing_terms
   diff.diff_z
   bathy.sample_max_depth


Tides on HEALPix
----------------

Tidal harmonic constants on HEALPix cells, tide prediction with nodal corrections
(requires ``pyfes``, extra ``pangeo-fish[tide]``) and the tidal likelihood of a tag
lying still on the seabed.

See :ref:`tide-methods` for the Complete demo selector, the comparison of the
``healpix`` and ``pedersen`` likelihoods and when to use each.

.. currentmodule:: pangeo_fish.tide_healpix
.. autosummary::
   :toctree: generated

   make_cell_ids
   cell_centers
   harmonic_constants_dataset
   open_harmonic_constants
   select_constants
   as_complex
   write_harmonic_constants
   nodal_modulations
   predict_tide
   pedersen_tide_likelihood
   tide_windows
   pedersen_covariance
   cell_bathymetry
   still_tag_tide_likelihood
   harmonic_tide_likelihood
   write_tide_pdf_healpix
   harmonic_analysis
   constants_misfit
   latlon_constants_from_tmd
   latlon_constants_from_amplitude_phase
   constants_to_healpix
   fes2022b_constants_to_healpix


Tag/time Operations
-------------------

.. currentmodule:: pangeo_fish
.. autosummary::
   :toctree: generated

   tags.to_time_slice
   tags.select_end_event
   tags.adapt_model_time
   tags.reshape_by_bins
   cf.bounds_to_bins
   dataset_utils.broadcast_variables


Tag Record Preprocessing
------------------------

.. currentmodule:: pangeo_fish
.. autosummary::
   :toctree: generated

   track_bounds.detect_start_of_track
   track_bounds.detect_end_of_track
   track_bounds.flag_records
   pressure_offset.estimate_pressure_offset
   pressure_offset.correct_pressure_offset


Tag Description
---------------

.. currentmodule:: pangeo_fish.describe
.. autosummary::
   :toctree: generated

   describe_tag


Visualization
-------------

.. currentmodule:: pangeo_fish.visualization
.. autosummary::
   :toctree: generated

   create_single_frame
   render_frame
   plot_map
   plot_trajectories
   plot_track_bounds
   filter_by_states


Estimators
----------

.. currentmodule:: pangeo_fish.hmm.estimator
.. autosummary::
   :toctree: generated

   EagerEstimator
   ChunkedEstimator


Predictors
----------

.. currentmodule:: pangeo_fish.hmm.prediction
.. autosummary::
   :toctree: generated

   Gaussian2DCartesian


Searches
--------

.. currentmodule:: pangeo_fish.hmm.optimize.scipy
.. autosummary::
   :toctree: generated

   GridSearch
   EagerBoundsSearch
   TargetBoundsSearch
   OptimizationNotConvergedWarning

Movement scale (sigma)
----------------------

.. currentmodule:: pangeo_fish.sigma
.. autosummary::
   :toctree: generated

   length_to_km
   lengths_to_km
   parameters_in_km
   sigma_variable_in_km
   sigma_km_per_day
   unit_keys
   time_step_to_seconds
   SigmaUnitsWarning

.. currentmodule:: pangeo_fish.hmm.legacy_radians
.. autosummary::
   :toctree: generated

   legacy_radians_to_km
   legacy_km_to_radians
   legacy_radius_km


Low-level Functions
-------------------

Distributions
#############

.. currentmodule:: pangeo_fish.distributions
.. autosummary::
   :toctree: generated

   planar2d.create_covariances
   planar2d.normal_at
   healpix.normal_at


Trajectory Generation
#####################

.. currentmodule:: pangeo_fish.hmm.decode
.. autosummary::
   :toctree: generated

   mean_track
   modal_track
   viterbi
   mean_track_mixed
   modal_track_mixed
   mixed_states_density
   viterbi_posterior_mixed


HMM Filtering
#############

.. currentmodule:: pangeo_fish.hmm.filter
.. autosummary::
   :toctree: generated

   score
   forward
   backward
   forward_backward
   forward_backward_chunked
   time_blocks
   time_chunk_bytes


Dry Cells
#########

.. currentmodule:: pangeo_fish.drycells
.. autosummary::
   :toctree: generated

   dry_mask
   count_dry_cells
   mask_dry_cells
   DryCellWarning

Outputs of a run
----------------
.. currentmodule:: pangeo_fish.runstore
.. autosummary::
   :toctree: generated

   run_path
   experiment_id
   run_location
   files_root
   write_step
   open_step
   open_terms
   open_run
   write_source
   open_source
   write_parameters
   read_parameters
   write_resampling_info
   read_resampling_info
   write_tracks
   read_tracks
   consolidate_run
   index_project
   open_project
   variant_path
   prepare_run
   delete_run
   delete_from_step
   RunStoreError
   RunExistsError

HEALPix Zarr stores
-------------------
.. currentmodule:: pangeo_fish.storage
.. autosummary::
   :toctree: generated

   write_healpix_zarr
   open_healpix_zarr
   with_dggs_metadata
   prepare_dggs_zarr
   pad_to_parents
   has_padding
   drop_padding
   stored_chunk_level
   default_chunk_level
   chunk_summary
   write_plain_zarr

.. currentmodule:: pangeo_fish.dggs
.. autosummary::
   :toctree: generated

   canonical_ellipsoid
   grid_ellipsoid
   grid_attrs
   with_grid_attrs
   with_cf_attrs

Mixed-level grid
----------------
.. currentmodule:: pangeo_fish.leaf_grid
.. autosummary::
   :toctree: generated

   build_leaf_set

.. currentmodule:: pangeo_fish.mixed
.. autosummary::
   :toctree: generated

   read_leaf_set
   check_same_leaves

.. currentmodule:: pangeo_fish.gauges
.. autosummary::
   :toctree: generated

   list_gauges
   fetch_gauges
   fetch_gauges_in_area
   GaugeSeries
   GaugeError
   GaugeDownloadDeclined
