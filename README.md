# TethysFlow

> **Interactive Animation**: [Scotian Shelf Hydrodynamic Temperature Animation](https://mum0n.github.io/TethysFlow/) ([direct MP4](https://mum0n.github.io/TethysFlow/hydrodynamic_temperature_animation.mp4))

`TethysFlow` is a regional hydrostatic ocean circulation model built on `Oceananigans.jl` and integrated with the `Tethys` geospatial data layer and the `TethysBathy` bathymetry and coastline repository. It ingests published bathymetric, coastline, atmospheric, tidal, and hydrographic products, constructs an immersed-boundary computational grid, integrates the three-dimensional primitive equations, and persists realized circulation fields to self-contained Zarr stores.

## Architectural Overview

`TethysFlowRun.jl` executes the pipeline stages implemented in [`src/driver.jl`](src/driver.jl):

- **Data Ingestion (`--data`)**: Resolves bathymetry and coastline through the `TethysBathy` repository, fetches surface meteorological forcing, tidal harmonic atlases, and open-boundary hydrography into the shared lakehouse and run input directory.
- **Grid & Immersed Boundary (`--grid`)**: Builds either a spherical `LatitudeLongitudeGrid` or a projected planar `RectilinearGrid` (`lambert`, `utm`, `mercator`, `rotated`) on CPU or GPU (CUDA), fitting real seafloor topography via `GridFittedBottom`.
- **Hydrodynamic Model (`--model`)**: Assembles a `HydrostaticFreeSurfaceModel` with the TEOS-10 equation of state, Coriolis acceleration, split-explicit free surface, vertical turbulence closure, horizontal scalar diffusivity, quadratic bottom drag, surface heat and momentum fluxes, tidal forcing, and open-boundary sponge relaxation.
- **Numerical Simulation (`--sim`)**: Advances baroclinic and barotropic modes adaptively, writes periodic Oceananigans JLD2 restart checkpoints, logs Courant numbers, and streams 4D field snapshots (`u`, `v`, `w`, `T`, `S`) to a Tethys Zarr store.
- **Visualization (`--viz`)**: Generates diagnostic figures and animations from completed outputs.

## Command-Line Interface and Programmatic Entry

Launch a simulation from the package root:

```bash
julia --project=. TethysFlowRun.jl --all
julia --project=. TethysFlowRun.jl --all --config=configs/scotian_shelf.toml
julia --project=. TethysFlowRun.jl --grid --config=scotian_shelf
```

Supported CLI flags in `TethysFlowRun.jl`:

- `--data`, `--grid`, `--model`, `--sim`: Execute a specific pipeline stage (and its prerequisites).
- `--all`: Execute the full sequence, data through visualization.
- `--segment <stage>` or `--segment=<stage>`: Select a single pipeline stage (`data`, `grid`, `model`, `sim`, `viz`, or `all`).
- `--viz`: Generate diagnostic summaries and visualizations from completed outputs.
- `--config <path>` or `--config=<path>`: Select a configuration name or TOML path.
- `--output-dir <path>` or `--output-dir=<path>`: Override `[storage] output_dir` / `output_path` without editing the TOML file.
- `--overwrite` or `--fresh`: Clear prior model results (`hydrodynamics.zarr`, checkpoints, attempt sidecar) while retaining cached `inputs/`.
- `--blank-state` or `--blank_state`: Clear both prior model results and cached `inputs/` before executing.
- `--save-config [<path>]`: Write the resolved configuration dictionary to disk and exit (defaults to `<output_dir>/resolved_config.toml`).
- `--help` or `-h`: Print CLI usage information and exit.

Programmatic configuration loading separates parsing from option normalization:

```julia
using Tethys, TethysFlow

cfg = load_configuration("configs/scotian_shelf.toml")
cfg["storage"]["output_path"] = Tethys.lakehouse_dir("TethysFlow", "scotian_shelf")
opts = configuration_to_options(cfg)
```

`load_configuration` validates section names so misspelled sections raise an error on load. `configuration_to_options` converts the dictionary into an immutable `HydrodynamicOptions` struct consumed by all pipeline segments.

## Lakehouse Storage Layout and Data Assimilation

`TethysFlow` separates machine-level shared datasets from per-run outputs using a two-part lakehouse layout. `Tethys.lakehouse_dir()` resolves the shared workspace lakehouse root (`../lakehouse`); the assimilated-product registry is `TethysClimateData.store_root()`, configured in `TethysClimateData/default_storage.toml` (`[storage] store_root`, defaulting to `../lakehouse/Tethys`). `TethysFlow.ocean_store_root()` returns this run's root under the lakehouse.

```text
../lakehouse/
  catalog.toml
  Tethys/
    etopo2022.bathymetry
    coastline.parquet
    era5/
    tpxo9/
    woa23/
    glorys/
  TethysFlow/
    scotian_shelf/
      inputs/
      checkpoints/
      hydrodynamics.zarr
```

### Pre-Flight Assimilation Check

Before starting a run, `assimilation_status` inspects which external products are present locally and which require downloading:

```julia
assimilated = TethysFlow.assimilation_status(opts)
TethysFlow.report_assimilation_status(stdout, assimilated)
```

Assimilation is idempotent: existing products in the lakehouse are reused unless `force = true` is passed.

### Data Product Requirements and Credentials

`configs/scotian_shelf.toml` requires local or fetched data products and raises an error if any are missing; there is no analytical fallback for a named source:

- **`bathy_source = "nwa_bathymetry"`**: Measured Northwest Atlantic shelf soundings (no silent fallback to `etopo2022`).
- **`coastline_source = "natural_earth_10m"`**: Public-domain high-resolution land polygons (`50m` and `110m` are coarser alternatives).
- **`wind_source = "open_meteo"`**: Hourly ERA5-derived surface winds (`u10`, `v10`) and atmospheric state variables (`t2m`, `d2m`, `msl`, `ssrd`, `strd`, `tcc`) for bulk air-sea flux closure.
- **`hydrography_source = "glorys12v1"` and `ocean_boundary_source = "glorys12v1"`**: Copernicus Marine 3D temperature, salinity, and horizontal velocity (`thetao`, `so`, `uo`, `vo`). Requires credentials in `~/.copernicusmarine/credentials`. Keyless `woa23` provides temperature and salinity climatology only, with zero boundary currents.
- **`tides_source = "tpxo9"`**: TPXO9-Atlas global tidal harmonic solution (~4.7 GB archive fetched once, from which `u_tpxo9.v1.nc` is extracted).

## Grid Architecture and Coordinate Systems

Computational grids are constructed via [`build_shelf_grid`](src/data/grid_bathymetry.jl) either on spherical geographic coordinates (`crs = "geographic"`, a `LatitudeLongitudeGrid` bounded by `lon_min`, `lon_max`, `lat_min`, `lat_max`) or on projected planar coordinates (`crs` in `"lambert"`, `"utm"`, `"mercator"`, `"rotated"`, a Cartesian `RectilinearGrid` centered at `(lon_center, lat_center)` with azimuth `rotation_deg` counter-clockwise from east and extents `extent_along_shelf_km`, `extent_cross_shelf_km`).

In `configs/scotian_shelf.toml`, the production grid uses a rotated Lambert Conformal Conic projection (`crs = "lambert"`, `rotation_deg = 24.5`, `lambert_lat1 = 42.5`, `lambert_lat2 = 48.5`, centered at `61.5°W, 45.95°N`) spanning $1152\ \text{km} \times 896\ \text{km}$ on $576 \times 448$ horizontal cells ($2.0\ \text{km}$ isotropic spacing).

### Vertical Discretization and Depth Conventions

All user-facing depth inputs (`[grid] depths`, `inshore_depth`, `shelf_slope`, `vertical_break_depth`, `max_save_depth`) are positive distances $D \ge 0$ downward from the sea surface. Internally, `TethysFlow` maps these to negative Oceananigans elevations $z = -D \le 0$. Legacy negative values are normalized defensively via `abs(Float64(...))` in [`src/config/conversion.jl`](src/config/conversion.jl).

- **`depths`**: Monotonically increasing vector of positive vertical face depths in meters starting at $0.0\ \text{m}$ to domain floor. In `configs/scotian_shelf.toml`, 33 faces (32 layers) span $0\ \text{m}$ to $500\ \text{m}$, with $3\text{–}5\ \text{m}$ spacing in the upper $20\ \text{m}$ and $18\text{–}37\ \text{m}$ spacing through the shelf basins and Laurentian Channel.
- **`vertical_break_depth`**: Positive shelf-break depth separating refined upper layers from deep layers in `two_segment` stretching.
- **`inshore_depth`**: Minimum water depth floor ($10.0\ \text{m}$) along wet coastal cells to prevent dry cliff singularities.
- **`max_save_depth`**: Maximum positive depth ($500.0\ \text{m}$) retained for Zarr storage.

### Topography and Immersed Boundaries

Seafloor topography is mapped onto the computational grid via [`build_immersed_grid_from_real_data`](src/data/grid_bathymetry.jl). Bathymetry is bilinearly interpolated onto interior cell centers on the CPU prior to GPU transfer, bounded to $[H_{\min}, H_{\max}]$ (`inshore_depth` to `max_water_depth`) to avoid drying-cliff singularities, and smoothed over `smoothing_passes` Laplacian passes before constructing `GridFittedBottom`. Setting `mask_bay_of_fundy = true` masks the hypertidal upper Bay of Fundy shallows as solid land so localized vertical velocity spikes do not collapse the adaptive timestep.

On GPU runs (`use_gpu = true`), grid coordinate vectors and immersed `bottom_height` are halo-padded `OffsetArray` objects backed by `CuArray`; host inspection must unwrap `Array(parent(a))`.

## Physical Model Formulations and Assumptions

### Governing Equations and Parameterizations

`TethysFlow` solves the hydrostatic primitive equations using the TEOS-10 equation of state (`SeawaterPolynomials.TEOS10EquationOfState`, $\rho_0 = 1025\ \text{kg m}^{-3}$), fifth-order `WENO()` advection for momentum and tracers, and a `SplitExplicitFreeSurface` barotropic-baroclinic solver. Coriolis acceleration uses `HydrostaticSphericalCoriolis` on spherical grids and a beta-plane or $f$-plane approximation at `coriolis_latitude` on projected planar grids.

Vertical mixing is selected via `turbulence_closure` (`"catke"` prognostic TKE closure, with `"nemotke"` retained as a legacy alias, `"smagorinsky"`, `"amd"`, or constant diffusivity). Under `"catke"` / `"nemotke"` or constant diffusivity, horizontal dissipation uses `HorizontalScalarDiffusivity` with `horizontal_viscosity` ($\nu_h$) and `horizontal_diffusivity` ($\kappa_h$); `"smagorinsky"` and `"amd"` apply dynamic eddy closures. Bottom stress uses quadratic `BulkDrag` with coefficient `cd_drag` (default $2.5 \times 10^{-3}$); it enters as an explicit boundary flux, and the adaptive step controller is what protects its stability. Surface wind stress is computed from 10 m winds using Large & Pond (1981) / Garratt (1977) drag. When `bulk_heat_flux = true`, bulk sensible, latent, shortwave, and longwave fluxes are combined with Haney sea-surface temperature relaxation (`sst_damping_coefficient`); otherwise a constant `surface_heat_flux` ($\text{W m}^{-2}$) is applied. Two further surface options are enabled in the production configuration: two-band Jerlov Type III penetrative shortwave radiation (`penetrative_shortwave`) and a 0-layer thermodynamic sea-ice parameterization (`enable_sea_ice`) with freezing-point clamping, brine rejection, ice albedo, and wind attenuation.

### Lateral Boundary Relaxation and Sponge Architecture

Open boundaries (`active_boundaries`, e.g., `["east", "south"]`) apply quadratic sponge damping $\gamma \in [0, 1]$ over inward distance $L_s$ (`buffer_km`):

$$\gamma_e(\lambda) = \begin{cases}
1, & \lambda \ge \lambda_{\max} \\
\left(\dfrac{\lambda - (\lambda_{\max} - L_s)}{L_s}\right)^2, & \lambda_{\max} - L_s < \lambda < \lambda_{\max} \\
0, & \lambda \le \lambda_{\max} - L_s
\end{cases}$$

and analogously for west, north, and south edges, combined as $\gamma = \max(\gamma_e, \gamma_w, \gamma_n, \gamma_s)$. Lateral relaxation enters prognostic tendencies as:

$$\mathcal{F}_\psi = -\frac{\gamma}{\tau_{\text{relax}}} (\psi - \psi_{\text{target}})$$

where $\psi \in \{u, v, T, S\}$ and $\tau_{\text{relax}}$ is `sponge_timescale_seconds`. Temperature and salinity relax toward observed boundary hydrography (`glorys12v1` or `woa23`), while momentum relaxes toward observed `uo`/`vo` currents when present or prescribed `u_inflow`/`v_inflow` otherwise. All non-`:clamped` `obc_type` labels (including `"flather_chapman"`) install Oceananigans `PerturbationAdvection` (`outflow_timescale = Inf`) rather than a Flather-Chapman radiation condition. When observation assimilation is enabled (`[observations]`), the configured `15 d` window is widened automatically to an effective `±21 d` cutoff (`3σ_t`, `σ_t = 7 d`).

### GPU Device Kernel Lowering

Passing closures that capture heap-allocated objects prevents CUDA LLVM IR generation. [`CartesianSpongeMask`](src/model/hydrodynamic_model.jl) and surface flux functors are concrete, immutable `isbits` structs implementing `Adapt.adapt_structure`:

| Relaxation Target | Behavior on GPU |
|---|---|
| `Field` | Materialized onto matching face/center layout (`XFaceField` for `u`, `YFaceField` for `v`). |
| `isbits` callable | Lowers by value (used for tidal harmonic coefficients and time-series surface fluxes). |
| Non-`isbits` callable | Fails with `KernelError: passing non-bitstype argument`. |

For `ContinuousForcing` with `parameters`, the callable must accept `(x, y, z, t, parameters)` and apply rate and mask internally.

### Tidal Forcing and Tide Handover

When `enable_tides = true`, TPXO9 harmonic constituents (`tidal_constituents`, e.g., `["M2", "S2", "N2"]`) with nodal corrections $f, u$ and equilibrium phase $V_0$ are applied as an additive tendency alongside the momentum sponge. Setting `tidal_placement = "boundary"` restricts tidal forcing to open boundaries so barotropic tidal waves propagate inward dynamically without artificial interior resonance.

Downstream particle-tracking consumers such as `TethysDrift` must set `enable_tides = false` when reading `TethysFlow` output stores so tides are not double-counted.

### Time Stepping, Barotropic Stability, and Checkpointing

With `adaptive_cfl = true`, $\Delta t \in [\Delta t_{\min}, \Delta t_{\max}]$ is governed by the minimum of the advective Courant limit (`target_cfl`), the barotropic gravity-wave Courant limit (`target_wave_cfl`), and the layer-resolved quadratic bottom-drag stability bound $c_d |\mathbf{u}_h|_{\max, k} \Delta t / \Delta z_k$:

$$\text{CFL}_{\text{wave}} = c \, f_{\text{sub}} \, \Delta t \sqrt{\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}}, \quad c = \sqrt{g H}$$

Output writing begins after `spinup_hours` of integration. Hydrodynamic restart checkpoints (prognostic `u`, `v`, `η`, `T`, `S`, `e` only) are serialized to `<output_dir>/checkpoints/` every `checkpoint_schedule_seconds` of simulated time; `auto_restart = true` resumes from the latest valid checkpoint when extending `sim_duration_hours`. Note that the external 0-layer sea-ice thickness `h_ice` is not serialized in JLD2 checkpoints and resets to zero on restart.

## Output Store Structure and Visualization

`TethysOutputCallback` streams snapshots to `<output_dir>/hydrodynamics.zarr` at cadence `output_schedule_seconds` down to `max_save_depth`. On projected planar grids with `reproject = true`, velocity vectors are rotated by the local grid convergence angle $\gamma$ to true East/North, all fields are bilinearly reprojected onto a regular geographic grid, and dry/sub-seabed cells are masked to `NaN` using the reprojected `bottom_height` (persisted in `.zattrs`).

Two-dimensional depth-slice animations, regional temperature assessments, and manuscript regional summaries can be generated via [`visualize.jl`](visualize.jl) and [`media/characterize_regions.jl`](media/characterize_regions.jl):

```bash
julia --project=. visualize.jl animate speed 0.0 ../lakehouse/TethysFlow/scotian_shelf/hydrodynamics.zarr
julia --project=. visualize.jl animate --variable=temperature --depth=-50 --store=../lakehouse/TethysFlow/scotian_shelf/hydrodynamics.zarr
julia --project=. visualize.jl animate --variable=speed --bottom --store=../lakehouse/TethysFlow/scotian_shelf/hydrodynamics.zarr
julia --project=. visualize.jl assessment --store=../lakehouse/TethysFlow/scotian_shelf/hydrodynamics.zarr
julia --project=. media/characterize_regions.jl
```

`media/characterize_regions.jl` reads the archived daily habitat store (`outputs/habitat_daily.zarr`) and writes a calendar-year 2020 hydrographic summary (`media/regional_hydrography_summary.csv`) and seasonal bottom-temperature cycle figure (`media/fig_regional_bottom_temp_cycles.png`) across ten Scotian Shelf/margin subregions and the three DFO snow crab CFAs (`N-ENS`, `S-ENS`, and `CFA 4X`).

See [`TethysFlowApi.md`](TethysFlowApi.md) for exported functions, output schemas, and examples of consuming `TethysFlow` stores in external Julia projects.

## Configuration Profiles and Key Knobs

| Configuration | Grid Type | Resolution / Size | Primary Data Sources | Purpose |
|---|---|---|---|---|
| [`configs/scotian_shelf.toml`](configs/scotian_shelf.toml) | Rotated Lambert Conformal Conic | $576 \times 448 \times 32$ ($500\,\text{m}$ floor) | NWA soundings, GLORYS12V1, Open-Meteo (ERA5), TPXO9, CIOOS 2026 | Single-year 2026 Scotian Shelf production run |
| [`configs/scotian_shelf_hindcast.toml`](configs/scotian_shelf_hindcast.toml) | Rotated Lambert Conformal Conic | $576 \times 448 \times 32$ ($500\,\text{m}$ floor) | NWA soundings, GLORYS12V1, Open-Meteo (ERA5), TPXO9, CIOOS 1996-2026 | Year-by-year 1996 to 2026 Scotian Shelf hindcast template |
| [`configs/default.toml`](configs/default.toml) | Geographic | $32 \times 38 \times 8$ ($1500\,\text{m}$ floor) | ETOPO2022, WOA23, Open-Meteo | Keyless Cape Breton demonstration |

### Year-by-Year Multi-Decadal Hindcast (1996 to 2026)

[`scripts/run_scotian_shelf_hindcast.jl`](scripts/run_scotian_shelf_hindcast.jl) runs [`configs/scotian_shelf_hindcast.toml`](configs/scotian_shelf_hindcast.toml) sequentially one calendar year at a time into separate lakehouse directories (`../lakehouse/TethysFlow/scotian_shelf_hindcast/year=YYYY/`). For each year $Y$, the script writes a resolved yearly config with a 31-day December $(Y-1)$ pre-spinup (`wind_time_iso = "(Y-1)-12-01T00:00:00Z"`, `spinup_hours = 744.0`) and exact calendar duration (`8760` h, `8784` h in leap years, or `7296` h for partial 2026 through October), then launches `TethysFlowRun.jl` in a fresh Julia subprocess so each year downloads only its own ERA5 winds and GLORYS12V1 boundary subset and releases GPU memory before starting the next year. Completed years write `run_complete.toml` and are skipped automatically on resume (pass `--force` to rerun).

```powershell
make hindcast-dry-run                                        # preview 1996-2026 schedule
make hindcast                                                # run all years 1996:2026
make hindcast HINDCAST_YEARS=2020:2026                       # run a year subset
make hindcast HINDCAST_YEARS=2026 HINDCAST_FLAGS="--no-viz"  # simulation only (skip animations)
```

Key TOML parameters:

- **`[hydrodynamics] sim_duration_hours`**: Total simulation length. Extending this value on an existing run resumes from the latest checkpoint when `auto_restart = true`.
- **`[storage] output_schedule_seconds`**: Snapshot interval (e.g., `1800.0` s for high-frequency animation, `3600.0` s or `21600.0` s for archival storage).
- **`[tides] enable_tides` and `tidal_placement`**: Toggle TPXO9 boundary tidal forcing versus wind- and buoyancy-only circulation.
- **`[boundaries] ocean_boundary_source`**: `"glorys12v1"` for full tracer and current boundary forcing (requires credentials), `"woa23"` for keyless tracer-only climatology, or `"synthetic"` for idealized profiles.
- **`[data] bathy_source`**: `"nwa_bathymetry"` for regional shelf soundings or `"etopo2022"` for global ~450 m relief.
- **`[hydrodynamics] turbulence_closure`, `horizontal_viscosity`, `horizontal_diffusivity`**: Control vertical mixing complexity and horizontal numerical damping.
- **`[grid] depths`**: Explicit vertical interface list; refining spacing in the upper 0 to 50 m improves mixed-layer and pycnocline representation at the cost of tighter vertical CFL constraints.
- **`[observations]`**: Controls time-windowed 3D observation nudging / optimal interpolation (`assimilation_method`, `bottom_temperature_file`, `profile_file`, `mooring_file`, `nudging_tau_seconds`, `B`, `R`, `qc_vmin`, `qc_vmax`). Relative paths such as `"observations/bottom"`, `"observations/profiles"`, and `"observations/moorings"` resolve first against `<input_dir>` and then against the shared `Tethys` lakehouse (`lakehouse/Tethys/ingested/`). Keeping `mooring_file = ""` reserves fixed moorings as independent continuous Eulerian groundtruth. Per-source or per-`source:station_id` additive sensor bias corrections can be supplied via optional `source_bias_T` and `source_bias_S` tables (subtracted at load time by `load_observation_store`, which also preserves `source` and `station_id` provenance on every loaded record).
