# TethysFlow API and Output Reference

This reference documents the public Julia API of `TethysFlow`, the on-disk schema of `hydrodynamics.zarr` and restart checkpoints, and patterns for consuming `TethysFlow` outputs in external projects such as `TethysDrift` or analysis workflows.

## Module Overview

`TethysFlow` provides functions across six areas. Names below are called as `TethysFlow.name` unless `src/TethysFlow.jl` exports them:

- **Configuration**: `load_configuration`, `save_configuration`, `get_default_configuration`, `configuration_to_options`, `options_to_configuration`, `to_hydrodynamic_config`, `resolve_config_name`, `study_domain_ranges`, `embedding_domain_ranges`, `HydrodynamicOptions`, `HydrodynamicConfig`.
- **Pipeline Segments**: `run_segment_data`, `run_segment_grid`, `run_segment_model`, `run_segment_simulation`, `run_segment_viz`.
- **Grid, Projection & Bathymetry**: `build_shelf_grid`, `build_immersed_grid_from_real_data`, `extract_grid_coordinates`, `two_segment_z_faces`, `stretched_tanh_z_faces`, `scotian_shelf_z_faces`, `CoordRefSystemsProjection`, `UTMProjection`, `LambertProjection`, `MercatorProjection`, `GeographicProjection`, `RotatedFrame`, `build_projection`, `project_forward`, `project_inverse`, `rotate_vector_to_grid`, `rotate_vector_to_geo`, `reproject_to_geographic`.
- **Model, Sponge & Tides**: `build_hydrodynamic_model`, `run_hydrodynamic_simulation!`, `CartesianSpongeMask`, `stitch_shelf_domains`, `get_tidal_frequency`, `astronomical_tide_correction`, `resolve_architecture`.
- **Data Assimilation**: `qc_observations`, `obs_indices`, `nudging_tendency`, `optimal_interpolation`, `load_observation_csv`, `build_observation_nudging`, `assimilation_status`, `report_assimilation_status`, `ocean_store_root`.
- **Output & Diagnostics**: `output_zarr_path`, `build_zarr_compressor`, `store_interval_count`, `extract_hydrodynamic_dataset`, `compute_hydrodynamic_diagnostics`.

---

## Programmatic Pipeline API

### Loading Configuration and Checking Inputs

```julia
using Tethys, TethysFlow

cfg = load_configuration("configs/scotian_shelf.toml")
opts = configuration_to_options(cfg)

status = TethysFlow.assimilation_status(opts)
TethysFlow.report_assimilation_status(stdout, status)
```

- `load_configuration(path)`: Parses TOML and validates every top-level section against `CONFIG_SECTIONS`, throwing an error on unknown sections.
- `configuration_to_options(cfg::AbstractDict) -> HydrodynamicOptions`: Normalizes units, depths (`D >= 0` downward), paths, and defaults into an immutable `HydrodynamicOptions` struct.
- `options_to_configuration(opts::HydrodynamicOptions) -> Dict{String, Any}`: Serializes `HydrodynamicOptions` back to a nested TOML-compatible dictionary.

### Running Pipeline Segments in Julia

```julia
data_res  = run_segment_data(; opts = opts)
grid_res  = run_segment_grid(; opts = opts)
model_res = run_segment_model(;
    opts = opts,
    immersed_grid = grid_res.immersed_grid,
    projection = grid_res.projection,
    wind_file = data_res.projected_wind_file,
    tau_x = data_res.tau_x,
    tau_y = data_res.tau_y,
)
sim_res   = run_segment_simulation(;
    opts = opts,
    model = model_res.model,
    projection = grid_res.projection,
)
viz_res   = run_segment_viz(; opts = opts)
```

Each segment returns a `NamedTuple`:
- `run_segment_data`: `(tau_x, tau_y, projected_wind_file, wind_file, ...)`
- `run_segment_grid`: `(immersed_grid, projection, ...)`
- `run_segment_model`: `(model, ...)`
- `run_segment_simulation`: `(simulation, output_path, checkpoint_path)`

---

## Output Data Structures

### 1. Zarr Store (`hydrodynamics.zarr`)

The primary handover product between `TethysFlow` and downstream packages is a directory-based Zarr store located at `output_zarr_path(opts.output_dir)` (typically `../lakehouse/TethysFlow/<run_name>/hydrodynamics.zarr`).

#### Axes and Dimensions

- **`lon`** (1D `Float64`, degrees east): Cell-center longitudes on the geographic output grid.
- **`lat`** (1D `Float64`, degrees north): Cell-center latitudes on the geographic output grid.
- **`depth` / `z`** (1D `Float64`, meters): Cell-center vertical coordinates (`z <= 0`) in the model's native k order: index 1 is the deepest level and the last index is the surface. Levels below the immersed seabed are masked to `NaN`.
- **`time`** (1D `Float64` or `DateTime`): Written snapshot timestamps after `spinup_hours`.

#### Variables

- **`u`** (`lon × lat × depth × time`, $\text{m s}^{-1}$): Eastward velocity component (rotated to geographic East if `reproject = true`).
- **`v`** (`lon × lat × depth × time`, $\text{m s}^{-1}$): Northward velocity component (rotated to geographic North if `reproject = true`).
- **`w`** (`lon × lat × depth × time`, $\text{m s}^{-1}$): Vertical velocity component (positive upward).
- **`T`** (`lon × lat × depth × time`, $^\circ\text{C}$): Potential/conservative temperature.
- **`S`** (`lon × lat × depth × time`, $\text{PSU}$): Practical/absolute salinity.
- **`eta`**: Free-surface elevation. It is not written by the Zarr output callback, which archives `u, v, w, T, S`; η exists only in the JLD2 restart archive. Note that JLD2 checkpoints preserve prognostic `(u, v, η, T, S, e)` only; external 0-layer sea-ice thickness `h_ice` is not serialized and resets to zero on restart.
- **`bottom_height`**: Seabed elevation in metres, negative in the ocean and `>= 0` on land. It is a root attribute (with `bottom_height_shape`), not a Zarr variable.

Dry land columns and sub-seabed cells ($z_k < z_{\text{bed}}(i, j)$, or any cell where $z_{\text{bed}} \ge 0$) are masked to `NaN` on the native grid before reprojection, and again after it.

#### Root Metadata (`.zattrs` and `SimulationResult` Contract)

The Zarr root attributes written by `TethysOutputCallback` record provenance and grid geometry: `title`, `created_utc`, `spinup_seconds`, `time_origin_iso`, `bottom_height` and `bottom_height_shape`, the CRS attributes, `grid_type`, `grid_units`, `source_grid_type`, `reprojected_to`, `rotation_deg`, `lon_center`, and `lat_center`.

A separate handover record is defined in `src/model/simulation_result.jl` and read by `open_simulation_result`. Its contract keys (`OCEAN_PARAMETER_KEYS`) are `domain_lon`, `domain_lat`, `z_range`, `bathy_source`, `bathymetry_tier`, `realized_domain_lon`, `realized_domain_lat`, `realized_grid_spacing_lon`, `realized_grid_spacing_lat`, `ocean_parameters_resolved`, `simulation_start_time`, `simulation_end_time`, and `schema_version`. It is written by `write_simulation_result`; the CLI does not currently call the writer, so a store produced by `TethysFlowRun.jl` carries the Zarr attributes above but not the handover keys.

### 2. Extracted Slice Structure (`extract_hydrodynamic_dataset`)

`TethysFlow.extract_hydrodynamic_dataset(hydro_input; kwargs...)` reads either a `hydrodynamics.zarr` store, an output directory containing one, or a legacy `.jld2` file, and returns a normalized `NamedTuple`:

```julia
ds = TethysFlow.extract_hydrodynamic_dataset(
    store_path;
    time_index = nothing,   # or time_seconds = 86400.0
    depth = nothing,        # or depth_level = 1
)
```

Returned fields:
- `lons::Vector{Float64}`, `lats::Vector{Float64}`, `depths::Vector{Float64}`
- `u::Array{Float64, 3}`, `v::Array{Float64, 3}`, `w::Array{Float64, 3}`
- `temperature::Array{Float64, 3}`, `salinity::Array{Float64, 3}`
- `bathymetry::Matrix{Float64}`
- `time_seconds::Float64`

`T` and `S` are accepted as *input* aliases where a reader documents them; the returned record uses the long names above.

### 3. Derived Diagnostics (`compute_hydrodynamic_diagnostics`)

```julia
diag = TethysFlow.compute_hydrodynamic_diagnostics(
    ds.lons, ds.lats, ds.depths,
    ds.u, ds.v, ds.w, ds.temperature, ds.salinity
)
```

Computes derived physical diagnostics (`NamedTuple`): `density`, `stratification` ($N^2$, $\text{s}^{-2}$), `salinity_stratification`, `diffusion`, `viscosity`, `richardson` (gradient Richardson number), and `vorticity` ($\zeta = \partial v/\partial x - \partial u/\partial y$, $\text{s}^{-1}$), which is a 2-D field evaluated at the surface level only. Density uses a linear Boussinesq equation of state (35 PSU assumed if `salinity === nothing`); this is a diagnostic approximation, not the model's TEOS-10 equation of state.

---

## Using `TethysFlow` Outputs in Other Projects

### Reading Directly via `Tethys` (Recommended for Loose Coupling)

External packages such as `TethysDrift` or `TethysBio` do not need to import `TethysFlow` or `Oceananigans`. They only need the path to `hydrodynamics.zarr` and `Tethys.load_dataset`:

```julia
using Tethys

store_path = Tethys.lakehouse_dir("TethysFlow", "scotian_shelf", "hydrodynamics.zarr")
ds = Tethys.load_dataset(store_path; backend = :zarr)

lons = Float64.(collect(ds.coords[:lon].data))
lats = Float64.(collect(ds.coords[:lat].data))
deps = Float64.(collect(ds.coords[:depth].data))
times = collect(ds.coords[:time].data)

# Read 3D temperature at the final written time step
nt = length(times)
T_latest = Float64.(Array(ds.variables["T"].data[:, :, :, nt]))
```

### Handling Checkpoints and Partial Runs

If a simulation is still running or stopped early, `TethysFlow.store_interval_count(store_path)` returns the number of actually committed time intervals (`1:n_written`), avoiding trailing uninitialized Zarr fill chunks:

```julia
using TethysFlow

n_written = TethysFlow.store_interval_count(store_path)
ds_latest = TethysFlow.extract_hydrodynamic_dataset(store_path; time_index = n_written)
```

### Extracting Seabed (Bottom) Fields

Because `ds.depths` is ordered from surface to depth and dry/sub-seabed cells are `NaN`, bottom fields (such as bottom temperature for benthic habitat modeling) are extracted by finding the deepest wet cell at each `(i, j)` above `ds.bathymetry`:

```julia
t_bot = fill(NaN, length(ds_latest.lons), length(ds_latest.lats))
for j in eachindex(ds_latest.lats), i in eachindex(ds_latest.lons)
    b = ds_latest.bathymetry[i, j]
    (!isfinite(b) || b >= 0.0) && continue
    # Select deepest k where z_k > b
    best_k = 0
    best_z = Inf
    for k in eachindex(ds_latest.depths)
        z_k = ds_latest.depths[k] > 0 ? -ds_latest.depths[k] : ds_latest.depths[k]
        if z_k > b && z_k < best_z
            best_z = z_k
            best_k = k
        end
    end
    best_k > 0 && (t_bot[i, j] = ds_latest.temperature[i, j, best_k])
end
```

### Tide Handover Contract

When `TethysFlow` runs with `enable_tides = true`, the stored `(u, v, w)` fields in `hydrodynamics.zarr` already contain the dynamic barotropic and baroclinic tidal response. Downstream Lagrangian or biogeochemical consumers must disable independent analytic tidal superposition (`enable_tides = false` in `TethysDrift`) to avoid double-counting tidal currents.
