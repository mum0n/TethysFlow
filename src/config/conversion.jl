"""
    conversion.jl

Configuration conversion.

Turning the nested dictionary into runtime options and into the three pure config
structs, and back. `get_val` lives here because it is how a dict may be missing
keys during conversion.
"""

"""
    _PROJECT_ROOT

The root of this package -- the directory holding `src/`, `configs/` and `Project.toml`.

Configured output paths are resolved against it, so a run started from any working
directory writes to the same place.
"""
const _PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

# Accepted spellings for the configuration enums. Each list is exactly what the code
# downstream handles: a value outside it has no defined behaviour and would otherwise
# select a fallback branch silently.
const _VALID_VERTICAL_STRETCHING = (
    :oceananigans, :uniform, :tanh, :stretched, :two_segment, :csv
)
const _VALID_ATMOSPHERIC_SOURCES = (:era5, :era5_climatology, :mhw, :synthetic)
const _VALID_HYDROGRAPHY_SOURCES = (
    :synthetic, :woa23, :glorys12v1, :glorys_climatology, :copernicus, :cmesms
)
const _VALID_TIDAL_PLACEMENTS = (:boundary, :interior, :both)
const _VALID_TURBULENCE_CLOSURES = (
    :smagorinsky, :smagorinsky_lilly, :amd, :anisotropic_minimum_dissipation,
    :nemotke, :catke, :tke, :constant
)

"""
    _validated_choice(section, key, value::Symbol, valid) -> Symbol

Return `value` when it is one of `valid`, and otherwise raise an error naming the
section, the key, the value that was written, and every accepted value.
"""
function _validated_choice(
    section::AbstractString,
    key::AbstractString,
    value::Symbol,
    valid::Tuple{Vararg{Symbol}}
)::Symbol
    value in valid && return value
    error(
        "[$(section)] $(key) = \"$(value)\" is not a recognized choice. Valid values: " *
        join(("\"$(v)\"" for v in valid), ", ") * "."
    )
end

"""
    configuration_to_options(config_dict::AbstractDict; config_name = "", overrides...) -> HydrodynamicOptions

Convert a configuration dictionary into a validated `HydrodynamicOptions` instance,
allowing optional keyword parameter overrides.

# Inputs
- `config_dict::AbstractDict`: Parsed configuration dictionary.
- `config_name::AbstractString`: The configuration's own name, used to name its directory
  in the lakehouse when the configuration names no output directory of its own. Empty
  means "the caller did not say", and the name `default` is used.
- `overrides...`: Additional keyword arguments to override dictionary entries.

# Outputs
- `HydrodynamicOptions`: Constructed runtime options instance.
"""
function configuration_to_options(config_dict::AbstractDict;
                                  config_name::AbstractString = "",
                                  overrides...)
    # Helper to safely extract nested values with defaults
    function get_val(section::String, key::String, default_val)
        if haskey(config_dict, section) && haskey(config_dict[section], key)
            return config_dict[section][key]
        end
        return default_val
    end

    lon_min = Float64(get_val("domain", "lon_min", -71.0))
    lon_max = Float64(get_val("domain", "lon_max", -53.0))
    lat_min = Float64(get_val("domain", "lat_min", 40.0))
    lat_max = Float64(get_val("domain", "lat_max", 48.5))
    z_min   = Float64(get_val("domain", "z_min", -3500.0))
    z_max   = Float64(get_val("domain", "z_max", 0.0))

    # Projection / CRS specification:
    # Operators can supply `crs = "EPSG:32620"`, `epsg = 32620`, a WKT string, or a named projection.
    raw_crs = get_val("domain", "crs", get_val("domain", "epsg", get_val("domain", "wkt", nothing)))
    proj_val = if raw_crs !== nothing
        string(raw_crs)
    else
        String(get_val("domain", "projection", get_val("grid", "projection", "geographic")))
    end
    proj_zone_val = Int(get_val("domain", "projection_zone", get_val("domain", "utm_zone", get_val("grid", "utm_zone", 0))))
    proj_lat1_val = Float64(get_val("domain", "projection_lat1", get_val("domain", "lambert_lat1", get_val("grid", "lambert_lat1", 0.0))))
    proj_lat2_val = Float64(get_val("domain", "projection_lat2", get_val("domain", "lambert_lat2", get_val("grid", "lambert_lat2", 0.0))))
    rotation_val = Float64(get_val("domain", "rotation", get_val("domain", "rotation_deg", 0.0)))
    lon_center_val = Float64(get_val("domain", "lon_center", (lon_min + lon_max) / 2.0))
    lat_center_val = Float64(get_val("domain", "lat_center", (lat_min + lat_max) / 2.0))
    extent_x_val = Float64(get_val("domain", "extent_along_shelf_km", get_val("domain", "extent_x_km", 0.0)))
    extent_y_val = Float64(get_val("domain", "extent_cross_shelf_km", get_val("domain", "extent_y_km", 0.0)))

    buffer_km = Float64(get_val("domain", "buffer_km", get_val("biology", "buffer_km", 100.0)))

    nx = Int(get_val("grid", "nx", 50))
    ny = Int(get_val("grid", "ny", 50))
    nz = Int(get_val("grid", "nz", 10))

    bathy_source = String(get_val("data", "bathy_source", "etopo2022"))
    coastline_source = String(get_val("data", "coastline_source", "natural_earth_10m"))
    wind_source = String(get_val("data", "wind_source", "open_meteo"))
    wind_time_iso = String(get_val("data", "wind_time_iso", "2020-06-01T00:00:00Z"))

    # Shelf geometry, from [bathymetry] or [grid]. `inshore_depth` is the water depth at the landward
    # edge of the domain (positive, m); `shelf_slope` is the total rise across the shelf (m).
    # Both are read from here rather than hardcoded, so a config can actually shape its seabed.
    inshore_depth = abs(Float64(get_val("bathymetry", "inshore_depth", get_val("grid", "inshore_depth", 20.0))))
    shelf_slope   = abs(Float64(get_val("bathymetry", "shelf_slope", get_val("grid", "shelf_slope", 180.0))))
    mask_bay_of_fundy = Bool(get_val("bathymetry", "mask_bay_of_fundy", get_val("grid", "mask_bay_of_fundy", false)))

    # Tidal body forcing. `constituents` is an empty list in a config that disables tides, so
    # an empty read is not an error; it simply means no constituents were requested.
    tides_src = String(get_val("tides", "tides_source", "tpxo9"))
    raw_cons = get_val("tides", "tidal_constituents",
                       get_val("tides", "constituents", Any[:M2, :S2]))
    # Normalised to upper case because `get_tidal_frequency` dispatches on `:M2`/`:S2`
    # case-sensitively, while the atlas file lookup is case-insensitive. Normalising here
    # means a TOML writing "m2" and one writing "M2" behave identically.
    tidal_cons = Symbol[Symbol(uppercase(String(c))) for c in raw_cons]

    enable_tides = Bool(get_val("tides", "enable_tides", true))
    tides_source = tides_src
    tidal_constituents = tidal_cons
    tidal_u = Float64(get_val("tides", "tidal_u_amp", 0.25))
    tidal_v = Float64(get_val("tides", "tidal_v_amp", 0.12))
    s2_u = Float64(get_val("tides", "s2_u_amp", 0.11))
    s2_v = Float64(get_val("tides", "s2_v_amp", 0.05))

    sim_hours = Float64(get_val("hydrodynamics", "sim_duration_hours", 12.0))
    sim_dt    = Float64(get_val("hydrodynamics", "sim_dt_seconds", 120.0))
    # Floor on the adaptive time step, forwarded to the simulation as `min_Δt`. The surface cell
    # sets the admissible step (Δt ≈ target_cfl × Δz_min / w), so a floor above that value stops
    # the wizard stabilising the surface layer.
    min_dt_seconds = Float64(get_val("hydrodynamics", "min_dt_seconds", 5.0))
    adapt_cfl = Bool(get_val("hydrodynamics", "adaptive_cfl", true))
    tgt_cfl   = Float64(get_val("hydrodynamics", "target_cfl", 0.2))
    heat_flux = Float64(get_val("hydrodynamics", "surface_heat_flux", 50.0))
    # `bulk_heat_flux` selects WHICH heat flux is applied: true computes it from the ingested
    # atmospheric surface state, false applies the constant `surface_heat_flux` above. It was
    # parsed into `HydrodynamicConfig` and documented in the TOML but never carried onto
    # `HydrodynamicOptions`, so nothing downstream could read it and the bulk flux was applied
    # unconditionally.
    #
    # It is read from `[atmosphere]`, which is where the TOML actually carries it (next to
    # `atmospheric_source`, `wind_source` and the rest of the atmospheric configuration). The
    # `[hydrodynamics]` section is accepted as a fallback so the key is not silently ignored
    # if it is written there instead.
    bulk_heat_flux = if haskey(config_dict, "atmosphere") &&
                        haskey(config_dict["atmosphere"], "bulk_heat_flux")
        Bool(get_val("atmosphere", "bulk_heat_flux", true))
    else
        Bool(get_val("hydrodynamics", "bulk_heat_flux", true))
    end
    penetrative_shortwave = if haskey(config_dict, "atmosphere") &&
                               haskey(config_dict["atmosphere"], "penetrative_shortwave")
        Bool(get_val("atmosphere", "penetrative_shortwave", false))
    else
        Bool(get_val("hydrodynamics", "penetrative_shortwave", false))
    end
    enable_sea_ice = if haskey(config_dict, "atmosphere") &&
                        haskey(config_dict["atmosphere"], "enable_sea_ice")
        Bool(get_val("atmosphere", "enable_sea_ice", false))
    else
        Bool(get_val("hydrodynamics", "enable_sea_ice", false))
    end
    tidal_placement = _validated_choice(
        "tides", "tidal_placement",
        Symbol(lowercase(strip(String(get_val("tides", "tidal_placement", "boundary"))))),
        _VALID_TIDAL_PLACEMENTS
    )
    sst_damping = if haskey(config_dict, "atmosphere") &&
                     haskey(config_dict["atmosphere"], "sst_damping_coefficient")
        Float64(get_val("atmosphere", "sst_damping_coefficient", 0.0))
    else
        Float64(get_val("hydrodynamics", "sst_damping_coefficient", 0.0))
    end
    sss_restoring = if haskey(config_dict, "atmosphere") &&
                       haskey(config_dict["atmosphere"], "sss_restoring_timescale")
        Float64(get_val("atmosphere", "sss_restoring_timescale", 0.0))
    else
        Float64(get_val("hydrodynamics", "sss_restoring_timescale", 0.0))
    end
    sst_target_val = Float64(get_val("hydrodynamics", "sst_target", 12.0))
    spinup_hours_val = Float64(get_val("hydrodynamics", "spinup_hours", 720.0))
    div_vel_lim = Float64(get_val("hydrodynamics", "divergence_velocity_limit", 20.0))
    # Cap on how many hydrodynamic snapshots are held in memory when building the 4D flow
    # interpolator for particle tracking. A production run stores thousands of snapshots and
    # materialising all of them for u, v, w and T is hundreds of gigabytes; the snapshots are
    # evenly subsampled down to this count. `0` means "no cap" (load every snapshot).
    max_flow_snapshots = Int(get_val("hydrodynamics", "max_flow_snapshots", 400))
    # Soft horizontal-speed warning limit passed to the stability watchdog. It is a
    # warning threshold, not a clamp: the watchdog reports a peak above it, while the
    # hard ceiling is `divergence_velocity_limit`. A non-positive value means "no
    # explicit limit", which keeps the watchdog's own 5 m/s default.
    _mcs = Float64(get_val("hydrodynamics", "max_current_speed", 3.0))
    isnan(_mcs) && error(
        "[hydrodynamics] max_current_speed must be a speed in m/s; got NaN.")
    max_current_speed = _mcs > 0 ? _mcs : nothing

    n_parts   = Int(get_val("biology", "n_particles", 100))
    track_days = Float64(get_val("biology", "track_duration_days", 5.0))
    track_dt  = Float64(get_val("biology", "track_dt_seconds", 300.0))
    min_depth = Float64(get_val("biology", "min_seabed_depth", 100.0))
    diff_h    = Float64(get_val("biology", "diffusivity_h", 10.0))
    diff_v    = Float64(get_val("biology", "diffusivity_v", 1e-4))

    rel_mode_str = String(get_val("biology", "release_depth_mode", "bottom"))
    rel_mode = Symbol(lowercase(rel_mode_str))
    raw_offset = get_val("biology", "bottom_release_offset", [0.5, 3.0])
    b_offset = if raw_offset isa Vector && length(raw_offset) >= 2
        (Float64(raw_offset[1]), Float64(raw_offset[2]))
    elseif raw_offset isa Tuple && length(raw_offset) >= 2
        (Float64(raw_offset[1]), Float64(raw_offset[2]))
    else
        (0.5, 3.0)
    end
    init_ascent = Bool(get_val("biology", "enable_initial_ascent", true))
    asc_spd     = Float64(get_val("biology", "ascent_speed", 0.010))
    asc_target  = Float64(get_val("biology", "ascent_target_depth", -10.0))

    enable_dvm = Bool(get_val("dvm", "enable_dvm", true))
    enable_molting = Bool(get_val("molting_and_settlement", "enable_molting", true))

    # Stochastic biology parameters
    settlement_stochastic = Bool(get_val("biology", "settlement_stochastic", true))
    cv_molt = Float64(get_val("biology", "cv_molt", 0.25))
    cv_mortality = Float64(get_val("biology", "cv_mortality", 0.25))
    cv_settlement = Float64(get_val("biology", "cv_settlement", 0.25))

     use_gpu      = Bool(get_val("runtype", "use_gpu", get_val("hardware", "use_gpu", false)))
     fallback_cpu = Bool(get_val("runtype", "fallback_to_cpu", get_val("hardware", "fallback_to_cpu", false)))
    anim_hydro   = Bool(get_val("visualization", "animate_hydro", false))
    anim_var     = Symbol(lowercase(String(get_val("visualization", "anim_variable", "dashboard"))))
    anim_fps     = Int(get_val("visualization", "anim_fps", 10))
    anim_fmt     = String(get_val("visualization", "anim_format", "mp4"))
    raw_anim_depth = get_val("visualization", "anim_depth", -2.5)
    anim_depth   = if raw_anim_depth isa Symbol
        raw_anim_depth
    elseif raw_anim_depth isa AbstractString
        s_depth = Symbol(lowercase(strip(raw_anim_depth)))
        s_depth in (:bottom, :surface) ? s_depth : parse(Float64, strip(raw_anim_depth))
    else
        Float64(raw_anim_depth)
    end
     anim_out_path = String(get_val("visualization", "anim_output_path", ""))

     # Where this run writes. `output_dir` is the canonical key; `output_path` is a legacy
     # alias accepted only when `output_dir` is absent. Reading `output_path` first meant a
     # stale file-style `output_path` silently outranked the `output_dir` beside it.
     _storage_output_dir = strip(String(get_val("storage", "output_dir", "")))
     _storage_output_path = strip(String(get_val("storage", "output_path", "")))
     if !isempty(_storage_output_dir) && !isempty(_storage_output_path) &&
        normpath(_storage_output_dir) != normpath(_storage_output_path)
         error(
             "[storage] sets output_dir = \"$(_storage_output_dir)\" and the legacy alias " *
             "output_path = \"$(_storage_output_path)\", which disagree. output_dir is " *
             "canonical: keep it, and delete output_path (or set both to the same path)."
         )
     end
     _storage_output = isempty(_storage_output_dir) ? _storage_output_path :
                       _storage_output_dir
     # Where a run writes when the configuration names no directory of its own: the
     # lakehouse, under this configuration's own name. NOT a package-relative
     # `outputs/default`, which put the run in the package root -- outside the lakehouse,
     # where nothing collects it and no later run finds it. `lakehouse_dir` is the shared
     # resolver, so the environment override, the local preference and the user
     # configuration apply here as they do everywhere else.
     _config_stem = isempty(strip(config_name)) ? "default" : strip(String(config_name))
     _lakehouse_output = Tethys.lakehouse_dir("TethysFlow", _config_stem)
     
     # `storage.output_dir` is this run's output directory under the lakehouse, containing the
     # Zarr store, per-run `inputs/` cache, provenance, and resolved config. Each configuration
     # maintains its own `inputs/` directory so runs with different domains do not reuse
     # incompatible bathymetry or forcing caches.
     #
     # The path is resolved against THIS PACKAGE'S ROOT, not the current working directory:
     # a run started from anywhere then lands in the same place. The resolver also accepts
     # the lakehouse either inside the project (`lakehouse/...`) or beside it
     # (`../lakehouse/...`), so a config written for one layout still resolves in the other.
     output_dir = isempty(_storage_output) ? _lakehouse_output :
                  Tethys.project_lakehouse_path(_storage_output, _PROJECT_ROOT)
     input_dir  = joinpath(output_dir, "inputs")
     seed       = Int(get_val("runtype", "seed", get_val("paths", "seed", 42)))

     hydro_file = String(get_val("hydrodynamics", "hydro_model_file", ""))
     hydro_only = Bool(get_val("hydrodynamics", "hydro_only", false))
     track_only = Bool(get_val("hydrodynamics", "track_only", false))
    reuse_hydro = Bool(get_val("hydrodynamics", "reuse_hydro", false))
    cp_keep = Int(get_val("storage", "checkpoint_keep",
                          get_val("hydrodynamics", "checkpoint_keep", 3)))

    enable_cp = Bool(get_val("storage", "enable_checkpoint",
                             get_val("hydrodynamics", "enable_checkpoint", true)))
    cp_pfx_raw = String(get_val("storage", "checkpoint_prefix",
                                get_val("hydrodynamics", "checkpoint_prefix", "")))
    cp_sched  = Float64(get_val("storage", "checkpoint_schedule_seconds",
                                get_val("hydrodynamics", "checkpoint_schedule_seconds", 0.0)))
    # Field-output cadence, distinct from the checkpoint cadence. Read from [storage] rather
    # than hardcoded downstream, so the two can legitimately differ.
    out_sched = Float64(get_val("storage", "output_schedule_seconds", 21600.0))
    # Progress-reporting cadence, in simulated seconds. Time-based rather than
    # iteration-based: the adaptive time step ramps by more than two orders of
    # magnitude over a run, so a fixed iteration count would report every couple of
    # minutes at first and every few hours once the step has grown.
    prog_sched = Float64(get_val("storage", "progress_schedule_seconds", 1800.0))
    # Stored as a positive depth in metres. The writer compares it with abs(z), so a
    # negative value describes the same band as its magnitude and the sign is normalised
    # here. Zero is not a depth: it would keep no level at all, so it is rejected rather
    # than silently disabling the cap (Inf is the documented "keep everything").
    max_save_raw = Float64(get_val("storage", "max_save_depth", Inf))
    isnan(max_save_raw) && error(
        "[storage] max_save_depth must be a depth in metres or Inf; got NaN.")
    max_save_d = abs(max_save_raw)
    max_save_d == 0.0 && error(
        "[storage] max_save_depth must be a positive depth in metres; got $(max_save_raw). " *
        "Use Inf (or omit the key) to keep every level.")
    comp_codec = String(get_val("storage", "compression_codec",
                                get_val("storage", "compressor", "zstd")))
    comp_level = Int(get_val("storage", "compression_level",
                             get_val("storage", "clevel", 7)))
    comp_shuffle = Int(get_val("storage", "compression_shuffle",
                               get_val("storage", "shuffle", 1)))
     cp_dir    = String(get_val("storage", "checkpoint_dir",
                                get_val("runtype", "checkpoint_dir",
                                        get_val("paths", "checkpoint_dir", ""))))
    cp_clean  = Bool(get_val("storage", "checkpoint_cleanup", false))
    auto_res  = Bool(get_val("hydrodynamics", "auto_restart", true))
    v_mode_str = String(get_val("grid", "vertical_stretching_mode", "oceananigans"))
    # Two-segment shelf grid parameters. `vertical_stretching_mode = "two_segment"` splits `nz`
    # into a surface-refined upper segment above `vertical_break_depth` and a coarse lower segment,
    # which is the only way to resolve the 10-400 m active layer while still reaching the deep basin.
    # `nz_above = 0` means "derive it as 60% of nz".
    nz_above_cfg = Int(get_val("grid", "nz_above", 0))
    vertical_break_depth = abs(Float64(get_val("grid", "vertical_break_depth", 400.0)))
    v_mode = _validated_choice(
        "grid", "vertical_stretching_mode",
        Symbol(lowercase(strip(v_mode_str))),
        _VALID_VERTICAL_STRETCHING
    )
    v_file = strip(String(get_val("grid", "vertical_grid_file", "")))

    # `vertical_grid_file` is the operator's own file: a relative path is resolved against the
    # working directory they ran from, not against a previous run's inputs. If they name a
    # file, it has to exist -- silently falling back to a generated grid would run the whole
    # simulation on a vertical grid nobody chose. The file is then copied into this run's
    # containerised input directory so the run is self-contained and reproducible.
    #
    # `[grid] depths` is the discretised vertical axis written inline in the config, as
    # positive-downward face depths starting at the surface: depths = [0, 10, 20, ...].
    # It is the alternative to naming a CSV, and the two are mutually exclusive so a config
    # can never silently prefer one over the other.
    raw_depths = get_val("grid", "depths", Any[])
    v_depths = Float64[Float64(d) for d in raw_depths]
    if !isempty(v_depths)
        isempty(v_file) || error(
            "[grid] sets both vertical_grid_file and depths. Use one: an explicit depth list " *
            "is easier to review in the config than a side-car CSV.")
        abs(first(v_depths)) <= 1e-6 || error(
            "[grid] depths must start at 0.0 (the surface); got $(first(v_depths)).")
        all(diff(v_depths) .> 0) || error(
            "[grid] depths must increase monotonically (positive downward): $(v_depths).")
        length(v_depths) == nz + 1 || error(
            "[grid] depths has $(length(v_depths)) entries, but nz = $nz requires " *
            "$(nz + 1) faces.")
        # The depths define the column, so they define the domain's vertical extent: the
        # first face is the surface and the last is the floor. `[domain] z_min` and
        # `z_max` are not a second statement of the same thing -- when the depths are
        # given they are redundant, and a second number kept in step with them by hand is
        # one more thing to drift -- and it was the one that drifted. The depths win.
        _z_floor = -last(v_depths)
        _z_surface = first(v_depths)
        if abs(last(v_depths) - abs(z_min)) > 1.0 || abs(_z_surface - z_max) > 1e-6
            println("[domain] z_min ($(z_min) m) and z_max ($(z_max) m) are ignored: " *
                    "[grid] depths run from $(_z_surface) m to $(last(v_depths)) m, and " *
                    "that is the column.")
        end
        z_min = _z_floor
        z_max = _z_surface
    end
    if !isempty(v_file)
        src = abspath(v_file)
        isfile(src) || error(
            "[grid] vertical_grid_file names '$v_file', which does not exist (resolved to " *
            "$src). Supply the file, or remove the key to derive the grid from the depth " *
            "range and nz instead."
        )
        mkpath(input_dir)
        dst = joinpath(input_dir, basename(v_file))
        normpath(abspath(src)) != normpath(abspath(dst)) && cp(src, dst, force = true)
        v_file = dst
    end
    # Atmospheric forcing source provider. Check `[atmosphere] source`, with fallback to
    # `[atmosphere] forcing` and `[data] wind_source`. Map aliases so "open_meteo" maps to :era5.
    atmo_src_str = if haskey(config_dict, "atmosphere") && haskey(config_dict["atmosphere"], "source")
        String(config_dict["atmosphere"]["source"])
    elseif haskey(config_dict, "atmosphere") && haskey(config_dict["atmosphere"], "forcing")
        String(config_dict["atmosphere"]["forcing"])
    elseif haskey(config_dict, "data") && haskey(config_dict["data"], "wind_source")
        String(config_dict["data"]["wind_source"])
    else
        "era5_climatology"
    end
    atmo_src_clean = replace(lowercase(strip(atmo_src_str)), "-" => "_")
    atmo_src = if atmo_src_clean in ("open_meteo", "openmeteo", "era5", "open", "cds", "copernicus")
        :era5
    elseif atmo_src_clean in ("era5_climatology", "climatology")
        :era5_climatology
    elseif atmo_src_clean in ("mhw",)
        :mhw
    elseif atmo_src_clean in ("synthetic", "none", "off", "false")
        :synthetic
    else
        error(
            "[atmosphere] source = \"$(atmo_src_str)\" is not a recognized choice. " *
            "Accepted spellings: \"open_meteo\", \"era5\", \"cds\", \"copernicus\", " *
            "\"era5_climatology\", \"mhw\", \"synthetic\" (also \"none\"/\"off\")."
        )
    end
    obc_src_val = get_val("boundaries", "ocean_boundary_source", nothing)
    if isnothing(obc_src_val)
        obc_src_val = get_val("boundaries", "parent_ocean", "glorys12v1")
    end
    obc_src = Symbol(lowercase(String(obc_src_val)))
    obc_tp = Symbol(lowercase(String(get_val("boundaries", "obc_type", "flather_chapman"))))

    # Initial 3-D hydrography (T, S). Read from `[data]`, independent of the
    # bathymetry/wind `bathy_source` and the lateral `ocean_boundary_source`, because the
    # initial water column is a separate choice from the forcing and the boundaries.
    hydro_src = _validated_choice(
        "data", "hydrography_source",
        Symbol(lowercase(strip(String(get_val("data", "hydrography_source", "synthetic"))))),
        _VALID_HYDROGRAPHY_SOURCES
    )
    hydro_month = Int(get_val("data", "hydrography_month", 0))

    # Lateral boundary relaxation (Price & Aumont 2011) parameters
    boundary_method = Symbol(lowercase(String(get_val("boundaries", "method", "relaxation"))))
    # The lateral sponge's width IS the domain's margin. The band the model relaxes
    # toward the prescribed ocean lives in the margin beyond the study area, so the two
    # are one quantity -- and the configs had it twice in two units: the Scotian Shelf
    # said 50 km in one place and 0.45° (about 50 km) in the other, while the default
    # config's two disagreed, 20 km against 0.25°, which is about 28 km.
    #
    # The stored width is in METRES, on every grid. `sponge_layer_width` was documented
    # in degrees, was metres on a planar grid and degrees on a geographic one, and the
    # model then guessed the unit from the magnitude. A width is a length, so it is kept
    # as one: `[domain] buffer_km` is converted exactly (km * 1000), and an explicit
    # `[boundaries] sponge_layer_width` is read as metres.
    _sponge_explicit = haskey(config_dict, "boundaries") &&
                       haskey(config_dict["boundaries"], "sponge_layer_width")
    _margin_stated = haskey(config_dict, "domain") && haskey(config_dict["domain"], "buffer_km")
    sponge_width_val = if _sponge_explicit
        w = Float64(config_dict["boundaries"]["sponge_layer_width"])
        w > 0.0 || error(
            "[boundaries] sponge_layer_width must be a positive width in metres; got $(w).")
        # No current configuration sets this key; a value below 10 m is smaller than a
        # grid cell and is almost certainly degrees written under the old convention.
        w >= 10.0 || error(
            "[boundaries] sponge_layer_width is in METRES; got $(w), which is narrower " *
            "than any model grid cell. A band written in degrees (for example 0.35) must " *
            "be converted: 0.35° is about 35000 m.")
        w
    elseif _margin_stated
        buffer_km * 1000.0
    else
        35_000.0
    end
    sponge_tau_val   = Float64(get_val("boundaries", "sponge_timescale_seconds",
                               get_val("boundaries", "sponge_timescale", 3600.0)))
    u_inflow_val     = Float64(get_val("boundaries", "u_inflow", -0.15))
    v_inflow_val     = Float64(get_val("boundaries", "v_inflow", 0.05))
    act_b_raw        = get_val("boundaries", "active_boundaries", ["east"])
    act_b_tuple      = if act_b_raw isa AbstractVector
        Tuple(Symbol(lowercase(string(b))) for b in act_b_raw)
    elseif act_b_raw isa Tuple
        Tuple(Symbol(lowercase(string(b))) for b in act_b_raw)
    elseif act_b_raw isa Symbol || act_b_raw isa AbstractString
        (Symbol(lowercase(string(act_b_raw))),)
    else
        (:east,)
    end

    # Maximum allowable time step ceiling
    max_dt_val = Float64(get_val("hydrodynamics", "max_dt_seconds", 300.0))
    turb_closure = _validated_choice(
        "hydrodynamics", "turbulence_closure",
        Symbol(lowercase(strip(String(
            get_val("hydrodynamics", "turbulence_closure", "smagorinsky"))))),
        _VALID_TURBULENCE_CLOSURES
    )

    # Voronoi tessellation parameters
    enable_voronoi = Bool(get_val("tessellation", "enable_voronoi", false))
    voronoi_n_units = Int(get_val("tessellation", "n_units", 5000))
    voronoi_p_core = Float64(get_val("tessellation", "prob_core", 0.8))
    voronoi_p_shallow = Float64(get_val("tessellation", "prob_shallow", 0.1))
    voronoi_p_deep = Float64(get_val("tessellation", "prob_deep", 0.1))
    voronoi_min_core = Float64(get_val("tessellation", "min_res_core_km", 1.5))
    voronoi_min_shallow = Float64(get_val("tessellation", "min_res_shallow_km", 5.0))
    voronoi_min_deep = Float64(get_val("tessellation", "min_res_deep_km", 10.0))
    # Depth band edges, as positive depths below the surface (the TOML convention). The
    # tessellator works in signed z (negative downwards), so the sign is applied when the
    # bands are passed to it; see the `generate_depth_stratified_voronoi_units` call.
    voronoi_core_min     = Float64(get_val("tessellation", "core_depth_min", 50.0))
    voronoi_core_max     = Float64(get_val("tessellation", "core_depth_max", 350.0))
    voronoi_shallow_min  = Float64(get_val("tessellation", "shallow_depth_min", 0.0))
    voronoi_shallow_max  = Float64(get_val("tessellation", "shallow_depth_max", 50.0))
    voronoi_deep_min     = Float64(get_val("tessellation", "deep_depth_min", 350.0))
    voronoi_deep_max     = Float64(get_val("tessellation", "deep_depth_max", 6000.0))
    voronoi_slope_wt     = Bool(get_val("tessellation", "slope_weighting", true))
    voronoi_slope_fac    = Float64(get_val("tessellation", "slope_factor", 15.0))

    # Construct HydrodynamicOptions with overrides applied
    cfg_src = isempty(strip(config_name)) ? find_default_config_path() : String(config_name)
    return HydrodynamicOptions(;
        config_file = cfg_src,
        domain_lon = (lon_min, lon_max),
        domain_lat = (lat_min, lat_max),
        domain_z = (z_min, z_max),
        grid_size = (nx, ny, nz),
        bathy_source = bathy_source,
    coastline_source = coastline_source,
    wind_source = wind_source,
    wind_time_iso = wind_time_iso,
        inshore_depth = inshore_depth,
        shelf_slope = shelf_slope,
        enable_tides = enable_tides,
    tides_source = tides_source,
    tidal_constituents = tidal_constituents,
        tidal_u_amp = tidal_u,
        tidal_v_amp = tidal_v,
        s2_u_amp = s2_u,
        s2_v_amp = s2_v,
        sim_dt = sim_dt,
        sim_duration = sim_hours * 3600.0,
        min_dt_seconds = min_dt_seconds,
        adaptive_cfl = adapt_cfl,
        target_cfl = tgt_cfl,
        surface_heat_flux = heat_flux,
        bulk_heat_flux = Bool(bulk_heat_flux),
        penetrative_shortwave = Bool(penetrative_shortwave),
        enable_sea_ice = Bool(enable_sea_ice),
        tidal_placement = tidal_placement,
        sst_damping_coefficient = sst_damping,
        sss_restoring_timescale = sss_restoring,
        sst_target = sst_target_val,
        spinup_hours = spinup_hours_val,
        divergence_velocity_limit = div_vel_lim,
        max_flow_snapshots = max_flow_snapshots,
        max_current_speed = max_current_speed,
        n_particles = n_parts,
        track_duration = track_days * 86400.0,
        track_dt = track_dt,
        diffusivity_h = diff_h,
        diffusivity_v = diff_v,
        enable_dvm = enable_dvm,
        enable_molting = enable_molting,
        min_seabed_depth = min_depth,
        buffer_km = buffer_km,
        release_depth_mode = rel_mode,
        bottom_release_offset = b_offset,
        enable_initial_ascent = init_ascent,
        ascent_speed = asc_spd,
        ascent_target_depth = asc_target,
        use_gpu = use_gpu,
        fallback_to_cpu = fallback_cpu,
        output_path = output_dir,
        output_dir = output_dir,
        input_dir = input_dir,
        seed = seed,
        hydro_model_file = hydro_file,
        hydro_only = hydro_only,
        track_only = track_only,
        reuse_hydro = reuse_hydro,
        enable_checkpoint = enable_cp,
        checkpoint_prefix = cp_pfx_raw,
        checkpoint_schedule = cp_sched,
        output_schedule_seconds = out_sched,
        progress_schedule_seconds = prog_sched,
        max_save_depth = max_save_d,
        compression_codec = comp_codec,
        compression_level = comp_level,
        compression_shuffle = comp_shuffle,
        checkpoint_dir = cp_dir,
        checkpoint_cleanup = cp_clean,
        checkpoint_keep = cp_keep,
        auto_restart = auto_res,
        overwrite = Bool(get_val("storage", "overwrite", false)),
        vertical_stretching_mode = v_mode,
        nz_above = nz_above_cfg,
        vertical_break_depth = vertical_break_depth,
        vertical_grid_file = v_file,
        vertical_depths = v_depths,
        atmospheric_source = atmo_src,
    ocean_boundary_source = obc_src,
    embedding_lon = embedding_domain_ranges(config_dict).lon,
    embedding_lat = embedding_domain_ranges(config_dict).lat,
    hydrography_source = hydro_src,
    hydrography_month = hydro_month,
        obc_type = obc_tp,
        enable_voronoi = enable_voronoi,
        voronoi_n_units = voronoi_n_units,
        voronoi_prob_core = voronoi_p_core,
        voronoi_prob_shallow = voronoi_p_shallow,
        voronoi_prob_deep = voronoi_p_deep,
        voronoi_min_res_core_km = voronoi_min_core,
        voronoi_min_res_shallow_km = voronoi_min_shallow,
        voronoi_min_res_deep_km = voronoi_min_deep,
        voronoi_core_depth_min = voronoi_core_min,
        voronoi_core_depth_max = voronoi_core_max,
        voronoi_shallow_depth_min = voronoi_shallow_min,
        voronoi_shallow_depth_max = voronoi_shallow_max,
        voronoi_deep_depth_min = voronoi_deep_min,
        voronoi_deep_depth_max = voronoi_deep_max,
        voronoi_slope_weighting = voronoi_slope_wt,
        voronoi_slope_factor = voronoi_slope_fac,
        animate_hydro = anim_hydro,
        anim_variable = anim_var,
        anim_fps = anim_fps,
        anim_format = anim_fmt,
        anim_depth = anim_depth,
        anim_output_path = anim_out_path,
        boundary_method = boundary_method,
        sponge_layer_width = sponge_width_val,
        sponge_timescale = sponge_tau_val,
        tidal_relaxation_timescale = Float64(get_val("tides", "tidal_relaxation_timescale",
            get_val("tides", "tidal_relaxation_timescale_seconds", 3600.0))),
        u_inflow = u_inflow_val,
        v_inflow = v_inflow_val,
        cd_drag = Float64(get_val("hydrodynamics", "cd_drag",
            get_val("bottom_boundary_layer", "cd_drag", 2.5e-3))),
        horizontal_viscosity = Float64(get_val("hydrodynamics", "horizontal_viscosity", 100.0)),
        horizontal_diffusivity = Float64(get_val("hydrodynamics", "horizontal_diffusivity", 100.0)),
        bathy_smoothing_passes = Int(get_val("bathymetry", "smoothing_passes", 4)),
        max_dt = max_dt_val,
        settlement_stochastic = settlement_stochastic,
        cv_molt = cv_molt,
        cv_mortality = cv_mortality,
        cv_settlement = cv_settlement,
        mask_bay_of_fundy = mask_bay_of_fundy,
        active_boundaries = act_b_tuple,
        projection = proj_val,
        projection_zone = proj_zone_val,
        projection_lat1 = proj_lat1_val,
        projection_lat2 = proj_lat2_val,
        rotation_deg = rotation_val,
        lon_center = lon_center_val,
        lat_center = lat_center_val,
        extent_x_km = extent_x_val,
        extent_y_km = extent_y_val,
        coriolis_latitude = Float64(get_val("hydrodynamics", "coriolis_latitude", 44.5)),
        target_wave_cfl = Float64(get_val("hydrodynamics", "target_wave_cfl", 0.20)),
        obs_bottom_temperature_file = String(get_val("observations", "bottom_temperature_file", "")),
        obs_profile_file = String(get_val("observations", "profile_file", "")),
        obs_mooring_file = String(get_val("observations", "mooring_file", "")),
        obs_assimilation_method = Symbol(lowercase(strip(String(
            get_val("observations", "assimilation_method", "none"))))),
        obs_nudging_tau = Float64(get_val("observations", "nudging_tau_seconds", 3600.0)),
        obs_qc_vmin = Float64(get_val("observations", "qc_vmin", -5.0)),
        obs_qc_vmax = Float64(get_val("observations", "qc_vmax", 40.0)),
        obs_B = Float64(get_val("observations", "B", 1.0)),
        obs_R = Float64(get_val("observations", "R", 1.0)),
        obs_source_bias_T = Dict{String, Float64}(
            String(k) => Float64(v) for (k, v) in get_val("observations", "source_bias_T", Dict{String, Any}())
        ),
        obs_source_bias_S = Dict{String, Float64}(
            String(k) => Float64(v) for (k, v) in get_val("observations", "source_bias_S", Dict{String, Any}())
        ),
        turbulence_closure = turb_closure,
        overrides...
    )
end

"""
    options_to_configuration(opts::HydrodynamicOptions) -> Dict{String, Any}

Extract a complete configuration dictionary from a `HydrodynamicOptions` instance.

The `[storage]` entry is written under the canonical `output_dir` key. The legacy
`output_path` alias is accepted on input but not written back, so a round-tripped
configuration names one output location rather than two that could disagree.
"""
function options_to_configuration(opts::HydrodynamicOptions)::Dict{String, Any}
    cfg = Dict{String, Any}(
        "domain" => Dict{String, Any}(
            "lon_min" => opts.domain_lon[1],
            "lon_max" => opts.domain_lon[2],
            "lat_min" => opts.domain_lat[1],
            "lat_max" => opts.domain_lat[2],
            "z_min" => opts.domain_z[1],
            "z_max" => opts.domain_z[2],
            "buffer_km" => opts.buffer_km,
            "crs" => opts.projection,
            "projection_zone" => opts.projection_zone,
            "projection_lat1" => opts.projection_lat1,
            "projection_lat2" => opts.projection_lat2,
            "rotation_deg" => opts.rotation_deg,
            "lon_center" => opts.lon_center,
            "lat_center" => opts.lat_center,
            "extent_along_shelf_km" => opts.extent_x_km,
            "extent_cross_shelf_km" => opts.extent_y_km
        ),
        "grid" => Dict{String, Any}(
            "nx" => opts.grid_size[1],
            "ny" => opts.grid_size[2],
            "nz" => opts.grid_size[3],
            "vertical_stretching_mode" => string(opts.vertical_stretching_mode),
            "nz_above" => opts.nz_above,
            "vertical_break_depth" => opts.vertical_break_depth,
            "vertical_grid_file" => opts.vertical_grid_file,
            "depths" => opts.vertical_depths
        ),
        "atmosphere" => Dict{String, Any}(
            "source" => string(opts.atmospheric_source),
            "bulk_heat_flux" => opts.bulk_heat_flux,
            "penetrative_shortwave" => opts.penetrative_shortwave,
            "enable_sea_ice" => opts.enable_sea_ice,
            "sst_damping_coefficient" => opts.sst_damping_coefficient,
            "sss_restoring_timescale" => opts.sss_restoring_timescale
        ),
        "boundaries" => Dict{String, Any}(
            "ocean_boundary_source" => string(opts.ocean_boundary_source),
            "obc_type" => string(opts.obc_type),
            "method" => string(opts.boundary_method),
            "sponge_layer_width" => opts.sponge_layer_width,
            "sponge_timescale_seconds" => opts.sponge_timescale,
            "active_boundaries" => String.(collect(opts.active_boundaries)),
            "embedding_lon_min" => opts.embedding_lon[1],
            "embedding_lon_max" => opts.embedding_lon[2],
            "embedding_lat_min" => opts.embedding_lat[1],
            "embedding_lat_max" => opts.embedding_lat[2],
            "u_inflow" => opts.u_inflow,
            "v_inflow" => opts.v_inflow
        ),
        "data" => Dict{String, Any}(
            "bathy_source" => opts.bathy_source,
            "coastline_source" => opts.coastline_source,
            "wind_source" => opts.wind_source,
            "wind_time_iso" => opts.wind_time_iso,
            "hydrography_source" => string(opts.hydrography_source),
            "hydrography_month" => opts.hydrography_month
        ),
        "bathymetry" => Dict{String, Any}(
            "inshore_depth" => opts.inshore_depth,
            "shelf_slope" => opts.shelf_slope,
            "mask_bay_of_fundy" => opts.mask_bay_of_fundy,
            "smoothing_passes" => opts.bathy_smoothing_passes
        ),
        "tides" => Dict{String, Any}(
            "enable_tides" => opts.enable_tides,
            "tides_source" => opts.tides_source,
            "tidal_placement" => string(opts.tidal_placement),
            "tidal_relaxation_timescale" => opts.tidal_relaxation_timescale,
            "tidal_constituents" => String.(opts.tidal_constituents),
            "tidal_u_amp" => opts.tidal_u_amp,
            "tidal_v_amp" => opts.tidal_v_amp,
            "s2_u_amp" => opts.s2_u_amp,
            "s2_v_amp" => opts.s2_v_amp
        ),
        "hydrodynamics" => Dict{String, Any}(
            "sim_duration_hours" => opts.sim_duration / 3600.0,
            "sim_dt_seconds" => opts.sim_dt,
            "adaptive_cfl" => opts.adaptive_cfl,
            "target_cfl" => opts.target_cfl,
            "target_wave_cfl" => opts.target_wave_cfl,
            "max_dt_seconds" => opts.max_dt,
            "min_dt_seconds" => opts.min_dt_seconds,
            "coriolis_latitude" => opts.coriolis_latitude,
            "divergence_velocity_limit" => opts.divergence_velocity_limit,
            "surface_heat_flux" => opts.surface_heat_flux,
            "sst_target" => opts.sst_target,
            "cd_drag" => opts.cd_drag,
            "horizontal_viscosity" => opts.horizontal_viscosity,
            "horizontal_diffusivity" => opts.horizontal_diffusivity,
            "max_flow_snapshots" => something(opts.max_flow_snapshots, 0),
            "max_current_speed" => something(opts.max_current_speed, 0.0),
            "hydro_model_file" => opts.hydro_model_file,
            "hydro_only" => opts.hydro_only,
            "track_only" => opts.track_only,
            "reuse_hydro" => opts.reuse_hydro,
            "turbulence_closure" => string(opts.turbulence_closure),
            # `spinup_hours` is read from the configuration and must survive the
            # round-trip: a run writes this dictionary to `resolved_config.toml`, and a
            # resume that reads it back would otherwise silently revert to the default.
            "spinup_hours" => opts.spinup_hours,
            "auto_restart" => opts.auto_restart
        ),
        "observations" => Dict{String, Any}(
            "bottom_temperature_file" => opts.obs_bottom_temperature_file,
            "profile_file" => opts.obs_profile_file,
            "mooring_file" => opts.obs_mooring_file,
            "assimilation_method" => string(opts.obs_assimilation_method),
            "nudging_tau_seconds" => opts.obs_nudging_tau,
            "qc_vmin" => opts.obs_qc_vmin,
            "qc_vmax" => opts.obs_qc_vmax,
            "B" => opts.obs_B,
            "R" => opts.obs_R,
            "source_bias_T" => opts.obs_source_bias_T,
            "source_bias_S" => opts.obs_source_bias_S
        ),
        "storage" => Dict{String, Any}(
            "output_dir" => opts.output_dir,
            "checkpoint_keep" => opts.checkpoint_keep,
            "enable_checkpoint" => opts.enable_checkpoint,
            "checkpoint_prefix" => opts.checkpoint_prefix,
            "checkpoint_schedule_seconds" => opts.checkpoint_schedule,
            "output_schedule_seconds" => opts.output_schedule_seconds,
            "progress_schedule_seconds" => opts.progress_schedule_seconds,
            "checkpoint_dir" => opts.checkpoint_dir,
            "checkpoint_cleanup" => opts.checkpoint_cleanup,
            # Read from `[storage]`, so it must be written back there.
            "max_save_depth" => opts.max_save_depth,
            "compression_codec" => opts.compression_codec,
            "compression_level" => opts.compression_level,
            "compression_shuffle" => opts.compression_shuffle,
            "overwrite" => opts.overwrite
        ),
        "visualization" => Dict{String, Any}(
            "animate_hydro" => opts.animate_hydro,
            "anim_variable" => string(opts.anim_variable),
            "anim_fps" => opts.anim_fps,
            "anim_format" => opts.anim_format,
            "anim_depth" => opts.anim_depth isa Symbol ? string(opts.anim_depth) : opts.anim_depth,
            "anim_output_path" => opts.anim_output_path
        ),
        "runtype" => Dict{String, Any}(
            "use_gpu" => opts.use_gpu,
            "fallback_to_cpu" => opts.fallback_to_cpu,
            "seed" => opts.seed
        ),
        "biology" => Dict{String, Any}(
            "n_particles" => opts.n_particles,
            "track_duration_days" => opts.track_duration / 86400.0,
            "track_dt_seconds" => opts.track_dt,
            "min_seabed_depth" => opts.min_seabed_depth,
            "diffusivity_h" => opts.diffusivity_h,
            "diffusivity_v" => opts.diffusivity_v,
            "release_depth_mode" => string(opts.release_depth_mode),
            "bottom_release_offset" => collect(Float64, opts.bottom_release_offset),
            "enable_initial_ascent" => opts.enable_initial_ascent,
            "ascent_speed" => opts.ascent_speed,
            "ascent_target_depth" => opts.ascent_target_depth,
            "settlement_stochastic" => opts.settlement_stochastic,
            "cv_molt" => opts.cv_molt,
            "cv_mortality" => opts.cv_mortality,
            "cv_settlement" => opts.cv_settlement
        ),
        "dvm" => Dict{String, Any}(
            "enable_dvm" => opts.enable_dvm
        ),
        "molting_and_settlement" => Dict{String, Any}(
            "enable_molting" => opts.enable_molting
        ),
        "tessellation" => Dict{String, Any}(
            "enable_voronoi" => opts.enable_voronoi,
            "n_units" => opts.voronoi_n_units,
            "prob_core" => opts.voronoi_prob_core,
            "prob_shallow" => opts.voronoi_prob_shallow,
            "prob_deep" => opts.voronoi_prob_deep,
            "min_res_core_km" => opts.voronoi_min_res_core_km,
            "min_res_shallow_km" => opts.voronoi_min_res_shallow_km,
            "min_res_deep_km" => opts.voronoi_min_res_deep_km,
            "core_depth_min" => opts.voronoi_core_depth_min,
            "core_depth_max" => opts.voronoi_core_depth_max,
            "shallow_depth_min" => opts.voronoi_shallow_depth_min,
            "shallow_depth_max" => opts.voronoi_shallow_depth_max,
            "deep_depth_min" => opts.voronoi_deep_depth_min,
            "deep_depth_max" => opts.voronoi_deep_depth_max,
            "slope_weighting" => opts.voronoi_slope_weighting,
            "slope_factor" => opts.voronoi_slope_factor
        )
    )
    return cfg
end

# ─────────────────────────────────────────────────────────────────────────────
# Formally Decoupled Configuration Architecture
# ─────────────────────────────────────────────────────────────────────────────


"""
    to_hydrodynamic_config(opts::HydrodynamicOptions; kwargs...) -> HydrodynamicConfig

Extract and convert a `HydrodynamicOptions` instance into a pure `HydrodynamicConfig`.
"""
function to_hydrodynamic_config(opts::HydrodynamicOptions; kwargs...)::HydrodynamicConfig
    d = Dict{Symbol, Any}(
        :domain_lon               => opts.domain_lon,
        :domain_lat               => opts.domain_lat,
        :domain_z                 => opts.domain_z,
        :grid_size                => opts.grid_size,
        :vertical_stretching_mode => opts.vertical_stretching_mode,
        :nz_above                 => opts.nz_above,
        :vertical_break_depth     => opts.vertical_break_depth,
        :vertical_grid_file       => opts.vertical_grid_file,
        :vertical_depths          => opts.vertical_depths,
        :bathymetry_source        => Symbol(opts.bathy_source),
        :bathy_source              => opts.bathy_source,
        :coastline_source          => opts.coastline_source,
        :wind_source               => opts.wind_source,
        :wind_time_iso             => opts.wind_time_iso,
        :inshore_depth            => opts.inshore_depth,
        :shelf_slope              => opts.shelf_slope,
        :mask_bay_of_fundy        => opts.mask_bay_of_fundy,
        :atmospheric_source       => opts.atmospheric_source,
        :drag_formulation         => :garratt_1977,
        :bulk_heat_flux           => opts.bulk_heat_flux,
        :climatology              => false,
        :ocean_boundary_source    => opts.ocean_boundary_source,
        :hydrography_source       => opts.hydrography_source,
        :hydrography_month        => opts.hydrography_month,
        :obc_type                 => opts.obc_type,
        :sponge_layer_width       => opts.sponge_layer_width,
        :sponge_timescale         => opts.sponge_timescale,
        :tidal_relaxation_timescale => opts.tidal_relaxation_timescale,
        :enable_tides             => opts.enable_tides,
        :tides_source             => Symbol(opts.tides_source),
        :tidal_constituents       => opts.tidal_constituents,
        :tidal_u_amp              => opts.tidal_u_amp,
        :tidal_v_amp              => opts.tidal_v_amp,
        :cd_drag                  => opts.cd_drag,
        :bottom_drag              => 0.0001,
        :bbl_mixing_closure       => :tke,
        :sim_duration_seconds     => opts.sim_duration,
        :sim_dt_seconds           => opts.sim_dt,
        :adaptive_cfl             => opts.adaptive_cfl,
        :target_cfl               => opts.target_cfl,
        :target_wave_cfl          => opts.target_wave_cfl,
         :max_dt_seconds           => opts.max_dt,
         :min_dt_seconds           => opts.min_dt_seconds,
         :coriolis_latitude        => opts.coriolis_latitude,
         :divergence_limit         => opts.divergence_velocity_limit,
         :output_path              => opts.output_path,
         :output_schedule_seconds  => opts.output_schedule_seconds,
         :progress_schedule_seconds => opts.progress_schedule_seconds,
         :compression_codec        => opts.compression_codec,
         :compression_level        => opts.compression_level,
         :compression_shuffle      => opts.compression_shuffle,
         :enable_checkpoint        => opts.enable_checkpoint,
         :checkpoint_prefix        => opts.checkpoint_prefix,
         :checkpoint_schedule      => opts.checkpoint_schedule,
         :checkpoint_dir           => opts.checkpoint_dir,
         :checkpoint_cleanup       => opts.checkpoint_cleanup,
         :auto_restart             => opts.auto_restart,
         :use_gpu                  => opts.use_gpu,
         :fallback_to_cpu          => opts.fallback_to_cpu,
         :projection               => opts.projection,
         :projection_zone          => opts.projection_zone,
         :projection_lat1          => opts.projection_lat1,
         :projection_lat2          => opts.projection_lat2,
         :rotation_deg             => opts.rotation_deg,
         :lon_center               => opts.lon_center,
         :lat_center               => opts.lat_center,
         :extent_x_km              => opts.extent_x_km,
         :extent_y_km              => opts.extent_y_km,
         :turbulence_closure       => opts.turbulence_closure,
         :horizontal_viscosity     => opts.horizontal_viscosity,
         :horizontal_diffusivity   => opts.horizontal_diffusivity,
         :bathy_smoothing_passes   => opts.bathy_smoothing_passes,
         :surface_heat_flux        => opts.surface_heat_flux,
         :sst_damping_coefficient  => opts.sst_damping_coefficient,
         :sss_restoring_timescale  => opts.sss_restoring_timescale,
         :sst_target               => opts.sst_target,
         :boundary_method          => opts.boundary_method,
         :active_boundaries        => opts.active_boundaries,
         :s2_u_amp                 => opts.s2_u_amp,
         :s2_v_amp                 => opts.s2_v_amp,
         :tidal_placement          => opts.tidal_placement
    )
    for (k, v) in kwargs
        d[k] = v
    end

    return HydrodynamicConfig(
        d[:domain_lon], d[:domain_lat], d[:domain_z], d[:grid_size],
        Symbol(d[:vertical_stretching_mode]),
        Int(d[:nz_above]),
        abs(Float64(d[:vertical_break_depth])),
        String(d[:vertical_grid_file]),
        Float64[Float64(x) for x in d[:vertical_depths]],
        Symbol(d[:bathymetry_source]),
        String(d[:bathy_source]),
        String(d[:coastline_source]),
        String(d[:wind_source]),
        String(d[:wind_time_iso]),
        abs(Float64(d[:inshore_depth])),
        abs(Float64(d[:shelf_slope])),
        Symbol(d[:atmospheric_source]),
        Symbol(d[:drag_formulation]), Bool(d[:bulk_heat_flux]),
        Bool(d[:climatology]),
        Symbol(d[:ocean_boundary_source]), Symbol(d[:obc_type]),
        Float64(d[:sponge_layer_width]), Float64(d[:sponge_timescale]),
        Float64(d[:tidal_relaxation_timescale]),
        Bool(d[:enable_tides]), Symbol(d[:tides_source]),
        Vector{Symbol}(d[:tidal_constituents]), Float64(d[:tidal_u_amp]),
        Float64(d[:tidal_v_amp]), Float64(d[:cd_drag]),
        Float64(d[:bottom_drag]), Symbol(d[:bbl_mixing_closure]),
        Float64(d[:sim_duration_seconds]), Float64(d[:sim_dt_seconds]),
        Bool(d[:adaptive_cfl]), Float64(d[:target_cfl]),
        Float64(d[:target_wave_cfl]), Float64(d[:max_dt_seconds]),
        Float64(d[:min_dt_seconds]), Float64(d[:coriolis_latitude]),
        Float64(d[:divergence_limit]), String(d[:output_path]),
        Float64(d[:output_schedule_seconds]),
        Float64(d[:progress_schedule_seconds]),
        String(d[:compression_codec]),
        Int(d[:compression_level]),
        Int(d[:compression_shuffle]),
        Bool(d[:enable_checkpoint]), String(d[:checkpoint_prefix]),
        Float64(d[:checkpoint_schedule]), String(d[:checkpoint_dir]),
        Bool(d[:checkpoint_cleanup]), Bool(d[:auto_restart]),
        Bool(d[:use_gpu]), Bool(d[:fallback_to_cpu]),
        String(d[:projection]),
        Int(d[:projection_zone]),
        Float64(d[:projection_lat1]),
        Float64(d[:projection_lat2]),
        Float64(d[:rotation_deg]),
        Float64(d[:lon_center]),
        Float64(d[:lat_center]),
        Float64(d[:extent_x_km]),
        Float64(d[:extent_y_km]),
        Symbol(d[:turbulence_closure]),
        Float64(d[:horizontal_viscosity]),
        Float64(d[:horizontal_diffusivity]),
        Int(d[:bathy_smoothing_passes]),
        Float64(d[:surface_heat_flux]),
        Float64(d[:sst_damping_coefficient]),
        Float64(d[:sss_restoring_timescale]),
        Float64(d[:sst_target]),
        Symbol(d[:boundary_method]),
        collect(Symbol, d[:active_boundaries]),
        Float64(d[:s2_u_amp]),
        Float64(d[:s2_v_amp]),
        Symbol(d[:tidal_placement])
    )
end

