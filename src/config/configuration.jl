"""
    configuration.jl

Centralized configuration for `TethysFlow.jl`.

Contains:
- Configuration domain partitioning and section validation (`OCEAN`, `SHARED`,
  `CONFIG_SECTION_DOMAIN`, `validate_config_sections`)
- Path discovery, study domain helpers, and default configuration dictionary
- TOML file I/O (`load_configuration`, `save_configuration`)
- Includes `options.jl` (runtime options/config structs) and `conversion.jl`
  (dictionary <-> options <-> config struct conversions).
"""

using TOML

# --- Domain Partitioning & Section Validation ---

"""
    OCEAN, SHARED

Configuration domains as `Symbol`s. `OCEAN` covers physical model forcing,
boundaries, and bathymetry; `SHARED` covers infrastructure (metadata, domain,
grid, storage, runtype, hardware, paths).
"""
const OCEAN  = :ocean
const SHARED = :shared

"""
    CONFIG_SECTION_DOMAIN

Mapping from TOML section name to owning domain (`:ocean` or `:shared`).
"""
const CONFIG_SECTION_DOMAIN = Dict{String, Symbol}(
    "metadata"               => SHARED,
    "domain"                 => SHARED,
    "grid"                   => SHARED,
    "storage"                => SHARED,
    "runtype"                => SHARED,
    "hardware"               => SHARED,
    "paths"                  => SHARED,
    "data"                   => OCEAN,
    "bathymetry"             => OCEAN,
    "atmosphere"             => OCEAN,
    "boundaries"             => OCEAN,
    "tides"                  => OCEAN,
    "bottom_boundary_layer"  => OCEAN,
    "hydrodynamics"          => OCEAN,
    "observations"           => OCEAN,
    "visualization"          => OCEAN,
    "tessellation"           => OCEAN,
    "biology"                => OCEAN,
    "dvm"                    => OCEAN,
    "molting_and_settlement" => OCEAN,
)

"""
    CONFIG_SECTIONS

Sorted list of all recognized configuration section names.
"""
const CONFIG_SECTIONS = sort!(collect(keys(CONFIG_SECTION_DOMAIN)))

"""
    DOMAIN_SECTIONS

Mapping from domain symbol (`:ocean`, `:shared`) to sorted section names.
"""
const DOMAIN_SECTIONS = Dict{Symbol, Vector{String}}(
    d => sort!(collect(k for (k, v) in CONFIG_SECTION_DOMAIN if v == d))
    for d in (OCEAN, SHARED)
)

"""
    section_domain(section::AbstractString) -> Symbol

Return the domain (`:ocean` or `:shared`) owning `section`, or throw an error
listing valid sections if `section` is unrecognized.
"""
function section_domain(section::AbstractString)::Symbol
    d = get(CONFIG_SECTION_DOMAIN, section, nothing)
    d === nothing && error(
        "Unknown configuration section [$(section)]. Known sections: " *
        "$(join(CONFIG_SECTIONS, ", ")). Check the spelling; an unrecognized " *
        "section is ignored and every parameter inside it falls back to defaults."
    )
    return d
end

"""
    validate_config_sections(cfg::AbstractDict, origin::AbstractString = "") -> Nothing

Verify that every top-level section in `cfg` is in `CONFIG_SECTIONS`.
Throws an informative error naming `origin` if any section is unknown.
"""
function validate_config_sections(cfg::AbstractDict, origin::AbstractString = "")::Nothing
    for k in sort!(collect(keys(cfg)))
        k in CONFIG_SECTIONS && continue
        where = isempty(origin) ? "" : " in $(origin)"
        error(
            "Unknown configuration section [$(k)]$(where). Known sections: " *
            "$(join(CONFIG_SECTIONS, ", "))."
        )
    end
    return nothing
end

# --- Defaults, Path Discovery & Study Domain Helpers ---

const NO_CONFIG_ADVICE = """
No configuration file was found.

A configuration is required, not optional. It names the datasets to ingest, the domain and
grid, the forcing sources, and the model parameters, and those choices are what a run is.
Without one the package would have to invent all of it, and the resulting output would carry
no statement of what it actually simulated -- it would be indistinguishable from a run that
was configured deliberately.

Available configurations in this project:
  configs/default.toml       Cape Breton : small box, low resolution, 3 days,
                             keyless data (etopo2022, WOA23, open_meteo). For demos.
  configs/scotian_shelf.toml  The full snow-crab Scotian Shelf domain, nwa_bathymetry
                             and GLORYS12V1 (Copernicus Marine account required).

Run with one of:

    julia --project=. TethysFlowRun.jl --config=configs/scotian_shelf.toml

or copy one to TethysFlow.toml at the project root, which the loader picks up
automatically. For a new study, copy the closest config and edit the sections the
run depends on: [data] for datasets, [domain] and [grid] for the box and resolution,
[tides] for tidal forcing, and [atmosphere] for wind and heat flux."""

"""
    find_default_config_path() -> String

Locate `TethysFlow.toml` or `TethysFlow.config` in the workspace root, or
return `""` when none is present.
"""
function find_default_config_path()::String
    for p in ("TethysFlow.toml", "TethysFlow.config")
        isfile(p) && return p
    end
    return ""
end

"""
    study_domain_ranges(cfg) -> NamedTuple

Return `(lon = (lon_min, lon_max), lat = (lat_min, lat_max))` in degrees from
the `[domain]` section of `cfg`.
"""
function study_domain_ranges(cfg)::NamedTuple
    d = get(cfg, "domain", Dict{String, Any}())
    return (
        lon = (Float64(get(d, "lon_min", -71.0)), Float64(get(d, "lon_max", -53.0))),
        lat = (Float64(get(d, "lat_min", 40.0)), Float64(get(d, "lat_max", 48.5)))
    )
end

"""
    embedding_domain_ranges(cfg) -> NamedTuple

Return `(lon = (lon_min, lon_max), lat = (lat_min, lat_max))` in degrees from
the `[boundaries]` embedding bounds of `cfg`.
"""
function embedding_domain_ranges(cfg)::NamedTuple
    b = get(cfg, "boundaries", Dict{String, Any}())
    return (
        lon = (
            Float64(get(b, "embedding_lon_min", -71.0)),
            Float64(get(b, "embedding_lon_max", -53.0))
        ),
        lat = (
            Float64(get(b, "embedding_lat_min", 40.0)),
            Float64(get(b, "embedding_lat_max", 48.5))
        )
    )
end

"""
    resolve_config_name(config_file::AbstractString = "") -> String

Extract the stem identifier from `config_file`, falling back to `"TethysFlow"`.
"""
function resolve_config_name(config_file::AbstractString = "")::String
    cfg_path = isempty(strip(config_file)) ? find_default_config_path() : String(config_file)
    stem = splitext(basename(cfg_path))[1]
    return isempty(stem) ? "TethysFlow" : stem
end

"""
    get_default_configuration() -> Dict{String, Any}

Return a nested dictionary populated with default parameters across all
configuration sections.
"""
function get_default_configuration()::Dict{String, Any}
    return Dict{String, Any}(
        "domain" => Dict{String, Any}(
            "lon_min" => -71.0,
            "lon_max" => -53.0,
            "lat_min" => 40.0,
            "lat_max" => 48.5,
            "z_min" => -3500.0,
            "z_max" => 0.0,
            "buffer_km" => 100.0
        ),
        "grid" => Dict{String, Any}(
            "nx" => 50,
            "ny" => 50,
            "nz" => 10,
            "vertical_stretching_mode" => "oceananigans",
            "vertical_grid_file" => ""
        ),
        "data" => Dict{String, Any}(
            "bathy_source" => "etopo2022",
            "coastline_source" => "natural_earth_10m",
            "wind_source" => "open_meteo",
            "hydrography_source" => "synthetic",
            "wind_time_iso" => "2020-06-01T00:00:00Z"
        ),
        "bathymetry" => Dict{String, Any}(
            "inshore_depth" => 20.0,
            "shelf_slope" => 180.0
        ),
        "boundaries" => Dict{String, Any}(
            "method" => "relaxation",
            "ocean_boundary_source" => "glorys12v1",
            "obc_type" => "flather_chapman",
            "sponge_timescale" => 3600.0,
            "u_inflow" => -0.15,
            "v_inflow" => 0.05
        ),
        "atmosphere" => Dict{String, Any}(
            "source" => "era5",
            "bulk_heat_flux" => true
        ),
        "tides" => Dict{String, Any}(
            "enable_tides" => true,
            "constituents" => ["M2"],
            "tidal_u_amp" => 0.25,
            "tidal_v_amp" => 0.12
        ),
        "hydrodynamics" => Dict{String, Any}(
            "sim_duration_hours" => 12.0,
            "sim_dt_seconds" => 120.0,
            "adaptive_cfl" => true,
            "target_cfl" => 0.2,
            "divergence_velocity_limit" => 20.0,
            "coriolis_latitude" => 44.5,
            "surface_heat_flux" => 50.0,
            "cd_drag" => 2.5e-3,
            "max_flow_snapshots" => 400,
            "allow_analytical_fallback" => false,
            "turbulence_closure" => "smagorinsky"
        ),
        "storage" => Dict{String, Any}(
            "output_path" => joinpath("outputs", "particle_tracking.jld2"),
            "enable_checkpoint" => true,
            "checkpoint_prefix" => "checkpoint_TethysFlow",
            "checkpoint_schedule_seconds" => 21600.0,
            "checkpoint_dir" => "",
            "checkpoint_cleanup" => false,
            "checkpoint_keep" => 3
        ),
        "visualization" => Dict{String, Any}(
            "interactive_map" => true,
            "animate_hydro" => false,
            "anim_variable" => "dashboard",
            "anim_fps" => 10,
            "anim_format" => "mp4",
            "anim_depth" => -2.5,
            "anim_overlay_particles" => false,
            "anim_output_path" => ""
        ),
        "runtype" => Dict{String, Any}(
            "use_gpu" => false,
            "fallback_to_cpu" => false,
            "seed" => 42
        ),
        "observations" => Dict{String, Any}(
            "bottom_temperature_file" => "",
            "profile_file" => "",
            "assimilation_method" => "none",
            "nudging_tau_seconds" => 3600.0,
            "qc_vmin" => -5.0,
            "qc_vmax" => 40.0,
            "B" => 1.0,
            "R" => 1.0
        )
    )
end

# --- TOML File I/O ---

"""
    load_configuration(
        config_path::AbstractString = find_default_config_path()
    ) -> Dict{String, Any}

Read, parse, and validate a TOML configuration file into a nested dictionary.
Throws an error if the file is missing, unparseable, or contains unknown sections.
"""
function load_configuration(
    config_path::AbstractString = find_default_config_path()
)::Dict{String, Any}
    isempty(config_path) && error(strip(NO_CONFIG_ADVICE, '\n'))
    isfile(config_path) || error(
        "Configuration file not found: $(config_path). Pass --config=<path>."
    )
    try
        parsed = TOML.parsefile(config_path)
        validate_config_sections(parsed, config_path)
        return parsed
    catch err
        error("Failed to parse configuration file at $(config_path): $(err)")
    end
end

"""
    save_configuration(
        config_dict::AbstractDict,
        config_path::AbstractString = "TethysFlow.toml"
    ) -> String

Serialize `config_dict` to a TOML file at `config_path` and return the path.
"""
function save_configuration(
    config_dict::AbstractDict,
    config_path::AbstractString = "TethysFlow.toml"
)::String
    out_dir = dirname(abspath(config_path))
    isdir(out_dir) || mkpath(out_dir)
    open(config_path, "w") do io
        TOML.print(io, config_dict; sorted = true)
    end
    return config_path
end

include(joinpath(@__DIR__, "options.jl"))
include(joinpath(@__DIR__, "conversion.jl"))
