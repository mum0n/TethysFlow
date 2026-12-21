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
    _DEFAULT_EXTRA_SECTIONS

Configuration sections the runtime code reads but the shipped `configs/default.toml`
does not carry. They are merged into [`get_default_configuration`](@ref) so a default
dictionary still round-trips through `configuration_to_options` /
`options_to_configuration` with every section present. Values already in the TOML win.
"""
const _DEFAULT_EXTRA_SECTIONS = Dict{String, Any}(
    "visualization" => Dict{String, Any}(
        "animate_hydro" => false,
        "anim_variable" => "dashboard",
        "anim_fps" => 10,
        "anim_format" => "mp4",
        "anim_depth" => -2.5,
        "anim_output_path" => ""
    ),
    "biology" => Dict{String, Any}(
        "n_particles" => 100,
        "track_duration_days" => 5.0,
        "track_dt_seconds" => 300.0,
        "min_seabed_depth" => 100.0,
        "diffusivity_h" => 10.0,
        "diffusivity_v" => 1e-4,
        "release_depth_mode" => "bottom",
        "bottom_release_offset" => [0.5, 3.0],
        "enable_initial_ascent" => true,
        "ascent_speed" => 0.010,
        "ascent_target_depth" => -10.0,
        "settlement_stochastic" => true,
        "cv_molt" => 0.25,
        "cv_mortality" => 0.25,
        "cv_settlement" => 0.25
    ),
    "dvm" => Dict{String, Any}(
        "enable_dvm" => true
    ),
    "molting_and_settlement" => Dict{String, Any}(
        "enable_molting" => true
    ),
    "tessellation" => Dict{String, Any}(
        "enable_voronoi" => false,
        "n_units" => 5000,
        "prob_core" => 0.8,
        "prob_shallow" => 0.1,
        "prob_deep" => 0.1,
        "min_res_core_km" => 1.5,
        "min_res_shallow_km" => 5.0,
        "min_res_deep_km" => 10.0,
        "core_depth_min" => 50.0,
        "core_depth_max" => 350.0,
        "shallow_depth_min" => 0.0,
        "shallow_depth_max" => 50.0,
        "deep_depth_min" => 350.0,
        "deep_depth_max" => 6000.0,
        "slope_weighting" => true,
        "slope_factor" => 15.0
    )
)

"""
    get_default_configuration() -> Dict{String, Any}

Return the shipped `configs/default.toml` as a nested dictionary, with the sections
only the runtime code needs (see [`_DEFAULT_EXTRA_SECTIONS`](@ref)) filled in where the
file omits them.

The shipped TOML is the single source of the default values, so this function and the
documented configuration cannot disagree about a key's value or spelling; a second
hand-maintained copy is exactly how the two drifted apart before.
"""
function get_default_configuration()::Dict{String, Any}
    path = normpath(joinpath(@__DIR__, "..", "..", "configs", "default.toml"))
    isfile(path) || error(
        "The shipped default configuration was not found at $(path). " *
        "get_default_configuration() reads configs/default.toml so the API default and " *
        "the documented configuration cannot drift apart."
    )
    cfg = TOML.parsefile(path)
    for (section, values) in _DEFAULT_EXTRA_SECTIONS
        sec = get!(cfg, section, Dict{String, Any}())
        for (k, v) in values
            get!(sec, k, deepcopy(v))
        end
    end
    return cfg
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
