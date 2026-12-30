#!/usr/bin/env julia
# ==============================================================================
# run_scotian_shelf_hindcast.jl
#
# Sequentially run TethysFlow year-by-year (default 1996 to 2026) from a base
# TOML template (`configs/scotian_shelf_hindcast.toml`). Each calendar year Y:
#   1. Gets its own output directory `<output_root>/year=Y/`.
#   2. Uses a 31-day December (Y-1) pre-spinup (`wind_time_iso = "(Y-1)-12-01T00:00:00Z"`,
#      `spinup_hours = 744.0`) so archived snapshots begin at `Y-01-01T00:00:00Z`.
#   3. Downloads only that year's ERA5 surface winds and GLORYS12V1 boundary
#      subset via `TethysFlowRun.jl` in a fresh Julia subprocess (preventing
#      cross-year GPU memory accumulation).
#   4. Records `<year_dir>/run_complete.toml` upon clean completion so stopped
#      or rebooted multi-year runs resume automatically at the next unfinished year.
#
# Usage:
#   julia --project=. scripts/run_scotian_shelf_hindcast.jl --years=1996:2026
#   julia --project=. scripts/run_scotian_shelf_hindcast.jl --years=2020:2026 --no-viz
#   julia --project=. scripts/run_scotian_shelf_hindcast.jl --dry-run
# ==============================================================================

using Dates
using TOML

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const DEFAULT_CONFIG = joinpath(REPO_ROOT, "configs", "scotian_shelf_hindcast.toml")
const DEFAULT_GLORYS_LATEST_MONTH = Date(2026, 10, 1)

function parse_years(spec::AbstractString)::Vector{Int}
    s = strip(spec)
    if occursin(":", s)
        parts = split(s, ":")
        length(parts) == 2 || error("Invalid --years range: $(spec)")
        y1, y2 = parse(Int, parts[1]), parse(Int, parts[2])
        y1 <= y2 || error("Start year $(y1) must be <= end year $(y2).")
        return collect(y1:y2)
    elseif occursin(",", s)
        return [parse(Int, strip(p)) for p in split(s, ",") if !isempty(strip(p))]
    else
        return [parse(Int, s)]
    end
end

"""
    year_simulation_hours(yr::Int; glorys_latest_month = DEFAULT_GLORYS_LATEST_MONTH) -> Float64

Return the archived simulation duration (hours) for calendar year `yr`:
8784.0 for leap years, 8760.0 for non-leap years, or the available month span
when `yr` is the partially published latest GLORYS12V1 year.
"""
function year_simulation_hours(
    yr::Int;
    glorys_latest_month::Date = DEFAULT_GLORYS_LATEST_MONTH,
)::Float64
    t_start = DateTime(yr, 1, 1)
    if yr == Dates.year(glorys_latest_month) && Dates.month(glorys_latest_month) < 12
        next_m = glorys_latest_month + Dates.Month(1)
        t_end = DateTime(Dates.year(next_m), Dates.month(next_m), 1)
    else
        t_end = DateTime(yr + 1, 1, 1)
    end
    return Float64(Dates.value(t_end - t_start) ÷ 3_600_000)
end

function build_yearly_config(
    base_cfg::Dict{String, Any},
    yr::Int,
    year_dir::AbstractString;
    glorys_latest_month::Date = DEFAULT_GLORYS_LATEST_MONTH,
)::Dict{String, Any}
    cfg = deepcopy(base_cfg)
    data_sec = get!(cfg, "data", Dict{String, Any}())
    hydro_sec = get!(cfg, "hydrodynamics", Dict{String, Any}())
    store_sec = get!(cfg, "storage", Dict{String, Any}())

    data_sec["wind_time_iso"] = "$(yr - 1)-12-01T00:00:00Z"
    hydro_sec["spinup_hours"] = 744.0
    hydro_sec["sim_duration_hours"] = year_simulation_hours(
        yr; glorys_latest_month = glorys_latest_month
    )
    store_sec["output_dir"] = replace(String(year_dir), "\\" => "/")
    store_sec["checkpoint_prefix"] = "scotian_shelf_$(yr)_checkpoint"
    return cfg
end

function is_year_complete(year_dir::AbstractString)::Bool
    return isfile(joinpath(year_dir, "run_complete.toml")) &&
           isdir(joinpath(year_dir, "hydrodynamics.zarr"))
end

function main(args::Vector{String})
    years = collect(1996:2026)
    config_path = DEFAULT_CONFIG
    output_root = ""
    run_mode = "--all"
    force = false
    dry_run = false

    for a in args
        if startswith(a, "--years=")
            years = parse_years(split(a, "="; limit = 2)[2])
        elseif startswith(a, "--config=")
            config_path = split(a, "="; limit = 2)[2]
        elseif startswith(a, "--output-root=")
            output_root = split(a, "="; limit = 2)[2]
        elseif a == "--no-viz"
            run_mode = "--run"
        elseif a == "--all"
            run_mode = "--all"
        elseif a == "--force"
            force = true
        elseif a == "--dry-run"
            dry_run = true
        else
            error("Unknown option: $(a)")
        end
    end

    isfile(config_path) || error("Configuration file not found: $(config_path)")
    base_cfg = TOML.parsefile(config_path)
    if isempty(strip(output_root))
        output_root = String(get(
            get(base_cfg, "storage", Dict{String, Any}()),
            "output_dir",
            "../lakehouse/TethysFlow/scotian_shelf_hindcast",
        ))
    end

    println("=============================================================================")
    println(" TethysFlow Multi-Year Hindcast Runner")
    println("   Base config : $(config_path)")
    println("   Output root : $(output_root)")
    println("   Years       : $(first(years))..$(last(years)) ($(length(years)) year(s))")
    println("   Mode        : $(run_mode) (force=$(force), dry_run=$(dry_run))")
    println("=============================================================================")

    runner_script = joinpath(REPO_ROOT, "TethysFlowRun.jl")
    julia_exe = Base.julia_cmd()[1]

    for yr in years
        year_dir = joinpath(output_root, "year=$(yr)")
        cfg_yr = build_yearly_config(base_cfg, yr, year_dir)
        wind_iso = cfg_yr["data"]["wind_time_iso"]
        dur_hr = cfg_yr["hydrodynamics"]["sim_duration_hours"]

        if !force && is_year_complete(year_dir)
            println("[$(yr)] Already complete at $(year_dir); skipping (pass --force to rerun).")
            continue
        end

        if dry_run
            println("[$(yr)] DRY-RUN -> dir=$(year_dir) | wind_time_iso=$(wind_iso) | " *
                    "spinup=744.0 h | sim_duration=$(dur_hr) h | mode=$(run_mode)")
            continue
        end

        mkpath(year_dir)
        yr_cfg_path = joinpath(year_dir, "config_year_$(yr).toml")
        open(yr_cfg_path, "w") do io
            TOML.print(io, cfg_yr)
        end

        println("\n[$(yr)] Starting year $(yr) ($(wind_iso), $(dur_hr) h) -> $(year_dir)")
        t_wall0 = time()
        cmd = Cmd(
            `$(julia_exe) --project=$(REPO_ROOT) $(runner_script) --config=$(yr_cfg_path) --output-dir=$(year_dir) $(run_mode)`;
            dir = REPO_ROOT,
        )
        run(cmd)
        elapsed = round(time() - t_wall0; digits = 1)

        marker = Dict{String, Any}(
            "year" => yr,
            "wind_time_iso" => wind_iso,
            "spinup_hours" => 744.0,
            "sim_duration_hours" => dur_hr,
            "run_mode" => run_mode,
            "config_file" => yr_cfg_path,
            "elapsed_seconds" => elapsed,
            "completed_utc" => string(Dates.now(Dates.UTC)),
        )
        open(joinpath(year_dir, "run_complete.toml"), "w") do io
            TOML.print(io, marker)
        end
        println("[$(yr)] Completed in $(elapsed) s -> $(year_dir)")
    end

    println("\nMulti-year hindcast queue finished.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
