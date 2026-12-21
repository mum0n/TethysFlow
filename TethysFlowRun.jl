# --- TethysFlowRun.jl: Hydrodynamic CLI ---
#
# CLI entry point for environment bootstrap, flag parsing, and segment dispatch
# to `src/driver.jl`. Larval tracking, metrics, and figure segments belong to
# `TethysDrift`.
#
# Usage:
#   julia --project=. TethysFlowRun.jl --help
#   julia --project=. TethysFlowRun.jl --all
#   julia --project=. TethysFlowRun.jl --grid

# Auto-discover and activate this package's environment when run as a script.
#
# Guarded by `abspath(PROGRAM_FILE) == @__FILE__` so the bootstrap is skipped when this file
# is `include`d from a test or another script: `Pkg` cannot be imported into a package module,
# and a `Pkg.activate` at precompile time is both a side effect and an error.
#
# Wrapped in a function because the search assigns to loop-local variables, and at top level
# in a script those are soft-scoped and ambiguous -- Julia would silently treat them as new
# locals, which is exactly the bug that warning is describing.
# Auto-discover and activate this package's environment when run as a script.
#
# Two constraints shape this block:
#
#   1. `import Pkg` must be at top level -- Julia refuses it inside a function -- so the
#      whole bootstrap is at top level.
#   2. Assignments in a top-level `for`/`if` are soft-scoped and ambiguous in a script, so
#      the search runs inside a `let`, which gives them a distinct local scope and silences
#      the warning without also making them globals a later line could depend on.
#
# Guarded so the bootstrap is skipped when this file is `include`d from a test or another
# script: `Pkg` cannot be imported into a package module, and a `Pkg.activate` at precompile
# time is both a side effect and an error.
const _THIS_SCRIPT = @__FILE__

if !isempty(PROGRAM_FILE) && abspath(PROGRAM_FILE) == _THIS_SCRIPT &&
   Base.find_package("TethysFlow") === nothing
    import Pkg
    let curr = @__DIR__
        while true
            proj = joinpath(curr, "Project.toml")
            if isfile(proj) && occursin("name = \"TethysFlow\"", read(proj, String))
                Pkg.activate(curr)
                break
            end
            parent = dirname(curr)
            parent == curr && break
            curr = parent
        end
    end
end

using TethysFlow
using TethysFlow: configuration_to_options,
    options_to_configuration, save_configuration, resolve_config_name, load_configuration,
    run_segment_data, run_segment_grid, run_segment_model,
    run_segment_simulation, run_segment_viz, HydrodynamicOptions,
    output_zarr_path, run_output_dir, resolve_hydro_model_path
using Tethys
using TOML

"""
    display_help(io::IO = stdout)

The segments this package owns and the flags that select them.
"""
function display_help(io::IO = stdout)
    println(io, """
    TethysFlowRun.jl -- regional ocean modelling, from configuration to the handover.

    Usage:
      julia --project=. TethysFlowRun.jl [flags]

    Segments, run in this order (each one runs the ones before it):
      --data      Fetch the coastline, the bathymetry and the surface winds the config names.
      --grid      Build the model grid and the immersed-boundary wrapper.
      --model     Configure the hydrostatic free-surface model on that grid.
      --sim       Integrate the primitive equations and write the flow solution.

    End to end:
      --all             --data through --viz: produce the flow solution, figures, and animations.
      --segment=STAGE   Run a specific segment (data, grid, model, sim, viz, all).

    From a run that has already finished:
      --viz             Draw the ocean model's figures from the stored flow solution. It
                        reads the output store and needs nothing else, so it runs against a
                        run that finished hours ago. Larval trajectories and connectivity
                        are TethysDrift's figures, drawn by its own --viz.

    Configuration:
      --config=FILE      A path, or a name resolved against configs/.
                         Default: configs/default.toml.
      --output-dir=DIR   Where the run writes.
      --save-config[=D]  Write the fully-resolved configuration, then exit.

    Clearing what a previous run left behind:
      --overwrite, --fresh
                         Overwrite the MODEL RESULTS: the output store and the
                         checkpoints. The downloaded store -- the ingested bathymetry,
                         coastline, winds and vertical grid -- is KEPT, so the run does
                         not fetch them again. This is the answer to the deletion
                         question: the flag says yes, and it does not ask again.
      --blank-state, --blank_state
                         Wipe ALL of this run's state, the downloaded store included: the
                         next run fetches everything again.
      --help, -h         This message.

    Two configurations:
      default            Cape Breton : small box, low resolution, 3 days,
                         keyless data (etopo2022 bathymetry, WOA23, open_meteo
                         winds, synthetic edges). For demos and error testing.
      scotian_shelf      The full snow-crab Scotian Shelf domain, nwa_bathymetry
                         and GLORYS12V1 (Copernicus Marine account required).
    """)
    return nothing
end

"""
    parse_args(args::Vector{String}) -> Dict{String, Any}

Unrecognized flags raise an error so typos such as `--trak` do not invoke the default
segment.
"""
function parse_args(args::Vector{String})
    out = Dict{String, Any}(
        "segments" => String[], "config" => "", "save_config" => nothing,
        "output_dir" => "", "all" => false, "overwrite" => false, "blank_state" => false,
        "help" => false, "viz" => false)
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--data", "--grid", "--model", "--sim")
            push!(out["segments"], replace(a, "--" => ""))
            i += 1
        elseif a == "--all"
            out["all"] = true
            i += 1
        elseif a == "--viz"
            out["viz"] = true
            i += 1
        elseif a in ("--help", "-h")
            out["help"] = true
            i += 1
        elseif a in ("--overwrite", "--fresh")
            out["overwrite"] = true
            i += 1
        elseif a in ("--blank_state", "--blank-state")
            out["blank_state"] = true
            i += 1
        elseif a == "--save-config"
            if i < length(args) && !startswith(args[i + 1], "-")
                out["save_config"] = args[i + 1]
                i += 2
            else
                out["save_config"] = ""
                i += 1
            end
        elseif startswith(a, "--save-config=")
            out["save_config"] = split(a, "=", limit = 2)[2]
            i += 1
        elseif a == "--config"
            i < length(args) || error("Missing value for --config")
            startswith(args[i + 1], "-") && error(
                "Missing value for --config: the next argument is the flag $(args[i + 1]). " *
                "Pass --config=FILE or --config FILE.")
            out["config"] = args[i + 1]
            i += 2
        elseif startswith(a, "--config=")
            out["config"] = split(a, "=", limit = 2)[2]
            i += 1
        elseif a == "--output-dir"
            i < length(args) || error("Missing value for --output-dir")
            out["output_dir"] = args[i + 1]
            i += 2
        elseif startswith(a, "--output-dir=")
            out["output_dir"] = split(a, "=", limit = 2)[2]
            i += 1
        elseif a == "--segment"
            i < length(args) || error("Missing value for --segment")
            push!(out["segments"], args[i + 1])
            i += 2
        elseif startswith(a, "--segment=")
            push!(out["segments"], split(a, "=", limit = 2)[2])
            i += 1
        else
            error("Unknown flag: $(a). Run with --help.")
        end
    end
    return out
end

"""
    resolve_config_file(flag::AbstractString) -> String

Which configuration this run uses, as a *path*. An empty flag is this package's own
`configs/default.toml`; anything else is resolved through `resolve_config_path`. This returns a
path -- `load_configuration` opens the file -- so unlike the package's `resolve_config_name`
(which returns a stem for checkpoint prefixes) it never reduces a config to just its name.
"""
function resolve_config_file(flag::AbstractString)
    isempty(strip(flag)) && return joinpath(@__DIR__, "configs", "default.toml")
    return resolve_config_path(String(flag))
end

"""
    resolve_config_path(flag::AbstractString) -> String

A file path is used directly; a bare name is looked up under this package's `configs/`
directory. A name that resolves to nothing is an error naming what was tried, rather than a
fall-back to a default the operator did not choose.
"""
function resolve_config_path(flag::AbstractString)::String
    f = String(flag)
    isfile(f) && return abspath(f)
    name = endswith(f, ".toml") ? f : f * ".toml"
    named = joinpath(@__DIR__, "configs", name)
    isfile(named) && return named
    error("Configuration file not found: $(f). Pass a path, or a name under configs/ " *
          "(for example: default, scotian_shelf).")
end

"""
    load_options(flag::AbstractString) -> HydrodynamicOptions

The resolved configuration as the model builders take it. `load_configuration` reads the TOML
and validates its sections against the domain map, so a misspelled section is an error here
rather than a silent default later.
"""
function load_options(
    flag::AbstractString;
    overwrite::Bool = false,
    output_dir::AbstractString = ""
)
    cfg_path = resolve_config_file(flag)
    cfg = load_configuration(cfg_path)
    if overwrite
        if !haskey(cfg, "storage")
            cfg["storage"] = Dict{String, Any}()
        end
        cfg["storage"]["overwrite"] = true
    end
    if !isempty(strip(output_dir))
        if !haskey(cfg, "storage")
            cfg["storage"] = Dict{String, Any}()
        end
        cfg["storage"]["output_dir"] = String(output_dir)
        delete!(cfg["storage"], "output_path")
    end
    # The configuration's own name is passed on: it is what names this run's directory in
    # the lakehouse when the configuration does not name one itself.
    return configuration_to_options(cfg; config_name = resolve_config_name(cfg_path))
end

"""
    clear_run_state(opts::HydrodynamicOptions; blank_state::Bool, input = stdin,
                    confirmed::Bool = true) -> Bool

Clear what a previous run of this configuration left behind, after warning about it and
being told to go ahead. Returns `false` when the operator declined, in which case the
caller must not run.

Two kinds of state live in this run's output directory, and the two flags mean different
things because of it:

  * the MODEL RESULTS -- the flow solution store, the restart checkpoint and the
    checkpoints it resumes from. `--overwrite` clears these and keeps the rest.
  * the DOWNLOADED STORE -- this run's `inputs/`: the bathymetry, the coastline, the
    winds, the vertical grid. `--blank_state` clears these as well, so the next run
    fetches them again.

The model results are located the same way the simulation locates them: the run
directory is the directory of the resolved hydrodynamic checkpoint, and the checkpoint
directory is `[storage] checkpoint_dir` when configured. Clearing only `output_dir`
would miss both when either key points elsewhere.

The shared Tethys store under the lakehouse is never touched: it holds datasets several
runs depend on, and this run's own directory is the only thing a purge may reach into.

`confirmed` is the answer to the question the purge asks. It is true here because the
caller reached this function through `--overwrite` or `--blank_state`: the flag IS the
answer, and a purge that cannot ask because the run is not attached to a terminal would
otherwise refuse to do what it was explicitly told to do. The warning is still printed,
so the operator sees what went.

`input` is the stream the answer is read from: `stdin` in a run, and a buffer when the
run is being driven from a script.
"""
function clear_run_state(opts::HydrodynamicOptions; blank_state::Bool = false,
                        input::IO = stdin, confirmed::Bool = true)
    # One canonical location for the model results -- the run directory the simulation
    # uses -- with the checkpoint directory and restart file derived from the same keys.
    run_dir = run_output_dir(opts)
    cp_dir = isempty(opts.checkpoint_dir) ? joinpath(run_dir, "checkpoints") :
             opts.checkpoint_dir
    jld2_path, _ = resolve_hydro_model_path(opts, "hydrodynamics.jld2")
    results = [output_zarr_path(run_dir), jld2_path]
    result_globs = [joinpath(cp_dir, "*.jld2"),
                    joinpath(run_dir, "*.attempt")]
    inputs = [opts.input_dir]
    return Tethys.purge_run_state(run_dir; results, result_globs, inputs,
                                   blank_state = blank_state, input = input,
                                   confirmed = confirmed)
end

"""
    SEG_CHAIN

The ocean segments in dependency order, as `run_production_pipeline` composes them. A later
segment needs the ones before it, so requesting one runs its prerequisites rather than
erroring on a missing grid or model.
"""
const SEG_CHAIN = ["data", "grid", "model", "sim"]

"""
    run_segments(opts::HydrodynamicOptions, requested::Vector{String}) -> NamedTuple

Run the ocean segments, in `SEG_CHAIN` order, up to the furthest one requested. Each step
takes the previous one's result exactly as `run_production_pipeline` does -- the model gets
the grid's immersed wrapper and Segment 1's wind stress; the simulation step gets the
model -- so a partial run and a full run reach the same code path.

Returns `(data, grid, model, sim, viz)`, with `nothing` in the slots not run.
"""
function run_segments(opts::HydrodynamicOptions, requested::Vector{String})
    order = String[]
    for s in requested
        if s == "all"
            append!(order, SEG_CHAIN)
            push!(order, "viz")
        else
            push!(order, String(s))
        end
    end
    valid_segments = (SEG_CHAIN..., "viz")
    unknown = filter(s -> s ∉ valid_segments, order)
    isempty(unknown) || error("Unknown segment(s): $(join(unknown, ", ")). Known: " *
                              "$(join(valid_segments, ", ")).")

    run_viz = "viz" in order
    chain_req = filter(!=("viz"), order)

    # Furthest requested model-chain segment defines how far down SEG_CHAIN to run, and
    # every prerequisite before it runs as well. An empty request stops after the model
    # (data, grid, model); requesting "viz" alone runs only visualisation against an
    # existing store.
    plan = if isempty(order)
        collect(1:3)
    elseif isempty(chain_req)
        Int[]
    else
        collect(1:maximum(i -> findfirst(==(i), SEG_CHAIN), chain_req))
    end

    data_res = grid_res = model_res = sim_res = viz_res = nothing
    for i in plan
        seg = SEG_CHAIN[i]
        if seg == "data"
            data_res = run_segment_data(; opts = opts)
        elseif seg == "grid"
            grid_res = run_segment_grid(; opts = opts)
        elseif seg == "model"
            tau_x, tau_y = isnothing(data_res) ? (1e-4, 0.0) : (data_res.tau_x, data_res.tau_y)
            wind_file = isnothing(data_res) ? "" : data_res.projected_wind_file
            model_res = run_segment_model(; opts = opts,
                                          immersed_grid = grid_res.immersed_grid,
                                          projection = grid_res.projection,
                                          wind_file = wind_file,
                                          tau_x = tau_x, tau_y = tau_y)
        elseif seg == "sim"
            sim_res = run_segment_simulation(; opts = opts, model = model_res.model,
                                               projection = grid_res.projection)
        end
    end
    if run_viz
        viz_res = run_segment_viz(; opts = opts)
    end
    return (data = data_res, grid = grid_res, model = model_res, sim = sim_res, viz = viz_res)
end

"""
    resolve_requested_segments(flags::AbstractDict) -> Vector{String}

Expand CLI flags (`--all`, `--segment=...`) into the segment list passed to `run_segments`.
`--all` expands to `["all"]` so `run_segments` runs `SEG_CHAIN` followed by `"viz"`.
"""
function resolve_requested_segments(flags::AbstractDict)::Vector{String}
    return flags["all"] ? ["all"] : String.(flags["segments"])
end

function main(args::Vector{String})
    flags = parse_args(args)
    flags["help"] && return display_help()

    opts = try
        load_options(
            flags["config"];
            overwrite = flags["overwrite"] || flags["blank_state"],
            output_dir = flags["output_dir"]
        )
    catch err
        println(stderr, "Configuration error: $(sprint(showerror, err))")
        display_help(stderr)
        rethrow(err)
    end
    cfg_file = resolve_config_file(flags["config"])

    println("="^73)
    println(" TethysFlow -- regional ocean model")
    println("="^73)
    println(" Config:    $(cfg_file)")
    println(" Grid:      $(opts.grid_size[1]) x $(opts.grid_size[2]) x $(opts.grid_size[3]) cells")
    println(" Domain:    Lon [$(opts.domain_lon[1]), $(opts.domain_lon[2])], " *
            "Lat [$(opts.domain_lat[1]), $(opts.domain_lat[2])]")
    println(" Bathymetry: $(something(opts.bathy_source, "auto"))")
    println("="^73)

    if !isnothing(flags["save_config"])
        if flags["overwrite"] || flags["blank_state"]
            error("--save-config writes the resolved configuration and exits; it cannot also " *
                  "clear a previous run's state. Run them one at a time.")
        end
        dest = isempty(flags["save_config"]) ?
            joinpath(opts.output_dir, "resolved_config.toml") : flags["save_config"]
        mkpath(dirname(abspath(dest)))
        save_configuration(options_to_configuration(opts), dest)
        println("Resolved configuration written to $(dest)")
        return nothing
    end

    # --all runs the full chain, data through visualization (figures and animations).
    requested = resolve_requested_segments(flags)
    if (flags["viz"] && isempty(requested)) || (requested == ["viz"])
        # Standalone `--viz` / `--segment=viz` draws figures from an existing store and cannot wipe it.
        if flags["overwrite"] || flags["blank_state"]
            error("--viz draws the figures from the store a run left behind, so it cannot " *
                  "also overwrite or wipe that store.")
        end
        run_segment_viz(; opts = opts)
        return nothing
    end
    isempty(requested) && return display_help()

    # The state a previous run left behind is cleared BEFORE the segments run, so the run
    # that follows sees the state it is meant to see. `--blank_state` clears the
    # downloaded store too, which is why the data segment then fetches it again.
    if flags["overwrite"] || flags["blank_state"]
        cleared = clear_run_state(opts; blank_state = flags["blank_state"])
        if !cleared
            println("Aborted: the existing state was left untouched.")
            return nothing
        end
    end

    results = run_segments(opts, requested)
    if flags["viz"] && isnothing(results.viz)
        run_segment_viz(; opts = opts)
    end
    return nothing
end

is_cli = !isempty(PROGRAM_FILE) && abspath(PROGRAM_FILE) == @__FILE__
is_cli && main(ARGS)
