using Adapt
using Oceananigans
using Oceananigans.Forcings: ContinuousForcing
#
#  Lightweight data-assimilation utilities for nudging hydrodynamic fields toward
#  observations (e.g. bottom temperature). Provides quality control, an
# observation operator, Newtonian nudging tendencies, and an optimal-interpolation
# analysis update.

"""
    qc_observations(values; vmin = -5.0, vmax = 40.0) -> Vector{Bool}

Basic quality control for scalar observations: finite and within `[vmin, vmax]`.

# Inputs
- `values::AbstractVector{<:Real}`: Raw observation values.
- `vmin::Real`: Minimum acceptable physical value (default `-5.0`).
- `vmax::Real`: Maximum acceptable physical value (default `40.0`).

# Outputs
- `Vector{Bool}`: Boolean mask where `true` indicates a valid observation.
"""
function qc_observations(
    values::AbstractVector;
    vmin::Real = -5.0,
    vmax::Real = 40.0
)
    vmin <= vmax || throw(ArgumentError("vmin ($vmin) must be <= vmax ($vmax)."))
    return [!ismissing(v) && v isa Real && isfinite(v) && vmin <= v <= vmax for v in values]
end

"""
    obs_indices(hydro, lons, lats, depths; bottom = false)
        -> (Vector{Int}, Vector{Int}, Vector{Int})

Map observations to `(i, j, k)` grid indices of `hydro`. When `bottom = true` the
deepest wet level at each `(i, j)` is used instead of `depths`.
"""
function obs_indices(
    hydro,
    lons::AbstractVector{<:Real},
    lats::AbstractVector{<:Real},
    depths::AbstractVector{<:Real};
    bottom::Bool = false
)
    isempty(hydro.depths) && throw(ArgumentError("hydro.depths must not be empty."))
    is = Int[]
    js = Int[]
    if hydro.lons isa AbstractMatrix && hydro.lats isa AbstractMatrix
        for (lon, lat) in zip(lons, lats)
            dx = mod.(hydro.lons .- lon .+ 180.0, 360.0) .- 180.0
            ci = argmin(hypot.(dx .* cosd(lat), hydro.lats .- lat))
            push!(is, ci[1])
            push!(js, ci[2])
        end
    else
        for (lon, lat) in zip(lons, lats)
            dx = mod.(hydro.lons .- lon .+ 180.0, 360.0) .- 180.0
            push!(is, argmin(abs.(dx)))
            push!(js, argmin(abs.(hydro.lats .- lat)))
        end
    end
    ks = Int[]
    is_neg_upward = minimum(hydro.depths) < 0.0
    for (n, d) in enumerate(depths)
        i, j = is[n], js[n]
        if bottom
            bval = (hydro.bathymetry isa AbstractMatrix &&
                    size(hydro.bathymetry, 1) >= i &&
                    size(hydro.bathymetry, 2) >= j) ?
                   hydro.bathymetry[i, j] : nothing
            if bval !== nothing && !ismissing(bval) && isfinite(bval)
                if is_neg_upward && bval > 0
                    bval = -bval
                elseif !is_neg_upward && bval < 0
                    bval = -bval
                end
            end
            kb = nothing
            kb_z = is_neg_upward ? Inf : -Inf
            for (kk, z) in enumerate(hydro.depths)
                isfinite(z) || continue
                has_b = bval !== nothing && !ismissing(bval) && isfinite(bval)
                if is_neg_upward
                    if (!has_b || z >= bval) && z < kb_z
                        kb = kk
                        kb_z = z
                    end
                else
                    if (!has_b || z <= bval) && z > kb_z
                        kb = kk
                        kb_z = z
                    end
                end
            end
            push!(ks, isnothing(kb) ? 1 : kb)
        else
            target_d = (maximum(hydro.depths) <= 0.0 &&
                        minimum(hydro.depths) < 0.0 && d > 0) ? -Float64(d) : Float64(d)
            push!(ks, argmin(abs.(hydro.depths .- target_d)))
        end
    end
    return (is, js, ks)
end

"""
    nudging_tendency(field, obs_value, tau; mask = nothing) -> Array

Newtonian nudging tendency `(obs_value - field) / tau` (per cell), optionally
masked. `tau` is in the same time units as the caller's step and must be positive.
"""
function nudging_tendency(
    field::AbstractArray{<:Real},
    obs_value::Real,
    tau::Real;
    mask::Union{Nothing, AbstractArray{Bool}} = nothing
)
    tau > 0 || throw(ArgumentError("Nudging timescale tau must be positive, got $(tau)."))
    tendency = (obs_value .- field) ./ tau
    if !isnothing(mask)
        tendency = tendency .* mask
    end
    return tendency
end

"""
    optimal_interpolation(background, obs_i, obs_j, obs_val; B = 1.0, R = 1.0)
        -> Matrix{Float64}

Simple per-cell optimal interpolation / 3D-Var-style update:
```math
\\psi_a = \\psi_b + K (\\psi_o - \\psi_b), \\quad K = \\frac{B}{B + R}
```
Multiple observations landing in the same cell are averaged.
"""
function optimal_interpolation(
    background::AbstractMatrix{<:Real},
    obs_i::AbstractVector{Int},
    obs_j::AbstractVector{Int},
    obs_val::AbstractVector;
    B::Real = 1.0,
    R::Real = 1.0,
    correlation_scale::Real = 0.0
)
    (B >= 0 && R >= 0 && (B + R) > 0) || throw(
        ArgumentError("Error variances B ($B) and R ($R) must be non-negative with B + R > 0.")
    )
    correlation_scale >= 0 || throw(
        ArgumentError("correlation_scale ($correlation_scale) must be non-negative.")
    )
    (length(obs_i) == length(obs_val) && length(obs_j) == length(obs_val)) || throw(
        DimensionMismatch(
            "obs_i ($(length(obs_i))), obs_j ($(length(obs_j))), and obs_val ($(length(obs_val))) " *
            "must have identical lengths."
        )
    )
    A = Float64.(background)
    nx, ny = size(A)
    inc = zeros(Float64, nx, ny)
    cnt = zeros(Int, nx, ny)
    for n in eachindex(obs_val)
        v = obs_val[n]
        (ismissing(v) || !isfinite(v)) && continue
        i, j = obs_i[n], obs_j[n]
        (1 <= i <= nx && 1 <= j <= ny) || throw(BoundsError(A, (i, j)))
        isfinite(A[i, j]) || continue
        inc[i, j] += v - A[i, j]
        cnt[i, j] += 1
    end
    K = B / (B + R)
    if correlation_scale == 0
        for i in 1:nx, j in 1:ny
            if cnt[i, j] > 0
                A[i, j] += K * (inc[i, j] / cnt[i, j])
            end
        end
    else
        L2 = Float64(correlation_scale)^2
        r_cut = ceil(Int, 3.0 * Float64(correlation_scale))
        obs_cells = Tuple{Int, Int, Float64}[]
        for i in 1:nx, j in 1:ny
            cnt[i, j] > 0 && push!(obs_cells, (i, j, inc[i, j] / cnt[i, j]))
        end
        for i in 1:nx, j in 1:ny
            isfinite(A[i, j]) || continue
            w_sum = 0.0
            d_sum = 0.0
            for (io, jo, innov) in obs_cells
                di = i - io
                dj = j - jo
                (abs(di) <= r_cut && abs(dj) <= r_cut) || continue
                w = exp(-0.5 * (di * di + dj * dj) / L2)
                w_sum += w
                d_sum += w * innov
            end
            w_sum > 0.0 && (A[i, j] += K * (d_sum / max(1.0, w_sum)))
        end
    end
    return A
end

"""
    load_observation_csv(path::AbstractString) -> NamedTuple

Load a CSV with columns `lon,lat,time,depth,value`. Returns empty vectors when
`path` is empty or missing, so simulations still run without observations.
"""
function load_observation_csv(
    path::AbstractString;
    t0::Union{Nothing, Dates.DateTime} = nothing
)
    empty = (lon = Float64[], lat = Float64[], time = Float64[],
             depth = Float64[], value = Float64[])
    isempty(strip(path)) && return empty
    isfile(path) || error("Observation CSV file does not exist: $(path)")
    lines = readlines(path)
    length(lines) < 2 && return empty
    header = [strip(x) for x in split(lines[1], ",")]
    idx = Dict(name => i for (i, name) in enumerate(header))
    for required in ("lon", "lat", "time", "depth", "value")
        haskey(idx, required) || error(
            "Observation CSV $(path) is missing required column '$(required)'."
        )
    end
    req_max = maximum(idx[c] for c in ("lon", "lat", "time", "depth", "value"))
    lons = Float64[]
    lats = Float64[]
    times = Float64[]
    depths = Float64[]
    vals = Float64[]
    t0_ref = t0
    for (line_no, line) in enumerate(lines[2:end])
        isempty(strip(line)) && continue
        cols = split(line, ",")
        length(cols) >= req_max || error(
            "Observation CSV $(path) line $(line_no + 1) has $(length(cols)) columns; expected at least $(req_max)."
        )
        t_str = strip(cols[idx["time"]])
        t_num = tryparse(Float64, t_str)
        if isnothing(t_num)
            dt = Dates.DateTime(replace(t_str, "Z" => ""))
            t0_ref = isnothing(t0_ref) ? dt : t0_ref
            t_num = Dates.value(Dates.Millisecond(dt - t0_ref)) / 1000.0
        end
        push!(lons, parse(Float64, strip(cols[idx["lon"]])))
        push!(lats, parse(Float64, strip(cols[idx["lat"]])))
        push!(times, Float64(t_num))
        push!(depths, parse(Float64, strip(cols[idx["depth"]])))
        push!(vals, parse(Float64, strip(cols[idx["value"]])))
    end
    return (lon = lons, lat = lats, time = times, depth = depths, value = vals)
end

"""
    ObservationNudging{V} <: Function

Allocation-free, GPU-adaptable Newtonian observation nudging functor:
```math
\\mathcal{F}_T(x, y, z, t, T) = \\frac{T_{\\text{obs}} - T}{\\tau}
```
selecting the nearest observation at the closest observation timestamp. Coordinates
`(xs, ys)` are stored in the model grid's horizontal units (degrees or projected meters).
"""
struct ObservationNudging{FT <: AbstractFloat, V <: AbstractVector{FT}} <: Function
    xs::V
    ys::V
    depths::V
    times::V
    vals::V
    inv_tau::FT
    planar::Bool
    r_max2::FT
    z_max::FT
    t_max::FT
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    n::ObservationNudging
) = ObservationNudging(
    Oceananigans.Architectures.on_architecture(to, n.xs),
    Oceananigans.Architectures.on_architecture(to, n.ys),
    Oceananigans.Architectures.on_architecture(to, n.depths),
    Oceananigans.Architectures.on_architecture(to, n.times),
    Oceananigans.Architectures.on_architecture(to, n.vals),
    n.inv_tau,
    n.planar,
    n.r_max2,
    n.z_max,
    n.t_max
)

Adapt.adapt_structure(to, n::ObservationNudging) = ObservationNudging(
    Adapt.adapt(to, n.xs),
    Adapt.adapt(to, n.ys),
    Adapt.adapt(to, n.depths),
    Adapt.adapt(to, n.times),
    Adapt.adapt(to, n.vals),
    n.inv_tau,
    n.planar,
    n.r_max2,
    n.z_max,
    n.t_max
)

@inline function (n::ObservationNudging{FT})(x, y, z, t, T) where FT
    N = length(n.xs)
    N == 0 && return zero(T)

    deg_to_m = FT(111_194.92664455873)
    # Locate the observation minimizing temporal offset among points inside (r_max2, z_max, t_max).
    best_dt = typemax(FT)
    best_d2 = typemax(FT)
    best_val = zero(FT)
    found = false
    @inbounds for i in 1:N
        dt = abs(n.times[i] - FT(t))
        dt <= n.t_max || continue
        dz = abs(n.depths[i] - FT(z))
        dz <= n.z_max || continue
        dx = n.xs[i] - FT(x)
        dy = n.ys[i] - FT(y)
        if !n.planar
            dx = mod(dx + FT(180.0), FT(360.0)) - FT(180.0)
            dx *= deg_to_m * cos(n.ys[i] * FT(0.017453292519943295))
            dy *= deg_to_m
        end
        d2 = dx * dx + dy * dy
        d2 <= n.r_max2 || continue
        if !found || dt < best_dt || (dt == best_dt && d2 < best_d2)
            found = true
            best_dt = dt
            best_d2 = d2
            best_val = n.vals[i]
        end
    end
    found || return zero(T)
    weight = n.r_max2 < typemax(FT) ? exp(-best_d2 / n.r_max2) : one(FT)
    return (best_val - T) * n.inv_tau * weight
end

"""
    build_observation_nudging(obs; tau = 3600.0, vmin = -5.0, vmax = 40.0,
                              projection = nothing, max_distance = Inf,
                              max_depth_offset = Inf, max_time_offset = Inf,
                              FT = Float64)
        -> Union{ContinuousForcing, Nothing}

Build a temperature nudging forcing from an observation NamedTuple. Returns
`nothing` when no observations pass quality control. Positive-downward `obs.depth`
values are automatically converted to Oceananigans negative `z` coordinates.
`max_distance` is always interpreted in meters (geographic coordinate differences
are converted via spherical-Earth meter scaling).
"""
function build_observation_nudging(
    obs;
    tau::Real = 3600.0,
    vmin::Real = -5.0,
    vmax::Real = 40.0,
    projection = nothing,
    max_distance::Real = Inf,
    max_depth_offset::Real = Inf,
    max_time_offset::Real = Inf,
    FT::Type{<:AbstractFloat} = Float64
)
    tau > 0 || throw(ArgumentError("Nudging timescale tau must be positive, got $(tau)."))
    max_distance > 0 || throw(ArgumentError("max_distance must be positive, got $(max_distance)."))
    max_depth_offset > 0 ||
        throw(ArgumentError("max_depth_offset must be positive, got $(max_depth_offset)."))
    max_time_offset > 0 || throw(ArgumentError("max_time_offset must be positive, got $(max_time_offset)."))
    isempty(obs.lon) && return nothing
    mask = qc_observations(obs.value; vmin = vmin, vmax = vmax)
    for idx in eachindex(mask)
        mask[idx] || continue
        if !(isfinite(obs.lon[idx]) && isfinite(obs.lat[idx]) &&
             isfinite(obs.time[idx]) && isfinite(obs.depth[idx]))
            mask[idx] = false
        end
    end
    lons = Float64.(obs.lon[mask])
    lats = Float64.(obs.lat[mask])
    times = FT.(obs.time[mask])
    raw_depths = FT.(obs.depth[mask])
    # Convert positive-downward oceanographic depths to Oceananigans negative z.
    if !isempty(raw_depths) && minimum(raw_depths) < zero(FT) && maximum(raw_depths) > zero(FT)
        throw(ArgumentError(
            "Observation depths contain mixed signs (min=$(minimum(raw_depths)), max=$(maximum(raw_depths)))."
        ))
    end
    depths = (!isempty(raw_depths) && maximum(raw_depths) > zero(FT) && minimum(raw_depths) >= zero(FT)) ?
        -raw_depths : raw_depths
    vals = FT.(obs.value[mask])
    isempty(lons) && return nothing

    planar = projection !== nothing && is_planar(projection)
    xs = Vector{FT}(undef, length(lons))
    ys = Vector{FT}(undef, length(lats))
    if planar
        for i in eachindex(lons)
            px, py = project_forward(projection, lons[i], lats[i])
            xs[i] = FT(px)
            ys[i] = FT(py)
        end
    else
        xs .= FT.(lons)
        ys .= FT.(lats)
    end

    r_max2 = isfinite(max_distance) ? FT(max_distance)^2 : typemax(FT)
    z_max = isfinite(max_depth_offset) ? FT(max_depth_offset) : typemax(FT)
    t_max = isfinite(max_time_offset) ? FT(max_time_offset) : typemax(FT)
    functor = ObservationNudging(
        xs, ys, depths, times, vals, FT(1.0 / Float64(tau)), planar, r_max2, z_max, t_max
    )
    return ContinuousForcing(functor; field_dependencies = :T)
end

export qc_observations, obs_indices, nudging_tendency, optimal_interpolation,
       load_observation_csv, build_observation_nudging

# --- Lakehouse Store Root & Assimilation Status Reporting ---

"""
    ocean_store_root() -> String

Return the Lakehouse root directory for `TethysFlow` runs.
"""
function ocean_store_root()
    override = get(
        ENV,
        "TETHYS_LAKEHOUSE",
        get(ENV, "GEOCEAN_STORE_ROOT", get(ENV, "GEODATA_LAKEHOUSE", ""))
    )
    if !isempty(override)
        cand = joinpath(override, "TethysFlow")
        return isdir(cand) ? abspath(cand) : abspath(override)
    end
    return Tethys.lakehouse_dir("TethysFlow")
end

_present_path(path::AbstractString) = isdir(path) || isfile(path) ? path : nothing

"""
    assimilation_status(opts::HydrodynamicOptions) -> NamedTuple

Report which inputs `opts` will read, where each assimilated copy lives, and
whether it is already present on disk. Read-only.
"""
function assimilation_status(opts::HydrodynamicOptions)
    rows = @NamedTuple{
        role::Symbol,
        key::Union{Symbol, Nothing},
        source::Union{Symbol, String},
        where::String,
        present::Bool,
        stale::Bool,
        note::String
    }[]

    woa_dir = Tethys.store_path("woa23")
    shared = [
        (:bathymetry, :bathymetry,
         "measured bathymetry, resolved by coverage (see `preferred_bathymetry_source`)"),
        (:coastline, :coastline, "Natural Earth coastline, public domain"),
        (:winds, :atmosphere, "open-meteo surface winds, keyless"),
        (:tides, :tides, "TPXO9-Atlas tidal constituents (a 4.7 GB archive)"),
        (:climatology, :woa23, "WOA23 temperature/salinity, keyless"),
        (:boundary, :glorys, "GLORYS12V1 open-boundary water, **needs a Copernicus account**"),
    ]
    for (role, key, note) in shared
        where = if role == :climatology
            woa_dir
        else
            try
                Tethys.resolved_cache_path(key, opts.output_dir)
            catch
                "unresolved"
            end
        end
        push!(rows, (
            role = role,
            key = key,
            source = key,
            where = where,
            present = _present_path(where) !== nothing,
            stale = false,
            note = note
        ))
    end

    run_store = output_zarr_path(opts.output_dir)
    push!(rows, (
        role = :output,
        key = nothing,
        source = "the realized simulation",
        where = run_store,
        present = _present_path(run_store) !== nothing,
        stale = false,
        note = "written by `attach_output_callback!`; downstream consumers read it"
    ))

    needs_account = [r for r in rows if occursin("account", r.note)]
    return (
        run_dir = abspath(opts.output_dir),
        run_store = run_store,
        shared_root = Tethys.store_root(),
        inputs = rows,
        present = [r.role for r in rows if r.present],
        absent = [r.role for r in rows if !r.present && r.role != :output],
        needs_account = [r.role for r in needs_account],
    )
end

"""
    report_assimilation_status(io::IO, status)

Format `assimilation_status` output as human-readable text to `io`.
"""
function report_assimilation_status(io::IO, status)
    println(io, "assimilation status for the run at $(status.run_dir)")
    println(io, "  shared products : $(status.shared_root)")
    for r in status.inputs
        what = r.role == :output ? "write " : r.present ? "have  " : "fetch "
        println(io, "  ", what, rpad(string(r.role), 13), " ", r.where)
    end
    isempty(status.absent) || println(io, "  to fetch    : ", join(status.absent, ", "))
    isempty(status.needs_account) ||
        println(io, "  needs an account: ", join(status.needs_account, ", "))
    return nothing
end
