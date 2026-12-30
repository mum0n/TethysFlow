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
    optimal_interpolation(background, obs_i, obs_j, obs_val; B = 1.0, R = 1.0,
                          correlation_scale = 0.0)
        -> Matrix{Float64}

Simple per-cell optimal interpolation / 3D-Var-style update:
```math
\\psi_a = \\psi_b + K (\\psi_o - \\psi_b), \\quad K = \\frac{B}{B + R}
```
Multiple observations landing in the same cell are averaged. `B` must be positive and
`R` non-negative. With `correlation_scale > 0` each increment is spread with a Gaussian
of that e-folding width, measured in **grid cells** (not metres or degrees), truncated
at three scales. The kernel sum is capped at one when normalizing, so a lone
observation keeps its full Gaussian decay and overlapping observations are not
amplified beyond the single-observation gain.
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
    (B > 0 && R >= 0) || throw(
        ArgumentError(
            "Require B > 0 and R >= 0, got B=$B and R=$R; a zero background " *
            "error gives a silent no-op."
        )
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
            # The kernel sum is a confidence weight capped at one: it preserves the
            # single-observation decay exp(-d^2/2L^2) instead of normalizing it away,
            # and never amplifies overlapping observations beyond that gain.
            w_sum > 0.0 && (A[i, j] += K * (d_sum / max(1.0, w_sum)))
        end
    end
    return A
end

"""
    load_observation_csv(path::AbstractString) -> NamedTuple

Load a CSV with columns `lon,lat,time,depth,value`. Times are seconds relative to
`t0` when supplied, otherwise to the first parsed timestamp; `time_origin_unix`
in the result records that origin as seconds since the Unix epoch. Returns empty
vectors when `path` is empty or missing, so simulations still run without
observations.
"""
function load_observation_csv(
    path::AbstractString;
    t0::Union{Nothing, Dates.DateTime} = nothing
)
    empty = (lon = Float64[], lat = Float64[], time = Float64[],
             depth = Float64[], value = Float64[], time_origin_unix = 0.0)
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
    return (
        lon = lons, lat = lats, time = times, depth = depths, value = vals,
        time_origin_unix = isnothing(t0_ref) ? 0.0 : Dates.datetime2unix(t0_ref)
    )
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
    # `max_distance` is the hard support radius, with the Gaussian's e-folding
    # scale at one third of it, so the weight at the cutoff is e^-4.5 rather than
    # a discontinuous jump from e^-1 to zero.
    weight = n.r_max2 < typemax(FT) ? exp(-FT(4.5) * best_d2 / n.r_max2) : one(FT)
    return (best_val - T) * n.inv_tau * weight
end

"""
    build_observation_nudging(obs; tau = 3600.0, vmin = -5.0, vmax = 40.0,
                              projection = nothing, grid = nothing,
                              max_distance = Inf,
                              max_depth_offset = Inf, max_time_offset = Inf,
                              FT = Float64)
        -> Union{ContinuousForcing, Nothing}

Build a temperature nudging forcing from an observation NamedTuple. Returns
`nothing` when no observations pass quality control. Positive-downward `obs.depth`
values are automatically converted to Oceananigans negative `z` coordinates.
`max_distance` is always interpreted in meters (geographic coordinate differences
are converted via spherical-Earth meter scaling); it is the hard support radius,
and the Gaussian weight is `exp(-4.5 d^2 / max_distance^2)` (e-folding at
`max_distance / 3`, weight `e^-4.5` at the cutoff).

When `grid` is supplied, coordinates are interpreted from its type: degrees on a
`LatitudeLongitudeGrid`, metres on a planar grid. Without `grid`, a planar
`projection` means metres and no projection means degrees.
"""
function build_observation_nudging(
    obs;
    tau::Real = 3600.0,
    vmin::Real = -5.0,
    vmax::Real = 40.0,
    projection = nothing,
    grid = nothing,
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

    planar = if grid === nothing
        projection !== nothing && is_planar(projection)
    else
        base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
        !(base_g isa LatitudeLongitudeGrid)
    end
    xs = Vector{FT}(undef, length(lons))
    ys = Vector{FT}(undef, length(lats))
    if planar && projection !== nothing && is_planar(projection)
        for i in eachindex(lons)
            px, py = project_forward(projection, lons[i], lats[i])
            xs[i] = FT(px)
            ys[i] = FT(py)
        end
    else
        if !planar
            # A degree cosine is only meaningful for latitudes; metre coordinates
            # reaching this branch would give a negative scale.
            all(l -> -90.0 <= l <= 90.0, lats) || throw(ArgumentError(
                "Observation latitudes $(extrema(lats)) lie outside [-90, 90]; the " *
                "coordinates look planar. Pass a planar `projection` or `grid` so they " *
                "are interpreted in metres."
            ))
        end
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
       load_observation_csv, build_observation_nudging,
       load_observation_store, GriddedObservationNudging,
       build_gridded_observation_nudging, update_observation_nudging!

# --- Lakehouse Parquet Observation Store & Time-Windowed Gridded Assimilation ---

function _parquet_files_for_window(
    dir::AbstractString,
    t0::Union{Nothing, Dates.DateTime},
    t_start_sec::Real,
    t_end_sec::Real
)::Vector{String}
    entries = sort(filter(f -> endswith(lowercase(f), ".parquet"), readdir(dir)))
    isempty(entries) && return String[]
    if isnothing(t0) || !isfinite(t_start_sec) || !isfinite(t_end_sec)
        return [joinpath(dir, f) for f in entries]
    end
    dt_lo = t0 + Dates.Second(floor(Int64, Float64(t_start_sec)))
    dt_hi = t0 + Dates.Second(ceil(Int64, Float64(t_end_sec)))
    yr_lo = Dates.year(dt_lo) - 1
    yr_hi = Dates.year(dt_hi) + 1
    selected = String[]
    for f in entries
        m = match(r"(?:year=)?(\d{4})\.parquet$"i, f)
        if isnothing(m)
            push!(selected, joinpath(dir, f))
        else
            yr = parse(Int, m.captures[1])
            (yr_lo <= yr <= yr_hi) && push!(selected, joinpath(dir, f))
        end
    end
    return selected
end

# splitmix64 finalizer: a fixed, version-independent 64-bit mixer.
@inline function _mix_u64(x::UInt64)
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

"""
    _cast_holdout_decision(lon, lat, t_abs, holdout_fraction, seed) -> Bool

Deterministically assign an observation to the holdout subset. `t_abs` is seconds
since the Unix epoch, so the day bin is independent of the time origin used by the
observation file, and the cast key is mixed with a fixed 64-bit hash rather than
`hash`, whose output is only stable within one Julia version.
"""
function _cast_holdout_decision(
    lon::Float64,
    lat::Float64,
    t_abs::Float64,
    holdout_fraction::Float64,
    seed::Int
)::Bool
    holdout_fraction <= 0.0 && return false
    holdout_fraction >= 1.0 && return true
    # Deterministic cast/station-day key so co-located profiles stay together in train or test
    day_bin = floor(Int64, t_abs / 86400.0)
    lo_bin = round(Int64, lon * 100.0)
    la_bin = round(Int64, lat * 100.0)
    h = _mix_u64(reinterpret(UInt64, lo_bin))
    h = _mix_u64(h ⊻ reinterpret(UInt64, la_bin))
    h = _mix_u64(h ⊻ reinterpret(UInt64, day_bin))
    h = _mix_u64(h ⊻ reinterpret(UInt64, Int64(seed)))
    u = Float64(h >> 11) / Float64(UInt64(1) << 53)
    return u < holdout_fraction
end

"""
    load_observation_store(
        path::AbstractString;
        t0::Union{Nothing, Dates.DateTime} = nothing,
        t_start_sec::Real = -Inf,
        t_end_sec::Real = Inf,
        lon_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
        lat_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
        variable::Symbol = :temperature,
        holdout_fraction::Real = 0.0,
        holdout_seed::Int = 42,
        return_holdout::Bool = false
    ) -> NamedTuple

Load hydrodynamic observations from a year-partitioned Parquet directory
(`year=YYYY.parquet`), a single `.parquet` file, or a `.csv` file, filtering to
the focus time span `[t_start_sec, t_end_sec]` relative to `t0` and optional
spatial bounds `(lon_range, lat_range)`. When `holdout_fraction > 0`, casts
(grouped by `(0.01° lon, 0.01° lat, day)`) are deterministically partitioned
into training (`return_holdout = false`) and independent validation
(`return_holdout = true`) subsets for out-of-sample cross-validation.
Returns empty vectors when `path` is empty, absent, or contains no valid
observations in the requested window.
"""
function load_observation_store(
    path::AbstractString;
    t0::Union{Nothing, Dates.DateTime} = nothing,
    t_start_sec::Real = -Inf,
    t_end_sec::Real = Inf,
    lon_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    lat_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    variable::Symbol = :temperature,
    holdout_fraction::Real = 0.0,
    holdout_seed::Int = 42,
    return_holdout::Bool = false,
    bias_offsets::AbstractDict{<:AbstractString, <:Real} = Dict{String, Float64}()
)
    hf = Float64(holdout_fraction)
    (0.0 <= hf <= 1.0) || throw(ArgumentError(
        "holdout_fraction must be in [0, 1], got $(holdout_fraction)."
    ))
    variable in (:temperature, :salinity) || throw(ArgumentError(
        "Unsupported observation variable $(repr(variable)); supported variables are " *
        ":temperature and :salinity."
    ))
    empty_res = (
        lon = Float64[], lat = Float64[], time = Float64[],
        depth = Float64[], value = Float64[],
        source = String[], station_id = String[]
    )
    p = strip(String(path))
    isempty(p) && return empty_res

    if isfile(p) && endswith(lowercase(p), ".csv")
        # The CSV schema is lon,lat,time,depth,value: one unnamed scalar, which is
        # temperature by convention. Selecting another variable from it is an error,
        # not a silent fallback.
        variable === :temperature || throw(ArgumentError(
            "CSV observation file $(p) carries a single `value` column; cannot select " *
            "variable $(repr(variable)). Use a Parquet store with a `$(variable)` column."
        ))
        raw = load_observation_csv(p; t0 = t0)
        keep = trues(length(raw.lon))
        for i in eachindex(keep)
            t_i = raw.time[i]
            lo_i = raw.lon[i]
            la_i = raw.lat[i]
            if !(t_start_sec <= t_i <= t_end_sec)
                keep[i] = false
            elseif !isnothing(lon_range) && !(lon_range[1] <= lo_i <= lon_range[2])
                keep[i] = false
            elseif !isnothing(lat_range) && !(lat_range[1] <= la_i <= lat_range[2])
                keep[i] = false
            elseif hf > 0.0
                is_ho = _cast_holdout_decision(
                    lo_i, la_i, raw.time_origin_unix + t_i, hf, holdout_seed
                )
                keep[i] = return_holdout ? is_ho : !is_ho
            end
        end
        n_k = count(keep)
        return (
            lon = raw.lon[keep], lat = raw.lat[keep], time = raw.time[keep],
            depth = raw.depth[keep], value = raw.value[keep],
            source = fill("csv", n_k), station_id = fill("", n_k)
        )
    end

    pq_files = if isdir(p)
        _parquet_files_for_window(p, t0, t_start_sec, t_end_sec)
    elseif isfile(p) && endswith(lowercase(p), ".parquet")
        [p]
    else
        return empty_res
    end
    isempty(pq_files) && return empty_res

    t0_unix = isnothing(t0) ? 0.0 : Dates.datetime2unix(t0)
    val_col = variable

    lons = Float64[]
    lats = Float64[]
    times = Float64[]
    depths = Float64[]
    vals = Float64[]
    sources = String[]
    stations = String[]

    for fp in pq_files
        ds = Tethys.Parquet2.Dataset(fp)
        df = DataFrame(ds; copycols = false)
        col_names = Set(Symbol.(names(df)))
        (val_col in col_names) || continue
        lon_v = df[!, :lon]
        lat_v = df[!, :lat]
        t_v = df[!, :time_unix]
        d_v = df[!, :depth]
        val_v = df[!, val_col]
        src_v = (:source in col_names) ? df[!, :source] : nothing
        st_v = (:station_id in col_names) ? df[!, :station_id] : nothing

        @inbounds for i in 1:nrow(df)
            v = val_v[i]
            (ismissing(v) || !isfinite(v)) && continue
            t_raw = t_v[i]
            (ismissing(t_raw) || !isfinite(t_raw)) && continue
            t_rel = Float64(t_raw) - t0_unix
            (t_start_sec <= t_rel <= t_end_sec) || continue
            lo = lon_v[i]
            la = lat_v[i]
            dp = d_v[i]
            (ismissing(lo) || ismissing(la) || ismissing(dp)) && continue
            lo_f = Float64(lo)
            la_f = Float64(la)
            dp_f = Float64(dp)
            (isfinite(lo_f) && isfinite(la_f) && isfinite(dp_f)) || continue
            if !isnothing(lon_range) && !(lon_range[1] <= lo_f <= lon_range[2])
                continue
            end
            if !isnothing(lat_range) && !(lat_range[1] <= la_f <= lat_range[2])
                continue
            end
            if hf > 0.0
                is_ho = _cast_holdout_decision(
                    lo_f, la_f, t0_unix + t_rel, hf, holdout_seed
                )
                (return_holdout ? is_ho : !is_ho) || continue
            end
            src_s = isnothing(src_v) || ismissing(src_v[i]) ? "" : String(src_v[i])
            st_s = isnothing(st_v) || ismissing(st_v[i]) ? "" : String(st_v[i])
            v_adj = Float64(v)
            if !isempty(bias_offsets)
                sub_k = isempty(st_s) ? "" : "$(src_s):$(st_s)"
                if !isempty(sub_k) && haskey(bias_offsets, sub_k)
                    v_adj -= Float64(bias_offsets[sub_k])
                elseif haskey(bias_offsets, src_s)
                    v_adj -= Float64(bias_offsets[src_s])
                end
            end
            push!(lons, lo_f)
            push!(lats, la_f)
            push!(times, t_rel)
            push!(depths, dp_f)
            push!(vals, v_adj)
            push!(sources, src_s)
            push!(stations, st_s)
        end
    end

    return (
        lon = lons, lat = lats, time = times, depth = depths, value = vals,
        source = sources, station_id = stations
    )
end

"""
    GriddedObservationNudging{Sym, F} <: Function

O(1)-per-cell, GPU-adaptable discrete Oceananigans `Forcing` applying spatially
and temporally weighted Newtonian nudging toward a 3D super-obbed observation
target field `target[i, j, k]` with confidence weight `weight[i, j, k] ∈ [0, 1]`:
```math
\\mathcal{F}_{\\psi}(i, j, k) = w(i, j, k) \\frac{\\psi_{\\text{obs}}(i, j, k) - \\psi(i, j, k)}{\\tau}
```
Outside the spatial/temporal support of observations, `weight == 0` so the free
primitive equations evolve without artificial damping.
"""
struct GriddedObservationNudging{Sym, F} <: Function
    target::F
    weight::F
    inv_tau::Float32
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    g::GriddedObservationNudging{Sym}
) where {Sym} = GriddedObservationNudging{Sym, typeof(g.target)}(g.target, g.weight, g.inv_tau)

Adapt.adapt_structure(to, g::GriddedObservationNudging{Sym}) where {Sym} =
    GriddedObservationNudging{Sym, typeof(Adapt.adapt(to, g.target))}(
        Adapt.adapt(to, g.target),
        Adapt.adapt(to, g.weight),
        g.inv_tau
    )

@inline function (g::GriddedObservationNudging{Sym})(
    i, j, k, grid, clock, model_fields
) where {Sym}
    w = Float64(@inbounds g.weight[i, j, k])
    w <= 0.0 && return 0.0
    tgt = Float64(@inbounds g.target[i, j, k])
    isfinite(tgt) || return 0.0
    cur = Float64(@inbounds getfield(model_fields, Sym)[i, j, k])
    return w * (tgt - cur) * Float64(g.inv_tau)
end

"""
    GriddedObservationUpdater

Host-side daily updater for `GriddedObservationNudging`. Stores observations
pre-projected to grid indices `(i_obs, j_obs, k_obs)` sorted by time, and on
each update super-obs active records within `[t - time_window, t + time_window]`,
spreads them with a wet-cell-masked Gaussian kernel, computes OI gain weights
`w = den / (den + R/B) ∈ [0, 1]`, and uploads the `Float32` target/weight fields.
"""
mutable struct GriddedObservationUpdater
    tracer_name::Symbol
    target_field::Field
    weight_field::Field
    obs_i::Vector{Int32}
    obs_j::Vector{Int32}
    obs_k::Vector{Int32}
    obs_t::Vector{Float64}
    obs_val::Vector{Float64}
    wet_mask::BitArray{3}
    nx::Int
    ny::Int
    nz::Int
    r_cells_x::Int
    r_cells_y::Int
    r_cells_z::Int
    zc::Vector{Float64}
    inv_2lh2_x::Float64
    inv_2lh2_y::Float64
    inv_2lz2::Float64
    time_window::Float64
    inv_2st2::Float64
    r_over_b::Float64
    last_update_time::Float64
    currently_nonzero::Bool
end

const _MODEL_OBS_UPDATERS = WeakKeyDict{Any, Vector{GriddedObservationUpdater}}()

function _build_wet_mask_and_bottom_k(grid)
    arch = Oceananigans.Architectures.architecture(grid)
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    cpu_g = arch isa CPU ? base_g : Oceananigans.Architectures.on_architecture(CPU(), base_g)
    nx, ny, nz = size(cpu_g)
    zc = Float64[Oceananigans.Grids.znode(1, 1, k, cpu_g, Center(), Center(), Center()) for k in 1:nz]
    wet = trues(nx, ny, nz)
    k_bot = ones(Int, nx, ny)
    if grid isa ImmersedBoundaryGrid && hasproperty(grid.immersed_boundary, :bottom_height)
        bh_obj = grid.immersed_boundary.bottom_height
        bh_raw = if bh_obj isa Oceananigans.Fields.Field
            Array(interior(bh_obj))
        else
            hx, hy = cpu_g.Hx, cpu_g.Hy
            raw_p = Array(parent(bh_obj))
            sz = size(raw_p)
            if sz[1] == nx && sz[2] == ny
                ndims(raw_p) == 3 ? raw_p[:, :, 1] : raw_p
            elseif sz[1] == nx + 2 * hx && sz[2] == ny + 2 * hy
                ndims(raw_p) == 3 ?
                    raw_p[(1 + hx):(nx + hx), (1 + hy):(ny + hy), 1] :
                    raw_p[(1 + hx):(nx + hx), (1 + hy):(ny + hy)]
            else
                error(
                    "bottom_height parent has size $(sz); expected ($(nx), $(ny)) " *
                    "(interior) or ($(nx + 2 * hx), $(ny + 2 * hy)) (interior plus " *
                    "halo ($(hx), $(hy))) for a grid of size ($(nx), $(ny))."
                )
            end
        end
        bh = ndims(bh_raw) == 3 ? bh_raw[:, :, 1] : bh_raw
        for j in 1:ny, i in 1:nx
            b = Float64(bh[i, j])
            if !isfinite(b) || b >= 0.0
                wet[i, j, :] .= false
                k_bot[i, j] = 0
            else
                kb = 0
                for k in 1:nz
                    if zc[k] >= b
                        kb == 0 && (kb = k)
                    else
                        wet[i, j, k] = false
                    end
                end
                k_bot[i, j] = kb
            end
        end
    end
    return (cpu_g = cpu_g, zc = zc, wet = wet, k_bot = k_bot)
end

"""
    build_gridded_observation_nudging(
        grid, obs;
        tracer_name = :T,
        tau = 86400.0,
        B = 1.0,
        R = 1.0,
        horizontal_radius_m = 25_000.0,
        vertical_radius_m = 15.0,
        time_window_seconds = 15 * 86400.0,
        time_sigma_seconds = 7 * 86400.0,
        projection = nothing,
        clamp_to_bottom = nothing,
        vmin = -5.0,
        vmax = 40.0
    ) -> Union{Nothing, NamedTuple}

Build a GPU-fast `GriddedObservationNudging` forcing and its `GriddedObservationUpdater`
for `tracer_name` (`:T` or `:S`). `clamp_to_bottom` may be `nothing`, a `Bool`, or
a `BitVector`/`Vector{Bool}` marking bottom-anchored observations that should snap
to the deepest wet model cell `k_bot[i, j]`.
Returns `nothing` when no valid observations fall inside the grid.

Coordinates follow the grid: `obs.lon`/`obs.lat` are degrees on a
`LatitudeLongitudeGrid` and metres on a planar grid. On a planar grid a planar
`projection` converts lon/lat observations into the model frame; without one they
are taken as already being in model coordinates.

Every Gaussian kernel is truncated at three e-folding scales, and weights below
`1e-4` are dropped. The vertical kernel uses the actual (stretched) cell-centre
spacing in metres, so `vertical_radius_m` is a physical length at every level.
`time_window_seconds` is widened to `3 * time_sigma_seconds` with a warning when
it would truncate the temporal kernel sooner.
"""
function build_gridded_observation_nudging(
    grid,
    obs;
    tracer_name::Symbol = :T,
    tau::Real = 86400.0,
    B::Real = 1.0,
    R::Real = 1.0,
    horizontal_radius_m::Real = 25_000.0,
    vertical_radius_m::Real = 15.0,
    time_window_seconds::Real = 15.0 * 86400.0,
    time_sigma_seconds::Real = 7.0 * 86400.0,
    projection = nothing,
    clamp_to_bottom = nothing,
    vmin::Real = -5.0,
    vmax::Real = 40.0
)
    tau > 0 || throw(ArgumentError("tau must be positive, got $(tau)."))
    (B > 0 && R >= 0) || throw(ArgumentError("Require B > 0 and R >= 0, got B=$(B), R=$(R)."))
    isempty(obs.lon) && return nothing

    info = _build_wet_mask_and_bottom_k(grid)
    cpu_g = info.cpu_g
    zc = info.zc
    wet = info.wet
    k_bot = info.k_bot
    nx, ny, nz = size(cpu_g)

    xc = Float64[Oceananigans.Grids.xnode(i, 1, 1, cpu_g, Center(), Center(), Center()) for i in 1:nx]
    yc = Float64[Oceananigans.Grids.ynode(1, j, 1, cpu_g, Center(), Center(), Center()) for j in 1:ny]
    dx_m = nx > 1 ? abs(xc[end] - xc[1]) / (nx - 1) : 2000.0
    dy_m = ny > 1 ? abs(yc[end] - yc[1]) / (ny - 1) : 2000.0
    # The coordinate mode follows the grid, not the projection argument: a
    # RectilinearGrid is metric even when no projection was supplied.
    grid_is_geographic = cpu_g isa LatitudeLongitudeGrid
    if grid_is_geographic
        mean_lat = 0.5 * (yc[1] + yc[end])
        abs(mean_lat) <= 90.0 || error(
            "Latitude axis spans $(yc[1]) to $(yc[end]) degrees, outside [-90, 90]; " *
            "the grid does not look geographic."
        )
        dx_m *= 111_194.9 * cosd(mean_lat)
        dy_m *= 111_194.9
    end
    dz_min = nz > 1 ? minimum(abs.(diff(zc))) : 15.0
    dz_min > 0.0 || error("Vertical cell centres are not strictly separated: $(zc).")

    mask = qc_observations(obs.value; vmin = vmin, vmax = vmax)
    obs_i = Int32[]
    obs_j = Int32[]
    obs_k = Int32[]
    obs_t = Float64[]
    obs_val = Float64[]

    x_lo, x_hi = min(xc[1], xc[end]), max(xc[1], xc[end])
    y_lo, y_hi = min(yc[1], yc[end]), max(yc[1], yc[end])

    for n in eachindex(mask)
        mask[n] || continue
        lo = Float64(obs.lon[n])
        la = Float64(obs.lat[n])
        t_n = Float64(obs.time[n])
        d_n = Float64(obs.depth[n])
        v_n = Float64(obs.value[n])
        (isfinite(lo) && isfinite(la) && isfinite(t_n) && isfinite(d_n) && isfinite(v_n)) || continue

        px, py = if grid_is_geographic
            (lo, la)
        elseif projection !== nothing && is_planar(projection)
            project_forward(projection, lo, la)
        else
            # Already in the planar grid's own metric coordinates.
            (lo, la)
        end
        (x_lo <= px <= x_hi && y_lo <= py <= y_hi) || continue

        ii = clamp(round(Int, (px - xc[1]) / max((xc[end] - xc[1]) / max(nx - 1, 1), 1e-12)) + 1, 1, nx)
        jj = clamp(round(Int, (py - yc[1]) / max((yc[end] - yc[1]) / max(ny - 1, 1), 1e-12)) + 1, 1, ny)
        kb = k_bot[ii, jj]
        kb > 0 || continue

        is_bot_obs = clamp_to_bottom isa AbstractVector ? Bool(clamp_to_bottom[n]) :
                     (clamp_to_bottom === true)
        kk = if is_bot_obs
            kb
        else
            z_obs = d_n > 0.0 ? -d_n : d_n
            k_near = argmin(abs.(zc .- z_obs))
            max(k_near, kb)
        end
        wet[ii, jj, kk] || continue

        push!(obs_i, Int32(ii))
        push!(obs_j, Int32(jj))
        push!(obs_k, Int32(kk))
        push!(obs_t, t_n)
        push!(obs_val, v_n)
    end
    isempty(obs_t) && return nothing

    # Sort by time so each daily update slices the active window in O(log N)
    perm = sortperm(obs_t)
    obs_i = obs_i[perm]
    obs_j = obs_j[perm]
    obs_k = obs_k[perm]
    obs_t = obs_t[perm]
    obs_val = obs_val[perm]

    target_field = CenterField(grid, Float32)
    weight_field = CenterField(grid, Float32)
    set!(target_field, 0.0f0)
    set!(weight_field, 0.0f0)

    L_z = max(Float64(vertical_radius_m), 1e-6)
    lh_cells_x = max(1.0, Float64(horizontal_radius_m) / max(dx_m, 1.0))
    lh_cells_y = max(1.0, Float64(horizontal_radius_m) / max(dy_m, 1.0))
    sigma_t = max(Float64(time_sigma_seconds), 1.0)
    t_window = Float64(time_window_seconds)
    t_cutoff = 3.0 * sigma_t
    if t_window < t_cutoff
        @warn "build_gridded_observation_nudging: time_window_seconds=$(t_window) " *
              "truncates the temporal Gaussian at $(round(t_window / sigma_t, digits = 2))σ; " *
              "widening to 3σ = $(t_cutoff) s. All kernels are truncated at 3σ."
        t_window = t_cutoff
    end

    updater = GriddedObservationUpdater(
        tracer_name,
        target_field,
        weight_field,
        obs_i,
        obs_j,
        obs_k,
        obs_t,
        obs_val,
        wet,
        nx,
        ny,
        nz,
        min(nx, ceil(Int, 3.0 * lh_cells_x)),
        min(ny, ceil(Int, 3.0 * lh_cells_y)),
        min(nz, max(1, ceil(Int, 3.0 * L_z / dz_min))),
        zc,
        0.5 / (lh_cells_x^2),
        0.5 / (lh_cells_y^2),
        0.5 / (L_z^2),
        t_window,
        0.5 / (sigma_t^2),
        Float64(R) / Float64(B),
        -Inf,
        false
    )

    functor = GriddedObservationNudging{tracer_name, typeof(target_field)}(
        target_field, weight_field, Float32(1.0 / Float64(tau))
    )
    forcing = Forcing(functor; discrete_form = true)
    return (forcing = forcing, updater = updater, n_obs = length(obs_t))
end

"""
    update_observation_nudging!(sim)

Refresh all `GriddedObservationUpdater` target and weight fields attached to
`sim.model` for `sim.model.clock.time`. Super-obs records within the active
temporal window, spreads them across wet neighbors with a Gaussian kernel, and
uploads `Float32` target/weight arrays to the model architecture.
"""
function update_observation_nudging!(sim)
    model = sim.model
    updaters = get(_MODEL_OBS_UPDATERS, model, nothing)
    (isnothing(updaters) || isempty(updaters)) && return nothing
    t_now = Float64(model.clock.time)

    for u in updaters
        if isfinite(u.last_update_time) && abs(t_now - u.last_update_time) < 1.0
            continue
        end
        idx_lo = searchsortedfirst(u.obs_t, t_now - u.time_window)
        idx_hi = searchsortedlast(u.obs_t, t_now + u.time_window)
        if idx_lo > idx_hi
            if u.currently_nonzero
                set!(u.weight_field, 0.0f0)
                u.currently_nonzero = false
            end
            u.last_update_time = t_now
            continue
        end

        # 1. Super-ob active observations onto unique (i, j, k) cells
        cell_num = Dict{Tuple{Int, Int, Int}, Float64}()
        cell_den = Dict{Tuple{Int, Int, Int}, Float64}()
        @inbounds for idx in idx_lo:idx_hi
            dt = u.obs_t[idx] - t_now
            wt = exp(-dt * dt * u.inv_2st2)
            wt < 1e-4 && continue
            key = (Int(u.obs_i[idx]), Int(u.obs_j[idx]), Int(u.obs_k[idx]))
            cell_num[key] = get(cell_num, key, 0.0) + wt * u.obs_val[idx]
            cell_den[key] = get(cell_den, key, 0.0) + wt
        end

        if isempty(cell_num)
            if u.currently_nonzero
                set!(u.weight_field, 0.0f0)
                u.currently_nonzero = false
            end
            u.last_update_time = t_now
            continue
        end

        # 2. Spread super-obs across wet neighbors with Gaussian kernel
        num_arr = zeros(Float32, u.nx, u.ny, u.nz)
        den_arr = zeros(Float32, u.nx, u.ny, u.nz)
        for (key, n_val) in cell_num
            ic, jc, kc = key
            d_val = cell_den[key]
            super_val = n_val / d_val
            # Cap per-cell temporal weight at 1.0 so dense casts do not overwhelm sparse ones
            w_cell = min(1.0, d_val)
            i1 = max(1, ic - u.r_cells_x); i2 = min(u.nx, ic + u.r_cells_x)
            j1 = max(1, jc - u.r_cells_y); j2 = min(u.ny, jc + u.r_cells_y)
            k1 = max(1, kc - u.r_cells_z); k2 = min(u.nz, kc + u.r_cells_z)
            z_cut = 3.0 * sqrt(0.5 / u.inv_2lz2)
            @inbounds for k in k1:k2
                # Distance in metres between the two cell centres: the vertical
                # grid is stretched, so one index step is not one length scale.
                dz = u.zc[k] - u.zc[kc]
                abs(dz) <= z_cut || continue
                wz = exp(-dz * dz * u.inv_2lz2)
                for j in j1:j2
                    dj = j - jc
                    wy = wz * exp(-dj * dj * u.inv_2lh2_y)
                    for i in i1:i2
                        u.wet_mask[i, j, k] || continue
                        di = i - ic
                        w = Float32(w_cell * wy * exp(-di * di * u.inv_2lh2_x))
                        w < 1.0f-4 && continue
                        num_arr[i, j, k] += w * Float32(super_val)
                        den_arr[i, j, k] += w
                    end
                end
            end
        end

        tgt_arr = zeros(Float32, u.nx, u.ny, u.nz)
        wgt_arr = zeros(Float32, u.nx, u.ny, u.nz)
        rb = Float32(u.r_over_b)
        @inbounds for idx in eachindex(den_arr)
            d = den_arr[idx]
            if d > 1.0f-4
                tgt_arr[idx] = num_arr[idx] / d
                wgt_arr[idx] = min(1.0f0, d / (d + rb))
            end
        end

        set!(u.target_field, tgt_arr)
        set!(u.weight_field, wgt_arr)
        u.currently_nonzero = true
        u.last_update_time = t_now
    end
    return nothing
end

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

    woa_dir = TethysClimateData.store_path("woa23")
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
                TethysClimateData.resolved_cache_path(key, opts.output_dir)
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
        shared_root = TethysClimateData.store_root(),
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
