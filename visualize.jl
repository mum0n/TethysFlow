#!/usr/bin/env julia
"""
    visualize.jl

Standalone visualization CLI for TethysFlow `hydrodynamics.zarr` stores.
Supports variable animation (`animate` mode) and regional temperature
assessment (`assessment` mode) without loading `Oceananigans`.

Usage:
    julia --project=. visualize.jl [mode] [options] [positional_args...]

Modes:
    animate      Render an MP4 animation of a hydrodynamic variable (default).
    assessment   Render surface, bottom, stratification, and timeseries PNGs.
    all          Run both assessment and animation outputs.
"""

using CairoMakie
using Dates
using Statistics
using Tethys
using Tethys: TethysBathy

const SUPPORTED_VARIABLES = (
    :temperature,
    :salinity,
    :u,
    :v,
    :w,
    :speed,
    :flow,
)

"""
    usage()

Print command-line usage instructions for `visualize.jl`.
"""
function usage()
    println("""
Usage:
    julia --project=. visualize.jl [animate|assessment|all] [options]
    julia --project=. visualize.jl [variable] [depth|bottom] [store] [interval_days]

Modes:
    animate                   Animate a 2D hydrodynamic slice to MP4 (default).
    assessment                Render static temperature and stratification PNGs.
    all                       Run both assessment and animate modes.

Options:
    --mode=MODE               Explicitly select mode: animate, assessment, or all.
    --variable=VAR            Variable to animate: temperature, salinity, u, v, w,
                              speed, or flow (default: temperature).
    --depth=METERS            Target depth in meters (positive downward, or
                              negative z-coordinate; default: surface).
    --bottom                  Extract the deepest wet cell at each (x, y) point.
    --crs=PROJ                Map projection: lambert (default) or utm20.
    --store=PATH              Path to hydrodynamics.zarr store.
    --interval-days=DAYS      Minimum days between animation frames (default: 1.0).
    --fps=FPS                 Animation frame rate in frames per second (default: 1).
    --output-dir=DIR          Directory for output files (default: <store_dir>/outputs).
    -h, --help                Show this help message and exit.
""")
    return nothing
end

function _default_hydrodynamics_store()
    try
        p = Tethys.lakehouse_dir("TethysFlow", "scotian_shelf", "hydrodynamics.zarr")
        return String(p)
    catch
        return joinpath("..", "lakehouse", "TethysFlow", "scotian_shelf", "hydrodynamics.zarr")
    end
end

function parse_variable(raw::AbstractString)
    s = Symbol(lowercase(strip(raw)))
    s in SUPPORTED_VARIABLES || error(
        "Unsupported variable '$raw'. Choose from: " *
        join(string.(SUPPORTED_VARIABLES), ", ")
    )
    return s
end

function parse_depth(raw::AbstractString)
    s = lowercase(strip(raw))
    if s in ("bottom", "bot", "seabed")
        return (nothing, true)
    elseif s in ("surface", "surf")
        return (nothing, false)
    end
    val = tryparse(Float64, s)
    val === nothing && error("Invalid depth '$raw'. Provide a number (m) or 'bottom'.")
    isfinite(val) || error("Depth must be finite, got '$raw'.")
    return (val, false)
end

function _store_interval_count(ds)
    haskey(ds.coords, :time) || return 0
    times = collect(ds.coords[:time].data)
    isempty(times) && return 0
    # One rule for a written slot, shared with the driver's `_count_written_intervals`:
    # finite, non-negative, not the 1-based index placeholder of an untouched template,
    # and strictly later than the previous written slot. A DateTime axis is compared in
    # seconds since the Unix epoch, where the numeric placeholder `Float64(i)` is the
    # DateTime `1970-01-01 + i s`.
    t_vals = eltype(times) <: DateTime ?
        Float64.(Dates.datetime2unix.(times)) : Float64.(times)
    n = 0
    prev = -Inf
    for i in eachindex(t_vals)
        t = t_vals[i]
        (isfinite(t) && t >= 0.0 && t != Float64(i) && t > prev) || break
        n = i
        prev = t
    end
    return n
end

function _extract_bathymetry(ds, nx::Int, ny::Int)
    if haskey(ds.variables, "bathymetry")
        mat = Float64.(Array(ds.variables["bathymetry"].data))
        size(mat) == (nx, ny) || error(
            "Store bathymetry has shape $(size(mat)), expected $(nx)×$(ny).")
        return mat
    elseif haskey(ds.attrs, "bottom_height")
        bh = Float64.(collect(ds.attrs["bottom_height"]))
        isempty(bh) && return nothing
        shp = haskey(ds.attrs, "bottom_height_shape") ?
              Int.(collect(ds.attrs["bottom_height_shape"])) : [nx, ny]
        length(bh) == shp[1] * shp[2] || error(
            "Store bottom_height has $(length(bh)) values for declared shape $(shp).")
        return reshape(bh, shp[1], shp[2])
    end
    # No seabed is not a flat sea floor: a constant sentinel carries no bathymetric
    # information, and masking against one would treat every point as wet ocean.
    # Callers receive `nothing` and draw without seabed masking.
    return nothing
end

function _load_coastline(store_path::AbstractString)
    run_parquet = joinpath(dirname(store_path), "inputs", "coastline.parquet")
    if isfile(run_parquet)
        return Tethys.load_coastline_polygons(run_parquet)
    end
    # `load_coastline_polygons` reads GeoParquet only; a `.geojson` path is not a
    # coastline this reader can open.
    sibling_parquet = joinpath(dirname(dirname(store_path)), "coastline.parquet")
    if isfile(sibling_parquet)
        return Tethys.load_coastline_polygons(sibling_parquet)
    end
    # The region's bundled rings: the same offline fallback the package code uses.
    return TethysBathy.bundled_coastline()
end

function _filter_coastline_bbox(polys, lon_min::Real, lon_max::Real, lat_min::Real, lat_max::Real)
    polys === nothing && return NamedTuple[]
    out = NamedTuple[]
    for poly in polys
        if poly isa NamedTuple && hasproperty(poly, :lons) && hasproperty(poly, :lats) && !isempty(poly.lons)
            p_xmin, p_xmax = extrema(poly.lons)
            p_ymin, p_ymax = extrema(poly.lats)
            if p_xmax >= lon_min && p_xmin <= lon_max && p_ymax >= lat_min && p_ymin <= lat_max
                push!(out, poly)
            end
        end
    end
    return out
end

function _project_coastline_km(polys, proj)
    segs = Tuple{Vector{Float64}, Vector{Float64}}[]
    for poly in polys
        (hasproperty(poly, :lons) && hasproperty(poly, :lats)) || continue
        n = length(poly.lons)
        n >= 2 || continue
        xs = Vector{Float64}(undef, n)
        ys = Vector{Float64}(undef, n)
        for k in 1:n
            x_m, y_m = Tethys.project_forward(proj, Float64(poly.lons[k]), Float64(poly.lats[k]))
            xs[k] = x_m * 1e-3
            ys[k] = y_m * 1e-3
        end
        push!(segs, (xs, ys))
    end
    return segs
end

function _draw_projected_coastline!(ax, segs)
    for (xs, ys) in segs
        lines!(ax, xs, ys; color = (:black, 0.75), linewidth = 0.85)
    end
    return nothing
end

function _build_projection(crs_opt::Symbol, ds)
    lon_c = Float64(get(ds.attrs, "lon_center", -61.5))
    lat_c = Float64(get(ds.attrs, "lat_center", 45.95))
    if crs_opt === :utm20
        return Tethys.build_projection(;
            projection = "utm", zone = 20, lon_center = lon_c, lat_center = lat_c
        ), "Eastings (km, UTM 20N)", "Northings (km, UTM 20N)"
    else
        rot = Float64(get(ds.attrs, "rotation_deg", 24.5))
        lat1 = Float64(get(ds.attrs, "projection_lat1", 42.5))
        lat2 = Float64(get(ds.attrs, "projection_lat2", 48.5))
        return Tethys.build_projection(;
            projection = "lambert",
            lon_center = lon_c, lat_center = lat_c,
            lat_1 = lat1, lat_2 = lat2, rotation_deg = rot
        ), "Along-Shelf X (km, LCC)", "Cross-Shelf Y (km, LCC)"
    end
end

struct ProjectedGridMap
    x_km::Vector{Float64}
    y_km::Vector{Float64}
    i0::Matrix{Int}
    j0::Matrix{Int}
    wx::Matrix{Float64}
    wy::Matrix{Float64}
    valid::BitMatrix
    land::BitMatrix
    k_bot::Matrix{Int}
end

function _build_projected_map(
    lons_geo::Vector{Float64},
    lats_geo::Vector{Float64},
    depths::Vector{Float64},
    bathy::Union{Nothing, Matrix{Float64}},
    sample_3d::Array{Float64, 3},
    proj,
    closed_polys;
    target_nx::Int = 440,
    target_ny::Int = 280,
)
    nx_g = length(lons_geo)
    ny_g = length(lats_geo)
    nz = length(depths)

    # Compute tight projected bounding box of finite ocean points in sample_3d
    x_lo, x_hi = Inf, -Inf
    y_lo, y_hi = Inf, -Inf
    k_surf = argmin(abs.(depths))
    for j in 1:ny_g, i in 1:nx_g
        any(k -> isfinite(sample_3d[i, j, k]), 1:nz) || continue
        if bathy !== nothing
            b = bathy[i, j]
            (!isfinite(b) || b >= 0.0) && continue
        end
        xm, ym = Tethys.project_forward(proj, lons_geo[i], lats_geo[j])
        xk, yk = xm * 1e-3, ym * 1e-3
        xk < x_lo && (x_lo = xk)
        xk > x_hi && (x_hi = xk)
        yk < y_lo && (y_lo = yk)
        yk > y_hi && (y_hi = yk)
    end
    isfinite(x_lo) || error("No finite ocean points found in Zarr store.")

    # Slight 1% inset to trim jagged rotated corners while keeping full shelf
    dx_span = x_hi - x_lo
    dy_span = y_hi - y_lo
    x_km = collect(range(x_lo + 0.01 * dx_span, x_hi - 0.01 * dx_span; length = target_nx))
    y_km = collect(range(y_lo + 0.01 * dy_span, y_hi - 0.01 * dy_span; length = target_ny))

    i0 = zeros(Int, target_nx, target_ny)
    j0 = zeros(Int, target_nx, target_ny)
    wx = zeros(Float64, target_nx, target_ny)
    wy = zeros(Float64, target_nx, target_ny)
    valid = falses(target_nx, target_ny)
    land = falses(target_nx, target_ny)

    lon_min, lon_max = lons_geo[1], lons_geo[end]
    lat_min, lat_max = lats_geo[1], lats_geo[end]
    dlon = (lon_max - lon_min) / (nx_g - 1)
    dlat = (lat_max - lat_min) / (ny_g - 1)

    for jj in 1:target_ny, ii in 1:target_nx
        lon, lat = Tethys.project_inverse(proj, x_km[ii] * 1e3, y_km[jj] * 1e3)
        if lon < lon_min || lon >= lon_max || lat < lat_min || lat >= lat_max
            continue
        end
        fi = (lon - lon_min) / dlon + 1.0
        fj = (lat - lat_min) / dlat + 1.0
        ia = clamp(floor(Int, fi), 1, nx_g - 1)
        ja = clamp(floor(Int, fj), 1, ny_g - 1)
        i0[ii, jj] = ia
        j0[ii, jj] = ja
        wx[ii, jj] = fi - ia
        wy[ii, jj] = fj - ja
        valid[ii, jj] = true

        # Land check: bathymetry >= 0 at nearest wet/dry corners OR inside coastline
        # polygon. Without a seabed only the coastline can say where land is.
        on_poly = !isempty(closed_polys) && Tethys.is_point_on_land(lon, lat; coastline = closed_polys)
        if bathy !== nothing
            b_near = max(bathy[ia, ja], bathy[ia + 1, ja], bathy[ia, ja + 1], bathy[ia + 1, ja + 1])
            if !isfinite(b_near) || b_near >= 0.0 || on_poly
                land[ii, jj] = true
            end
        elseif on_poly
            land[ii, jj] = true
        end
    end

    # Precompute the deepest finite k index on the geographic grid. The store's
    # depth axis is the model's own, deepest first, but the deepest level is chosen
    # by z rather than by index, so either ordering gives the same answer. Without a
    # seabed there is no wet/dry test: the deepest finite value is the bottom.
    k_bot = zeros(Int, nx_g, ny_g)
    for j in 1:ny_g, i in 1:nx_g
        b = bathy === nothing ? -Inf : bathy[i, j]
        (bathy !== nothing && (!isfinite(b) || b >= 0.0)) && continue
        best_k = 0
        best_z = Inf
        for k in 1:nz
            isfinite(sample_3d[i, j, k]) || continue
            z_k = depths[k] > 0 ? -depths[k] : depths[k]
            if z_k >= b && z_k < best_z
                best_z = z_k
                best_k = k
            end
        end
        k_bot[i, j] = best_k
    end

    return ProjectedGridMap(x_km, y_km, i0, j0, wx, wy, valid, land, k_bot)
end

function _slice_and_project(
    arr3d::AbstractArray{<:Real, 3},
    pmap::ProjectedGridMap,
    depths::Vector{Float64},
    bathy::Union{Nothing, Matrix{Float64}},
    k_fixed::Int,
    is_bottom::Bool
)::Matrix{Float64}
    nx_g, ny_g, _ = size(arr3d)
    geo2d = fill(NaN, nx_g, ny_g)
    if is_bottom
        @inbounds for j in 1:ny_g, i in 1:nx_g
            kb = pmap.k_bot[i, j]
            kb > 0 && (geo2d[i, j] = Float64(arr3d[i, j, kb]))
        end
    else
        z_neg = depths[k_fixed] > 0 ? -depths[k_fixed] : depths[k_fixed]
        @inbounds for j in 1:ny_g, i in 1:nx_g
            b = bathy === nothing ? -Inf : bathy[i, j]
            if (bathy === nothing || (isfinite(b) && b < 0.0)) && z_neg > b
                v = Float64(arr3d[i, j, k_fixed])
                isfinite(v) && (geo2d[i, j] = v)
            end
        end
    end

    nx_p, ny_p = length(pmap.x_km), length(pmap.y_km)
    out = fill(NaN, nx_p, ny_p)
    @inbounds for jj in 1:ny_p, ii in 1:nx_p
        (!pmap.valid[ii, jj] || pmap.land[ii, jj]) && continue
        ia = pmap.i0[ii, jj]
        ja = pmap.j0[ii, jj]
        v00 = geo2d[ia, ja]
        v10 = geo2d[ia + 1, ja]
        v01 = geo2d[ia, ja + 1]
        v11 = geo2d[ia + 1, ja + 1]
        if isfinite(v00) && isfinite(v10) && isfinite(v01) && isfinite(v11)
            tx = pmap.wx[ii, jj]
            ty = pmap.wy[ii, jj]
            out[ii, jj] = (1 - tx) * (1 - ty) * v00 +
                          tx * (1 - ty) * v10 +
                          (1 - tx) * ty * v01 +
                          tx * ty * v11
        end
    end
    return out
end

function _nan_extrema(mat::AbstractArray{<:Real})
    lo = Inf
    hi = -Inf
    any_valid = false
    for v in mat
        fv = Float64(v)
        if isfinite(fv)
            any_valid = true
            fv < lo && (lo = fv)
            fv > hi && (hi = fv)
        end
    end
    return any_valid ? (lo, hi) : nothing
end

function _variable_spec(var_sym::Symbol)
    if var_sym === :temperature
        return ("Temperature", "°C", :thermal, false, "T")
    elseif var_sym === :salinity
        return ("Salinity", "PSU", :haline, false, "S")
    elseif var_sym === :u
        return ("Zonal Velocity (u)", "m s⁻¹", :balance, true, "u")
    elseif var_sym === :v
        return ("Meridional Velocity (v)", "m s⁻¹", :balance, true, "v")
    elseif var_sym === :w
        return ("Vertical Velocity (w)", "m s⁻¹", :balance, true, "w")
    elseif var_sym === :speed || var_sym === :flow
        return ("Current Speed", "m s⁻¹", :viridis, false, "u")
    end
    error("Unknown variable symbol: $var_sym")
end

function _resolve_depth_index(zs::AbstractVector{<:Real}, target_depth::Real)
    t = abs(Float64(target_depth))
    best_k = 1
    best_diff = Inf
    for k in eachindex(zs)
        d = abs(abs(Float64(zs[k])) - t)
        if d < best_diff
            best_diff = d
            best_k = k
        end
    end
    return best_k
end

function _sample_time_indices(times, n_written::Int, interval_days::Float64)
    n_written < 1 && error("No written time intervals found in store.")
    interval_days <= 0.0 && return collect(1:n_written)
    selected = Int[1]
    last_t = times[1]
    for i in 2:n_written
        dt_days = if times[i] isa DateTime && last_t isa DateTime
            Dates.value(times[i] - last_t) / 86_400_000.0
        else
            Float64(times[i] - last_t) / 86_400.0
        end
        if dt_days >= interval_days
            push!(selected, i)
            last_t = times[i]
        end
    end
    selected[end] != n_written && push!(selected, n_written)
    return selected
end

function _format_timestamp(t)
    t isa DateTime && return Dates.format(t, "yyyy-mm-dd HH:MM")
    days = round(Float64(t) / 86_400.0; digits = 2)
    return "Day $days"
end

function _read_projected_frame(ds, var_sym::Symbol, idx::Int, pmap::ProjectedGridMap,
                               depths::Vector{Float64},
                               bathy::Union{Nothing, Matrix{Float64}},
                               k_fixed::Int, is_bottom::Bool)
    if var_sym === :speed || var_sym === :flow
        u_raw = ds.variables["u"].data[:, :, :, idx]
        v_raw = ds.variables["v"].data[:, :, :, idx]
        u_p = _slice_and_project(u_raw, pmap, depths, bathy, k_fixed, is_bottom)
        v_p = _slice_and_project(v_raw, pmap, depths, bathy, k_fixed, is_bottom)
        spd = hypot.(u_p, v_p)
        return (spd, u_p, v_p)
    else
        _, _, _, _, vname = _variable_spec(var_sym)
        raw = ds.variables[vname].data[:, :, :, idx]
        f_p = _slice_and_project(raw, pmap, depths, bathy, k_fixed, is_bottom)
        return (f_p, nothing, nothing)
    end
end

function _prepare_context(store_path::AbstractString, crs_opt::Symbol)
    isdir(store_path) || error("Hydrodynamics store not found: $store_path")
    ds = Tethys.load_dataset(store_path; backend = :zarr)
    n_written = _store_interval_count(ds)
    n_written >= 1 || error("Store contains 0 written intervals: $store_path")

    lons = Float64.(collect(ds.coords[:lon].data))
    lats = Float64.(collect(ds.coords[:lat].data))
    depths = Float64.(collect(ds.coords[:depth].data))
    times = collect(ds.coords[:time].data)[1:n_written]
    bathy = _extract_bathymetry(ds, length(lons), length(lats))

    sample_var = haskey(ds.variables, "T") ? "T" : first(keys(ds.variables))
    sample_3d = Float64.(ds.variables[sample_var].data[:, :, :, 1])

    raw_coast = _load_coastline(store_path)
    domain_polys = _filter_coastline_bbox(raw_coast, lons[1], lons[end], lats[1], lats[end])
    closed_polys = filter(p -> length(p.lons) >= 3 && p.lons[1] == p.lons[end] && p.lats[1] == p.lats[end], domain_polys)

    proj, xlabel, ylabel = _build_projection(crs_opt, ds)
    pmap = _build_projected_map(lons, lats, depths, bathy, sample_3d, proj, closed_polys)
    coast_segs = _project_coastline_km(domain_polys, proj)

    return (
        ds = ds, n_written = n_written, lons = lons, lats = lats,
        depths = depths, times = times, bathy = bathy,
        pmap = pmap, coast_segs = coast_segs, xlabel = xlabel, ylabel = ylabel
    )
end

"""
    run_animate(; store_path, output_dir, var_sym, target_depth, is_bottom,
                  interval_days, fps, crs)

Render a projected MP4 animation of `var_sym` across written time intervals in `store_path`.
"""
function run_animate(;
    store_path::AbstractString = _default_hydrodynamics_store(),
    output_dir::Union{Nothing,AbstractString} = nothing,
    var_sym::Symbol = :temperature,
    target_depth::Union{Nothing,Float64} = nothing,
    is_bottom::Bool = false,
    interval_days::Float64 = 1.0,
    fps::Int = 1,
    crs::Symbol = :lambert,
)
    fps >= 1 || error("FPS must be >= 1, got $fps.")
    interval_days >= 0.0 || error("interval_days must be >= 0, got $interval_days.")

    ctx = _prepare_context(store_path, crs)
    indices = _sample_time_indices(ctx.times, ctx.n_written, interval_days)
    k_fixed = is_bottom ? 0 : (target_depth === nothing ? argmin(abs.(ctx.depths)) : _resolve_depth_index(ctx.depths, target_depth))
    depth_label = is_bottom ? "bottom" : string(round(abs(ctx.depths[k_fixed]); digits = 1), " m")

    sample_stride = max(1, fld(length(indices), 12))
    sample_idx = indices[1:sample_stride:end]
    lo_global = Inf
    hi_global = -Inf
    label, units, cmap, is_div, _ = _variable_spec(var_sym)

    field0, u0, v0 = _read_projected_frame(
        ctx.ds, var_sym, indices[1], ctx.pmap, ctx.depths, ctx.bathy, k_fixed, is_bottom
    )
    for idx in sample_idx
        fi, _, _ = _read_projected_frame(
            ctx.ds, var_sym, idx, ctx.pmap, ctx.depths, ctx.bathy, k_fixed, is_bottom
        )
        ext = _nan_extrema(fi)
        if ext !== nothing
            lo_global = min(lo_global, ext[1])
            hi_global = max(hi_global, ext[2])
        end
    end
    isfinite(lo_global) && isfinite(hi_global) || error("No finite values for $var_sym at $depth_label.")

    if is_bottom && var_sym === :temperature
        cmap = Reverse(:RdYlBu)
        colorrange = (-1.5, 10.0)
    elseif is_div
        m = max(abs(lo_global), abs(hi_global))
        m = m == 0.0 ? 1e-6 : m
        colorrange = (-m, m)
    else
        hi_global == lo_global && (hi_global = lo_global + 1e-6)
        colorrange = (lo_global, hi_global)
    end

    out_base = output_dir === nothing ? joinpath(dirname(store_path), "outputs") : String(output_dir)
    mkpath(out_base)
    depth_tag = is_bottom ? "bottom" : replace(depth_label, " " => "")
    out_mp4 = joinpath(out_base, "$(var_sym)_$(depth_tag)_animation.mp4")

    xs = ctx.pmap.x_km
    ys = ctx.pmap.y_km
    field_obs = Observable(field0)
    title_obs = Observable("$label ($depth_label) — $(_format_timestamp(ctx.times[indices[1]]))")

    fig = Figure(size = (1100, 720))
    ax = Axis(
        fig[1, 1];
        title = title_obs,
        xlabel = ctx.xlabel,
        ylabel = ctx.ylabel,
        aspect = DataAspect(),
    )
    hm = heatmap!(ax, xs, ys, field_obs; colormap = cmap, colorrange = colorrange, nan_color = :transparent)
    Colorbar(fig[1, 2], hm; label = "$label ($units)")
    _draw_projected_coastline!(ax, ctx.coast_segs)
    xlims!(ax, xs[1], xs[end])
    ylims!(ax, ys[1], ys[end])

    step_x = max(1, fld(length(xs), 28))
    step_y = max(1, fld(length(ys), 20))
    ix = 1:step_x:length(xs)
    iy = 1:step_y:length(ys)

    u_obs = nothing
    if var_sym === :flow
        pts = Point2f[Point2f(xs[i], ys[j]) for j in iy for i in ix]
        vecs0 = Vec2f[
            let uu = u0[i, j], vv = v0[i, j]
                (isfinite(uu) && isfinite(vv)) ? Vec2f(uu, vv) : Vec2f(0.0f0, 0.0f0)
            end for j in iy for i in ix
        ]
        vecs_obs = Observable(vecs0)
        if isdefined(CairoMakie, :arrows2d!)
            arrows2d!(ax, pts, vecs_obs; lengthscale = 20.0, color = (:white, 0.85))
        else
            arrows!(ax, pts, vecs_obs; lengthscale = 20.0, color = (:white, 0.85))
        end
        u_obs = vecs_obs
    end

    record(fig, out_mp4, indices; framerate = fps) do idx
        fi, ui, vi = _read_projected_frame(
            ctx.ds, var_sym, idx, ctx.pmap, ctx.depths, ctx.bathy, k_fixed, is_bottom
        )
        field_obs[] = fi
        title_obs[] = "$label ($depth_label) — $(_format_timestamp(ctx.times[idx]))"
        if var_sym === :flow && u_obs !== nothing
            u_obs[] = Vec2f[
                let uu = ui[i, j], vv = vi[i, j]
                    (isfinite(uu) && isfinite(vv)) ? Vec2f(uu, vv) : Vec2f(0.0f0, 0.0f0)
                end for j in iy for i in ix
            ]
        end
    end

    println("Saved animation to: $out_mp4")
    return out_mp4
end

function _save_temperature_map(
    out_path::AbstractString,
    xs::AbstractVector{<:Real},
    ys::AbstractVector{<:Real},
    mat::AbstractMatrix{<:Real},
    title_str::AbstractString,
    cb_label::AbstractString,
    cmap::Symbol,
    crange::Tuple{Float64,Float64},
    coast_segs,
    xlabel::AbstractString,
    ylabel::AbstractString,
)
    fig = Figure(size = (1000, 680))
    ax = Axis(fig[1, 1]; title = title_str, xlabel = xlabel, ylabel = ylabel, aspect = DataAspect())
    hm = heatmap!(ax, xs, ys, mat; colormap = cmap, colorrange = crange, nan_color = :transparent)
    _draw_projected_coastline!(ax, coast_segs)
    xlims!(ax, xs[1], xs[end])
    ylims!(ax, ys[1], ys[end])
    Colorbar(fig[1, 2], hm; label = cb_label)
    save(out_path, fig)
    return out_path
end

"""
    run_assessment(; store_path, output_dir, crs)

Render static surface temperature, bottom temperature, thermal stratification, and
regional time-series assessment PNGs from `store_path`.
"""
function run_assessment(;
    store_path::AbstractString = _default_hydrodynamics_store(),
    output_dir::Union{Nothing,AbstractString} = nothing,
    crs::Symbol = :lambert,
)
    ctx = _prepare_context(store_path, crs)
    out_base = output_dir === nothing ? joinpath(dirname(store_path), "outputs") : String(output_dir)
    mkpath(out_base)

    k_surf = argmin(abs.(ctx.depths))
    n = ctx.n_written
    t_surf, _, _ = _read_projected_frame(ctx.ds, :temperature, n, ctx.pmap, ctx.depths, ctx.bathy, k_surf, false)
    t_bot, _, _  = _read_projected_frame(ctx.ds, :temperature, n, ctx.pmap, ctx.depths, ctx.bathy, 0, true)
    delta_t = t_surf .- t_bot

    day_tag = if ctx.times[end] isa DateTime
        Dates.format(ctx.times[end], "yyyymmdd_HHMM")
    else
        "day" * string(round(Int, Float64(ctx.times[end]) / 86_400.0))
    end

    ext_surf = _nan_extrema(t_surf)
    ext_bot = _nan_extrema(t_bot)
    ext_dt = _nan_extrema(delta_t)
    ext_surf === nothing && error("No finite surface temperature values in latest slice.")
    ext_bot === nothing && error("No finite bottom temperature values in latest slice.")

    t_lo = min(ext_surf[1], ext_bot[1])
    t_hi = max(ext_surf[2], ext_bot[2])
    t_hi == t_lo && (t_hi = t_lo + 1e-6)
    dt_max = ext_dt === nothing ? 1.0 : max(abs(ext_dt[1]), abs(ext_dt[2]), 1e-6)

    p_surf = joinpath(out_base, "temperature_surface_$(day_tag).png")
    p_bot = joinpath(out_base, "temperature_bottom_$(day_tag).png")
    p_strat = joinpath(out_base, "temperature_stratification_$(day_tag).png")
    p_synth = joinpath(out_base, "scotian_shelf_temperature_assessment_$(day_tag).png")

    xs = ctx.pmap.x_km
    ys = ctx.pmap.y_km
    stamp = _format_timestamp(ctx.times[end])
    _save_temperature_map(p_surf, xs, ys, t_surf, "Surface Temperature — $stamp",
                          "Temperature (°C)", :thermal, (t_lo, t_hi), ctx.coast_segs, ctx.xlabel, ctx.ylabel)
    _save_temperature_map(p_bot, xs, ys, t_bot, "Bottom Temperature — $stamp",
                          "Temperature (°C)", :thermal, (t_lo, t_hi), ctx.coast_segs, ctx.xlabel, ctx.ylabel)
    _save_temperature_map(p_strat, xs, ys, delta_t, "Thermal Stratification (T_surf - T_bot) — $stamp",
                          "ΔT (°C)", :balance, (-dt_max, dt_max), ctx.coast_segs, ctx.xlabel, ctx.ylabel)

    stride = max(1, cld(n, 48))
    sample_idx = collect(1:stride:n)
    sample_idx[end] != n && push!(sample_idx, n)

    days_vec = Float64[]
    mean_surf = Float64[]
    mean_bot = Float64[]
    mean_dt = Float64[]
    t0 = ctx.times[1]
    for idx in sample_idx
        ts_i, _, _ = _read_projected_frame(ctx.ds, :temperature, idx, ctx.pmap, ctx.depths, ctx.bathy, k_surf, false)
        tb_i, _, _ = _read_projected_frame(ctx.ds, :temperature, idx, ctx.pmap, ctx.depths, ctx.bathy, 0, true)
        dt_i = ts_i .- tb_i
        d_day = if ctx.times[idx] isa DateTime && t0 isa DateTime
            Dates.value(ctx.times[idx] - t0) / 86_400_000.0
        else
            Float64(ctx.times[idx] - t0) / 86_400.0
        end
        push!(days_vec, d_day)
        push!(mean_surf, mean(filter(isfinite, ts_i)))
        push!(mean_bot, mean(filter(isfinite, tb_i)))
        push!(mean_dt, mean(filter(isfinite, dt_i)))
    end

    fig = Figure(size = (1400, 980))
    Label(fig[0, 1:4], "Scotian Shelf Temperature Assessment ($stamp)"; fontsize = 20, font = :bold)

    ax1 = Axis(fig[1, 1]; title = "Surface Temperature", xlabel = ctx.xlabel, ylabel = ctx.ylabel, aspect = DataAspect())
    hm1 = heatmap!(ax1, xs, ys, t_surf; colormap = :thermal, colorrange = (t_lo, t_hi), nan_color = :transparent)
    _draw_projected_coastline!(ax1, ctx.coast_segs)
    xlims!(ax1, xs[1], xs[end]); ylims!(ax1, ys[1], ys[end])
    Colorbar(fig[1, 2], hm1; label = "°C")

    ax2 = Axis(fig[1, 3]; title = "Bottom Temperature", xlabel = ctx.xlabel, ylabel = ctx.ylabel, aspect = DataAspect())
    hm2 = heatmap!(ax2, xs, ys, t_bot; colormap = :thermal, colorrange = (t_lo, t_hi), nan_color = :transparent)
    _draw_projected_coastline!(ax2, ctx.coast_segs)
    xlims!(ax2, xs[1], xs[end]); ylims!(ax2, ys[1], ys[end])
    Colorbar(fig[1, 4], hm2; label = "°C")

    ax3 = Axis(fig[2, 1]; title = "Stratification (ΔT)", xlabel = ctx.xlabel, ylabel = ctx.ylabel, aspect = DataAspect())
    hm3 = heatmap!(ax3, xs, ys, delta_t; colormap = :balance, colorrange = (-dt_max, dt_max), nan_color = :transparent)
    _draw_projected_coastline!(ax3, ctx.coast_segs)
    xlims!(ax3, xs[1], xs[end]); ylims!(ax3, ys[1], ys[end])
    Colorbar(fig[2, 2], hm3; label = "ΔT (°C)")

    ax4 = Axis(fig[2, 3:4]; title = "Regional Mean Temperature Evolution", xlabel = "Elapsed Time (days)", ylabel = "Temperature (°C)")
    lines!(ax4, days_vec, mean_surf; label = "Surface Mean", linewidth = 2.2)
    lines!(ax4, days_vec, mean_bot; label = "Bottom Mean", linewidth = 2.2)
    lines!(ax4, days_vec, mean_dt; label = "Mean ΔT", linestyle = :dash, linewidth = 1.8)
    axislegend(ax4; position = :rt)

    save(p_synth, fig)
    println("Saved temperature assessment figures to: $out_base")
    return (surface = p_surf, bottom = p_bot, stratification = p_strat, synthesis = p_synth)
end

function parse_cli(args::Vector{String})
    mode = :animate
    var_sym = :temperature
    target_depth = nothing
    is_bottom = false
    store_path = _default_hydrodynamics_store()
    interval_days = 1.0
    fps = 1
    output_dir = nothing
    crs = :lambert
    positional = String[]

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "-h" || arg == "--help"
            usage()
            return nothing
        elseif startswith(arg, "--mode=")
            m = Symbol(lowercase(strip(split(arg, "="; limit = 2)[2])))
            m in (:animate, :assessment, :all) || error("Invalid mode '$m'. Choose animate, assessment, or all.")
            mode = m
        elseif arg == "--mode" && i < length(args)
            i += 1
            m = Symbol(lowercase(strip(args[i])))
            m in (:animate, :assessment, :all) || error("Invalid mode '$m'. Choose animate, assessment, or all.")
            mode = m
        elseif startswith(arg, "--variable=")
            var_sym = parse_variable(split(arg, "="; limit = 2)[2])
        elseif arg == "--variable" && i < length(args)
            i += 1
            var_sym = parse_variable(args[i])
        elseif startswith(arg, "--depth=")
            target_depth, is_bottom = parse_depth(split(arg, "="; limit = 2)[2])
        elseif arg == "--depth" && i < length(args)
            i += 1
            target_depth, is_bottom = parse_depth(args[i])
        elseif arg == "--bottom"
            is_bottom = true
            target_depth = nothing
        elseif startswith(arg, "--crs=")
            c = Symbol(lowercase(strip(split(arg, "="; limit = 2)[2])))
            c in (:lambert, :utm20) || error("Invalid crs '$c'. Choose lambert or utm20.")
            crs = c
        elseif arg == "--crs" && i < length(args)
            i += 1
            c = Symbol(lowercase(strip(args[i])))
            c in (:lambert, :utm20) || error("Invalid crs '$c'. Choose lambert or utm20.")
            crs = c
        elseif startswith(arg, "--store=")
            store_path = String(split(arg, "="; limit = 2)[2])
        elseif arg == "--store" && i < length(args)
            i += 1
            store_path = String(args[i])
        elseif startswith(arg, "--interval-days=")
            interval_days = parse(Float64, split(arg, "="; limit = 2)[2])
        elseif arg == "--interval-days" && i < length(args)
            i += 1
            interval_days = parse(Float64, args[i])
        elseif startswith(arg, "--fps=")
            fps = parse(Int, split(arg, "="; limit = 2)[2])
        elseif arg == "--fps" && i < length(args)
            i += 1
            fps = parse(Int, args[i])
        elseif startswith(arg, "--output-dir=")
            output_dir = String(split(arg, "="; limit = 2)[2])
        elseif arg == "--output-dir" && i < length(args)
            i += 1
            output_dir = String(args[i])
        elseif startswith(arg, "-")
            error("Unknown option: $arg. Run with --help for usage.")
        else
            push!(positional, arg)
        end
        i += 1
    end

    if !isempty(positional)
        first_lc = lowercase(strip(positional[1]))
        if first_lc in ("animate", "assessment", "all")
            mode = Symbol(first_lc)
            positional = positional[2:end]
        end
    end

    length(positional) >= 1 && (var_sym = parse_variable(positional[1]))
    length(positional) >= 2 && ((target_depth, is_bottom) = parse_depth(positional[2]))
    length(positional) >= 3 && (store_path = String(positional[3]))
    length(positional) >= 4 && (interval_days = parse(Float64, positional[4]))
    length(positional) > 4 && error("Too many positional arguments. Run with --help for usage.")

    return (
        mode = mode,
        var_sym = var_sym,
        target_depth = target_depth,
        is_bottom = is_bottom,
        store_path = store_path,
        interval_days = interval_days,
        fps = fps,
        output_dir = output_dir,
        crs = crs,
    )
end

function main()
    opts = parse_cli(ARGS)
    opts === nothing && return nothing

    if opts.mode === :assessment || opts.mode === :all
        run_assessment(; store_path = opts.store_path, output_dir = opts.output_dir, crs = opts.crs)
    end
    if opts.mode === :animate || opts.mode === :all
        run_animate(;
            store_path = opts.store_path,
            output_dir = opts.output_dir,
            var_sym = opts.var_sym,
            target_depth = opts.target_depth,
            is_bottom = opts.is_bottom,
            interval_days = opts.interval_days,
            fps = opts.fps,
            crs = opts.crs,
        )
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
