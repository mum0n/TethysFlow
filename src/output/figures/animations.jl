"""
    animations.jl

Hydrodynamic animations.

Field and dashboard animations.
"""

using CairoMakie
import CairoMakie: record
using Tethys

"""
    animate_hydrodynamic_field(
        hydrodynamics::Any;
        variable::Symbol = :speed,
        depth::Union{Nothing, Real, Symbol} = nothing,
        depth_level::Union{Nothing, Int} = nothing,
        time_indices::Union{Nothing, AbstractVector{Int}} = nothing,
        time_seconds_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
        n_frames::Union{Nothing, Int} = nothing,
    frame_interval_seconds::Union{Nothing, Real} = 86400.0,
        trajectories::Union{Nothing, NamedTuple} = nothing,
        bathymetry_data::Union{Nothing, NamedTuple} = nothing,
        title::Union{Nothing, AbstractString} = nothing,
        output_path::AbstractString = "outputs/hydrodynamic_animation.mp4",
        framerate::Int = 1,
        quiver_stride::Int = 3,
        colormap::Union{Nothing, Symbol} = nothing,
        show_trajectories::Bool = false,
        domain_lon::Tuple{<:Real, <:Real} = (-68.0, -57.0),
        domain_lat::Tuple{<:Real, <:Real} = (42.0, 47.0)
    ) -> String

Render and encode an animated video or GIF of time-varying hydrodynamic fields using
CairoMakie's native rendering engine and Oceananigans field output series.

# Mathematical Formulation
Horizontal current speed magnitude \$|\\\\\\\\\\\\\\boldsymbol{u}_h|\$:
```math
|\\\\\\\\\\\\\\boldsymbol{u}_h(x, y, z_k, t_m)| = \\\\\\\\\\\\\\sqrt{u^2(x, y, z_k, t_m) + v^2(x, y, z_k, t_m)}
```
Relative vertical vorticity \$\\\\\\\\\\\\\\zeta\$:
```math
\\\\\\\\\\\\\\zeta(x, y, z_k, t_m) = \\\\\\\\\\\\\\frac{\\\\\\\\\\\\\\partial v}{\\\\\\\\\\\\\\partial x} - \\\\\\\\\\\\\\frac{\\\\\\\\\\\\\\partial u}{\\\\\\\\\\\\\\partial y}
```
Temporal playback framerate and animation time step \$\\Delta t_{\\text{frame}}\$:
```math
t_m = t_0 + m \\cdot \\Delta t_{\\text{frame}}, \\quad
\\text{playback speed} = \\text{framerate} \\times \\Delta t_{\\text{frame}}
```

# Inputs
- `hydrodynamics`: JLD2 file path, Zarr storage connection, Oceananigans Model instance,
  or NamedTuple.
- `variable`: Target diagnostic variable to animate. Options:
  `:speed` / `:advection` (horizontal current speed |u_h|),
  `:temperature` / `:T` (seawater potential temperature),
  `:salinity` / `:S` (practical salinity),
  `:diffusion` / `:diffusivity` / `:kappa` (turbulent eddy diffusivity κ_v),
  `:viscosity` / `:nu` (turbulent eddy viscosity ν_v),
  `:stratification` / `:N2` (buoyancy frequency squared N²),
  `:density` / `:rho` (seawater potential density),
  `:vorticity` / `:zeta` (vertical relative vorticity ζ),
  `:elevation` / `:eta` / `:ssh` (sea surface height η),
  `:w` (vertical velocity).
- `depth`: Continuous target depth in meters (e.g. -2.5 for surface, -50.0 for CIL).
- `depth_level`: Vertical discrete grid index (default: the surface layer).
- `time_indices`: Optional vector of integer snapshot indices to animate.
- `time_seconds_range`: Optional time window `(t_start, t_end)` in seconds.
- `n_frames`: Optional maximum number of frames to render.
- `trajectories`: Optional Lagrangian particle tracking output from `track_larval_cohort`.
- `bathymetry_data`: Optional background bathymetry for depth contour overlays.
- `title`: Custom figure title.
- `output_path`: Destination file path (`.mp4` or `.gif`).
- `framerate`: Playback speed in frames per second (default: 1).
- `quiver_stride`: Spatial subsampling step for vectors (default: 3).
- `colormap`: Optional custom colormap symbol.
- `show_trajectories`: Whether to overlay active Lagrangian particles at synchronized time.
- `domain_lon`: Bounding longitude range (default: (-68.0, -57.0)).
- `domain_lat`: Bounding latitude range (default: (42.0, 47.0)).

# Outputs
- `String`: Path to the generated `.mp4` or `.gif` file.
"""
function _parse_iso_datetime(iso_str::AbstractString)::Dates.DateTime
    s = strip(String(iso_str))
    isempty(s) && throw(ArgumentError("Cannot parse empty ISO datetime string."))
    if endswith(s, "Z") || endswith(s, "z")
        s = s[1:(end - 1)]
    end
    # Strip trailing numeric timezone offset (e.g., +00:00 or -04:00)
    m_tz = match(r"^(.+)[+-]\d{2}:\d{2}$", s)
    if !isnothing(m_tz)
        s = String(m_tz.captures[1])
    end
    if occursin('T', s)
        s_main = first(split(s, '.'))
        return Dates.DateTime(s_main, Dates.dateformat"yyyy-mm-ddTHH:MM:SS")
    elseif length(s) == 10
        return Dates.DateTime(s, Dates.dateformat"yyyy-mm-dd")
    end
    return Dates.DateTime(s)
end

function _resolve_time_origin(
    time_origin_iso::Union{Nothing, AbstractString},
    attrs::AbstractDict
)::Union{Nothing, Dates.DateTime}
    if !isnothing(time_origin_iso) && !isempty(strip(String(time_origin_iso)))
        return _parse_iso_datetime(time_origin_iso)
    end
    raw = get(attrs, "time_origin_iso", nothing)
    if raw isa AbstractString && !isempty(strip(raw))
        return _parse_iso_datetime(raw)
    end
    return nothing
end

function _format_frame_time_label(
    t_sec::Real,
    origin_dt::Union{Nothing, Dates.DateTime}
)::String
    if !isnothing(origin_dt)
        dt = origin_dt + Dates.Second(round(Int64, Float64(t_sec)))
        return Dates.format(dt, "yyyy-mm-dd")
    end
    t_hr = round(Float64(t_sec) / 3600.0, digits = 1)
    return "t = $(t_hr) h"
end

function _resolve_animation_projection(
    projection::Any,
    attrs::AbstractDict,
    lons::AbstractVector{<:Real},
    lats::AbstractVector{<:Real}
)
    (projection === :none || projection === false) && return nothing
    if !isnothing(projection)
        return projection isa GeographicProjection ? nothing : projection
    end
    if isempty(lons) || isempty(lats)
        return nothing
    end
    # Coordinates already in planar meters/km need no reprojection
    if maximum(abs, lons) > 360.0 || maximum(abs, lats) > 90.0
        return nothing
    end
    if haskey(attrs, "lon_center") && haskey(attrs, "lat_center")
        lon_c = Float64(attrs["lon_center"])
        lat_c = Float64(attrs["lat_center"])
        proj_name = String(get(attrs, "projection", "lambert"))
        if lowercase(proj_name) != "geographic"
            lat_1 = Float64(get(attrs, "projection_lat1", lat_c - 3.0))
            lat_2 = Float64(get(attrs, "projection_lat2", lat_c + 3.0))
            rot = Float64(get(attrs, "rotation_deg", 0.0))
            return Tethys.build_projection(;
                projection = proj_name,
                lon_center = lon_c,
                lat_center = lat_c,
                lat_1 = lat_1,
                lat_2 = lat_2,
                rotation_deg = rot
            )
        end
    end
    lon_lo, lon_hi = extrema(Float64.(lons))
    lat_lo, lat_hi = extrema(Float64.(lats))
    if length(lons) >= 8 && length(lats) >= 8 &&
       ((lon_hi - lon_lo) >= 4.0 || (lat_hi - lat_lo) >= 4.0)
        dlat = lat_hi - lat_lo
        return Tethys.build_projection(;
            projection = "lambert",
            lon_center = 0.5 * (lon_lo + lon_hi),
            lat_center = 0.5 * (lat_lo + lat_hi),
            lat_1 = lat_lo + 0.25 * dlat,
            lat_2 = lat_hi - 0.25 * dlat,
            rotation_deg = 0.0
        )
    end
    return nothing
end

function _projection_axis_labels(proj)::Tuple{String, String}
    nm = hasproperty(proj, :name) ? lowercase(String(proj.name)) : ""
    is_rot = (proj isa RotatedFrame) ||
             (hasproperty(proj, :rotation_deg) && abs(Float64(proj.rotation_deg)) > 1e-6)
    if is_rot
        tag = (occursin("lambert", nm) || occursin("lcc", nm)) ? ", LCC" : ""
        return ("Along-shelf x (km$(tag))", "Cross-shelf y (km$(tag))")
    elseif occursin("lambert", nm) || occursin("lcc", nm)
        return ("Easting (km, LCC)", "Northing (km, LCC)")
    elseif occursin("utm", nm)
        return ("Easting (km, UTM)", "Northing (km, UTM)")
    elseif occursin("mercator", nm)
        return ("Easting (km, Mercator)", "Northing (km, Mercator)")
    end
    return ("x (km)", "y (km)")
end

struct _ProjectedAnimationGrid
    projection::Any
    x_km::Vector{Float64}
    y_km::Vector{Float64}
    i0::Matrix{Int}
    j0::Matrix{Int}
    wx::Matrix{Float64}
    wy::Matrix{Float64}
    valid::BitMatrix
    xlabel::String
    ylabel::String
end

function _build_projected_animation_grid(
    lons::AbstractVector{<:Real},
    lats::AbstractVector{<:Real},
    sample_mat::AbstractMatrix{<:Real},
    proj;
    domain_lon::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    domain_lat::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    max_dim::Int = 480
)::_ProjectedAnimationGrid
    lons_f = Float64.(lons)
    lats_f = Float64.(lats)
    nx_g = length(lons_f)
    ny_g = length(lats_f)
    (nx_g >= 2 && ny_g >= 2) ||
        error("Projected animation requires at least a 2x2 geographic grid.")

    lon_clip_lo = isnothing(domain_lon) ? -Inf : Float64(domain_lon[1])
    lon_clip_hi = isnothing(domain_lon) ? Inf : Float64(domain_lon[2])
    lat_clip_lo = isnothing(domain_lat) ? -Inf : Float64(domain_lat[1])
    lat_clip_hi = isnothing(domain_lat) ? Inf : Float64(domain_lat[2])

    x_lo, x_hi = Inf, -Inf
    y_lo, y_hi = Inf, -Inf
    for j in 1:ny_g, i in 1:nx_g
        isfinite(sample_mat[i, j]) || continue
        lo_i, la_j = lons_f[i], lats_f[j]
        (lo_i < lon_clip_lo || lo_i > lon_clip_hi) && continue
        (la_j < lat_clip_lo || la_j > lat_clip_hi) && continue
        xm, ym = Tethys.project_forward(proj, lo_i, la_j)
        xk, yk = xm * 1e-3, ym * 1e-3
        xk < x_lo && (x_lo = xk)
        xk > x_hi && (x_hi = xk)
        yk < y_lo && (y_lo = yk)
        yk > y_hi && (y_hi = yk)
    end
    if !isfinite(x_lo)
        for j in 1:ny_g, i in 1:nx_g
            xm, ym = Tethys.project_forward(proj, lons_f[i], lats_f[j])
            xk, yk = xm * 1e-3, ym * 1e-3
            xk < x_lo && (x_lo = xk)
            xk > x_hi && (x_hi = xk)
            yk < y_lo && (y_lo = yk)
            yk > y_hi && (y_hi = yk)
        end
    end
    dx_span = max(x_hi - x_lo, 1e-6)
    dy_span = max(y_hi - y_lo, 1e-6)
    base_n = clamp(max(nx_g, ny_g), 160, max_dim)
    if dx_span >= dy_span
        target_nx = base_n
        target_ny = max(80, round(Int, base_n * (dy_span / dx_span)))
    else
        target_ny = base_n
        target_nx = max(80, round(Int, base_n * (dx_span / dy_span)))
    end

    x_km = collect(range(x_lo, x_hi; length = target_nx))
    y_km = collect(range(y_lo, y_hi; length = target_ny))

    i0 = zeros(Int, target_nx, target_ny)
    j0 = zeros(Int, target_nx, target_ny)
    wx = zeros(Float64, target_nx, target_ny)
    wy = zeros(Float64, target_nx, target_ny)
    valid = falses(target_nx, target_ny)

    lon_min, lon_max = lons_f[1], lons_f[end]
    lat_min, lat_max = lats_f[1], lats_f[end]

    for jj in 1:target_ny, ii in 1:target_nx
        lon, lat = Tethys.project_inverse(proj, x_km[ii] * 1e3, y_km[jj] * 1e3)
        if lon < lon_min || lon > lon_max || lat < lat_min || lat > lat_max
            continue
        end
        ia = clamp(searchsortedlast(lons_f, lon), 1, nx_g - 1)
        ja = clamp(searchsortedlast(lats_f, lat), 1, ny_g - 1)
        dx_c = lons_f[ia + 1] - lons_f[ia]
        dy_c = lats_f[ja + 1] - lats_f[ja]
        i0[ii, jj] = ia
        j0[ii, jj] = ja
        wx[ii, jj] = dx_c > 0.0 ? clamp((lon - lons_f[ia]) / dx_c, 0.0, 1.0) : 0.0
        wy[ii, jj] = dy_c > 0.0 ? clamp((lat - lats_f[ja]) / dy_c, 0.0, 1.0) : 0.0
        valid[ii, jj] = true
    end

    xlabel, ylabel = _projection_axis_labels(proj)
    return _ProjectedAnimationGrid(
        proj, x_km, y_km, i0, j0, wx, wy, valid, xlabel, ylabel
    )
end

function _reproject_2d_field(
    mat::AbstractMatrix{<:Real},
    pgrid::_ProjectedAnimationGrid
)::Matrix{Float64}
    nx_p = length(pgrid.x_km)
    ny_p = length(pgrid.y_km)
    out = fill(NaN, nx_p, ny_p)
    @inbounds for jj in 1:ny_p, ii in 1:nx_p
        pgrid.valid[ii, jj] || continue
        ia = pgrid.i0[ii, jj]
        ja = pgrid.j0[ii, jj]
        v00 = Float64(mat[ia, ja])
        v10 = Float64(mat[ia + 1, ja])
        v01 = Float64(mat[ia, ja + 1])
        v11 = Float64(mat[ia + 1, ja + 1])
        if isfinite(v00) && isfinite(v10) && isfinite(v01) && isfinite(v11)
            tx = pgrid.wx[ii, jj]
            ty = pgrid.wy[ii, jj]
            out[ii, jj] = (1.0 - tx) * (1.0 - ty) * v00 +
                          tx * (1.0 - ty) * v10 +
                          (1.0 - tx) * ty * v01 +
                          tx * ty * v11
        end
    end
    return out
end

function _reproject_bathymetry_onto_grid(
    bathy_data::NamedTuple,
    pgrid::_ProjectedAnimationGrid
)::Matrix{Float64}
    blon = Float64.(bathy_data.lon)
    blat = Float64.(bathy_data.lat)
    belev = Float64.(bathy_data.elevation)
    nbl, nba = length(blon), length(blat)
    nx_p, ny_p = length(pgrid.x_km), length(pgrid.y_km)
    out = fill(NaN, nx_p, ny_p)
    lon_min, lon_max = blon[1], blon[end]
    lat_min, lat_max = blat[1], blat[end]
    @inbounds for jj in 1:ny_p, ii in 1:nx_p
        lon, lat = Tethys.project_inverse(
            pgrid.projection, pgrid.x_km[ii] * 1e3, pgrid.y_km[jj] * 1e3
        )
        if lon < lon_min || lon > lon_max || lat < lat_min || lat > lat_max
            continue
        end
        ia = clamp(searchsortedlast(blon, lon), 1, nbl - 1)
        ja = clamp(searchsortedlast(blat, lat), 1, nba - 1)
        tx = (lon - blon[ia]) / max(blon[ia + 1] - blon[ia], 1e-12)
        ty = (lat - blat[ja]) / max(blat[ja + 1] - blat[ja], 1e-12)
        v00 = belev[ia, ja]
        v10 = belev[ia + 1, ja]
        v01 = belev[ia, ja + 1]
        v11 = belev[ia + 1, ja + 1]
        if isfinite(v00) && isfinite(v10) && isfinite(v01) && isfinite(v11)
            out[ii, jj] = (1.0 - tx) * (1.0 - ty) * v00 +
                          tx * (1.0 - ty) * v10 +
                          (1.0 - tx) * ty * v01 +
                          tx * ty * v11
        end
    end
    return out
end

function _draw_projected_overlays!(
    ax,
    pgrid::_ProjectedAnimationGrid,
    lons::AbstractVector{<:Real},
    lats::AbstractVector{<:Real},
    coastline::Union{Nothing, AbstractVector{<:NamedTuple}}
)
    lon_lo, lon_hi = extrema(Float64.(lons))
    lat_lo, lat_hi = extrema(Float64.(lats))

    # Subtle geographic graticule (meridians and parallels) in projected space
    lon_step = (lon_hi - lon_lo) >= 8.0 ? 4.0 : 2.0
    lat_step = (lat_hi - lat_lo) >= 6.0 ? 2.0 : 1.0
    lon_start = ceil(lon_lo / lon_step) * lon_step
    lat_start = ceil(lat_lo / lat_step) * lat_step
    for lon_g in lon_start:lon_step:lon_hi
        lats_line = range(lat_lo, lat_hi; length = 64)
        xs = Vector{Float64}(undef, 64)
        ys = Vector{Float64}(undef, 64)
        for (k, la) in enumerate(lats_line)
            xm, ym = Tethys.project_forward(pgrid.projection, lon_g, la)
            xs[k] = xm * 1e-3
            ys[k] = ym * 1e-3
        end
        lines!(ax, xs, ys; color = (:gray45, 0.25), linestyle = :dash, linewidth = 0.6)
    end
    for lat_g in lat_start:lat_step:lat_hi
        lons_line = range(lon_lo, lon_hi; length = 64)
        xs = Vector{Float64}(undef, 64)
        ys = Vector{Float64}(undef, 64)
        for (k, lo) in enumerate(lons_line)
            xm, ym = Tethys.project_forward(pgrid.projection, lo, lat_g)
            xs[k] = xm * 1e-3
            ys[k] = ym * 1e-3
        end
        lines!(ax, xs, ys; color = (:gray45, 0.25), linestyle = :dash, linewidth = 0.6)
    end

    # Projected coastline rings clipped to geographic envelope
    if !isnothing(coastline)
        for poly in coastline
            (hasproperty(poly, :lons) && hasproperty(poly, :lats) &&
             !isempty(poly.lons)) || continue
            p_xmin, p_xmax = extrema(poly.lons)
            p_ymin, p_ymax = extrema(poly.lats)
            (p_xmax >= lon_lo && p_xmin <= lon_hi &&
             p_ymax >= lat_lo && p_ymin <= lat_hi) || continue
            n = length(poly.lons)
            n >= 2 || continue
            xs = Vector{Float64}(undef, n)
            ys = Vector{Float64}(undef, n)
            for k in 1:n
                xm, ym = Tethys.project_forward(
                    pgrid.projection, Float64(poly.lons[k]), Float64(poly.lats[k])
                )
                xs[k] = xm * 1e-3
                ys[k] = ym * 1e-3
            end
            lines!(ax, xs, ys; color = (:black, 0.7), linewidth = 0.85)
        end
    end
    return nothing
end

function _project_particle_coords(
    p_lons::AbstractVector{<:Real},
    p_lats::AbstractVector{<:Real},
    pgrid::Union{Nothing, _ProjectedAnimationGrid}
)::Tuple{Vector{Float64}, Vector{Float64}}
    xs = Float64.(p_lons)
    ys = Float64.(p_lats)
    isnothing(pgrid) && return (xs, ys)
    for k in eachindex(xs, ys)
        xm, ym = Tethys.project_forward(pgrid.projection, xs[k], ys[k])
        xs[k] = xm * 1e-3
        ys[k] = ym * 1e-3
    end
    return (xs, ys)
end

function _fast_zarr_frame_2d(
    zarr_ds,
    variable::Symbol,
    m_sel::Int,
    depths::AbstractVector{<:Real},
    k_sel::Int,
    bathy::Union{Nothing, AbstractMatrix{<:Real}},
    is_bottom::Bool
)::Union{Nothing, Matrix{Float64}}
    mask_level(arr3d::AbstractArray{<:Real, 3}, scale::Float64) = begin
        if is_bottom
            mat = _bottom_wet_slice(arr3d, depths, bathy)
            return scale == 1.0 ? mat : mat .* scale
        end
        mat = Float64.(arr3d[:, :, k_sel])
        z_cur = (!isempty(depths) && k_sel <= length(depths)) ? Float64(depths[k_sel]) : -10.0
        if !isnothing(bathy) && size(bathy) == size(mat)
            @inbounds for j in axes(mat, 2), i in axes(mat, 1)
                b = bathy[i, j]
                if !isfinite(b) || b >= 0.0 || z_cur < b
                    mat[i, j] = NaN
                end
            end
        end
        return scale == 1.0 ? mat : mat .* scale
    end

    read_3d(name::String) = begin
        haskey(zarr_ds.variables, name) || return nothing
        arr = zarr_ds.variables[name].data
        ndims(arr) == 4 || return nothing
        return Array{Float64}(arr[:, :, :, m_sel])
    end

    if variable in (:temperature, :T, :temp, :theta)
        a = read_3d("T")
        return isnothing(a) ? nothing : mask_level(a, 1.0)
    elseif variable in (:salinity, :S, :sal)
        a = read_3d("S")
        return isnothing(a) ? nothing : mask_level(a, 1.0)
    elseif variable in (:advection, :speed, :current, :velocity, :u_h)
        u_a = read_3d("u")
        v_a = read_3d("v")
        (isnothing(u_a) || isnothing(v_a)) && return nothing
        # The store carries SI velocities (m/s); the frame label and the fallback
        # reader both use that unit, so no scaling happens here.
        return mask_level(hypot.(u_a, v_a), 1.0)
    elseif variable in (:u, :u_velocity)
        a = read_3d("u")
        return isnothing(a) ? nothing : mask_level(a, 1.0)
    elseif variable in (:v, :v_velocity)
        a = read_3d("v")
        return isnothing(a) ? nothing : mask_level(a, 1.0)
    elseif variable in (:w, :vertical_velocity)
        a = read_3d("w")
        return isnothing(a) ? nothing : mask_level(a, 1.0)
    elseif variable in (:elevation, :eta, :ssh)
        vname = haskey(zarr_ds.variables, "eta") ? "eta" :
                (haskey(zarr_ds.variables, "elevation") ? "elevation" : "")
        isempty(vname) && return nothing
        arr = zarr_ds.variables[vname].data
        mat = ndims(arr) == 3 ? Float64.(arr[:, :, m_sel]) .* 100.0 :
              (ndims(arr) == 2 ? Float64.(arr) .* 100.0 : nothing)
        isnothing(mat) && return nothing
        if !isnothing(bathy) && size(bathy) == size(mat)
            @inbounds for j in axes(mat, 2), i in axes(mat, 1)
                if !isfinite(bathy[i, j]) || bathy[i, j] >= 0.0
                    mat[i, j] = NaN
                end
            end
        end
        return mat
    end
    return nothing
end

function _sample_frame_indices_by_interval(
    avail_times::AbstractVector{<:Real};
    interval_seconds::Real = 86400.0
)
    n = length(avail_times)
    n <= 2 && return collect(1:n)
    dt_step = Float64(interval_seconds)
    dt_step <= 0.0 && return collect(1:n)
    selected = Int[1]
    last_t = Float64(avail_times[1])
    for i in 2:n
        t_i = Float64(avail_times[i])
        if (t_i - last_t) >= dt_step - 1e-6
            push!(selected, i)
            last_t = t_i
        end
    end
    selected[end] != n && push!(selected, n)
    return selected
end

function animate_hydrodynamic_field(
    hydrodynamics::Any;
    variable::Symbol = :speed,
    depth::Union{Nothing, Real, Symbol} = nothing,
    depth_level::Union{Nothing, Int} = nothing,
    time_indices::Union{Nothing, AbstractVector{Int}} = nothing,
    time_seconds_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    n_frames::Union{Nothing, Int} = nothing,
    frame_interval_seconds::Union{Nothing, Real} = 86400.0,
    trajectories::Union{Nothing, NamedTuple} = nothing,
    bathymetry_data::Union{Nothing, NamedTuple} = nothing,
    title::Union{Nothing, AbstractString} = nothing,
    output_path::AbstractString = "outputs/hydrodynamic_animation.mp4",
    framerate::Int = 1,
    quiver_stride::Int = 3,
    colormap::Union{Nothing, Symbol} = nothing,
    show_trajectories::Bool = false,
    domain_lon::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    domain_lat::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    coastline::Union{Nothing, AbstractVector{<:NamedTuple}} = nothing,
    projection::Any = nothing,
    time_origin_iso::Union{Nothing, AbstractString} = nothing
)::String
    mkpath(dirname(output_path))
    dlon_arg = something(domain_lon, (-68.0, -57.0))
    dlat_arg = something(domain_lat, (42.0, 47.0))

    # Open Zarr store once when available for metadata and fast single-variable streaming
    zarr_store = hydrodynamics isa AbstractString ? resolve_store_path(hydrodynamics) : nothing
    zarr_ds = isnothing(zarr_store) ? nothing :
        Tethys.load_dataset(zarr_store; backend = :zarr)
    store_attrs = isnothing(zarr_ds) ? Dict{String, Any}() : zarr_ds.attrs
    origin_dt = _resolve_time_origin(time_origin_iso, store_attrs)

    # Initial reference snapshot for grid dimensions and time series
    is_bottom = depth === :bottom
    query_depth = depth isa Symbol ? nothing : depth
    hydro_init = extract_hydrodynamic_dataset(
        hydrodynamics;
        depth = query_depth,
        depth_level = depth_level,
        time_index = 1,
        domain_lon = dlon_arg,
        domain_lat = dlat_arg,
        coastline = coastline
    )
    lons = hydro_init.lons
    lats = hydro_init.lats
    depths_vec = hydro_init.depths
    k_sel_init = hydro_init.depth_index
    bathy_init = hydro_init.bathymetry
    depth_m = hydro_init.depth_m
    depth_label = is_bottom ? "bottom" : "$(depth_m) m"
    avail_times = hydro_init.times

    # Frame schedule
    is_multi_snapshot = length(avail_times) > 1
    frame_indices = if is_multi_snapshot
        raw_idx = if !isnothing(time_indices)
            time_indices
        elseif !isnothing(n_frames) || isnothing(frame_interval_seconds) || frame_interval_seconds <= 0
            1:length(avail_times)
        else
            _sample_frame_indices_by_interval(avail_times; interval_seconds = frame_interval_seconds)
        end
        if !isnothing(n_frames) && n_frames < length(raw_idx)
            round.(Int, range(first(raw_idx), last(raw_idx), length = n_frames))
        else
            collect(raw_idx)
        end
    else
        # Single snapshot or synthetic mode: synthesize harmonic time progression
        n_steps = isnothing(n_frames) ? 24 : max(2, n_frames)
        t_span = isnothing(time_seconds_range) ? (0.0, 86400.0) : time_seconds_range
        collect(range(t_span[1], t_span[2], length = n_steps))
    end
    total_frames = length(frame_indices)

    # Initial frame data and optional planar map projection
    val_mat_init, def_cmap, unit_label = resolve_hydrodynamic_frame_data(
        hydro_init, variable; bottom = is_bottom
    )
    resolved_proj = _resolve_animation_projection(projection, store_attrs, lons, lats)
    pgrid = isnothing(resolved_proj) ? nothing :
        _build_projected_animation_grid(
            lons, lats, val_mat_init, resolved_proj;
            domain_lon = domain_lon, domain_lat = domain_lat
        )
    plot_mat_init = isnothing(pgrid) ? val_mat_init : _reproject_2d_field(val_mat_init, pgrid)
    plot_xs = isnothing(pgrid) ? lons : pgrid.x_km
    plot_ys = isnothing(pgrid) ? lats : pgrid.y_km

    is_bottom_temp = is_bottom && variable in (:temperature, :T, :temp, :theta)
    chosen_cmap = something(colormap, is_bottom_temp ? Reverse(:RdYlBu) : def_cmap)
    chosen_crange = is_bottom_temp ? (-1.5, 10.0) : _field_colorrange(plot_mat_init)

    mat_obs = Observable(plot_mat_init)
    t_label_init = _format_frame_time_label(hydro_init.time_seconds, origin_dt)
    default_title = isnothing(title) ?
        "Hydrodynamic $(unit_label) [Depth: $(depth_label) | $(t_label_init)]" :
        "$(title) [Depth: $(depth_label) | $(t_label_init)]"
    title_obs = Observable(default_title)

    # Particle coordinates Observables
    do_overlay_particles = show_trajectories && !isnothing(trajectories) &&
                           hasproperty(trajectories, :lons) && hasproperty(trajectories, :times)
    p_x_obs = Observable(Float64[])
    p_y_obs = Observable(Float64[])

    if do_overlay_particles
        t_idx_p = argmin(abs.(trajectories.times .- hydro_init.time_seconds))
        alive_mask = hasproperty(trajectories, :alive) ?
            (ndims(trajectories.alive) == 1 ?
                (trajectories.alive .== true) :
                (trajectories.alive[:, t_idx_p] .== true)) :
            trues(size(trajectories.lons, 1))
        px0, py0 = _project_particle_coords(
            trajectories.lons[alive_mask, t_idx_p],
            trajectories.lats[alive_mask, t_idx_p],
            pgrid
        )
        p_x_obs[] = px0
        p_y_obs[] = py0
    end

    # CairoMakie figure layout
    fig = Figure(size = (1080, 780), fontsize = 13)
    ax = if !isnothing(pgrid)
        Axis(
            fig[1, 1],
            title = title_obs,
            xlabel = pgrid.xlabel,
            ylabel = pgrid.ylabel,
            aspect = DataAspect()
        )
    else
        Axis(
            fig[1, 1],
            title = title_obs,
            xlabel = "Longitude (°E)",
            ylabel = "Latitude (°N)"
        )
    end

    hm = heatmap!(
        ax, plot_xs, plot_ys, mat_obs;
        colormap = chosen_cmap,
        colorrange = chosen_crange,
        nan_color = :transparent
    )
    Colorbar(fig[1, 2], hm, label = unit_label)
    if !isnothing(pgrid)
        xlims!(ax, pgrid.x_km[1], pgrid.x_km[end])
        ylims!(ax, pgrid.y_km[1], pgrid.y_km[end])
    else
        xlims!(ax, something(domain_lon, extrema(lons))...)
        ylims!(ax, something(domain_lat, extrema(lats))...)
    end

    # Optional background bathymetry contours
    if !isnothing(bathymetry_data) && hasproperty(bathymetry_data, :elevation)
        try
            if !isnothing(pgrid)
                bathy_proj = _reproject_bathymetry_onto_grid(bathymetry_data, pgrid)
                contour!(
                    ax,
                    pgrid.x_km,
                    pgrid.y_km,
                    bathy_proj,
                    levels = [-2000.0, -1000.0, -500.0, -200.0, -100.0, -50.0],
                    color = (:white, 0.45),
                    linewidth = 1.0
                )
            else
                contour!(
                    ax,
                    bathymetry_data.lon,
                    bathymetry_data.lat,
                    bathymetry_data.elevation,
                    levels = [-2000.0, -1000.0, -500.0, -200.0, -100.0, -50.0],
                    color = (:white, 0.45),
                    linewidth = 1.0
                )
            end
        catch
        end
    end

    # Projected geographic graticule and coastline overlay
    if !isnothing(pgrid)
        _draw_projected_overlays!(ax, pgrid, lons, lats, coastline)
    end

    # Overlay particles if enabled
    if do_overlay_particles
        scatter!(
            ax, p_x_obs, p_y_obs,
            color = :gold,
            markersize = 8,
            strokecolor = :black,
            strokewidth = 0.8,
            label = "Larval Cohort"
        )
        axislegend(ax, position = :rt)
    end

    # Record animation frames
    function update_frame!(frame_step::Int)
        frame_t_sec = 0.0
        new_val_mat = nothing

        if is_multi_snapshot && !isnothing(zarr_ds)
            m_sel = frame_indices[frame_step]
            fast_mat = _fast_zarr_frame_2d(
                zarr_ds, variable, m_sel, depths_vec, k_sel_init, bathy_init, is_bottom
            )
            if !isnothing(fast_mat)
                new_val_mat = fast_mat
                frame_t_sec = Float64(avail_times[m_sel])
            end
        end

        if isnothing(new_val_mat)
            curr_hydro = if is_multi_snapshot
                extract_hydrodynamic_dataset(
                    hydrodynamics;
                    depth = query_depth,
                    depth_level = depth_level,
                    time_index = frame_indices[frame_step],
                    domain_lon = dlon_arg,
                    domain_lat = dlat_arg,
                    coastline = coastline
                )
            else
                extract_hydrodynamic_dataset(
                    hydrodynamics;
                    depth = query_depth,
                    depth_level = depth_level,
                    time_seconds = frame_indices[frame_step],
                    domain_lon = dlon_arg,
                    domain_lat = dlat_arg,
                    coastline = coastline
                )
            end

            new_val_mat, _, _ = resolve_hydrodynamic_frame_data(
                curr_hydro, variable; bottom = is_bottom
            )
            frame_t_sec = is_multi_snapshot ? curr_hydro.time_seconds :
                          Float64(frame_indices[frame_step])

            if !is_multi_snapshot && total_frames > 1
                # Synthesize M2 tidal advection and diurnal thermal cycle for single snapshot
                omega_m2 = 2π / 44712.0
                omega_day = 2π / 86400.0
                k_idx = curr_hydro.depth_index
                u_slice = curr_hydro.u[:, :, k_idx]
                v_slice = curr_hydro.v[:, :, k_idx]

                mean_lat = isempty(lats) ? 44.5 : mean(lats)
                is_planar = maximum(abs, lons) > 360.0 || maximum(abs, lats) > 90.0
                lon_span = abs(lons[end] - lons[1])
                lat_span = abs(lats[end] - lats[1])
                dx_m = lon_span > 0 ?
                    (is_planar ? lon_span / length(lons) :
                        (lon_span * 111000.0 * cosd(mean_lat)) / length(lons)) : 2500.0
                dy_m = lat_span > 0 ?
                    (is_planar ? lat_span / length(lats) :
                        (lat_span * 111000.0) / length(lats)) : 2500.0

                nx_mat, ny_mat = size(new_val_mat)
                dval_dx = zeros(nx_mat, ny_mat)
                dval_dy = zeros(nx_mat, ny_mat)
                for j in 1:ny_mat, i in 1:nx_mat
                    ip = min(nx_mat, i + 1)
                    im = max(1, i - 1)
                    jp = min(ny_mat, j + 1)
                    jm = max(1, j - 1)
                    if !isnan(new_val_mat[ip, j]) && !isnan(new_val_mat[im, j])
                        dval_dx[i, j] = (new_val_mat[ip, j] - new_val_mat[im, j]) / (2 * dx_m)
                    end
                    if !isnan(new_val_mat[i, jp]) && !isnan(new_val_mat[i, jm])
                        dval_dy[i, j] = (new_val_mat[i, jp] - new_val_mat[i, jm]) / (2 * dy_m)
                    end
                end

                disp_x = (u_slice ./ omega_m2) .* sin(omega_m2 * frame_t_sec)
                disp_y = (v_slice ./ omega_m2) .* (1.0 - cos(omega_m2 * frame_t_sec))
                adv_pert = -disp_x .* dval_dx .- disp_y .* dval_dy
                diurnal_amp = variable in (:temperature, :T, :temp) ? 0.35 :
                              (variable in (:speed, :advection) ? 5.0 : 0.0)
                diurnal_pert = diurnal_amp * sin(omega_day * frame_t_sec)
                new_val_mat = new_val_mat .+ adv_pert .+ diurnal_pert
            end
        end

        mat_obs[] = isnothing(pgrid) ? new_val_mat : _reproject_2d_field(new_val_mat, pgrid)
        t_label = _format_frame_time_label(frame_t_sec, origin_dt)
        title_obs[] = isnothing(title) ?
            "Hydrodynamic $(unit_label) [Depth: $(depth_label) | $(t_label)]" :
            "$(title) [Depth: $(depth_label) | $(t_label)]"

        if do_overlay_particles
            t_p = argmin(abs.(trajectories.times .- frame_t_sec))
            a_mask = hasproperty(trajectories, :alive) ?
                (ndims(trajectories.alive) == 1 ?
                    (trajectories.alive .== true) :
                    (trajectories.alive[:, t_p] .== true)) :
                trues(size(trajectories.lons, 1))
            px, py = _project_particle_coords(
                trajectories.lons[a_mask, t_p],
                trajectories.lats[a_mask, t_p],
                pgrid
            )
            p_x_obs[] = px
            p_y_obs[] = py
        end
    end

    println("Recording hydrodynamic $(variable) animation ($(total_frames) frames @ $(framerate) fps)...")
    try
        record(fig, output_path, 1:total_frames; framerate = framerate) do frame_step
            update_frame!(frame_step)
        end
        println("Successfully exported hydrodynamic animation to: $(output_path)")
    catch err
        @warn "Hydrodynamic animation recording failed: $(err). Trying fallback format..."
        fallback_path = endswith(output_path, ".mp4") ?
            replace(output_path, ".mp4" => ".gif") :
            replace(output_path, ".gif" => ".mp4")
        try
            record(fig, fallback_path, 1:min(5, total_frames); framerate = framerate) do frame_step
                update_frame!(frame_step)
            end
            println("Exported fallback animation to: $(fallback_path)")
            return fallback_path
        catch fb_err
            @error "Fallback animation also failed: $(fb_err)."
        end
    end

    return output_path
end

"""
    animate_hydrodynamic_dashboard(
        hydrodynamics::Any;
        depth::Union{Nothing, Real, Symbol} = nothing,
        depth_level::Union{Nothing, Int} = nothing,
        time_indices::Union{Nothing, AbstractVector{Int}} = nothing,
        time_seconds_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
        n_frames::Union{Nothing, Int} = nothing,
    frame_interval_seconds::Union{Nothing, Real} = 86400.0,
        trajectories::Union{Nothing, NamedTuple} = nothing,
        bathymetry_data::Union{Nothing, NamedTuple} = nothing,
        section_lat::Real = 44.0,
        title::Union{Nothing, AbstractString} = nothing,
        output_path::AbstractString = "outputs/hydrodynamic_dashboard.mp4",
        framerate::Int = 1,
        show_trajectories::Bool = false,
        domain_lon::Tuple{<:Real, <:Real} = (-68.0, -57.0),
        domain_lat::Tuple{<:Real, <:Real} = (42.0, 47.0)
    ) -> String

Render a synchronized 4-panel hydrodynamic simulation dashboard animation:
1. Panel (1, 1): Surface/depth horizontal current speed \$|\\\\\\\\\\\\\\boldsymbol{u}_h|\$
   with bathymetric contours and optional active larval particle drift overlay.
2. Panel (1, 2): Relative vertical vorticity \$\\\\\\\\\\\\\\zeta = \\\\\\\\\\\\\\partial_x v - \\\\\\\\\\\\\\partial_y u\$.
3. Panel (2, 1): Vertical zonal cross-section \$(x, z)\$ of seawater temperature.
4. Panel (2, 2): Free sea surface height elevation \$\\eta(x, y)\$ tidal waves.

# Inputs
- `hydrodynamics`: Model instance, JLD2 file, Zarr storage, or NamedTuple.
- `depth`: Target depth in meters (default: -2.5 m).
- `depth_level`: Vertical discrete index (default: the surface layer).
- `time_indices`: Optional explicit vector of snapshot indices.
- `time_seconds_range`: Optional time window `(t_start, t_end)` in seconds.
- `n_frames`: Maximum number of animation frames.
- `trajectories`: Optional particle trajectory dataset for synchronized overlay.
- `bathymetry_data`: Optional bathymetric dataset for contours.
- `section_lat`: Latitude for the vertical cross section (default: 44.0°N).
- `title`: Optional custom super-title.
- `output_path`: Destination video path (`.mp4` or `.gif`).
- `framerate`: Playback speed in fps (default: 1).
- `show_trajectories`: Whether to render moving larval particles.
- `domain_lon, domain_lat`: Domain spatial boundaries.

# Outputs
- `String`: Path to the generated animation file.
"""
function animate_hydrodynamic_dashboard(
    hydrodynamics::Any;
    depth::Union{Nothing, Real, Symbol} = nothing,
    depth_level::Union{Nothing, Int} = nothing,
    time_indices::Union{Nothing, AbstractVector{Int}} = nothing,
    time_seconds_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    n_frames::Union{Nothing, Int} = nothing,
    frame_interval_seconds::Union{Nothing, Real} = 86400.0,
    trajectories::Union{Nothing, NamedTuple} = nothing,
    bathymetry_data::Union{Nothing, NamedTuple} = nothing,
    section_lat::Real = 44.0,
    title::Union{Nothing, AbstractString} = nothing,
    output_path::AbstractString = "outputs/hydrodynamic_dashboard.mp4",
    framerate::Int = 1,
    show_trajectories::Bool = false,
    domain_lon::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    domain_lat::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    coastline::Union{Nothing, AbstractVector{<:NamedTuple}} = nothing,
    projection::Any = nothing,
    time_origin_iso::Union{Nothing, AbstractString} = nothing
)::String
    mkpath(dirname(output_path))
    dlon_arg = something(domain_lon, (-68.0, -57.0))
    dlat_arg = something(domain_lat, (42.0, 47.0))

    zarr_store = hydrodynamics isa AbstractString ? resolve_store_path(hydrodynamics) : nothing
    store_attrs = isnothing(zarr_store) ? Dict{String, Any}() :
        Tethys.load_dataset(zarr_store; backend = :zarr).attrs
    origin_dt = _resolve_time_origin(time_origin_iso, store_attrs)

    is_bottom = depth === :bottom
    query_depth = depth isa Symbol ? nothing : depth
    hydro_init = extract_hydrodynamic_dataset(
        hydrodynamics;
        depth = query_depth,
        depth_level = depth_level,
        time_index = 1,
        domain_lon = dlon_arg,
        domain_lat = dlat_arg,
        coastline = coastline
    )
    lons = hydro_init.lons
    lats = hydro_init.lats
    depths = hydro_init.depths
    k_sel = hydro_init.depth_index
    depth_m = hydro_init.depth_m
    avail_times = hydro_init.times
    nx, ny, nz = length(lons), length(lats), length(depths)

    # Frame schedule
    is_multi_snapshot = length(avail_times) > 1
    frame_indices = if is_multi_snapshot
        raw_idx = if !isnothing(time_indices)
            time_indices
        elseif !isnothing(n_frames) || isnothing(frame_interval_seconds) || frame_interval_seconds <= 0
            1:length(avail_times)
        else
            _sample_frame_indices_by_interval(avail_times; interval_seconds = frame_interval_seconds)
        end
        if !isnothing(n_frames) && n_frames < length(raw_idx)
            round.(Int, range(first(raw_idx), last(raw_idx), length = n_frames))
        else
            collect(raw_idx)
        end
    else
        n_steps = isnothing(n_frames) ? 24 : max(2, n_frames)
        t_span = isnothing(time_seconds_range) ? (0.0, 86400.0) : time_seconds_range
        collect(range(t_span[1], t_span[2], length = n_steps))
    end
    total_frames = length(frame_indices)

    has_bathy_init = !isnothing(hydro_init.bathymetry) && size(hydro_init.bathymetry) == (nx, ny)
    spd_init = copy(Float64.(hydro_init.speed[:, :, k_sel] .* 100.0))
    vort_init = copy(Float64.(hydro_init.vorticity[:, :] .* 100000.0))
    if has_bathy_init
        mask_bathy!(spd_init, hydro_init.bathymetry, k_sel; z_val = depths[k_sel])
        mask_bathy!(vort_init, hydro_init.bathymetry, k_sel; z_val = 0.0)
    end
    resolved_proj = _resolve_animation_projection(projection, store_attrs, lons, lats)
    pgrid = isnothing(resolved_proj) ? nothing :
        _build_projected_animation_grid(
            lons, lats, spd_init, resolved_proj;
            domain_lon = domain_lon, domain_lat = domain_lat, max_dim = 320
        )
    plot_xs = isnothing(pgrid) ? lons : pgrid.x_km
    plot_ys = isnothing(pgrid) ? lats : pgrid.y_km

    # Panel 1: Current Speed (3-D field sliced to selected depth)
    spd_obs = Observable(isnothing(pgrid) ? spd_init : _reproject_2d_field(spd_init, pgrid))
    # Panel 2: Vorticity (2-D surface field, computed at level 1)
    vort_obs = Observable(isnothing(pgrid) ? vort_init : _reproject_2d_field(vort_init, pgrid))
    # Panel 3: Temperature Section along section_lat
    j_sec = argmin(abs.(lats .- Float64(section_lat)))
    sec_init = zeros(Float64, nx, nz)
    for i in 1:nx, k in 1:nz
        sec_init[i, k] = (has_bathy_init && depths[k] < hydro_init.bathymetry[i, j_sec]) ?
            NaN : hydro_init.temperature[i, j_sec, k]
    end
    sec_obs = Observable(sec_init)
    # Panel 4: Elevation SSH
    elev_init = isnothing(hydro_init.elevation) ? fill(NaN, nx, ny) : copy(Float64.(hydro_init.elevation .* 100.0))
    has_bathy_init && mask_bathy!(elev_init, hydro_init.bathymetry, k_sel; z_val = 0.0)
    elev_obs = Observable(isnothing(pgrid) ? elev_init : _reproject_2d_field(elev_init, pgrid))

    # Header title
    t_label_init = _format_frame_time_label(hydro_init.time_seconds, origin_dt)
    dash_header = isnothing(title) ?
        "Hydrodynamic Flow & Larval Transport Dashboard | Depth: $(depth_m) m | $(t_label_init)" :
        "$(title) | Depth: $(depth_m) m | $(t_label_init)"
    hdr_obs = Observable(dash_header)

    # Particle overlay
    do_overlay = show_trajectories && !isnothing(trajectories) &&
                 hasproperty(trajectories, :lons) && hasproperty(trajectories, :times)
    p_x_obs = Observable(Float64[])
    p_y_obs = Observable(Float64[])

    if do_overlay
        t_p0 = argmin(abs.(trajectories.times .- hydro_init.time_seconds))
        mask0 = hasproperty(trajectories, :alive) ?
            (ndims(trajectories.alive) == 1 ?
                (trajectories.alive .== true) :
                (trajectories.alive[:, t_p0] .== true)) :
            trues(size(trajectories.lons, 1))
        px0, py0 = _project_particle_coords(
            trajectories.lons[mask0, t_p0],
            trajectories.lats[mask0, t_p0],
            pgrid
        )
        p_x_obs[] = px0
        p_y_obs[] = py0
    end

    # 4-panel CairoMakie figure layout
    fig = Figure(size = (1520, 960), fontsize = 12)
    Label(fig[1, 1:4], hdr_obs, fontsize = 17, font = :bold)

    map_xlabel = isnothing(pgrid) ? "Lon (°E)" : pgrid.xlabel
    map_ylabel = isnothing(pgrid) ? "Lat (°N)" : pgrid.ylabel
    make_map_axis(pos, ttl) = isnothing(pgrid) ?
        Axis(pos, title = ttl, xlabel = map_xlabel, ylabel = map_ylabel) :
        Axis(pos, title = ttl, xlabel = map_xlabel, ylabel = map_ylabel, aspect = DataAspect())

    # Panel 1: Current Speed
    ax1 = make_map_axis(fig[2, 1], "Horizontal Current Speed |u_h| (cm s⁻¹)")
    hm1 = heatmap!(
        ax1, plot_xs, plot_ys, spd_obs;
        colormap = :viridis,
        colorrange = _field_colorrange(spd_obs[]),
        nan_color = :transparent
    )
    Colorbar(fig[2, 2], hm1, label = "Speed (cm s⁻¹)")

    if !isnothing(bathymetry_data) && hasproperty(bathymetry_data, :elevation)
        try
            if !isnothing(pgrid)
                bathy_proj = _reproject_bathymetry_onto_grid(bathymetry_data, pgrid)
                contour!(
                    ax1, pgrid.x_km, pgrid.y_km, bathy_proj,
                    levels = [-2000.0, -1000.0, -500.0, -200.0, -100.0, -50.0],
                    color = (:white, 0.45), linewidth = 0.9
                )
            else
                contour!(
                    ax1, bathymetry_data.lon, bathymetry_data.lat, bathymetry_data.elevation,
                    levels = [-2000.0, -1000.0, -500.0, -200.0, -100.0, -50.0],
                    color = (:white, 0.45), linewidth = 0.9
                )
            end
        catch
        end
    end

    if do_overlay
        scatter!(ax1, p_x_obs, p_y_obs, color = :gold, markersize = 7, strokecolor = :black, strokewidth = 0.6)
    end

    # Panel 2: Relative Vorticity
    ax2 = make_map_axis(fig[2, 3], "Vertical Relative Vorticity ζ (10⁻⁵ s⁻¹)")
    hm2 = heatmap!(
        ax2, plot_xs, plot_ys, vort_obs;
        colormap = :balance,
        colorrange = _field_colorrange(vort_obs[]),
        nan_color = :transparent
    )
    Colorbar(fig[2, 4], hm2, label = "Vorticity ζ (10⁻⁵ s⁻¹)")

    # Panel 3: Temperature Cross-Section along section_lat
    ax3 = Axis(fig[3, 1], title = "Zonal Temperature Section T(x, z) at $(round(lats[j_sec], digits=2))°N", xlabel = "Lon (°E)", ylabel = "Depth (m)")
    hm3 = heatmap!(
        ax3, lons, depths, sec_obs;
        colormap = :thermal,
        colorrange = _field_colorrange(sec_obs[]),
        nan_color = :transparent
    )
    Colorbar(fig[3, 2], hm3, label = "Temp (°C)")

    # Panel 4: Sea Surface Elevation η
    ax4 = make_map_axis(fig[3, 3], "Sea Surface Elevation η (cm) [Tides & Setup]")
    hm4 = heatmap!(
        ax4, plot_xs, plot_ys, elev_obs;
        colormap = :delta,
        colorrange = _field_colorrange(elev_obs[]),
        nan_color = :transparent
    )
    Colorbar(fig[3, 4], hm4, label = "Elevation (cm)")

    for ax in (ax1, ax2, ax4)
        if !isnothing(pgrid)
            _draw_projected_overlays!(ax, pgrid, lons, lats, coastline)
            xlims!(ax, pgrid.x_km[1], pgrid.x_km[end])
            ylims!(ax, pgrid.y_km[1], pgrid.y_km[end])
        else
            xlims!(ax, something(domain_lon, extrema(lons))...)
            ylims!(ax, something(domain_lat, extrema(lats))...)
        end
    end
    xlims!(ax3, something(domain_lon, extrema(lons))...)

    # Record animation frames
    println("Recording 4-panel hydrodynamic dashboard ($(total_frames) frames @ $(framerate) fps)...")
    try
        record(fig, output_path, 1:total_frames; framerate = framerate) do frame_step
            curr_hydro = if is_multi_snapshot
                extract_hydrodynamic_dataset(
                    hydrodynamics;
                    depth = query_depth,
                    depth_level = depth_level,
                    time_index = frame_indices[frame_step],
                    domain_lon = dlon_arg,
                    domain_lat = dlat_arg,
                    coastline = coastline
                )
            else
                extract_hydrodynamic_dataset(
                    hydrodynamics;
                    depth = query_depth,
                    depth_level = depth_level,
                    time_seconds = frame_indices[frame_step],
                    domain_lon = dlon_arg,
                    domain_lat = dlat_arg,
                    coastline = coastline
                )
            end

            t_label = _format_frame_time_label(curr_hydro.time_seconds, origin_dt)
            hdr_obs[] = isnothing(title) ?
                "Hydrodynamic Flow & Larval Transport Dashboard | Depth: $(depth_m) m | $(t_label)" :
                "$(title) | Depth: $(depth_m) m | $(t_label)"

            has_bathy_curr = !isnothing(curr_hydro.bathymetry)

            # Update Panel 1
            spd_curr = Float64.(curr_hydro.speed[:, :, k_sel] .* 100.0)
            has_bathy_curr && mask_bathy!(spd_curr, curr_hydro.bathymetry, k_sel; z_val = depth_m)
            spd_obs[] = isnothing(pgrid) ? spd_curr : _reproject_2d_field(spd_curr, pgrid)

            # Update Panel 2 — vorticity is 2-D (nx, ny), no depth index
            vort_curr = Float64.(curr_hydro.vorticity[:, :] .* 100000.0)
            has_bathy_curr && mask_bathy!(vort_curr, curr_hydro.bathymetry, k_sel; z_val = 0.0)
            vort_obs[] = isnothing(pgrid) ? vort_curr : _reproject_2d_field(vort_curr, pgrid)

            # Update Panel 3
            new_sec = zeros(Float64, nx, nz)
            for i in 1:nx, k in 1:nz
                b_val = has_bathy_curr ? curr_hydro.bathymetry[i, j_sec] : -Inf
                new_sec[i, k] = (has_bathy_curr && (b_val >= 0.0 || depths[k] < b_val)) ?
                    NaN : curr_hydro.temperature[i, j_sec, k]
            end
            sec_obs[] = new_sec

            # Update Panel 4
            elev_curr = isnothing(curr_hydro.elevation) ?
                fill(NaN, nx, ny) : Float64.(curr_hydro.elevation .* 100.0)
            has_bathy_curr && mask_bathy!(elev_curr, curr_hydro.bathymetry, k_sel; z_val = 0.0)
            elev_obs[] = isnothing(pgrid) ? elev_curr : _reproject_2d_field(elev_curr, pgrid)

            if do_overlay
                t_p = argmin(abs.(trajectories.times .- curr_hydro.time_seconds))
                a_mask = hasproperty(trajectories, :alive) ?
                    (ndims(trajectories.alive) == 1 ?
                        (trajectories.alive .== true) :
                        (trajectories.alive[:, t_p] .== true)) :
                    trues(size(trajectories.lons, 1))
                px, py = _project_particle_coords(
                    trajectories.lons[a_mask, t_p],
                    trajectories.lats[a_mask, t_p],
                    pgrid
                )
                p_x_obs[] = px
                p_y_obs[] = py
            end
        end
        println("Successfully exported hydrodynamic dashboard to: $(output_path)")
    catch err
        @warn "Hydrodynamic dashboard recording failed: $(err)."
    end

    return output_path
end

"""
    animate_variable(hydrodynamics; variable = :temperature, depth = :surface, ...) -> String

Animate **one variable** of **one depth** from a run, with that variable and depth as the only
two things a caller chooses.

`animate_hydrodynamic_field` is the general animation: it takes a `depth_level`, a time window,
a stride for quivers, trajectories, a bathymetry overlay, and every diagnostic the model
produces. This function exists for the common case — *show me the field, at one depth, over
time* — and it does two things that case needs and the general one cannot know:

* it accepts a **path to a realized run** — the output directory, or its `hydrodynamics.zarr`
  store — and reads it through `load_dataset`, so the grid and the output times come from the
  dataset's own records and the caller does not assemble the frame source by hand;
* `depth = :surface` (the default) resolves to the **shallowest level of that run**, rather
  than to index 1. Index 1 is the deepest level of a written store: its depth axis ascends
  from the bottom, so the "first" level is the seafloor and a caller asking for the surface
  gets an abyss. A number is a depth in metres, negative down, and resolves to the nearest
  level.

Anything else a run can be — an opened model, a JLD2 archive, a NamedTuple — is handed
straight to `animate_hydrodynamic_field`, unchanged.

Which fields are read depends on the variable: temperature needs `T`, salinity needs `S`,
speed needs `u` and `v` (the speed is computed, as everywhere else, as `hypot.(u, v)`), and a
diagnostic such as density needs both. A variable whose store fields are absent is an error
naming what the store carries, rather than a frame of zeros with a plausible colour bar.

Frames are decimated to `frames` at most, because the whole field is held in memory to be
animated: a year of hourly slices of a 345×245×13 grid is ~600 MB per field. `frames` is also
the animation length in seconds at `framerate`.
"""
function animate_variable(
    hydrodynamics;
    variable::Symbol = :temperature,
    depth::Union{Symbol, Real} = :surface,
    depth_level::Union{Nothing, Int} = nothing,
    frames::Int = 24,
    title::Union{Nothing, AbstractString} = nothing,
    output_path::AbstractString = "outputs/variable_animation.gif",
    framerate::Int = 4,
    domain_lon::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    domain_lat::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    coastline::Union{Nothing, AbstractVector{<:NamedTuple}} = nothing
)::String
    # A path that names neither a run store nor a file is not animated. The figure layer's
    # fallback for an unrecognised source is a *synthetic* field, and a caller who mistyped a
    # path would get a plausible animation of a run that does not exist.
    if hydrodynamics isa AbstractString && isnothing(_run_store_dir(hydrodynamics)) &&
       !isfile(hydrodynamics)
        error("No run store and no file at $(hydrodynamics). A path that names neither is " *
              "not animated: the figure layer would otherwise fall back to a synthetic " *
              "field, which is not this run.")
    end

    source = _animation_source(hydrodynamics, variable, frames)

    # The depth is resolved from the source, not from a constant: a run's vertical grid is its
    # own, and the surface level of one is not that of another.
    if depth === :bottom
        kw_bot = (variable = variable,
                  title = something(title, "Hydrodynamic $(variable) at bottom"),
                  output_path = output_path,
                  framerate = framerate,
                  domain_lon = domain_lon,
                  domain_lat = domain_lat,
                  coastline = coastline)
        return animate_hydrodynamic_field(source; depth = :bottom, kw_bot...)
    elseif depth isa Symbol
        depths = collect(Float64, _animation_depths(source))
        if depth === :surface
            z = depths[argmin(abs.(depths))]
        else
            throw(ArgumentError("Unsupported symbolic depth $(repr(depth)); expected :surface, :bottom, or a Real"))
        end
    else
        z = Float64(depth)
    end

    kw = (variable = variable,
          title = something(title, "Hydrodynamic $(variable) at depth $(round(z, digits = 1)) m"),
          output_path = output_path,
          framerate = framerate,
          domain_lon = domain_lon,
          domain_lat = domain_lat,
          coastline = coastline)
    if isnothing(depth_level)
        return animate_hydrodynamic_field(source; depth = z, kw...)
    end
    return animate_hydrodynamic_field(source; depth_level = depth_level, kw...)
end

# Which store fields each variable is drawn from, by the names `extract_hydrodynamic_dataset`
# looks for. The first of each group present in the store is the one used, which is what lets
# the run's own `T` serve a request for `:temperature` without a second mapping to maintain.
const _ANIMATION_SOURCE_FIELDS = Dict{Symbol, Tuple{Vararg{Symbol}}}(
    :temperature => (:temperature, :T, :temp, :theta),
    :salinity => (:salinity, :S, :sal),
    :speed => (:u, :v, :u_velocity, :v_velocity, :u_mean, :v_mean),
    :current => (:u, :v, :u_velocity, :v_velocity, :u_mean, :v_mean),
    :velocity => (:u, :v, :u_velocity, :v_velocity, :u_mean, :v_mean),
    :advection => (:u, :v, :u_velocity, :v_velocity, :u_mean, :v_mean),
    :u_h => (:u, :u_velocity, :u_mean),
    :w => (:w, :w_velocity),
    :vorticity => (:u, :v, :u_velocity, :v_velocity, :u_mean, :v_mean),
    :elevation => (:elevation, :eta),
    :density => (:density, :rho, :temperature, :T, :temp, :salinity, :S, :sal),
    :stratification => (
        :stratification, :N2, :temperature, :T, :temp, :salinity, :S, :sal
    ),
    :diffusion => (:diffusion, :diffusivity, :kappa, :κ),
    :viscosity => (:viscosity, :nu, :ν)
)

"""
    _run_store_dir(path) -> Union{String, Nothing}

The `hydrodynamics.zarr` directory a run's output path names, or `nothing` if it names no run
store. Both spellings are accepted — the output directory, or the store itself — because the
config writes one and the notes and notebooks quote the other.

A store is recognised by opening it, not by the presence of a sidecar: it is a Tethys store,
so `load_dataset` either returns a dataset with variables or it does not, and a directory that opens
as nothing is not a store. The old test — `time.json` and `.zattrs` present — went with the
sidecar those replaced.

Both spellings are tried, in either order being indistinguishable from a wrong answer: the
store itself (`.../hydrodynamics.zarr`) and the output directory that contains it. The notes,
the notebooks and the return value of `attach_output_callback!` are all the first; the config's
`output_path` is the second.
"""
function _run_store_dir(path::AbstractString)
    isdir(path) || return nothing
    for candidate in (path, joinpath(path, "hydrodynamics.zarr"))
        isdir(candidate) || continue
        ds = try
            Tethys.load_dataset(candidate; backend = :zarr)
        catch
            nothing
        end
        isnothing(ds) && continue
        isempty(ds.variables) && continue
        return candidate
    end
    return nothing
end

"""
    _animation_source(hydrodynamics, variable, frames)

The frame source `animate_hydrodynamic_field` should be handed for this run and variable.

A run store is read here, into the NamedTuple the figure layer already accepts; anything else
is returned unchanged. The store is a Tethys store, so this is `load_dataset` plus the dataset's own
variables and dimension records — the same read the larval half uses, and not a walk over Zarr.
That matters beyond tidiness: while the writer put each interval in its own directory, Tethys's
Zarr reader could not open the store at all, so this function had to build the arrays itself, and
so did `store_reader`, and so did the WOA reader. One format, one reader.

Only `frames` intervals are read, spread evenly over the run, because the arrays are held in
memory for the whole animation rather than streamed.
"""
function _animation_source(hydrodynamics, variable::Symbol, frames::Int)
    store = hydrodynamics isa AbstractString ? _run_store_dir(hydrodynamics) : nothing
    isnothing(store) && return hydrodynamics

    ds = Tethys.load_dataset(store; backend = :zarr)
    x_dim = haskey(ds.dims, :lon) ? :lon : :x
    y_dim = haskey(ds.dims, :lat) ? :lat : :y
    lons = collect(Float64, ds.dims[x_dim].coords)
    lats = collect(Float64, ds.dims[y_dim].coords)
    depths = collect(Float64, ds.dims[:depth].coords)
    n_written = store_interval_count(store)
    raw_times = collect(Float64, ds.coords[:time].data)
    times = n_written > 0 && n_written <= length(raw_times) ? raw_times[1:n_written] : raw_times
    fields = collect(keys(ds.variables))

    wanted = String[]
    for alias in get(_ANIMATION_SOURCE_FIELDS, variable, (variable,))
        name = String(alias)
        (name in fields) && (name in wanted || push!(wanted, name))
    end
    isempty(wanted) && error(
        "The store at $(store) does not carry what $(variable) is made of. It carries " *
        "$(fields); $(variable) needs $(get(_ANIMATION_SOURCE_FIELDS, variable, (variable,))).")

    keep = _decimated_indices(length(times), frames)
    data = Dict{Symbol, Array{Float64}}()
    grid_shape = (length(lons), length(lats), length(depths))
    for name in wanted
        var = ds.variables[name]
        nd = ndims(var.data)
        if nd == 4 || nd == 3
            # The time axis is the declared one, not whichever axis happens to be
            # last: a variable's dimension record says where time lives.
            t_axis = _time_axis(var.dims)
            isnothing(t_axis) && error(
                "Field $(name) in $(store) declares no time dimension among " *
                "$([d.name for d in var.dims]); an interval cannot be selected by name.")
            n_t = size(var.data, t_axis)
            for i in keep
                (1 <= i <= n_t) || error(
                    "Interval $(i) is declared by $(store)'s time axis but field $(name) has " *
                    "$(n_t) interval(s). The store and its time axis disagree.")
            end
            first_slice = _select_time(var, keep[1])
            if ndims(first_slice) == 3
                size(first_slice) == grid_shape || error(
                    "Field $(name) in $(store) selects to spatial shape " *
                    "$(size(first_slice)), expected $(grid_shape).")
                arr = Array{Float64, 4}(undef, grid_shape..., length(keep))
                for (m, i) in enumerate(keep)
                    arr[:, :, :, m] = _select_time(var, i)
                end
                data[Symbol(name)] = arr
            elseif ndims(first_slice) == 2
                size(first_slice) == grid_shape[1:2] || error(
                    "Field $(name) in $(store) selects to shape $(size(first_slice)), " *
                    "expected $(grid_shape[1:2]).")
                arr = Array{Float64, 3}(undef, grid_shape[1], grid_shape[2], length(keep))
                for (m, i) in enumerate(keep)
                    arr[:, :, m] = _select_time(var, i)
                end
                data[Symbol(name)] = arr
            else
                error(
                    "Field $(name) in $(store) selects to rank $(ndims(first_slice)) " *
                    "once its time axis is dropped; expected 2-D or 3-D.")
            end
        elseif nd == 2
            data[Symbol(name)] = repeat(Float64.(var.data), 1, 1, length(keep))
        else
            error("Unsupported array rank $(nd) for $(name) in $(store)")
        end
    end

    bathy_mat = read_immersed_bathymetry(store; expected_size = (length(lons), length(lats)))
    is_planar = (get(ds.attrs, "grid_type", "") == "planar_rectilinear") ||
                (x_dim == :x && !haskey(ds.dims, :lon))
    pairs = Pair{Symbol, Any}[:lons => lons, :lats => lats, :depths => depths,
                              :times => times[keep], :bathymetry => bathy_mat,
                              :is_planar => is_planar]
    append!(pairs, [Symbol(k) => v for (k, v) in data])
    return NamedTuple(Tuple(pairs))
end

"""
    _decimated_indices(n, frames) -> Vector{Int}

At most `frames` indices spread over `1:n`, always including both ends. The ends matter: the
first interval is the initial condition and the last is the end of the run, so a decimation
that dropped either would animate a run that is not the one that was asked for.
"""
function _decimated_indices(n::Int, frames::Int)
    n <= 0 && return Int[]
    frames >= n && return collect(1:n)
    frames < 2 && return [1]
    return sort!(unique(round.(Int, range(1, n, length = frames))))
end

"""
    _animation_depths(source) -> Vector{Float64}

The source's vertical axis. For a NamedTuple it is a field; for anything else the figure layer
resolves it, which is its job and is not duplicated here.
"""
function _animation_depths(source)
    hasproperty(source, :depths) && return collect(Float64, source.depths)
    return collect(Float64, extract_hydrodynamic_dataset(source; time_index = 1).depths)
end

