"""
    media/generate_figures.jl

Generate publication figures for `TethysFlow.md` into `media/` using the
compact daily benthic-habitat Zarr store (`outputs/habitat_daily.zarr`) and
the Lakehouse Parquet bottom-temperature archive (`inputs/observations/bottom`).

Figures written to `media/`:
- `fig_domain_bathymetry.png`    : Projected Lambert domain bathymetry and major banks
- `fig_bottom_temp_seasons.png`  : Winter vs. summer bottom temperature (projected LCC)
- `fig_validation_skill.png`     : Observed vs. simulated bottom temperature scatter & bank RMSE

Usage:
    julia --project=. media/generate_figures.jl [run_dir]
"""

using CairoMakie
using DataFrames
using Dates
using JSON3
using Statistics
using Tethys
using Tethys.Parquet2
using Zarr

const FIG_DIR = @__DIR__

function _project_grid_2d(
    lons::Vector{Float64},
    lats::Vector{Float64},
    field::AbstractMatrix{<:Real},
    proj;
    max_dim::Int = 420
)
    nx_g, ny_g = length(lons), length(lats)
    x_lo, x_hi = Inf, -Inf
    y_lo, y_hi = Inf, -Inf
    for j in 1:ny_g, i in 1:nx_g
        isfinite(field[i, j]) || continue
        xm, ym = Tethys.project_forward(proj, lons[i], lats[j])
        xk, yk = xm * 1e-3, ym * 1e-3
        xk < x_lo && (x_lo = xk); xk > x_hi && (x_hi = xk)
        yk < y_lo && (y_lo = yk); yk > y_hi && (y_hi = yk)
    end
    dx_s = max(x_hi - x_lo, 1.0)
    dy_s = max(y_hi - y_lo, 1.0)
    tnx = max_dim
    tny = max(120, round(Int, max_dim * (dy_s / dx_s)))
    x_km = collect(range(x_lo, x_hi; length = tnx))
    y_km = collect(range(y_lo, y_hi; length = tny))
    out = fill(NaN, tnx, tny)
    lon_min, lon_max = lons[1], lons[end]
    lat_min, lat_max = lats[1], lats[end]
    @inbounds for jj in 1:tny, ii in 1:tnx
        lo, la = Tethys.project_inverse(proj, x_km[ii] * 1e3, y_km[jj] * 1e3)
        (lon_min <= lo <= lon_max && lat_min <= la <= lat_max) || continue
        ia = clamp(searchsortedlast(lons, lo), 1, nx_g - 1)
        ja = clamp(searchsortedlast(lats, la), 1, ny_g - 1)
        tx = clamp((lo - lons[ia]) / max(lons[ia + 1] - lons[ia], 1e-12), 0.0, 1.0)
        ty = clamp((la - lats[ja]) / max(lats[ja + 1] - lats[ja], 1e-12), 0.0, 1.0)
        v00 = Float64(field[ia, ja]); v10 = Float64(field[ia + 1, ja])
        v01 = Float64(field[ia, ja + 1]); v11 = Float64(field[ia + 1, ja + 1])
        # Renormalize across the finite corners, as the main output path does: a
        # wet cell beside one dry corner is still a value, not a hole.
        num = 0.0
        den = 0.0
        for (w, val) in (((1 - tx) * (1 - ty), v00), (tx * (1 - ty), v10),
                         ((1 - tx) * ty, v01), (tx * ty, v11))
            isfinite(val) || continue
            num += w * val
            den += w
        end
        den > 0.0 && (out[ii, jj] = num / den)
    end
    return (x_km = x_km, y_km = y_km, data = out)
end

function _load_projected_coastline(run_dir::String, proj, lon_ext, lat_ext)
    cpath = joinpath(run_dir, "inputs", "coastline.parquet")
    polys = isfile(cpath) ? Tethys.load_coastline_polygons(cpath) : Tethys.SCOTIAN_SHELF_COASTLINE
    segs = Tuple{Vector{Float64}, Vector{Float64}}[]
    for p in polys
        (hasproperty(p, :lons) && hasproperty(p, :lats) && length(p.lons) >= 2) || continue
        xlo, xhi = extrema(p.lons); ylo, yhi = extrema(p.lats)
        (xhi >= lon_ext[1] && xlo <= lon_ext[2] && yhi >= lat_ext[1] && ylo <= lat_ext[2]) || continue
        n = length(p.lons)
        xs = Vector{Float64}(undef, n); ys = Vector{Float64}(undef, n)
        for k in 1:n
            xm, ym = Tethys.project_forward(proj, Float64(p.lons[k]), Float64(p.lats[k]))
            xs[k] = xm * 1e-3; ys[k] = ym * 1e-3
        end
        push!(segs, (xs, ys))
    end
    return segs
end

function _draw_coast!(ax, segs)
    for (xs, ys) in segs
        lines!(ax, xs, ys; color = (:black, 0.7), linewidth = 0.75)
    end
end

function _extract_bottom_slice(T3::AbstractArray{<:Real, 3}, k_bot::Matrix{Int})::Matrix{Float64}
    nx, ny = size(k_bot)
    out = fill(NaN, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        kb = k_bot[i, j]
        kb > 0 && (out[i, j] = Float64(T3[i, j, kb]))
    end
    return out
end

function main()
    run_dir = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "..", "lakehouse", "TethysFlow", "scotian_shelf")
    hab_zarr = joinpath(run_dir, "outputs", "habitat_daily.zarr")
    hydro_zarr = joinpath(run_dir, "hydrodynamics.zarr")

    use_hab = isdir(hab_zarr) && isfile(joinpath(hab_zarr, "T_bot", ".zarray")) &&
              let zg_t = Zarr.zopen(hab_zarr, "r")
                  any(isfinite, Float64.(zg_t["T_bot"][:, :, end]))
              end
    src_zarr = use_hab ? hab_zarr : hydro_zarr
    isdir(src_zarr) || error("Neither habitat_daily.zarr nor hydrodynamics.zarr found in $(run_dir).")

    attrs = JSON3.read(read(joinpath(src_zarr, ".zattrs"), String))
    origin_iso = String(get(attrs, :time_origin_iso, "2019-12-01T00:00:00Z"))
    origin_dt = DateTime(replace(strip(origin_iso), r"Z$" => ""))
    origin_unix = Dates.datetime2unix(origin_dt)

    proj = Tethys.build_projection(;
        projection = "lambert",
        lon_center = Float64(get(attrs, :lon_center, -61.5)),
        lat_center = Float64(get(attrs, :lat_center, 45.95)),
        lat_1 = 42.5, lat_2 = 48.5,
        rotation_deg = Float64(get(attrs, :rotation_deg, 24.5))
    )

    zg = Zarr.zopen(src_zarr, "r")
    lons = Float64.(zg["lon"][:])
    lats = Float64.(zg["lat"][:])
    times = Float64.(zg["time"][:])
    nx, ny = length(lons), length(lats)

    k_bot = zeros(Int, nx, ny)
    bathy = if use_hab
        Float64.(zg["bottom_depth"][:, :])
    else
        depths = Float64.(zg["depth"][:])
        T0 = Float64.(zg["T"][:, :, :, 1])
        zb = fill(NaN, nx, ny)
        @inbounds for j in 1:ny, i in 1:nx
            for k in eachindex(depths)
                if isfinite(T0[i, j, k])
                    k_bot[i, j] = k
                    zb[i, j] = depths[k]
                    break
                end
            end
        end
        zb
    end
    read_Tbot(idx::Int) = use_hab ?
        Float64.(zg["T_bot"][:, :, idx]) :
        _extract_bottom_slice(zg["T"][:, :, :, idx], k_bot)

    segs = _load_projected_coastline(run_dir, proj, extrema(lons), extrema(lats))

    # --- Figure 1: Domain Bathymetry ---
    pb = _project_grid_2d(lons, lats, -bathy, proj)
    fig1 = Figure(size = (960, 680), fontsize = 13)
    ax1 = Axis(
        fig1[1, 1];
        title = "Scotian Shelf–Southern GSL Model Domain Bathymetry (2.0 km LCC)",
        xlabel = "Along-shelf x (km, LCC)",
        ylabel = "Cross-shelf y (km, LCC)",
        aspect = DataAspect()
    )
    hm1 = heatmap!(ax1, pb.x_km, pb.y_km, pb.data;
        colormap = :deep, colorrange = (0.0, 500.0), nan_color = :transparent)
    contour!(ax1, pb.x_km, pb.y_km, pb.data;
        levels = [50.0, 100.0, 200.0, 400.0], color = (:white, 0.5), linewidth = 0.8)
    _draw_coast!(ax1, segs)
    for (lbl, lo, la) in [
        ("Misaine", -58.8, 45.4), ("Banquereau", -58.4, 44.4),
        ("Sable", -60.5, 43.9), ("Emerald", -63.0, 44.0),
        ("Browns", -65.8, 42.8), ("Cabot Str.", -60.1, 47.2)
    ]
        xm, ym = Tethys.project_forward(proj, lo, la)
        text!(ax1, xm * 1e-3, ym * 1e-3; text = lbl, color = :white,
              fontsize = 11, font = :bold, align = (:center, :center))
    end
    xlims!(ax1, pb.x_km[1], pb.x_km[end]); ylims!(ax1, pb.y_km[1], pb.y_km[end])
    Colorbar(fig1[1, 2], hm1; label = "Water Depth (m)")
    save(joinpath(FIG_DIR, "fig_domain_bathymetry.png"), fig1; px_per_unit = 2)
    println("Wrote media/fig_domain_bathymetry.png")

    # --- Figure 2: Winter vs Summer Bottom Temperature ---
    d_win = argmin(abs.(times .- Dates.value(Second(DateTime(2020, 3, 15) - origin_dt))))
    d_sum = argmin(abs.(times .- Dates.value(Second(DateTime(2020, 8, 15) - origin_dt))))
    p_win = _project_grid_2d(lons, lats, read_Tbot(d_win), proj)
    p_sum = _project_grid_2d(lons, lats, read_Tbot(d_sum), proj)

    fig2 = Figure(size = (1280, 560), fontsize = 12)
    # Scale the colour range to the data instead of saturating above a fixed cap.
    finite_vals = filter(isfinite, vcat(vec(p_win.data), vec(p_sum.data)))
    crange = isempty(finite_vals) ? (-1.5, 11.0) : extrema(finite_vals)
    ax2a = Axis(fig2[1, 1]; title = "Bottom Temperature — 2020-03-15 (Winter)",
        xlabel = "Along-shelf x (km, LCC)", ylabel = "Cross-shelf y (km, LCC)", aspect = DataAspect())
    hm2 = heatmap!(ax2a, p_win.x_km, p_win.y_km, p_win.data;
        colormap = Reverse(:RdYlBu), colorrange = crange, nan_color = :transparent)
    _draw_coast!(ax2a, segs)
    xlims!(ax2a, p_win.x_km[1], p_win.x_km[end]); ylims!(ax2a, p_win.y_km[1], p_win.y_km[end])

    ax2b = Axis(fig2[1, 2]; title = "Bottom Temperature — 2020-08-15 (Summer)",
        xlabel = "Along-shelf x (km, LCC)", ylabel = "", aspect = DataAspect())
    heatmap!(ax2b, p_sum.x_km, p_sum.y_km, p_sum.data;
        colormap = Reverse(:RdYlBu), colorrange = crange, nan_color = :transparent)
    _draw_coast!(ax2b, segs)
    xlims!(ax2b, p_sum.x_km[1], p_sum.x_km[end]); ylims!(ax2b, p_sum.y_km[1], p_sum.y_km[end])
    Colorbar(fig2[1, 3], hm2; label = "Bottom Temperature (°C)")
    save(joinpath(FIG_DIR, "fig_bottom_temp_seasons.png"), fig2; px_per_unit = 2)
    println("Wrote media/fig_bottom_temp_seasons.png")

    # --- Figure 3: Observed vs Simulated Bottom Temperature Scatter ---
    obs_dir = joinpath(run_dir, "inputs", "observations", "bottom")
    if isdir(obs_dir)
        obs_v = Float64[]; mod_v = Float64[]
        t_lo, t_hi = times[1], times[end]
        by_snap = Dict{Int, Vector{Tuple{Float64, Float64, Float64}}}()
        for yr in Dates.year(origin_dt + Second(round(Int64, t_lo))):Dates.year(origin_dt + Second(round(Int64, t_hi)))
            fp = joinpath(obs_dir, "year=$(yr).parquet")
            isfile(fp) || continue
            df = DataFrame(Parquet2.Dataset(fp); copycols = false)
            for r in 1:nrow(df)
                tv = df.temperature[r]
                (ismissing(tv) || !isfinite(tv) || tv < -2.5 || tv > 35.0) && continue
                tu = df.time_unix[r]
                (ismissing(tu) || !isfinite(tu)) && continue
                tr = Float64(tu) - origin_unix
                (t_lo <= tr <= t_hi) || continue
                lo = Float64(df.lon[r]); la = Float64(df.lat[r])
                (lons[1] <= lo <= lons[end] && lats[1] <= la <= lats[end]) || continue
                di = argmin(abs.(times .- tr))
                push!(get!(by_snap, di, Tuple{Float64, Float64, Float64}[]), (lo, la, Float64(tv)))
            end
        end
        snap_keys = sort(collect(keys(by_snap)))
        if !use_hab && length(snap_keys) > 60
            step = max(1, fld(length(snap_keys), 60))
            snap_keys = snap_keys[1:step:end]
        end
        for di in snap_keys
            T2 = read_Tbot(di)
            for (lo, la, ov) in by_snap[di]
                ii = argmin(abs.(lons .- lo)); jj = argmin(abs.(lats .- la))
                mv = T2[ii, jj]
                isfinite(mv) || continue
                push!(obs_v, ov); push!(mod_v, mv)
            end
        end
        if length(obs_v) >= 10
            diff = mod_v .- obs_v
            bias = round(mean(diff); digits = 2)
            rmse = round(sqrt(mean(diff .^ 2)); digits = 2)
            rval = round(cor(mod_v, obs_v); digits = 3)
            fig3 = Figure(size = (720, 620), fontsize = 13)
            ax3 = Axis(
                fig3[1, 1];
                title = "Bottom Temperature Skill (N = $(length(obs_v)), Bias = $(bias) °C, RMSE = $(rmse) °C, r = $(rval))",
                xlabel = "Observed Bottom Temperature (°C)",
                ylabel = "Simulated Bottom Temperature (°C)",
                aspect = DataAspect()
            )
            scatter!(ax3, obs_v, mod_v; color = (:steelblue, 0.25), markersize = 4)
            lines!(ax3, [-2.0, 16.0], [-2.0, 16.0]; color = :firebrick, linestyle = :dash, linewidth = 1.5)
            xlims!(ax3, -2.0, 16.0); ylims!(ax3, -2.0, 16.0)
            save(joinpath(FIG_DIR, "fig_validation_skill.png"), fig3; px_per_unit = 2)
            println("Wrote media/fig_validation_skill.png")
        end
    end
end

main()
