# characterize_regions.jl
# Regional hydrographic and bottom-temperature characterization from the
# archived TethysFlow Scotian Shelf daily habitat store (`habitat_daily.zarr`).
#
# Computes depth, annual and seasonal bottom temperature (T_bot), bottom
# salinity (S_bot), surface temperature (T_surf), summer thermal stratification
# (T_surf - T_bot), near-bed current speed, and the fraction of bottom area
# within cold-water snow crab thermal thresholds (<= 4 C and <= 7 C) across:
#   1. TethysFlow shelf bank, basin, channel, and margin subregions
#   2. DFO snow crab Crab Fishing Areas (N-ENS, S-ENS, CFA 4X)
#
# Outputs:
#   media/regional_hydrography_summary.csv
#   media/fig_regional_bottom_temp_cycles.png
#
# Usage (from the TethysFlow project root):
#   julia --project=. media/characterize_regions.jl

using CairoMakie
using Dates
using DelimitedFiles
using Printf
using Statistics
using Zarr

const MEDIA = @__DIR__
const ROOT = dirname(MEDIA)
const PROJECTS = dirname(ROOT)
const HAB_ZARR = joinpath(
    PROJECTS, "lakehouse", "TethysFlow", "scotian_shelf", "outputs", "habitat_daily.zarr"
)
const CFA_DIR = joinpath(PROJECTS, "lakehouse", "TethysDrift", "data")
const OUT_CSV = joinpath(MEDIA, "regional_hydrography_summary.csv")
const OUT_FIG = joinpath(MEDIA, "fig_regional_bottom_temp_cycles.png")

"""Read a two-column lon,lat CFA boundary polygon file."""
function read_cfa(name::AbstractString)
    path = joinpath(CFA_DIR, name)
    isfile(path) || error("Missing CFA polygon file: $path")
    tbl = readdlm(path, ',', Float64; skipstart = 1)
    size(tbl, 2) == 2 || error("$path must contain lon,lat columns")
    return tbl[:, 1], tbl[:, 2]
end

"""Ray-casting point-in-polygon test."""
function point_in_poly(px::Float64, py::Float64, vx::Vector{Float64}, vy::Vector{Float64})
    n = length(vx)
    inside = false
    j = n
    for i in 1:n
        xi, yi = vx[i], vy[i]
        xj, yj = vx[j], vy[j]
        if ((yi > py) != (yj > py)) &&
           (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
            inside = !inside
        end
        j = i
    end
    return inside
end

"""Exact subregion test matching `scripts/validate_hindcast.jl` plus margins."""
function classify_subregion(lon::Float64, lat::Float64, depth::Float64)
    if -60.0 <= lon <= -57.5 && 44.8 <= lat <= 46.2 && depth < 250.0
        return "Misaine Bank"
    elseif -59.8 <= lon <= -57.0 && 43.8 <= lat <= 44.8 && depth < 250.0
        return "Banquereau"
    elseif -62.2 <= lon <= -60.8 && 43.9 <= lat <= 44.8 && depth < 250.0
        return "French / Middle Bank"
    elseif -61.8 <= lon <= -59.5 && 43.2 <= lat <= 44.2 && depth < 250.0
        return "Sable Island Bank"
    elseif -64.0 <= lon <= -62.2 && 43.3 <= lat <= 44.6
        return "Emerald Basin / Central"
    elseif -66.8 <= lon <= -64.0 && 42.2 <= lat <= 44.0 && depth < 250.0
        return "Western / Browns Bank"
    elseif -65.5 <= lon <= -60.0 && 45.6 <= lat <= 49.0 && depth < 220.0
        return "Southern GSL"
    elseif -61.0 <= lon <= -58.0 && 45.8 <= lat <= 48.0 && depth >= 250.0
        return "Cabot Strait / Laurentian Ch."
    elseif -58.0 <= lon <= -54.0 && 44.8 <= lat <= 47.6 && depth < 250.0
        return "SW Newfoundland / St. Pierre"
    elseif depth >= 250.0 && lat <= 45.2
        return "Scotian Slope / Deep"
    else
        return "Other"
    end
end

# -----------------------------------------------------------------------------
# Load habitat_daily.zarr metadata and coordinates
# -----------------------------------------------------------------------------
isdir(HAB_ZARR) || error("Missing habitat_daily.zarr: $HAB_ZARR")
g = zopen(HAB_ZARR, "r")
println("habitat_daily.zarr arrays: ", sort(collect(keys(g.arrays))))
println("habitat_daily.zarr attrs: ", g.attrs)

lon = Float64.(g.arrays["lon"][:])
lat = Float64.(g.arrays["lat"][:])
depth_raw = Float64.(g.arrays["bottom_depth"][:, :])
t_raw = Float64.(g.arrays["time"][:])
println("sizes: lon=$(size(lon)), lat=$(size(lat)), depth=$(size(depth_raw)), time=$(size(t_raw))")
println("time range: $(extrema(t_raw))")

# Build dates from time array (seconds since 2019-12-01 or 2020-01-01)
t_attrs = g.arrays["time"].attrs
println("time attrs: ", t_attrs)
units_str = string(get(t_attrs, "units", "seconds since 2019-12-01T00:00:00Z"))
m = match(r"^\s*(\w+)\s+since\s+(\d{4})-(\d{1,2})-(\d{1,2})", units_str)
epoch = m === nothing ? Date(2019, 12, 1) :
    Date(parse(Int, m.captures[2]), parse(Int, m.captures[3]), parse(Int, m.captures[4]))
unit_str = m === nothing ? "seconds" : lowercase(m.captures[1])
scale_days = startswith(unit_str, "day") ? 1.0 :
             startswith(unit_str, "hour") ? 1.0 / 24.0 : 1.0 / 86400.0
dates = [epoch + Day(round(Int, v * scale_days)) for v in t_raw]
println("date range: $(dates[1]) to $(dates[end]) (n = $(length(dates)))")

# Select full calendar year 2020 for unbiased annual/seasonal statistics
yr2020 = findall(d -> year(d) == 2020, dates)
isempty(yr2020) && error("No 2020 dates found in habitat_daily.zarr")
d2020 = dates[yr2020]
println("2020 steps: $(length(yr2020)) ($(d2020[1]) to $(d2020[end]))")

# Check array layout (nx, ny, nt) vs (nt, ny, nx)
tbot_arr = g.arrays["T_bot"]
println("size(T_bot) = ", size(tbot_arr))
nx, ny = size(depth_raw)

# Read 2020 fields
T_bot = Float64.(tbot_arr[:, :, yr2020])
S_bot = Float64.(g.arrays["S_bot"][:, :, yr2020])
T_surf = Float64.(g.arrays["T_surf"][:, :, yr2020])
spd_bot = Float64.(g.arrays["speed_bot"][:, :, yr2020])

# Convert bottom_depth to positive meters if stored negative
depth = all(x -> !isfinite(x) || x <= 0.0, depth_raw) ? abs.(depth_raw) : copy(depth_raw)

# Handle 2D vs 1D lon/lat
lon2d = ndims(lon) == 1 ? [lon[i] for i in 1:nx, j in 1:ny] : lon
lat2d = ndims(lat) == 1 ? [lat[j] for i in 1:nx, j in 1:ny] : lat

# Precompute wet mask (finite depth > 0 and finite T_bot on first day)
wet = isfinite.(depth) .& (depth .> 0.0) .& isfinite.(T_bot[:, :, 1])
println("Wet grid cells: $(count(wet)) / $(nx * ny)")

# Read CFA polygons if available
has_cfa = isfile(joinpath(CFA_DIR, "cfanorth.dat"))
cfa_polys = has_cfa ? [
    ("N-ENS (CFA North)", read_cfa("cfanorth.dat")...),
    ("S-ENS (CFA South)", read_cfa("cfasouth.dat")...),
    ("CFA 4X", read_cfa("cfa4x.dat")...),
] : []

# Build cell index masks for each region
sub_names = [
    "Misaine Bank", "Banquereau", "French / Middle Bank", "Sable Island Bank",
    "Emerald Basin / Central", "Western / Browns Bank", "Southern GSL",
    "Cabot Strait / Laurentian Ch.", "SW Newfoundland / St. Pierre",
    "Scotian Slope / Deep",
]
region_masks = Dict{String, Vector{CartesianIndex{2}}}()
for name in sub_names
    region_masks[name] = CartesianIndex{2}[]
end
for (cname, _, _) in cfa_polys
    region_masks[cname] = CartesianIndex{2}[]
end

for i in 1:nx, j in 1:ny
    wet[i, j] || continue
    lo, la, dp = lon2d[i, j], lat2d[i, j], depth[i, j]
    rname = classify_subregion(lo, la, dp)
    if haskey(region_masks, rname)
        push!(region_masks[rname], CartesianIndex(i, j))
    end
    for (cname, vx, vy) in cfa_polys
        if point_in_poly(lo, la, vx, vy)
            push!(region_masks[cname], CartesianIndex(i, j))
        end
    end
end

# Seasonal index sets within 2020
idx_jfm = findall(d -> month(d) in (1, 2, 3), d2020)
idx_amj = findall(d -> month(d) in (4, 5, 6), d2020)
idx_jas = findall(d -> month(d) in (7, 8, 9), d2020)
idx_ond = findall(d -> month(d) in (10, 11, 12), d2020)

function finite_stats(arr)
    vals = filter(isfinite, arr)
    isempty(vals) && return (NaN, NaN, NaN, NaN, NaN)
    return (mean(vals), std(vals), median(vals), quantile(vals, 0.1), quantile(vals, 0.9))
end

all_order = vcat(sub_names, [c[1] for c in cfa_polys])
ts_med = Dict{String, Vector{Float64}}()
ts_q25 = Dict{String, Vector{Float64}}()
ts_q75 = Dict{String, Vector{Float64}}()

open(OUT_CSV, "w") do io
    println(io, "# Regional hydrographic and bottom-temperature summary (calendar year 2020).")
    println(io, "# Source: lakehouse/TethysFlow/scotian_shelf/outputs/habitat_daily.zarr " *
                "(n_days = $(length(yr2020))).")
    println(io, "group,region,n_cells,depth_med_m,depth_p10_m,depth_p90_m," *
                "tbot_mean_c,tbot_sd_c,tbot_med_c,tbot_jfm_c,tbot_amj_c," *
                "tbot_jas_c,tbot_ond_c,tbot_amp_c,frac_le_4c,frac_le_7c," *
                "sbot_mean_psu,tsurf_jfm_c,tsurf_jas_c,dT_surf_bot_jas_c," *
                "speed_bot_mean_ms,speed_bot_p90_ms")
    for name in all_order
        cells = region_masks[name]
        grp = name in sub_names ? "subregion" : "cfa"
        nc = length(cells)
        nc == 0 && continue
        deps = [depth[c] for c in cells]
        tb = Array{Float64}(undef, nc, length(yr2020))
        sb = Array{Float64}(undef, nc, length(yr2020))
        ts = Array{Float64}(undef, nc, length(yr2020))
        sp = Array{Float64}(undef, nc, length(yr2020))
        for (k, c) in enumerate(cells)
            tb[k, :] = view(T_bot, c[1], c[2], :)
            sb[k, :] = view(S_bot, c[1], c[2], :)
            ts[k, :] = view(T_surf, c[1], c[2], :)
            sp[k, :] = view(spd_bot, c[1], c[2], :)
        end
        # Daily spatial medians and IQR for figure
        nt = length(yr2020)
        meds = fill(NaN, nt)
        q25s = fill(NaN, nt)
        q75s = fill(NaN, nt)
        for t in 1:nt
            v = filter(isfinite, view(tb, :, t))
            if !isempty(v)
                meds[t] = median(v)
                q25s[t] = quantile(v, 0.25)
                q75s[t] = quantile(v, 0.75)
            end
        end
        ts_med[name] = meds
        ts_q25[name] = q25s
        ts_q75[name] = q75s

        tb_mean, tb_sd, tb_med, _, _ = finite_stats(tb)
        tb_jfm = finite_stats(view(tb, :, idx_jfm))[1]
        tb_amj = finite_stats(view(tb, :, idx_amj))[1]
        tb_jas = finite_stats(view(tb, :, idx_jas))[1]
        tb_ond = finite_stats(view(tb, :, idx_ond))[1]
        fin_meds = filter(isfinite, meds)
        tb_amp = isempty(fin_meds) ? NaN : maximum(fin_meds) - minimum(fin_meds)

        tb_fin = filter(isfinite, tb)
        f4 = isempty(tb_fin) ? NaN : count(<=(4.0), tb_fin) / length(tb_fin)
        f7 = isempty(tb_fin) ? NaN : count(<=(7.0), tb_fin) / length(tb_fin)

        sb_mean = finite_stats(sb)[1]
        ts_jfm = finite_stats(view(ts, :, idx_jfm))[1]
        ts_jas = finite_stats(view(ts, :, idx_jas))[1]
        dt_jas = ts_jas - tb_jas
        sp_mean, _, _, _, sp_p90 = finite_stats(sp)

        @printf(
            io,
            "%s,%s,%d,%.1f,%.1f,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f\n",
            grp, name, nc,
            median(deps), quantile(deps, 0.1), quantile(deps, 0.9),
            tb_mean, tb_sd, tb_med, tb_jfm, tb_amj, tb_jas, tb_ond, tb_amp,
            f4, f7, sb_mean, ts_jfm, ts_jas, dt_jas, sp_mean, sp_p90
        )
    end
end
println("Wrote regional summary CSV: $OUT_CSV")

# -----------------------------------------------------------------------------
# Plot seasonal bottom-temperature cycles (2 panels: subregions & CFAs)
# -----------------------------------------------------------------------------
doy = dayofyear.(d2020)
month_starts = [1, 32, 61, 92, 122, 153, 183, 214, 245, 275, 306, 336]
month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

fig = Figure(size = (1320, 580), fontsize = 12)
Label(
    fig[0, 1:2],
    "Seasonal Bottom Temperature Cycles by Subregion and Crab Fishing Area (2020)",
    fontsize = 15, font = :bold
)

ax1 = Axis(
    fig[1, 1],
    title = "A. Scotian Shelf, GSL, and margin subregions (spatial median)",
    xlabel = "Month (2020)", ylabel = "Bottom Temperature (°C)",
    xticks = (month_starts, month_labels)
)
sub_palette = [
    ("Misaine Bank", :steelblue4),
    ("Banquereau", :deepskyblue3),
    ("Sable Island Bank", :goldenrod3),
    ("Emerald Basin / Central", :firebrick3),
    ("Western / Browns Bank", :darkorange3),
    ("Southern GSL", :purple4),
    ("Cabot Strait / Laurentian Ch.", :black),
    ("SW Newfoundland / St. Pierre", :seagreen4),
]
for (name, col) in sub_palette
    haskey(ts_med, name) || continue
    lines!(ax1, doy, ts_med[name]; color = col, linewidth = 2.0, label = name)
end
hlines!(ax1, [4.0]; color = :grey35, linestyle = :dash, linewidth = 1.0)
hlines!(ax1, [7.0]; color = :grey35, linestyle = :dot, linewidth = 1.2)
text!(ax1, 360, 4.15; text = "4 °C core", align = (:right, :bottom), fontsize = 9, color = :grey30)
text!(ax1, 360, 7.15; text = "7 °C ceiling", align = (:right, :bottom), fontsize = 9, color = :grey30)
ylims!(ax1, 0.0, 12.5)
xlims!(ax1, 1, 366)

ax2 = Axis(
    fig[1, 2],
    title = "B. Snow Crab CFAs (spatial median and IQR)",
    xlabel = "Month (2020)", ylabel = "Bottom Temperature (°C)",
    xticks = (month_starts, month_labels)
)
cfa_palette = [
    ("N-ENS (CFA North)", :dodgerblue3),
    ("S-ENS (CFA South)", :seagreen4),
    ("CFA 4X", :darkorange3),
]
for (name, col) in cfa_palette
    haskey(ts_med, name) || continue
    band!(ax2, doy, ts_q25[name], ts_q75[name]; color = (col, 0.20))
    lines!(ax2, doy, ts_med[name]; color = col, linewidth = 2.4, label = name)
end
hlines!(ax2, [4.0]; color = :grey35, linestyle = :dash, linewidth = 1.0)
hlines!(ax2, [7.0]; color = :grey35, linestyle = :dot, linewidth = 1.2)
text!(ax2, 360, 4.15; text = "4 °C core", align = (:right, :bottom), fontsize = 9, color = :grey30)
text!(ax2, 360, 7.15; text = "7 °C ceiling", align = (:right, :bottom), fontsize = 9, color = :grey30)
ylims!(ax2, 0.0, 12.5)
xlims!(ax2, 1, 366)

Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 3, labelsize = 9, framevisible = false)
Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 1, labelsize = 10, framevisible = false)
rowgap!(fig.layout, 6)
colgap!(fig.layout, 18)
save(OUT_FIG, fig; px_per_unit = 2)
println("Wrote figure: $OUT_FIG")
