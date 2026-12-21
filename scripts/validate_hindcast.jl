"""
    scripts/validate_hindcast.jl

Quantitative validation and diagnostic skill assessment of a realized TethysFlow
Zarr store against:
1. Lakehouse Parquet bottom-temperature observations (`inputs/observations/bottom`),
   overall and stratified by Scotian Shelf bank/basin, with head-to-head comparison
   against GLORYS12V1 on the exact same observation points.
2. Least-squares M2/S2 barotropic current harmonic analysis at key shelf locations.
3. Velocity stability audit (`max(|u_h|)`, `max(|w|)`, and count of cells exceeding
   3.0 and 5.0 m s⁻¹) across the archived timeseries.

Usage:
    julia --project=. scripts/validate_hindcast.jl [run_dir]
"""

using DataFrames
using Dates
using JSON3
using LinearAlgebra
using NCDatasets
using Statistics
using Tethys
using Tethys.Parquet2
using Zarr

function _skill_metrics(model_vals::Vector{Float64}, obs_vals::Vector{Float64})
    n = length(obs_vals)
    n == 0 && return (n = 0, bias = NaN, rmse = NaN, mae = NaN, r = NaN)
    diff = model_vals .- obs_vals
    bias = mean(diff)
    rmse = sqrt(mean(diff .^ 2))
    mae = mean(abs.(diff))
    r = (n >= 3 && std(model_vals) > 0 && std(obs_vals) > 0) ?
        cor(model_vals, obs_vals) : NaN
    return (n = n, bias = bias, rmse = rmse, mae = mae, r = r)
end

function _harmonic_fit_m2_s2(t_sec::Vector{Float64}, y::Vector{Float64})
    ok = isfinite.(y)
    t = t_sec[ok]
    yv = y[ok]
    length(t) < 24 && return (m2_amp = NaN, m2_phase_deg = NaN, s2_amp = NaN, s2_phase_deg = NaN)
    w_m2 = 2π / (12.4206012 * 3600.0)
    w_s2 = 2π / (12.0 * 3600.0)
    A = hcat(
        ones(length(t)),
        cos.(w_m2 .* t), sin.(w_m2 .* t),
        cos.(w_s2 .* t), sin.(w_s2 .* t)
    )
    coef = A \ yv
    m2_amp = hypot(coef[2], coef[3])
    m2_ph = mod(rad2deg(atan(coef[3], coef[2])), 360.0)
    s2_amp = hypot(coef[4], coef[5])
    s2_ph = mod(rad2deg(atan(coef[5], coef[4])), 360.0)
    return (m2_amp = m2_amp, m2_phase_deg = m2_ph, s2_amp = s2_amp, s2_phase_deg = s2_ph)
end

"""
    _nc_time_datetimes(ds, name = "time") -> Vector{DateTime}

Datetimes of a NetCDF time coordinate. NCDatasets may already return a time type;
otherwise the CF `units` attribute ("<unit> since <epoch>") is parsed.
"""
function _nc_time_datetimes(ds, name = "time")
    haskey(ds, name) || return DateTime[]
    raw = ds[name][:]
    isempty(raw) && return DateTime[]
    first(raw) isa Dates.TimeType && return DateTime.(raw)
    units = string(get(ds[name].attrib, "units", ""))
    m = match(
        r"^\s*(\w+)\s+since\s+(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?",
        units
    )
    isnothing(m) && error("Cannot interpret time units '$(units)' for variable $(name).")
    num(capture, default) = isnothing(capture) ? default : parse(Int, capture)
    epoch = DateTime(
        parse(Int, m.captures[2]), parse(Int, m.captures[3]), parse(Int, m.captures[4]),
        num(m.captures[5], 0), num(m.captures[6], 0), num(m.captures[7], 0)
    )
    unit = lowercase(m.captures[1])
    factor = unit in ("seconds", "second", "secs", "sec", "s") ? 1.0 :
             unit in ("minutes", "minute", "mins", "min") ? 60.0 :
             unit in ("hours", "hour", "hrs", "hr", "h") ? 3600.0 :
             unit in ("days", "day", "d") ? 86400.0 :
             error("Unsupported time unit '$(unit)' for variable $(name).")
    return [epoch + Millisecond(round(Int64, Float64(v) * factor * 1000.0)) for v in raw]
end

function _classify_bank(lon::Float64, lat::Float64)::String
    # The rectangles are approximate and overlap. They are tested in this order
    # and the first match wins, so earlier names take precedence in overlap zones.
    if -60.0 <= lon <= -57.5 && 44.8 <= lat <= 46.2
        return "Misaine Bank"
    elseif -59.8 <= lon <= -57.0 && 43.8 <= lat <= 44.8
        return "Banquereau"
    elseif -62.2 <= lon <= -60.8 && 43.9 <= lat <= 44.8
        return "French / Middle Bank"
    elseif -61.8 <= lon <= -59.5 && 43.2 <= lat <= 44.2
        return "Sable Island Bank"
    elseif -64.0 <= lon <= -62.2 && 43.3 <= lat <= 44.6
        return "Emerald Basin / Central"
    elseif -66.8 <= lon <= -64.0 && 42.2 <= lat <= 44.0
        return "Western / Browns Bank"
    elseif -65.5 <= lon <= -60.0 && 45.6 <= lat <= 49.0
        return "Southern GSL"
    else
        return "Other / Slope"
    end
end

function main()
    run_dir = length(ARGS) >= 1 ? ARGS[1] :
        joinpath("..", "lakehouse", "TethysFlow", "scotian_shelf")
    store = joinpath(run_dir, "hydrodynamics.zarr")
    isdir(store) || error("Hydrodynamics store not found: $(store)")

    attrs = JSON3.read(read(joinpath(store, ".zattrs"), String))
    origin_iso = String(get(attrs, :time_origin_iso, "2019-12-01T00:00:00Z"))
    origin_dt = DateTime(replace(strip(origin_iso), r"Z$" => ""))
    origin_unix = Dates.datetime2unix(origin_dt)

    g = Zarr.zopen(store, "r")
    lons = Float64.(g["lon"][:])
    lats = Float64.(g["lat"][:])
    depths = Float64.(g["depth"][:])
    times = Float64.(g["time"][:])
    nx, ny, nz = length(lons), length(lats), length(depths)
    nt = length(times)

    dt_first = origin_dt + Second(round(Int64, times[1]))
    dt_last = origin_dt + Second(round(Int64, times[end]))
    println("=========================================================================")
    println(" TethysFlow Quantitative Hindcast Validation")
    println("=========================================================================")
    println(" Store   : $(abspath(store))")
    println(" Grid    : $(nx) x $(ny) x $(nz) | $(nt) snapshots")
    println(" Window  : $(Dates.format(dt_first, "yyyy-mm-dd")) to $(Dates.format(dt_last, "yyyy-mm-dd"))")
    println("=========================================================================\n")

    # Precompute deepest wet level k_bot[i, j] from snapshot 1
    T0 = Float64.(g["T"][:, :, :, 1])
    k_bot = zeros(Int, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        for k in 1:nz
            if isfinite(T0[i, j, k])
                k_bot[i, j] = k
                break
            end
        end
    end

    # 1. Load Parquet bottom observations in the exact archived window
    obs_dir = joinpath(run_dir, "inputs", "observations", "bottom")
    if isdir(obs_dir)
        t_lo = times[1]
        t_hi = times[end]
        yr_lo = Dates.year(dt_first)
        yr_hi = Dates.year(dt_last)
        obs_lon = Float64[]; obs_lat = Float64[]; obs_t = Float64[]; obs_val = Float64[]
        for yr in yr_lo:yr_hi
            fp = joinpath(obs_dir, "year=$(yr).parquet")
            isfile(fp) || continue
            df = DataFrame(Parquet2.Dataset(fp); copycols = false)
            for r in 1:nrow(df)
                tv = df.temperature[r]
                (ismissing(tv) || !isfinite(tv) || tv < -2.5 || tv > 35.0) && continue
                tu = df.time_unix[r]
                (ismissing(tu) || !isfinite(tu)) && continue
                t_rel = Float64(tu) - origin_unix
                (t_lo <= t_rel <= t_hi) || continue
                lo = Float64(df.lon[r]); la = Float64(df.lat[r])
                (lons[1] <= lo <= lons[end] && lats[1] <= la <= lats[end]) || continue
                push!(obs_lon, lo); push!(obs_lat, la); push!(obs_t, t_rel); push!(obs_val, Float64(tv))
            end
        end

        # Group observations by nearest snapshot index to read each needed Zarr slice once
        by_snap = Dict{Int, Vector{Int}}()
        for idx in eachindex(obs_t)
            m = argmin(abs.(times .- obs_t[idx]))
            push!(get!(by_snap, m, Int[]), idx)
        end

        # Optional GLORYS12V1 2020 baseline comparison
        glorys_file = joinpath(
            run_dir, "inputs", "boundary_glorys_2020_-72.0_-51.5_39.0_52.5_uv.nc"
        )
        has_glorys = isfile(glorys_file)
        g_lons = Float64[]; g_lats = Float64[]; g_T = Array{Float64, 4}(undef, 0, 0, 0, 0)
        g_times = DateTime[]
        g_kbot = zeros(Int, 0, 0)
        if has_glorys
            NCDataset(glorys_file, "r") do gds
                g_lons = Float64.(gds["longitude"][:])
                g_lats = Float64.(gds["latitude"][:])
                g_times = _nc_time_datetimes(gds)
                raw_g = gds["thetao"][:, :, :, :]
                g_T = Float64.(coalesce.(raw_g, NaN))
            end
            gnx, gny, gnz, _ = size(g_T)
            g_kbot = zeros(Int, gnx, gny)
            for j in 1:gny, i in 1:gnx
                for k in gnz:-1:1
                    if isfinite(g_T[i, j, k, 1])
                        g_kbot[i, j] = k
                        break
                    end
                end
            end
        end

        mod_all = Float64[]; obs_all = Float64[]
        glo_all = Float64[]; obs_glo = Float64[]
        by_bank_mod = Dict{String, Vector{Float64}}()
        by_bank_obs = Dict{String, Vector{Float64}}()
        by_bank_glo = Dict{String, Vector{Float64}}()
        by_bank_gobs = Dict{String, Vector{Float64}}()

        # Sample up to 120 unique snapshot dates evenly if there are many snapshots
        snap_keys = sort(collect(keys(by_snap)))
        if length(snap_keys) > 120
            step = max(1, fld(length(snap_keys), 120))
            snap_keys = snap_keys[1:step:end]
        end

        for m in snap_keys
            T3 = Float64.(g["T"][:, :, :, m])
            dt_m = origin_dt + Second(round(Int64, times[m]))
            yr_m = Dates.year(dt_m)
            # Resolve the GLORYS record from the file's own time coordinate rather
            # than assuming 12 monthly records starting in January.
            gt_idx = 0
            if has_glorys && !isempty(g_times)
                nearest = argmin([abs(Dates.value(t - dt_m)) for t in g_times])
                within_month = abs(Dates.value(g_times[nearest] - dt_m)) <=
                               15 * 86_400_000
                gt_idx = within_month ? nearest : 0
            end
            for idx in by_snap[m]
                lo = obs_lon[idx]; la = obs_lat[idx]; ov = obs_val[idx]
                ii = argmin(abs.(lons .- lo))
                jj = argmin(abs.(lats .- la))
                kb = k_bot[ii, jj]
                kb > 0 || continue
                mv = T3[ii, jj, kb]
                isfinite(mv) || continue
                bank = _classify_bank(lo, la)
                push!(mod_all, mv); push!(obs_all, ov)
                push!(get!(by_bank_mod, bank, Float64[]), mv)
                push!(get!(by_bank_obs, bank, Float64[]), ov)

                if has_glorys && yr_m == 2020 && gt_idx > 0
                    gi = argmin(abs.(g_lons .- lo))
                    gj = argmin(abs.(g_lats .- la))
                    gkb = g_kbot[gi, gj]
                    if gkb > 0
                        gv = g_T[gi, gj, gkb, gt_idx]
                        if isfinite(gv)
                            push!(glo_all, gv); push!(obs_glo, ov)
                            push!(get!(by_bank_glo, bank, Float64[]), gv)
                            push!(get!(by_bank_gobs, bank, Float64[]), ov)
                        end
                    end
                end
            end
        end

        println("1. BOTTOM TEMPERATURE SKILL VS. OBSERVATIONS (Parquet bottom archive)")
        println("   Region                    |     N |  Bias (°C) |  RMSE (°C) |   MAE (°C) |     r  | GLORYS2020 Bias / RMSE")
        println("   " * "-"^104)
        all_m = _skill_metrics(mod_all, obs_all)
        all_g = _skill_metrics(glo_all, obs_glo)
        g_str = all_g.n > 0 ? "$(lpad(round(all_g.bias, digits=2), 5)) / $(lpad(round(all_g.rmse, digits=2), 4)) (n=$(all_g.n))" : "n/a"
        println(
            "   ", rpad("ALL SCOTIAN SHELF", 25), " | ",
            lpad(all_m.n, 5), " | ",
            lpad(round(all_m.bias, digits=2), 10), " | ",
            lpad(round(all_m.rmse, digits=2), 10), " | ",
            lpad(round(all_m.mae, digits=2), 10), " | ",
            lpad(round(all_m.r, digits=3), 6), " | ", g_str
        )
        for bank in [
            "Misaine Bank", "Banquereau", "French / Middle Bank",
            "Sable Island Bank", "Emerald Basin / Central",
            "Western / Browns Bank", "Southern GSL", "Other / Slope"
        ]
            haskey(by_bank_obs, bank) || continue
            bm = _skill_metrics(by_bank_mod[bank], by_bank_obs[bank])
            bg = haskey(by_bank_gobs, bank) ? _skill_metrics(by_bank_glo[bank], by_bank_gobs[bank]) : (n = 0, bias = NaN, rmse = NaN)
            gs = bg.n > 0 ? "$(lpad(round(bg.bias, digits=2), 5)) / $(lpad(round(bg.rmse, digits=2), 4)) (n=$(bg.n))" : "n/a"
            println(
                "   ", rpad(bank, 25), " | ",
                lpad(bm.n, 5), " | ",
                lpad(round(bm.bias, digits=2), 10), " | ",
                lpad(round(bm.rmse, digits=2), 10), " | ",
                lpad(round(bm.mae, digits=2), 10), " | ",
                lpad(round(bm.r, digits=3), 6), " | ", gs
            )
        end
    else
        println("1. Bottom observation Parquet store not found at $(obs_dir); skipped.")
    end

    # 2. Tidal M2 / S2 harmonic analysis on depth-averaged u, v over first 30 days (240 3-hourly snapshots)
    println("\n2. TIDAL HARMONIC CHECK (30-day depth-averaged u, v least-squares M2/S2 fit)")
    n_harm = min(nt, 240)
    t_h = times[1:n_harm]
    tidal_pts = [
        ("Halifax Approach (-63.4, 44.3)", -63.4, 44.3),
        ("Cabot Strait     (-60.2, 47.2)", -60.2, 47.2),
        ("Sable Bank       (-60.5, 43.9)", -60.5, 43.9),
        ("Browns Bank      (-65.8, 42.8)", -65.8, 42.8),
    ]
    println("   Station                        | M2 |u| (cm/s) | M2 |v| (cm/s) | S2 |u| (cm/s) | S2/M2 ratio")
    println("   " * "-"^90)
    for (nm, tlo, tla) in tidal_pts
        ii = argmin(abs.(lons .- tlo))
        jj = argmin(abs.(lats .- tla))
        u_ser = Float64.(g["u"][ii, jj, :, 1:n_harm])
        v_ser = Float64.(g["v"][ii, jj, :, 1:n_harm])
        u_bar = [let col = filter(isfinite, u_ser[:, m]); isempty(col) ? NaN : mean(col) end for m in 1:n_harm]
        v_bar = [let col = filter(isfinite, v_ser[:, m]); isempty(col) ? NaN : mean(col) end for m in 1:n_harm]
        hu = _harmonic_fit_m2_s2(t_h, u_bar)
        hv = _harmonic_fit_m2_s2(t_h, v_bar)
        ratio = isfinite(hu.m2_amp) && hu.m2_amp > 0 ? hu.s2_amp / hu.m2_amp : NaN
        println(
            "   ", rpad(nm, 30), " | ",
            lpad(round(hu.m2_amp * 100, digits=2), 13), " | ",
            lpad(round(hv.m2_amp * 100, digits=2), 13), " | ",
            lpad(round(hu.s2_amp * 100, digits=2), 13), " | ",
            lpad(round(ratio, digits=2), 11)
        )
    end

    # 3. Velocity stability audit across sampled snapshots (every ~15 days + last snapshot)
    println("\n3. VELOCITY STABILITY AUDIT (sampled snapshots across archive)")
    audit_idxs = unique(vcat(round.(Int, range(1, nt, length = min(nt, 36))), nt))
    max_uh_all = 0.0
    max_w_all = 0.0
    n_gt3 = 0
    n_gt5 = 0
    worst_dt = ""
    for m in audit_idxs
        u3 = Float64.(g["u"][:, :, :, m])
        v3 = Float64.(g["v"][:, :, :, m])
        w3 = Float64.(g["w"][:, :, :, m])
        snap_uh = 0.0
        snap_w = 0.0
        @inbounds for idx in eachindex(u3)
            uu = u3[idx]; vv = v3[idx]; ww = w3[idx]
            if isfinite(uu) && isfinite(vv)
                sp = hypot(uu, vv)
                sp > snap_uh && (snap_uh = sp)
                sp > 3.0 && (n_gt3 += 1)
                sp > 5.0 && (n_gt5 += 1)
            end
            if isfinite(ww)
                aw = abs(ww)
                aw > snap_w && (snap_w = aw)
            end
        end
        if snap_uh > max_uh_all
            max_uh_all = snap_uh
            worst_dt = Dates.format(origin_dt + Second(round(Int64, times[m])), "yyyy-mm-dd HH:MM")
        end
        snap_w > max_w_all && (max_w_all = snap_w)
    end
    println("   Sampled snapshots  : $(length(audit_idxs)) / $(nt)")
    println("   Global max |u_h|   : $(round(max_uh_all, digits=3)) m/s (at $(worst_dt))")
    println("   Global max |w|     : $(round(max_w_all, digits=4)) m/s")
    println("   Cells |u_h| > 3 m/s: $(n_gt3) | Cells |u_h| > 5 m/s: $(n_gt5)")
end

main()
