"""
    scripts/extract_habitat_archive.jl

Distill a full 3-hourly 3D `hydrodynamics.zarr` archive into a compact,
Blosc+Zstd-compressed daily benthic-habitat Tethys Zarr Lakehouse store
(`outputs/habitat_daily.zarr`) suitable for fast multi-decade snow crab and
groundfish habitat reanalyses.

Variables written (Float32, chunked along `(lon, lat, time)`):
- `T_bot(lon, lat, time)`      : Daily bottom temperature (°C)
- `S_bot(lon, lat, time)`      : Daily bottom salinity (PSU)
- `T_surf(lon, lat, time)`     : Daily surface temperature (°C)
- `S_surf(lon, lat, time)`     : Daily surface salinity (PSU)
- `T_50m(lon, lat, time)`      : Daily Cold Intermediate Layer temperature (~50 m, °C)
- `u_bot(lon, lat, time)`      : Daily bottom zonal velocity (m s⁻¹)
- `v_bot(lon, lat, time)`      : Daily bottom meridional velocity (m s⁻¹)
- `speed_bot(lon, lat, time)`  : Daily bottom current speed (m s⁻¹)
- `bottom_depth(lon, lat)`     : Deepest wet cell center depth (m, negative down)

Usage:
    julia --project=. scripts/extract_habitat_archive.jl [run_dir] [out_zarr]
"""

using Dates
using JSON3
using Statistics
using Zarr

function _dir_size_bytes(path::AbstractString)::Int64
    total = Int64(0)
    for (root, _, files) in walkdir(path)
        for f in files
            total += filesize(joinpath(root, f))
        end
    end
    return total
end

function main()
    t_start = time()
    run_dir = length(ARGS) >= 1 ? ARGS[1] :
        joinpath("..", "lakehouse", "TethysFlow", "scotian_shelf")
    store = joinpath(run_dir, "hydrodynamics.zarr")
    isdir(store) || error("Hydrodynamics store not found: $(store)")
    out_zarr = length(ARGS) >= 2 ? ARGS[2] :
        joinpath(run_dir, "outputs", "habitat_daily.zarr")

    attrs = JSON3.read(read(joinpath(store, ".zattrs"), String))
    origin_iso = String(get(attrs, :time_origin_iso, "2019-12-01T00:00:00Z"))
    origin_dt = DateTime(replace(strip(origin_iso), r"Z$" => ""))

    g = Zarr.zopen(store, "r")
    lons = Float64.(g["lon"][:])
    lats = Float64.(g["lat"][:])
    depths = Float64.(g["depth"][:])
    times = Float64.(g["time"][:])
    nx, ny, nz = length(lons), length(lats), length(depths)
    nt = length(times)

    k_surf = argmin(abs.(depths))
    k_50 = argmin(abs.(depths .- (-50.0)))

    T0 = Float64.(g["T"][:, :, :, 1])
    k_bot = zeros(Int, nx, ny)
    z_bot = fill(NaN32, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        for k in 1:nz
            if isfinite(T0[i, j, k])
                k_bot[i, j] = k
                z_bot[i, j] = Float32(depths[k])
                break
            end
        end
    end

    # Select one snapshot per calendar day
    day_indices = Int[]
    day_times = Float64[]
    last_day = Date(1900, 1, 1)
    for m in 1:nt
        d = Date(origin_dt + Second(round(Int64, times[m])))
        if d != last_day
            push!(day_indices, m)
            push!(day_times, times[m])
            last_day = d
        end
    end
    ndays = length(day_indices)
    println("Extracting $(ndays) daily habitat frames ($(nx) x $(ny)) -> $(out_zarr)...")

    isdir(out_zarr) && rm(out_zarr; recursive = true, force = true)
    mkpath(dirname(out_zarr))

    compressor = Zarr.BloscCompressor(cname = "zstd", clevel = 5, shuffle = true)
    out_attrs = Dict{String, Any}(
        "title" => "TethysFlow Daily Benthic Habitat Archive",
        "source_store" => abspath(store),
        "time_origin_iso" => origin_iso,
        "lon_center" => Float64(get(attrs, :lon_center, -61.5)),
        "lat_center" => Float64(get(attrs, :lat_center, 45.95)),
        "rotation_deg" => Float64(get(attrs, :rotation_deg, 24.5)),
        "grid_type" => String(get(attrs, :grid_type, "geographic_reprojected")),
    )
    zg = Zarr.zgroup(out_zarr; attrs = out_attrs)

    z_lon = Zarr.zcreate(
        Float64, zg, "lon", nx;
        chunks = (nx,), compressor = compressor,
        attrs = Dict("_ARRAY_DIMENSIONS" => ["lon"], "units" => "degrees_east")
    )
    z_lon[:] = lons

    z_lat = Zarr.zcreate(
        Float64, zg, "lat", ny;
        chunks = (ny,), compressor = compressor,
        attrs = Dict("_ARRAY_DIMENSIONS" => ["lat"], "units" => "degrees_north")
    )
    z_lat[:] = lats

    z_time = Zarr.zcreate(
        Float64, zg, "time", ndays;
        chunks = (ndays,), compressor = compressor,
        attrs = Dict("_ARRAY_DIMENSIONS" => ["time"], "units" => "seconds since $(origin_iso)")
    )
    z_time[:] = day_times

    z_bathy = Zarr.zcreate(
        Float32, zg, "bottom_depth", nx, ny;
        chunks = (nx, ny), compressor = compressor, fill_value = NaN32,
        attrs = Dict("_ARRAY_DIMENSIONS" => ["lon", "lat"], "units" => "m")
    )
    z_bathy[:, :] = z_bot

    t_chunk = min(32, ndays)
    make_3d(name, units, long_name) = Zarr.zcreate(
        Float32, zg, name, nx, ny, ndays;
        chunks = (nx, ny, t_chunk), compressor = compressor, fill_value = NaN32,
        attrs = Dict(
            "_ARRAY_DIMENSIONS" => ["lon", "lat", "time"],
            "units" => units,
            "long_name" => long_name
        )
    )

    v_Tbot = make_3d("T_bot", "degree_Celsius", "Bottom potential temperature")
    v_Sbot = make_3d("S_bot", "PSU", "Bottom practical salinity")
    v_Tsrf = make_3d("T_surf", "degree_Celsius", "Surface potential temperature")
    v_Ssrf = make_3d("S_surf", "PSU", "Surface practical salinity")
    v_T50  = make_3d("T_50m", "degree_Celsius", "Cold Intermediate Layer temperature (~50 m)")
    v_ubot = make_3d("u_bot", "m s-1", "Bottom zonal velocity")
    v_vbot = make_3d("v_bot", "m s-1", "Bottom meridional velocity")
    v_sbot = make_3d("speed_bot", "m s-1", "Bottom current speed")

    # Process in t_chunk batches so each Zarr chunk is written once without recompression
    for b_start in 1:t_chunk:ndays
        b_end = min(b_start + t_chunk - 1, ndays)
        nb = b_end - b_start + 1
        b_Tb = fill(NaN32, nx, ny, nb)
        b_Sb = fill(NaN32, nx, ny, nb)
        b_Ts = fill(NaN32, nx, ny, nb)
        b_Ss = fill(NaN32, nx, ny, nb)
        b_T5 = fill(NaN32, nx, ny, nb)
        b_ub = fill(NaN32, nx, ny, nb)
        b_vb = fill(NaN32, nx, ny, nb)
        b_sp = fill(NaN32, nx, ny, nb)

        for (loc, d_idx) in enumerate(b_start:b_end)
            m = day_indices[d_idx]
            T3 = g["T"][:, :, :, m]
            S3 = g["S"][:, :, :, m]
            u3 = g["u"][:, :, :, m]
            v3 = g["v"][:, :, :, m]
            @inbounds for j in 1:ny, i in 1:nx
                kb = k_bot[i, j]
                kb == 0 && continue
                b_Tb[i, j, loc] = Float32(T3[i, j, kb])
                b_Sb[i, j, loc] = Float32(S3[i, j, kb])
                b_Ts[i, j, loc] = Float32(T3[i, j, k_surf])
                b_Ss[i, j, loc] = Float32(S3[i, j, k_surf])
                b_T5[i, j, loc] = Float32(T3[i, j, k_50])
                ub = Float32(u3[i, j, kb])
                vb = Float32(v3[i, j, kb])
                b_ub[i, j, loc] = ub
                b_vb[i, j, loc] = vb
                b_sp[i, j, loc] = (isfinite(ub) && isfinite(vb)) ? hypot(ub, vb) : NaN32
            end
        end

        v_Tbot[:, :, b_start:b_end] = b_Tb
        v_Sbot[:, :, b_start:b_end] = b_Sb
        v_Tsrf[:, :, b_start:b_end] = b_Ts
        v_Ssrf[:, :, b_start:b_end] = b_Ss
        v_T50[:, :, b_start:b_end]  = b_T5
        v_ubot[:, :, b_start:b_end] = b_ub
        v_vbot[:, :, b_start:b_end] = b_vb
        v_sbot[:, :, b_start:b_end] = b_sp
    end

    sz_mb = round(_dir_size_bytes(out_zarr) / 1e6; digits = 2)
    elapsed = round(time() - t_start; digits = 1)
    println("Wrote Tethys Zarr habitat archive: $(out_zarr) ($(sz_mb) MB, $(ndays) days in $(elapsed) s)")
end

main()
