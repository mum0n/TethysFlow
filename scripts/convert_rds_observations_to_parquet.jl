"""
    scripts/convert_rds_observations_to_parquet.jl

Convert yearly R `.rds` observation archives in `<input_dir>/bottom/` and
`<input_dir>/profiles/` into a unified, year-partitioned Lakehouse Parquet store
at `<input_dir>/observations/{bottom,profiles}/year=YYYY.parquet`.

Unified Parquet schema:
- `lon::Float64`: Longitude in degrees East
- `lat::Float64`: Latitude in degrees North
- `time_unix::Float64`: UTC timestamp in seconds since 1970-01-01T00:00:00Z
- `depth::Float64`: Positive-downward observation depth in meters
- `temperature::Float64`: Seawater temperature in °C (`NaN` when absent)
- `salinity::Float64`: Practical salinity in PSU (`NaN` when absent)
- `source::String`: Provenance / project identifier
- `yr::Int32`: Calendar year

Usage:
    julia --project=. scripts/convert_rds_observations_to_parquet.jl <inputs_dir>

The R installation is located on `PATH`, or from the `RSCRIPT` (executable) and
`R_HOME` (installation root) environment variables, before the Windows default
`C:\\Program Files\\R`.
"""

using DataFrames
using Dates
using Tethys
using Tethys.Parquet2

function _find_rscript()::String
    p = Sys.which("Rscript")
    !isnothing(p) && return p
    # Explicit configuration first: RSCRIPT names the executable, R_HOME the
    # installation root. The Windows default is only a last resort.
    rscript_env = strip(get(ENV, "RSCRIPT", ""))
    if !isempty(rscript_env)
        isfile(rscript_env) || error(
            "RSCRIPT=$(rscript_env) is set but does not name an existing executable."
        )
        return rscript_env
    end
    roots = String[]
    r_home = strip(get(ENV, "R_HOME", ""))
    isempty(r_home) || push!(roots, r_home)
    Sys.iswindows() && push!(roots, raw"C:\Program Files\R")
    for r_root in roots
        isdir(r_root) || continue
        for v in sort(readdir(r_root); rev = true)
            for cand in (joinpath(r_root, v, "bin", "x64", "Rscript.exe"),
                         joinpath(r_root, v, "bin", "Rscript.exe"))
                isfile(cand) && return cand
            end
        end
        # R_HOME may itself be a versioned installation directory.
        for cand in (joinpath(r_root, "bin", "x64", "Rscript.exe"),
                     joinpath(r_root, "bin", "Rscript.exe"))
            isfile(cand) && return cand
        end
    end
    error(
        "Rscript executable not found on PATH, in RSCRIPT/R_HOME, or in " *
        "C:\\Program Files\\R."
    )
end

function _export_rds_to_csv(
    rscript::String,
    rds_path::String,
    csv_path::String,
    kind::Symbol
)
    r_code = if kind === :bottom
        """
        args <- commandArgs(trailingOnly = TRUE)
        df <- readRDS(args[1])
        t_unix <- as.numeric(as.POSIXct(df\$date, tz = "UTC"))
        out <- data.frame(
            lon = as.numeric(df\$lon),
            lat = as.numeric(df\$lat),
            time_unix = t_unix,
            depth = abs(as.numeric(df\$z)),
            temperature = as.numeric(df\$t),
            salinity = NA_real_,
            source = as.character(df\$project),
            yr = as.integer(df\$yr),
            stringsAsFactors = FALSE
        )
        ok <- is.finite(out\$lon) & is.finite(out\$lat) & is.finite(out\$time_unix) &
              is.finite(out\$depth) & is.finite(out\$temperature)
        out <- out[ok, , drop = FALSE]
        data.table::fwrite(out, args[2], na = "NaN")
        """
    else
        """
        args <- commandArgs(trailingOnly = TRUE)
        df <- readRDS(args[1])
        t_unix <- as.numeric(as.POSIXct(df\$date, tz = "UTC"))
        lon_col <- if ("longitude" %in% names(df)) df\$longitude else df\$lon
        lat_col <- if ("latitude" %in% names(df)) df\$latitude else df\$lat
        dep_col <- if ("depth" %in% names(df)) df\$depth else df\$z
        t_col <- if ("temperature" %in% names(df)) df\$temperature else df\$t
        s_col <- if ("salinity" %in% names(df)) df\$salinity else rep(NA_real_, nrow(df))
        src_col <- if ("id" %in% names(df)) as.character(df\$id) else rep("ctd_profile", nrow(df))
        out <- data.frame(
            lon = as.numeric(lon_col),
            lat = as.numeric(lat_col),
            time_unix = t_unix,
            depth = abs(as.numeric(dep_col)),
            temperature = as.numeric(t_col),
            salinity = as.numeric(s_col),
            source = src_col,
            yr = as.integer(df\$yr),
            stringsAsFactors = FALSE
        )
        ok <- is.finite(out\$lon) & is.finite(out\$lat) & is.finite(out\$time_unix) &
              is.finite(out\$depth) & (is.finite(out\$temperature) | is.finite(out\$salinity))
        out <- out[ok, , drop = FALSE]
        data.table::fwrite(out, args[2], na = "NaN")
        """
    end
    tmp_r = tempname() * ".R"
    write(tmp_r, r_code)
    try
        run(`$rscript --vanilla $tmp_r $rds_path $csv_path`)
    finally
        rm(tmp_r; force = true)
    end
    return nothing
end

"""
    _split_csv_line(line::AbstractString) -> Vector{String}

Split one CSV record on commas, honouring double-quoted fields and `""` escapes
inside them, so a quoted comma in `source` does not shift every later column.
"""
function _split_csv_line(line::AbstractString)::Vector{String}
    fields = String[]
    io = IOBuffer()
    in_quotes = false
    i = firstindex(line)
    while i <= lastindex(line)
        c = line[i]
        if in_quotes
            if c == '"'
                nxt = nextind(line, i)
                if nxt <= lastindex(line) && line[nxt] == '"'
                    write(io, '"')
                    i = nxt
                else
                    in_quotes = false
                end
            else
                write(io, c)
            end
        elseif c == '"'
            in_quotes = true
        elseif c == ','
            push!(fields, String(take!(io)))
        else
            write(io, c)
        end
        i = nextind(line, i)
    end
    in_quotes && error("Unterminated quoted field in CSV line: $(line)")
    push!(fields, String(take!(io)))
    return fields
end

function _csv_to_parquet(csv_path::String, pq_path::String)::Int
    lines = readlines(csv_path)
    n = max(0, length(lines) - 1)
    lons = Vector{Float64}(undef, n)
    lats = Vector{Float64}(undef, n)
    t_ux = Vector{Float64}(undef, n)
    deps = Vector{Float64}(undef, n)
    temps = Vector{Float64}(undef, n)
    sals = Vector{Float64}(undef, n)
    srcs = Vector{String}(undef, n)
    yrs = Vector{Int32}(undef, n)
    k = 0
    for idx in 2:length(lines)
        line = lines[idx]
        isempty(line) && continue
        parts = _split_csv_line(line)
        length(parts) >= 8 || continue
        k += 1
        lons[k] = parse(Float64, parts[1])
        lats[k] = parse(Float64, parts[2])
        t_ux[k] = parse(Float64, parts[3])
        deps[k] = parse(Float64, parts[4])
        temps[k] = parts[5] == "NaN" ? NaN : parse(Float64, parts[5])
        sals[k] = parts[6] == "NaN" ? NaN : parse(Float64, parts[6])
        srcs[k] = String(parts[7])
        yrs[k] = parse(Int32, parts[8])
    end
    resize!(lons, k); resize!(lats, k); resize!(t_ux, k); resize!(deps, k)
    resize!(temps, k); resize!(sals, k); resize!(srcs, k); resize!(yrs, k)
    df = DataFrame(
        lon = lons,
        lat = lats,
        time_unix = t_ux,
        depth = deps,
        temperature = temps,
        salinity = sals,
        source = srcs,
        yr = yrs
    )
    mkpath(dirname(pq_path))
    Parquet2.writefile(pq_path, df; compression_codec = :snappy)
    return k
end

function convert_directory(rscript::String, src_dir::String, dst_dir::String, kind::Symbol)
    isdir(src_dir) || return 0
    mkpath(dst_dir)
    files = sort(filter(f -> endswith(lowercase(f), ".rds"), readdir(src_dir)))
    total_rows = 0
    for f in files
        m = match(r"(\d{4})\.rds$"i, f)
        isnothing(m) && continue
        yr_str = m.captures[1]
        rds_path = joinpath(src_dir, f)
        pq_path = joinpath(dst_dir, "year=$(yr_str).parquet")
        tmp_csv = tempname() * ".csv"
        try
            _export_rds_to_csv(rscript, rds_path, tmp_csv, kind)
            nrows = _csv_to_parquet(tmp_csv, pq_path)
            total_rows += nrows
            sz_mb = round(filesize(pq_path) / 1e6; digits = 2)
            println("  [$(kind)] $(f) -> year=$(yr_str).parquet ($(nrows) rows, $(sz_mb) MB)")
        finally
            rm(tmp_csv; force = true)
        end
    end
    return total_rows
end

function main()
    inputs_dir = length(ARGS) >= 1 ? ARGS[1] :
        joinpath("..", "lakehouse", "TethysFlow", "scotian_shelf", "inputs")
    rscript = _find_rscript()
    obs_root = joinpath(inputs_dir, "observations")
    println("Converting RDS archives in $(inputs_dir) -> $(obs_root)")
    n_bot = convert_directory(
        rscript, joinpath(inputs_dir, "bottom"), joinpath(obs_root, "bottom"), :bottom
    )
    n_prof = convert_directory(
        rscript, joinpath(inputs_dir, "profiles"), joinpath(obs_root, "profiles"), :profiles
    )
    println("Done: $(n_bot) bottom rows, $(n_prof) profile rows written to $(obs_root)")
end

main()
