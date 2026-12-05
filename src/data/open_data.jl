"""
    open_data.jl

TethysFlow-specific data acquisition functions not covered by Tethys.

This module contains:
- Configuration-dependent domain resolution
- Source dispatchers that use TethysFlow configuration

All generic geospatial data operations (bathymetry, winds, WOA23, coastlines, regridding)
are in Tethys, as are Copernicus Marine and synthetic data functions.
"""

using Downloads
using TOML

"""
    resolve_domain_bounds(lon_range, lat_range; embedding = false) -> NamedTuple

Resolve geographic bounds for a data-retrieval function, reading them from the active TOML
configuration when not supplied explicitly.

No geographic domain is compiled into this package: the `[domain]` section defines the study
region and the `[boundaries]` section defines the larger embedding region used for boundary
and forcing downloads. Passing `nothing` for either range therefore defers to the
configuration file, which is the single source of truth.
"""
function resolve_domain_bounds(lon_range, lat_range; embedding::Bool = false)
    if isnothing(lon_range) || isnothing(lat_range)
        cfg = try
            load_configuration(find_default_config_path())
        catch err
            error(
                "No lon_range/lat_range supplied and the active configuration could not be " *
                "read ($(err)). Supply the bounds explicitly, or fix the TOML file."
            )
        end
        cfg_rngs = embedding ? embedding_domain_ranges(cfg) : study_domain_ranges(cfg)
        return (
            lon = isnothing(lon_range) ? cfg_rngs.lon : (Float64(lon_range[1]), Float64(lon_range[2])),
            lat = isnothing(lat_range) ? cfg_rngs.lat : (Float64(lat_range[1]), Float64(lat_range[2]))
        )
    end
    return (
        lon = (Float64(lon_range[1]), Float64(lon_range[2])),
        lat = (Float64(lat_range[1]), Float64(lat_range[2]))
    )
end

"""
    fetch_surface_winds(source; lon_range, lat_range, time_iso, output_path, verbose) -> String

Fetch surface winds from exactly one named source, and fail loudly if it is not one this
package can actually retrieve. Currently only `open_meteo` is implemented.
"""
function fetch_surface_winds(
    source::AbstractString;
    lon_range,
    lat_range,
    time_iso,
    end_time_iso::Union{Nothing, AbstractString} = nothing,
    output_path,
    verbose::Bool = true
)
    s = replace(lowercase(strip(source)), "-" => "_")
    if s in ("open_meteo", "era5", "open", "openmeteo")
        if isnothing(end_time_iso)
            return Tethys.fetch_open_meteo_winds(
                lon_range = lon_range,
                lat_range = lat_range,
                time_iso = time_iso,
                output_path = output_path,
                verbose = verbose
            )
        end
        return Tethys.fetch_open_meteo_winds(
            lon_range = lon_range,
            lat_range = lat_range,
            time_iso = time_iso,
            end_time_iso = end_time_iso,
            output_path = output_path,
            verbose = verbose
        )
    elseif s in ("cds", "copernicus", "cdsapi")
        # CDS Copernicus surface wind fetcher accepts only start time_iso.
        return Tethys.fetch_copernicus_surface_winds(
            lon_range = lon_range,
            lat_range = lat_range,
            time_iso = time_iso,
            output_path = output_path,
            verbose = verbose
        )
    end
    error(_unknown_source_message("wind_source", s,
        ["open_meteo" => "ERA5 via the keyless Open-Meteo archive API (default keyless source)",
         "cds"        => "ERA5 via Copernicus Climate Data Store (requires CDS API credentials)"]))
end

"""
    fetch_bathymetry(source; lon_range, lat_range, output_path, verbose) -> String

Fetch bathymetry from exactly one named source. Currently only `etopo2022` is implemented.
"""
function fetch_bathymetry(
    source::AbstractString;
    lon_range,
    lat_range,
    output_path,
    verbose::Bool = true
)
    s = replace(lowercase(strip(source)), "-" => "_")
    if s in ("etopo2022", "etopo", "open")
        return Tethys.fetch_erddap_bathymetry(
            lon_range = lon_range,
            lat_range = lat_range,
            output_path = output_path,
            verbose = verbose
        )
    end
    error(_unknown_source_message("bathy_source", s,
        ["etopo2022" => "ETOPO 2022 15-arcsec global relief via the keyless NOAA ERDDAP"]))
end

"""
    _unknown_source_message(key, given, choices) -> String

Build the error for an unrecognised `[data] *_source` value.
"""
function _unknown_source_message(key::AbstractString, given::AbstractString,
                                choices::Vector{Pair{String, String}})
    io = IOBuffer()
    println(io, "[data] $key = \"$given\" is not a source this project can retrieve.")
    println(io, "Available sources:")
    for (name, note) in choices
        println(io, "  $name - ", note)
    end
    println(io, "Set [data] $key in the TOML and re-run. Nothing was downloaded, and no ",
            "substitute was written in its place.")
    return String(take!(io))
end

"""
    TimeSeriesSurfaceStress{N}

Bitstype surface kinematic stress time-series evaluator for atmospheric boundary forcing.

Evaluates surface kinematic wind stress \\tau(t) from a discrete sequence of N values
spaced by `tstep` seconds over a cyclic period of `horizon` seconds:
```math
\\tau(t) = \\tau_{\\text{values}}[k], \\quad k = 1 + \\left\\lfloor \\frac{t \\pmod H}{\\Delta t} \\right\\rfloor
```
where H is `horizon` and \\Delta t is `tstep`.
"""
struct TimeSeriesSurfaceStress{V <: AbstractVector{<:Real}} <: Function
    values::V
    horizon::Float64
    tstep::Float64
    function TimeSeriesSurfaceStress(values::V, horizon::Float64, tstep::Float64) where {V <: AbstractVector{<:Real}}
        !isempty(values) || throw(ArgumentError("TimeSeriesSurfaceStress values must not be empty."))
        (tstep > 0.0 || horizon <= 0.0 || length(values) <= 1) ||
            throw(ArgumentError("tstep must be positive when horizon > 0 and length(values) > 1, got $(tstep)."))
        new{V}(values, horizon, tstep)
    end
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    s::TimeSeriesSurfaceStress
) = TimeSeriesSurfaceStress(
    Oceananigans.Architectures.on_architecture(to, s.values),
    s.horizon,
    s.tstep
)

Adapt.adapt_structure(to, s::TimeSeriesSurfaceStress) =
    TimeSeriesSurfaceStress(Adapt.adapt(to, s.values), s.horizon, s.tstep)

@inline function (s::TimeSeriesSurfaceStress)(x, y, t)
    N = length(s.values)
    if s.horizon <= 0.0 || N <= 1
        return @inbounds s.values[1]
    end
    t_mod = mod(Float64(t), s.horizon)
    k = Int(floor(t_mod / s.tstep)) + 1
    k_idx = k > N ? 1 : (k < 1 ? 1 : k)
    return @inbounds s.values[k_idx]
end

@inline (s::TimeSeriesSurfaceStress)(x, y, z, t) = s(x, y, t)

"""
    SpatiotemporalSurfaceStress{A}

GPU-adaptable 2D+time kinematic surface wind stress evaluator `(x, y, t) -> Float64`
defined on a regular model-coordinate lattice `(x0, inv_dx, nx, y0, inv_dy, ny)`.
"""
struct SpatiotemporalSurfaceStress{A <: AbstractArray{<:Real, 3}} <: Function
    values::A
    x0::Float64
    inv_dx::Float64
    nx::Int
    y0::Float64
    inv_dy::Float64
    ny::Int
    horizon::Float64
    tstep::Float64
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    s::SpatiotemporalSurfaceStress
) = SpatiotemporalSurfaceStress(
    Oceananigans.Architectures.on_architecture(to, s.values),
    s.x0, s.inv_dx, s.nx, s.y0, s.inv_dy, s.ny, s.horizon, s.tstep
)

Adapt.adapt_structure(to, s::SpatiotemporalSurfaceStress) =
    SpatiotemporalSurfaceStress(
        Adapt.adapt(to, s.values),
        s.x0, s.inv_dx, s.nx, s.y0, s.inv_dy, s.ny, s.horizon, s.tstep
    )

@inline function _bilinear_grid_sample(
    arr::AbstractArray{<:Real, 3},
    x::Real, y::Real, k::Int,
    x0::Float64, inv_dx::Float64, nx::Int,
    y0::Float64, inv_dy::Float64, ny::Int
)::Float64
    fx = clamp((Float64(x) - x0) * inv_dx, 0.0, Float64(nx - 1))
    fy = clamp((Float64(y) - y0) * inv_dy, 0.0, Float64(ny - 1))
    i0 = min(nx - 1, max(1, unsafe_trunc(Int, floor(fx)) + 1))
    j0 = min(ny - 1, max(1, unsafe_trunc(Int, floor(fy)) + 1))
    tx = fx - Float64(i0 - 1)
    ty = fy - Float64(j0 - 1)
    i1 = nx > 1 ? i0 + 1 : 1
    j1 = ny > 1 ? j0 + 1 : 1
    @inbounds begin
        v00 = Float64(arr[i0, j0, k])
        v10 = Float64(arr[i1, j0, k])
        v01 = Float64(arr[i0, j1, k])
        v11 = Float64(arr[i1, j1, k])
    end
    c0 = v00 + tx * (v10 - v00)
    c1 = v01 + tx * (v11 - v01)
    return c0 + ty * (c1 - c0)
end

@inline function (s::SpatiotemporalSurfaceStress)(x, y, t)
    nt = size(s.values, 3)
    k_idx = if s.horizon <= 0.0 || nt <= 1
        1
    else
        k = unsafe_trunc(Int, floor(mod(Float64(t), s.horizon) / s.tstep)) + 1
        k > nt ? 1 : (k < 1 ? 1 : k)
    end
    return _bilinear_grid_sample(
        s.values, x, y, k_idx, s.x0, s.inv_dx, s.nx, s.y0, s.inv_dy, s.ny
    )
end

@inline (s::SpatiotemporalSurfaceStress)(x, y, z, t) = s(x, y, t)

"""
    read_wind_stress(filepath::AbstractString) -> NamedTuple

Read kinematic surface stress from a wind file via streaming chunks to prevent memory blowup.
"""
function read_wind_stress(filepath::AbstractString)
    rho_water = 1025.0
    is_zarr = endswith(lowercase(filepath), ".zarr") || isdir(filepath)
    sum_x = 0.0
    sum_y = 0.0
    sum_mag = 0.0
    max_mag = 0.0
    count = 0
    scale = 1.0 / rho_water
    chunk_size = 500

    function accumulate_chunk(slice_x, slice_y)
        for idx in eachindex(slice_x)
            x = slice_x[idx]
            y = slice_y[idx]
            if !ismissing(x) && !ismissing(y) && isfinite(x) && isfinite(y)
                mag = sqrt(x * x + y * y)
                sum_x += x
                sum_y += y
                sum_mag += mag
                if mag > max_mag
                    max_mag = mag
                end
                count += 1
            end
        end
    end

    if is_zarr
        ds = Tethys.load_dataset(filepath)
        v_tx = ds.variables["tau_x"]
        v_ty = ds.variables["tau_y"]
        units_str = lowercase(string(get(v_tx.attrs, "units", "")))
        is_kinematic = (
            occursin("m2", units_str) ||
            occursin("m^2", units_str) ||
            occursin("m²", units_str)
        )
        scale = is_kinematic ? 1.0 : (1.0 / rho_water)
        tx_data = v_tx.data
        ty_data = v_ty.data
        tdim = something(
            findfirst(d -> Tethys.standardize_dimension_name(d.name) == :time, v_tx.dims),
            ndims(tx_data)
        )
        nt = ndims(tx_data) >= 3 ? size(tx_data, tdim) : 1
        for t_start in 1:chunk_size:nt
            t_end = min(t_start + chunk_size - 1, nt)
            slice_x = ndims(tx_data) >= 3 ?
                Array(selectdim(tx_data, tdim, t_start:t_end)) : Array(tx_data)
            slice_y = ndims(ty_data) >= 3 ?
                Array(selectdim(ty_data, tdim, t_start:t_end)) : Array(ty_data)
            accumulate_chunk(slice_x, slice_y)
        end
    else
        NCDatasets.NCDataset(filepath) do ds
            v_tx = ds["tau_x"]
            v_ty = ds["tau_y"]
            units_str = lowercase(string(get(v_tx.attrib, "units", "")))
            is_kinematic = (
                occursin("m2", units_str) ||
                occursin("m^2", units_str) ||
                occursin("m²", units_str)
            )
            scale = is_kinematic ? 1.0 : (1.0 / rho_water)
            tdim = something(findfirst(==("time"), NCDatasets.dimnames(v_tx)), ndims(v_tx))
            nt = ndims(v_tx) >= 3 ? size(v_tx, tdim) : 1
            for t_start in 1:chunk_size:nt
                t_end = min(t_start + chunk_size - 1, nt)
                slice_x = ndims(v_tx) >= 3 ?
                    Array(selectdim(v_tx, tdim, t_start:t_end)) : Array(v_tx)
                slice_y = ndims(v_ty) >= 3 ?
                    Array(selectdim(v_ty, tdim, t_start:t_end)) : Array(v_ty)
                accumulate_chunk(slice_x, slice_y)
            end
        end
    end

    tau_x = count > 0 ? (sum_x / count) * scale : 0.0
    tau_y = count > 0 ? (sum_y / count) * scale : 0.0
    tau_max = max_mag * scale
    mean_mag = count > 0 ? (sum_mag / count) * scale : 0.0
    speed10_rms = _wind_speed_from_stress_inline(mean_mag)
    return (
        tau_x = tau_x,
        tau_y = tau_y,
        tau_max = tau_max,
        speed10_rms = speed10_rms
    )
end

const read_wind_stress_with_fallback = read_wind_stress

"""
    TimeSeriesBulkHeatFlux{N}

Bitstype surface net heat flux evaluator for atmospheric boundary forcing.

Evaluates bulk surface net heat flux Q(x, y, t, T_surf) in W m-2 from atmospheric state time series
(air temperature, surface pressure, relative humidity, cloud fraction, shortwave downwelling,
kinematic wind stress) using standard bulk aerodynamic and radiative formulas:
```math
Q_{\\text{net}} = Q_{\\text{sw}} - Q_{\\text{lw}} - Q_{\\text{sens}} - Q_{\\text{lat}}
```
State time series are stored as NTuples of length N so the struct remains `isbits`
and executable on both CPU and GPU architectures.
"""
struct TimeSeriesBulkHeatFlux{V <: AbstractVector{<:Real}} <: Function
    ta::V
    ps::V
    rh::V
    cc::V
    sw::V
    tau_mag::V
    horizon::Float64
    tstep::Float64
    albedo::Float64
    include_shortwave::Bool
    function TimeSeriesBulkHeatFlux(
        ta::V, ps::V, rh::V, cc::V, sw::V, tau_mag::V,
        horizon::Float64, tstep::Float64, albedo::Float64,
        include_shortwave::Bool = true
    ) where {V <: AbstractVector{<:Real}}
        n = length(ta)
        n > 0 || throw(ArgumentError("TimeSeriesBulkHeatFlux vectors must not be empty."))
        (length(ps) == n && length(rh) == n && length(cc) == n &&
         length(sw) == n && length(tau_mag) == n) ||
            throw(ArgumentError("All TimeSeriesBulkHeatFlux vectors must have equal length (got $(n))."))
        (tstep > 0.0 || horizon <= 0.0 || n <= 1) ||
            throw(ArgumentError("tstep must be positive when horizon > 0 and length > 1, got $(tstep)."))
        if cc isa Array
            all(c -> 0.0 <= c <= 100.0, cc) ||
                throw(ArgumentError("TimeSeriesBulkHeatFlux cloud fraction cc must be in [0, 100] percent."))
        end
        new{V}(ta, ps, rh, cc, sw, tau_mag, horizon, tstep, albedo, include_shortwave)
    end
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    s::TimeSeriesBulkHeatFlux
) = TimeSeriesBulkHeatFlux(
    Oceananigans.Architectures.on_architecture(to, s.ta),
    Oceananigans.Architectures.on_architecture(to, s.ps),
    Oceananigans.Architectures.on_architecture(to, s.rh),
    Oceananigans.Architectures.on_architecture(to, s.cc),
    Oceananigans.Architectures.on_architecture(to, s.sw),
    Oceananigans.Architectures.on_architecture(to, s.tau_mag),
    s.horizon, s.tstep, s.albedo, s.include_shortwave
)

Adapt.adapt_structure(to, s::TimeSeriesBulkHeatFlux) =
    TimeSeriesBulkHeatFlux(
        Adapt.adapt(to, s.ta),
        Adapt.adapt(to, s.ps),
        Adapt.adapt(to, s.rh),
        Adapt.adapt(to, s.cc),
        Adapt.adapt(to, s.sw),
        Adapt.adapt(to, s.tau_mag),
        s.horizon, s.tstep, s.albedo, s.include_shortwave
    )

@inline function _wind_speed_from_stress_inline(tau::Real)
    t = abs(tau)
    t <= 0.0 && return 0.0
    rho_ratio = 1.225 / 1025.0
    # For wind speeds U <= 11.0 m/s, drag coefficient cd = 1.2e-3 is constant,
    # yielding a direct closed-form square-root inversion without iteration.
    s_11 = rho_ratio * 1.2e-3 * 121.0
    if t <= s_11
        return sqrt(t / (rho_ratio * 1.2e-3))
    end
    # For U > 11.0 m/s, cd = (0.49 + 0.065 * U) * 1e-3; solve cubic with Newton-Raphson.
    u = max(11.0, cbrt(t / (rho_ratio * 0.065e-3)))
    for _ in 1:6
        cd = (0.49 + 0.065 * u) * 1e-3
        f = rho_ratio * cd * (u * u) - t
        df = rho_ratio * (0.98 * u + 0.195 * u * u) * 1e-3
        u -= f / df
    end
    return u
end

@inline function (s::TimeSeriesBulkHeatFlux)(x, y, t, T_surf)
    N = length(s.ta)
    k = if s.horizon <= 0.0 || N <= 1
        1
    else
        k_calc = Int(floor(mod(Float64(t), s.horizon) / s.tstep)) + 1
        k_calc > N ? 1 : (k_calc < 1 ? 1 : k_calc)
    end

    Ta = @inbounds s.ta[k]
    p_s = @inbounds s.ps[k]
    r_h = (@inbounds s.rh[k]) / 100.0
    c_f = (@inbounds s.cc[k]) / 100.0
    sw_d = @inbounds s.sw[k]
    tau = @inbounds s.tau_mag[k]

    sigma = 5.670374419e-8
    rho_a = 1.225
    cp_a = 1005.0
    Lv = 2.501e6
    Cd = 1.3e-3
    Ce = 1.5e-3

    # Vapor pressure and saturation formulas (August-Roche-Magnus approximation)
    # Ta arrives in Kelvin (ERA5). T_surf arrives in °C (model tracer). Convert
    # T_surf to Kelvin so all thermodynamic formulas are dimensionally consistent.
    T_surf_K = T_surf + 273.15
    esat_Ta = 611.2 * exp(17.67 * (Ta - 273.15) / (Ta - 29.65))
    e_a = r_h * esat_Ta
    # Seawater saturation vapor pressure includes the 0.98 salinity reduction factor.
    esat_Ts = 0.98 * 611.2 * exp(17.67 * (T_surf_K - 273.15) / (T_surf_K - 29.65))
    qsat_Ts = 0.622 * esat_Ts / (p_s - 0.378 * esat_Ts)
    q_a = 0.622 * e_a / (p_s - 0.378 * e_a)

    U = _wind_speed_from_stress_inline(tau)
    # ERA5 / Open-Meteo `sw_down` is already all-sky surface downwelling shortwave flux
    # (cloud optical attenuation is already included); apply sea-surface albedo only.
    sw_net = s.include_shortwave ? (1.0 - s.albedo) * sw_d : 0.0
    e_hpa = e_a / 100.0
    lw_clear = sigma * T_surf_K^4 * (0.39 - 0.05 * sqrt(e_hpa))
    # Linear mid-latitude North Atlantic cloud factor (Clark et al. 1974 / Josey et al. 1997)
    lw_cloud = 1.0 - 0.6 * c_f
    lw_grad = 4.0 * sigma * T_surf_K^3 * (T_surf_K - Ta)
    lw_net = lw_clear * lw_cloud + lw_grad
    sens = rho_a * cp_a * Cd * U * (T_surf_K - Ta)
    lat = rho_a * Lv * Ce * U * (qsat_Ts - q_a)

    return sw_net - lw_net - sens - lat
end

@inline (s::TimeSeriesBulkHeatFlux)(x, y, z, t, T_surf) = s(x, y, t, T_surf)

@inline function shortwave_net(s::TimeSeriesBulkHeatFlux, x, y, t)
    N = length(s.sw)
    k = if s.horizon <= 0.0 || N <= 1
        1
    else
        k_calc = Int(floor(mod(Float64(t), s.horizon) / s.tstep)) + 1
        k_calc > N ? 1 : (k_calc < 1 ? 1 : k_calc)
    end
    return (1.0 - s.albedo) * Float64(@inbounds s.sw[k])
end

function without_shortwave(s::TimeSeriesBulkHeatFlux)
    return TimeSeriesBulkHeatFlux(
        s.ta, s.ps, s.rh, s.cc, s.sw, s.tau_mag,
        s.horizon, s.tstep, s.albedo, false
    )
end

"""
    SpatiotemporalBulkHeatFlux{A}

GPU-adaptable 2D+time surface net heat flux evaluator `(x, y, t, T_surf) -> Float64`
resolving spatial air-temperature, pressure, humidity, cloud, radiation, and wind-speed
gradients across regional shelf domains. Packs the six atmospheric fields into a single
4D `(6, nx, ny, nt)` array so kernel parameter footprint and cache locality stay compact.
"""
struct SpatiotemporalBulkHeatFlux{A <: AbstractArray{<:Real, 4}} <: Function
    fields::A
    x0::Float64
    inv_dx::Float64
    nx::Int
    y0::Float64
    inv_dy::Float64
    ny::Int
    horizon::Float64
    tstep::Float64
    albedo::Float64
    include_shortwave::Bool
end

SpatiotemporalBulkHeatFlux(
    fields::A, x0::Float64, inv_dx::Float64, nx::Int,
    y0::Float64, inv_dy::Float64, ny::Int,
    horizon::Float64, tstep::Float64, albedo::Float64
) where {A <: AbstractArray{<:Real, 4}} = SpatiotemporalBulkHeatFlux{A}(
    fields, x0, inv_dx, nx, y0, inv_dy, ny, horizon, tstep, albedo, true
)

function SpatiotemporalBulkHeatFlux(
    ta::AbstractArray{<:Real, 3},
    ps::AbstractArray{<:Real, 3},
    rh::AbstractArray{<:Real, 3},
    cc::AbstractArray{<:Real, 3},
    sw::AbstractArray{<:Real, 3},
    tau_mag::AbstractArray{<:Real, 3},
    x0::Float64,
    inv_dx::Float64,
    nx::Int,
    y0::Float64,
    inv_dy::Float64,
    ny::Int,
    horizon::Float64,
    tstep::Float64,
    albedo::Float64,
    include_shortwave::Bool = true
)
    sz = size(ta)
    (size(ps) == sz && size(rh) == sz && size(cc) == sz &&
     size(sw) == sz && size(tau_mag) == sz) || throw(DimensionMismatch(
        "All SpatiotemporalBulkHeatFlux 3D fields must share dimensions $(sz)."
    ))
    packed = Array{Float32, 4}(undef, 6, sz[1], sz[2], sz[3])
    @inbounds for k in 1:sz[3], j in 1:sz[2], i in 1:sz[1]
        packed[1, i, j, k] = Float32(ta[i, j, k])
        packed[2, i, j, k] = Float32(ps[i, j, k])
        packed[3, i, j, k] = Float32(rh[i, j, k])
        packed[4, i, j, k] = Float32(cc[i, j, k])
        packed[5, i, j, k] = Float32(sw[i, j, k])
        packed[6, i, j, k] = Float32(tau_mag[i, j, k])
    end
    return SpatiotemporalBulkHeatFlux(
        packed, x0, inv_dx, nx, y0, inv_dy, ny, horizon, tstep, albedo, include_shortwave
    )
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    s::SpatiotemporalBulkHeatFlux
) = SpatiotemporalBulkHeatFlux(
    Oceananigans.Architectures.on_architecture(to, s.fields),
    s.x0, s.inv_dx, s.nx, s.y0, s.inv_dy, s.ny,
    s.horizon, s.tstep, s.albedo, s.include_shortwave
)

Adapt.adapt_structure(to, s::SpatiotemporalBulkHeatFlux) =
    SpatiotemporalBulkHeatFlux(
        Adapt.adapt(to, s.fields),
        s.x0, s.inv_dx, s.nx, s.y0, s.inv_dy, s.ny,
        s.horizon, s.tstep, s.albedo, s.include_shortwave
    )

@inline function _bilinear_packed6_sample(
    arr::AbstractArray{<:Real, 4},
    c::Int,
    i0::Int, i1::Int, tx::Float64,
    j0::Int, j1::Int, ty::Float64,
    k::Int
)::Float64
    @inbounds begin
        v00 = Float64(arr[c, i0, j0, k])
        v10 = Float64(arr[c, i1, j0, k])
        v01 = Float64(arr[c, i0, j1, k])
        v11 = Float64(arr[c, i1, j1, k])
    end
    c0 = v00 + tx * (v10 - v00)
    c1 = v01 + tx * (v11 - v01)
    return c0 + ty * (c1 - c0)
end

@inline function (s::SpatiotemporalBulkHeatFlux)(x, y, t, T_surf)
    nt = size(s.fields, 4)
    k = if s.horizon <= 0.0 || nt <= 1
        1
    else
        k_calc = unsafe_trunc(Int, floor(mod(Float64(t), s.horizon) / s.tstep)) + 1
        k_calc > nt ? 1 : (k_calc < 1 ? 1 : k_calc)
    end

    fx = clamp((Float64(x) - s.x0) * s.inv_dx, 0.0, Float64(s.nx - 1))
    fy = clamp((Float64(y) - s.y0) * s.inv_dy, 0.0, Float64(s.ny - 1))
    i0 = min(s.nx - 1, max(1, unsafe_trunc(Int, floor(fx)) + 1))
    j0 = min(s.ny - 1, max(1, unsafe_trunc(Int, floor(fy)) + 1))
    tx = fx - Float64(i0 - 1)
    ty = fy - Float64(j0 - 1)
    i1 = s.nx > 1 ? i0 + 1 : 1
    j1 = s.ny > 1 ? j0 + 1 : 1

    Ta   = _bilinear_packed6_sample(s.fields, 1, i0, i1, tx, j0, j1, ty, k)
    p_s  = _bilinear_packed6_sample(s.fields, 2, i0, i1, tx, j0, j1, ty, k)
    r_h  = _bilinear_packed6_sample(s.fields, 3, i0, i1, tx, j0, j1, ty, k) / 100.0
    c_f  = _bilinear_packed6_sample(s.fields, 4, i0, i1, tx, j0, j1, ty, k) / 100.0
    sw_d = _bilinear_packed6_sample(s.fields, 5, i0, i1, tx, j0, j1, ty, k)
    tau  = _bilinear_packed6_sample(s.fields, 6, i0, i1, tx, j0, j1, ty, k)

    sigma = 5.670374419e-8
    rho_a = 1.225
    cp_a = 1005.0
    Lv = 2.501e6
    Cd = 1.3e-3
    Ce = 1.5e-3

    T_surf_K = T_surf + 273.15
    esat_Ta = 611.2 * exp(17.67 * (Ta - 273.15) / (Ta - 29.65))
    e_a = r_h * esat_Ta
    esat_Ts = 0.98 * 611.2 * exp(17.67 * (T_surf_K - 273.15) / (T_surf_K - 29.65))
    qsat_Ts = 0.622 * esat_Ts / (p_s - 0.378 * esat_Ts)
    q_a = 0.622 * e_a / (p_s - 0.378 * e_a)

    U = _wind_speed_from_stress_inline(tau)
    sw_net = s.include_shortwave ? (1.0 - s.albedo) * sw_d : 0.0
    e_hpa = e_a / 100.0
    lw_clear = sigma * T_surf_K^4 * (0.39 - 0.05 * sqrt(e_hpa))
    # Linear mid-latitude North Atlantic cloud factor (Clark et al. 1974 / Josey et al. 1997)
    lw_cloud = 1.0 - 0.6 * c_f
    lw_grad = 4.0 * sigma * T_surf_K^3 * (T_surf_K - Ta)
    lw_net = lw_clear * lw_cloud + lw_grad
    sens = rho_a * cp_a * Cd * U * (T_surf_K - Ta)
    lat = rho_a * Lv * Ce * U * (qsat_Ts - q_a)

    return sw_net - lw_net - sens - lat
end

@inline (s::SpatiotemporalBulkHeatFlux)(x, y, z, t, T_surf) = s(x, y, t, T_surf)

@inline function shortwave_net(s::SpatiotemporalBulkHeatFlux, x, y, t)
    nt = size(s.fields, 4)
    k = if s.horizon <= 0.0 || nt <= 1
        1
    else
        k_calc = unsafe_trunc(Int, floor(mod(Float64(t), s.horizon) / s.tstep)) + 1
        k_calc > nt ? 1 : (k_calc < 1 ? 1 : k_calc)
    end
    fx = clamp((Float64(x) - s.x0) * s.inv_dx, 0.0, Float64(s.nx - 1))
    fy = clamp((Float64(y) - s.y0) * s.inv_dy, 0.0, Float64(s.ny - 1))
    i0 = min(s.nx - 1, max(1, unsafe_trunc(Int, floor(fx)) + 1))
    j0 = min(s.ny - 1, max(1, unsafe_trunc(Int, floor(fy)) + 1))
    tx = fx - Float64(i0 - 1)
    ty = fy - Float64(j0 - 1)
    i1 = s.nx > 1 ? i0 + 1 : 1
    j1 = s.ny > 1 ? j0 + 1 : 1
    sw_d = _bilinear_packed6_sample(s.fields, 5, i0, i1, tx, j0, j1, ty, k)
    return (1.0 - s.albedo) * sw_d
end

function without_shortwave(s::SpatiotemporalBulkHeatFlux)
    return SpatiotemporalBulkHeatFlux(
        s.fields, s.x0, s.inv_dx, s.nx, s.y0, s.inv_dy, s.ny,
        s.horizon, s.tstep, s.albedo, false
    )
end

struct ConstantHeatFlux <: Function
    value::Float64
end
Adapt.adapt_structure(to, c::ConstantHeatFlux) = ConstantHeatFlux(c.value)
@inline (c::ConstantHeatFlux)(x, y, t) = c.value
@inline (c::ConstantHeatFlux)(x, y, t, T_surf) = c.value
@inline (c::ConstantHeatFlux)(x, y, z, t, T_surf) = c.value
@inline (c::ConstantHeatFlux)(
    i::Integer, j::Integer, grid::Oceananigans.Grids.AbstractGrid, clock, fields
) = c.value
Oceananigans.Architectures.on_architecture(
    ::Oceananigans.Architectures.AbstractArchitecture,
    c::ConstantHeatFlux
) = c

"""
    HaneyRelaxedHeatFlux{F}

Bitstype wrapper adding Haney sea-surface temperature relaxation to a base heat flux:
```math
Q_{\\text{applied}} = Q_{\\text{base}}(x, y, t, T_s) + \\lambda (T_{\\text{target}} - T_s)
```
"""
struct HaneyRelaxedHeatFlux{F} <: Function
    base_flux::F
    lambda::Float64
    t_target::Float64
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    h::HaneyRelaxedHeatFlux
) = HaneyRelaxedHeatFlux(
    Oceananigans.Architectures.on_architecture(to, h.base_flux),
    h.lambda,
    h.t_target
)

Adapt.adapt_structure(to, h::HaneyRelaxedHeatFlux) =
    HaneyRelaxedHeatFlux(Adapt.adapt(to, h.base_flux), h.lambda, h.t_target)

@inline (h::HaneyRelaxedHeatFlux)(x, y, t, T_surf) =
    h.base_flux(x, y, t, T_surf) + h.lambda * (h.t_target - T_surf)

@inline (h::HaneyRelaxedHeatFlux)(x, y, z, t, T_surf) =
    h(x, y, t, T_surf)

@inline shortwave_net(h::HaneyRelaxedHeatFlux, x, y, t) = shortwave_net(h.base_flux, x, y, t)
@inline shortwave_net(::Any, x, y, t) = 0.0

function without_shortwave(h::HaneyRelaxedHeatFlux)
    return HaneyRelaxedHeatFlux(without_shortwave(h.base_flux), h.lambda, h.t_target)
end
without_shortwave(f) = f

"""
    KinematicSurfaceHeatFlux{F}

Bitstype wrapper converting a net heat flux Q (W m-2) to kinematic temperature flux (K m s-1):
```math
F_T = -\\frac{Q}{\\rho_0 c_p}
```
"""
struct KinematicSurfaceHeatFlux{F} <: Function
    flux::F
    rho0_cp::Float64
    function KinematicSurfaceHeatFlux{F}(flux::F, rho0_cp::Float64) where F
        (isfinite(rho0_cp) && rho0_cp > 0.0) || throw(
            ArgumentError("rho0_cp must be finite and positive, got $(rho0_cp).")
        )
        return new{F}(flux, rho0_cp)
    end
end
KinematicSurfaceHeatFlux(flux::F, rho0_cp::Real) where F =
    KinematicSurfaceHeatFlux{F}(flux, Float64(rho0_cp))

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    k::KinematicSurfaceHeatFlux
) = KinematicSurfaceHeatFlux(
    Oceananigans.Architectures.on_architecture(to, k.flux),
    k.rho0_cp
)

Adapt.adapt_structure(to, k::KinematicSurfaceHeatFlux) =
    KinematicSurfaceHeatFlux(Adapt.adapt(to, k.flux), k.rho0_cp)

@inline (k::KinematicSurfaceHeatFlux)(x, y, t) =
    -k.flux(x, y, t) / k.rho0_cp

@inline (k::KinematicSurfaceHeatFlux)(x, y, t, T) =
    -k.flux(x, y, t, T) / k.rho0_cp

@inline (k::KinematicSurfaceHeatFlux)(x, y, z, t, T) =
    k(x, y, t, T)

"""
    _spatial_mean_series_chunked(var, nt; chunk_size = 1000) -> Vector{Float64}

Compute the area-averaged time series across a 3D dataset `(x, y, t)` by streaming
along the time dimension in chunks of `chunk_size`. This avoids excessive memory allocations
and eliminates specialized tuple types over long multi-month or multi-year simulations.

# Inputs
- `var`: 3D array or dataset variable indexed as `[:, :, start:stop]`.
- `nt::Int`: Number of discrete time steps.
- `chunk_size::Int`: Number of time steps loaded per chunk (default: 1000).

# Outputs
- `Vector{Float64}`: Length-`nt` vector of spatial mean values ignoring NaN entries.
"""
function _spatial_mean_series_chunked(var, nt::Int; time_dim::Int = ndims(var), chunk_size::Int = 1000)
    means = zeros(Float64, nt)
    for c_start in 1:chunk_size:nt
        c_end = min(c_start + chunk_size - 1, nt)
        sub_arr = Array(selectdim(var, time_dim, c_start:c_end))
        for (idx, k) in enumerate(c_start:c_end)
            sl = selectdim(sub_arr, time_dim, idx)
            s = 0.0
            n = 0
            for v in sl
                if !ismissing(v) && isfinite(v)
                    s += Float64(v)
                    n += 1
                end
            end
            means[k] = n > 0 ? s / n : 0.0
        end
    end
    return means
end

"""
    _spatial_mean_mag_series_chunked(
        vx, vy, nt; time_dim_x = ndims(vx), time_dim_y = ndims(vy), chunk_size = 1000
    ) -> Vector{Float64}

Compute the area-averaged point-wise vector magnitude
``\\langle \\sqrt{v_x^2 + v_y^2} \\rangle`` across paired 3D datasets in time chunks.
"""
function _spatial_mean_mag_series_chunked(
    vx,
    vy,
    nt::Int;
    time_dim_x::Int = ndims(vx),
    time_dim_y::Int = ndims(vy),
    chunk_size::Int = 1000
)
    means = zeros(Float64, nt)
    for c_start in 1:chunk_size:nt
        c_end = min(c_start + chunk_size - 1, nt)
        arr_x = Array(selectdim(vx, time_dim_x, c_start:c_end))
        arr_y = Array(selectdim(vy, time_dim_y, c_start:c_end))
        for (idx, k) in enumerate(c_start:c_end)
            sl_x = selectdim(arr_x, time_dim_x, idx)
            sl_y = selectdim(arr_y, time_dim_y, idx)
            size(sl_x) == size(sl_y) || throw(DimensionMismatch(
                "Spatial slice sizes for tau_x $(size(sl_x)) and tau_y $(size(sl_y)) do not match."
            ))
            s = 0.0
            n = 0
            for (a, b) in zip(sl_x, sl_y)
                if !ismissing(a) && !ismissing(b) && isfinite(a) && isfinite(b)
                    s += hypot(Float64(a), Float64(b))
                    n += 1
                end
            end
            means[k] = n > 0 ? s / n : 0.0
        end
    end
    return means
end

function _validate_bulk_forcing_series(
    wind_file::AbstractString,
    ta_mean::Vector{Float64},
    ps_mean::Vector{Float64},
    rh_mean::Vector{Float64},
    cc_mean::Vector{Float64};
    cc_units::AbstractString = ""
)
    all(>(200.0), ta_mean) ||
        throw(ArgumentError("air_temperature in $(wind_file) must be in Kelvin (> 200 K)."))
    all(p -> 50_000.0 <= p <= 115_000.0, ps_mean) ||
        throw(ArgumentError(
            "surface_pressure in $(wind_file) must be in Pascals [50000, 115000]."
        ))
    all(r -> 0.0 <= r <= 100.0, rh_mean) ||
        throw(ArgumentError(
            "relative_humidity in $(wind_file) must be in percent [0, 100]."
        ))
    all(c -> 0.0 <= c <= 100.0, cc_mean) ||
        throw(ArgumentError(
            "cloud_fraction in $(wind_file) must be in [0, 1] or [0, 100]."
        ))
    u = lowercase(strip(String(cc_units)))
    is_fraction_unit = u in ("1", "fraction", "dimensionless")
    max_cc = isempty(cc_mean) ? 0.0 : maximum(cc_mean)
    if (is_fraction_unit || isempty(u)) && max_cc <= 1.0
        cc_mean .*= 100.0
    elseif is_fraction_unit && max_cc > 1.0
        @warn "cloud_fraction in $(wind_file) has units='$(cc_units)' but values up to " *
              "$(max_cc); treating as percent [0, 100] without rescaling."
    end
    return cc_mean
end

function _regrid_atmo_3d_to_model_lattice(
    ds::Tethys.TethysDataset,
    var_name::String,
    lons_src::Vector{Float64},
    lats_src::Vector{Float64},
    nt::Int,
    x_nodes::Vector{Float64},
    y_nodes::Vector{Float64},
    projection;
    scale::Float64 = 1.0,
    chunk_size::Int = 1000
)::Array{Float32, 3}
    nx_m = length(x_nodes)
    ny_m = length(y_nodes)
    out = Array{Float32, 3}(undef, nx_m, ny_m, nt)
    planar = projection !== nothing && is_planar(projection)

    p_lon = issorted(lons_src) ? collect(eachindex(lons_src)) : sortperm(lons_src)
    p_lat = issorted(lats_src) ? collect(eachindex(lats_src)) : sortperm(lats_src)
    lo_s = lons_src[p_lon]
    la_s = lats_src[p_lat]
    n_lo = length(lo_s)
    n_la = length(la_s)

    ix0 = Matrix{Int}(undef, nx_m, ny_m)
    ix1 = Matrix{Int}(undef, nx_m, ny_m)
    wx  = Matrix{Float64}(undef, nx_m, ny_m)
    iy0 = Matrix{Int}(undef, nx_m, ny_m)
    iy1 = Matrix{Int}(undef, nx_m, ny_m)
    wy  = Matrix{Float64}(undef, nx_m, ny_m)

    for j in 1:ny_m, i in 1:nx_m
        lon, lat = planar ? project_inverse(projection, x_nodes[i], y_nodes[j]) : (x_nodes[i], y_nodes[j])
        if n_lo <= 1 || lon <= lo_s[1]
            ix0[i, j] = 1; ix1[i, j] = 1; wx[i, j] = 0.0
        elseif lon >= lo_s[end]
            ix0[i, j] = n_lo; ix1[i, j] = n_lo; wx[i, j] = 0.0
        else
            k = searchsortedlast(lo_s, lon)
            ix0[i, j] = k; ix1[i, j] = k + 1
            wx[i, j] = (lon - lo_s[k]) / (lo_s[k + 1] - lo_s[k])
        end
        if n_la <= 1 || lat <= la_s[1]
            iy0[i, j] = 1; iy1[i, j] = 1; wy[i, j] = 0.0
        elseif lat >= la_s[end]
            iy0[i, j] = n_la; iy1[i, j] = n_la; wy[i, j] = 0.0
        else
            k = searchsortedlast(la_s, lat)
            iy0[i, j] = k; iy1[i, j] = k + 1
            wy[i, j] = (lat - la_s[k]) / (la_s[k + 1] - la_s[k])
        end
    end

    ga = ds.variables[var_name]
    perm = Tethys.dim_permutation(ga.dims, :lon, :lat, :time)
    tdim = findfirst(d -> Tethys.standardize_dimension_name(d.name) == :time, ga.dims)
    for c_start in 1:chunk_size:nt
        c_end = min(c_start + chunk_size - 1, nt)
        raw_chunk = Array(selectdim(ga.data, tdim, c_start:c_end))
        ord = perm == [1, 2, 3] ? raw_chunk : permutedims(raw_chunk, perm)
        @inbounds for (local_t, k_t) in enumerate(c_start:c_end)
            for j in 1:ny_m, i in 1:nx_m
                a0 = p_lon[ix0[i, j]]; a1 = p_lon[ix1[i, j]]
                b0 = p_lat[iy0[i, j]]; b1 = p_lat[iy1[i, j]]
                tx = wx[i, j]; ty = wy[i, j]
                v00 = Float64(ord[a0, b0, local_t])
                v10 = Float64(ord[a1, b0, local_t])
                v01 = Float64(ord[a0, b1, local_t])
                v11 = Float64(ord[a1, b1, local_t])
                val = (1.0 - tx) * (1.0 - ty) * v00 +
                      tx * (1.0 - ty) * v10 +
                      (1.0 - tx) * ty * v01 +
                      tx * ty * v11
                out[i, j, k_t] = Float32(val * scale)
            end
        end
    end
    return out
end

"""
    build_bulk_surface_flux(wind_file::AbstractString; albedo = 0.06, grid = nothing, projection = nothing)

Read a surface-wind file and return `(stress_x, stress_y, heat_flux)` callables.
When `grid` is provided and the dataset resolves 2D spatial gradients, returns
`SpatiotemporalSurfaceStress` and `SpatiotemporalBulkHeatFlux` on a compact model-coordinate
lattice; otherwise returns 1D `TimeSeriesSurfaceStress` and `TimeSeriesBulkHeatFlux`.
"""
function build_bulk_surface_flux(
    wind_file::AbstractString;
    albedo::Real = 0.06,
    grid = nothing,
    projection = nothing
)
    try
        ds = Tethys.load_dataset(wind_file)
        needed = ("tau_x", "tau_y", "air_temperature", "surface_pressure",
                  "relative_humidity", "cloud_fraction", "sw_down")
        if all(v -> haskey(ds.variables, v), needed) && haskey(ds.coords, :time)
            tvec = first(Tethys.axis(ds, :time))
            nt = length(tvec)
            span_s = if nt > 1
                dt_span = tvec[end] - tvec[1]
                dt_span isa Dates.Period ?
                    Dates.value(Dates.Millisecond(dt_span)) / 1000.0 : Float64(dt_span)
            else
                3600.0
            end
            tstep = nt > 1 ? span_s / (nt - 1) : 3600.0
            horizon = nt * tstep

            rho_water = 1025.0
            tx_units = lowercase(string(get(ds.variables["tau_x"].attrs, "units", "")))
            is_kin = (
                occursin("m2", tx_units) ||
                occursin("m^2", tx_units) ||
                occursin("m²", tx_units)
            )
            tx_scale = is_kin ? 1.0 : (1.0 / rho_water)
            tdim(name) = something(
                findfirst(
                    d -> Tethys.standardize_dimension_name(d.name) == :time,
                    ds.variables[name].dims
                ),
                ndims(ds.variables[name].data)
            )
            tx_mean = _spatial_mean_series_chunked(
                ds.variables["tau_x"].data, nt; time_dim = tdim("tau_x")
            ) .* tx_scale
            ty_mean = _spatial_mean_series_chunked(
                ds.variables["tau_y"].data, nt; time_dim = tdim("tau_y")
            ) .* tx_scale
            ta_mean = _spatial_mean_series_chunked(ds.variables["air_temperature"].data, nt; time_dim = tdim("air_temperature"))
            ps_mean = _spatial_mean_series_chunked(ds.variables["surface_pressure"].data, nt; time_dim = tdim("surface_pressure"))
            rh_mean = _spatial_mean_series_chunked(ds.variables["relative_humidity"].data, nt; time_dim = tdim("relative_humidity"))
            cc_mean = _spatial_mean_series_chunked(ds.variables["cloud_fraction"].data, nt; time_dim = tdim("cloud_fraction"))
            sw_mean = _spatial_mean_series_chunked(ds.variables["sw_down"].data, nt; time_dim = tdim("sw_down"))
            cc_raw = get(ds.variables["cloud_fraction"].attrs, "units", "")
            cc_u = (cc_raw === nothing || ismissing(cc_raw)) ? "" : string(cc_raw)
            cc_scale = ((lowercase(strip(cc_u)) in ("1", "fraction", "dimensionless") || isempty(strip(cc_u))) &&
                        !isempty(cc_mean) && maximum(cc_mean) <= 1.0) ? 100.0 : 1.0
            _validate_bulk_forcing_series(wind_file, ta_mean, ps_mean, rh_mean, copy(cc_mean); cc_units = cc_u)

            # Use 2D spatiotemporal GPU lattice when `grid` is supplied and dataset is 3D with spatial variance
            if grid !== nothing && ndims(ds.variables["tau_x"].data) == 3 &&
               haskey(ds.coords, :lon) && haskey(ds.coords, :lat)
                lons_s = Float64.(first(Tethys.axis(ds, :lon)))
                lats_s = Float64.(first(Tethys.axis(ds, :lat)))
                sl_ta = Array(selectdim(ds.variables["air_temperature"].data, tdim("air_temperature"), 1))
                sl_tx = Array(selectdim(ds.variables["tau_x"].data, tdim("tau_x"), 1))
                has_spatial_var = (maximum(sl_ta) - minimum(sl_ta) > 1e-4) ||
                                  (maximum(sl_tx) - minimum(sl_tx) > 1e-9)
                if has_spatial_var && length(lons_s) >= 2 && length(lats_s) >= 2
                    x_rng, y_rng = model_coordinate_ranges(grid)
                    nx_m, ny_m = 16, 12
                    x_nodes = collect(range(Float64(x_rng[1]), Float64(x_rng[2]); length = nx_m))
                    y_nodes = collect(range(Float64(y_rng[1]), Float64(y_rng[2]); length = ny_m))
                    x0 = x_nodes[1]
                    y0 = y_nodes[1]
                    inv_dx = (x_nodes[end] - x0) > 0 ? (nx_m - 1) / (x_nodes[end] - x0) : 0.0
                    inv_dy = (y_nodes[end] - y0) > 0 ? (ny_m - 1) / (y_nodes[end] - y0) : 0.0

                    tx_3d = _regrid_atmo_3d_to_model_lattice(
                        ds, "tau_x", lons_s, lats_s, nt, x_nodes, y_nodes, projection; scale = tx_scale
                    )
                    ty_3d = _regrid_atmo_3d_to_model_lattice(
                        ds, "tau_y", lons_s, lats_s, nt, x_nodes, y_nodes, projection; scale = tx_scale
                    )
                    packed_hf = Array{Float32, 4}(undef, 6, nx_m, ny_m, nt)
                    packed_hf[1, :, :, :] = _regrid_atmo_3d_to_model_lattice(
                        ds, "air_temperature", lons_s, lats_s, nt, x_nodes, y_nodes, projection
                    )
                    packed_hf[2, :, :, :] = _regrid_atmo_3d_to_model_lattice(
                        ds, "surface_pressure", lons_s, lats_s, nt, x_nodes, y_nodes, projection
                    )
                    packed_hf[3, :, :, :] = _regrid_atmo_3d_to_model_lattice(
                        ds, "relative_humidity", lons_s, lats_s, nt, x_nodes, y_nodes, projection
                    )
                    packed_hf[4, :, :, :] = _regrid_atmo_3d_to_model_lattice(
                        ds, "cloud_fraction", lons_s, lats_s, nt, x_nodes, y_nodes, projection; scale = cc_scale
                    )
                    packed_hf[5, :, :, :] = _regrid_atmo_3d_to_model_lattice(
                        ds, "sw_down", lons_s, lats_s, nt, x_nodes, y_nodes, projection
                    )
                    @inbounds for k_t in 1:nt, j_m in 1:ny_m, i_m in 1:nx_m
                        packed_hf[6, i_m, j_m, k_t] = hypot(tx_3d[i_m, j_m, k_t], ty_3d[i_m, j_m, k_t])
                    end

                    stress_x = SpatiotemporalSurfaceStress(
                        tx_3d, x0, inv_dx, nx_m, y0, inv_dy, ny_m, horizon, tstep
                    )
                    stress_y = SpatiotemporalSurfaceStress(
                        ty_3d, x0, inv_dx, nx_m, y0, inv_dy, ny_m, horizon, tstep
                    )
                    heat_flux = SpatiotemporalBulkHeatFlux(
                        packed_hf, x0, inv_dx, nx_m, y0, inv_dy, ny_m,
                        horizon, tstep, Float64(albedo)
                    )
                    return (stress_x, stress_y, heat_flux)
                end
            end

            cc_mean .*= cc_scale
            tau_mean = _spatial_mean_mag_series_chunked(
                ds.variables["tau_x"].data,
                ds.variables["tau_y"].data,
                nt;
                time_dim_x = tdim("tau_x"),
                time_dim_y = tdim("tau_y")
            ) .* abs(tx_scale)

            stress_x = TimeSeriesSurfaceStress(tx_mean, horizon, tstep)
            stress_y = TimeSeriesSurfaceStress(ty_mean, horizon, tstep)
            heat_flux = TimeSeriesBulkHeatFlux(
                ta_mean, ps_mean, rh_mean, cc_mean, sw_mean, tau_mean,
                horizon, tstep, Float64(albedo)
            )

            return (stress_x, stress_y, heat_flux)
        elseif haskey(ds.variables, "tau_x") && haskey(ds.variables, "tau_y") &&
               haskey(ds.coords, :time)
            tvec = first(Tethys.axis(ds, :time))
            nt = length(tvec)
            span_s = if nt > 1
                dt_span = tvec[end] - tvec[1]
                dt_span isa Dates.Period ?
                    Dates.value(Dates.Millisecond(dt_span)) / 1000.0 : Float64(dt_span)
            else
                3600.0
            end
            tstep = nt > 1 ? span_s / (nt - 1) : 3600.0
            horizon = nt * tstep
            rho_water = 1025.0
            tx_units = lowercase(string(get(ds.variables["tau_x"].attrs, "units", "")))
            is_kin = (
                occursin("m2", tx_units) ||
                occursin("m^2", tx_units) ||
                occursin("m²", tx_units)
            )
            tx_scale = is_kin ? 1.0 : (1.0 / rho_water)
            tdim_tau(name) = something(
                findfirst(
                    d -> Tethys.standardize_dimension_name(d.name) == :time,
                    ds.variables[name].dims
                ),
                ndims(ds.variables[name].data)
            )
            tx_mean = _spatial_mean_series_chunked(ds.variables["tau_x"].data, nt; time_dim = tdim_tau("tau_x")) .* tx_scale
            ty_mean = _spatial_mean_series_chunked(ds.variables["tau_y"].data, nt; time_dim = tdim_tau("tau_y")) .* tx_scale
            return (
                TimeSeriesSurfaceStress(tx_mean, horizon, tstep),
                TimeSeriesSurfaceStress(ty_mean, horizon, tstep),
                nothing
            )
        end
    catch err
        err isa ArgumentError && rethrow(err)
        endswith(lowercase(wind_file), ".nc") && isfile(wind_file) || rethrow(err)
    end

    return NCDatasets.NCDataset(wind_file) do ds
        if !haskey(ds, "tau_x") || !haskey(ds, "tau_y")
            return (nothing, nothing, nothing)
        end
        nc_tdim(name) = something(findfirst(==("time"), NCDatasets.dimnames(ds[name])), ndims(ds[name]))
        nt = size(ds["tau_x"], nc_tdim("tau_x"))
        tstep = if haskey(ds, "time") && length(ds["time"]) > 1
            tv = ds["time"][:]
            dt_s = tv[end] - tv[1]
            span = dt_s isa Dates.Period ? Dates.value(Dates.Millisecond(dt_s)) / 1000.0 : Float64(dt_s)
            span / (length(tv) - 1)
        else
            3600.0
        end
        horizon = nt * tstep

        rho_water = 1025.0
        tx_units = lowercase(string(get(ds["tau_x"].attrib, "units", "")))
        is_kin = (
            occursin("m2", tx_units) ||
            occursin("m^2", tx_units) ||
            occursin("m²", tx_units)
        )
        tx_scale = is_kin ? 1.0 : (1.0 / rho_water)
        tx_mean = _spatial_mean_series_chunked(
            ds["tau_x"], nt; time_dim = nc_tdim("tau_x")
        ) .* tx_scale
        ty_mean = _spatial_mean_series_chunked(
            ds["tau_y"], nt; time_dim = nc_tdim("tau_y")
        ) .* tx_scale

        stress_x = TimeSeriesSurfaceStress(tx_mean, horizon, tstep)
        stress_y = TimeSeriesSurfaceStress(ty_mean, horizon, tstep)

        heat_flux = if haskey(ds, "air_temperature") && haskey(ds, "surface_pressure") &&
                      haskey(ds, "relative_humidity") && haskey(ds, "cloud_fraction") &&
                      haskey(ds, "sw_down")
            ta_mean = _spatial_mean_series_chunked(ds["air_temperature"], nt; time_dim = nc_tdim("air_temperature"))
            ps_mean = _spatial_mean_series_chunked(ds["surface_pressure"], nt; time_dim = nc_tdim("surface_pressure"))
            rh_mean = _spatial_mean_series_chunked(ds["relative_humidity"], nt; time_dim = nc_tdim("relative_humidity"))
            cc_mean = _spatial_mean_series_chunked(ds["cloud_fraction"], nt; time_dim = nc_tdim("cloud_fraction"))
            sw_mean = _spatial_mean_series_chunked(ds["sw_down"], nt; time_dim = nc_tdim("sw_down"))
            cc_raw = get(ds["cloud_fraction"].attrib, "units", "")
            cc_u = (cc_raw === nothing || ismissing(cc_raw)) ? "" : string(cc_raw)
            _validate_bulk_forcing_series(wind_file, ta_mean, ps_mean, rh_mean, cc_mean; cc_units = cc_u)
            tau_mean = _spatial_mean_mag_series_chunked(
                ds["tau_x"],
                ds["tau_y"],
                nt;
                time_dim_x = nc_tdim("tau_x"),
                time_dim_y = nc_tdim("tau_y")
            ) .* abs(tx_scale)

            TimeSeriesBulkHeatFlux(
                ta_mean, ps_mean, rh_mean, cc_mean, sw_mean, tau_mean,
                horizon, tstep, Float64(albedo)
            )
        else
            nothing
        end

        return (stress_x, stress_y, heat_flux)
    end
end

"""
    fetch_open_bathymetry(; kwargs...) -> TethysDataset

Fetch bathymetry from NOAA ERDDAP via Tethys.
"""
function fetch_open_bathymetry(;
    lon_range::Tuple{Real, Real} = (-71.0, -53.0),
    lat_range::Tuple{Real, Real} = (40.0, 48.5),
    output_path::AbstractString = joinpath("inputs", "bathymetry.zarr"),
    dataset_id::AbstractString = "ETOPO_2022_v1_15s",
    stride::Int = 1,
    verbose::Bool = true
)
    return Tethys.fetch_erddap_bathymetry(;
        lon_range = lon_range,
        lat_range = lat_range,
        output_path = output_path,
        dataset_id = dataset_id,
        stride = stride,
        verbose = verbose
    )
end

const fetch_etopo2022_bathymetry = fetch_open_bathymetry

"""
    fetch_open_surface_winds(; kwargs...) -> String

Fetch surface winds from Open-Meteo ERA5 via Tethys.
"""
function fetch_open_surface_winds(;
    lon_range::Tuple{Real, Real} = (-71.0, -53.0),
    lat_range::Tuple{Real, Real} = (40.0, 48.5),
    time_iso::AbstractString = "2022-01-01T00:00:00Z",
    end_time_iso::Union{Nothing, AbstractString} = nothing,
    output_path::AbstractString = joinpath("inputs", "surface_winds.zarr"),
    verbose::Bool = true
)
    if isnothing(end_time_iso)
        return Tethys.fetch_open_meteo_winds(;
            lon_range = lon_range,
            lat_range = lat_range,
            time_iso = time_iso,
            output_path = output_path,
            verbose = verbose
        )
    end
    return Tethys.fetch_open_meteo_winds(;
        lon_range = lon_range,
        lat_range = lat_range,
        time_iso = time_iso,
        end_time_iso = end_time_iso,
        output_path = output_path,
        verbose = verbose
    )
end

const fetch_open_meteo_surface_winds = fetch_open_surface_winds

"""
    fetch_natural_earth_coastline(; kwargs...) -> String

Fetch Natural Earth coastline vector via Tethys.
"""
function fetch_natural_earth_coastline(;
    lon_range::Tuple{Real, Real} = (-71.0, -53.0),
    lat_range::Tuple{Real, Real} = (40.0, 48.5),
    resolution::AbstractString = "10m",
    output_path::AbstractString = joinpath("inputs", "coastline.dat"),
    margin_deg::Real = 1.0,
    verbose::Bool = true
)
    # Delegate to the Tethys abstraction layer, qualified. Unqualified, this call
    # resolves to THIS wrapper rather than to `Tethys.fetch_natural_earth_coastline`
    # (both share the name), which is self-recursion and blows the stack.
    return Tethys.fetch_natural_earth_coastline(;
        lon_range = lon_range,
        lat_range = lat_range,
        resolution = resolution,
        output_path = output_path,
        margin_deg = margin_deg,
        verbose = verbose
    )
end

"""
    fetch_open_woa_climatology(; kwargs...) -> NamedTuple

Fetch World Ocean Atlas 2023 climatology via Tethys.
"""
function fetch_open_woa_climatology(;
    lon_range::Tuple{Real, Real} = (-71.0, -53.0),
    lat_range::Tuple{Real, Real} = (40.0, 48.5),
    month::Int = 0,
    output_dir::AbstractString = "inputs",
    include_o2::Bool = true,
    verbose::Bool = true
)
    return Tethys.fetch_woa23(;
        lon_range = lon_range,
        lat_range = lat_range,
        month = month,
        output_dir = output_dir,
        include_o2 = include_o2,
        verbose = verbose
    )
end

"""
    fetch_boundary_hydrography(source::Symbol; kwargs...) -> NamedTuple

Acquire boundary hydrography via Tethys.

With `with_velocities = true` the boundary zonal and meridional velocity are fetched
and returned as well, for a momentum sponge that relaxes toward an observed current
rather than toward a hand-entered constant.
"""
function fetch_boundary_hydrography(
    source::Symbol;
    lon_range::Tuple{Real, Real} = (-71.0, -53.0),
    lat_range::Tuple{Real, Real} = (40.0, 48.5),
    input_dir::AbstractString = "inputs",
    month::Int = 0,
    verbose::Bool = true,
    with_velocities::Bool = false
)
    return Tethys.fetch_boundary_hydrography(
        source;
        lon_range = lon_range,
        lat_range = lat_range,
        input_dir = input_dir,
        month = month,
        verbose = verbose,
        with_velocities = with_velocities
    )
end

"""
    fetch_copernicus_physics_subset(; kwargs...) -> String

Download a regional subset of 3D temperature and salinity from Copernicus Marine (GLORYS).
"""
function fetch_copernicus_physics_subset(; kwargs...)
    return Tethys.fetch_copernicus_physics_subset(; kwargs...)
end

"""
    fetch_copernicus_hydrography_with_fallback(; kwargs...) -> String

Fetch 3D temperature/salinity from Copernicus Marine with dataset fallback chain.
"""
function fetch_copernicus_hydrography_with_fallback(; kwargs...)
    return Tethys.fetch_copernicus_hydrography_with_fallback(; kwargs...)
end

"""
    fetch_copernicus_surface_winds(; kwargs...) -> String

Fetch surface winds from Copernicus Climate Data Store (ERA5).
"""
function fetch_copernicus_surface_winds(; kwargs...)
    return Tethys.fetch_copernicus_surface_winds(; kwargs...)
end
