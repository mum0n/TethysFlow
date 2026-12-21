"""
    grid_bathymetry.jl

Grid construction and immersed boundary setup for shelf hydrodynamic modeling.

TethysFlow-specific functions requiring Oceananigans grid types.
All generic geospatial operations (bathymetry I/O, regridding, coastline, marine cell
extraction, smoothing, buffering) are in Tethys.core.bathy. 
"""

using Oceananigans
using Oceananigans.Grids: Face, Center, znode

using Oceananigans.Architectures: architecture, on_architecture, CPU, GPU
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, GridFittedBottom
using Tethys

"""
    build_shelf_grid(;
        architecture = :cpu,
        lon_range=(-68.0, -57.0),
        lat_range=(42.0, 47.0),
        z_range=(-1000.0, 0.0),
        z_faces = nothing,
        grid_size=(50, 50, 10),
        halo = (7, 7, 5),
        topology=(Bounded, Bounded, Bounded),
        fallback_to_cpu::Bool = false
    )

Construct a regional ocean model computational grid on the specified architecture.
The grid is a geographic spherical `LatitudeLongitudeGrid` aligned with lines of
longitude and latitude.

# Inputs
- `architecture`: Target device backend (`:cpu` or `:gpu`).
- `lon_range`: Zonal geographic bounds `(lon_min, lon_max)` in °E.
- `lat_range`: Meridional geographic bounds `(lat_min, lat_max)` in °N.
- `z_range`: Depth bounds `(z_min, z_max)` in meters.
- `z_faces`: Optional custom vector of vertical face coordinates.
- `grid_size`: Discretization tuple `(Nx, Ny, Nz)`.
- `halo`: Boundary ghost cell halo tuple `(Hx, Hy, Hz)`.
- `topology`: Spatial topology tuple (default `(Bounded, Bounded, Bounded)`).
- `fallback_to_cpu`: Whether to fall back to CPU if GPU initialization fails.

# Outputs
- `Oceananigans.Grids.AbstractGrid`: Constructed base computational grid.
"""
function build_shelf_grid(;
    architecture = :cpu,
    lon_range::Tuple{Real, Real} = (-71.0, -53.0),
    lat_range::Tuple{Real, Real} = (40.0, 48.5),
    z_range::Tuple{Real, Real} = (-3500.0, 0.0),
    z_faces::Union{Nothing, AbstractVector, Function} = nothing,
    grid_size::Tuple{Int, Int, Int} = (50, 50, 10),
    halo::Tuple{Int, Int, Int} = (7, 7, 5),
    topology::Tuple = (Bounded, Bounded, Bounded),
    fallback_to_cpu::Bool = false,
    projection = "geographic",
    projection_zone::Integer = 0,
    projection_lat1::Real = 0.0,
    projection_lat2::Real = 0.0,
    rotation_deg::Real = 0.0,
    lon_center::Union{Nothing, Real} = nothing,
    lat_center::Union{Nothing, Real} = nothing,
    extent_x_km::Union{Nothing, Real} = nothing,
    extent_y_km::Union{Nothing, Real} = nothing,
    extent_x::Union{Nothing, Real} = nothing,
    extent_y::Union{Nothing, Real} = nothing
)
    if lon_range[1] >= lon_range[2]
        error("Invalid longitude range: $(lon_range). lon_min must be < lon_max.")
    end
    if lat_range[1] >= lat_range[2]
        error("Invalid latitude range: $(lat_range). lat_min must be < lat_max.")
    end
    if any(s <= 0 for s in grid_size)
        error("Grid size dimensions must all be positive integers: $(grid_size)")
    end

    z_specification = if !isnothing(z_faces)
        if z_faces isa AbstractVector
            if length(z_faces) != grid_size[3] + 1
                error("Custom z_faces length $(length(z_faces)) must equal Nz + 1 = $(grid_size[3] + 1)")
            end
            if !all(diff(z_faces) .> 0)
                error("Custom z_faces must be strictly monotonically increasing.")
            end
            if first(z_faces) >= 0.0 || last(z_faces) > 0.0
                error("Custom z_faces must be negative-downward (first < 0, last <= 0), " *
                      "got [$(first(z_faces)), $(last(z_faces))].")
            end
        end
        z_faces
    else
        if z_range[1] >= z_range[2]
            error("Invalid vertical range: $(z_range). z_min must be < z_max.")
        end
        z_range
    end

    arch = resolve_architecture(architecture; fallback_to_cpu = fallback_to_cpu)

    eff_lx = if extent_x !== nothing && extent_x > 0.0
        Float64(extent_x)
    elseif extent_x_km !== nothing && extent_x_km > 0.0
        Float64(extent_x_km) * 1000.0
    else
        nothing
    end

    eff_ly = if extent_y !== nothing && extent_y > 0.0
        Float64(extent_y)
    elseif extent_y_km !== nothing && extent_y_km > 0.0
        Float64(extent_y_km) * 1000.0
    else
        nothing
    end

    lon_c = lon_center === nothing ? 0.5 * (lon_range[1] + lon_range[2]) : Float64(lon_center)
    lat_c = lat_center === nothing ? 0.5 * (lat_range[1] + lat_range[2]) : Float64(lat_center)
    proj_name = lowercase(strip(string(projection)))
    proj_obj = if projection isa AbstractProjection
        projection
    else
        lat1_val = (proj_name in ("lambert", "lcc") && projection_lat1 == 0.0) ?
            nothing : Float64(projection_lat1)
        lat2_val = (proj_name in ("lambert", "lcc") && projection_lat2 == 0.0) ?
            nothing : Float64(projection_lat2)
        build_projection(
            projection = string(projection),
            zone = Int(projection_zone),
            lat_1 = lat1_val,
            lat_2 = lat2_val,
            lon_center = lon_c,
            lat_center = lat_c,
            rotation_deg = Float64(rotation_deg),
            extent_x = eff_lx === nothing ? 0.0 : eff_lx,
            extent_y = eff_ly === nothing ? 0.0 : eff_ly
        )
    end

    if !is_planar(proj_obj)
        rotation_deg == 0.0 || throw(ArgumentError(
            "rotation_deg = $(rotation_deg) requires a planar projection, got $(typeof(proj_obj))."
        ))
        return LatitudeLongitudeGrid(
            arch;
            size = grid_size,
            longitude = lon_range,
            latitude = lat_range,
            z = z_specification,
            topology = topology,
            halo = halo
        )
    end

    # Planar projected or rotated computational frame anchored at projected domain center
    c1 = project_forward(proj_obj, lon_range[1], lat_range[1])
    c2 = project_forward(proj_obj, lon_range[2], lat_range[1])
    c3 = project_forward(proj_obj, lon_range[2], lat_range[2])
    c4 = project_forward(proj_obj, lon_range[1], lat_range[2])

    lx = (eff_lx !== nothing && eff_lx > 0.0) ? eff_lx :
         maximum((c1[1], c2[1], c3[1], c4[1])) - minimum((c1[1], c2[1], c3[1], c4[1]))
    ly = (eff_ly !== nothing && eff_ly > 0.0) ? eff_ly :
         maximum((c1[2], c2[2], c3[2], c4[2])) - minimum((c1[2], c2[2], c3[2], c4[2]))

    xc, yc = project_forward(proj_obj, lon_c, lat_c)
    grid = RectilinearGrid(
        arch;
        size = grid_size,
        x = (xc - lx / 2.0, xc + lx / 2.0),
        y = (yc - ly / 2.0, yc + ly / 2.0),
        z = z_specification,
        topology = topology,
        halo = halo
    )
    return grid
end

"""
    grid_geographic_bounds(grid; projection = nothing) -> (Tuple{Float64, Float64}, Tuple{Float64, Float64})

Compute the geographic bounding box `((lon_min, lon_max), (lat_min, lat_max))` in
degrees East and North enclosing `grid`'s interior domain.
"""
function grid_geographic_bounds(grid; projection = nothing)
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    base_g = architecture(base_g) isa GPU ? on_architecture(CPU(), base_g) : base_g
    if base_g isa LatitudeLongitudeGrid
        lon_range = (Float64(base_g.λᶠᵃᵃ[1]), Float64(base_g.λᶠᵃᵃ[base_g.Nx + 1]))
        lat_range = (Float64(base_g.φᵃᶠᵃ[1]), Float64(base_g.φᵃᶠᵃ[base_g.Ny + 1]))
        return lon_range, lat_range
    end
    if projection !== nothing
        x_min, x_max = Float64(base_g.xᶠᵃᵃ[1]), Float64(base_g.xᶠᵃᵃ[base_g.Nx + 1])
        y_min, y_max = Float64(base_g.yᵃᶠᵃ[1]), Float64(base_g.yᵃᶠᵃ[base_g.Ny + 1])
        c1 = project_inverse(projection, x_min, y_min)
        c2 = project_inverse(projection, x_max, y_min)
        c3 = project_inverse(projection, x_max, y_max)
        c4 = project_inverse(projection, x_min, y_max)
        lons = (c1[1], c2[1], c3[1], c4[1])
        lats = (c1[2], c2[2], c3[2], c4[2])
        return (minimum(lons) - 0.2, maximum(lons) + 0.2), (minimum(lats) - 0.2, maximum(lats) + 0.2)
    end
    error("RectilinearGrid requires projection to determine geographic bounds.")
end

"""
    load_vertical_grid_csv(filepath::AbstractString) -> Vector{Float64}

Load vertical layer face coordinates from a CSV file (e.g. `scotian_shelf_vertical_grid.csv`).

Both sign conventions are accepted and normalized to the one Oceananigans requires:
positive-downward depths (the convention of inline `[grid] depths`, starting at 0 m at
the surface and increasing downward) and negative-upward z coordinates (ascending from
the deepest face to 0 m at the surface). The returned vector is always negative and
strictly ascending, ending at 0.0 m.
"""
function load_vertical_grid_csv(filepath::AbstractString)::Vector{Float64}
    if !isfile(filepath)
        error("Vertical grid file does not exist: $(filepath)")
    end
    lines = readlines(filepath)
    if length(lines) < 2
        error("Vertical grid file $(filepath) is empty or missing data.")
    end
    faces = Float64[]
    for (row_idx, l) in enumerate(lines[2:end])
        s = strip(l)
        isempty(s) && continue
        parts = split(s, ',')
        length(parts) >= 3 || error(
            "Malformed row $(row_idx + 1) in vertical grid file $(filepath): expected >= 3 columns."
        )
        bot_val = tryparse(Float64, strip(parts[2]))
        top_val = tryparse(Float64, strip(parts[3]))
        (isnothing(bot_val) || isnothing(top_val)) && error(
            "Failed to parse numeric layer bounds at row $(row_idx + 1) in $(filepath)."
        )
        if isempty(faces)
            push!(faces, bot_val)
        else
            abs(bot_val - faces[end]) <= 1e-6 || error(
                "Non-contiguous layer in $(filepath) at row $(row_idx + 1): " *
                "bottom $(bot_val) != previous top $(faces[end])."
            )
        end
        push!(faces, top_val)
    end
    isempty(faces) && error("Vertical grid file $(filepath) contains no layer bounds.")
    tol = 1e-6
    # Normalize the two accepted conventions to positive-downward depths first.
    depths = if all(f -> f >= -tol, faces)
        faces
    elseif all(f -> f <= tol, faces)
        -faces
    else
        error(
            "Vertical grid file $(filepath) mixes positive-downward depths and "
            * "negative-upward z coordinates (range $(minimum(faces)) to $(maximum(faces))). "
            * "Use one convention throughout."
        )
    end
    any(f -> f < -tol, depths) && error(
        "Vertical grid file $(filepath) contains negative depths after "
        * "normalization ($(minimum(depths)) m); depths must be positive downward."
    )
    sort!(depths)
    abs(first(depths)) <= tol || error(
        "Vertical grid file $(filepath) must include the surface (0.0 m); "
        * "its shallowest face is $(first(depths)) m."
    )
    z_faces = -reverse(depths)
    z_faces[end] = 0.0
    all(diff(z_faces) .> 0) || error(
        "Vertical grid faces from $(filepath) are not strictly monotonic after "
        * "normalization: $(z_faces)."
    )
    first(z_faces) < -tol || error(
        "Vertical grid file $(filepath) has no water column below the surface "
        * "(deepest face $(first(z_faces)) m)."
    )
    return z_faces
end

"""
    build_immersed_grid(
        grid::LatitudeLongitudeGrid,
        bathymetry::Union{AbstractMatrix, TethysDataset};
        varname::AbstractString = "elevation"
    )

Wrap a base `LatitudeLongitudeGrid` with an `ImmersedBoundaryGrid` using
`GridFittedBottom` representing ocean seafloor topography.

`bathymetry` is either the `(Nx, Ny)` topography matrix itself, or a `TethysDataset` it is
read from through `TethysClimateData.bathymetry_arrays`, which selects the elevation variable
and resolves the `(lon, lat)` orientation from the dimensions the dataset declared. A file
path is deliberately not accepted: which file a source resolves to, and in what format, is
decided inside `Tethys`, and a caller that passes a path is making that decision
itself.
"""
function build_immersed_grid(
    grid,
    bathymetry::Union{AbstractMatrix, TethysDataset};
    varname::AbstractString = "elevation"
)
    topo_matrix::Matrix{Float64} = if bathymetry isa TethysDataset
        elev_var = if haskey(bathymetry.variables, varname)
            varname
        else
            cands = Tethys.variables_like(bathymetry, ["elevation", "altitude", "z", "topo"])
            isempty(cands) && error(
                "Bathymetry TethysDataset contains neither '$(varname)' nor a recognized " *
                "elevation variable (elevation, altitude, z, topo)."
            )
            first(cands)
        end
        elev_ga = bathymetry.variables[elev_var]
        perm = Tethys.dim_permutation(elev_ga.dims, :lon, :lat)
        raw_any = Array(elev_ga.data)
        any(ismissing, raw_any) && error("Bathymetry variable '$(elev_var)' contains missing values.")
        raw = Float64.(raw_any)
        ndims(raw) == 1 ? reshape(raw, :, 1) : permutedims(raw, perm)
    else
        any(ismissing, bathymetry) && error("Bathymetry matrix contains missing values.")
        Matrix{Float64}(bathymetry)
    end
    all(isfinite, topo_matrix) || error("Bathymetry matrix contains non-finite (NaN/Inf) values.")

    nx, ny, _ = size(grid)
    t_nx, t_ny = size(topo_matrix)

    if (nx != t_nx) || (ny != t_ny)
        error(
            "Bathymetry dimensions ($(t_nx), $(t_ny)) do not match grid horizontal " *
            "dimensions ($(nx), $(ny))."
        )
    end

    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    arch = architecture(grid)
    cpu_g = arch isa GPU ? on_architecture(CPU(), base_g) : base_g
    z_max = znode(cpu_g.Nz + 1, cpu_g, Face())
    min_topo = minimum(topo_matrix)
    if min_topo >= 0.0
        error("Bathymetry matrix has minimum $(min_topo) m (>= 0); expected negative-downward heights.")
    end
    max_topo = maximum(topo_matrix)
    if max_topo > z_max
        @warn "Maximum bathymetry elevation ($(max_topo) m) exceeds surface " *
              "height ($(z_max) m). Emerged land points present."
    end

    arch_topo = on_architecture(arch, topo_matrix)
    immersed_grid = ImmersedBoundaryGrid(base_g, GridFittedBottom(arch_topo))
    return immersed_grid
end

"""
    is_in_bay_of_fundy(lon::Real, lat::Real) -> Bool

Determine whether geographic coordinates `(lon, lat)` in degrees East and North fall
within the hypertidal Bay of Fundy, Minas Basin, or Chignecto Bay exclusion zone.
"""
@inline function is_in_bay_of_fundy(lon::Real, lat::Real)::Bool
    if lat < 44.4 || lat > 46.0
        return false
    end
    if lon < -67.3 || lon > -64.0
        return false
    end
    if lat <= 44.8 && lon > -65.6
        return false
    end
    if lat <= 45.1 && lon > -65.2
        return false
    end
    if lat >= 45.7 && lon > -64.2
        return false
    end
    return true
end

"""
    _grid_interior_centres(grid; projection = nothing) -> (Vector/Matrix{Float64}, Vector/Matrix{Float64})

Longitude and latitude of `grid`'s interior cell centres.
For a `LatitudeLongitudeGrid`, returns 1D vectors `(lons, lats)`.
For a `RectilinearGrid` with `projection !== nothing`, returns 2D matrices `(lon_mat, lat_mat)`.
"""
function _grid_interior_centres(grid; projection = nothing)
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    cpu_g = architecture(base_g) isa GPU ? on_architecture(CPU(), base_g) : base_g
    if cpu_g isa LatitudeLongitudeGrid
        return ([Float64(cpu_g.λᶜᵃᵃ[i]) for i in 1:cpu_g.Nx],
                [Float64(cpu_g.φᵃᶜᵃ[j]) for j in 1:cpu_g.Ny])
    end
    if projection !== nothing
        nx, ny = cpu_g.Nx, cpu_g.Ny
        xs = [Float64(cpu_g.xᶜᵃᵃ[i]) for i in 1:nx]
        ys = [Float64(cpu_g.yᵃᶜᵃ[j]) for j in 1:ny]
        lon_mat = Matrix{Float64}(undef, nx, ny)
        lat_mat = Matrix{Float64}(undef, nx, ny)
        for j in 1:ny, i in 1:nx
            lon_mat[i, j], lat_mat[i, j] = project_inverse(projection, xs[i], ys[j])
        end
        return (lon_mat, lat_mat)
    end
    return ([Float64(cpu_g.xᶜᵃᵃ[i]) for i in 1:cpu_g.Nx],
            [Float64(cpu_g.yᵃᶜᵃ[j]) for j in 1:cpu_g.Ny])
end

"""
    _fit_bathymetry_to_grid(
        grid,
        elevation::AbstractMatrix,
        lon::AbstractVector,
        lat::AbstractVector;
        projection = nothing,
        min_water_depth::Real = 10.0,
        max_water_depth::Real = 0.0,
        mask_bay_of_fundy::Bool = false
    ) -> Matrix{Float64}

Regrid `(elevation, lon, lat)` onto `grid`'s interior cell centres and condition the result
for use as a `GridFittedBottom`.
"""
function _fit_bathymetry_to_grid(
    grid,
    elevation::AbstractMatrix,
    lon::AbstractVector,
    lat::AbstractVector;
    projection = nothing,
    min_water_depth::Real = 10.0,
    max_water_depth::Real = 0.0,
    mask_bay_of_fundy::Bool = false,
    smoothing_passes::Integer = 4,
    alpha::Real = 0.5
)
    nx, ny, _ = size(grid)
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    base_g isa RectilinearGrid && projection === nothing &&
        error("_fit_bathymetry_to_grid requires a projection for RectilinearGrid.")
    target_lons, target_lats = _grid_interior_centres(grid; projection = projection)

    # Use Interpolations.Gridded(Linear()) uniformly for both 1D and 2D target centres
    # to avoid transpose ambiguity on square source grids.
    out = Matrix{Float64}(undef, nx, ny)
    lons_clean = Float64.(collect(lon))
    lats_clean = Float64.(collect(lat))
    any(ismissing, elevation) && error("Bathymetry elevation contains missing values.")
    elev_clean = Float64.(Array(elevation))
    any(isinf, elev_clean) && error("Bathymetry elevation contains Inf values.")
    any(isfinite, elev_clean) || error("Bathymetry elevation contains only non-finite values.")
    if any(isnan, elev_clean)
        n_nan = count(isnan, elev_clean)
        @info "Bathymetry elevation contains $(n_nan) NaN cells (omitted land/no-data); treating as land (0.0 m)."
        elev_clean = ifelse.(isnan.(elev_clean), 0.0, elev_clean)
    end
    if length(lons_clean) != length(lats_clean) &&
       size(elev_clean) == (length(lats_clean), length(lons_clean))
        elev_clean = permutedims(elev_clean, (2, 1))
    end
    size(elev_clean) == (length(lons_clean), length(lats_clean)) ||
        throw(DimensionMismatch(
            "Elevation size $(size(elev_clean)) does not match (length(lon)=$(length(lons_clean)), " *
            "length(lat)=$(length(lats_clean)))."
        ))
    is_2d_targets = target_lons isa AbstractMatrix && target_lats isa AbstractMatrix
    tlon_min, tlon_max = extrema(target_lons)
    if tlon_min < 0.0 && minimum(lons_clean) >= 0.0 && maximum(lons_clean) > 180.0
        lons_clean = mod.(lons_clean .+ 180.0, 360.0) .- 180.0
    elseif tlon_max > 180.0 && minimum(lons_clean) < 0.0
        lons_clean = mod.(lons_clean, 360.0)
    end
    if !issorted(lons_clean)
        p = sortperm(lons_clean)
        lons_clean = lons_clean[p]
        elev_clean = elev_clean[p, :]
    end
    if !issorted(lats_clean)
        p = sortperm(lats_clean)
        lats_clean = lats_clean[p]
        elev_clean = elev_clean[:, p]
    end
    itp = Interpolations.interpolate(
        (lons_clean, lats_clean),
        elev_clean,
        Interpolations.Gridded(Interpolations.Linear())
    )
    itp_flat = Interpolations.extrapolate(itp, Interpolations.Flat())
    for j in 1:ny, i in 1:nx
        tlon = is_2d_targets ? target_lons[i, j] : target_lons[i]
        tlat = is_2d_targets ? target_lats[i, j] : target_lats[j]
        out[i, j] = itp_flat(tlon, tlat)
    end
    regridded_topo = out

    if mask_bay_of_fundy
        n_masked = 0
        for j in 1:ny, i in 1:nx
            cell_lon = target_lons isa AbstractMatrix ? target_lons[i, j] : target_lons[i]
            cell_lat = target_lats isa AbstractMatrix ? target_lats[i, j] : target_lats[j]
            if is_in_bay_of_fundy(cell_lon, cell_lat)
                regridded_topo[i, j] = 0.0
                n_masked += 1
            end
        end
        @info "Bay of Fundy masking active: set $(n_masked) cells to solid land (0.0 m)."
    end

    # Condition bathymetry
    h_floor = Float64(min_water_depth)
    h_ceiling = Float64(max_water_depth)
    conditioned_topo = smooth_bathymetry(
        regridded_topo,
        passes = Int(smoothing_passes),
        alpha = Float64(alpha),
        h_min = h_floor,
        h_max = h_ceiling
    )

    if mask_bay_of_fundy
        for j in 1:ny, i in 1:nx
            cell_lon = target_lons isa AbstractMatrix ? target_lons[i, j] : target_lons[i]
            cell_lat = target_lats isa AbstractMatrix ? target_lats[i, j] : target_lats[j]
            if is_in_bay_of_fundy(cell_lon, cell_lat)
                conditioned_topo[i, j] = 0.0
            end
        end
    end

    return conditioned_topo
end

"""
    _cached_bathymetry_source(ds) -> Union{Symbol, Nothing}

Registry key of the source recorded in a cached bathymetry artefact, or `nothing`
when the artefact does not declare one. The Tethys products record the request as
`bathymetry_source`; products saved directly by a run may only carry
`resolved_from` or a free-text `source`, so the registry keys are matched against
the text as a last resort.
"""
function _cached_bathymetry_source(ds)
    for key in ("bathymetry_source", "resolved_from", "source")
        raw = get(ds.attrs, key, get(ds.attrs, Symbol(key), nothing))
        raw === nothing && continue
        text = lowercase(string(raw))
        exact = try
            TethysBathy.bathy_source(text).key
        catch
            nothing
        end
        exact === nothing || return exact
        hits = [k for k in TethysBathy.bathy_source_keys() if occursin(string(k), text)]
        length(hits) == 1 && return first(hits)
    end
    return nothing
end

"""
    _cached_bathymetry_datum(ds, elev_ga) -> Union{String, Nothing}

Vertical datum declared by a cached bathymetry artefact, checked on the dataset
attributes first and then on the elevation variable, or `nothing` when absent.
"""
function _cached_bathymetry_datum(ds, elev_ga)
    for attrs in (ds.attrs, elev_ga.attrs)
        for key in ("vertical_datum", "datum")
            raw = get(attrs, key, get(attrs, Symbol(key), nothing))
            raw === nothing && continue
            text = lowercase(strip(string(raw)))
            isempty(text) || return text
        end
    end
    return nothing
end

"""
    build_immersed_grid_from_real_data(
        grid;
        projection = nothing,
        source = nothing,
        tier = nothing,
        varname::AbstractString = "elevation",
        output_path::Union{Nothing, AbstractString} = nothing,
        force::Bool = false,
        min_water_depth::Real = 10.0,
        max_water_depth::Real = 0.0,
        mask_bay_of_fundy::Bool = false,
        kwargs...
    ) -> ImmersedBoundaryGrid

Construct an `ImmersedBoundaryGrid` by interpolating real-world bathymetry onto the target
model grid coordinates.

A cached artefact at `output_path` is reused only when its axes cover the grid's geographic
bounds, its recorded source answers this request (including the NWA spacing requirement),
and its recorded vertical datum agrees with the source's registry datum. The source that
was actually realized is written back to the artefact as `bathymetry_source` and reported,
because a regional request outside the source's soundings is answered by ETOPO 2022.
"""
function build_immersed_grid_from_real_data(
    grid;
    projection = nothing,
    source = nothing,
    tier = nothing,
    varname::AbstractString = "elevation",
    output_path::Union{Nothing, AbstractString} = nothing,
    force::Bool = false,
    min_water_depth::Real = 10.0,
    max_water_depth::Real = 0.0,
    mask_bay_of_fundy::Bool = false,
    smoothing_passes::Integer = 4,
    kwargs...
)
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    lon_range, lat_range = grid_geographic_bounds(base_g; projection = projection)
    bathy_region = (lon_range[1], lon_range[2], lat_range[1], lat_range[2])
    requested_src = try
        TethysClimateData.preferred_bathymetry_source(
            ; source = source, lon_range = lon_range, lat_range = lat_range)
    catch err
        @warn "Could not resolve the requested bathymetry source; a cached product " *
              "will only be checked for coverage." exception = err
        nothing
    end

    resolve_and_save! = function ()
        bathy = TethysBathy.resolve_bathymetry_field(;
            region = bathy_region,
            source = source,
            varname = varname,
            force = force
        )
        realized = try
            TethysBathy.bathy_source(bathy.source).key
        catch
            Symbol(lowercase(string(bathy.source)))
        end
        # Record what was actually realized, not what was asked for: a regional
        # request outside the source's soundings is answered by ETOPO 2022.
        bathy.dataset.attrs["bathymetry_source"] = string(realized)
        bathy.dataset.attrs["bathymetry_requested_source"] =
            string(requested_src === nothing ? :auto : requested_src)
        if !isnothing(output_path)
            mkpath(dirname(output_path))
            Tethys.save_dataset(output_path, bathy.dataset; overwrite = true)
        end
        requested = requested_src === nothing ? :auto : requested_src
        if requested !== :auto && realized != requested
            println("Bathymetry: requested $(requested), realized $(realized) " *
                    "(the regional source does not cover $(bathy_region); metadata " *
                    "must record $(realized)).")
        else
            println("Bathymetry: requested $(requested), realized $(realized).")
        end
        return (bathy.elevation, bathy.lon, bathy.lat)
    end

    bathy_elevation, bathy_lon, bathy_lat = if !force && !isnothing(output_path) && (isfile(output_path) || isdir(output_path))
        ds = Tethys.load_dataset(output_path)
        elev_var = haskey(ds.variables, varname) ? varname :
                   first(Tethys.variables_like(ds, ["elevation", "altitude", "z", "topo"]))
        elev_ga = ds.variables[elev_var]
        perm = Tethys.dim_permutation(elev_ga.dims, :lon, :lat)
        lon_c, _ = Tethys.axis(ds, :lon)
        lat_c, _ = Tethys.axis(ds, :lat)
        tol = 0.15
        # A cached product that cannot be shown to answer this request is not
        # reused, even if it sits at the expected path.
        effective_src = if requested_src === nothing ||
                           TethysBathy.source_covers(requested_src, bathy_region)
            requested_src
        else
            :etopo
        end
        res_ok = !(effective_src in (:nwa, :chs)) || (
            length(lon_c) >= 2 && length(lat_c) >= 2 &&
            abs(Float64(lon_c[end]) - Float64(lon_c[1])) / (length(lon_c) - 1) <= 0.03 &&
            abs(Float64(lat_c[end]) - Float64(lat_c[1])) / (length(lat_c) - 1) <= 0.03
        )
        bounds_ok = !isempty(lon_c) && !isempty(lat_c) &&
                    minimum(lon_c) <= Float64(lon_range[1]) + tol &&
                    maximum(lon_c) >= Float64(lon_range[2]) - tol &&
                    minimum(lat_c) <= Float64(lat_range[1]) + tol &&
                    maximum(lat_c) >= Float64(lat_range[2]) - tol
        cached_src = _cached_bathymetry_source(ds)
        source_ok = cached_src !== nothing && effective_src !== nothing &&
                    cached_src === effective_src
        datum_ok = true
        datum_note = ""
        if source_ok
            expected_datum = lowercase(TethysBathy.bathy_source(cached_src).vertical_datum)
            cached_datum = _cached_bathymetry_datum(ds, elev_ga)
            if cached_datum !== nothing && cached_datum != "unknown" &&
               cached_datum != expected_datum
                datum_ok = false
                datum_note = " (vertical datum '$(cached_datum)' != '$(expected_datum)')"
            end
        end
        if bounds_ok && res_ok && source_ok && datum_ok
            if requested_src !== nothing && cached_src !== requested_src
                println("Bathymetry: reusing cached $(cached_src) product; requested " *
                        "$(requested_src) is not available over $(bathy_region).")
            end
            raw_any = Array(elev_ga.data)
            any(ismissing, raw_any) && error("Bathymetry variable '$(elev_var)' contains missing values.")
            raw = Float64.(raw_any)
            elev = ndims(raw) == 1 ? reshape(raw, :, 1) : permutedims(raw, perm)
            (elev, lon_c, lat_c)
        else
            reason = !bounds_ok ? "bounds do not cover the grid" :
                     !res_ok ? "resolution is coarser than the NWA product" :
                     !source_ok ? "recorded source $(something(cached_src, :unknown)) does " *
                                  "not answer the request ($(something(effective_src, :auto)))" :
                     "vertical datum mismatch" * datum_note
            println("Cached bathymetry at $(output_path) is not reusable: $(reason). Refreshing.")
            resolve_and_save!()
        end
    else
        resolve_and_save!()
    end

    conditioned_topo = _fit_bathymetry_to_grid(
        base_g, bathy_elevation, bathy_lon, bathy_lat;
        projection = projection,
        min_water_depth = min_water_depth,
        max_water_depth = max_water_depth,
        mask_bay_of_fundy = mask_bay_of_fundy,
        smoothing_passes = smoothing_passes
    )

    return build_immersed_grid(base_g, conditioned_topo)
end

"""
    extract_grid_coordinates(grid; projection = nothing) -> NamedTuple

Extract cell-center spatial coordinates `(lons, lats, depths)` from an
Oceananigans computational grid.
"""
function extract_grid_coordinates(grid; projection = nothing)
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    cpu_g = architecture(base_g) isa GPU ? on_architecture(CPU(), base_g) : base_g
    nx, ny, nz = cpu_g.Nx, cpu_g.Ny, cpu_g.Nz

    lons, lats = _grid_interior_centres(cpu_g; projection = projection)

    depths = [Float64(Oceananigans.Grids.znode(k, cpu_g, Oceananigans.Grids.Center()))
              for k in 1:nz]

    x_coords = if cpu_g isa RectilinearGrid
        Float64.(cpu_g.xᶜᵃᵃ[1:cpu_g.Nx])
    else
        lons
    end
    y_coords = if cpu_g isa RectilinearGrid
        Float64.(cpu_g.yᵃᶜᵃ[1:cpu_g.Ny])
    else
        lats
    end

    return (lons = lons, lats = lats, depths = depths, x = x_coords, y = y_coords)
end

"""
    get_strata_buffered_envelope(
        polygons::AbstractVector{<:NamedTuple};
        buffer_km::Real = 100.0
    ) -> NamedTuple

Compute the collective bounding envelope across a set of administrative stratum polygons
(e.g., loaded CFAs) expanded by a user-defined buffer distance (default 100.0 km).
"""
function get_strata_buffered_envelope(
    polygons::AbstractVector{<:NamedTuple};
    buffer_km::Real = 100.0
)
    if isempty(polygons)
        error("Cannot compute buffered envelope for empty polygon list.")
    end

    all_lons = Float64[]
    all_lats = Float64[]

    for poly in polygons
        append!(all_lons, poly.lons)
        append!(all_lats, poly.lats)
    end

    raw_lon = extrema(all_lons)
    raw_lat = extrema(all_lats)

    buf_lon, buf_lat = expand_domain_with_buffer(raw_lon, raw_lat, buffer_km = buffer_km)
    dlon, dlat = buffer_distance_to_degrees(buffer_km, 0.5 * (raw_lat[1] + raw_lat[2]))

    return (
        lon_range = buf_lon,
        lat_range = buf_lat,
        raw_lon_range = raw_lon,
        raw_lat_range = raw_lat,
        buffer_km = Float64(buffer_km),
        dlon = dlon,
        dlat = dlat
    )
end

# --- Vertical Grid Stretching ---

function _stretched_z_faces(n::Int, depth::Float64, s_in::Real)
    s = Float64(s_in)
    s >= 0.0 || throw(ArgumentError("Stretching factor must be non-negative, got $s_in."))
    depth > 0.0 || throw(ArgumentError("Column thickness must be positive, got $depth."))
    f = Vector{Float64}(undef, n + 1)
    if s == 0.0
        for k in 0:n
            f[k + 1] = -depth * (1.0 - k / n)
        end
    else
        denom = exp(s) - 1.0
        for k in 0:n
            y = 1.0 - k / n
            f[k + 1] = -depth * ((exp(s * y) - 1.0) / denom)
        end
    end
    f[1] = -depth
    f[end] = 0.0
    return f
end

"""
    two_segment_z_faces(; z_break, z_min, nz_above, nz_below, scaling_above, scaling_below)

Build a two-segment vertically stretched grid resolving a shallow, biologically active layer
while still reaching a deep domain floor. Splits the column at `z_break` with `nz_above`
tanh-stretched levels above and `nz_below` levels below.

# Outputs
- `Vector{Float64}`: `nz_above + nz_below + 1` face depths, strictly ascending from `z_min` to 0.
"""
function two_segment_z_faces(;
    z_break::Real = -400.0,
    z_min::Real = -5000.0,
    nz_above::Int = 24,
    nz_below::Int = 16,
    scaling_above::Real = 2.0,
    scaling_below::Real = 0.0
)
    nz_above > 0 || throw(ArgumentError("nz_above must be positive, got $nz_above"))
    nz_below > 0 || throw(ArgumentError("nz_below must be positive, got $nz_below"))
    zb = Float64(z_break)
    zf = Float64(z_min)
    (zf < zb < 0.0) || throw(ArgumentError(
        "require z_min < z_break < 0, got z_min=$zf z_break=$zb"
    ))

    upper = _stretched_z_faces(nz_above, -zb, scaling_above)
    lower = _stretched_z_faces(nz_below, zb - zf, scaling_below) .+ zb
    faces = vcat(lower, upper[2:end])
    faces[1] = zf
    faces[end] = 0.0
    issorted(faces) && all(diff(faces) .> 0) || error(
        "two_segment_z_faces produced non-monotonic or duplicate faces"
    )
    return faces
end

"""
    stretched_tanh_z_faces(nz::Int = 20, Lz::Real = 5000.0;
                           scaling::Real = 2.0, csv_path = nothing, strict = true)

Single-segment surface-refined grid: `nz` layers from `-Lz` to 0, finest at the surface,
or loaded from `csv_path` when supplied.
"""
function stretched_tanh_z_faces(
    nz::Int = 20,
    Lz::Real = 5000.0;
    scaling::Real = 2.0,
    csv_path::Union{Nothing, AbstractString} = nothing,
    strict::Bool = true
)
    nz > 0 || error("nz must be positive, got $nz")
    if !isnothing(csv_path) && !isempty(csv_path)
        if isfile(csv_path)
            f = load_vertical_grid_csv(csv_path)
            length(f) == nz + 1 && return f
            msg = "Vertical grid file $(csv_path) has $(length(f)) faces but nz + 1 = $(nz + 1) is required."
            strict && error(msg)
            @warn msg " Generating a tanh grid instead."
        elseif strict
            error("Vertical grid file $(csv_path) does not exist.")
        end
    end
    return _stretched_z_faces(nz, Float64(Lz), scaling)
end

"""
    scotian_shelf_z_faces(; z_min = -5000.0, z_break = -400.0, nz_above = 24, nz_below = 16)

Construct two-segment vertical face depths using default Scotian Shelf parameters.
"""
function scotian_shelf_z_faces(;
    z_min::Real = -5000.0,
    z_break::Real = -400.0,
    nz_above::Int = 24,
    nz_below::Int = 16
)
    return two_segment_z_faces(
        z_break = z_break,
        z_min = z_min,
        nz_above = nz_above,
        nz_below = nz_below,
        scaling_above = 2.0,
        scaling_below = 0.0
    )
end
