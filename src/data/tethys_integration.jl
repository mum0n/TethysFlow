"""
    tethys_integration.jl

Oceananigans-dependent Tethys functions for TethysFlow.

Only functions requiring Oceananigans grid types are here.
"""
module TethysIntegration

using Tethys
using Tethys.Types: TethysDataset, TethysArray, Dimension, CoordinateSystem
using Oceananigans
using Oceananigans.Architectures: architecture, on_architecture, CPU, GPU
using Oceananigans.Grids: LatitudeLongitudeGrid
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
import ..is_in_bay_of_fundy, ..build_immersed_grid, ..smooth_bathymetry,
       .._grid_interior_centres, .._fit_bathymetry_to_grid

# Export only Oceananigans-dependent functions
export
    regrid_to_model_grid,
    build_immersed_grid_from_geodata

"""
    regrid_to_model_grid(src_ds::TethysDataset, model_grid; vars=String[]) -> TethysDataset

Regrid a source TethysDataset to match an Oceananigans model grid.
"""
function regrid_to_model_grid(
    src_ds::TethysDataset,
    model_grid;
    vars::Vector{String} = String[],
    projection = nothing
)
    base_g = model_grid isa ImmersedBoundaryGrid ? model_grid.underlying_grid : model_grid
    cpu_g = architecture(base_g) isa GPU ? on_architecture(CPU(), base_g) : base_g
    if cpu_g isa RectilinearGrid && isnothing(projection)
        error("regrid_to_model_grid requires `projection` for RectilinearGrid so " *
              "geographic coordinates can be resolved.")
    end
    target_lons, target_lats = _grid_interior_centres(cpu_g; projection = projection)
    if target_lons isa AbstractMatrix
        lon_col = target_lons[:, 1]
        lat_row = target_lats[1, :]
        is_separable = all(j -> isapprox(view(target_lons, :, j), lon_col; atol = 1e-8), 1:size(target_lons, 2)) &&
                       all(i -> isapprox(view(target_lats, i, :), lat_row; atol = 1e-8), 1:size(target_lats, 1))
        is_separable || throw(ArgumentError(
            "regrid_to_model_grid requires a separable (non-rotated) horizontal grid " *
            "because Tethys.TethysDataset dimensions are 1D."
        ))
        target_lons = Float64.(lon_col)
        target_lats = Float64.(lat_row)
    end
    
    isempty(vars) && (vars = collect(keys(src_ds.variables)))
    
    lon_dim = Dimension(name=:lon, size=length(target_lons), coords=target_lons, units="degrees_east")
    lat_dim = Dimension(name=:lat, size=length(target_lats), coords=target_lats, units="degrees_north")
    
    target_coords = Dict(
        :lon => TethysArray(target_lons, (lon_dim,), CoordinateSystem(crs="EPSG:4326"), Dict("units" => "degrees_east")),
        :lat => TethysArray(target_lats, (lat_dim,), CoordinateSystem(crs="EPSG:4326"), Dict("units" => "degrees_north"))
    )
    target_dims = Dict(:lon => lon_dim, :lat => lat_dim)
    
    # Add depth if source has it
      # Depth is optional, but which name it travels under is not fixed. Resolve it
      # through `axis`, which consults the alias table; an absent axis raises, and that
      # is the signal to skip the dimension rather than a silent miss on a spelling
      # this function did not anticipate.
      src_deps = try
          first(Tethys.axis(src_ds, :depth))
      catch
          nothing
      end
      if src_deps !== nothing
          dep_dim = Dimension(name=:depth, size=length(src_deps), coords=src_deps, units="meters")
          target_coords[:depth] = TethysArray(src_deps, (dep_dim,), CoordinateSystem(crs="EPSG:4326"), Dict("units" => "meters"))
          target_dims[:depth] = dep_dim
      end
    
    target_ds = TethysDataset(Dict{String, TethysArray}(), target_coords, target_dims, 
                          CoordinateSystem(crs="EPSG:4326"), Dict{String, Any}(), nothing, "target_grid")
    
    return Tethys.regrid_dataset(src_ds, target_ds; vars = vars)
end

"""
    build_immersed_grid_from_geodata(grid, bathy_ds::TethysDataset; varname="elevation", min_water_depth=10.0)

Build an ImmersedBoundaryGrid from a Tethys bathymetry dataset.
"""
function build_immersed_grid_from_geodata(
    grid,
    bathy_ds::TethysDataset;
    varname::AbstractString = "elevation",
    min_water_depth::Real = 10.0,
    mask_bay_of_fundy::Bool = false,
    projection = nothing,
    passes::Integer = 4,
    alpha::Real = 0.5
)
    lons = Float64.(first(Tethys.axis(bathy_ds, :lon)))
    lats = Float64.(first(Tethys.axis(bathy_ds, :lat)))
    vname = String(varname)
    haskey(bathy_ds.variables, vname) || error(
        "Bathymetry variable '$(vname)' not found in TethysDataset."
    )
    elev_ga = bathy_ds.variables[vname]
    perm = Tethys.dim_permutation(elev_ga.dims, :lon, :lat)
    raw_any = Array(elev_ga.data)
    any(ismissing, raw_any) && error("Bathymetry variable '$(vname)' contains missing values.")
    raw = Float64.(raw_any)
    elev = ndims(raw) == 1 ? reshape(raw, :, 1) : permutedims(raw, perm)
    conditioned_topo = _fit_bathymetry_to_grid(
        grid, elev, lons, lats;
        projection = projection,
        min_water_depth = min_water_depth,
        smoothing_passes = passes,
        alpha = alpha,
        mask_bay_of_fundy = mask_bay_of_fundy
    )
    return build_immersed_grid(grid, conditioned_topo)
end

end # module TethysIntegration

# --- Projected Forcing Sidecars & Model Coordinate Ranges ---

"""
    projected_vector_dataset(input_path, output_path, projection; pairs)

Create a Lakehouse-sidecar dataset whose vector pairs are rotated into the model grid
frame while preserving geographic coordinates.
"""
function projected_vector_dataset(
    input_path::AbstractString,
    output_path::AbstractString,
    projection;
    pairs::Tuple
)
    input = Tethys.load_dataset(input_path)
    output = Tethys.transform_vector_dataset(input, projection; pairs = pairs)
    attrs = copy(output.attrs)
    attrs["derived_from"] = abspath(input_path)
    output = Tethys.TethysDataset(
        output.variables, output.coords, output.dims, output.crs, attrs, nothing,
        String(output_path)
    )
    mkpath(dirname(output_path))
    backend = endswith(lowercase(output_path), ".zarr") ? :zarr : :ncdatasets
    Tethys.save_dataset(output_path, output; backend = backend, overwrite = true)
    return String(output_path)
end

"""
    ensure_projected_vector_dataset(input_path, output_path, projection; pairs)

Return an existing up-to-date model-frame sidecar or regenerate it from `input_path`.
"""
function ensure_projected_vector_dataset(
    input_path::AbstractString,
    output_path::AbstractString,
    projection;
    pairs::Tuple
)
    if (isfile(output_path) || isdir(output_path)) && (isfile(input_path) || isdir(input_path))
        ds = Tethys.load_dataset(output_path)
        frame = get(ds.attrs, "vector_frame", get(ds.attrs, "TethysFlow_vector_frame", ""))
        signature = get(
            ds.attrs,
            "projection_signature",
            get(ds.attrs, "TethysFlow_projection", "")
        )
        has_pairs = all(
            let (ou, ov) = length(p) >= 4 ? (p[3], p[4]) : (p[1], p[2])
                haskey(ds.variables, String(ou)) && haskey(ds.variables, String(ov))
            end
            for p in pairs
        )
        derived_from = get(ds.attrs, "derived_from", "")
        if frame == "model_grid" && signature == projection_signature(projection) &&
           derived_from == abspath(input_path) && has_pairs &&
           mtime(output_path) >= mtime(input_path)
            return String(output_path)
        end
    end
    if normpath(abspath(input_path)) == normpath(abspath(output_path))
        ds = Tethys.load_dataset(input_path)
        frame = get(ds.attrs, "vector_frame", get(ds.attrs, "TethysFlow_vector_frame", ""))
        signature = get(
            ds.attrs,
            "projection_signature",
            get(ds.attrs, "TethysFlow_projection", "")
        )
        frame == "model_grid" && signature == projection_signature(projection) || error(
            "Projected forcing $(input_path) does not match the configured model projection. " *
            "Re-run data ingestion from the original geographic input; refusing to rotate " *
            "an already-projected file a second time."
        )
        return String(input_path)
    end
    return projected_vector_dataset(input_path, output_path, projection; pairs = pairs)
end

"""A stable label used to distinguish projected-forcing products by grid frame."""
projection_signature(projection) = Tethys.projection_signature(projection)

"""Resolve the run-local, projected wind sidecar in the Lakehouse inputs directory."""
projected_wind_path(input_dir::AbstractString) = joinpath(input_dir, "wind_active_grid.nc")

"""Resolve the run-local, projected boundary-current sidecar."""
projected_boundary_velocity_path(input_dir::AbstractString) =
    joinpath(input_dir, "boundary_velocities_grid.nc")

"""Coordinate bounds on which a geographic or planar model grid is defined."""
function model_coordinate_ranges(grid)
    base = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    base = architecture(base) isa GPU ? on_architecture(CPU(), base) : base
    if hasproperty(base, :xᶠᵃᵃ) && hasproperty(base, :yᵃᶠᵃ)
        return ((Float64(base.xᶠᵃᵃ[1]), Float64(base.xᶠᵃᵃ[base.Nx + 1])),
                (Float64(base.yᵃᶠᵃ[1]), Float64(base.yᵃᶠᵃ[base.Ny + 1])))
    end
    return ((Float64(base.λᶠᵃᵃ[1]), Float64(base.λᶠᵃᵃ[base.Nx + 1])),
            (Float64(base.φᵃᶠᵃ[1]), Float64(base.φᵃᶠᵃ[base.Ny + 1])))
end
