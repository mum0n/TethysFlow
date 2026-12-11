"""
    TethysFlow.jl

Hydrodynamic simulation engine for coastal and shelf seas, integrated with Tethys.jl.
"""
module TethysFlow
 
using
    Random,
    CairoMakie,
    CUDA,
    Adapt,
    NCDatasets,
    Downloads,
    DataFrames,
    Dates,
    Statistics,
    LinearAlgebra,
    TOML,
    JLD2,
    TaylorSeries,
    Interpolations,
    Distributions,
    Tethys,
    TethysBathy,
    TethysClimateData,
    OffsetArrays,
    Zarr

import TethysClimateData: extract_grid_coordinates

# Provenance registry re-exported from Tethys.
module Manifest
    using TethysClimateData.Manifest
    export DATA_SOURCES, DataSource, fetch_input, input_dir, file_digest, data_provenance,
        data_source, describe_data_sources
end
using .Manifest

using Oceananigans.Units
using Oceananigans.Utils: prettytime
using Oceananigans
using JSON3

# --- Source includes (dependency order; figures are included by output/visualization.jl) ---
include("config/configuration.jl")
include("data/open_data.jl")
include("utils/architecture.jl")
include("utils/tides.jl")
include("geometry/projection.jl")
include("data/grid_bathymetry.jl")
include("model/hydrodynamic_model.jl")
include("model/sea_ice.jl")
include("model/tidal_forcing.jl")
include("model/simulation.jl")
include("model/simulation_result.jl")
include("output/tethys_output.jl")
include("output/visualization.jl")
include("data/tethys_integration.jl")
include("driver.jl")
include("data_assimilation.jl")

# Coordinate Reference Systems & Projections (re-exported from Tethys / Tethys)
export
    AbstractProjection,
    GeographicProjection,
    CoordRefSystemsProjection,
    UTMProjection,
    LambertProjection,
    MercatorProjection,
    RotatedFrame,
    ReprojectionGrid,
    is_planar,
    resolve_crs,
    build_projection,
    project_forward,
    project_inverse,
    grid_convergence_angle,
    geographic_to_rotated,
    rotated_to_geographic,
    rotate_vector,
    unrotate_vector,
    rotate_vector_to_grid,
    rotate_vector_to_geo,
    reproject_to_geographic,
    optimal_shelf_rotation_angle

# Ocean Grid & Bathymetry
export
    build_shelf_grid,
    build_immersed_grid_from_real_data,
    build_hydrodynamic_model,
    extract_grid_coordinates,
    study_domain_ranges,
    embedding_domain_ranges

# Coriolis & Planar Dynamics
export
    ProjectedBetaPlane

# Boundary & Sponge Layer Dynamics
export
    CartesianSpongeMask,
    stitch_shelf_domains,
    get_tidal_frequency,
    astronomical_tide_correction

# Observation Nudging & Data Assimilation
export
    optimal_interpolation,
    build_observation_nudging,
    nudging_tendency,
    load_observation_csv,
    obs_indices,
    qc_observations

# Configuration & Driver API
export
    HydrodynamicOptions,
    HydrodynamicConfig,
    load_configuration,
    configuration_to_options,
    options_to_configuration,
    to_hydrodynamic_config,
    save_configuration,
    resolve_config_name,
    get_default_configuration,
    run_segment_data,
    run_segment_grid,
    run_segment_model,
    run_segment_simulation,
    run_segment_viz,
    output_zarr_path,
    resolve_architecture,
    build_zarr_compressor,
    TethysFlow

end # module
