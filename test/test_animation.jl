using Test
using TethysFlow
const TethysFlow = TethysFlow
using Tethys
using Zarr

const OCEAN_TMP_ANIM = joinpath(@__DIR__, "outputs", "_test_geoceanmodel_anim")

@testset "Animation & Diagnostics" begin
    if ispath(OCEAN_TMP_ANIM)
        rm(OCEAN_TMP_ANIM; recursive = true, force = true)
    end
    mkpath(OCEAN_TMP_ANIM)

    local d = joinpath(OCEAN_TMP_ANIM, "anim_store")
    local nx, ny, nz, nstep = 5, 4, 3, 4
    local store = TethysFlow.output_zarr_path(d)
    local lons = collect(1.0:nx)
    local lats = collect(1.0:ny)
    local depths = [-30.0, -10.0, -2.5]
    local times = Float64.(0:3600:(3600 * (nstep - 1)))

    ds = TethysFlow._build_store_dataset(
        store, (x = lons, y = lats, z = depths), ["u", "T"], nstep, nothing)
    for m in 1:nstep
        for k in 1:nz, j in 1:ny, i in 1:nx
            ds.variables["T"].data[i, j, k, m] = 1.0 + m + i + 10k
            ds.variables["u"].data[i, j, k, m] = 1.0 + m + i + 10k
        end
    end
    Zarr.zopen(store, "w").arrays["time"][:] = times

    local out = joinpath(OCEAN_TMP_ANIM, "anim.gif")
    local path = TethysFlow.animate_variable(
        d; output_path = out, frames = 2, domain_lon = (0.5, nx + 0.5),
        domain_lat = (0.5, ny + 0.5))
    @test isfile(path) && filesize(path) > 0

    @test argmin(abs.(depths)) == nz
    local val_at_level(i, k) = 1.0 + 1 + i + 10 * k

    local src = TethysFlow._animation_source(d, :temperature, 4)
    local frame = TethysFlow.extract_hydrodynamic_dataset(src; time_index = 1)
    @test frame.depths == depths
    @test frame.temperature[nx, ny, nz] == val_at_level(nx, nz)
    @test frame.temperature[nx, ny, 1] != frame.temperature[nx, ny, nz]
    # Direct Zarr store without kappa/eta must load cleanly via extract_hydrodynamic_dataset
    local z_frame = TethysFlow.extract_hydrodynamic_dataset(d; time_index = 1)
    @test z_frame.elevation === nothing
    @test size(z_frame.diffusion) == (nx, ny, nz)

    local speed_src = TethysFlow._animation_source(d, :speed, 4)
    local speed_frame = TethysFlow.extract_hydrodynamic_dataset(
        speed_src; time_index = 1)
    @test size(speed_frame.u) == (nx, ny, nz)
    @test speed_frame.u[1, 1, 1] == val_at_level(1, 1)
    @test speed_frame.u[end, 1, 1] == val_at_level(nx, 1)

    @test_throws Exception TethysFlow.animate_variable(
        d; variable = :salinity, output_path = out, frames = 2)

    @test_throws Exception TethysFlow.animate_variable(
        joinpath(OCEAN_TMP_ANIM, "nope.zarr"); output_path = out, frames = 2)

    local dash_out = joinpath(OCEAN_TMP_ANIM, "dashboard.gif")
    local traj_1d = (
        lons = [1.5 2.0; 2.5 3.0],
        lats = [1.5 2.0; 2.5 3.0],
        times = [0.0, 3600.0],
        alive = Bool[true, false]
    )
    local dash_path = TethysFlow.animate_hydrodynamic_dashboard(
        d;
        output_path = dash_out,
        n_frames = 2,
        trajectories = traj_1d,
        domain_lon = (0.5, nx + 0.5),
        domain_lat = (0.5, ny + 0.5)
    )
    @test isfile(dash_path) && filesize(dash_path) > 0

    local field_out = joinpath(OCEAN_TMP_ANIM, "field_auto_domain.gif")
    local field_path = TethysFlow.animate_hydrodynamic_field(
        d;
        variable = :elevation,
        output_path = field_out,
        n_frames = 2
    )
    @test isfile(field_path) && filesize(field_path) > 0

    local bot_out = joinpath(OCEAN_TMP_ANIM, "bottom_temp.gif")
    local bot_path = TethysFlow.animate_hydrodynamic_field(
        d;
        variable = :temperature,
        depth = :bottom,
        output_path = bot_out,
        n_frames = 2
    )
    @test isfile(bot_path) && filesize(bot_path) > 0

    local ss_opts = TethysFlow.configuration_to_options(
        TethysFlow.load_configuration(joinpath(@__DIR__, "..", "configs", "scotian_shelf.toml"))
    )
    @test ss_opts.anim_depth === :bottom
    @test ss_opts.anim_variable === :temperature
    @test ss_opts.animate_hydro === true

    # Calendar date formatting and projected animation rendering
    local origin_dt = TethysFlow._parse_iso_datetime("2019-12-01T00:00:00Z")
    @test TethysFlow._format_frame_time_label(0.0, origin_dt) == "2019-12-01"
    @test TethysFlow._format_frame_time_label(31 * 86400.0, origin_dt) == "2020-01-01"
    @test TethysFlow._format_frame_time_label(548 * 86400.0, origin_dt) == "2021-06-01"
    @test TethysFlow._format_frame_time_label(3600.0, nothing) == "t = 1.0 h"

    local proj_lcc = TethysFlow.build_projection(
        projection = "lambert",
        lon_center = -61.5,
        lat_center = 45.95,
        lat_1 = 42.5,
        lat_2 = 48.5,
        rotation_deg = 24.5
    )
    local proj_out = joinpath(OCEAN_TMP_ANIM, "projected_temp.gif")
    local proj_path = TethysFlow.animate_hydrodynamic_field(
        d;
        variable = :temperature,
        depth = :bottom,
        output_path = proj_out,
        n_frames = 2,
        projection = proj_lcc,
        time_origin_iso = "2019-12-01T00:00:00Z"
    )
    @test isfile(proj_path) && filesize(proj_path) > 0
end
