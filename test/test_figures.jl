using Test
using TethysFlow
const TethysFlow = TethysFlow
using Oceananigans
using JSON3

const OCEAN_TMP_FIG = joinpath(@__DIR__, "outputs", "_test_figures")

@testset "Hydrodynamic Diagnostics, Masking & Figures" begin
    if ispath(OCEAN_TMP_FIG)
        rm(OCEAN_TMP_FIG; recursive = true, force = true)
    end
    mkpath(OCEAN_TMP_FIG)

    @testset "Surface vorticity uses shallowest depth index and mask_bathy! uses z_val" begin
        nx, ny, nz = 4, 4, 3
        lons = collect(-64.0:0.1:-63.7)
        lats = collect(44.0:0.1:44.3)
        # Deepest-first ordering: surface is at k = 3 (-1.0 m).
        depths = [-50.0, -20.0, -1.0]
        u = zeros(Float64, nx, ny, nz)
        v = zeros(Float64, nx, ny, nz)
        w = zeros(Float64, nx, ny, nz)
        T = fill(10.0, nx, ny, nz)
        # Put shear only at the surface (k = 3) so vorticity is nonzero only if k_surf == 3.
        for j in 1:ny, i in 1:nx
            u[i, j, 3] = 0.1 * j
            v[i, j, 3] = 0.2 * i
        end

        diag = TethysFlow.compute_hydrodynamic_diagnostics(lons, lats, depths, u, v, w, T, nothing)
        @test maximum(abs, filter(isfinite, diag.vorticity)) > 0.0

        bathy = fill(-30.0, nx, ny)
        bathy[1, 1] = -10.0
        field = fill(5.0, nx, ny)
        TethysFlow.mask_bathy!(field, bathy, 1; z_val = -20.0)
        @test isnan(field[1, 1])
        @test field[2, 2] == 5.0
    end

    @testset "Live Oceananigans model without ImmersedBoundaryGrid" begin
        grid = RectilinearGrid(
            CPU();
            size = (4, 4, 3),
            x = (-1000.0, 1000.0),
            y = (-1000.0, 1000.0),
            z = (-30.0, 0.0)
        )
        model = HydrostaticFreeSurfaceModel(grid; tracers = (:T,))
        set!(model, T = 8.0, u = 0.1, v = -0.05)

        ds = TethysFlow.extract_hydrodynamic_dataset(model)
        @test size(ds.u) == (4, 4, 3)
        @test size(ds.v) == (4, 4, 3)
        @test size(ds.w) == (4, 4, 3)
        @test size(ds.temperature) == (4, 4, 3)
        @test ds.salinity === nothing
    end

    @testset "Dashboard and timeseries rendering" begin
        nx, ny, nz = 4, 4, 2
        lons = collect(-64.0:0.1:-63.7)
        lats = collect(44.0:0.1:44.3)
        depths = [-20.0, -2.0]
        times = [0.0]
        u = fill(0.1, nx, ny, nz)
        v = fill(0.05, nx, ny, nz)
        w = zeros(Float64, nx, ny, nz)
        T = fill(12.0, nx, ny, nz)
        S = fill(32.5, nx, ny, nz)
        diag = TethysFlow.compute_hydrodynamic_diagnostics(lons, lats, depths, u, v, w, T, S)
        hydro = (
            lons = lons,
            lats = lats,
            depths = depths,
            times = times,
            time_seconds = 0.0,
            depth_index = 2,
            u = u,
            v = v,
            w = w,
            speed = hypot.(u, v),
            temperature = T,
            salinity = S,
            density = diag.density,
            stratification = diag.stratification,
            diffusion = diag.diffusion,
            viscosity = diag.viscosity,
            richardson_number = diag.richardson,
            vorticity = diag.vorticity,
            bathymetry = fill(-50.0, nx, ny),
            elevation = zeros(Float64, nx, ny),
            coastline = NamedTuple[]
        )

        dash_path = joinpath(OCEAN_TMP_FIG, "dashboard.png")
        TethysFlow.plot_multi_panel_dashboard(hydro; output_path = dash_path)
        @test isfile(dash_path) && filesize(dash_path) > 0

        ts_path = joinpath(OCEAN_TMP_FIG, "timeseries.png")
        TethysFlow.plot_hydrodynamic_timeseries(
            hydro; lon = -63.85, lat = 44.15, output_path = ts_path, variable = :temperature
        )
        @test isfile(ts_path) && filesize(ts_path) > 0

        hydro_temp = merge(
            hydro,
            (temperature = [10.0 + 0.5 * i + k for i in 1:nx, j in 1:ny, k in 1:nz],)
        )
        field_temp_path = joinpath(OCEAN_TMP_FIG, "field_temperature.png")
        fig_field = TethysFlow.plot_hydrodynamic_field(
            hydro_temp, :temperature; output_path = field_temp_path
        )
        @test fig_field !== nothing
        @test isfile(field_temp_path) && filesize(field_temp_path) > 0

        sec_temp_path = joinpath(OCEAN_TMP_FIG, "section_temperature.png")
        fig_sec = TethysFlow.plot_hydrodynamic_section(
            hydro_temp; variable = :temperature, coordinate = 44.0, output_path = sec_temp_path
        )
        @test fig_sec !== nothing
        @test isfile(sec_temp_path) && filesize(sec_temp_path) > 0

        @test_throws BoundsError TethysFlow.resolve_depth_index([-50.0, -10.0], nothing, 5)
        @test_throws BoundsError TethysFlow.resolve_time_index([0.0, 3600.0], nothing, 0)
    end

    @testset "ImmersedBoundaryGrid 2D bathymetry, _animation_source :speed, and frame data" begin
        base_g = RectilinearGrid(
            CPU();
            size = (4, 4, 2),
            x = (-1000.0, 1000.0),
            y = (-1000.0, 1000.0),
            z = (-20.0, 0.0)
        )
        ibg = ImmersedBoundaryGrid(base_g, GridFittedBottom(fill(-15.0, 4, 4)))
        m_ibg = HydrostaticFreeSurfaceModel(ibg; tracers = (:T,))
        set!(m_ibg, T = 5.0)
        ds_ibg = TethysFlow.extract_hydrodynamic_dataset(m_ibg)
        @test ndims(ds_ibg.bathymetry) == 2
        @test size(ds_ibg.bathymetry) == (4, 4)
        @test ndims(ds_ibg.elevation) == 2
        @test size(ds_ibg.elevation) == (4, 4)

        # Unstable density profile preserves negative N^2 without clamping to 0
        diag_neg = TethysFlow.compute_hydrodynamic_diagnostics(
            [-64.0, -63.0], [44.0, 45.0], [-20.0, -10.0],
            zeros(2, 2, 2), zeros(2, 2, 2), zeros(2, 2, 2),
            cat(fill(15.0, 2, 2), fill(5.0, 2, 2); dims = 3),
            fill(35.0, 2, 2, 2)
        )
        @test all(<(0.0), diag_neg.stratification)

        # export_interactive_tracks_html emits valid JSON nulls rather than NaN
        html_out = joinpath(OCEAN_TMP_FIG, "tracks_strict.html")
        traj_nan = (
            lons = [-63.5 -63.4],
            lats = [44.5 44.5],
            depths = [-5.0 -5.0],
            times = [0.0, 3600.0],
            stages = [:zoea1 :zoea1],
            alive = Bool[true]
        )
        hydro_nan = (
            lons = [-64.0, -63.0],
            lats = [44.0, 45.0],
            depths = [-10.0, -2.0],
            times = [0.0],
            u = fill(NaN, 2, 2, 2),
            v = fill(NaN, 2, 2, 2),
            w = fill(NaN, 2, 2, 2),
            temperature = fill(NaN, 2, 2, 2),
            salinity = nothing,
            elevation = nothing,
            bathymetry = nothing
        )
        TethysFlow.export_interactive_tracks_html(
            traj_nan, html_out; hydrodynamics = hydro_nan
        )
        html_txt = read(html_out, String)
        @test !occursin(":NaN", html_txt)
        @test !occursin("[NaN", html_txt)
        @test !occursin(",NaN", html_txt)
        runs_m = match(r"const RUNS = (\{.*?\});\s*\n"s, html_txt)
        @test runs_m !== nothing
        runs_json = JSON3.read(runs_m.captures[1])
        first_run = first(values(runs_json))
        @test first_run.particles[1].lons == [-63.5, -63.4]
        @test first_run.particles[1].lats == [44.5, 44.5]
        @test first_run.stats.mean_temp == 0.0
        @test isfinite(first_run.stats.mean_pld_days)

        # 2D alive matrix and NaN particle coordinates produce valid final-step survival & JSON nulls
        html_2d = joinpath(OCEAN_TMP_FIG, "tracks_2d_alive.html")
        traj_2d = (
            lons = [-63.5 -63.4; -63.3 NaN],
            lats = [44.5 44.5; 44.6 NaN],
            depths = [-5.0 -5.0; -5.0 NaN],
            times = [0.0, 3600.0],
            stages = [:zoea1 :zoea1; :zoea1 :zoea2],
            alive = Bool[true false; true true]
        )
        TethysFlow.export_interactive_tracks_html(traj_2d, html_2d; hydrodynamics = hydro_nan)
        runs_2d_m = match(r"const RUNS = (\{.*?\});\s*\n"s, read(html_2d, String))
        @test runs_2d_m !== nothing
        run_2d = first(values(JSON3.read(runs_2d_m.captures[1])))
        @test run_2d.stats.survival_pct == 50.0
        @test run_2d.particles[1].alive == false
        @test run_2d.particles[2].alive == true
        @test run_2d.particles[2].lons[2] === nothing

        # NamedTuple hydrodynamics and default hydrodynamics=nothing with NaN coords work cleanly
        nt_out = TethysFlow.extract_hydrodynamic_dataset(hydro_nan)
        @test size(nt_out.u) == (2, 2, 2)
        html_default_hydro = joinpath(OCEAN_TMP_FIG, "tracks_2d_default_hydro.html")
        TethysFlow.export_interactive_tracks_html(traj_2d, html_default_hydro)
        @test isfile(html_default_hydro) && filesize(html_default_hydro) > 0

        # resolve_hydrodynamic_frame_data preserves 0.0 °C when bathymetry === nothing
        hydro_zero = (
            lons = collect(-64.0:0.1:-63.7),
            lats = collect(44.0:0.1:44.3),
            depths = [-10.0],
            depth_index = 1,
            temperature = zeros(Float64, 4, 4, 1),
            salinity = nothing,
            bathymetry = nothing,
            elevation = nothing
        )
        t_mat, _, _ = TethysFlow.resolve_hydrodynamic_frame_data(hydro_zero, :temperature)
        @test all(==(0.0), t_mat)
        s_mat, _, _ = TethysFlow.resolve_hydrodynamic_frame_data(hydro_zero, :salinity)
        @test all(isnan, s_mat)
        @test_throws ErrorException TethysFlow.resolve_hydrodynamic_frame_data(hydro_zero, :unknown_var)

        # _write_ocean_metadata_jld2 accepts Symbol keys
        meta_jld2 = joinpath(OCEAN_TMP_FIG, "meta_test.jld2")
        TethysFlow._write_ocean_metadata_jld2(meta_jld2, Dict{Symbol, Any}(:nx => 4, :crs => "EPSG:4326"))
        @test isfile(TethysFlow._metadata_sidecar(meta_jld2))

        # resolve_bathymetry_for_plot handles NaN-masked land without rejecting
        bathy_nan = [NaN -10.0; -50.0 NaN]
        res_bathy = TethysFlow.resolve_bathymetry_for_plot(
            [-64.0, -63.0], [44.0, 45.0]; sources = (bathy_nan,)
        )
        @test res_bathy !== nothing
        @test isnan(res_bathy[1, 1]) && res_bathy[1, 2] == -10.0 && res_bathy[2, 1] == -50.0
    end
end
