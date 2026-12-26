using Test
using TethysFlow

@testset "Data Assimilation & Observation Nudging" begin
    repo_root = normpath(joinpath(@__DIR__, ".."))
    obs_dir = normpath(joinpath(repo_root, "..", "lakehouse", "TethysFlow", "observations"))
    bottom_csv = joinpath(obs_dir, "bottom_temperatures.csv")
    profiles_csv = joinpath(obs_dir, "profiles.csv")

    @testset "load_observation_csv" begin
        empty_obs = load_observation_csv("")
        @test isempty(empty_obs.lon)
        @test isempty(empty_obs.value)

        bobs = load_observation_csv(bottom_csv)
        @test !isempty(bobs.lon)
        @test length(bobs.lon) == length(bobs.lat) == length(bobs.time) ==
            length(bobs.depth) == length(bobs.value)

        pobs = load_observation_csv(profiles_csv)
        @test !isempty(pobs.lon)
        @test length(pobs.lon) == length(pobs.value)
    end

    @testset "qc_observations, optimal_interpolation, nudging_tendency" begin
        vals = [10.0, 99.0, NaN]
        mask = qc_observations(vals; vmin = -2.0, vmax = 30.0)
        @test mask == Bool[true, false, false]

        bg = [8.0;;]
        oi = optimal_interpolation(bg, [1], [1], [10.0]; B = 1.0, R = 0.5)
        @test 8.0 < oi[1, 1] < 10.0
        @test oi[1, 1] ≈ 8.0 + (1.0 / 1.5) * 2.0
        @test nudging_tendency([8.0], oi[1, 1], 100.0)[1] ≈ (oi[1, 1] - 8.0) / 100.0
        @test_throws ArgumentError optimal_interpolation(
            bg, [1], [1], [10.0]; B = 0.0, R = 0.0
        )
        @test_throws BoundsError optimal_interpolation(
            bg, [5], [1], [10.0]; B = 1.0, R = 0.5
        )

        # Gaussian correlation_scale > 0 spreads increment to neighboring cells
        bg3 = zeros(3, 3)
        oi_spread = optimal_interpolation(
            bg3, [2], [2], [10.0]; B = 1.0, R = 0.5, correlation_scale = 1.5
        )
        @test oi_spread[2, 2] ≈ (1.0 / 1.5) * 10.0
        @test 0.0 < oi_spread[1, 2] < oi_spread[2, 2]
        @test 0.0 < oi_spread[1, 1] < oi_spread[1, 2]
    end

    @testset "build_observation_nudging validation and projection" begin
        obs = (
            lon = [-63.5],
            lat = [44.5],
            time = [0.0],
            depth = [-5.0],
            value = [12.0],
        )

        @test_throws ArgumentError build_observation_nudging(obs; tau = 0.0)
        @test_throws ArgumentError build_observation_nudging(obs; vmin = 10.0, vmax = 5.0)

        nudger_geo = build_observation_nudging(obs; tau = 1000.0)
        @test nudger_geo !== nothing
        # Model temperature colder than observation gives positive tendency.
        @test nudger_geo.func(-63.5, 44.5, -5.0, 0.0, 8.0) > 0.0

        proj = build_projection(projection = :utm, zone = 20)
        x_obs, y_obs = project_forward(proj, -63.5, 44.5)
        nudger_utm = build_observation_nudging(obs; tau = 1000.0, projection = proj)
        @test nudger_utm !== nothing
        @test nudger_utm.func(x_obs, y_obs, -5.0, 0.0, 8.0) > 0.0
        @test nudger_utm.func(x_obs, y_obs, -5.0, 0.0, 8.0) ≈
            nudger_geo.func(-63.5, 44.5, -5.0, 0.0, 8.0)

        # Positive-downward depth is converted to negative-downward z.
        obs_pos = (
            lon = [-63.5],
            lat = [44.5],
            time = [0.0],
            depth = [5.0],
            value = [12.0],
        )
        nudger_pos = build_observation_nudging(
            obs_pos; tau = 1000.0, max_distance = 1.0, max_time_offset = 600.0
        )
        @test nudger_pos.func(-63.5, 44.5, -5.0, 0.0, 8.0) ≈
            nudger_geo.func(-63.5, 44.5, -5.0, 0.0, 8.0)
        # Outside max_distance or max_time_offset yields zero tendency.
        @test nudger_pos.func(-60.0, 44.5, -5.0, 0.0, 8.0) == 0.0
        @test nudger_pos.func(-63.5, 44.5, -5.0, 3600.0, 8.0) == 0.0

        # Near-coincident observation inside r_max is used even when an exact-time
        # observation lies outside r_max.
        obs_gated = (
            lon = [-55.0, -63.5],
            lat = [44.5, 44.5],
            time = [0.0, 100.0],
            depth = [5.0, 5.0],
            value = [20.0, 12.0],
        )
        nudger_gated = build_observation_nudging(
            obs_gated; tau = 1000.0, max_distance = 1.0, max_time_offset = 600.0
        )
        @test nudger_gated.func(-63.5, 44.5, -5.0, 0.0, 8.0) ≈ (12.0 - 8.0) / 1000.0
        @test nudger_gated.func(-60.0, 44.5, -5.0, 50.0, 8.0) == 0.0
    end

    @testset "2D obs_indices and ISO-8601 CSV parsing" begin
        lon2d = [-64.0 -63.0; -64.0 -63.0]
        lat2d = [44.0 44.0; 45.0 45.0]
        hydro_2d = (lons = lon2d, lats = lat2d, depths = [-10.0], bathymetry = nothing)
        ii, jj, kk = obs_indices(hydro_2d, [-63.1], [44.9], [-10.0])
        @test ii == [2]
        @test jj == [2]
        @test kk == [1]

        # Positive downward observation depth maps to matching negative model depth.
        hydro_negz = (
            lons = [-64.0, -63.0],
            lats = [44.0, 45.0],
            depths = [-50.0, -25.0, -5.0],
            bathymetry = nothing
        )
        _, _, kk_pos = obs_indices(hydro_negz, [-63.5], [44.5], [25.0])
        @test kk_pos == [2]

        # Positive-downward depths with bottom = true select deepest wet level above seabed.
        hydro_pos_bathy = (
            lons = [296.0, 297.0],
            lats = [44.0, 45.0],
            depths = [5.0, 20.0, 60.0, 100.0],
            bathymetry = fill(50.0, 2, 2)
        )
        ii_wrap, jj_wrap, kk_bot = obs_indices(
            hydro_pos_bathy, [-64.0], [44.0], [10.0]; bottom = true
        )
        @test ii_wrap == [1]
        @test jj_wrap == [1]
        @test kk_bot == [2]

        tmp_csv = joinpath(tempdir(), "_tethys_iso_obs_test.csv")
        open(tmp_csv, "w") do io
            println(io, "lon,lat,time,depth,value")
            println(io, "-63.5,44.5,2024-06-01T00:00:00,5.0,10.5")
            println(io, "-63.5,44.5,2024-06-01T01:00:00,10.0,9.5")
        end
        try
            iso_obs = load_observation_csv(tmp_csv)
            @test length(iso_obs.time) == 2
            @test iso_obs.time[1] == 0.0
            @test iso_obs.time[2] ≈ 3600.0
        finally
            rm(tmp_csv; force = true)
        end
    end
end
