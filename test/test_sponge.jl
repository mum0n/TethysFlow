# ==============================================================================
# TethysFlow Test: Lateral Sponge Relaxation
# ==============================================================================

using Test
using Oceananigans
using TethysFlow
using Tethys: TethysClimateData
const TethysFlow = TethysFlow

@testset "Sponge Relaxation" begin
    @testset "CartesianSpongeMask bitstype & weights" begin
        mask = CartesianSpongeMask(
            -68.0, -56.0, 40.0, 48.0, 0.5,
            true, false, false, true
        )
        @test isbitstype(typeof(mask))

        # Interior point: zero weight
        @test mask(-62.0, 44.0, 0.0) == 0.0

        # Active southern boundary: full damping
        @test mask(-62.0, 40.0, 0.0) == 1.0

        # Active eastern boundary: full damping
        @test mask(-56.0, 44.0, 0.0) == 1.0

        # Inactive northern and western boundaries: zero weight
        @test mask(-62.0, 48.0, 0.0) == 0.0
        @test mask(-68.0, 44.0, 0.0) == 0.0

        # Quadratic taper: half-width along southern boundary
        # ((lat_min + sponge_width - y) / sponge_width)^2 = ((40.0 + 0.5 - 40.25) / 0.5)^2 = 0.25
        @test isapprox(mask(-62.0, 40.25, 0.0), 0.25, atol = 1e-6)
    end

    @testset "CartesianSpongeMask inflow variant ignores inactive edges" begin
        # The inflow mask is the same functor with only the east edge active: the
        # southern radiation edge must carry no inflow weight.
        inflow = CartesianSpongeMask(
            -68.0, -56.0, 40.0, 48.0, 0.5,
            true, false, false, false
        )
        @test isbitstype(typeof(inflow))

        # Southern edge: no inflow weight
        @test inflow(-62.0, 40.0, 0.0) == 0.0

        # Eastern edge: full inflow weight
        @test inflow(-56.0, 44.0, 0.0) == 1.0

        # Interior: zero
        @test inflow(-62.0, 44.0, 0.0) == 0.0
    end

    @testset "TidalMask precomputed grid & GPU Adapt bitstype" begin
        g_planar = Oceananigans.RectilinearGrid(
            Oceananigans.CPU();
            size = (4, 4, 2),
            x = (-100_000.0, 100_000.0),
            y = (-100_000.0, 100_000.0),
            z = (-50.0, 0.0)
        )
        proj = TethysFlow.build_projection(
            :lambert; lon_center = -65.0, lat_center = 45.2, lat_1 = 42.0, lat_2 = 47.0
        )
        tm_off = TethysFlow._build_tidal_mask(g_planar, Oceananigans.CPU(), false, proj)
        @test isbitstype(typeof(tm_off))
        @test tm_off(0.0, 0.0, -5.0) == 1.0

        tm_on = TethysFlow._build_tidal_mask(g_planar, Oceananigans.CPU(), true, proj)
        @test tm_on(0.0, 0.0, -5.0) == 0.0
        @test all(x -> x == 0.0 || x == 1.0, tm_on.weights)
    end

    @testset "Open boundary PerturbationAdvection & monthly climatology updater" begin
        proj_pos = TethysFlow.build_projection(
            :lambert; lon_center = -62.0, lat_center = 44.5,
            lat_1 = 42.0, lat_2 = 47.0, rotation_deg = 35.0
        )
        @test isapprox(TethysFlow.grid_convergence_angle(proj_pos, -62.0, 44.5), 35.0; atol = 1e-6)

        g_obc = Oceananigans.RectilinearGrid(
            Oceananigans.CPU();
            size = (8, 8, 2),
            halo = (4, 4, 4),
            topology = (Bounded, Bounded, Bounded),
            x = (-20_000.0, 20_000.0),
            y = (-20_000.0, 20_000.0),
            z = (-50.0, 0.0)
        )
        m_u = Function[(lon, lat, z) -> -0.05 * m for m in 1:12]
        m_v = Function[(lon, lat, z) -> 0.0 for _ in 1:12]
        m_T = Function[(lon, lat, z) -> 5.0 + 0.5 * m for m in 1:12]
        m_S = Function[(lon, lat, z) -> 32.0 for _ in 1:12]

        itp_u = TethysFlow.MonthlyBoundaryInterpolator(m_u, 1.0)
        itp_v = TethysFlow.MonthlyBoundaryInterpolator(m_v, 1.0)
        itp_T = TethysFlow.MonthlyBoundaryInterpolator(m_T, 1.0)
        itp_S = TethysFlow.MonthlyBoundaryInterpolator(m_S, 1.0)

        @test isapprox(itp_u(0.0, 0.0, 0.0), -0.05; atol = 1e-8)
        @test isapprox(itp_T(0.0, 0.0, 0.0), 5.5; atol = 1e-8)

        mdl = TethysFlow.build_hydrodynamic_model(
            g_obc;
            lateral_boundary_relaxation = true,
            obc_type = :flather_chapman,
            active_boundaries = (:east, :west, :south, :north),
            sponge_width = 5000.0,
            sponge_tau = 3600.0,
            lon_range = (-63.0, -61.0),
            lat_range = (44.0, 45.0),
            boundary_velocities = (u = itp_u, v = itp_v),
            boundary_tracers = (T = itp_T, S = itp_S),
        )
        @test mdl.velocities.u.boundary_conditions.east.classification isa Oceananigans.BoundaryConditions.NormalFlow
        @test mdl.velocities.u.boundary_conditions.west.classification isa Oceananigans.BoundaryConditions.NormalFlow
        @test mdl.velocities.v.boundary_conditions.south.classification isa Oceananigans.BoundaryConditions.NormalFlow
        @test mdl.velocities.v.boundary_conditions.north.classification isa Oceananigans.BoundaryConditions.NormalFlow
        @test haskey(TethysFlow._MODEL_BOUNDARY_UPDATERS, mdl)

        sim = TethysFlow.setup_hydrodynamic_simulation(
            mdl; Δt = 10.0, stop_time = 20.0,
            adaptive_time_step = false, enable_output = false, enable_checkpoint = false
        )
        @test haskey(sim.callbacks, :monthly_boundary_updater)
        Oceananigans.run!(sim)
        @test mdl.clock.time >= 20.0
    end

    @testset "Audit regressions: all-sky shortwave, 2D forcing, coastal NaN fill, NaN reprojection" begin
        # 1. All-sky shortwave flux must not apply a second cloud attenuation factor
        hf_clear = TethysFlow.TimeSeriesBulkHeatFlux(
            [283.15], [101325.0], [80.0], [0.0], [200.0], [0.0], 3600.0, 3600.0, 0.06
        )
        hf_cloudy = TethysFlow.TimeSeriesBulkHeatFlux(
            [283.15], [101325.0], [80.0], [100.0], [200.0], [0.0], 3600.0, 3600.0, 0.06
        )
        # At identical all-sky sw_down = 200 W/m^2 and U = 0, cloudy longwave loss is smaller
        # than clear-sky longwave loss, so net downward heat flux must be HIGHER under overcast skies.
        @test hf_cloudy(0.0, 0.0, 0.0, 10.0) > hf_clear(0.0, 0.0, 0.0, 10.0)

        # 2. SpatiotemporalSurfaceStress and SpatiotemporalBulkHeatFlux resolve 2D spatial gradients
        tx_arr = Float32[i * 1e-4 + 0 * j + 0 * t for i in 1:4, j in 1:3, t in 1:2]
        st_stress = TethysFlow.SpatiotemporalSurfaceStress(
            tx_arr, 0.0, 3.0 / 300.0, 4, 0.0, 2.0 / 200.0, 3, 7200.0, 3600.0
        )
        @test isapprox(st_stress(0.0, 100.0, 0.0), 1e-4; rtol = 1e-5)
        @test isapprox(st_stress(300.0, 100.0, 0.0), 4e-4; rtol = 1e-5)
        neg_st = TethysFlow._negate_surface_stress(st_stress)
        @test isapprox(neg_st(300.0, 100.0, 0.0), -4e-4; rtol = 1e-5)

        # 3. Coastal horizontal NaN flood-fill preserves cold nearshore water over warm offshore mean
        coastal_arr = fill(NaN, 4, 3, 1)
        coastal_arr[2, :, 1] .= 1.5   # cold nearshore water adjacent to land at i=1
        coastal_arr[4, :, 1] .= 22.0  # warm offshore water
        coastal_arr[3, :, 1] .= 8.0
        TethysClimateData._fill_boundary_horizontal_nans!(coastal_arr, 5)
        @test isapprox(coastal_arr[1, 2, 1], 1.5; atol = 1e-10)

        # 4. NaN-normalized geographic reprojection does not bleed 0.0 from masked solid-bed corners
        proj_r = TethysFlow.build_projection(
            :lambert; lon_center = -61.5, lat_center = 45.95,
            lat_1 = 42.5, lat_2 = 48.5, rotation_deg = 24.5
        )
        xs_r = collect(range(-10_000.0, 10_000.0; length = 5))
        ys_r = collect(range(-10_000.0, 10_000.0; length = 5))
        # Query slightly west of center (x ≈ -1.4 km, bracketed by dry i=2 at -5 km and wet i=3 at 0 km)
        rep_g = Tethys.ReprojectionGrid(proj_r, [-61.52], [45.942]; extent_x = 20_000.0, extent_y = 20_000.0)
        fld_bed = fill(6.0f0, 5, 5, 1)
        fld_bed[1:2, :, 1] .= NaN32 # solid seabed on western flank
        reproj = Tethys.reproject_to_geographic(fld_bed, xs_r, ys_r, rep_g; fill_value = NaN32)
        @test isapprox(reproj[1, 1, 1], 6.0f0; atol = 1e-5)

        # 5. Layer-resolved seabed drag CFL ignores fast surface jets above non-seabed layers
        g_stretch = Oceananigans.RectilinearGrid(
            Oceananigans.CPU();
            size = (4, 4, 2),
            halo = (4, 4, 4),
            topology = (Periodic, Bounded, Bounded),
            x = (0.0, 8000.0),
            y = (0.0, 8000.0),
            z = [-23.0, -3.0, 0.0] # k=1 is 20 m thick bottom layer, k=2 is 3 m surface layer
        )
        mdl_cfl = TethysFlow.build_hydrodynamic_model(g_stretch; lateral_boundary_relaxation = false)
        u_arr_cfl = zeros(Float64, size(Oceananigans.interior(mdl_cfl.velocities.u))...)
        u_arr_cfl[:, :, 1] .= 0.1  # slow bottom flow over 20 m layer
        u_arr_cfl[:, :, 2] .= 2.0  # fast wind-driven surface flow in 3 m layer
        Oceananigans.set!(mdl_cfl, u = u_arr_cfl, v = 0.0)
        # Advective CFL = 2.0 * 600 / 2000 = 0.60; seabed drag = 0.02 * 0.1 * 600 / 20 = 0.006,
        # so the composite is advective. Pairing the surface jet with the 3 m surface layer
        # (where no seabed face exists) would give 0.02 * 2.0 * 600 / 3.0 = 8.0.
        cfl_600 = TethysFlow.compute_advective_cfl(mdl_cfl, 600.0; cd_drag = 0.02)
        @test isapprox(cfl_600, (2.0 * 600.0) / 2000.0; rtol = 1e-5)

        # 6. GPU parameter/VRAM footprint: single-component TidalVelocityField & packed 4D heat flux
        tcg = TethysFlow.TidalCoefficientGrid{3, 6, 4}(
            0.0, 100.0, 0.0, 100.0, 6, 4,
            ntuple(i -> 0.2, 72), ntuple(i -> 0.1, 72),
            ntuple(i -> -0.15, 72), ntuple(i -> 0.05, 72),
            (1.405189e-4, 1.454441e-4, 1.378797e-4)
        )
        tv = TethysFlow.tidal_velocity_coefficients(tcg)
        @test isbitstype(typeof(tv.u))
        @test isbitstype(typeof(tv.v))
        @test sizeof(tv.u) + sizeof(tv.v) < 3072
        @test isapprox(tv.u(50.0, 50.0, 0.0, 0.0), 0.6; atol = 1e-12)
        @test isapprox(tv.v(50.0, 50.0, 0.0, 0.0), -0.45; atol = 1e-12)

        ta_g = Float32[280.0 + 2.0 * (i - 1) for i in 1:3, j in 1:2, k in 1:2]
        ps_g = fill(101325.0f0, 3, 2, 2)
        rh_g = fill(80.0f0, 3, 2, 2)
        cc_g = fill(50.0f0, 3, 2, 2)
        sw_g = fill(180.0f0, 3, 2, 2)
        tm_g = fill(1.0f-4, 3, 2, 2)
        st_hf = TethysFlow.SpatiotemporalBulkHeatFlux(
            ta_g, ps_g, rh_g, cc_g, sw_g, tm_g,
            0.0, 1.0 / 100.0, 3, 0.0, 1.0 / 100.0, 2, 7200.0, 3600.0, 0.06
        )
        @test size(st_hf.fields) == (6, 3, 2, 2)
        # Warmer air at x = 200 m (284 K vs 280 K) yields higher downward net heat flux into 10°C water
        @test st_hf(200.0, 50.0, 0.0, 10.0) > st_hf(0.0, 50.0, 0.0, 10.0)

        # 7. 2D barotropic wave CFL uses fractional_step_size and hypot(1/dx, 1/dy)
        sub_mock = (fractional_step_size = 0.04404378228702921, averaging_weights = ntuple(_ -> 1.0 / 32, 32))
        c_500 = sqrt(9.80665 * 500.0)
        @test TethysFlow._barotropic_wave_cfl(c_500, 502.7, sub_mock, 2000.0, 2000.0) > 1.0
        @test TethysFlow._barotropic_wave_cfl(c_500, 320.0, sub_mock, 2000.0, 2000.0) < 0.70

        # 8. Penetrative shortwave energy conservation, 0-layer sea ice, and FieldHaney SST restoring
        z_faces_sw = [-100.0, -50.0, -20.0, -10.0, -4.0, 0.0]
        g_sw = RectilinearGrid(
            CPU(); size = (4, 4, 5), x = (0.0, 4000.0), y = (0.0, 4000.0), z = z_faces_sw,
            topology = (Bounded, Bounded, Bounded)
        )
        rho0_cp_test = 1025.0 * 3991.0
        psw = TethysFlow.PenetrativeShortwaveForcing(st_hf; rho0_cp = rho0_cp_test)
        @test psw.R == 0.78 && psw.zeta1 == 1.4 && psw.zeta2 == 7.9
        clk_mock = (time = 0.0,)
        col_sum = 0.0
        for k in 1:5
            dz_k = z_faces_sw[k + 1] - z_faces_sw[k]
            col_sum += dz_k * psw(2, 2, k, g_sw, clk_mock, nothing)
        end
        q_sw_expected = TethysFlow.shortwave_net(st_hf, 1500.0, 1500.0, 0.0) / rho0_cp_test
        @test isapprox(col_sum, q_sw_expected; rtol = 1e-10)
        # Surface-only copy omits shortwave while preserving LW/sensible/latent
        st_hf_nosw = TethysFlow.without_shortwave(st_hf)
        @test isapprox(
            st_hf(50.0, 50.0, 0.0, 10.0) - st_hf_nosw(50.0, 50.0, 0.0, 10.0),
            TethysFlow.shortwave_net(st_hf, 50.0, 50.0, 0.0);
            rtol = 1e-10
        )

        # Build full model with penetrative shortwave + sea ice + field Haney SST restoring
        mdl_ice = TethysFlow.build_hydrodynamic_model(
            g_sw;
            Δt = 60.0,
            surface_heat_flux = st_hf,
            lateral_boundary_relaxation = true,
            lon_range = (-64.0, -63.0),
            lat_range = (44.0, 45.0),
            coriolis_latitude = 44.5,
            boundary_tracers = (
                T = (x, y, z) -> 2.0,
                S = (x, y, z) -> 32.0
            ),
            penetrative_shortwave = true,
            enable_sea_ice = true,
            sst_damping_coefficient = 15.0,
            sss_restoring_timescale = 86400.0,
            horizontal_diffusivity = 5.0
        )
        @test haskey(TethysFlow._MODEL_SEA_ICE, mdl_ice)
        # Verify SSS restoring freshens a too-salty surface (S_s = 34.0 > S_target = 32.0)
        set!(mdl_ice, T = 5.0, S = 34.0)
        Oceananigans.TimeSteppers.time_step!(mdl_ice, 60.0)
        @test all(Array(interior(mdl_ice.tracers.S, :, :, 5)) .< 34.0)
        # Supercool surface below freezing (-1.75 C at S=32) and verify freezing + brine rejection
        set!(mdl_ice, T = -3.0, S = 32.0)
        mdl_ice.clock.time = 3600.0
        sim_mock = (model = mdl_ice,)
        TethysFlow.update_sea_ice!(sim_mock)
        ice_st = TethysFlow._MODEL_SEA_ICE[mdl_ice]
        t_f_32 = TethysFlow.seawater_freezing_temperature(32.0)
        @test all(ice_st.h_ice .> 0.0f0)
        @test all(isapprox.(Array(interior(mdl_ice.tracers.T, :, :, 5)), t_f_32; atol = 1e-6))
        @test all(Array(interior(mdl_ice.tracers.S, :, :, 5)) .> 32.0)
        # Execute a real Oceananigans time step to verify discrete BC & forcing kernels
        Oceananigans.TimeSteppers.time_step!(mdl_ice, 10.0)
        @test all(isfinite, Array(interior(mdl_ice.tracers.T)))

        # Warm surface above freezing and verify melting + latent-heat cooling + freshening
        h_before = copy(Array(ice_st.h_ice))
        set!(mdl_ice, T = 2.0, S = 32.0)
        mdl_ice.clock.time = 7200.0
        TethysFlow.update_sea_ice!(sim_mock)
        @test all(Array(ice_st.h_ice) .< h_before)
        @test all(Array(interior(mdl_ice.tracers.T, :, :, 5)) .< 2.0)
        @test all(Array(interior(mdl_ice.tracers.S, :, :, 5)) .< 32.0)

        # Verify scotian_shelf.toml thermal-bias fixes parse cleanly
        ss_cfg = TethysFlow.configuration_to_options(
            TethysFlow.load_configuration(joinpath(@__DIR__, "..", "configs", "scotian_shelf.toml"))
        )
        @test ss_cfg.penetrative_shortwave === true
        @test ss_cfg.enable_sea_ice === true
        @test ss_cfg.sst_damping_coefficient == 15.0
        @test ss_cfg.sss_restoring_timescale == 2592000.0
        @test ss_cfg.horizontal_diffusivity == 5.0
        @test ss_cfg.bathy_smoothing_passes == 2
        @test ss_cfg.obs_assimilation_method === :optimal_interpolation
        @test ss_cfg.obs_bottom_temperature_file == "observations/bottom"
        @test ss_cfg.obs_profile_file == "observations/profiles"

        # 9. Time-windowed gridded observation nudging & sporadic data-gap handling
        obs_synth = (
            lon = [1500.0, 1500.0],
            lat = [1500.0, 1500.0],
            time = [0.0, 100.0 * 86400.0],
            depth = [80.0, 80.0],
            value = [1.5, 4.0]
        )
        obs_built = TethysFlow.build_gridded_observation_nudging(
            g_sw, obs_synth;
            tracer_name = :T,
            tau = 3600.0,
            B = 1.0,
            R = 1.0,
            horizontal_radius_m = 2000.0,
            vertical_radius_m = 20.0,
            time_window_seconds = 10.0 * 86400.0,
            time_sigma_seconds = 5.0 * 86400.0,
            clamp_to_bottom = true
        )
        @test !isnothing(obs_built)
        @test obs_built.n_obs == 2
        mdl_obs = TethysFlow.build_hydrodynamic_model(
            g_sw;
            Δt = 60.0,
            forcing = (T = obs_built.forcing,)
        )
        TethysFlow._MODEL_OBS_UPDATERS[mdl_obs] = [obs_built.updater]
        set!(mdl_obs, T = 8.0, S = 32.0)
        # At t = 0, observation at 1.5 C is active -> weight > 0 and bottom T cools toward 1.5 C
        TethysFlow.update_observation_nudging!((model = mdl_obs,))
        @test maximum(Array(interior(obs_built.updater.weight_field))) > 0.0f0
        Oceananigans.TimeSteppers.time_step!(mdl_obs, 60.0)
        @test Array(interior(mdl_obs.tracers.T))[2, 2, 1] < 8.0
        # At t = 50 days (inside sporadic data gap) -> weight drops cleanly to 0.0
        mdl_obs.clock.time = 50.0 * 86400.0
        TethysFlow.update_observation_nudging!((model = mdl_obs,))
        @test maximum(Array(interior(obs_built.updater.weight_field))) == 0.0f0

        # 10. Velocity stability watchdog checks both horizontal (5 m/s) and vertical (2 m/s) bounds
        set!(mdl_obs, u = 0.5, v = 0.5)
        @test TethysFlow.is_model_velocity_stable(mdl_obs)[1] === true
        set!(mdl_obs, u = 6.0, v = 0.0)
        @test TethysFlow.is_model_velocity_stable(mdl_obs)[1] === false
        set!(mdl_obs, u = 0.2, v = 0.2)
        interior(mdl_obs.velocities.w) .= 2.5
        @test TethysFlow.is_model_velocity_stable(mdl_obs)[1] === false

        # 11. Known compass bearing sign convention for rotated projection vector transform
        proj_rot = TethysFlow.build_projection(
            projection = "lambert",
            lon_center = -61.5,
            lat_center = 45.95,
            lat_1 = 42.5,
            lat_2 = 48.5,
            rotation_deg = 24.5
        )
        ug, vg = TethysFlow.rotate_vector_to_grid(proj_rot, 1.0, 0.0, -61.5, 45.95)
        @test isapprox(ug, cosd(24.5); atol = 1e-3)
        @test isapprox(vg, -sind(24.5); atol = 1e-3)
        ue, vn = TethysFlow.rotate_vector_to_geo(proj_rot, ug, vg, -61.5, 45.95)
        @test isapprox(ue, 1.0; atol = 1e-10)
        @test isapprox(vn, 0.0; atol = 1e-10)

        # 12. Deterministic cast-level holdout partitioning in _cast_holdout_decision
        n_casts = 200
        ho_flags = [
            TethysFlow._cast_holdout_decision(-61.5 + 0.05 * i, 44.0, Float64(i) * 86400.0, 0.2, 42)
            for i in 1:n_casts
        ]
        # Same station-day cast always maps to identical partition regardless of depth
        @test TethysFlow._cast_holdout_decision(-61.5, 44.0, 100.0, 0.2, 42) ===
              TethysFlow._cast_holdout_decision(-61.5, 44.0, 5000.0, 0.2, 42)
        @test 0.10 <= count(ho_flags) / n_casts <= 0.30
    end
end
