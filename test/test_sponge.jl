# ==============================================================================
# TethysFlow Test: Lateral Sponge Relaxation
# ==============================================================================

using Test
using Oceananigans
using TethysFlow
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
end
