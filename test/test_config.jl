using Test
using TethysFlow

@testset "Configuration Loading, Round-Trip & Hydrodynamic Config" begin
    repo_root = normpath(joinpath(@__DIR__, ".."))
    default_toml = joinpath(repo_root, "configs", "default.toml")
    scotian_toml = joinpath(repo_root, "configs", "scotian_shelf.toml")

    @testset "TOML loading and validation" begin
        for path in (default_toml, scotian_toml)
            cfg = load_configuration(path)
            @test cfg isa Dict
            opts = configuration_to_options(cfg)
            @test opts isa HydrodynamicOptions

            roundtrip = TethysFlow.options_to_configuration(opts)
            @test haskey(roundtrip, "biology")
            @test haskey(roundtrip, "dvm")
            @test haskey(roundtrip, "molting_and_settlement")
            @test haskey(roundtrip, "tessellation")
            @test haskey(roundtrip, "observations")
            @test TethysFlow.validate_config_sections(roundtrip) === nothing

            opts2 = configuration_to_options(roundtrip)
            @test opts2.coriolis_latitude == opts.coriolis_latitude
            @test opts2.target_wave_cfl == opts.target_wave_cfl
            @test opts2.tidal_relaxation_timescale == opts.tidal_relaxation_timescale
            @test opts2.bulk_heat_flux == opts.bulk_heat_flux
            @test opts2.obs_assimilation_method == opts.obs_assimilation_method
        end
    end

    @testset "to_hydrodynamic_config conversion" begin
        opts = configuration_to_options(load_configuration(default_toml))
        hcfg = TethysFlow.to_hydrodynamic_config(opts)
        @test hcfg.tidal_relaxation_timescale == opts.tidal_relaxation_timescale
        @test hcfg.checkpoint_schedule isa Float64
        @test hcfg.coriolis_latitude == opts.coriolis_latitude
        @test hcfg.target_wave_cfl == opts.target_wave_cfl
        @test hcfg.divergence_limit == opts.divergence_velocity_limit
        @test hcfg.bulk_heat_flux == opts.bulk_heat_flux
    end

    @testset "Tidal relaxation timescale legacy key fallback" begin
        cfg = TethysFlow.get_default_configuration()
        delete!(cfg["tides"], "tidal_relaxation_timescale")
        cfg["tides"]["tidal_relaxation_timescale_seconds"] = 7200.0
        opts = configuration_to_options(cfg)
        @test opts.tidal_relaxation_timescale == 7200.0

        cfg["tides"]["tidal_relaxation_timescale"] = 1800.0
        opts_new = configuration_to_options(cfg)
        @test opts_new.tidal_relaxation_timescale == 1800.0
    end

    @testset "Observations section parsing" begin
        cfg = TethysFlow.get_default_configuration()
        cfg["observations"]["assimilation_method"] = "nudging"
        cfg["observations"]["nudging_tau_seconds"] = 1200.0
        cfg["observations"]["qc_vmin"] = -2.5
        cfg["observations"]["qc_vmax"] = 32.0
        cfg["observations"]["B"] = 1.5
        cfg["observations"]["R"] = 0.25
        opts = configuration_to_options(cfg)
        @test opts.obs_assimilation_method === :nudging
        @test opts.obs_nudging_tau == 1200.0
        @test opts.obs_qc_vmin == -2.5
        @test opts.obs_qc_vmax == 32.0
        @test opts.obs_B == 1.5
        @test opts.obs_R == 0.25
    end

    @testset "Turbulence closure and sponge timescale fallback" begin
        cfg = TethysFlow.get_default_configuration()
        cfg["hydrodynamics"]["turbulence_closure"] = "amd"
        delete!(cfg["boundaries"], "sponge_timescale_seconds")
        cfg["boundaries"]["sponge_timescale"] = 3600.0
        opts = configuration_to_options(cfg)
        @test opts.turbulence_closure === :amd
        @test opts.sponge_timescale == 3600.0

        rt = TethysFlow.options_to_configuration(opts)
        @test rt["hydrodynamics"]["turbulence_closure"] == "amd"
        @test haskey(rt["domain"], "crs")
        @test haskey(rt["domain"], "rotation_deg")
        opts2 = configuration_to_options(rt)
        @test opts2.turbulence_closure === :amd

        scotian_cfg = load_configuration(scotian_toml)
        scotian_opts = configuration_to_options(scotian_cfg)
        @test scotian_opts.tidal_constituents == [:M2, :S2, :N2]

        cfg_tess = deepcopy(cfg)
        cfg_tess["tessellation"] = Dict{String, Any}(
            "enable_voronoi" => true,
            "n_units" => 2500
        )
        @test TethysFlow.validate_config_sections(cfg_tess) === nothing
        opts_tess = configuration_to_options(cfg_tess)
        @test opts_tess.enable_voronoi == true
        @test opts_tess.voronoi_n_units == 2500
        rt_tess = TethysFlow.options_to_configuration(opts_tess)
        @test haskey(rt_tess, "tessellation")
        @test rt_tess["tessellation"]["enable_voronoi"] == true
        @test rt_tess["tessellation"]["n_units"] == 2500

        # Biology, DVM, molting, and tessellation survive round-trip even when Voronoi is off
        cfg_bio = deepcopy(cfg)
        cfg_bio["biology"] = Dict{String, Any}(
            "n_particles" => 250,
            "settlement_stochastic" => false,
            "cv_molt" => 0.15
        )
        cfg_bio["dvm"] = Dict{String, Any}("enable_dvm" => false)
        cfg_bio["molting_and_settlement"] = Dict{String, Any}("enable_molting" => false)
        opts_bio = configuration_to_options(cfg_bio)
        rt_bio = TethysFlow.options_to_configuration(opts_bio)
        @test haskey(rt_bio, "biology") && haskey(rt_bio, "dvm")
        @test haskey(rt_bio, "molting_and_settlement") && haskey(rt_bio, "tessellation")
        opts_bio2 = configuration_to_options(rt_bio)
        @test opts_bio2.n_particles == 250
        @test opts_bio2.settlement_stochastic == false
        @test opts_bio2.cv_molt ≈ 0.15
        @test opts_bio2.enable_dvm == false
        @test opts_bio2.enable_molting == false

        hcfg_fwd = TethysFlow.to_hydrodynamic_config(opts)
        @test hcfg_fwd.turbulence_closure == opts.turbulence_closure
        @test hcfg_fwd.horizontal_viscosity == opts.horizontal_viscosity
        @test hcfg_fwd.tidal_placement == opts.tidal_placement
    end

    @testset "Astronomical tide diurnal equilibrium phase" begin
        using Dates
        t_ref = DateTime(2023, 6, 1, 0, 0, 0)
        k1 = TethysFlow.astronomical_tide_correction(:K1, t_ref)
        o1 = TethysFlow.astronomical_tide_correction(:O1, t_ref)
        p1 = TethysFlow.astronomical_tide_correction(:P1, t_ref)
        q1 = TethysFlow.astronomical_tide_correction(:Q1, t_ref)
        @test isfinite(k1.f) && isfinite(k1.phase)
        @test isfinite(o1.f) && isfinite(o1.phase)
        @test isfinite(p1.f) && isfinite(p1.phase)
        @test isfinite(q1.f) && isfinite(q1.phase)
        # P1 (tau + s - 2h + 90) and K1 (tau + s - 90) at vernal equinox (2h ≈ 0)
        # differ in equilibrium phase v0 by ~pi rad (180 deg).
        t_eq = DateTime(2023, 3, 21, 0, 0, 0)
        k1_eq = TethysFlow.astronomical_tide_correction(:K1, t_eq)
        p1_eq = TethysFlow.astronomical_tide_correction(:P1, t_eq)
        dphase = mod2pi(p1_eq.v0 - k1_eq.v0 + pi) - pi
        @test abs(abs(dphase) - pi) < 0.1
    end

    @testset "CLI --all includes visualization segment" begin
        cli_mod = Module(:_TethysFlowCLITest)
        Base.include(cli_mod, joinpath(@__DIR__, "..", "TethysFlowRun.jl"))
        f_all = cli_mod.parse_args(["--all", "--config=scotian_shelf"])
        @test f_all["all"] == true
        @test cli_mod.resolve_requested_segments(f_all) == ["all"]
        f_viz = cli_mod.parse_args(["--viz"])
        @test f_viz["viz"] == true
        @test isempty(cli_mod.resolve_requested_segments(f_viz))
    end
end
