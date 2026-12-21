"""
    sea_ice.jl

Lightweight 0-layer thermodynamic sea-ice parameterization and penetrative
shortwave / field-targeted Haney SST surface flux couplings.
"""

"""
    PenetrativeShortwaveForcing{F, H}

GPU-adaptable Oceananigans `Forcing` (`discrete_form = true`) depositing 2-band
Jerlov optical shortwave radiation across depth cells (Paulson & Simpson 1977):
```math
I(z) = Q_{\\text{sw}}(x, y, t) \\left[ R \\exp(z / \\zeta_1) + (1 - R) \\exp(z / \\zeta_2) \\right]
```
Any residual irradiance reaching the deepest wet cell is absorbed there so
column-integrated heating equals `Q_sw / (ρ_0 c_p)` identically. When `h_ice` is
supplied, ice cover raises the effective surface albedo from `albedo_ocean` to
`albedo_ice`.
"""
struct PenetrativeShortwaveForcing{F, H} <: Function
    sw_flux::F
    h_ice::H
    rho0_cp::Float64
    R::Float64
    zeta1::Float64
    zeta2::Float64
    h_crit::Float64
    albedo_ocean::Float64
    albedo_ice::Float64
end

function PenetrativeShortwaveForcing(
    sw_flux::F;
    h_ice::H = nothing,
    rho0_cp::Real = 1025.0 * 3991.0,
    R::Real = 0.78,
    zeta1::Real = 1.4,
    zeta2::Real = 7.9,
    h_crit::Real = 0.5,
    albedo_ocean::Real = 0.06,
    albedo_ice::Real = 0.65
) where {F, H}
    return PenetrativeShortwaveForcing{F, H}(
        sw_flux, h_ice, Float64(rho0_cp), Float64(R), Float64(zeta1), Float64(zeta2),
        Float64(h_crit), Float64(albedo_ocean), Float64(albedo_ice)
    )
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    p::PenetrativeShortwaveForcing
) = PenetrativeShortwaveForcing(
    Oceananigans.Architectures.on_architecture(to, p.sw_flux);
    h_ice = isnothing(p.h_ice) ? nothing : Oceananigans.Architectures.on_architecture(to, p.h_ice),
    rho0_cp = p.rho0_cp, R = p.R, zeta1 = p.zeta1, zeta2 = p.zeta2,
    h_crit = p.h_crit, albedo_ocean = p.albedo_ocean, albedo_ice = p.albedo_ice
)

Adapt.adapt_structure(to, p::PenetrativeShortwaveForcing) =
    PenetrativeShortwaveForcing(
        Adapt.adapt(to, p.sw_flux),
        isnothing(p.h_ice) ? nothing : Adapt.adapt(to, p.h_ice),
        p.rho0_cp, p.R, p.zeta1, p.zeta2, p.h_crit, p.albedo_ocean, p.albedo_ice
    )

@inline function _jerlov_transmission(z::Float64, R::Float64, z1::Float64, z2::Float64)
    z >= 0.0 && return 1.0
    return R * exp(z / z1) + (1.0 - R) * exp(z / z2)
end

@inline function (p::PenetrativeShortwaveForcing)(i, j, k, grid, clock, model_fields)
    z_top = Float64(Oceananigans.Grids.znode(i, j, k + 1, grid, Center(), Center(), Face()))
    z_bot = Float64(Oceananigans.Grids.znode(i, j, k, grid, Center(), Center(), Face()))
    dz = z_top - z_bot
    dz <= 0.0 && return 0.0

    f_top = _jerlov_transmission(z_top, p.R, p.zeta1, p.zeta2)
    is_bottom_wet = (k == 1) ||
        Oceananigans.ImmersedBoundaries.immersed_cell(i, j, k - 1, grid)
    df = is_bottom_wet ? f_top :
         (f_top - _jerlov_transmission(z_bot, p.R, p.zeta1, p.zeta2))
    df <= 0.0 && return 0.0

    x = Float64(Oceananigans.Grids.xnode(i, j, k, grid, Center(), Center(), Center()))
    y = Float64(Oceananigans.Grids.ynode(i, j, k, grid, Center(), Center(), Center()))
    q_sw = shortwave_net(p.sw_flux, x, y, clock.time)
    q_sw <= 0.0 && return 0.0

    if !isnothing(p.h_ice)
        hi = Float64(@inbounds p.h_ice[i, j])
        if hi > 0.0
            a_ice = min(1.0, hi / p.h_crit)
            eff_alb = p.albedo_ocean * (1.0 - a_ice) + p.albedo_ice * a_ice
            q_sw *= (1.0 - eff_alb) / max(1.0 - p.albedo_ocean, 1e-6)
        end
    end

    return (q_sw / p.rho0_cp) * (df / dz)
end

"""
    FieldHaneySurfaceFlux{F, A, H}

GPU-adaptable discrete top `FluxBoundaryCondition` evaluator combining a base
surface heat flux `base_flux(x, y, t, T_s)` with spatially and seasonally varying
Haney SST restoring toward the surface slice of `target_field` (active when it is
supplied and `lambda > 0`), plus sea-ice thermal insulation when `h_ice` is
present. The insulation factor `1 - 0.7 a_ice` is applied to the summed bulk and
Haney terms, so ice cover damps the restoring exactly as it damps the bulk
exchange.
"""
struct FieldHaneySurfaceFlux{F, A, H} <: Function
    base_flux::F
    target_field::A
    h_ice::H
    lambda::Float64
    rho0_cp::Float64
    h_crit::Float64
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    f::FieldHaneySurfaceFlux
) = FieldHaneySurfaceFlux(
    Oceananigans.Architectures.on_architecture(to, f.base_flux),
    isnothing(f.target_field) ? nothing : f.target_field,
    isnothing(f.h_ice) ? nothing : Oceananigans.Architectures.on_architecture(to, f.h_ice),
    f.lambda, f.rho0_cp, f.h_crit
)

Adapt.adapt_structure(to, f::FieldHaneySurfaceFlux) =
    FieldHaneySurfaceFlux(
        Adapt.adapt(to, f.base_flux),
        isnothing(f.target_field) ? nothing : Adapt.adapt(to, f.target_field),
        isnothing(f.h_ice) ? nothing : Adapt.adapt(to, f.h_ice),
        f.lambda, f.rho0_cp, f.h_crit
    )

@inline function (f::FieldHaneySurfaceFlux)(i, j, grid, clock, model_fields, args...)
    nz = grid.Nz
    x = Float64(Oceananigans.Grids.xnode(i, j, nz, grid, Center(), Center(), Center()))
    y = Float64(Oceananigans.Grids.ynode(i, j, nz, grid, Center(), Center(), Center()))
    T_s = Float64(@inbounds model_fields.T[i, j, nz])
    q_base = Float64(f.base_flux(x, y, clock.time, T_s))

    insulation = 1.0
    if !isnothing(f.h_ice)
        hi = Float64(@inbounds f.h_ice[i, j])
        if hi > 0.0
            a_ice = min(1.0, hi / f.h_crit)
            # Insulate turbulent, radiative and Haney restoring exchange under ice cover.
            insulation = 1.0 - 0.7 * a_ice
        end
    end

    q_haney = 0.0
    if f.lambda > 0.0 && !isnothing(f.target_field)
        T_tgt = Float64(@inbounds f.target_field[i, j, nz])
        if isfinite(T_tgt)
            q_haney = f.lambda * (T_tgt - T_s)
        end
    end

    return -insulation * (q_base + q_haney) / f.rho0_cp
end

"""
    FieldSalinityRestoringFlux{A}

GPU-adaptable discrete top `FluxBoundaryCondition` evaluator for `:S` applying
gentle surface salinity (SSS) restoring toward the surface slice of `target_field`:
```math
F_S^{\\text{top}} = -v_p (S_{\\text{target}} - S_{\\text{surf}})
```
where `piston_velocity = Δz_top / τ_sss` (m s⁻¹), `Δz_top` being the thickness of
the surface cell the flux is applied to. The flux enters that cell divided by
`Δz_top`, so the surface salinity relaxes with e-folding time exactly `τ_sss`
(not `τ_sss·Δz_top/10`, which a fixed 10 m mixed-layer assumption would give).
Oceananigans' upward-positive top flux convention yields `∂S/∂t > 0` when
`S_surf < S_target` and freshening (`∂S/∂t < 0`) when `S_surf > S_target`.
"""
struct FieldSalinityRestoringFlux{A} <: Function
    target_field::A
    piston_velocity::Float64
end

Oceananigans.Architectures.on_architecture(
    ::Oceananigans.Architectures.AbstractArchitecture,
    f::FieldSalinityRestoringFlux
) = f

Adapt.adapt_structure(to, f::FieldSalinityRestoringFlux) =
    FieldSalinityRestoringFlux(Adapt.adapt(to, f.target_field), f.piston_velocity)

@inline function (f::FieldSalinityRestoringFlux)(i, j, grid, clock, model_fields, args...)
    nz = grid.Nz
    S_s = Float64(@inbounds model_fields.S[i, j, nz])
    S_tgt = Float64(@inbounds f.target_field[i, j, nz])
    (isfinite(S_tgt) && S_tgt > 0.0 && isfinite(S_s)) || return 0.0
    return -f.piston_velocity * (S_tgt - S_s)
end

"""
    IceAttenuatedStress{F, H}

GPU-adaptable discrete top `FluxBoundaryCondition` wrapper attenuating surface
wind stress under fractional sea-ice cover `a_ice = min(1, h_ice / h_crit)`.
"""
struct IceAttenuatedStress{F, H} <: Function
    base_stress::F
    h_ice::H
    h_crit::Float64
    attenuation::Float64
end

# A boundary face `i` sits between cell centres `i-1` and `i`, while `h_ice` is stored
# at centres. The face samples the centre on its right, and the last face (`i = n+1`)
# samples the last centre `n`; the mapping is written out so it is single-valued and
# does not depend on the edge behaviour of `clamp`.
@inline function _face_to_center_index(i, n)
    return i < 1 ? 1 : (i > n ? n : i)
end

Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    s::IceAttenuatedStress
) = IceAttenuatedStress(
    Oceananigans.Architectures.on_architecture(to, s.base_stress),
    isnothing(s.h_ice) ? nothing : Oceananigans.Architectures.on_architecture(to, s.h_ice),
    s.h_crit, s.attenuation
)

Adapt.adapt_structure(to, s::IceAttenuatedStress) =
    IceAttenuatedStress(
        Adapt.adapt(to, s.base_stress),
        isnothing(s.h_ice) ? nothing : Adapt.adapt(to, s.h_ice),
        s.h_crit, s.attenuation
    )

@inline function (s::IceAttenuatedStress)(i, j, grid, clock, model_fields, args...)
    nz = grid.Nz
    x = Float64(Oceananigans.Grids.xnode(i, j, nz, grid, Center(), Center(), Center()))
    y = Float64(Oceananigans.Grids.ynode(i, j, nz, grid, Center(), Center(), Center()))
    tau_val = s.base_stress isa Number ? Float64(s.base_stress) :
              Float64(s.base_stress(x, y, clock.time))
    if !isnothing(s.h_ice)
        ii = _face_to_center_index(i, size(s.h_ice, 1))
        jj = _face_to_center_index(j, size(s.h_ice, 2))
        hi = Float64(@inbounds s.h_ice[ii, jj])
        if hi > 0.0
            a_ice = min(1.0, hi / s.h_crit)
            tau_val *= (1.0 - s.attenuation * a_ice)
        end
    end
    return tau_val
end

"""
    ThermodynamicSeaIceState{A}

Mutable 0-layer thermodynamic sea-ice state (Semtner formulation) attached to a
model via `_MODEL_SEA_ICE`. Tracks 2D ice thickness `h_ice` (m) on the model
architecture and conserves heat and salt during freezing, brine rejection, and
spring melting.

`h_ice` lives outside the model's prognostic fields, so Oceananigans'
`Checkpointer` does not serialise it: after a restart the ice cover begins at
zero, and only `last_update_time` is carried over (from the checkpoint clock, in
`setup_hydrodynamic_simulation`). A restart therefore loses the ice state even
though the ocean state is exact; the first thermodynamic update is limited to
one update interval so that the lost history cannot be integrated in a single
callback. `h_max` caps ice growth; when the cap is reached the remaining
supercooling stays in the surface cell rather than being converted to heat.
"""
mutable struct ThermodynamicSeaIceState{A <: AbstractMatrix{Float32}}
    h_ice::A
    last_update_time::Float64
    dz_top::Float64
    rho_ice::Float64
    L_f::Float64
    S_ice::Float64
    rho0::Float64
    cp::Float64
    h_max::Float64
    tau_melt::Float64
end

# The callback interval of the thermodynamic update. Shared with the callback
# registered in `setup_hydrodynamic_simulation`, and used to bound a first update
# after a restart whose elapsed time is not known.
const _SEA_ICE_UPDATE_INTERVAL = 3600.0

# `h_ice` is deliberately not a model field (it is not part of the hydrodynamic
# state), which is why it is not checkpointed; see `ThermodynamicSeaIceState`.
const _MODEL_SEA_ICE = WeakKeyDict{Any, ThermodynamicSeaIceState}()

function _init_sea_ice_state(grid; rho0::Real = 1025.0)
    arch = Oceananigans.Architectures.architecture(grid)
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    cpu_g = arch isa CPU ? base_g : Oceananigans.Architectures.on_architecture(CPU(), base_g)
    nx, ny, nz = size(cpu_g)
    z_top = Float64(Oceananigans.Grids.znode(1, 1, nz + 1, cpu_g, Center(), Center(), Face()))
    z_bot = Float64(Oceananigans.Grids.znode(1, 1, nz, cpu_g, Center(), Center(), Face()))
    dz_top = z_top - z_bot
    dz_top > 0.0 || error(
        "The surface cell of the $(nz)-level grid has non-positive thickness " *
        "$(dz_top) m; sea ice cannot be initialised on it."
    )
    h_arr = Oceananigans.Architectures.on_architecture(arch, zeros(Float32, nx, ny))
    return ThermodynamicSeaIceState(
        h_arr, 0.0, dz_top, 917.0, 3.34e5, 4.0, Float64(rho0), 3991.0, 3.0, 86400.0
    )
end

"""
    update_sea_ice!(sim)

Advance the 0-layer thermodynamic sea-ice state attached to `sim.model` over the
elapsed interval since the previous update. Freezes supercooled surface water
toward `seawater_freezing_temperature(S)` with brine rejection, and melts
existing ice when `T_surf > T_freeze` with latent-heat cooling and meltwater
mixing.

Both branches update the surface heat budget with the ice that actually formed or
melted: growth is capped by `h_max` without warming the cell past what the grown
ice can account for, and melting uses the exact salt-conserving meltwater mixing
so no salinity floor is needed. The interval is limited to one
`_SEA_ICE_UPDATE_INTERVAL`; after a restart, where `h_ice` is lost, this prevents
the whole elapsed run from being integrated in one callback.
"""
function update_sea_ice!(sim)
    model = sim.model
    state = get(_MODEL_SEA_ICE, model, nothing)
    state === nothing && return nothing
    (:T in keys(model.tracers) && :S in keys(model.tracers)) || return nothing

    t_now = Float64(model.clock.time)
    # A clock that moved backwards leaves no valid interval to integrate.
    state.last_update_time > t_now && (state.last_update_time = t_now)
    dt = min(t_now - state.last_update_time, _SEA_ICE_UPDATE_INTERVAL)
    dt <= 0.0 && return nothing

    grid = model.grid
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    nx, ny, nz = size(base_g)
    dz_top = state.dz_top

    T_surf = Array{Float64, 2}(interior(model.tracers.T, :, :, nz))
    S_surf = Array{Float64, 2}(interior(model.tracers.S, :, :, nz))
    h_host = Array{Float32, 2}(state.h_ice)

    rho_cp_dz = state.rho0 * state.cp * dz_top
    rho_Lf = state.rho_ice * state.L_f
    melt_frac = min(1.0, dt / state.tau_melt)
    changed = false

    @inbounds for j in 1:ny, i in 1:nx
        t_val = T_surf[i, j]
        s_val = S_surf[i, j]
        (isfinite(t_val) && isfinite(s_val) && s_val > 0.0) || continue
        t_f = seawater_freezing_temperature(s_val)
        hi = Float64(h_host[i, j])

        if t_val < t_f
            # Freezing: grow ice and reject brine. Only the heat released by the ice
            # that can still form is removed from the cell, so the `h_max` cap cannot
            # create heat: at the cap the cell stays supercooled (no sink) instead of
            # being clamped to the freezing point.
            dh = (rho_cp_dz * (t_f - t_val)) / rho_Lf
            dh_eff = min(dh, max(0.0, state.h_max - hi))
            if dh_eff > 0.0
                h_host[i, j] = Float32(hi + dh_eff)
                T_surf[i, j] = t_val + (rho_Lf * dh_eff) / rho_cp_dz
                ds = max(0.0, s_val - state.S_ice) * (state.rho_ice / state.rho0) *
                     (dh_eff / dz_top)
                S_surf[i, j] = s_val + ds
                changed = true
            end
        elseif hi > 0.0 && t_val > t_f
            # Melting: absorb latent heat from the ocean surface and mix meltwater in.
            # The salinity update is the exact conservative mixing
            #     S' = (S Δz + S_ice Δh ρ_ice/ρ₀) / (Δz + Δh ρ_ice/ρ₀),
            # of which the previous (S - S_ice) Δh ρ_ice/(ρ₀ Δz) was the small-melt
            # limit. It cannot drive S negative, so no floor (and no silently
            # discarded salt) is needed.
            dh_pot = (rho_cp_dz * (t_val - t_f)) / rho_Lf
            dh_melt = min(hi, dh_pot * melt_frac)
            if dh_melt > 0.0
                fw = (state.rho_ice / state.rho0) * dh_melt
                h_host[i, j] = Float32(max(0.0, hi - dh_melt))
                T_surf[i, j] = t_val - (rho_Lf * dh_melt) / rho_cp_dz
                S_surf[i, j] = (s_val * dz_top + state.S_ice * fw) / (dz_top + fw)
                changed = true
            end
        end
    end

    if changed
        copyto!(state.h_ice, h_host)
        copyto!(view(interior(model.tracers.T), :, :, nz), T_surf)
        copyto!(view(interior(model.tracers.S), :, :, nz), S_surf)
    end
    state.last_update_time = t_now
    return nothing
end
