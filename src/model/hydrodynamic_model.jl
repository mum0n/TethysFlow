"""
    hydrodynamic_model.jl

Configuration and initialization of hydrostatic free-surface ocean models
in Oceananigans.jl for coastal shelf domains.
"""

using Oceananigans
using Oceananigans.Units
using Oceananigans.BoundaryConditions: PerturbationAdvection, NormalFlowBoundaryCondition, ValueBoundaryCondition
# `ContinuousForcing` and `Relaxation` live in `Oceananigans.Forcings`, which
# Oceananigans `using`s internally but does not re-export at top level, so they are
# imported by name.
using Oceananigans.BoundaryConditions: ContinuousBoundaryFunction
using Oceananigans: BulkDrag
using Oceananigans.Forcings: ContinuousForcing, MultipleForcings, Relaxation
using Dates
using NCDatasets
using Interpolations
using Interpolations: interpolate, BSpline, Linear
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState

import Adapt

"""
    CartesianSpongeMask <: Function

`isbits` callable functor implementing Price & Aumont (2011) quadratic lateral sponge
relaxation weights γ ∈ [0, 1] on the geographic spherical grid.
"""
struct CartesianSpongeMask <: Function
    lon_min::Float64
    lon_max::Float64
    lat_min::Float64
    lat_max::Float64
    sponge_width::Float64
    active_east::Bool
    active_west::Bool
    active_north::Bool
    active_south::Bool
end
Adapt.adapt_structure(to, s::CartesianSpongeMask) = s
Oceananigans.Architectures.on_architecture(to, s::CartesianSpongeMask) = Adapt.adapt(to, s)

struct TidalMask{W} <: Function
    mask_bay::Bool
    x0::Float64
    inv_dx::Float64
    nx::Int
    y0::Float64
    inv_dy::Float64
    ny::Int
    weights::W
end
Adapt.adapt_structure(to, m::TidalMask) =
    TidalMask(m.mask_bay, m.x0, m.inv_dx, m.nx, m.y0, m.inv_dy, m.ny,
              Adapt.adapt(to, m.weights))
Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    m::TidalMask
) = TidalMask(
    m.mask_bay, m.x0, m.inv_dx, m.nx, m.y0, m.inv_dy, m.ny,
    m.weights === nothing ? nothing : Oceananigans.Architectures.on_architecture(to, m.weights)
)
# Nearest host cell for a coordinate, with an explicit tie rule. `round` is
# tie-to-even, so a coordinate exactly halfway between two cell centres would map
# to the left or the right neighbour depending on the parity of the index; flooring
# the shifted offset always selects the cell on the right of the face instead.
@inline function _nearest_cell_index(coord, origin, inv_spacing, n)
    raw = floor(Int, (coord - origin) * inv_spacing + 0.5) + 1
    return clamp(raw, 1, n)
end

@inline function (m::TidalMask)(x, y, z)
    (m.mask_bay && m.weights !== nothing) || return 1.0
    i = _nearest_cell_index(x, m.x0, m.inv_dx, m.nx)
    j = _nearest_cell_index(y, m.y0, m.inv_dy, m.ny)
    @inbounds return Float64(m.weights[i, j])
end

function _build_tidal_mask(base_g, arch, mask_bay_of_fundy::Bool, projection)
    mask_bay_of_fundy || return TidalMask(false, 0.0, 0.0, 0, 0.0, 0.0, 0, nothing)
    cpu_g = arch isa GPU ? on_architecture(CPU(), base_g) : base_g
    xs = collect(Float64, xnodes(cpu_g, Center()))
    ys = collect(Float64, ynodes(cpu_g, Center()))
    nx, ny = length(xs), length(ys)
    x0 = xs[1]
    inv_dx = nx > 1 ? 1.0 / (xs[2] - xs[1]) : 0.0
    y0 = ys[1]
    inv_dy = ny > 1 ? 1.0 / (ys[2] - ys[1]) : 0.0
    planar_proj = projection !== nothing && is_planar(projection)
    w_cpu = Matrix{Float32}(undef, nx, ny)
    for j in 1:ny, i in 1:nx
        lon, lat = planar_proj ? project_inverse(projection, xs[i], ys[j]) : (xs[i], ys[j])
        w_cpu[i, j] = is_in_bay_of_fundy(lon, lat) ? 0.0f0 : 1.0f0
    end
    w_arch = on_architecture(arch, w_cpu)
    return TidalMask(true, x0, inv_dx, nx, y0, inv_dy, ny, w_arch)
end

struct MaxMask{A, B} <: Function
    a::A
    b::B
end
Adapt.adapt_structure(to, m::MaxMask) = MaxMask(Adapt.adapt(to, m.a), Adapt.adapt(to, m.b))
Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    m::MaxMask
) = MaxMask(
    Oceananigans.Architectures.on_architecture(to, m.a),
    Oceananigans.Architectures.on_architecture(to, m.b)
)
@inline (m::MaxMask)(x, y, z) = max(m.a(x, y, z), m.b(x, y, z))

struct MinMask{A, B} <: Function
    a::A
    b::B
end
Adapt.adapt_structure(to, m::MinMask) = MinMask(Adapt.adapt(to, m.a), Adapt.adapt(to, m.b))
Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    m::MinMask
) = MinMask(
    Oceananigans.Architectures.on_architecture(to, m.a),
    Oceananigans.Architectures.on_architecture(to, m.b)
)
@inline (m::MinMask)(x, y, z) = min(m.a(x, y, z), m.b(x, y, z))

"""
    VirtualSaltFlux{F} <: Function

Callable top boundary flux mapping freshwater flux `E - P - R` (m s⁻¹) to
Oceananigans upward-positive virtual salt flux `-S * fw`.
"""
struct VirtualSaltFlux{F} <: Function
    fw::F
    function VirtualSaltFlux{F}(fw::F) where F
        (fw isa Real || fw isa Function) || throw(
            ArgumentError("freshwater_flux must be a Real or Function, got $(typeof(fw)).")
        )
        return new{F}(fw)
    end
end
VirtualSaltFlux(fw::F) where F = VirtualSaltFlux{F}(fw)
Adapt.adapt_structure(to, v::VirtualSaltFlux) = VirtualSaltFlux(Adapt.adapt(to, v.fw))
Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    v::VirtualSaltFlux
) = VirtualSaltFlux(Oceananigans.Architectures.on_architecture(to, v.fw))
@inline (v::VirtualSaltFlux{<:Real})(x, y, t, S) = -Float64(S) * Float64(v.fw)
@inline (v::VirtualSaltFlux)(x, y, t, S) = -Float64(S) * Float64(v.fw(x, y, t))

@inline function (s::CartesianSpongeMask)(x, y, z)
    gamma_e = if !s.active_east || x <= (s.lon_max - s.sponge_width)
        0.0
    elseif x >= s.lon_max
        1.0
    else
        ((x - (s.lon_max - s.sponge_width)) / s.sponge_width)^2
    end

    gamma_w = if !s.active_west || x >= (s.lon_min + s.sponge_width)
        0.0
    elseif x <= s.lon_min
        1.0
    else
        (((s.lon_min + s.sponge_width) - x) / s.sponge_width)^2
    end

    gamma_n = if !s.active_north || y <= (s.lat_max - s.sponge_width)
        0.0
    elseif y >= s.lat_max
        1.0
    else
        ((y - (s.lat_max - s.sponge_width)) / s.sponge_width)^2
    end

    gamma_s = if !s.active_south || y >= (s.lat_min + s.sponge_width)
        0.0
    elseif y <= s.lat_min
        1.0
    else
        (((s.lat_min + s.sponge_width) - y) / s.sponge_width)^2
    end

    return max(gamma_e, gamma_w, gamma_n, gamma_s)
end

# Import domain constants

"""
    build_hydrodynamic_model(grid; kwargs...) -> HydrostaticFreeSurfaceModel

Build a hydrostatic ocean model directly as an Oceananigans `HydrostaticFreeSurfaceModel`,
returning the bare model so that existing call sites (`set!`, `model.velocities`,
`model.tracers`, `model.closure`, `model.grid`) continue to work unchanged.

The model is constructed with `HydrostaticFreeSurfaceModel(grid; kwargs...)` rather than
through an intermediate `Simulation`, because this package supplies its own adaptive
stepping, checkpointing and JLD2 output machinery and therefore only needs the model object.

# Physics defaults chosen here, and why they differ from the library defaults
- `equation_of_state = TEOS10EquationOfState(reference_density = 1025)`. The library default
  is `reference_density = 1020`; this package works in the Boussinesq sense with ρ₀ = 1025.
  TEOS-10 is a full equation of state rather than the linearised form used previously, so
  buoyancy and N² differ from the old `LinearEquationOfState` results  -  this is an accuracy
  improvement, not a like-for-like swap.
- `coriolis` defaults to `HydrostaticSphericalCoriolis` on a `LatitudeLongitudeGrid`
  and to `ProjectedBetaPlane` (at the projection's latitude and convergence angle) on a
  `RectilinearGrid`; an explicitly supplied `coriolis` is used unchanged. The previous
  manual builder used `FPlane(latitude = 44.5)`, which freezes f and omits the β term;
  over a 42-47.5 °N domain the β term is not negligible, so the spherical form is more
  appropriate.
- `closure` defaults to `ConvectiveAdjustmentVerticalDiffusivity` on the caller's
  background `ν`/`κ`. Pass `closure = :catke` for CATKE, Oceananigans' one-equation
  prognostic TKE closure (in the NEMO lineage); `:nemotke` and `:tke` are legacy aliases
  for `:catke`, not a separate NEMO TKE scheme. `:smagorinsky` and `:amd` select those
  lateral closures, and an unrecognised symbol is an error.
- `free_surface` is forwarded unchanged when supplied; the driver builds
  `SplitExplicitFreeSurface(grid; substeps = 45)`. A fixed substep request is not the
  number of substeps executed: Oceananigans trims the averaging kernel to its last
  positive weight, so with the default kernel 32 of the 45 requested substeps run and
  the barotropic step is `fractional_step_size ≈ 0.04404` of `Δt` rather than `Δt/45`.
  The barotropic Courant number is therefore
  `c·Δt·0.04404·hypot(1/Δx, 1/Δy) ≤ target_wave_cfl`, with `c = sqrt(g·H)`, and it
  depends on the time step because the substep count is fixed.
- The quadratic seabed friction is applied as a `BulkDrag` bottom boundary condition with
  the caller's `cd_drag`. `HydrostaticFreeSurfaceModel` has no `bottom_drag` or
  `cd_drag` keyword in this build, and `Default` is not part of Oceananigans' public API,
  so the coefficient is carried by the boundary condition rather than by the model
  constructor.
- `tidal_placement = :boundary` (default): under hydrostatic primitive equations, vertical velocity
  is diagnostic:
  ```math
  w(x, y, z, t) = -\\int_{-H}^z \\left(\\frac{\\partial u}{\\partial x} + \\frac{\\partial v}{\\partial y}\\right) dz
  ```
  Relaxing interior horizontal velocities across steep shelf slopes (`∇H >> 0`) imposes severe
  artificial volume flux divergence, driving vertical velocities exceeding 5-10 m/s and collapsing Δt.
  `:boundary` restricts tidal relaxation to the open-boundary sponge layer so barotropic
  tidal waves enter and propagate hydrostatically across the continental shelf. Pass `:interior`
  only when simulating closed unconstrained basins without lateral sponges.
- `obc_type` is validated but does not select between distinct numerical schemes: the open
  lateral boundaries always use Oceananigans' `PerturbationAdvection` relaxation
  (`sponge_tau` inflow timescale, infinite outflow timescale), and `:clamped` installs no
  lateral boundary condition at all. `:flather_chapman` and `:radiation` are accepted labels
  because the TOML configuration uses them; they do not implement Flather-Chapman or
  radiation conditions.
"""

"""
    _materialise_boundary_velocity(grid, source, face::Symbol) -> Field

The boundary velocity as a field on the model's own grid.

`face` is `:x` for the zonal component and `:y` for the meridional one, because the
target of a relaxation on `u` is indexed on `u`'s own faces, and a target on the wrong
faces is not a wrong answer, it is an answer about the wrong places. The field's data
array has the same size and offsets as the relaxed field's own, so the kernel's index
arithmetic is the same for both.

`source` is queried at geographic `(lon, lat)` coordinates even when the model grid is
planar; the configured projection is inverse-applied to grid points first. The stored
boundary components are already in model-grid orientation. `z` is NEGATIVE DOWN, the
model's convention and the one the boundary interpolators use. A source callable only as
`(lon, lat, z, t)` is called with `t = 0`: the boundary velocity is a climatology, and
the tidal signal is supplied separately by the tidal forcing.
"""
function _set_field_via_host_f32!(fld::Field, fn::Function, grid)
    if !(architecture(grid) isa GPU)
        set!(fld, fn)
        return fld
    end
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    cpu_g = on_architecture(CPU(), base_g)
    LX, LY, LZ = Oceananigans.Fields.location(fld)
    host_f = Field{LX, LY, LZ}(cpu_g, Float32)
    set!(host_f, fn)
    set!(fld, Array{Float32, 3}(interior(host_f)))
    return fld
end

function _materialise_boundary_velocity(grid, source, face::Symbol; projection = nothing)
    fld = face === :x ? XFaceField(grid, Float32) : YFaceField(grid, Float32)
    geographic_query = projection !== nothing && is_planar(projection)
    if applicable(source, 0.0, 0.0, 0.0)
        _set_field_via_host_f32!(fld, (x, y, z) -> begin
            lon, lat = geographic_query ? project_inverse(projection, x, y) : (x, y)
            Float32(source(lon, lat, z))
        end, grid)
    elseif applicable(source, 0.0, 0.0, 0.0, 0.0)
        _set_field_via_host_f32!(fld, (x, y, z) -> begin
            lon, lat = geographic_query ? project_inverse(projection, x, y) : (x, y)
            Float32(source(lon, lat, z, 0.0))
        end, grid)
    else
        error(
            "A boundary velocity must be callable as (lon, lat, z) or (lon, lat, z, t) " *
            "with z negative down."
        )
    end
    return fld
end

"""
    MonthlyBoundaryInterpolator(monthly, t0_month)

Time-periodic 12-month climatology interpolator for lateral boundary targets.
Calling `itp(lon, lat, z)` evaluates at `t0_month`; calling `itp(lon, lat, z, t)`
interpolates linearly between adjacent monthly climatology frames for `t` seconds
after initialization.
"""
struct MonthlyBoundaryInterpolator <: Function
    monthly::Vector{Function}
    t0_month::Float64
end

function _monthly_blend_weights(t_seconds::Real, t0_month::Real)
    sec_per_month = (365.25 * 86400.0) / 12.0
    m_pos = mod(Float64(t0_month) - 1.0 + Float64(t_seconds) / sec_per_month, 12.0)
    m0 = floor(Int, m_pos) + 1
    m1 = mod1(m0 + 1, 12)
    alpha = m_pos - floor(m_pos)
    return m0, m1, alpha
end

function (itp::MonthlyBoundaryInterpolator)(lon::Real, lat::Real, z::Real)
    m0, m1, alpha = _monthly_blend_weights(0.0, itp.t0_month)
    v0 = Float64(itp.monthly[m0](lon, lat, z))
    alpha == 0.0 && return v0
    v1 = Float64(itp.monthly[m1](lon, lat, z))
    return (1.0 - alpha) * v0 + alpha * v1
end

function (itp::MonthlyBoundaryInterpolator)(lon::Real, lat::Real, z::Real, t::Real)
    m0, m1, alpha = _monthly_blend_weights(t, itp.t0_month)
    v0 = Float64(itp.monthly[m0](lon, lat, z))
    alpha == 0.0 && return v0
    v1 = Float64(itp.monthly[m1](lon, lat, z))
    return (1.0 - alpha) * v0 + alpha * v1
end

struct MonthlyBoundaryEntry
    field::Field
    source::MonthlyBoundaryInterpolator
    cache::Dict{Int, Array{Float32, 3}}
    obc_slices::Vector{Tuple{Symbol, Any}}
end

mutable struct MonthlyBoundaryUpdater
    grid::Any
    projection::Any
    entries::Vector{MonthlyBoundaryEntry}
    last_update_time::Float64
end

const _MODEL_BOUNDARY_UPDATERS = WeakKeyDict{Any, MonthlyBoundaryUpdater}()

function _materialize_monthly_host_array(
    field::Field,
    itp_fn::Function,
    grid,
    projection
)::Array{Float32, 3}
    geographic_query = projection !== nothing && is_planar(projection)
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    cpu_grid = architecture(base_g) isa CPU ? base_g : on_architecture(CPU(), base_g)
    LX, LY, LZ = Oceananigans.Fields.location(field)
    host_f = Field{LX, LY, LZ}(cpu_grid)
    set!(host_f, (x, y, z) -> begin
        lon, lat = geographic_query ? project_inverse(projection, x, y) : (x, y)
        Float64(itp_fn(lon, lat, z))
    end)
    return Array{Float32, 3}(interior(host_f))
end

function _update_obc_slices!(
    obc_slices::Vector{Tuple{Symbol, Any}},
    blended::AbstractArray{<:Real, 3}
)
    for (edge, dev_slice) in obc_slices
        host_slice = if edge === :west
            Matrix{Float64}(@view blended[1, :, :])
        elseif edge === :east
            Matrix{Float64}(@view blended[end, :, :])
        elseif edge === :south
            Matrix{Float64}(@view blended[:, 1, :])
        elseif edge === :north
            Matrix{Float64}(@view blended[:, end, :])
        else
            continue
        end
        copyto!(dev_slice, host_slice)
    end
    return nothing
end

"""
    update_monthly_boundary_targets!(sim)

Update monthly climatological boundary sponge fields and open-boundary slices
for `sim.model.clock.time`.
"""
function update_monthly_boundary_targets!(sim)
    model = sim.model
    updater = get(_MODEL_BOUNDARY_UPDATERS, model, nothing)
    updater === nothing && return nothing
    t_now = Float64(model.clock.time)
    if isfinite(updater.last_update_time) && abs(t_now - updater.last_update_time) < 1.0
        return nothing
    end
    for entry in updater.entries
        m0, m1, alpha = _monthly_blend_weights(t_now, entry.source.t0_month)
        if !haskey(entry.cache, m0)
            entry.cache[m0] = _materialize_monthly_host_array(
                entry.field, entry.source.monthly[m0], updater.grid, updater.projection
            )
        end
        if alpha > 0.0 && !haskey(entry.cache, m1)
            entry.cache[m1] = _materialize_monthly_host_array(
                entry.field, entry.source.monthly[m1], updater.grid, updater.projection
            )
        end
        for k in collect(keys(entry.cache))
            (k != m0 && k != m1) && delete!(entry.cache, k)
        end
        a0 = entry.cache[m0]
        T_fld = eltype(entry.field)
        blended = if alpha == 0.0
            T_fld === Float32 ? a0 : Array{T_fld, 3}(a0)
        else
            a1 = entry.cache[m1]
            w0 = Float32(1.0 - alpha)
            w1 = Float32(alpha)
            T_fld.(w0 .* a0 .+ w1 .* a1)
        end
        set!(entry.field, blended)
        isempty(entry.obc_slices) || _update_obc_slices!(entry.obc_slices, blended)
    end
    updater.last_update_time = t_now
    return nothing
end

function _extract_obc_slice(field::Field, edge::Symbol, arch)
    arr = Array{Float64, 3}(interior(field))
    host_slice = if edge === :west
        Matrix{Float64}(@view arr[1, :, :])
    elseif edge === :east
        Matrix{Float64}(@view arr[end, :, :])
    elseif edge === :south
        Matrix{Float64}(@view arr[:, 1, :])
    elseif edge === :north
        Matrix{Float64}(@view arr[:, end, :])
    else
        error("Unsupported boundary edge :$(edge).")
    end
    return on_architecture(arch, host_slice)
end

function _apply_lateral_obcs!(
    bcs::Dict{Symbol, Any},
    var_sym::Symbol,
    target_field::Field,
    edges::Tuple{Vararg{Symbol}},
    inflow_tau::Float64,
    arch;
    is_velocity::Bool = false
)
    isempty(edges) && return Tuple{Symbol, Any}[]
    scheme = PerturbationAdvection(inflow_timescale = inflow_tau, outflow_timescale = Inf)
    existing = get(bcs, var_sym, FieldBoundaryConditions())
    bc_kwargs = Dict{Symbol, Any}()
    for side in (:top, :bottom, :immersed, :east, :west, :north, :south)
        hasproperty(existing, side) || continue
        val = getproperty(existing, side)
        val === nothing || (bc_kwargs[side] = val)
    end
    slices = Tuple{Symbol, Any}[]
    for edge in edges
        dev_slice = _extract_obc_slice(target_field, edge, arch)
        push!(slices, (edge, dev_slice))
        bc_kwargs[edge] = is_velocity ?
            NormalFlowBoundaryCondition(dev_slice; scheme = scheme) :
            ValueBoundaryCondition(dev_slice; scheme = scheme)
    end
    bcs[var_sym] = FieldBoundaryConditions(; bc_kwargs...)
    return slices
end
struct NegatedSurfaceStress{F <: Function} <: Function
    func::F
end
Adapt.adapt_structure(to, n::NegatedSurfaceStress) =
    NegatedSurfaceStress(Adapt.adapt(to, n.func))
Oceananigans.Architectures.on_architecture(
    to::Oceananigans.Architectures.AbstractArchitecture,
    n::NegatedSurfaceStress
) = NegatedSurfaceStress(Oceananigans.Architectures.on_architecture(to, n.func))
@inline (n::NegatedSurfaceStress)(x, y, t) = -n.func(x, y, t)
@inline (n::NegatedSurfaceStress)(x, y, z, t) = -n.func(x, y, z, t)

function _negate_surface_stress(x)
    if x isa Oceananigans.BoundaryConditions.BoundaryCondition
        return x
    elseif x isa Real
        return -Float64(x)
    elseif x isa AbstractArray
        return -x
    elseif x isa TimeSeriesSurfaceStress
        return TimeSeriesSurfaceStress(-Float64.(x.values), x.horizon, x.tstep)
    elseif x isa SpatiotemporalSurfaceStress
        return SpatiotemporalSurfaceStress(
            -x.values, x.x0, x.inv_dx, x.nx, x.y0, x.inv_dy, x.ny, x.horizon, x.tstep
        )
    elseif x isa Function
        return NegatedSurfaceStress(x)
    else
        error("Unsupported surface wind stress type: $(typeof(x)).")
    end
end

function _to_forcing_tuple(f::Oceananigans.Forcings.MultipleForcings)
    return f.forcings
end
_to_forcing_tuple(f::Tuple) = f
_to_forcing_tuple(f) = (f,)

function build_hydrodynamic_model(
    grid;
    Δt::Real = 120.0,
    surface_wind_stress_x = 0.0001,
    surface_wind_stress_y = 0.0,
    surface_wind_stress_frame::Symbol = :geographic,
    surface_heat_flux = 0.0,
    surface_salinity_flux = 0.0,
    freshwater_flux = nothing,
    tidal_forcing::Union{Nothing, NamedTuple} = nothing,
    sponge_forcing::Union{Nothing, NamedTuple} = nothing,
    ν::Real = 1e-2,
    κ::Real = 1e-2,
    horizontal_viscosity::Real = 100.0,
    horizontal_diffusivity::Real = 100.0,
    closure = nothing,
    closure_scheme = nothing,
    tracers::Tuple = (:T, :S),
    enable_o2::Bool = false,
    reference_density::Real = 1025.0,
    free_surface = nothing,
    momentum_advection = WENO(),
    tracer_advection = WENO(),
    boundary_conditions::NamedTuple = NamedTuple(),
    forcing::NamedTuple = NamedTuple(),
    open_boundary_conditions = nothing,
    lateral_boundary_relaxation::Bool = false,
    sponge_width::Float64 = 0.35,
    sponge_tau::Float64 = 3600.0,
    tidal_relaxation_timescale::Float64 = 3600.0,
    u_inflow::Float64 = -0.15,
    v_inflow::Float64 = 0.05,
    u_decay::Float64 = 200.0,
    v_decay::Float64 = 500.0,
    lon_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    lat_range::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    boundary_tracers::Union{Nothing, NamedTuple} = nothing,
    boundary_velocities::Union{Nothing, NamedTuple} = nothing,
    mask_bay_of_fundy::Bool = false,
    active_boundaries = (:east, :west),
    obc_type::Symbol = :flather_chapman,
    tidal_placement::Symbol = :boundary,
    cd_drag::Real = 2.5e-3,
    coriolis = nothing,
    coriolis_latitude::Union{Nothing, Real} = nothing,
    projection = nothing,
    penetrative_shortwave::Bool = false,
    enable_sea_ice::Bool = false,
    sst_damping_coefficient::Real = 0.0,
    sss_restoring_timescale::Real = 0.0,
)
    active_tracers = (enable_o2 && !(:O2 in tracers)) ? (tracers..., :O2) : tracers

    # Lateral relaxation sponge (Price & Aumont 2011).
    sponge_active = lateral_boundary_relaxation || !isnothing(open_boundary_conditions)
    if sponge_active && (isnothing(lon_range) || isnothing(lat_range))
        error(
            "Lateral boundary relaxation requested but no study-domain bounds were " *
            "supplied. Pass the ranges from the TOML `[domain]` section as lon_range " *
            "and lat_range to build_hydrodynamic_model."
        )
    end

    arch = architecture(grid)
    eff_heat_flux = on_architecture(arch, surface_heat_flux)
    sea_ice_state = enable_sea_ice ? _init_sea_ice_state(grid; rho0 = reference_density) : nothing
    h_ice_arr = isnothing(sea_ice_state) ? nothing : sea_ice_state.h_ice

    # When penetrative shortwave radiation is enabled on a bulk heat flux, strip shortwave
    # from the surface BC so it is deposited strictly through the interior Jerlov forcing.
    use_pen_sw = penetrative_shortwave &&
                 (eff_heat_flux isa Union{SpatiotemporalBulkHeatFlux, TimeSeriesBulkHeatFlux, HaneyRelaxedHeatFlux})
    surf_heat_flux = use_pen_sw ? without_shortwave(eff_heat_flux) : eff_heat_flux

    # Conversion factor from W/m^2 to kinematic heat flux (m*K/s): Q / (rho0 * cp)
    rho0_cp = Float64(reference_density) * 3991.0

    # Surface heat flux boundary condition (Oceananigans top BCs omit z).
    T_flux_bc = if surf_heat_flux isa BoundaryCondition
        surf_heat_flux
    elseif surf_heat_flux isa Function && applicable(surf_heat_flux, 0.0, 0.0, 0.0, 0.0)
        FluxBoundaryCondition(
            KinematicSurfaceHeatFlux(surf_heat_flux, rho0_cp),
            field_dependencies = :T
        )
    elseif surf_heat_flux isa Function && applicable(surf_heat_flux, 0.0, 0.0, 0.0, 0.0, 0.0)
        FluxBoundaryCondition(
            (x, y, t, T) -> -surf_heat_flux(x, y, 0.0, t, T) / rho0_cp,
            field_dependencies = :T,
        )
    elseif surf_heat_flux isa Function
        FluxBoundaryCondition(KinematicSurfaceHeatFlux(surf_heat_flux, rho0_cp))
    elseif surf_heat_flux isa AbstractMatrix
        FluxBoundaryCondition(-surf_heat_flux ./ rho0_cp)
    else
        FluxBoundaryCondition(-Float64(surf_heat_flux) / rho0_cp)
    end

    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    cpu_base_g = architecture(base_g) isa GPU ? on_architecture(CPU(), base_g) : base_g
    (lon_min_grid, lon_max_grid), (lat_min_grid, lat_max_grid) =
        if cpu_base_g isa Oceananigans.Grids.RectilinearGrid
            (Float64(cpu_base_g.xᶠᵃᵃ[1]), Float64(cpu_base_g.xᶠᵃᵃ[cpu_base_g.Nx + 1])),
            (Float64(cpu_base_g.yᵃᶠᵃ[1]), Float64(cpu_base_g.yᵃᶠᵃ[cpu_base_g.Ny + 1]))
        else
            grid_geographic_bounds(cpu_base_g; projection = projection)
        end

    # Geographic center coordinates for local vector rotation
    lon_c, lat_c = if !isnothing(lon_range) && !isnothing(lat_range)
        (0.5 * (Float64(lon_range[1]) + Float64(lon_range[2])),
         0.5 * (Float64(lat_range[1]) + Float64(lat_range[2])))
    elseif projection !== nothing && is_planar(projection)
        x_mid = 0.5 * (lon_min_grid + lon_max_grid)
        y_mid = 0.5 * (lat_min_grid + lat_max_grid)
        Float64.(project_inverse(projection, x_mid, y_mid))
    else
        (isnothing(lon_range) ? 0.0 : 0.5 * (Float64(lon_range[1]) + Float64(lon_range[2])),
         isnothing(lat_range) ? 0.0 : 0.5 * (Float64(lat_range[1]) + Float64(lat_range[2])))
    end

    surface_wind_stress_frame in (:geographic, :model_grid) || error(
        "surface_wind_stress_frame must be :geographic or :model_grid.")
    # Scalar inputs from older callers are geographic by default. The ingestion pipeline
    # labels persisted time-series stresses :model_grid because it rotated them at every
    # source-grid point before writing the Lakehouse sidecar.
    eff_wind_x, eff_wind_y = if surface_wind_stress_frame === :geographic &&
                                projection !== nothing && is_planar(projection) &&
                                surface_wind_stress_x isa Real && surface_wind_stress_y isa Real
        rotate_vector_to_grid(
            projection, Float64(surface_wind_stress_x), Float64(surface_wind_stress_y), lon_c, lat_c
        )
    else
        (surface_wind_stress_x, surface_wind_stress_y)
    end

    # Oceananigans top FluxBoundaryCondition uses an upward-positive flux convention, so
    # downward atmospheric stress inputs are negated before wrapping in FluxBoundaryCondition.
    neg_wind_x = _negate_surface_stress(eff_wind_x)
    neg_wind_y = _negate_surface_stress(eff_wind_y)

    eff_wind_x = on_architecture(arch, neg_wind_x)
    eff_wind_y = on_architecture(arch, neg_wind_y)

    u_bc = if eff_wind_x isa BoundaryCondition
        eff_wind_x
    elseif !isnothing(h_ice_arr)
        FluxBoundaryCondition(
            IceAttenuatedStress(eff_wind_x, h_ice_arr, 0.5, 0.8);
            discrete_form = true
        )
    else
        FluxBoundaryCondition(eff_wind_x)
    end
    v_bc = if eff_wind_y isa BoundaryCondition
        eff_wind_y
    elseif !isnothing(h_ice_arr)
        FluxBoundaryCondition(
            IceAttenuatedStress(eff_wind_y, h_ice_arr, 0.5, 0.8);
            discrete_form = true
        )
    else
        FluxBoundaryCondition(eff_wind_y)
    end
    T_bc = T_flux_bc

    # Bottom drag: quadratic seabed friction via Oceananigans `BulkDrag` on both flat bottom
    # and immersed seabed faces (shelf and bank topography resides on `immersed`).
    bcs = if cd_drag > 0.0
        bottom_drag_bc = BulkDrag(coefficient = Float64(cd_drag))
        if grid isa ImmersedBoundaryGrid
            imm_drag_bc = ImmersedBoundaryCondition(bottom = bottom_drag_bc)
            Dict{Symbol, Any}(
                :u => FieldBoundaryConditions(; top = u_bc, bottom = bottom_drag_bc,
                                              immersed = imm_drag_bc),
                :v => FieldBoundaryConditions(; top = v_bc, bottom = bottom_drag_bc,
                                              immersed = imm_drag_bc)
            )
        else
            Dict{Symbol, Any}(
                :u => FieldBoundaryConditions(; top = u_bc, bottom = bottom_drag_bc),
                :v => FieldBoundaryConditions(; top = v_bc, bottom = bottom_drag_bc)
            )
        end
    else
        Dict{Symbol, Any}(
            :u => FieldBoundaryConditions(; top = u_bc),
            :v => FieldBoundaryConditions(; top = v_bc)
        )
    end
    :T in active_tracers && (bcs[:T] = FieldBoundaryConditions(; top = T_bc))
    if :S in active_tracers
        if !isnothing(freshwater_flux)
            eff_fw = on_architecture(arch, freshwater_flux)
            bcs[:S] = FieldBoundaryConditions(;
                top = FluxBoundaryCondition(VirtualSaltFlux(eff_fw), field_dependencies = :S)
            )
        elseif !(surface_salinity_flux isa Real && surface_salinity_flux == 0.0)
            eff_sal_flux = on_architecture(arch, surface_salinity_flux)
            s_bc = if eff_sal_flux isa BoundaryCondition
                eff_sal_flux
            elseif eff_sal_flux isa Real
                FluxBoundaryCondition(-Float64(eff_sal_flux))
            elseif eff_sal_flux isa AbstractArray
                FluxBoundaryCondition(-eff_sal_flux)
            else
                FluxBoundaryCondition(NegatedSurfaceStress(eff_sal_flux))
            end
            bcs[:S] = FieldBoundaryConditions(; top = s_bc)
        end
    end
    monthly_entries = MonthlyBoundaryEntry[]
    # `obc_type` is a configuration label, not a switch between distinct schemes:
    # `_apply_lateral_obcs!` always installs Oceananigans' `PerturbationAdvection`
    # relaxation, and `:clamped` simply installs no lateral boundary condition. The
    # labels `:flather_chapman` and `:radiation` are retained because the TOML files
    # use them; they do not select Flather-Chapman or radiation physics.
    obc_type in (:flather_chapman, :radiation, :perturbation_advection, :clamped) || error(
        "Unknown obc_type $(repr(obc_type)). Valid values are :flather_chapman, " *
        ":radiation, :perturbation_advection, or :clamped (no lateral OBC)."
    )
    use_open_bcs = sponge_active && obc_type !== :clamped

    eff_sponge_width = if base_g isa Oceananigans.Grids.RectilinearGrid
        sponge_width < 10.0 ? Float64(sponge_width * 111_000.0) : Float64(sponge_width)
    else
        Float64(sponge_width)
    end

    # The tidal velocity, as a callable the sponge can relax toward.
    u_tide_val = isnothing(tidal_forcing) ? nothing : tidal_forcing.u
    v_tide_val = isnothing(tidal_forcing) ? nothing : tidal_forcing.v

    # Relaxation rate and footprint for the tidal term. See the note where it is applied: the
    # tidal field is a velocity and must be relaxed toward, not forced as an acceleration.
    tidal_relax_rate = 1.0 / Float64(tidal_relaxation_timescale)
    # The tide is applied across the domain. When mask_bay_of_fundy is active, the hypertidal
    # shallows in the Bay of Fundy are masked to zero relaxation weight to prevent forcing
    # unphysical velocity shears near the immersed land boundary.
    tidal_mask = _build_tidal_mask(base_g, arch, mask_bay_of_fundy, projection)

    # Sponge relaxation, expressed as an Oceananigans `Relaxation`.
    #
    # `Relaxation(; rate, mask, target)` contributes
    #     rate * mask(X) * (target(X) - field)
    # which, with `rate = 1/tau_relax` and `mask = gamma`, is exactly the sponge tendency
    # `-gamma * (psi - ref) / tau_relax`.
    #
    # What a `Relaxation` target may be, on the GPU, is the whole of the difficulty, and it
    # is worth stating plainly because the two obvious answers are each wrong in one
    # direction:
    #
    #   * A target that is a `Field` lowers. The materializer turns it into the field's
    #     device array and the tendency kernel indexes it. The field must have the same
    #     data layout -- size AND offsets -- as the field being relaxed, which is what
    #     `XFaceField(grid)` and `CenterField(grid)` give for `u` and `v` and for the
    #     tracers respectively.
    #
    #   * A target that is a CALLABLE lowers only if the callable is `isbits`. A closure
    #     over the tidal coefficients is, because they are a small NamedTuple of numbers
    #     and can be passed by value. A closure over an interpolation object is not, and
    #     CUDA rejects it with "passing non-bitstype argument". A spatially varying
    #     boundary velocity is not `isbits` however it is built, so it has to arrive as
    #     a field.
    #
    # Note also that a failure to lower is reported from an UNRELATED kernel -- the
    # free-surface one is a common culprit, because the model is a single object and the
    # CUDA compiler fails on whichever kernel it reaches first. An error in
    # `gpu_compute_hydrostatic_free_surface_Gu!` therefore says nothing about the free
    # surface; it says that something in the model does not lower.
    #
    # The tidal body forcing is kept as a separate additive term via `MultipleForcings`, so the
    # total is numerically identical to the previous construction:
    #     tide(x, y, z, t) + rate * gamma * (ref - u)
    if sponge_active
        # Rotate prescribed inflow velocity vector into grid axes if planar projection
        eff_u_inflow, eff_v_inflow = if projection !== nothing && is_planar(projection)
            rotate_vector_to_grid(projection, u_inflow, v_inflow, lon_c, lat_c)
        else
            (u_inflow, v_inflow)
        end
        (u_ref, v_ref) = reference_inflow_profiles(eff_u_inflow, eff_v_inflow, u_decay, v_decay)

        relax_rate = 1.0 / Float64(sponge_tau)
        # Quadratic sponge weight, zero in the interior and 1 on the designated open boundaries.
        act_b_syms = Tuple(Symbol(lowercase(string(b))) for b in active_boundaries)
        act_e = :east in act_b_syms
        act_w = :west in act_b_syms
        act_n = :north in act_b_syms
        act_s = :south in act_b_syms

        sponge_mask = CartesianSpongeMask(
            lon_min_grid, lon_max_grid, lat_min_grid, lat_max_grid, eff_sponge_width,
            act_e, act_w, act_n, act_s
        )
        u_src = if !isnothing(boundary_velocities) && haskey(boundary_velocities, :u)
            boundary_velocities.u
        else
            u_ref
        end
        v_src = if !isnothing(boundary_velocities) && haskey(boundary_velocities, :v)
            boundary_velocities.v
        else
            v_ref
        end
        u_target = _materialise_boundary_velocity(grid, u_src, :x; projection = projection)
        v_target = _materialise_boundary_velocity(grid, v_src, :y; projection = projection)

        if use_open_bcs
            x_edges = Tuple(e for e in (:east, :west) if e in act_b_syms)
            y_edges = Tuple(e for e in (:north, :south) if e in act_b_syms)
            vel_obc_tau = isnothing(tidal_forcing) ?
                Float64(sponge_tau) : max(Float64(sponge_tau), 10800.0)
            u_obc_slices = _apply_lateral_obcs!(
                bcs, :u, u_target, x_edges, vel_obc_tau, arch; is_velocity = true
            )
            v_obc_slices = _apply_lateral_obcs!(
                bcs, :v, v_target, y_edges, vel_obc_tau, arch; is_velocity = true
            )
        else
            u_obc_slices = Tuple{Symbol, Any}[]
            v_obc_slices = Tuple{Symbol, Any}[]
        end

        if u_src isa MonthlyBoundaryInterpolator
            push!(monthly_entries, MonthlyBoundaryEntry(
                u_target, u_src, Dict{Int, Array{Float32, 3}}(), u_obc_slices
            ))
        end
        if v_src isa MonthlyBoundaryInterpolator
            push!(monthly_entries, MonthlyBoundaryEntry(
                v_target, v_src, Dict{Int, Array{Float32, 3}}(), v_obc_slices
            ))
        end

        # Disentangle the upstream inflow momentum forcing from the lateral radiation sponge.
        inflow_sponge_mask = CartesianSpongeMask(
            lon_min_grid, lon_max_grid, lat_min_grid, lat_max_grid, eff_sponge_width,
            act_e, act_w, act_n, act_s
        )

        u_forcing = Relaxation(rate = relax_rate, mask = inflow_sponge_mask, target = u_target)
        v_forcing = Relaxation(rate = relax_rate, mask = inflow_sponge_mask, target = v_target)

        # Tidal forcing is a relaxation toward prescribed tidal velocity.
        #
        # In a hydrostatic free-surface primitive equation model, vertical velocity is
        # diagnosed diagnostically from horizontal volume flux divergence:
        #     w(x, y, z, t) = -∫_{-H}^z ∇_h · u_h dz
        # Relaxing horizontal velocities across the entire interior domain (:interior)
        # toward depth-uniform barotropic tidal velocities over steep topography (∇H >> 0)
        # generates huge artificial volume flux divergences, forcing w to reach 4-10 m/s
        # at the continental shelf break, tripping the CFL limiter and collapsing Δt.
        #
        # Under :boundary (the physical default), tidal relaxation is restricted to the
        # open-boundary sponge zone (tidal_eff_mask = sponge_mask) so barotropic tidal
        # waves enter and propagate hydrostatically according to the shallow-water equations.
        tidal_eff_mask = if tidal_placement === :boundary
            mask_bay_of_fundy ? MinMask(sponge_mask, tidal_mask) : sponge_mask
        elseif tidal_placement === :interior
            tidal_mask
        else
            # :both or fallback
            MaxMask(sponge_mask, tidal_mask)
        end

        sponge_relax_rate = 1.0 / Float64(sponge_tau)
        _add_tide_forcing(base_f, tide_val, dep_sym) = MultipleForcings(
            base_f,
            ContinuousForcing(
                (x, y, z, t, vel_val, p) -> begin
                    m = p.mask(x, y, z)
                    m == 0.0 && return 0.0
                    s = p.sponge(x, y, z)
                    damping_rem = max(0.0, p.rate * m - p.sponge_rate * s)
                    return p.rate * m * Float64(p.tide(x, y, z, t)) - damping_rem * vel_val
                end;
                field_dependencies = dep_sym,
                parameters = (
                    rate = tidal_relax_rate,
                    sponge_rate = sponge_relax_rate,
                    mask = tidal_eff_mask,
                    sponge = sponge_mask,
                    tide = tide_val
                )
            )
        )
        !isnothing(u_tide_val) && (u_forcing = _add_tide_forcing(u_forcing, u_tide_val, :u))
        !isnothing(v_tide_val) && (v_forcing = _add_tide_forcing(v_forcing, v_tide_val, :v))

        composed_forcing = (; u = u_forcing, v = v_forcing)
    else
        # No open-boundary velocity sponge. If tidal forcing is present, apply boundary mask
        # when requested (`:boundary`) and domain bounds exist; pass bitstype `u_tide_val`
        # directly so `Adapt.adapt_structure` preserves GPU lowering.
        act_b_syms = Tuple(Symbol(lowercase(string(b))) for b in active_boundaries)
        standalone_tidal_mask = if tidal_placement === :boundary &&
                                   !isnothing(lon_range) && !isnothing(lat_range)
            CartesianSpongeMask(
                lon_min_grid, lon_max_grid, lat_min_grid, lat_max_grid, eff_sponge_width,
                :east in act_b_syms, :west in act_b_syms,
                :north in act_b_syms, :south in act_b_syms
            )
        else
            tidal_mask
        end
        composed_forcing = NamedTuple()
        if !isnothing(u_tide_val)
            composed_forcing = merge(composed_forcing,
                (; u = Relaxation(rate = tidal_relax_rate, mask = standalone_tidal_mask,
                                  target = u_tide_val)))
        end
        if !isnothing(v_tide_val)
            composed_forcing = merge(composed_forcing,
                (; v = Relaxation(rate = tidal_relax_rate, mask = standalone_tidal_mask,
                                  target = v_tide_val)))
        end
    end

    # Tracer sponge -- INCOMPLETE, and deliberately so documented here rather than left for
    # the reader to discover from a result.
    #
    # What it does: relaxes T and S inside the sponge band toward an observed climatology.
    #
    # What it does NOT do, which is the important part:
    #
    #   1. It does not constrain momentum by itself. The u/v sponge relaxes toward the
    #      observed boundary velocity when one is supplied (`boundary_velocities`, which
    #      GLORYS can supply) and otherwise toward the analytic `u_inflow`/`v_inflow`
    #      constants, because WOA23 carries no currents. A source that carries currents
    #      closes this; a source that does not leaves the open edge's speed resting on
    #      two hand-entered numbers, which is half an open boundary, not a whole one.
    #   2. It is time-independent. A climatology is one repeating state, so the boundary has
    #      no tidal, synoptic or seasonal cycle of its own. Eddies and storms arriving from
    #      outside are not represented.
    #   3. It covers T and S only. A model carrying oxygen (`enable_o2`) relaxes the other
    #      tracers not at all.
    #   4. The boundary targets are materialised onto `CenterField(grid)` objects, which is
    #      what makes them usable as a `Relaxation` target on the GPU. A target that is a
    #      closure over an interpolation object is not `isbits` and CUDA rejects it; a
    #      target that is a field is adapted to the device array and indexed by the
    #      tendency kernel, and it must have the same data layout as the field being
    #      relaxed. The momentum sponge does the same thing on the velocity's own faces.
    #
    # Closing any of these needs a source that supplies the missing quantity -- a reanalysis
    # with currents (GLORYS) for (1), a dated series rather than a climatology for (2). It
    # does not need more code here; the code is not the missing part.
    target_T_field = nothing
    target_S_field = nothing
    if !isnothing(boundary_tracers) && sponge_active
        planar_proj = projection !== nothing && is_planar(projection)
        tr_edges = Tuple(e for e in (:east, :west, :north, :south) if e in act_b_syms)
        for (nm, itp) in pairs(boundary_tracers)
            target_field = CenterField(grid, Float32)
            _set_field_via_host_f32!(target_field, (x, y, z) -> begin
                lon, lat = planar_proj ? project_inverse(projection, x, y) : (x, y)
                Float32(itp(lon, lat, z))
            end, grid)
            nm === :T && (target_T_field = target_field)
            nm === :S && (target_S_field = target_field)
            tr_slices = if use_open_bcs && nm in active_tracers
                _apply_lateral_obcs!(
                    bcs, nm, target_field, tr_edges, Float64(sponge_tau), arch;
                    is_velocity = false
                )
            else
                Tuple{Symbol, Any}[]
            end
            if itp isa MonthlyBoundaryInterpolator
                push!(monthly_entries, MonthlyBoundaryEntry(
                    target_field, itp, Dict{Int, Array{Float32, 3}}(), tr_slices
                ))
            end
            composed_forcing = merge(
                composed_forcing,
                (nm => Relaxation(rate = relax_rate, mask = sponge_mask,
                                  target = target_field),)
            )
        end
    end

    # Upgrade surface :T flux to discrete FieldHaneySurfaceFlux when either spatially varying
    # SST restoring (toward monthly boundary target) or sea-ice thermal insulation is active.
    use_field_haney = :T in active_tracers &&
                      !(surf_heat_flux isa BoundaryCondition) &&
                      surf_heat_flux isa Function &&
                      applicable(surf_heat_flux, 0.0, 0.0, 0.0, 0.0) &&
                      ((Float64(sst_damping_coefficient) > 0.0 && !isnothing(target_T_field)) ||
                       !isnothing(h_ice_arr))
    if use_field_haney
        top_haney_bc = FluxBoundaryCondition(
            FieldHaneySurfaceFlux(
                surf_heat_flux,
                target_T_field,
                h_ice_arr,
                Float64(sst_damping_coefficient),
                rho0_cp,
                0.5
            );
            discrete_form = true
        )
        old_T = get(bcs, :T, nothing)
        if old_T isa FieldBoundaryConditions
            bcs[:T] = FieldBoundaryConditions(;
                west = old_T.west,
                east = old_T.east,
                south = old_T.south,
                north = old_T.north,
                bottom = old_T.bottom,
                top = top_haney_bc,
                immersed = old_T.immersed
            )
        else
            bcs[:T] = FieldBoundaryConditions(; top = top_haney_bc)
        end
    end

    # Install gentle surface salinity (SSS) restoring toward the monthly boundary target
    # field when requested (proxies missing river runoff / P-E to preserve shelf halocline).
    if :S in active_tracers && Float64(sss_restoring_timescale) > 0.0 && !isnothing(target_S_field)
        # A top flux enters the top cell as F/Δz_top, so restoring that cell over exactly
        # `sss_restoring_timescale` requires a piston velocity of Δz_top/τ. The previous
        # fixed 10 m/τ gave ~9 days for a 3 m surface cell instead of the requested 30.
        z_top = Float64(Oceananigans.Grids.znode(1, 1, cpu_base_g.Nz + 1, cpu_base_g,
                                                Center(), Center(), Face()))
        z_bot = Float64(Oceananigans.Grids.znode(1, 1, cpu_base_g.Nz, cpu_base_g,
                                                Center(), Center(), Face()))
        dz_top = z_top - z_bot
        dz_top > 0.0 || error(
            "SSS restoring was requested, but the surface cell thickness is $(dz_top) m. " *
            "A restoring flux normalised by a non-positive thickness is undefined."
        )
        v_piston = dz_top / Float64(sss_restoring_timescale)
        top_sss_bc = FluxBoundaryCondition(
            FieldSalinityRestoringFlux(target_S_field, v_piston);
            discrete_form = true
        )
        old_S = get(bcs, :S, nothing)
        if old_S isa FieldBoundaryConditions
            bcs[:S] = FieldBoundaryConditions(;
                west = old_S.west,
                east = old_S.east,
                south = old_S.south,
                north = old_S.north,
                bottom = old_S.bottom,
                top = top_sss_bc,
                immersed = old_S.immersed
            )
        else
            bcs[:S] = FieldBoundaryConditions(; top = top_sss_bc)
        end
    end

    # Attach 2-band Jerlov penetrative shortwave heating to :T forcing when enabled
    if use_pen_sw && :T in active_tracers
        sw_forcing = Forcing(
            PenetrativeShortwaveForcing(
                eff_heat_flux;
                h_ice = h_ice_arr,
                rho0_cp = rho0_cp
            );
            discrete_form = true
        )
        if haskey(composed_forcing, :T)
            composed_forcing = merge(
                composed_forcing,
                (T = MultipleForcings(_to_forcing_tuple(composed_forcing[:T])..., sw_forcing),)
            )
        else
            composed_forcing = merge(composed_forcing, (T = sw_forcing,))
        end
    end

    # Combine `forcing` and `composed_forcing` via `MultipleForcings` when a field key appears
    # in both (e.g., observation nudging plus lateral boundary sponge on `:T`).
    merged_forcing = if isempty(forcing)
        composed_forcing
    elseif isempty(composed_forcing)
        forcing
    else
        combined = Dict{Symbol, Any}()
        for (k, v) in pairs(composed_forcing)
            combined[k] = v
        end
        for (k, v) in pairs(forcing)
            if haskey(combined, k)
                combined[k] = MultipleForcings(_to_forcing_tuple(combined[k])...,
                                             _to_forcing_tuple(v)...)
            else
                combined[k] = v
            end
        end
        NamedTuple{Tuple(keys(combined))}(Tuple(combined[k] for k in keys(combined)))
    end

    eff_closure = closure !== nothing ? closure : closure_scheme
    active_closure = if eff_closure !== nothing && !(eff_closure isa Symbol)
        eff_closure
    else
        # `:nemotke` and `:tke` are legacy spellings for `:catke`. CATKE is a
        # one-equation TKE closure in the NEMO lineage, not NEMO's own TKE scheme.
        closure_sym = if eff_closure === nothing
            :convective_adjustment
        elseif eff_closure in (:catke, :nemotke, :tke)
            :catke
        elseif eff_closure in (:smagorinsky, :smagorinsky_lilly)
            :smagorinsky
        elseif eff_closure in (:amd, :anisotropic_minimum_dissipation)
            :amd
        elseif eff_closure === :convective_adjustment
            :convective_adjustment
        else
            error(
                "Unknown turbulence closure $(repr(eff_closure)). Valid values are " *
                ":catke (aliases :nemotke, :tke), :smagorinsky (alias " *
                ":smagorinsky_lilly), :amd (alias :anisotropic_minimum_dissipation), " *
                ":convective_adjustment, a closure object, or nothing."
            )
        end
        vertical_closure = closure_sym === :catke ?
            CATKEVerticalDiffusivity() :
            ConvectiveAdjustmentVerticalDiffusivity(
                VerticallyImplicitTimeDiscretization();
                convective_κz = 1.0,
                convective_νz = 1.0,
                background_κz = Float64(κ),
                background_νz = Float64(ν)
            )
        has_hdiff = Float64(horizontal_viscosity) > 0.0 ||
                    Float64(horizontal_diffusivity) > 0.0
        h_scalar = has_hdiff ? HorizontalScalarDiffusivity(
            ν = Float64(horizontal_viscosity),
            κ = Float64(horizontal_diffusivity)
        ) : nothing
        if closure_sym === :smagorinsky
            has_hdiff ? (vertical_closure, SmagorinskyLilly(), h_scalar) :
                (vertical_closure, SmagorinskyLilly())
        elseif closure_sym === :amd
            has_hdiff ? (vertical_closure, AnisotropicMinimumDissipation(), h_scalar) :
                (vertical_closure, AnisotropicMinimumDissipation())
        else
            (vertical_closure, h_scalar === nothing ? HorizontalScalarDiffusivity(
                ν = Float64(horizontal_viscosity),
                κ = Float64(horizontal_diffusivity)
            ) : h_scalar)
        end
    end

    user_bcs = NamedTuple{Tuple(keys(bcs))}(Tuple(bcs[k] for k in keys(bcs)))

    kwargs = Dict{Symbol, Any}(
        :closure => active_closure,
        :tracers => active_tracers,
        :buoyancy => SeawaterBuoyancy(equation_of_state = TEOS10EquationOfState(; reference_density = Float64(reference_density))),
        :boundary_conditions => merge(user_bcs, boundary_conditions),
        :forcing => merged_forcing
    )
    if coriolis !== nothing
        kwargs[:coriolis] = coriolis
    elseif base_g isa Oceananigans.Grids.LatitudeLongitudeGrid
        kwargs[:coriolis] = HydrostaticSphericalCoriolis()
    elseif base_g isa Oceananigans.Grids.RectilinearGrid
        x0 = 0.5 * (lon_min_grid + lon_max_grid)
        y0 = 0.5 * (lat_min_grid + lat_max_grid)
        c_lat = if !isnothing(coriolis_latitude)
            Float64(coriolis_latitude)
        elseif projection !== nothing && hasproperty(projection, :lat_center)
            Float64(projection.lat_center)
        elseif !isnothing(lat_range) || (projection !== nothing && is_planar(projection))
            lat_c
        else
            44.5
        end
        c_lon = if projection !== nothing && hasproperty(projection, :lon_center)
            Float64(projection.lon_center)
        elseif !isnothing(lon_range) || (projection !== nothing && is_planar(projection))
            lon_c
        else
            -63.0
        end
        rot_deg = if projection !== nothing
            Float64(grid_convergence_angle(projection, c_lon, c_lat))
        else
            0.0
        end
        kwargs[:coriolis] = ProjectedBetaPlane(
            latitude = c_lat, angle_deg = rot_deg, x0 = x0, y0 = y0
        )
    end
    isnothing(free_surface) || (kwargs[:free_surface] = free_surface)
    isnothing(momentum_advection) || (kwargs[:momentum_advection] = momentum_advection)
    isnothing(tracer_advection) || (kwargs[:tracer_advection] = tracer_advection)

    model = HydrostaticFreeSurfaceModel(grid; kwargs...)
    if !isempty(monthly_entries)
        _MODEL_BOUNDARY_UPDATERS[model] = MonthlyBoundaryUpdater(
            grid, projection, monthly_entries, 0.0
        )
    end
    if !isnothing(sea_ice_state)
        _MODEL_SEA_ICE[model] = sea_ice_state
    end
    reclaim_gpu_memory!()
    return model
end



"""
    woa23_regridded_tracers(grid, temperature_file, salinity_file; oxygen_file=nothing)
        -> (T = (x, y, z) -> …, S = (x, y, z) -> …, O2 = (x, y, z) -> …)
Read a downloaded WOA23 (or WOA-series) climatology from NetCDF and return **callable
interpolants** of conservative temperature `T` (°C), practical salinity `S` (PSU) and,
optionally, dissolved oxygen `O2` (µmol kg⁻¹) on the model grid.

The returned callables take grid coordinates `(x, y, z)` in degrees East, degrees North
and metres (negative down) and can be handed straight to `set!(model, T = …, S = …)`, which
is how Oceananigans accepts a spatially varying initial condition.

# Why this exists
WOA dataset objects describe a point/column *location*; the supported injection path here
reads the WOA file directly. Since WOA23 is served from an open THREDDS/ERDDAP endpoint that
needs no credentials, reading the file directly and regridding it here keeps the keyless path
real rather than aspirational.

# Interpolation
Horizontal regridding is bilinear in `(lon, lat)` via `Interpolations.jl`; the vertical uses
the dataset's own standard depth levels with linear interpolation in depth, clamped to the
shallowest available level above and the deepest below. Clamping matters: WOA23's deepest
levels are far deeper than the model domain, so an unclamped query would extrapolate.

Values that WOA23 masks to its fill value (WOA uses `-1.0e30`) are replaced by `NaN` before
interpolation and then filled with the horizontally interpolated mean of the valid column, so
land or ice-covered cells do not poison neighbouring water cells with a huge negative bias.

# Inputs
- `grid`: Model grid (an `ImmersedBoundaryGrid` is unwrapped to its underlying grid).
- `temperature_file`, `salinity_file`: Paths to NetCDF files with `t_an` / `s_an`.
- `oxygen_file`: Optional path to a NetCDF file with `o_an`.

# Outputs
- NamedTuple of callables, omitting `O2` when `oxygen_file` is `nothing` or the model has no
  `O2` tracer.
"""
function woa23_regridded_tracers(
    grid,
    temperature_file::AbstractString,
    salinity_file::AbstractString;
    oxygen_file::Union{Nothing, AbstractString} = nothing,
    projection = nothing,
)
    base_g = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid

    T_vals, lon_src, lat_src, dep_src = read_woa_variable(temperature_file, "t_an")
    S_vals, _, _, _ = read_woa_variable(salinity_file, "s_an")

    size(T_vals) == size(S_vals) || error(
        "WOA23 temperature $(size(T_vals)) and salinity $(size(S_vals)) grids disagree; " *
        "the two files must come from the same subset request.")

    T_interp = build_woa_interpolator(T_vals, lon_src, lat_src, dep_src)
    S_interp = build_woa_interpolator(S_vals, lon_src, lat_src, dep_src)

    out = (T = _grid_tracer_query(T_interp, lon_src, lat_src, dep_src; projection = projection),
           S = _grid_tracer_query(S_interp, lon_src, lat_src, dep_src; projection = projection))

    if !isnothing(oxygen_file) && ispath(oxygen_file)
        O_vals, _, _, _ = read_woa_variable(oxygen_file, "o_an")
        if size(O_vals) == size(T_vals)
            O_interp = build_woa_interpolator(O_vals, lon_src, lat_src, dep_src)
            out = merge(out, (O2 = _grid_tracer_query(O_interp, lon_src, lat_src, dep_src; projection = projection),))
        else
            @warn "Skipping dissolved oxygen: WOA23 oxygen grid $(size(O_vals)) does not match " *
                  "the temperature/salinity grid $(size(T_vals))."
        end
    end

    return out
end

"""
    _grid_tracer_query(itp, lon, lat, depth; projection = nothing) -> (x, y, z) -> value

Interpolate one source field onto the model grid, given an interpolant `itp` over source axes
`lon`, `lat` (degrees East/North) and `depth` (positive down). When `projection` is a planar
map projection, `(x, y)` in grid metres are inverse-projected into `(lon, lat)` degrees.
"""
function _frac_axis_index(v::AbstractVector{Float64}, t::Float64)
    n = length(v)
    n <= 1 && return 1.0
    t <= v[1] && return 1.0
    t >= v[n] && return Float64(n)
    i = searchsortedlast(v, t)
    i >= n && return Float64(n)
    a, b = v[i], v[i + 1]
    return b == a ? Float64(i) : Float64(i) + (t - a) / (b - a)
end

function _grid_tracer_query(itp, lon, lat, depth; projection = nothing)
    lon_v = Float64.(lon)
    lat_v = Float64.(lat)
    dep_v = Float64.(depth)

    if projection !== nothing && is_planar(projection)
        return (x, y, z) -> begin
            lon_pt, lat_pt = project_inverse(projection, x, y)
            itp(
                _frac_axis_index(dep_v, -Float64(z)),
                _frac_axis_index(lat_v, Float64(lat_pt)),
                _frac_axis_index(lon_v, Float64(lon_pt))
            )
        end
    else
        return (x, y, z) -> itp(
            _frac_axis_index(dep_v, -Float64(z)),
            _frac_axis_index(lat_v, Float64(y)),
            _frac_axis_index(lon_v, Float64(x))
        )
    end
end

"""
    copernicus_regridded_tracers(grid, file; month = 1, projection = nothing) -> (T = …, S = …)

Read a Copernicus Marine subset and return **callable interpolants** of temperature `T` (°C)
and salinity `S` (PSU) on the model grid.
"""
function copernicus_regridded_tracers(
    grid,
    file::AbstractString;
    month::Int = 1,
    projection = nothing
)
    T_vals, lon, lat, dep = read_woa_variable(file, "thetao"; month = month)
    S_vals, _, _, _ = read_woa_variable(file, "so"; month = month)

    size(T_vals) == size(S_vals) || error(
        "Copernicus temperature $(size(T_vals)) and salinity $(size(S_vals)) grids disagree; " *
        "the two variables must come from the same file.")

    T_interp = build_woa_interpolator(T_vals, lon, lat, dep)
    S_interp = build_woa_interpolator(S_vals, lon, lat, dep)

    return (T = _grid_tracer_query(T_interp, lon, lat, dep; projection = projection),
            S = _grid_tracer_query(S_interp, lon, lat, dep; projection = projection))
end

"""
    _woa_axis_names(available::AbstractVector{String}; filepath, varname) -> NamedTuple

The coordinate axes of a WOA file by provider, probed against what the file declares. WOA23
spells them `lon`/`lat`/`depth`, GLORYS `longitude`/`latitude`/`depth`, and older NetCDF
`z`/`lev`. Aliases rather than a fixed spelling are what let one reader serve every source.
"""
function _woa_axis_names(available::AbstractVector{String};
                         filepath::AbstractString = "",
                         varname::AbstractString = "")
    pick(names) = begin
        hit = findfirst(n -> n in available, names)
        isnothing(hit) && error(
            "None of $(join(names, "/")) is present in $(basename(filepath)); it declares " *
            "$(join(sort!(collect(available)), ", ")).")
        names[hit]
    end
    return (lon = pick(("lon", "longitude", "x")),
            lat = pick(("lat", "latitude", "y")),
            depth = pick(("depth", "z", "lev", "depths")))
end

"""
    _woa_sorted_axes(lon_raw, lat_raw, dep_raw) -> (lon, lat, depth, ip, jp, kp)

Longitudes wrapped into `[-180, 180)`, depths normalised to positive-down, and the sort
permutations that put each of the three axes in ascending order.

The depth convention is decided from the data rather than the filename: WOA23 ships both
(the 1-degree files are negative-down, the 0.25-degree files positive-down), so negating
unconditionally turns one kind upside down and the boundary sampler then maps every query
depth to the wrong level  -  a flattened profile that looks well-formed.
"""
function _woa_sorted_axes(lon_raw::AbstractVector{<:Real},
                          lat_raw::AbstractVector{<:Real},
                          dep_raw::AbstractVector{<:Real})
    lon_wrapped = [mod(Float64(v) + 180.0, 360.0) - 180.0 for v in lon_raw]
    dep_down = (minimum(Float64.(dep_raw)) >= -0.5 * maximum(abs, Float64.(dep_raw))) ?
               Float64.(dep_raw) : -Float64.(dep_raw)
    ip = sortperm(lon_wrapped)
    jp = sortperm(Float64.(lat_raw))
    kp = sortperm(dep_down)
    return (lon_wrapped[ip], Float64.(lat_raw)[jp], dep_down[kp], ip, jp, kp)
end

"""
    read_woa_variable(filepath, varname; month = 1) -> (values, lon, lat, depth)

Read one WOA23 variable and its coordinate axes, in either NetCDF or Zarr form.

Returns `values` as a `(depth, lat, lon)` array with all three axes ascending, and WOA's
missingness mapped to `NaN`.

Both formats are accepted because a fetched product is written in whichever form the run that
fetched it chose: the central store holds `woa23_*.zarr`, while a per-run download under a
run's own `inputs/` is a NetCDF file. The one reader serves both, so a run never fails because
a product happens to be on disk in the other format  -  the failure that a fresh installation
hit, with the data present and unreadable.
"""
function read_woa_variable(filepath::AbstractString, varname::AbstractString; month::Int = 1)
    is_zarr_store(filepath) && return _read_woa_variable_zarr(filepath, varname; month = month)
    NCDatasets.NCDataset(filepath, "r") do ds
        haskey(ds, varname) || error(
            "WOA file $(filepath) has no variable '$(varname)'.")

        # Coordinate variable names differ by provider: WOA23 uses lon/lat/depth, GLORYS uses
        # longitude/latitude/depth, and older netCDF uses z/lev. Probing a small alias list is
        # what lets one reader serve every source, which is the point of routing all boundary
        # hydrography through a single entry point.
        pick(names) = begin
            hit = findfirst(n -> haskey(ds, n), names)
            isnothing(hit) && error(
                "None of $(join(names, "/")) is present in $(basename(filepath)); it has " *
                "coordinate variables: $(join(sort(collect(filter(n -> !(n in ("time", "crs", "climatology_bounds")), keys(ds)))), ", ")).")
            names[hit]
        end
        lon_name = pick(("lon", "longitude", "x"))
        lat_name = pick(("lat", "latitude", "y"))
        dep_name = pick(("depth", "z", "lev", "depths"))

        lon_raw = collect(Float64, ds[lon_name][:])
        lat_raw = collect(Float64, ds[lat_name][:])
        dep_raw = collect(Float64, ds[dep_name][:])
        lon_wrapped = [mod(v + 180.0, 360.0) - 180.0 for v in lon_raw]

        # Normalise the depth axis to POSITIVE-down, whatever the file used. WOA23 ships both
        # conventions: the 1-degree files are negative-down (-300..0) and the 0.25-degree files
        # are positive-down (0..5500). Negating unconditionally, as this reader used to, turned
        # the second kind upside down and the returned axis no longer matched the documented
        # contract -- which made the boundary sampler map a query depth to the wrong level and
        # quietly flattened every profile. Deciding from the data rather than the filename means
        # a future re-release that flips the convention again cannot break it.
        dep_max = maximum(abs, dep_raw)
        dep_down = (minimum(dep_raw) >= -0.5 * dep_max) ? dep_raw : -dep_raw
        ip = sortperm(lon_wrapped)
        jp = sortperm(lat_raw)
        kp = sortperm(dep_down)

        lon = lon_wrapped[ip]
        lat = lat_raw[jp]
        depth = dep_down[kp]

        # Real WOA23 files carry a trailing singleton time axis, so the variable arrives as
        # (lon, lat, depth, time) rather than (lon, lat, depth). Accept either and drop a
        # length-1 trailing axis; anything else genuinely ambiguous is an error.
        # Dimension order is verified, not assumed. Permuting a (depth, lat, lon) file as if it
        # were (lon, lat, depth) still produces a correctly-sized array, so the shape check
        # below would pass while every value was scrambled -- which is precisely the class of
        # error that produces plausible-looking nonsense.
        raw = Array(ds[varname])
        dnames = String.(NCDatasets.dimnames(ds[varname]))
        want = (lon_name, lat_name, dep_name)
        if length(dnames) == 4
            time_dim = setdiff(dnames, want)
            length(time_dim) == 1 || error(
                "Variable '$(varname)' has dimensions $(join(dnames, ", ")); expected " *
                "$(join(want, ", ")) plus a single time axis.")
            taxis = findfirst(==(time_dim[1]), dnames)   # position of time, not its name
            ntime = size(raw, taxis)
            (ntime == 1 || 1 <= month <= ntime) || error(
                "Variable '$(varname)' has $(ntime) time steps; requested month=$(month) is out of range 1:$(ntime).")
            tsel = ntime == 1 ? 1 : month
            rem_dnames = [dnames[k] for k in 1:4 if k != taxis]
            raw3 = Array(selectdim(raw, taxis, tsel))
            perm = ntuple(k -> findfirst(==(want[k]), rem_dnames), 3)
            raw = permutedims(raw3, perm)
        elseif length(dnames) == 3
            sort(dnames) == sort(want) || error(
                "Variable '$(varname)' has dimensions $(join(dnames, ", ")); expected " *
                "$(join(want, ", ")) in any order.")
            # want is (lon, lat, depth); the array is in `dnames` order, so map each requested
            # axis onto the position it actually occupies.
            perm = ntuple(k -> findfirst(==(want[k]), dnames), 3)
            raw = permutedims(raw, perm)
        else
            error("Variable '$(varname)' has $(length(dnames)) dimensions; expected 3 " *
                  "($(join(want, ", "))) or 4 with a time axis.")
        end

        # From here `raw` is (lon, lat, depth). WOA masks land/ice either with a huge negative
        # fill value or, in the current release, with `Missing`; both must become NaN, since a
        # `Missing` left in place would poison every downstream interpolation.
        vals = permutedims(Float64.(coalesce.(raw, NaN)), (3, 2, 1))  # (lon,lat,depth)->(depth,lat,lon)
        vals = vals[kp, jp, ip]

        size(vals) == (length(depth), length(lat), length(lon)) || error(
            "Unexpected WOA variable '$(varname)' with size $(size(vals)); expected " *
            "(depth=$(length(depth)), lat=$(length(lat)), lon=$(length(lon))).")

        vals[vals .<= -1.0e29] .= NaN

        return (vals, lon, lat, depth)
    end
end

"""
    is_zarr_store(path::AbstractString) -> Bool

Whether `path` names a Zarr store: a directory whose metadata says so. The `.zarr` suffix is
the convention, not the test  -  a directory with `.zarray` in it is read as an array store.
"""
function is_zarr_store(path::AbstractString)
    isdir(path) || return false
    return isfile(joinpath(path, ".zarray")) || isfile(joinpath(path, ".zgroup"))
end

"""
    _read_woa_variable_zarr(filepath, varname; month = 1) -> (values, lon, lat, depth)

The Zarr form of `read_woa_variable`, for a store the `Tethys` assimilation wrote.

A Zarr array carries no dimension *names*, so the layout is resolved from the axes it declares:
each of the variable's dimensions is matched, by length, to the coordinate variable of the same
length. Matching by length is exact here because lon, lat and depth all differ in length, and it
means a file written in a different dimension order is still read correctly rather than
permuted as if it were the expected one  -  the same class of error the NetCDF branch guards
against with `dimnames`.
"""
function _read_woa_variable_zarr(filepath::AbstractString, varname::AbstractString; month::Int = 1)
    g = Zarr.zopen(filepath)
    # A `ZGroup` holds its arrays and its groups as dicts and defines `haskey` but not
    # `keys`, so the members are enumerated from those dicts. Variables and axes are both
    # arrays here (the WOA store has no subgroups), so one list serves for probing both.
    members = String[]
    for k in keys(g.arrays)
        push!(members, String(k))
    end
    for k in keys(g.groups)
        push!(members, String(k))
    end
    sort!(members)
    hasfield = s -> s in members

    # The variable the caller named, then the aliases this reader serves: a run asks for
    # `t_an`/`thetao`/`temperature` depending on which product it read. A caller-named
    # variable wins outright, because it knows which product it opened.
    probe = if varname in ("t_an", "thetao", "temperature")
        unique([varname, "t_an", "thetao", "temperature"])
    elseif varname in ("s_an", "so", "salinity")
        unique([varname, "s_an", "so", "salinity"])
    elseif varname in ("o_an", "o2", "oxygen")
        unique([varname, "o_an", "o2", "oxygen"])
    else
        [varname]
    end
    hit = findfirst(hasfield, probe)     # the position, not the name
    isnothing(hit) && error(
        "None of $(join(probe, "/")) is present in $(basename(filepath)); it holds " *
        "$(join(members, ", ")).")
    var = probe[hit]

    axes = _woa_axis_names(members; filepath = filepath, varname = varname)
    lon_raw = Array{Float64}(g[axes.lon])
    lat_raw = Array{Float64}(g[axes.lat])
    dep_raw = Array{Float64}(g[axes.depth])
    lon, lat, depth, ip, jp, kp = _woa_sorted_axes(lon_raw, lat_raw, dep_raw)

    z = g[var]
    raw = Array(z)
    nd = ndims(raw)
    nd in (3, 4) || error(
        "Variable $(var) in $(basename(filepath)) has $(nd) dimensions; expected 3 " *
        "(the length-$(length(lon)) longitude axis, the length-$(length(lat)) latitude axis and " *
        "the length-$(length(depth)) depth axis) or 4 with a time axis.")

    # Resolve each dimension to an axis using Zarr `_ARRAY_DIMENSIONS` when present,
    # falling back to axis-length matching (with standard order disambiguation if lon/lat
    # happen to share the same length).
    arr_dims = hasproperty(z, :attrs) ?
        get(z.attrs, "_ARRAY_DIMENSIONS", nothing) : nothing
    pos_of(n) = begin
        if arr_dims !== nothing
            names = n == :lon ? ("lon", "longitude", "x") :
                    n == :lat ? ("lat", "latitude", "y") :
                                ("depth", "z", "lev", "depths")
            idx = findfirst(d -> lowercase(string(d)) in names, arr_dims)
            idx !== nothing && return idx
        end
        want = n == :lon ? length(lon) : n == :lat ? length(lat) : length(depth)
        hits = findall(==(want), size(raw))
        if length(hits) == 1
            return hits[1]
        elseif length(hits) == 2 && length(lon) == length(lat) && (n == :lon || n == :lat)
            return n == :lon ? hits[1] : hits[2]
        end
        error(
            "Variable $(var) is $(size(raw)) and does not have an unambiguous axis of length " *
            "$(want) to match $(n). The axes it declares are $(size(raw)); the coordinate " *
            "variables are lon=$(length(lon)), lat=$(length(lat)), depth=$(length(depth))."
        )
    end
    ilon, ilat, idep = pos_of(:lon), pos_of(:lat), pos_of(:depth)
    other = setdiff(1:nd, (ilon, ilat, idep))
    length(other) <= 1 || error(
        "More than one axis of $(var) matches no coordinate variable: $(join(setdiff(1:nd,
        (ilon, ilat, idep)), ", ")).")
    tsel = 1
    if !isempty(other)
        # A time axis, or a singleton the writer left in place. A genuine 12-month axis is
        # selected by `month`; a singleton is dropped.
        ntime = size(raw, other[1])
        (ntime == 1 || 1 <= month <= ntime) || error(
            "Variable $(var) has $(ntime) time steps; requested month=$(month) is out of range 1:$(ntime).")
        tsel = ntime == 1 ? 1 : month
    end
    lld = if !isempty(other)
        # Bring the array to (time, lon, lat, depth), then index the time step. `A[tsel, :, :, :]`
        # rather than `first(A, tsel)`, which selects the first `tsel` *elements* and yields a
        # vector rather than a field.
        A = permutedims(raw, [other[1], ilon, ilat, idep])
        A[tsel, :, :, :]
    else
        permutedims(raw, [ilon, ilat, idep])                           # (lon, lat, depth)
    end
    lld = Float64.(coalesce.(lld, NaN))

    vals = permutedims(lld, (3, 2, 1))              # (lon, lat, depth) -> (depth, lat, lon)
    vals = vals[kp, jp, ip]
    size(vals) == (length(depth), length(lat), length(lon)) || error(
        "Unexpected variable $(var) with size $(size(vals)); expected " *
        "(depth=$(length(depth)), lat=$(length(lat)), lon=$(length(lon))).")
    vals[vals .<= -1.0e29] .= NaN
    return (vals, lon, lat, depth)
end

"""
    build_woa_interpolator(values, lon, lat, depth) -> (x, y, z) -> Float64

Wrap a `(depth, lat, lon)` array in a trilinear interpolator evaluable at model coordinates.

`values` must already have WOA fill values mapped to `NaN`. Masked cells are repaired first so
Replace masked cells (`NaN`, produced from WOA23's `Missing` land/seabed mask) so that
a query can never return `NaN` for a model cell sitting over land or below the seabed:

* below the deepest valid level in a column, the last valid value is **held**, not averaged;
* an isolated interior gap is filled by linear interpolation between its neighbours;
* a column with no valid depth at all takes the mean of the whole field, never zero.

Holding rather than averaging matters because on a shelf domain most of the grid is masked.
Averaging turned a column valid only in its top ~20 levels into one flat value all the way to
5500 m, and a fully-masked column into literal `0.0` -- that is 0 K and 0 PSU, which in a
TEOS-10 density is a large spurious freshening rather than a neutral filler.

The vertical axis is clamped to the dataset's depth range by the caller, so the interpolator is
only ever queried inside its bounds.
"""
function build_woa_interpolator(values::AbstractArray, lon, lat, depth)
    nz, ny, nx = size(values)

    # Mask repair, one column at a time, and deliberately NOT by averaging.
    #
    # WOA23 masks everything below the seabed and everything inland. On a shelf domain that is
    # most of the grid, so the old policy -- fill each column with its own mean, and fill
    # fully-masked columns with the mean of the whole field -- replaced the real water column
    # with a flat plateau. A shelf column valid only in its top ~20 levels came back
    # "measured" all the way to 5500 m at one averaged temperature, and a column with no valid
    # depths at all came back as literal 0.0, i.e. 0 K and 0 PSU.
    #
    # Neither is a neutral placeholder. A 0 PSU column feeding a TEOS-10 density is a large
    # spurious freshening, and a flat plateau destroys the stratification the grid exists to
    # resolve. So the fill carries the last valid value downward instead:
    #
    #   * below the deepest valid level, hold that value (nearest-valid, not an average);
    #   * a column with no valid depth at all takes the field mean, never zero;
    #   * an isolated interior gap is filled by linear interpolation between its neighbours.
    valid_all = filter(!isnan, values)
    isempty(valid_all) && error(
        "build_woa_interpolator: the field contains no valid values at all. It is empty or " *
        "entirely masked, and there is nothing to fill from.")
    field_mean = sum(valid_all) / length(valid_all)

    for j in 1:ny, i in 1:nx
        col = @view values[:, j, i]
        ok = findall(!isnan, col)
        if isempty(ok)
            col .= field_mean
            continue
        end
        first_ok, last_ok = first(ok), last(ok)
        # Above the shallowest observation: hold the shallowest valid value.
        for k in 1:(first_ok - 1)
            col[k] = col[first_ok]
        end
        # Below the seabed: hold the deepest observation.
        for k in (last_ok + 1):nz
            col[k] = col[last_ok]
        end
        # Interior gaps: linear between the surrounding valid levels.
        for k in (first_ok + 1):(last_ok - 1)
            isnan(col[k]) || continue
            lo = k - 1
            while lo >= first_ok && isnan(col[lo])
                lo -= 1
            end
            hi = k + 1
            while hi <= last_ok && isnan(col[hi])
                hi += 1
            end
            d_span = depth[hi] - depth[lo]
            frac = d_span != 0.0 ? (depth[k] - depth[lo]) / d_span : (k - lo) / (hi - lo)
            col[k] = col[lo] + (col[hi] - col[lo]) * frac
        end
    end

    # `values` is (depth, lat, lon) with each axis ascending, which is the order
    # `interpolate` expects for the returned array.
    return interpolate(values, (BSpline(Linear()), BSpline(Linear()), BSpline(Linear())))
end

"""
    _clamped_bracket(axis, x) -> (i0, i1, f)

Locate `x` on a strictly ascending `axis`, returning the two bracketing indices and the
fraction between them. Outside the axis the endpoints are held, so a query beyond the data
clamps to the edge rather than extrapolating or throwing. Clamping is the right choice at an
open boundary: the nearest value the dataset has is a far better answer than a linear
continuation off the end of it, and `searchsortedlast` on an out-of-range `x` would otherwise
index past the array.
"""
function _clamped_bracket(axis::AbstractVector{<:Real}, x::Real)
    n = length(axis)
    n == 1 && return (1, 1, 0.0)
    xf = Float64(x)
    xf <= axis[1] && return (1, 1, 0.0)
    xf >= axis[n] && return (n, n, 0.0)
    raw = searchsortedlast(axis, xf)
    i = ifelse(raw < 1, 1, ifelse(raw >= n, n - 1, raw))
    a, b = Float64(axis[i]), Float64(axis[i+1])
    return (i, i + 1, b == a ? 0.0 : (xf - a) / (b - a))
end

"""
    _trilinear(vals, ax, ay, az, x, y, z) -> Float64

Trilinear sample of `vals` (ordered depth, latitude, longitude) at physical coordinates.
Written out rather than delegating to `Interpolations` because that package indexes by array
position, not by physical coordinate, and mixing the two silently returns a plausible number
from the wrong place.
"""
function _trilinear(vals::AbstractArray{<:Real, 3}, ax, ay, az, x, y, z)
    i0, i1, fx = _clamped_bracket(ax, x)
    j0, j1, fy = _clamped_bracket(ay, y)
    k0, k1, fz = _clamped_bracket(az, z)
    c000 = @inbounds vals[k0, j0, i0]
    c100 = @inbounds vals[k0, j0, i1]
    c010 = @inbounds vals[k0, j1, i0]
    c110 = @inbounds vals[k0, j1, i1]
    c001 = @inbounds vals[k1, j0, i0]
    c101 = @inbounds vals[k1, j0, i1]
    c011 = @inbounds vals[k1, j1, i0]
    c111 = @inbounds vals[k1, j1, i1]
    c00 = c000 + fx * (c100 - c000)
    c10 = c010 + fx * (c110 - c010)
    c01 = c001 + fx * (c101 - c001)
    c11 = c011 + fx * (c111 - c011)
    c0 = c00 + fy * (c10 - c00)
    c1 = c01 + fy * (c11 - c01)
    return c0 + fz * (c1 - c0)
end

"""
    _check_boundary_field_is_real(path, vals, what)

Refuse a boundary field that is structurally incapable of being an ocean.

This exists because a boundary file once came out of the download path with 5 depth levels
and no horizontal variation whatsoever: T = 14.0 and S = 31.5 at every point of an 18 x 8.5
degree box. It parsed and interpolated without error, and would have relaxed the sponge band
toward a constant while every downstream number looked entirely reasonable. Nothing about the
*use* of that file reveals the problem, so it has to be caught at the point of loading.

Two independent checks, because either failure alone is enough to make the field useless and
they fail for different reasons:

* **Depth coverage.** A real WOA23 column has 102 standard levels to 5500 m. A handful of
  levels means the column was truncated, and since the sampler clamps, the model would then
  treat the deepest level's value as applying all the way to the seabed.
* **Horizontal variation.** Real temperature and salinity at a fixed depth differ from place
  to place. A field that is constant across the domain is a stub or a default, and a sponge
  built from it is not constraining anything.

The thresholds are deliberately loose. They are here to catch a broken file, not to
second-guess a legitimately uniform region.
"""
function _check_boundary_field_is_real(path::AbstractString, vals::AbstractArray, what::AbstractString)
    nz, ny, nx = size(vals)
    nz < 20 && error(
        "Boundary field $(what) in $(basename(path)) has only $(nz) depth level(s). A real " *
        "ocean climatology has tens of levels spanning to the seabed; this file is truncated. " *
        "Since the sampler clamps at the ends, a truncated column would have its deepest value " *
        "applied to the whole water column below it. Refusing rather than using it.")

    # Surface layer only: the whole-column spread would be dominated by the vertical
    # gradient and would not detect a horizontally constant field.
    surface = @view vals[1, :, :]
    finite_surf = filter(isfinite, vec(surface))
    isempty(finite_surf) && error(
        "Boundary field $(what) in $(basename(path)) contains no finite surface values.")
    spread = maximum(finite_surf) - minimum(finite_surf)
    spread < 1.0e-3 && error(
        "Boundary field $(what) in $(basename(path)) is identical at every valid point " *
        "of the domain surface (spread $(round(spread, digits=6))). A real climatology " *
        "varies horizontally, so this file is a stub or a default rather than data. " *
        "Refusing rather than relaxing the sponge toward a constant.")
    return nothing
end

"""
    _temperature_to_celsius_offset(units) -> Float64

Offset required to convert a NetCDF temperature `units` string to Celsius (°C):
0.0 for an in-situ or potential temperature scale already in Celsius (°C),
-273.15 for absolute temperature (Kelvin), and an error for anything else.

Oceananigans hydrostatic models with TEOS-10 equation of state store conservative
temperature in degrees Celsius (°C), matching WOA23 climatological hydrography (`t_an`).
Boundary hydrography sources in Celsius (such as GLORYS12V1 `thetao` and WOA23 `t_an`)
require no offset (0.0). Sources provided in Kelvin require subtracting 273.15.
"""
function _temperature_to_celsius_offset(units::AbstractString)
    u = lowercase(strip(units))
    isempty(u) && error("Boundary temperature has no `units` attribute.")
    (occursin("kelvin", u) || endswith(u, " k")) && return -273.15
    (occursin("celsius", u) || occursin(r"degree[s]?\s*_?\s*c\b", u)) && return 0.0
    error(
        "Boundary temperature has units \"$(units)\", which is neither Kelvin nor Celsius. " *
        "Refusing rather than guessing, because an unhandled unit would make the sponge " *
        "relax the open edges to an erroneous temperature."
    )
end


"""
    build_boundary_tracer_interpolators(T_path, S_path; T_name, S_name)

Build `(; T, S)` boundary targets from observed hydrography, for the lateral sponge.

Both file paths are explicit and both are required, because the sources disagree about how
they are packaged: WOA23 publishes temperature and salinity in separate files, GLORYS packs
both into one, and HYCOM puts them in one file under different names. Accepting a single
optional path and guessing the other is how this ended up with two different readers and a
truncated file nobody noticed. A caller now has to say where each field lives, and the grids
are checked to match before anything is returned.

Returns two callables, each `f(lon, lat, depth)` with **positive-down** depth. The WOA reader
negates its source axis, so this comes out positive-down; `build_hydrodynamic_model` negates
`z` before calling, so the sponge sees the model's negative-down coordinate.

This is what gives a keyless open edge real water in it. WOA23 is a monthly climatology
averaged over many years, so it describes an average boundary rather than a particular day;
it is a large improvement on unconstrained edges and a modest one on a dated reanalysis.

**It is an incomplete open boundary, not a complete one.** It constrains temperature and
salinity only. WOA23 carries no currents, so the inflow *velocity* still comes from the
configured `u_inflow`/`v_inflow` constants; and because a climatology is one repeating state,
the boundary has no tidal or synoptic cycle of its own. Any result that depends on how much
water crosses an open edge is still resting on those constants. A source with currents
(GLORYS) is what actually closes that, and it needs an account.
"""
function build_boundary_tracer_interpolators(T_path::AbstractString,
                                              S_path::AbstractString;
                                              T_name::AbstractString = "t_an",
                                              S_name::AbstractString = "s_an",
                                              month::Int = 1,
                                              months::Union{Nothing, Vector{Int}} = nothing)
    # `months` averages several monthly fields into one. This is what an "annual" boundary
    # means, and it matters: the model interior is initialised from the ANNUAL WOA23
    # climatology when `hydrography_month = 0`, so a boundary that quietly became JANUARY
    # (as this did, via `month == 0 ? 1 : month`) is a different physical state from the one
    # the interior starts in. Measured at the eastern open boundary the surface difference
    # was -7.9 K, with a band-wide mean of -1.8 K, injected as a persistent density front
    # across a 0.35-degree sponge: that is what drove max(|w|) to ~1.7 m/s. An annual mean of
    # the same product is consistent with the annual initial condition by construction.
    mlist = isnothing(months) ? [month] : months
    mean_over_months(path, name) = begin
        acc = nothing
        cnt = nothing
        lo = la = de = nothing
        for m in mlist
            V, lo_m, la_m, de_m = read_woa_variable(path, name; month = m)
            if acc === nothing
                (acc, cnt, lo, la, de) = (copy(V), Float64.(isfinite.(V)), lo_m, la_m, de_m)
            else
                (lo_m == lo && la_m == la && de_m == de) || error(
                    "Monthly fields for $(name) are on different grids; month $(m) does not " *
                    "match the others, so they cannot be averaged.")
                acc .+= ifelse.(isfinite.(V), V, 0.0)
                cnt .+= ifelse.(isfinite.(V), 1.0, 0.0)
            end
        end
        V = ifelse.(cnt .> 0, acc ./ max.(cnt, 1.0), NaN)
        (V, lo, la, de)
    end

    Tv, lon, lat, depth = mean_over_months(T_path, T_name)
    Sv, lon_s, lat_s, depth_s = mean_over_months(S_path, S_name)
    (lon_s == lon && lat_s == lat && depth_s == depth) || error(
        "Boundary temperature and salinity are on different grids: $(basename(T_path)) has " *
        "$(length(lon))x$(length(lat))x$(length(depth)) and $(basename(S_path)) has " *
        "$(length(lon_s))x$(length(lat_s))x$(length(depth_s)). They are combined by trilinear " *
        "sampling on one axis set, so they must agree.")

    _check_boundary_field_is_real(T_path, Tv, T_name)
    _check_boundary_field_is_real(S_path, Sv, S_name)

    t_offset = if isdir(T_path) && isfile(joinpath(T_path, ".zgroup"))
        ds_z = Tethys.load_dataset(T_path; backend = :zarr)
        key_z = haskey(ds_z.variables, T_name) ? T_name :
                first(filter(n -> haskey(ds_z.variables, n), ("t_an", "thetao", "temperature")))
        _temperature_to_celsius_offset(get(ds_z.variables[key_z].attrs, "units", "degree_Celsius"))
    else
        NCDatasets.NCDataset(T_path, "r") do ds
            haskey(ds, T_name) || error("$(basename(T_path)) has no variable $(T_name).")
            _temperature_to_celsius_offset(get(ds[T_name].attrib, "units", ""))
        end
    end

    # Land and sub-bottom mask repair.
    #
    # 1. Each wet water column is extrapolated vertically from its nearest valid depths
    #    (downward from the deepest valid water sample below the seabed and upward from the
    #    shallowest valid sample above) so deep shelf channels retain local shelf properties.
    # 2. Fully masked land columns (e.g. coarse-grid coastal cells that overlap fine-grid
    #    wet bathymetry) are filled per depth level by iterative 4-neighbor horizontal
    #    inpainting from adjacent wet coastal columns rather than the domain-wide mean
    #    (which is contaminated by warm offshore Gulf Stream / Slope Water).
    for V in (Tv, Sv)
        global_valid = filter(!isnan, V)
        isempty(global_valid) && error(
            "Boundary hydrography contains no valid values at all; the source file is empty " *
            "or entirely masked.")
        global_mean = sum(global_valid) / length(global_valid)
        nz_v, nj_v, ni_v = size(V)
        land_mask = falses(nj_v, ni_v)
        for j in 1:nj_v, i in 1:ni_v
            col = @view V[:, j, i]
            any(isnan, col) || continue
            first_v = findfirst(!isnan, col)
            if first_v === nothing
                land_mask[j, i] = true
                continue
            end
            for k in 1:(first_v - 1)
                col[k] = col[first_v]
            end
            last_val = col[first_v]
            for k in (first_v + 1):nz_v
                if isnan(col[k])
                    col[k] = last_val
                else
                    last_val = col[k]
                end
            end
        end
        if any(land_mask)
            max_passes = max(nj_v, ni_v)
            buf = Matrix{Float64}(undef, nj_v, ni_v)
            for k in 1:nz_v
                slice = @view V[k, :, :]
                for _ in 1:max_passes
                    changed_any = false
                    @inbounds for i in 1:ni_v, j in 1:nj_v
                        v = slice[j, i]
                        if !isnan(v)
                            buf[j, i] = v
                            continue
                        end
                        s_sum = 0.0
                        cnt = 0
                        if j > 1 && !isnan(slice[j - 1, i])
                            s_sum += slice[j - 1, i]; cnt += 1
                        end
                        if j < nj_v && !isnan(slice[j + 1, i])
                            s_sum += slice[j + 1, i]; cnt += 1
                        end
                        if i > 1 && !isnan(slice[j, i - 1])
                            s_sum += slice[j, i - 1]; cnt += 1
                        end
                        if i < ni_v && !isnan(slice[j, i + 1])
                            s_sum += slice[j, i + 1]; cnt += 1
                        end
                        if cnt > 0
                            buf[j, i] = s_sum / cnt
                            changed_any = true
                        else
                            buf[j, i] = NaN
                        end
                    end
                    slice .= buf
                    changed_any || break
                end
                @inbounds for i in 1:ni_v, j in 1:nj_v
                    isnan(slice[j, i]) && (slice[j, i] = global_mean)
                end
            end
        end
    end

    Tf = (x, y, z) -> _trilinear(Tv, lon, lat, depth, x, y, abs(Float64(z))) + t_offset
    Sf = (x, y, z) -> _trilinear(Sv, lon, lat, depth, x, y, abs(Float64(z)))
    return (; T = Tf, S = Sf)
end

"""
    seawater_freezing_temperature(S::Real) -> Float64

Calculate seawater freezing temperature in °C as a function of practical salinity \$S\$ (PSU)
using the UNESCO / Millero (1978) thermodynamic formulation:
```math
T_{\\text{freeze}}(S) = -0.0575 S + 0.00171 S^{1.5} - 0.000215 S^2
```
The polynomial is defined for \$S \\ge 0\$; a negative salinity is a domain error rather
than a value, because \$S^{1.5}\$ is not real there and returning 0 °C would silently
substitute fresh-water freezing for a state that cannot exist.
"""
@inline function seawater_freezing_temperature(S::Real)::Float64
    s_val = Float64(S)
    if !isfinite(s_val) || s_val < 0.0
        error(
            "seawater_freezing_temperature is undefined for S = $(s_val) PSU; " *
            "salinity must be finite and non-negative."
        )
    end
    return -0.0575 * s_val + 0.00171 * (s_val^1.5) - 0.000215 * (s_val^2)
end

"""
    ExponentialInflow{T}

Bitstype reference profile for open-boundary inflow, \$\\psi_{ref}(z) = A \\exp(z / d)\$.

This is the FALLBACK target, used when the boundary source carries no currents: a
uniform velocity of `u_inflow` over the whole open face, decaying downward with an
e-folding depth of `u_decay`. It is an approximation standing in for a real current, and
for the Scotian Shelf the current it stands in for -- the Nova Scotia Current -- is a
southwestward, slope-following jet in the 200-400 m layer, which a surface-intensified
zonal profile is not. A source that carries velocities (GLORYS12V1 does) replaces it.

A concrete struct is used rather than a closure because a closure capturing `A` and `d`
is not `isbits`, and a callable relaxation target is passed by value into a GPU kernel.
A closure over a non-`isbits` object is rejected by CUDA with "passing non-bitstype
argument".
"""
struct ExponentialInflow{T <: AbstractFloat}
    amplitude::T
    decay    :: T
end

@inline (f::ExponentialInflow)(x, y, z, t) = f.amplitude * exp(z / f.decay)
Adapt.adapt_structure(to, f::ExponentialInflow) = f

"""
    reference_inflow_profiles(u_inflow, v_inflow, u_decay, v_decay) -> (u_ref, v_ref)

The two reference profiles the momentum sponge relaxes toward when the boundary source
carries no currents: a uniform velocity of `u_inflow` (and `v_inflow`) over the whole
open face, decaying downward with an e-folding depth of `u_decay` (and `v_decay`).

Following Price & Aumont (2011), *J. Phys. Oceanogr.*, 41(5), 903-921: rather than
imposing artificial localised surface wind stress to drive regional shelf circulation, a
lateral boundary relaxation nudges prognostic velocities and tracers towards upstream and
open-ocean hydrographic boundary conditions within peripheral sponge zones. The sponge
weight γ rises quadratically from 0 at the interior edge of the sponge to 1 at the
domain wall; that weight is [`CartesianSpongeMask`](@ref), and the relaxation rate is the
`Relaxation` built from it.
"""
function reference_inflow_profiles(u_inflow::Real, v_inflow::Real,
                                   u_decay::Real, v_decay::Real)
    return (ExponentialInflow(Float64(u_inflow), Float64(u_decay)),
            ExponentialInflow(Float64(v_inflow), Float64(v_decay)))
end

"""
    compute_sponge_gamma(
        x, y, lon_min, lon_max, lat_min, lat_max, sponge_width;
        active_east = true, active_west = true,
        active_north = true, active_south = true
    ) -> Float64

Compute the quadratic sponge relaxation weight γ ∈ [0, 1] for multi-boundary
relaxation following Price & Aumont (2011). Evaluates only open boundaries designated
by active flags, avoiding unphysical inward momentum relaxation against closed
or land-bounded margins.
"""
@inline function compute_sponge_gamma(
    x::Real, y::Real,
    lon_min::Real, lon_max::Real,
    lat_min::Real, lat_max::Real,
    sponge_width::Real,
    active_east::Bool,
    active_west::Bool,
    active_north::Bool,
    active_south::Bool
)::Float64
    # Eastern boundary (x → lon_max)
    gamma_e = if !active_east || x <= (lon_max - sponge_width)
        0.0
    elseif x >= lon_max
        1.0
    else
        ((x - (lon_max - sponge_width)) / sponge_width)^2
    end

    # Western boundary (x → lon_min)
    gamma_w = if !active_west || x >= (lon_min + sponge_width)
        0.0
    elseif x <= lon_min
        1.0
    else
        (((lon_min + sponge_width) - x) / sponge_width)^2
    end

    # Northern boundary (y → lat_max)
    gamma_n = if !active_north || y <= (lat_max - sponge_width)
        0.0
    elseif y >= lat_max
        1.0
    else
        ((y - (lat_max - sponge_width)) / sponge_width)^2
    end

    # Southern boundary (y → lat_min)
    gamma_s = if !active_south || y >= (lat_min + sponge_width)
        0.0
    elseif y <= lat_min
        1.0
    else
        (((lat_min + sponge_width) - y) / sponge_width)^2
    end

    return max(gamma_e, gamma_w, gamma_n, gamma_s)
end

@inline function compute_sponge_gamma(
    x::Real, y::Real,
    lon_min::Real, lon_max::Real,
    lat_min::Real, lat_max::Real,
    sponge_width::Real
)::Float64
    return compute_sponge_gamma(
        x, y, lon_min, lon_max, lat_min, lat_max, sponge_width,
        true, true, true, true
    )
end

"""
    set_initial_stratification!(model;

        surface_temperature::Union{Nothing, Real} = nothing,
        surface_temp::Union{Nothing, Real} = nothing,
        bottom_temperature::Union{Nothing, Real} = nothing,
        bottom_temp::Union{Nothing, Real} = nothing,
        cil_temperature::Union{Nothing, Real} = nothing,
        cil_temp::Union{Nothing, Real} = nothing,
        slope_temperature::Union{Nothing, Real} = nothing,
        slope_temp::Union{Nothing, Real} = nothing,
        temperature_gradient::Real = 0.01,
        temp_stratification::Union{Nothing, Function} = nothing,
        salinity::Union{Nothing, Real, Function} = 33.0,
        lon_range::Union{Nothing, Tuple} = nothing,
        lat_range::Union{Nothing, Tuple} = nothing,
    )

Set physically plausible initial `T` and `S` profiles on `model`.

Temperature is built from up to four overlapping components  -  a surface value, a
bottom value, a cold-intermediate-layer (CIL) minimum, and a continental-slope
minimum  -  with `temperature_gradient` setting the thermocline sharpness. Salinity is
constant unless a function is supplied.

All components are optional: with none given, a linear profile from
`surface_temperature` (default 14 °C) to `bottom_temperature` (default 4 °C) at
`temperature_gradient` is used, giving a stably stratified column.

# Notes
- The `temperature_*`/`temp_*` and `*_temp` spellings are accepted as aliases.
- Domain bounds, when supplied, are used to taper the shelf-slope component so it
  weakens outside the configured `lon_range`/`lat_range`.
- Values are broadcast across the horizontal grid, so the resulting field is
  horizontally uniform apart from the slope taper.
"""
function set_initial_stratification!(
    model;
    surface_temperature::Union{Nothing, Real} = nothing,
    surface_temp::Union{Nothing, Real} = nothing,
    bottom_temperature::Union{Nothing, Real} = nothing,
    bottom_temp::Union{Nothing, Real} = nothing,
    cil_temperature::Union{Nothing, Real} = nothing,
    cil_temp::Union{Nothing, Real} = nothing,
    slope_temperature::Union{Nothing, Real} = nothing,
    slope_temp::Union{Nothing, Real} = nothing,
    temperature_gradient::Union{Nothing, Real} = nothing,
    temp_stratification::Union{Nothing, Real, Function} = nothing,
    salinity::Union{Real, Function} = 33.0,
    lon_range::Union{Nothing, Tuple} = nothing,
    lat_range::Union{Nothing, Tuple} = nothing,
    stratification_type::Symbol = :three_layer,
    projection = nothing,
    kwargs...
)
    planar_proj = projection !== nothing && is_planar(projection)
    base_g = model.grid isa ImmersedBoundaryGrid ? model.grid.underlying_grid : model.grid
    cpu_base_g = architecture(base_g) isa GPU ? on_architecture(CPU(), base_g) : base_g
    g_lon_bnds, g_lat_bnds = if cpu_base_g isa Oceananigans.Grids.RectilinearGrid && !planar_proj
        (Float64(cpu_base_g.xᶠᵃᵃ[1]), Float64(cpu_base_g.xᶠᵃᵃ[cpu_base_g.Nx + 1])),
        (Float64(cpu_base_g.yᵃᶠᵃ[1]), Float64(cpu_base_g.yᵃᶠᵃ[cpu_base_g.Ny + 1]))
    else
        grid_geographic_bounds(cpu_base_g; projection = projection)
    end
    lon_min, lon_max = isnothing(lon_range) ? g_lon_bnds : Float64.(lon_range)
    lat_min, lat_max = isnothing(lat_range) ? g_lat_bnds : Float64.(lat_range)

    if lon_min >= lon_max || lat_min >= lat_max
        error("Invalid domain bounds: lon_range=$(lon_range), lat_range=$(lat_range)")
    end

    # Resolve surface temperature (default 14.0 °C)
    T0 = if !isnothing(surface_temperature)
        Float64(surface_temperature)
    elseif !isnothing(surface_temp)
        Float64(surface_temp)
    else
        14.0
    end

    # Resolve vertical temperature gradient (default 0.01 °C/m)
    custom_temp_fn = temp_stratification isa Function ? temp_stratification : nothing
    dT_dz = if !isnothing(temperature_gradient)
        Float64(temperature_gradient)
    elseif temp_stratification isa Real
        Float64(temp_stratification)
    else
        0.01
    end

    # Resolve bottom / CIL / slope water temperatures
    b_temp = if !isnothing(bottom_temperature)
        Float64(bottom_temperature)
    elseif !isnothing(bottom_temp)
        Float64(bottom_temp)
    else
        nothing
    end

    T_cil_min = if !isnothing(cil_temperature)
        Float64(cil_temperature)
    elseif !isnothing(cil_temp)
        Float64(cil_temp)
    elseif !isnothing(b_temp) && b_temp <= 5.0
        Float64(b_temp)
    else
        1.5
    end

    T_slope = if !isnothing(slope_temperature)
        Float64(slope_temperature)
    elseif !isnothing(slope_temp)
        Float64(slope_temp)
    elseif !isnothing(b_temp) && b_temp > 5.0
        Float64(b_temp)
    else
        8.5
    end

    # Horizontal gradient scales (°C) across the Scotian Shelf
    ΔT_cross = 8.0
    ΔT_along = 5.0
    ΔT_cil   = 2.5
    T_cil_edge = T_cil_min + ΔT_cil

    # Salinity gradient scales (PSU)
    S0       = Float64(salinity isa Real ? salinity : 33.0)
    ΔS_cross = 1.5
    ΔS_deep  = 2.5

    # Deep water relaxation scale (m)
    h_scale = (dT_dz > 0.0 && T_slope > T_cil_edge) ?
        (T_slope - T_cil_edge) / dT_dz : 100.0

    function temp_profile(x, y, z)
        !isnothing(custom_temp_fn) && return Float64(custom_temp_fn(z))
        lon, lat = planar_proj ? project_inverse(projection, x, y) : (x, y)
        dx = lon_max - lon_min
        dy = lat_max - lat_min
        x_norm = (lon - lon_min) / dx
        y_norm = (lat - lat_min) / dy
        δT_h = ΔT_cross * x_norm - ΔT_along * y_norm

        T_surf = T0 + δT_h

        if stratification_type == :linear
            t_lin = T_surf + dT_dz * z
            return (!isnothing(b_temp) && dT_dz >= 0.0) ? max(b_temp, t_lin) : t_lin
        end

        # Three-layer Northwest Atlantic / Scotian Shelf structure (Petrie & Drinkwater 1993)
        # Cold Intermediate Layer core & edge with horizontal gradient modulation
        T_cil_min_local = T_cil_min + 0.40 * δT_h
        T_cil_edge_local = T_cil_min_local + ΔT_cil

        if z > -20.0
            # Surface mixed layer thermocline
            frac = (z + 20.0) / 20.0
            return T_cil_edge_local + frac * (T_surf - T_cil_edge_local)
        elseif z > -80.0
            # Cold Intermediate Layer (CIL): parabolic minimum centered at z = -50 m
            centre_frac = (z + 50.0) / 30.0
            return T_cil_min_local + ΔT_cil * centre_frac^2
        else
            # Deep Warm Slope Water: smooth exponential relaxation toward T_slope
            z_deep = abs(z) - 80.0
            T_slope_local = T_slope + 0.25 * δT_h
            return T_cil_edge_local +
                   (T_slope_local - T_cil_edge_local) * (1.0 - exp(-z_deep / h_scale))
        end
    end

    sal_profile = if salinity isa Function
        salinity
    else
        function(x, y, z)
            lon, _ = planar_proj ? project_inverse(projection, x, y) : (x, y)
            dx = lon_max - lon_min
            x_norm = (lon - lon_min) / dx
            S_cross = ΔS_cross * x_norm
            # Salinity increases with depth to guarantee static gravitational stability: ∂ρ/∂z ≤ 0
            S_depth = ΔS_deep * (1.0 - exp(-abs(z) / 150.0))
            return S0 + S_cross + S_depth
        end
    end

    o2_arg = if :O2 in keys(model.tracers)
        o2_input = get(kwargs, :oxygen, nothing)
        if o2_input isa Function
            o2_input
        elseif o2_input isa Real
            (x, y, z) -> Float64(o2_input)
        else
            function(x, y, z)
                lon, _ = planar_proj ? project_inverse(projection, x, y) : (x, y)
                dx = lon_max - lon_min
                x_norm = (lon - lon_min) / dx
                # Well-oxygenated surface & CIL (~300 umol/kg), deeper slope/basin depletion
                o2_surf = 305.0 - 15.0 * x_norm
                o2_dep = 100.0 * (1.0 - exp(-abs(Float64(z)) / 150.0))
                return o2_surf - o2_dep
            end
        end
    else
        nothing
    end

    if !isnothing(o2_arg)
        set!(model, T = temp_profile, S = sal_profile, O2 = o2_arg)
    else
        set!(model, T = temp_profile, S = sal_profile)
    end
    return nothing
end

"""
    set_initial_conditions!(model; kwargs...)

Flexible setter for initializing arbitrary model fields (velocities, tracers).

# Inputs
- `model`: Oceananigans model instance.
- `kwargs...`: Named fields and corresponding functions, arrays, or constants.
"""
function set_initial_conditions!(model; kwargs...)
    set!(model; kwargs...)
    return nothing
end
