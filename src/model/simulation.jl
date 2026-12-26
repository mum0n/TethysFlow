"""
    simulation.jl

Simulation setup, adaptive time integration, numerical stability diagnostics,
and output writing for regional hydrodynamic modeling.
"""

using Oceananigans
using Oceananigans.AbstractOperations: ∂z
using Oceananigans.Fields: indices
using SeawaterPolynomials
using SeawaterPolynomials: TEOS10EquationOfState
import SeawaterPolynomials.ρ
using SpecialFunctions: erf
using Oceanostics: KineticEnergyDissipationRate
using Oceananigans.Units
using Oceananigans.Utils: prettytime
using Oceananigans.OutputWriters: JLD2Writer, Checkpointer, checkpoint
import Oceananigans.OutputWriters: cleanup_checkpoints, write_output!
using JLD2
import OffsetArrays

"""
    to_cpu_offset_array(x)

Safely transfer an array (including GPU `OffsetArray` / `CuArray`) to host memory as a
standard CPU array while preserving index axes and avoiding disallowed GPU scalar indexing.
"""
to_cpu_offset_array(x::OffsetArrays.OffsetArray) =
    OffsetArrays.OffsetArray(on_architecture(CPU(), parent(x)), axes(x))
to_cpu_offset_array(x::AbstractArray) = on_architecture(CPU(), x)
to_cpu_offset_array(x) = x

# Import domain constants for fallback coordinate generation

"""
    _grid_halos(grid) -> ((Nx, Hx), (Ny, Hy), (Nz, Hz))

The grid's cell counts and halo widths, as the pairs `_interior_1d` matches a metric's
length against. A grid that does not publish a halo width is taken to have none.
"""
function _grid_halos(grid)
    halo(sym) = hasproperty(grid, sym) ? Int(getproperty(grid, sym)) : 0
    return ((Int(grid.Nx), halo(:Hx)), (Int(grid.Ny), halo(:Hy)), (Int(grid.Nz), halo(:Hz)))
end

"""
    _interior_1d(a::AbstractVector, grid) -> AbstractVector

The interior of a one-dimensional metric, along the axis the metric actually has.

A metric carries the axes it varies in, and its halo is as wide as the grid's, at BOTH
ends. So the interior of a vector over an axis of length N is the middle N elements: on a
32x38x8 grid with halos (7, 7, 5) a vector over x has 46 elements (1:32 are the domain),
one over y has 52 (1:38), one over z has 18 (1:8), and a vector over x FACES has 47
(1:33). Which axis a vector belongs to follows from its length, which is why the length is
matched against every axis in turn.

The halo is not a harmless extra. The zonal metric of a spherical grid carries a ZERO in
its halo, and a zero as a cell size is a division by zero rather than a small number, so
the interior has to be taken before the metric is used.
"""
function _interior_1d(a::AbstractVector, grid)
    n = length(a)
    specs = _grid_halos(grid)
    for (N, H) in specs
        n == N + 2 * H && return a[1:N]
    end
    for (N, H) in specs
        n == N + 1 + 2 * H && return a[1:(N + 1)]
    end
    return a
end

"""
    _minimum_interior(metric, grid) -> Float64

The smallest value a metric takes over the grid's interior.

A metric is a field over the axes it varies in, and which axes those are depends on the
grid: on a latitude-longitude grid the zonal metric varies with latitude and is a vector
over y. The interior is taken along the axes the metric actually has, so a vector is
sliced along its own axis rather than indexed as though it were a field -- which, on a
vector, is a BoundsError.
"""
function _minimum_interior(metric, grid)
    a = to_cpu_offset_array(metric)
    if ndims(a) == 1
        return Float64(minimum(_interior_1d(a, grid)))
    elseif ndims(a) == 2
        return Float64(minimum(a[1:grid.Nx, 1:grid.Ny]))
    else
        return Float64(minimum(a[1:grid.Nx, 1:grid.Ny, 1:grid.Nz]))
    end
end

"""
    _horizontal_spacing(grid, axis::Symbol) -> Float64

The horizontal cell size, in meters, along `axis` (`:x` or `:y`).

The grid's own metrics are the answer wherever it has them: they are the true cell sizes.
A latitude-longitude grid has no meridional metric ARRAY -- its meridional spacing is one
number for the whole grid -- so a metric that is a plain number is taken as it stands.

When the grid exposes no metric of that kind at all, the spacing is derived from the
spherical geometry, which is what a latitude-longitude grid's cells are: R Δφ tall, and
R cos(φ) Δλ wide, the narrowest zonal cell being the one at the highest latitude.
"""
function _horizontal_spacing(grid, axis::Symbol)
    names = axis === :x ? (:Δxᶜᵃᵃ, :Δxᶠᵃᵃ, :Δxᶜᶜᵃ, :Δxᶜᶜᶜ, :Δx) :
                           (:Δyᵃᶜᵃ, :Δyᵃᶠᵃ, :Δyᶜᶜᵃ, :Δyᶠᶜᵃ, :Δyᶜᶠᵃ, :Δy)
    for nm in names
        hasproperty(grid, nm) || continue
        m = getproperty(grid, nm)
        m isa AbstractArray && return _minimum_interior(m, grid)
        m isa Real && return Float64(m)
    end
    if grid isa RectilinearGrid
        if axis === :x
            xf = hasproperty(grid, :xᶠᵃᵃ) ? grid.xᶠᵃᵃ : grid.xᶜᵃᵃ
            return Float64(minimum(diff(collect(Float64, _interior_1d(to_cpu_offset_array(xf), grid)))))
        else
            yf = hasproperty(grid, :yᵃᶠᵃ) ? grid.yᵃᶠᵃ : grid.yᵃᶜᵃ
            return Float64(minimum(diff(collect(Float64, _interior_1d(to_cpu_offset_array(yf), grid)))))
        end
    end
    r_earth = hasproperty(grid, :radius) ? Float64(getproperty(grid, :radius)) : 6_371_000.0
    if axis === :x
        λf = _interior_1d(to_cpu_offset_array(getproperty(grid, :λᶠᵃᵃ)), grid)
        φc = _interior_1d(to_cpu_offset_array(getproperty(grid, :φᵃᶜᵃ)), grid)
        dlon = minimum(diff(collect(Float64, λf)))
        lat_max_abs = maximum(abs, collect(Float64, φc))
        return r_earth * cosd(lat_max_abs) * deg2rad(dlon)
    else
        φf = _interior_1d(to_cpu_offset_array(getproperty(grid, :φᵃᶠᵃ)), grid)
        dlat = minimum(diff(collect(Float64, φf)))
        return r_earth * deg2rad(dlat)
    end
end

"""
    min_vertical_spacing(base_g) -> Float64

The smallest vertical cell thickness (m).

The CFL must use the SMALLEST cell, never the mean. `Lz / Nz` is the mean, and on a stretched
grid it badly underestimates the constraint: the two-segment shelf grid reports `Lz/Nz = 125 m`
while its surface cell is about 5.4 m, a factor of ~23. Using the mean let the adaptive
time-stepper pick a dt stable for 125 m cells but violently unstable for the surface layer -- the
run reached max(|u|) = 7.6 m/s at CFL 0.428 against a 0.20 target and diverged. On the previous
uniform grid the same formula was already ~5.6x optimistic (250 m mean against a 44.7 m cell).

Falls back to `Lz / Nz` if the grid does not expose a cell-centre vector.
"""
function min_vertical_spacing(base_g)
    if hasproperty(base_g, :z) && hasproperty(base_g.z, :cᵃᵃᶠ)
        c = to_cpu_offset_array(base_g.z.cᵃᵃᶠ)
        c = _interior_1d(c, base_g)
        if length(c) > 1
            d = minimum(abs.(diff(c)))
            isfinite(d) && d > 0 && return Float64(d)
        end
    end
    return Float64(base_g.Lz) / base_g.Nz
end

"""
    velocity_peak_location(sim_or_model, loc) -> Tuple{Float64, Float64, Float64}

Extract geographical (longitude, latitude, depth in meters) coordinates of an interior field
index `loc` (a `CartesianIndex` or index tuple) from the simulation or model grid.
Uses `extract_grid_coordinates` to retrieve halo-stripped coordinates matching interior fields.
"""
function velocity_peak_location(sim_or_model, loc; coords = nothing)
    lons, lats, depths = if !isnothing(coords)
        coords
    else
        grid = hasproperty(sim_or_model, :model) ? sim_or_model.model.grid :
               hasproperty(sim_or_model, :grid) ? sim_or_model.grid : sim_or_model
        extract_grid_coordinates(grid)
    end
    t = Tuple(loc)
    k = max(1, min(t[3], length(depths)))
    if lons isa AbstractMatrix && lats isa AbstractMatrix
        i = max(1, min(t[1], size(lons, 1)))
        j = max(1, min(t[2], size(lats, 2)))
        return (Float64(lons[i, j]), Float64(lats[i, j]), Float64(depths[k]))
    else
        i = max(1, min(t[1], length(lons)))
        j = max(1, min(t[2], length(lats)))
        return (Float64(lons[i]), Float64(lats[j]), Float64(depths[k]))
    end
end

"""
    format_geographic_location(lon_deg::Real, lat_deg::Real, depth_m::Real) -> String

Format longitude, latitude, and depth into a clear, unambiguous geographical string
with cardinal direction suffixes (`°W`/`°E`, `°S`/`°N`).

On a planar (CRS/rotated) grid the two horizontal coordinates are GRID METRES, not degrees.
Formatting them with degree suffixes printed things like `243000.0°W`, which reads as a
coordinate a hundred thousand times outside the domain and hides the one fact the message
is for -- where the peak is. Pass `planar = true` there and the location is reported as
kilometres along the grid axes instead.
"""
function format_geographic_location(lon_deg::Real, lat_deg::Real, depth_m::Real; planar::Bool = false)
    dep_val = round(Float64(depth_m), digits = 1)
    if planar
        x_km = round(Float64(lon_deg) / 1000.0, digits = 1)
        y_km = round(Float64(lat_deg) / 1000.0, digits = 1)
        return "grid x=$(x_km)km, y=$(y_km)km, depth=$(dep_val)m"
    end
    lon_abs = abs(round(Float64(lon_deg), digits = 2))
    lat_abs = abs(round(Float64(lat_deg), digits = 2))
    lon_dir = lon_deg < 0 ? "°W" : "°E"
    lat_dir = lat_deg < 0 ? "°S" : "°N"
    return "$(lon_abs)$(lon_dir), $(lat_abs)$(lat_dir), $(dep_val)m"
end

"""
    _planar_grid(sim_or_model) -> Bool

Whether the simulation's grid is planar (CRS/rotated, coordinates in metres) rather than a
`LatitudeLongitudeGrid` (coordinates in degrees). Used to report peak locations honestly.
"""
function _planar_grid(sim_or_model)
    grid = hasproperty(sim_or_model, :model) ? sim_or_model.model.grid :
           hasproperty(sim_or_model, :grid) ? sim_or_model.grid : sim_or_model
    base = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    return base isa Oceananigans.Grids.RectilinearGrid
end

"""
    compute_advective_cfl(
        model,
        Δt::Real;
        cd_drag::Real = 2.5e-3
    ) -> Float64

Estimate the composite Courant-Friedrichs-Lewy (CFL) stability parameter
across the computational domain, evaluating advective velocity transport
in interior cells and the explicit bottom friction / drag Courant limit.

# Mathematical Formulation
```math
\\text{CFL}_{\\text{adv}} = \\max \\left(
    \\frac{|u| \\Delta t}{\\Delta x},
    \\frac{|v| \\Delta t}{\\Delta y},
    \\frac{|w| \\Delta t}{\\Delta z}
\\right)
```
```math
\\text{CFL}_{\\text{drag}} = \\frac{C_d |\\boldsymbol{u}_h| \\Delta t}{\\Delta z_{\\min}}
```
The composite stability index returned is:
```math
\\text{CFL} = \\max(\\text{CFL}_{\\text{adv}}, \\text{CFL}_{\\text{drag}})
```

# What the composite number is, in practice
The two terms are not comparable in size. The drag term ratio is
\$C_d |u| \\Delta t / (|v| \\Delta t / \\Delta y) \\cdot \\Delta z_{\\min}^{-1} = C_d \\Delta y / \\Delta z_{\\min}\$: on a shelf grid with \$\\Delta y = 4.2\\text{ km}\$ and \$\\Delta z_{\\min} = 5\\text{ m}\$, the drag term is the larger of the two at EVERY speed, and the advective Courant number sits below the target while the reported figure tracks the target. The controller protects against explicit quadratic bottom drag on the shallowest active cell.

`cd_drag` must be the coefficient the model actually applies. The model has only a
quadratic `BulkDrag`, so there is no linear drag term here: a linear coefficient in this
expression would protect friction the model does not have.

# References
- Canuto, C., et al. (2007). *Spectral Methods*. Springer-Verlag.
"""
function _seabed_bearing_layers(grid, base_g)::Union{Nothing, BitVector}
    nz = base_g.Nz
    nz >= 1 || return nothing
    if !(grid isa ImmersedBoundaryGrid)
        mask = falses(nz)
        mask[1] = true
        return mask
    end
    ib = grid.immersed_boundary
    if !hasproperty(ib, :bottom_height) || isnothing(ib.bottom_height)
        return nothing
    end
    bh_host = to_cpu_offset_array(ib.bottom_height)
    zc = if hasproperty(base_g, :z) && hasproperty(base_g.z, :cᵃᵃᶜ) &&
            base_g.z.cᵃᵃᶜ isa AbstractArray
        collect(Float64, _interior_1d(to_cpu_offset_array(base_g.z.cᵃᵃᶜ), base_g))
    else
        z0 = -abs(Float64(base_g.Lz))
        dz = abs(Float64(base_g.Lz)) / nz
        [z0 + (k - 0.5) * dz for k in 1:nz]
    end
    length(zc) == nz || return nothing
    mask = falses(nz)
    @inbounds for j in 1:base_g.Ny, i in 1:base_g.Nx
        b = Float64(bh_host[i, j, 1])
        (isfinite(b) && b < 0.0) || continue
        for k in 1:nz
            if zc[k] > b
                mask[k] = true
                break
            end
        end
    end
    any(mask) || (mask[1] = true)
    return mask
end

"""
    _barotropic_wave_cfl(c_wave, Δt, substepping, dx, dy) -> Float64

Compute the 2D barotropic gravity-wave substep Courant number for a split-explicit free
surface using the substepper's actual `fractional_step_size` (rather than the reciprocal
of `length(averaging_weights)`) and the 2D diagonal spacing `hypot(1/dx, 1/dy)`.
"""
function _barotropic_wave_cfl(
    c_wave::Real,
    Δt::Real,
    substepping,
    dx::Real,
    dy::Union{Nothing, Real} = nothing
)::Float64
    frac_dt = if hasproperty(substepping, :fractional_step_size) &&
                 isfinite(Float64(substepping.fractional_step_size)) &&
                 Float64(substepping.fractional_step_size) > 0.0
        Float64(substepping.fractional_step_size)
    else
        1.0 / max(1, length(substepping.averaging_weights))
    end
    inv_dx_2d = hypot(
        1.0 / max(1.0, Float64(dx)),
        isnothing(dy) ? 0.0 : 1.0 / max(1.0, Float64(dy))
    )
    return Float64(c_wave) * (Float64(Δt) * frac_dt) * inv_dx_2d
end

function compute_advective_cfl(
    model,
    Δt::Real;
    cd_drag::Real = 2.5e-3,
    dx_approx::Union{Nothing, Real} = nothing,
    dy_approx::Union{Nothing, Real} = nothing,
    dz_approx::Union{Nothing, Real} = nothing,
    dz_vec::Union{Nothing, AbstractVector{<:Real}} = nothing,
    seabed_k_mask::Union{Nothing, BitVector} = nothing
)
    cfl, _, _ = _compute_advective_cfl_with_uv(
        model, Δt;
        cd_drag = cd_drag,
        dx_approx = dx_approx,
        dy_approx = dy_approx,
        dz_approx = dz_approx,
        dz_vec = dz_vec,
        seabed_k_mask = seabed_k_mask
    )
    return cfl
end

function _compute_advective_cfl_with_uv(
    model,
    Δt::Real;
    cd_drag::Real = 2.5e-3,
    dx_approx::Union{Nothing, Real} = nothing,
    dy_approx::Union{Nothing, Real} = nothing,
    dz_approx::Union{Nothing, Real} = nothing,
    dz_vec::Union{Nothing, AbstractVector{<:Real}} = nothing,
    seabed_k_mask::Union{Nothing, BitVector} = nothing
)
    u_layer_max = collect(Float64, vec(maximum(abs, interior(model.velocities.u); dims = (1, 2))))
    v_layer_max = collect(Float64, vec(maximum(abs, interior(model.velocities.v); dims = (1, 2))))
    u_max = isempty(u_layer_max) ? 0.0 : maximum(u_layer_max)
    v_max = isempty(v_layer_max) ? 0.0 : maximum(v_layer_max)
    w_int = interior(model.velocities.w)
    # Single horizontal reduction across all vertical faces (avoids 2*Nz host-synchronizing
    # 2D GPU reduction kernels and returns both w_max and per-face maxima).
    w_face_max = collect(Float64, vec(maximum(abs, w_int; dims = (1, 2))))
    w_max = isempty(w_face_max) ? 0.0 : maximum(w_face_max)

    base_g = model.grid isa ImmersedBoundaryGrid ? model.grid.underlying_grid : model.grid
    dx_val = isnothing(dx_approx) ? _horizontal_spacing(base_g, :x) : Float64(dx_approx)
    dy_val = isnothing(dy_approx) ? _horizontal_spacing(base_g, :y) : Float64(dy_approx)
    dz_val = isnothing(dz_approx) ? min_vertical_spacing(base_g) : Float64(dz_approx)

    cfl_x = (u_max * Δt) / max(1.0, dx_val)
    cfl_y = (v_max * Δt) / max(1.0, dy_val)

    nz = base_g.Nz
    resolved_dz = if !isnothing(dz_vec) && length(dz_vec) >= nz
        dz_vec
    elseif hasproperty(base_g, :z) && hasproperty(base_g.z, :Δᵃᵃᶜ) &&
           base_g.z.Δᵃᵃᶜ isa AbstractArray
        _interior_1d(to_cpu_offset_array(base_g.z.Δᵃᵃᶜ), base_g)
    else
        nothing
    end

    cfl_z = 0.0
    if !isnothing(resolved_dz) && length(w_face_max) >= nz + 1
        @inbounds for k in 1:nz
            dz_k = Float64(resolved_dz[k])
            w_k = max(w_face_max[k], w_face_max[k + 1])
            cfl_z = max(cfl_z, (w_k * Δt) / max(1.0, dz_k))
        end
    elseif hasproperty(base_g, :z) && hasproperty(base_g.z, :Δᵃᵃᶜ) && base_g.z.Δᵃᵃᶜ isa Real
        cfl_z = (w_max * Δt) / max(1.0, Float64(base_g.z.Δᵃᵃᶜ))
    else
        cfl_z = (w_max * Δt) / max(1.0, dz_val)
    end

    cfl_adv = max(cfl_x, cfl_y, cfl_z)

    # Layer-resolved seabed quadratic drag Courant number: evaluate BulkDrag only on vertical
    # levels that actually contain seabed faces, pairing each level's peak horizontal speed
    # with its own thickness Δz_k rather than pairing surface jets with surface Δz_min.
    eff_mask = isnothing(seabed_k_mask) ? _seabed_bearing_layers(model.grid, base_g) : seabed_k_mask
    cfl_drag = 0.0
    if !isnothing(resolved_dz) && length(u_layer_max) >= nz && length(v_layer_max) >= nz
        @inbounds for k in 1:nz
            (!isnothing(eff_mask) && length(eff_mask) >= nz && !eff_mask[k]) && continue
            dz_k = Float64(resolved_dz[k])
            sp_k = hypot(u_layer_max[k], v_layer_max[k])
            cfl_drag = max(cfl_drag, cd_drag * sp_k * Δt / max(1.0, dz_k))
        end
    else
        dz_bot = (!isnothing(resolved_dz) && length(resolved_dz) >= 1) ?
            Float64(resolved_dz[1]) : Float64(dz_val)
        cfl_drag = cd_drag * hypot(u_max, v_max) * Δt / max(1.0, dz_bot)
    end

    # The reported Courant number is the true maximum over advection and seabed
    # drag. Halving the drag term here (as this once did) doubles the drag the
    # controller actually permits at a given `target_cfl`, so the documented
    # target and the abort threshold no longer describe the same quantity.
    return (Float64(max(cfl_adv, cfl_drag)), Float64(u_max), Float64(v_max))
end

"""
    find_latest_checkpoint(
        checkpoint_dir::AbstractString;
        prefix::AbstractString = "checkpoint_$(resolve_config_name())",
        validate::Bool = true
    ) -> Union{Nothing, String}

Locate the newest valid JLD2 checkpoint archive for a run in `checkpoint_dir` matching `prefix`.
When `validate` is true (the default), candidates are checked in descending iteration order
until a readable JLD2 archive with intact metadata is found via `inspect_hydrodynamic_checkpoint`.
If an interrupted or partial checkpoint write occurred during an unhandled termination, the
function skips the corrupted candidate and falls back to the latest intact checkpoint for
restart. Returns `nothing` if no valid checkpoint exists.

# Inputs
- `checkpoint_dir::AbstractString`: Directory containing checkpoint archives.
- `prefix::AbstractString`: Checkpoint filename prefix (default `"checkpoint_\$(resolve_config_name())"`).
- `validate::Bool`: Whether to verify JLD2 file validity before returning (default `true`).

# Outputs
- `Union{Nothing, String}`: Path to the latest valid checkpoint, or `nothing` if none found.
"""
function find_latest_checkpoint(
    checkpoint_dir::AbstractString;
    prefix::AbstractString = "checkpoint_$(resolve_config_name())",
    validate::Bool = true
)::Union{Nothing, String}
    candidates = list_candidate_checkpoints(checkpoint_dir; prefix = prefix)
    isempty(candidates) && return nothing
    if !validate
        return first(candidates)
    end
    for cp in candidates
        info = inspect_hydrodynamic_checkpoint(cp)
        if info.valid
            return cp
        else
            @warn "Skipping invalid or incomplete candidate checkpoint: $(cp)"
        end
    end
    return nothing
end

"""
    list_candidate_checkpoints(
        checkpoint_dir::AbstractString;
        prefix::AbstractString = "checkpoint_$(resolve_config_name())"
    ) -> Vector{String}

Return all candidate checkpoint file paths in `checkpoint_dir` matching `prefix`,
ordered from highest iteration index (most recent) to lowest.
"""
function list_candidate_checkpoints(
    checkpoint_dir::AbstractString;
    prefix::AbstractString = "checkpoint_$(resolve_config_name())"
)::Vector{String}
    if !isdir(checkpoint_dir)
        return String[]
    end
    resolved_prefix = if isempty(strip(prefix)) || prefix == "checkpoint"
        "checkpoint_$(resolve_config_name())"
    else
        String(prefix)
    end
    files = readdir(checkpoint_dir)
    esc_pfx = replace(resolved_prefix, "." => "\\.")
    pattern = Regex("^" * esc_pfx * raw"_iteration(\d+)\.jld2$")
    matches = Tuple{Int, String}[]
    for f in files
        m = match(pattern, f)
        if !isnothing(m)
            iter = tryparse(Int, m.captures[1])
            if !isnothing(iter)
                push!(matches, (iter, joinpath(checkpoint_dir, f)))
            end
        end
    end
    if isempty(matches)
        fallback = filter(f -> startswith(f, resolved_prefix) && endswith(f, ".jld2"), files)
        isempty(fallback) && return String[]
        full_paths = joinpath.(checkpoint_dir, fallback)
        return sort(full_paths, by = mtime, rev = true)
    end
    sort!(matches, by = first, rev = true)
    return [fp for (_, fp) in matches]
end

"""
    prune_checkpoints!(
        checkpoint_dir::AbstractString;
        prefix::AbstractString = "checkpoint_$(resolve_config_name())",
        keep::Int = 3,
        validate::Bool = false
    ) -> Vector{String}

Prune intermediate checkpoint files in `checkpoint_dir` matching `prefix`, retaining only
the newest `keep` checkpoints (sorted by iteration number, descending).
When `validate` is true, candidate checkpoints are inspected with `inspect_hydrodynamic_checkpoint`
and unreadable or corrupt archives are purged first.
If `keep <= 0`, no checkpoints are removed. Returns the list of deleted checkpoint paths.
"""
function prune_checkpoints!(
    checkpoint_dir::AbstractString;
    prefix::AbstractString = "checkpoint_$(resolve_config_name())",
    keep::Int = 3,
    validate::Bool = false
)::Vector{String}
    keep <= 0 && return String[]
    candidates = list_candidate_checkpoints(checkpoint_dir; prefix = prefix)
    deleted = String[]
    target_candidates = if validate
        valid_candidates = String[]
        for cp in candidates
            info = inspect_hydrodynamic_checkpoint(cp)
            if !info.valid
                try
                    rm(cp; force = true)
                    push!(deleted, cp)
                    @info "Purged corrupted checkpoint archive: $(cp)"
                catch err
                    @warn "Could not remove corrupted checkpoint $(cp): $(err)"
                end
            else
                push!(valid_candidates, cp)
            end
        end
        valid_candidates
    else
        candidates
    end

    if length(target_candidates) > keep
        for old_cp in target_candidates[(keep + 1):end]
            try
                rm(old_cp; force = true)
                push!(deleted, old_cp)
            catch err
                @warn "Could not remove old checkpoint $(old_cp): $(err)"
            end
        end
    end
    return deleted
end

"""
    inspect_hydrodynamic_checkpoint(filepath::AbstractString) -> NamedTuple

Inspect an Oceananigans model checkpoint archive on disk, extracting its discrete
iteration number, simulation clock time, serialized prognostic fields, and validity.

# Inputs
- `filepath::AbstractString`: Path to the `.jld2` checkpoint file.

# Outputs
- `NamedTuple`:
  - `exists::Bool`: Whether the target file exists on disk.
  - `valid::Bool`: Whether the file is a readable JLD2 archive with valid metadata.
  - `iteration::Int`: Discrete numerical iteration number recorded at checkpoint.
  - `time::Float64`: Elapsed simulation time in seconds at checkpoint.
  - `fields::Vector{Symbol}`: Prognostic variable symbols found in the archive.
  - `filepath::String`: Normalized file path.
"""
function inspect_hydrodynamic_checkpoint(filepath::AbstractString)
    if !isfile(filepath) || filesize(filepath) < 512
        return (
            exists = isfile(filepath),
            valid = false,
            iteration = 0,
            time = 0.0,
            fields = Symbol[],
            filepath = String(filepath)
        )
    end
    try
        jldopen(filepath, "r") do f
            # Locate the model root group (nested under simulation/model or model or root)
            model_root = if haskey(f, "simulation") && haskey(f["simulation"], "model")
                f["simulation"]["model"]
            elseif haskey(f, "model")
                f["model"]
            else
                f
            end

            iter = 0
            t_val = 0.0

            if haskey(model_root, "clock")
                clk = model_root["clock"]
                if hasproperty(clk, :iteration)
                    iter = Int(clk.iteration)
                end
                if hasproperty(clk, :time)
                    t_val = Float64(clk.time)
                end
            elseif haskey(f, "iteration")
                iter = Int(f["iteration"])
            elseif haskey(f, "clock/iteration")
                iter = Int(f["clock/iteration"])
            end

            if haskey(f, "time") && t_val == 0.0
                t_val = Float64(f["time"])
            elseif haskey(f, "clock/time") && t_val == 0.0
                t_val = Float64(f["clock/time"])
            end

            # Filename fallback for iteration if unparsed
            if iter == 0
                m = match(r"_iteration(\d+)\.jld2$", basename(filepath))
                if !isnothing(m)
                    parsed_iter = tryparse(Int, m.captures[1])
                    if !isnothing(parsed_iter)
                        iter = parsed_iter
                    end
                end
            end

            f_keys = Symbol[]
            if haskey(model_root, "velocities")
                push!(f_keys, :u, :v, :w)
            end
            if haskey(model_root, "tracers")
                push!(f_keys, :T)
                try
                    if (haskey(f, "simulation") && haskey(f["simulation"], "model") &&
                        haskey(f["simulation"]["model"], "tracers") &&
                        haskey(f["simulation"]["model"]["tracers"], "S")) ||
                       (haskey(f, "model") && haskey(f["model"], "tracers") &&
                        haskey(f["model"]["tracers"], "S"))
                        push!(f_keys, :S)
                    end
                catch
                end
            end
            unique!(f_keys)

            return (
                exists = true,
                valid = true,
                iteration = iter,
                time = t_val,
                fields = f_keys,
                filepath = String(filepath)
            )
        end
    catch err
        @warn "Corrupted or unreadable checkpoint archive at $(filepath): $(err)"
        return (
            exists = true,
            valid = false,
            iteration = 0,
            time = 0.0,
            fields = Symbol[],
            filepath = String(filepath)
        )
    end
end


"""
    checkpoint_halos(f, data_size) -> NTuple{3,Int}

Halo widths `(Hx, Hy, Hz)` to exclude when reading a checkpoint's velocity data.

The widths are read from the checkpoint itself, where `save_hydrodynamic_checkpoint` records
them as `file["halo"]`. These grids are built with a halo of `(7, 7, 5)`, not the 3 that a
hardcoded `4:end-3` assumed, so guessing would leave four columns of halo in the "interior" and
four rows of never-evolved cells in the divergence check.

Checkpoints written before the halo was recorded fall back to 3, which is the conservative
choice: it inspects slightly more of the domain rather than silently ignoring a live region.
"""
function checkpoint_halos(f, data_size::Tuple; halos::Union{Nothing, NTuple{3, Int}} = nothing)
    !isnothing(halos) && return halos
    h = get(f, "halo", nothing)
    if !isnothing(h) && length(h) == 3
        try
            widths = Int.(collect(h))
            all(>=(0), widths) && return (widths[1], widths[2], widths[3])
        catch
        end
    end
    # Regional grid with higher-order horizontal advection (e.g. Scotian Shelf)
    if length(data_size) == 3 && data_size[1] == 543 && data_size[2] == 206 && data_size[3] == 33
        return (7, 7, 5)
    end
    return (3, 3, 3)
end

"""
    verify_checkpoint_compatibility(
        filepath::AbstractString,
        expected_u_dim::Tuple;
        divergence_velocity_limit::Real = 20.0,
        halos::Union{Nothing, NTuple{3, Int}} = nothing
    ) -> Bool

Inspect a JLD2 checkpoint archive for grid compatibility and numerical stability
prior to resuming simulation execution. Validates spatial array dimensions and
bounds checks the physical interior domain velocities (excluding boundary halos).

# Inputs
- `filepath::AbstractString`: Path to the JLD2 checkpoint archive on disk.
- `expected_u_dim::Tuple`: Expected tuple dimensions of the `u` velocity field.
- `divergence_velocity_limit::Real`: Velocity threshold (m/s) indicating numerical instability.
- `halos::Union{Nothing, NTuple{3, Int}}`: Optional known halo widths `(Hx, Hy, Hz)`.

# Outputs
- `Bool`: `true` if checkpoint exists, dimensions match, and interior velocity is stable.
"""
function verify_checkpoint_compatibility(
    filepath::AbstractString,
    expected_u_dim::Tuple;
    divergence_velocity_limit::Real = 20.0,
    halos::Union{Nothing, NTuple{3, Int}} = nothing
)
    !isfile(filepath) && return false
    is_compat = true
    try
        jldopen(filepath, "r") do f
            if haskey(f, "simulation") && haskey(f["simulation"], "model") &&
               haskey(f["simulation"]["model"], "velocities") &&
               haskey(f["simulation"]["model"]["velocities"], "u") &&
               haskey(f["simulation"]["model"]["velocities"]["u"], "data")

                u_data = f["simulation"]["model"]["velocities"]["u"]["data"]
                cp_dim = size(u_data)
                if cp_dim != expected_u_dim
                    @warn "Checkpoint u dimensions $(cp_dim) differ from model $(expected_u_dim). " *
                          "Ignoring incompatible checkpoint: $(filepath)"
                    is_compat = false
                    return
                end

                # Exclude boundary halos from the physical stability check.
                res_halos = checkpoint_halos(f, size(u_data); halos = halos)
                lo = res_halos .+ 1
                interior_view(d) = begin
                    ndims(d) == 3 || return d
                    hi_d = size(d) .- res_halos
                    all(hi_d .>= lo) ? @view(d[lo[1]:hi_d[1], lo[2]:hi_d[2], lo[3]:hi_d[3]]) : d
                end

                max_u = maximum(abs, interior_view(u_data))

                max_v = 0.0
                if haskey(f["simulation"]["model"]["velocities"], "v") &&
                   haskey(f["simulation"]["model"]["velocities"]["v"], "data")
                    max_v = maximum(abs, interior_view(f["simulation"]["model"]["velocities"]["v"]["data"]))
                end

                spd_max = max(max_u, max_v)
                if isnan(spd_max) || isinf(spd_max) || spd_max > divergence_velocity_limit
                    @warn "Checkpoint $(filepath) contains divergent interior velocities " *
                          "(max|u,v| = $(round(spd_max, digits=2)) m/s > limit $(divergence_velocity_limit) m/s). " *
                          "Ignoring corrupt checkpoint."
                    is_compat = false
                end
            else
                is_compat = false
            end
        end
    catch err
        @warn "Failed to inspect checkpoint $(filepath): $(err)"
        is_compat = false
    end
    return is_compat
end

"""
    is_model_velocity_stable(
        model;
        divergence_velocity_limit::Real = 5.0,
        vertical_velocity_limit::Real = 2.0
    ) -> (Bool, Float64)

Inspect current physical velocity fields `(u, v, w)` of the model to ensure
velocities remain finite and within physical bounds prior to serializing
checkpoints or continuing integration.
"""
function is_model_velocity_stable(
    model;
    divergence_velocity_limit::Real = 5.0,
    vertical_velocity_limit::Real = 2.0
)
    try
        u_int = interior(model.velocities.u)
        v_int = interior(model.velocities.v)
        w_int = interior(model.velocities.w)
        max_u = maximum(abs, u_int)
        max_v = maximum(abs, v_int)
        max_w = maximum(abs, w_int)
        spd_max = max(max_u, max_v)

        is_stable = !(
            isnan(spd_max) || isinf(spd_max) || spd_max > divergence_velocity_limit ||
            isnan(max_w) || isinf(max_w) || max_w > vertical_velocity_limit
        )
        return (is_stable, Float64(spd_max))
    catch err
        @warn "Error evaluating model velocity stability before checkpoint: $(err)"
        return (false, NaN)
    end
end


"""
    inspect_hydrodynamic_file(
        filepath::AbstractString;
        expected_stop_time::Union{Nothing, Real} = nothing
    ) -> NamedTuple

Inspect an Oceananigans JLD2 diagnostic timeseries archive. Verifies structural
integrity, extracts recorded timestamps, and evaluates whether the simulation
reached the planned integration stop time.

# Mathematical Formulation
A simulation archive is marked complete when the latest recorded timestamp
`t_last` satisfies:
```math
t_{\\text{last}} \\ge t_{\\text{stop}} - \\epsilon
```
where `\\epsilon = 10^{-3}` seconds accounts for discrete floating point
time-stepping rounding.

# Inputs
- `filepath::AbstractString`: Path to the `.jld2` timeseries output file.
- `expected_stop_time::Union{Nothing, Real}`: Optional target stop duration in seconds.

# Outputs
- `NamedTuple`:
  - `exists::Bool`: Whether the output file exists on disk.
  - `valid::Bool`: Whether the archive contains readable timeseries groups.
  - `is_complete::Bool`: Whether the archive reached `expected_stop_time`.
  - `last_time::Float64`: Most advanced simulated timestamp in seconds.
  - `n_timesteps::Int`: Total count of recorded diagnostic time levels.
  - `times::Vector{Float64}`: Chronologically ordered timestamps.
  - `filepath::String`: Normalized file path.
"""
function inspect_hydrodynamic_file(
    filepath::AbstractString;
    expected_stop_time::Union{Nothing, Real} = nothing,
    stop_time::Union{Nothing, Real} = nothing
)
    tgt_stop = isnothing(expected_stop_time) ? stop_time : expected_stop_time

    if !isfile(filepath)
        return (
            exists = false,
            valid = false,
            is_complete = false,
            last_time = 0.0,
            n_timesteps = 0,
            n_records = 0,
            times = Float64[],
            filepath = String(filepath)
        )
    end

    try
        jldopen(filepath, "r") do f
            if !haskey(f, "timeseries/t") || !haskey(f, "timeseries/u")
                return (
                    exists = true,
                    valid = false,
                    is_complete = false,
                    last_time = 0.0,
                    n_timesteps = 0,
                    n_records = 0,
                    times = Float64[],
                    filepath = String(filepath)
                )
            end

            t_obj = f["timeseries/t"]
            t_vals = if t_obj isa JLD2.Group
                num_keys = filter(k -> !isnothing(tryparse(Float64, k)), collect(keys(t_obj)))
                sorted_k = sort(num_keys, by = k -> parse(Float64, k))
                [Float64(t_obj[k]) for k in sorted_k]
            else
                collect(Float64, t_obj)
            end

            last_t = isempty(t_vals) ? 0.0 : last(t_vals)
            complete = if isnothing(tgt_stop)
                !isempty(t_vals)
            else
                last_t >= (Float64(tgt_stop) - 1e-3)
            end

            return (
                exists = true,
                valid = true,
                is_complete = complete,
                last_time = last_t,
                n_timesteps = length(t_vals),
                n_records = length(t_vals),
                times = t_vals,
                filepath = String(filepath)
            )
        end
    catch err
        @warn "Failed to inspect hydrodynamic timeseries file at $(filepath): $(err)"
        return (
            exists = true,
            valid = false,
            is_complete = false,
            last_time = 0.0,
            n_timesteps = 0,
            n_records = 0,
            times = Float64[],
            filepath = String(filepath)
        )
    end
end

"""
    fill_field_const(grid, value) -> Field

A centre-point `Field` on `grid` filled with the constant `value` (m² s⁻¹), halo filled.

Used to publish constant closure diffusivity/viscosity as an ordinary gridded output so
consumers can treat it exactly like any other diagnostic field.
"""
function fill_field_const(grid, value::Real)
    f = Field{Center, Center, Center}(grid)
    f .= value
    return f
end

"""
    closure_diffusivity_constants(model) -> Tuple{Union{Nothing, Real}, Union{Nothing, Real}}

Extract the scalar vertical diffusivity `κ` and viscosity `ν` actually used by the model's
closure, if they are constants.

Handles `ScalarDiffusivity` (scalar `κ`/`ν`); returns `(nothing, nothing)` for closures whose
mixing is a prognostic `Field`, which is handled by [`native_mixing_diagnostics`](@ref).
"""
function closure_diffusivity_constants(model)
    hasproperty(model, :closure) || return (nothing, nothing)

    κ, ν = nothing, nothing
    # `model.closure` is a Tuple when several closures are supplied, but a single closure
    # object when the model normalises one (which is what `HydrostaticFreeSurfaceModel` produces).
    closures = model.closure isa Tuple ? model.closure : (model.closure,)
    for c in closures
        (c isa Tuple || c isa NamedTuple) && continue
        c isa Oceananigans.TurbulenceClosures.HorizontalScalarDiffusivity && continue
        if hasproperty(c, :background_κz) || hasproperty(c, :background_νz)
            k_raw = hasproperty(c, :background_κz) ? getproperty(c, :background_κz) : nothing
            n_raw = hasproperty(c, :background_νz) ? getproperty(c, :background_νz) : nothing
            κ_cand = isnothing(k_raw) ? nothing : scalar_or_constant(k_raw)
            ν_cand = isnothing(n_raw) ? nothing : scalar_or_constant(n_raw)
            !isnothing(κ_cand) && (κ = κ_cand)
            !isnothing(ν_cand) && (ν = ν_cand)
            continue
        end
        hasproperty(c, :κ) || continue
        hasproperty(c, :ν) || continue
        k_raw = getproperty(c, :κ)
        n_raw = getproperty(c, :ν)
        κ_cand = scalar_or_constant(k_raw)
        ν_cand = scalar_or_constant(n_raw)
        κ_cand === nothing && continue
        ν_cand === nothing && continue
        κ = κ_cand
        ν = ν_cand
    end
    return (κ, ν)
end

"""
    scalar_or_constant(x) -> Union{Nothing, Real}

Return `x` as a `Real` when it is a constant diffusivity/viscosity, or when it is a
`NamedTuple` (as `ClimateDataWrangler`/`ScalarDiffusivity` closures present mixing
coefficients) whose entries are all constants. Returns `nothing` when the coefficient is a
grid `Field`, i.e. genuinely spatially varying, since that case is published as a field
rather than a constant.
"""
function scalar_or_constant(x)
    x isa Real && return Float64(x)
    if x isa NamedTuple
        vals = collect(values(x))
        isempty(vals) && return nothing
        all(v -> v isa Real, vals) || return nothing
        return Float64(first(vals))
    end
    return nothing
end

"""
    closure_mixing_fields(model) -> Dict{Symbol, Any}

Every spatially varying mixing field the model's closure actually carries, keyed
by the closure's own field names: `:νₑ` for Smagorinsky-Lilly, `:κu`/`:κc`/`:κe`
for CATKE. Entries that are not grid `Field`s -- scalars, tuples of velocities,
private bookkeeping prefixed with `_` -- are skipped.
"""
function closure_mixing_fields(model)
    hasproperty(model, :closure_fields) || return Dict{Symbol, Any}()
    cfs = model.closure_fields isa Tuple ? model.closure_fields : (model.closure_fields,)
    out = Dict{Symbol, Any}()
    for cf in cfs
        isnothing(cf) && continue
        for name in propertynames(cf)
            startswith(String(name), "_") && continue
            val = getproperty(cf, name)
            val isa Field || continue
            out[name] = val
        end
    end
    return out
end

"""
    native_mixing_diagnostics(model) -> Dict{Symbol, Any}

Model-native vertical mixing fields promoted to `Field`s on the model's grid,
plus the constant background coefficients the closure applies.

Two sources are published, under their own names so neither hides the other:

- The spatially varying fields the closure carries in `model.closure_fields`,
  via [`closure_mixing_fields`](@ref): CATKE's momentum viscosity `:κu` and
  tracer diffusivity `:κc` (its TKE `:e` is a model tracer, archived with the
  tracers); Smagorinsky-Lilly's `:νₑ`. These are the quantities that actually
  enter the tendency equations.
- The constant background `:κ`/`:ν` of a `ScalarDiffusivity`-style closure, via
  [`closure_diffusivity_constants`](@ref), filled as uniform `Field`s.

A closure that exposes nothing usable yields an empty dictionary. Fields keep
their native staggering (CATKE's coefficients live on vertical faces), so a
consumer must read each field's location rather than assume the tracer grid.

# Inputs
- `model`: Oceananigans `AbstractModel` (e.g. `HydrostaticFreeSurfaceModel`).

# Outputs
- `Dict{Symbol, Any}`: closure field names mapped to grid `Field`s.
"""
function native_mixing_diagnostics(model)
    out = Dict{Symbol, Any}()
    grid = model.grid

    κ_val, ν_val = closure_diffusivity_constants(model)
    isnothing(κ_val) || (out[:κ] = fill_field_const(grid, κ_val))
    isnothing(ν_val) || (out[:ν] = fill_field_const(grid, ν_val))

    for (name, field) in closure_mixing_fields(model)
        out[name] = field
    end

    return out
end

# Reference seawater density and gravitational acceleration used to convert the
# potential-density gradient into buoyancy frequency: N² = ∂z b.
# (Buoyancy is defined as b = g * (ρ₀ - ρ) / ρ₀, so N² = ∂z b = -(g/ρ₀) ∂ρ/∂z.)
const g_ref = 9.80665  # m s⁻²

"""
    model_equation_of_state(model) -> Union{Nothing, BoussinesqEquationOfState}

Recover the Boussinesq equation of state the model is actually integrating with.

`HydrostaticFreeSurfaceModel` stores it at `model.buoyancy.formulation.equation_of_state`, where
the formulation is a `SeawaterBuoyancy`. Every model field that needs a density — `:ρ` and the
`:N2` derived from it — is therefore evaluated with exactly the EOS the physics used, rather
than a hard-coded polynomial that could drift away from it.

Returns `nothing` when the model carries no such formulation (e.g. a `ConstantBuoyancy`
diagnostic model), so callers can skip density diagnostics instead of guessing.
"""
function model_equation_of_state(model)
    hasproperty(model, :buoyancy) || return nothing
    buoyancy = model.buoyancy
    hasproperty(buoyancy, :formulation) || return nothing
    formulation = buoyancy.formulation
    hasproperty(formulation, :equation_of_state) || return nothing
    return formulation.equation_of_state
end

"""
    model_gravitational_acceleration(model) -> Float64

Gravitational acceleration the model is integrating with, taken from its buoyancy formulation
so the published N² is consistent with the dynamics. Falls back to [`g_ref`](@ref) only when
the model does not advertise one.
"""
function model_gravitational_acceleration(model)
    candidates = if hasproperty(model, :buoyancy)
        buoyancy = model.buoyancy
        (hasproperty(buoyancy, :gravitational_acceleration) ? buoyancy.gravitational_acceleration : nothing,
         hasproperty(buoyancy, :formulation) && hasproperty(buoyancy.formulation, :gravitational_acceleration) ?
             buoyancy.formulation.gravitational_acceleration : nothing,
         hasproperty(buoyancy, :formulation) && hasproperty(buoyancy.formulation, :g) ?
             buoyancy.formulation.g : nothing)
    else
        (nothing, nothing, nothing)
    end

    for candidate in candidates
        candidate isa Real && return Float64(candidate)
    end

    return g_ref
end

"""
    reference_density(model) -> Float64

Reference density ρ₀ used to scale the potential-density gradient into buoyancy frequency.
Prefers the equation of state's own `reference_density`; falls back to `1025.0` kg m⁻³.
"""
function reference_density(model)
    eos = model_equation_of_state(model)
    if !isnothing(eos) && hasproperty(eos, :reference_density)
        ρ₀ = eos.reference_density
        ρ₀ isa Real && return Float64(ρ₀)
    end
    return 1025.0
end

"""
    fill_seawater_density!(ρ_field, model)

Fill `ρ_field` with the in-situ seawater density (kg m⁻³) implied by the model's own `T`/`S`
tracers and its equation of state, evaluated on `ρ_field`'s own grid.

The polynomial is `SeawaterPolynomials.ρ(Θ, Sᴬ, Z, eos)` — the real implementation behind
the seawater-density polynomial. Note the argument order: conservative temperature `Θ` first, absolute
salinity `Sᴬ` second. Swapping them yields a plausible-looking but physically wrong density
(≈ 1004 kg m⁻³ for shelf conditions that should read ≈ 1027 kg m⁻³), so the order is fixed here
rather than inferred at each call site. Depth `Z` is taken from the grid's own vertical coordinate
nodes, consistent with the convention used by [`write_grid_coordinates`](@ref).

Halos are filled alongside the interior because `:N2` differentiates vertically and so reads one
column beyond the interior at the top and bottom. Two details matter here:

* The loop runs over the *data* axes, not `axes(ρ_field, k)`. `axes` on a `Field` reports the
  interior (`1:Nz`), so iterating it leaves the halo columns holding whatever `new_data`
  initialised them to; the vertical difference at the first and last interior cells then reads
  uninitialised memory and reports N² off by ~1000×.
* The depth index is *clamped* into `1:Nz` when sampling the vertical coordinate. `znode` is
  undefined outside the grid, and extrapolating there produced density values orders of magnitude
  off. Clamping makes the halo a constant extension of the nearest interior cell, so the boundary
  gradient collapses to zero instead of being garbage.

A tracer outside the polynomial's range (`-5 ≤ T ≤ 45` °C, `0 ≤ S ≤ 50`) or a non-finite
density is *not* replaced by the reference density: it is written as `NaN` and reported
with the count and first location, so a corrupted tracer stays visible instead of
acquiring a plausible-looking density.

The fill is always performed on the **host** and copied to the destination array, including on a
GPU run. Two reasons: the TEOS-10 polynomial carries a coefficient vector, so `eos` is not `isbits`
and cannot be captured inside a GPU kernel; and calling `ρ` elementwise over `T`/`S` scalar-indexes
device arrays, which CUDA disallows outright ("Scalar indexing is disallowed"). Since ρ is only
refreshed on the output schedule, the host round-trip is negligible next to a time step.
"""
function fill_seawater_density!(ρ_field, model)
    eos = model_equation_of_state(model)
    isnothing(eos) && return nothing

    T = model.tracers.T
    S = model.tracers.S

    grid = ρ_field.grid
    base_grid = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    cpu_grid = architecture(base_grid) isa GPU ? on_architecture(CPU(), base_grid) : base_grid
    Nz = base_grid.Nz

    data = ρ_field.data
    size(data) == size(T.data) == size(S.data) || error(
        "Seawater density field $(size(data)) does not align with the model tracers " *
        "(T=$(size(T.data)), S=$(size(S.data))).")

    # Transfer unconditionally: `on_architecture(CPU(), …)` is a no-op for host arrays,
    # and testing the destination with `isa CuArray` is not reliable because a `Field`'s
    # `.data` can be an OffsetArray *wrapping* the device buffer rather than a CuArray.
    T_in = on_architecture(CPU(), T.data)
    S_in = on_architecture(CPU(), S.data)

    # Halo cells of a freshly assembled model hold *uninitialised* memory, which is not
    # merely garbage: reading it and feeding it to the TEOS-10 polynomial can overflow to
    # Inf/NaN and then throw a `DomainError` from a `sqrt` of a huge negative discriminant,
    # or corrupt the interpreter outright. Neither is recoverable, and the halo is not
    # something the diagnostics need — they are read from the interior and the halo is
    # masked by the immersed boundary. So the buffer starts life filled with the equation
    # of state's reference density and only the interior is ever evaluated.
    host = OffsetArrays.OffsetArray(
        fill(Float64(eos.reference_density), size(data)), axes(data)
    )

    # Interior index range per dimension. `indices(field, k)` reports a Colon, so the
    # halo width is derived from the data axes against the underlying grid's interior
    # size; the halo is symmetric, so half the excess is the halo on each side.
    ax1, ax2, ax3 = axes(data, 1), axes(data, 2), axes(data, 3)
    Nx, Ny = base_grid.Nx, base_grid.Ny
    ix = (first(ax1) + (length(ax1) - Nx) ÷ 2) : (first(ax1) + (length(ax1) - Nx) ÷ 2 + Nx - 1)
    iy = (first(ax2) + (length(ax2) - Ny) ÷ 2) : (first(ax2) + (length(ax2) - Ny) ÷ 2 + Ny - 1)
    iz = (first(ax3) + (length(ax3) - Nz) ÷ 2) : (first(ax3) + (length(ax3) - Nz) ÷ 2 + Nz - 1)

    n_invalid = 0
    first_invalid = nothing
    @inbounds for k in iz, j in iy, i in ix
        k_phys = k - first(iz) + 1
        z = Float64(Oceananigans.Grids.znode(k_phys, cpu_grid, Center()))
        Ti = Float64(T_in[i, j, k])
        Si = Float64(S_in[i, j, k])

        in_range = isfinite(Ti) && isfinite(Si) &&
                   -5.0 <= Ti <= 45.0 && 0.0 <= Si <= 50.0
        value = in_range ? ρ(Ti, Si, z, eos) : NaN
        if !isfinite(value)
            # No substitution by the reference density: a value outside the
            # polynomial's range is archived as NaN so it is visible, and reported.
            n_invalid += 1
            if first_invalid === nothing
                first_invalid = (i = i, j = j, k = k_phys, T = Ti, S = Si)
            end
        end
        host[i, j, k] = isfinite(value) ? value : NaN
    end

    if n_invalid > 0
        @warn "Seawater density diagnostic: $(n_invalid) point(s) have out-of-range or " *
              "non-finite T/S and are archived as NaN. First at $(first_invalid)."
    end

    # Extrapolate bottom and top interior slices into vertical halos so centered
    # vertical derivatives near the seabed and surface remain continuous.
    k_bot = first(iz)
    k_top = last(iz)
    @inbounds for k in first(ax3):(k_bot - 1), j in iy, i in ix
        host[i, j, k] = host[i, j, k_bot]
    end
    @inbounds for k in (k_top + 1):last(ax3), j in iy, i in ix
        host[i, j, k] = host[i, j, k_top]
    end

    # Copy back in place so the caller's field object is updated, on CPU or device alike.
    copyto!(parent(data), parent(host))

    return ρ_field
end

"""
    native_stratification_diagnostics(model) -> Dict{Symbol, Any}

Model-native stratification and vorticity fields, ready to be written by a JLD2 writer.

* `:ρ` — in-situ seawater density (kg m⁻³) on the centre grid, from the model's own EOS.
* `:N2` — buoyancy frequency squared N² = −(g/ρ₀) ∂ρ/∂z (s⁻²), the scaled `∂z` operation
  on `:ρ`, using the model's own gravitational acceleration and reference density.
* `:ζ` — relative vertical vorticity ζ = ∂v/∂x − ∂u/∂y (s⁻¹), likewise on the centre grid.

These are `Field`/`AbstractOperation` objects that Oceananigans evaluates with the model's own
grid, stencils and stencilling, replacing the post-hoc finite-difference re-derivation
previously performed in the visualization layer.

`:ρ` is state derived from the prognostic tracers rather than a static field, so it must be
refreshed as the simulation advances. Call [`refresh_stratification_diagnostics!`](@ref) on each
tick of the output schedule; `setup_hydrodynamic_simulation` registers that as a callback, which
Oceananigans runs before the output writers on the same tick.

# Inputs
- `model`: Oceananigans `AbstractModel` carrying `T` and `S` tracers and `u`/`v` velocities.

# Outputs
- `Dict{Symbol, Any}`: keys `:ρ`, `:N2`, `:ζ` mapped to fields/operations. `:ρ` and `:N2` are
  omitted when the model carries no `T`/`S` tracers or no Boussinesq equation of state; `:ζ` is
  omitted when the model has no horizontal velocities.
"""
function native_stratification_diagnostics(model)
    out = Dict{Symbol, Any}()

    # Relative vertical vorticity ζ = ∂v/∂x − ∂u/∂y on the centre grid.
    # ∂x/∂y are the abstract operations exported by Oceananigans; the writer calls
    # `compute!` on them at each output time.
    if hasproperty(model, :velocities)
        u = model.velocities.u
        v = model.velocities.v
        out[:ζ] = ∂x(v) - ∂y(u)
    end

    # Seawater density and the stratification it implies. Both need the `T` and `S`
    # tracers plus the model's Boussinesq equation of state; without them there is no
    # physically meaningful density to publish, so the keys are omitted rather than
    # filled with a placeholder.
    #
    # NOTE: Native ρ/N² diagnostics are currently CPU-only because the TEOS-10 equation
    # of state is not isbits and cannot be called from GPU kernels. On GPU, skip these
    # diagnostics entirely (the GPU path has deeper stability issues in any case).
    if hasproperty(model, :tracers) && haskey(model.tracers, :T) && haskey(model.tracers, :S) &&
       !isnothing(model_equation_of_state(model)) &&
       !(architecture(model) isa GPU)
        cpu_model = on_architecture(CPU(), model)
        ρ_field_cpu = CenterField(cpu_model.grid)
        fill_seawater_density!(ρ_field_cpu, cpu_model)
        
        ρ_field = on_architecture(architecture(model), ρ_field_cpu)
        out[:ρ] = ρ_field

        # N² = ∂z b with buoyancy b = g (ρ₀ − ρ) / ρ₀, so N² = −(g/ρ₀) ∂ρ/∂z.
        # `∂z(ρ_field)` alone carries units of kg m⁻⁴, so the constant is applied here to
        # publish genuine buoyancy frequency in s⁻². Keeping it as a scalar-multiply
        # operation (rather than a pre-scaled Field) means the writer re-evaluates the whole
        # expression against the current ρ at every write.
        scale = -(model_gravitational_acceleration(model) / reference_density(model))
        out[:N2] = scale * ∂z(ρ_field)
    end

    return out
end

"""
    refresh_stratification_diagnostics!(out::Dict{Symbol, Any}, model)

Recompute the state-derived entries of [`native_stratification_diagnostics`](@ref) from the
model's current tracers, in place.

Only `:ρ` needs refreshing: `:N2` and `:ζ` are `∂z`/`∂x`/`∂y` operations over it or over the
velocities, and the output writer re-evaluates those with `compute!` at every write. A missing
`:ρ` (model without `T`/`S` or without an equation of state) is a no-op.
"""
function refresh_stratification_diagnostics!(out::Dict{Symbol, Any}, model)
    ρ_field = get(out, :ρ, nothing)
    isnothing(ρ_field) && return out

    # Native ρ/N² diagnostics are CPU-only (TEOS-10 not isbits). On GPU this callback
    # is a no-op since the keys were never added in native_stratification_diagnostics.
    architecture(model) isa GPU && return out

    cpu_model = on_architecture(CPU(), model)
    cpu_ρ = on_architecture(CPU(), ρ_field)
    fill_seawater_density!(cpu_ρ, cpu_model)
    
    copyto!(ρ_field.data, cpu_ρ.data)
    return out
end

"""
    write_grid_coordinates

Write the model's cell-centre geographic coordinates to a sidecar JLD2 file next to the
simulation output.

`write_grid_coordinates(model, output_path) -> String`

The main simulation file carries a `serialized/grid` entry, but deserialising it yields an
opaque `JLD2.ReconstructedStatic` rather than a usable `LatitudeLongitudeGrid`, because the
grid's type parameters cannot be resolved in the reading session. Anything that needs the
domain geometry — most importantly the Lagrangian flow interpolator — therefore reads these
plain vectors instead of attempting type reconstruction.

# Inputs
- `model`: Model whose grid coordinates are persisted.
- `output_path`: Path of the main simulation JLD2 file; the sidecar is derived from it.

# Outputs
- `String`: Path of the sidecar file written.

# Notes
Coordinates are geographic degrees for `lons`/`lats` and metres (negative down) for
`depths`, matching the conventions used throughout the package.
"""
function write_grid_coordinates(model, output_path::AbstractString; projection = nothing)
    base, _ = splitext(output_path)
    sidecar = string(base, "_grid.jld2")

    base_g = model.grid isa ImmersedBoundaryGrid ? model.grid.underlying_grid : model.grid
    cpu_g = architecture(base_g) isa GPU ? on_architecture(CPU(), base_g) : base_g

    lons, lats = _grid_interior_centres(cpu_g; projection = projection)
    depths = [Float64(Oceananigans.Grids.znode(k, cpu_g, Center())) for k in 1:cpu_g.Nz]
    halo = (Int(cpu_g.Hx), Int(cpu_g.Hy), Int(cpu_g.Hz))
    grid_size = (Int(cpu_g.Nx), Int(cpu_g.Ny), Int(cpu_g.Nz))

    jldopen(sidecar, "w") do file
        file["lons"] = lons
        file["lats"] = lats
        file["depths"] = depths
        file["halo"] = halo
        file["size"] = grid_size
    end

    return sidecar
end



"""
    setup_hydrodynamic_simulation(
        model;
        Δt::Real = 2minutes,
        stop_time::Real = 12hours,
        adaptive_time_step::Bool = false,
        target_cfl::Real = 0.2,
        max_Δt::Real = 12.0,
        min_Δt::Real = 5.0,
        cd_drag::Real = 2.5e-3,
        progress_schedule::Union{Real, Int} = 20,
        enable_output::Bool = true,
        output_dir::AbstractString = "../lakehouse/TethysFlow/outputs",
        output_filename::AbstractString = "nova_scotia_hydrodynamics.jld2",
        output_schedule::Union{Real, Int} = 100,
        overwrite_existing::Union{Nothing, Bool} = nothing,
        enable_checkpoint::Bool = true,
        checkpoint_dir::Union{Nothing, AbstractString} = nothing,
        checkpoint_prefix::AbstractString = "checkpoint_$(resolve_config_name())",
        checkpoint_schedule::Union{Nothing, Real, Int} = nothing,
        cleanup_checkpoints::Bool = true,
        pickup::Union{Bool, Symbol, String, Int} = :auto,
        watchdog::Bool = true,
        divergence_velocity_limit::Real = 20.0,
        max_current_speed::Union{Nothing, Real} = nothing
    )

Configure an Oceananigans `Simulation` with progress callbacks, CFL monitoring,
numerical stability watchdogs, periodic prognostic state checkpointing, and JLD2
output writers for background hydrodynamic fields.

# Mathematical Formulation & Time Integration
Advances discrete time \$t^{n+1} = t^n + \\Delta t\$ using fractional step or
multistage schemes subject to the CFL condition:
```math
\\text{CFL} = \\max \\left( \\frac{|u| \\Delta t}{\\Delta x},
\\frac{|v| \\Delta t}{\\Delta y} \\right) \\le C_{\\text{target}}
```

# Inputs
- `model`: Configured `HydrostaticFreeSurfaceModel`.
- `Δt::Real`: Initial numerical time step in seconds (default 2 minutes).
- `stop_time::Real`: Simulation duration in seconds (default 12 hours).
- `adaptive_time_step::Bool`: Whether to dynamically scale `Δt` based on CFL.
- `target_cfl::Real`: Target CFL number when `adaptive_time_step` is enabled.
- `max_Δt::Real`: Maximum allowed time step in seconds (default `12.0` to ensure
  high-order WENO stability across immersed step bathymetry).
- `min_Δt::Real`: Minimum allowed time step in seconds (default `5.0`; the TOML
  `min_dt_seconds` overrides it). If the controller cannot meet the CFL target above
  this floor, the run is pinned at the floor and warns; it aborts only when the CFL
  exceeds 1 even there.
- `cd_drag::Real`: The quadratic seabed friction coefficient the model applies as a
  `BulkDrag` bottom boundary condition (default `2.5e-3`). It is passed to the Courant
  estimator so that the step controller protects the drag the model actually has.
- `progress_schedule::Union{Real, Int}`: Logging frequency (iterations or seconds).
- `enable_output::Bool`: Whether to attach a JLD2 timeseries output writer.
- `output_dir::AbstractString`: Directory where outputs will be saved.
- `output_filename::AbstractString`: Output file name.
- `output_schedule::Union{Real, Int}`: Output saving frequency (iterations or seconds).
- `overwrite_existing::Union{Nothing, Bool}`: Whether to overwrite pre-existing output.
  When `nothing` (default) and `pickup` is active, automatically preserves and appends.
- `enable_checkpoint::Bool`: Whether to attach Oceananigans `Checkpointer`.
- `checkpoint_dir::Union{Nothing, AbstractString}`: Directory for checkpoint archives.
  Defaults to `joinpath(output_dir, "checkpoints")`.
- `checkpoint_prefix::AbstractString`: Checkpoint filename prefix (default `"checkpoint_\$(resolve_config_name())"`).
- `checkpoint_schedule::Union{Nothing, Real, Int}`: Checkpoint frequency (defaults to
  `output_schedule` if unspecified).
- `cleanup_checkpoints::Bool`: Automatically prune older intermediate checkpoints.
- `checkpoint_keep::Int`: Number of newest checkpoints to retain (default 3, <= 0 retains all).
- `pickup::Union{Bool, Symbol, String, Int}`: Checkpoint pickup specification.
  `:auto` (default) detects the latest existing checkpoint in `checkpoint_dir`.
- `watchdog::Bool`: Whether to attach a NaN/divergence early detection callback.
- `include_diagnostics::Bool`: Whether to include secondary diagnostic fields
  (mixing coefficients ν, κ, buoyancy frequency N², and vertical vorticity ζ) in
  the JLD2 output snapshots (default `true`). Set `false` to reduce file size.
- `divergence_velocity_limit::Real`: Maximum permissible fluid velocity threshold before
  raising divergence error (default 20.0 m/s).
- `max_current_speed::Union{Nothing, Real}`: Optional horizontal-speed warning
  threshold for the stability watchdog (default `nothing`, which keeps the 5 m/s
  warning). It is a warning level, never an abort: the abort threshold remains
  `divergence_velocity_limit`.

# Outputs
- `Simulation`: Ready-to-run Oceananigans simulation instance.

# References
- Ramadhan, A., et al. (2020). Oceananigans.jl: Fast and friendly geophysical
  fluid dynamics on GPUs. *Journal of Open Source Software*, 5(53), 2018.
"""
function setup_hydrodynamic_simulation(
    model;
    Δt::Real = 2minutes,
    stop_time::Real = 12hours,
    adaptive_time_step::Bool = false,
    target_cfl::Real = 0.2,
    max_Δt::Real = 12.0,
    min_Δt::Real = 5.0,
    cd_drag::Real = 2.5e-3,
    progress_schedule::Union{Real, Int} = 20,
    enable_output::Bool = true,
    output_path::AbstractString = joinpath("..", "lakehouse", "TethysFlow", "outputs", "nova_scotia_hydrodynamics.jld2"),
    output_schedule::Union{Real, Int} = 100,
    include_diagnostics::Bool = true,
    overwrite_existing::Union{Nothing, Bool} = nothing,
    enable_checkpoint::Bool = true,
    checkpoint_dir::Union{Nothing, AbstractString} = nothing,
    checkpoint_prefix::AbstractString = "checkpoint_$(resolve_config_name())",
    checkpoint_schedule::Union{Nothing, Real, Int} = nothing,
    cleanup_checkpoints::Bool = true,
    checkpoint_keep::Int = 3,
    pickup::Union{Bool, Symbol, String, Int} = :auto,
    watchdog::Bool = true,
    divergence_velocity_limit::Real = 20.0,
    max_current_speed::Union{Nothing, Real} = nothing,
    target_wave_cfl::Real = 0.5,
    projection = nothing
)
    enable_output && mkpath(dirname(output_path))
    full_output_path = output_path

    # Resolve checkpoint directory
    cp_dir = if isnothing(checkpoint_dir) || isempty(checkpoint_dir)
        joinpath(dirname(output_path), "checkpoints")
    else
        String(checkpoint_dir)
    end
    if enable_checkpoint
        mkpath(cp_dir)
    end

    resolved_cp_prefix = if isempty(strip(checkpoint_prefix)) || checkpoint_prefix == "checkpoint"
        "checkpoint_$(resolve_config_name())"
    else
        String(checkpoint_prefix)
    end

    latest_cp = find_latest_checkpoint(cp_dir, prefix = resolved_cp_prefix)

    # Determine resolved pickup target
    resolved_pickup = if pickup === :auto
        if !isnothing(latest_cp)
            m_dim = size(model.velocities.u.data)
            g = model.grid
            base_g = hasproperty(g, :underlying_grid) ? g.underlying_grid : g
            m_halos = (base_g.Hx, base_g.Hy, base_g.Hz)
            if verify_checkpoint_compatibility(
                latest_cp,
                m_dim;
                divergence_velocity_limit = divergence_velocity_limit,
                halos = m_halos
            )
                @info "Detected existing hydrodynamic checkpoint for pickup: $(latest_cp)"
                latest_cp
            else
                false
            end
        else
            false
        end
    else
        pickup
    end

    # Sea ice is not part of the Oceananigans checkpoint: `h_ice` lives outside the
    # model fields, so a restarted run begins with zero ice. The bookkeeping clock is
    # still synchronised with the checkpoint time, so the first thermodynamic update
    # integrates one callback interval rather than the whole elapsed run.
    if haskey(_MODEL_SEA_ICE, model)
        sea_ice_state = _MODEL_SEA_ICE[model]
        pickup_file = if resolved_pickup isa AbstractString && isfile(resolved_pickup)
            resolved_pickup
        elseif resolved_pickup === true && !isnothing(latest_cp)
            latest_cp
        else
            nothing
        end
        if !isnothing(pickup_file)
            sea_ice_state.last_update_time = inspect_hydrodynamic_checkpoint(pickup_file).time
        end
    end

    # Determine whether to overwrite or append to existing diagnostic output file
    resolved_overwrite = if !isnothing(overwrite_existing)
        overwrite_existing
    elseif resolved_pickup != false && isfile(full_output_path)
        @info "Resuming simulation: appending to existing timeseries at $(full_output_path)."
        false
    else
        true
    end

    sim = Simulation(model, Δt = Δt, stop_time = stop_time)

    # Precompute static grid metrics and coordinates once on the host so per-step callbacks
    # (`adapt_fn`, `progress_fn`, `stability_check`) never copy grid arrays from GPU to CPU.
    base_g_cached = model.grid isa ImmersedBoundaryGrid ? model.grid.underlying_grid : model.grid
    dx_cached = try _horizontal_spacing(base_g_cached, :x) catch; nothing end
    dy_cached = try _horizontal_spacing(base_g_cached, :y) catch; nothing end
    dz_cached = try min_vertical_spacing(base_g_cached) catch; nothing end
    dz_vec_cached = try
        if hasproperty(base_g_cached, :z) && hasproperty(base_g_cached.z, :Δᵃᵃᶜ) &&
           base_g_cached.z.Δᵃᵃᶜ isa AbstractArray
            collect(Float64, _interior_1d(to_cpu_offset_array(base_g_cached.z.Δᵃᵃᶜ), base_g_cached))
        else
            nothing
        end
    catch
        nothing
    end
    seabed_k_mask_cached = try _seabed_bearing_layers(model.grid, base_g_cached) catch; nothing end
    c_wave_cached = try
        z_faces_max = if hasproperty(base_g_cached, :z) && hasproperty(base_g_cached.z, :cᵃᵃᶠ)
            zc = _interior_1d(to_cpu_offset_array(base_g_cached.z.cᵃᵃᶠ), base_g_cached)
            maximum(abs, collect(Float64, zc))
        else
            abs(Float64(base_g_cached.Lz))
        end
        sqrt(9.80665 * z_faces_max)
    catch
        nothing
    end
    coords_cached = try extract_grid_coordinates(model.grid) catch; nothing end
    planar_cached = _planar_grid(model)

    # Progress reporting callback
    prog_sched = if progress_schedule isa Int
        IterationInterval(progress_schedule)
    else
        TimeInterval(progress_schedule)
    end

    # Copy to host only when locating 3D peak indices; GPUArrays.findmax fails on CUDA SubArrays.
    _findmax_abs(arr) = findmax(abs, arr isa Array ? arr : Array(arr))

    progress_fn(s) = begin
        u_max = maximum(abs, interior(s.model.velocities.u))
        v_max = maximum(abs, interior(s.model.velocities.v))
        w_dev = interior(s.model.velocities.w)
        w_max, loc_w = _findmax_abs(w_dev)
        w_face_max = collect(Float64, vec(maximum(abs, w_dev; dims = (1, 2))))
        w_loc_txt = try
            lon_w, lat_w, dep_w = velocity_peak_location(s, loc_w; coords = coords_cached)
            " (at $(format_geographic_location(lon_w, lat_w, dep_w; planar = planar_cached)))"
        catch
            ""
        end
        metrics = try
            dx_m = isnothing(dx_cached) ? _horizontal_spacing(base_g_cached, :x) : dx_cached
            dy_m = isnothing(dy_cached) ? _horizontal_spacing(base_g_cached, :y) : dy_cached
            dz_min = isnothing(dz_cached) ? min_vertical_spacing(base_g_cached) : dz_cached
            cflz_val = 0.0
            if !isnothing(dz_vec_cached) && length(dz_vec_cached) >= base_g_cached.Nz &&
               length(w_face_max) >= base_g_cached.Nz + 1
                @inbounds for k in 1:base_g_cached.Nz
                    dz_k = Float64(dz_vec_cached[k])
                    w_k = max(w_face_max[k], w_face_max[k + 1])
                    cflz_val = max(cflz_val, (w_k * s.Δt) / max(1.0, dz_k))
                end
            else
                cflz_val = (w_max * s.Δt) / max(1.0, dz_min)
            end
            (dx_m = dx_m,
             dy_m = dy_m,
             dz_m = dz_min,
             cflx = (u_max * s.Δt) / max(1.0, dx_m),
             cfly = (v_max * s.Δt) / max(1.0, dy_m),
             cflz = cflz_val)
        catch
            nothing
        end
        cfl_val = compute_advective_cfl(
            s.model, s.Δt;
            cd_drag = cd_drag,
            dx_approx = dx_cached,
            dy_approx = dy_cached,
            dz_approx = dz_cached,
            dz_vec = dz_vec_cached,
            seabed_k_mask = seabed_k_mask_cached
        )
        # Free-surface excursion, in metres. A barotropic acceleration shows up here first:
        # if eta grows without bound the barotropic velocity follows, and the divergence
        # watchdog (which only inspects u and v) reports the consequence, not the cause.
        eta_txt = try
            if hasproperty(s.model, :free_surface)
                fs = s.model.free_surface
                η_field = hasproperty(fs, :displacement) ? fs.displacement :
                          hasproperty(fs, :η) ? fs.η : nothing
                if η_field !== nothing
                    " | η: $(round(minimum(interior(η_field)), digits=3))..$(round(maximum(interior(η_field)), digits=3)) m"
                else
                    ""
                end
            else
                ""
            end
        catch
            ""
        end
        metrics_txt = isnothing(metrics) ? "" :
            " | Δx=$(round(metrics.dx_m, digits=1)) Δy=$(round(metrics.dy_m, digits=1)) " *
            "Δz=$(round(metrics.dz_m, digits=2)) m (x=$(round(metrics.cflx, digits=3)), " *
            "y=$(round(metrics.cfly, digits=3)), z=$(round(metrics.cflz, digits=3)))"
        @info(
            "Iter: $(iteration(s)) | Time: $(prettytime(s)) | " *
            "Δt: $(round(s.Δt, digits=1))s | max(|u|): $(round(u_max, digits=4)) m/s | " *
            "max(|v|): $(round(v_max, digits=4)) m/s | " *
            "max(|w|): $(round(w_max, digits=4)) m/s$(w_loc_txt) | " *
            "CFL: $(round(cfl_val, digits=3))" * metrics_txt * eta_txt
        )
    end
    sim.callbacks[:progress] = Callback(progress_fn, prog_sched)

    # Adaptive time step management
    #
    # This is deliberately NOT Oceananigans' `TimeStepWizard`. The wizard derives its Courant
    # number from the horizontal grid metrics alone, and on this model that is blind to the
    # direction that actually limits the step.
    #
    # Concretely, on the snowcrab configuration the wizard reported a horizontal CFL of about
    # 0.026 (u = 3.85 m/s, dt = 26.4 s, dx ~ 3.9 km) against a target of 0.2, and therefore
    # INCREASED dt from 18.0 s to 26.4 s -- while the true stability was being violated in the
    # vertical, where max(|w|) = 2.4 m/s across a 10 m surface cell gives a Courant number near
    # 6. Growing dt in the face of that is what let max(|u|) climb to the 20 m/s watchdog, and
    # max(|w|) reach 7 m/s, which no ocean flow produces.
    #
    # `compute_advective_cfl` already computes the correct three-directional maximum, including
    # the smallest vertical cell, so the controller below drives dt from that instead. It runs
    # every iteration rather than every 5, and is allowed to halve dt in a single step: the
    # growth being controlled is exponential, so a controller limited to a 0.5x change every
    # fifth iteration cannot catch up once it starts falling behind.
    last_uv_cache = Ref((0.0, 0.0, -1))
    clamp_warned = Ref(false)
    if adaptive_time_step
        adapt_fn = function (s)
            cfl, u_max_cfl, v_max_cfl = _compute_advective_cfl_with_uv(
                s.model, s.Δt;
                cd_drag = cd_drag,
                dx_approx = dx_cached,
                dy_approx = dy_cached,
                dz_approx = dz_cached,
                dz_vec = dz_vec_cached,
                seabed_k_mask = seabed_k_mask_cached
            )
            last_uv_cache[] = (u_max_cfl, v_max_cfl, iteration(s))
            isfinite(cfl) || error(
                "Non-finite advective CFL ($(cfl)) encountered at t=$(s.model.clock.time) s."
            )
            dt_min = Float64(min_Δt)
            dt_max = Float64(max_Δt)
            if cfl > 0.0
                # Scale toward target_cfl, capped at 0.5x..2.0x per step and bounded by
                # [min_Δt, max_Δt]. `cfl` is the true maximum Courant number (advection,
                # vertical motion and seabed drag), so a CFL above 1 even at min_Δt is a
                # genuine stability failure rather than a target miss.
                cfl_at_min = cfl * (dt_min / s.Δt)
                if cfl_at_min > 1.0
                    error(
                        "Adaptive time step violated CFL at min_Δt=$(dt_min) s " *
                        "(CFL=$(round(cfl_at_min, sigdigits = 4)))."
                    )
                end
                Δt_old = s.Δt
                scaled_dt = Δt_old * (target_cfl / cfl)
                step_dt = min(2.0 * Δt_old, max(0.5 * Δt_old, scaled_dt))
                s.Δt = max(dt_min, min(dt_max, step_dt))
                if s.Δt > step_dt
                    # The floor raised Δt above what the CFL asked for. Warn once per
                    # pinned episode when the achieved CFL is still above the target,
                    # instead of silently integrating at the floor.
                    cfl_now = cfl * (s.Δt / Δt_old)
                    if cfl_now > Float64(target_cfl) && !clamp_warned[]
                        @warn "Adaptive time step is pinned at min_Δt=$(dt_min) s " *
                              "(CFL=$(round(cfl_now, sigdigits = 4)) > target " *
                              "$(target_cfl)); the flow needs a smaller step than the floor allows."
                        clamp_warned[] = true
                    end
                else
                    clamp_warned[] = false
                end
            else
                # Zero-flow state: allow Δt to ramp smoothly up to dt_max.
                s.Δt = max(dt_min, min(dt_max, 2.0 * s.Δt))
            end

            # Barotropic wave CFL guard: split-explicit free surface integrates each
            # barotropic substep at Δτ = fractional_step_size * Δt across 2D (Δx, Δy).
            if !isnothing(c_wave_cached) && !isnothing(dx_cached) &&
               c_wave_cached > 0.0 &&
               s.model.free_surface isa
               Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurface
                substepping = s.model.free_surface.substepping
                cfl_wave = _barotropic_wave_cfl(
                    c_wave_cached, s.Δt, substepping, dx_cached, dy_cached
                )
                if cfl_wave > Float64(target_wave_cfl)
                    cfl_wave_min = _barotropic_wave_cfl(
                        c_wave_cached, dt_min, substepping, dx_cached, dy_cached
                    )
                    if cfl_wave_min > 0.9
                        error(
                            "Barotropic gravity-wave CFL violated at min_Δt=$(dt_min) s " *
                            "(CFL_wave=$(round(cfl_wave_min, sigdigits = 4)))."
                        )
                    end
                    wave_dt = s.Δt * (Float64(target_wave_cfl) / cfl_wave)
                    s.Δt = max(dt_min, min(s.Δt, wave_dt))
                end
            end
            return nothing
        end
        sim.callbacks[:wizard] = Callback(adapt_fn, IterationInterval(1))
    end

    # Numerical stability watchdog callback
    if watchdog
        stability_check(s) = begin
            u_int = interior(s.model.velocities.u)
            v_int = interior(s.model.velocities.v)
            cached = last_uv_cache[]
            u_max, v_max = if cached[3] == iteration(s)
                (cached[1], cached[2])
            else
                (Float64(maximum(abs, u_int)), Float64(maximum(abs, v_int)))
            end
            spd_max = max(u_max, v_max)
            warn_limit = isnothing(max_current_speed) ? 5.0 : Float64(max_current_speed)
            # Only allocate / locate the 3D peak index when a threshold or NaN is triggered.
            if isnan(spd_max) || isinf(spd_max) || spd_max > warn_limit || spd_max > divergence_velocity_limit
                loc = if u_max >= v_max || isnan(u_max)
                    _findmax_abs(u_int)[2]
                else
                    _findmax_abs(v_int)[2]
                end
                if isnan(spd_max) || isinf(spd_max)
                    lon_loc, lat_loc, dep_loc = velocity_peak_location(s, loc; coords = coords_cached)
                    loc_str = format_geographic_location(lon_loc, lat_loc, dep_loc; planar = planar_cached)
                    error(
                        "Numerical divergence detected at iteration $(iteration(s)), " *
                        "time $(prettytime(s)). Velocity magnitude u_max = $(spd_max) m/s " *
                        "(non-finite) at $(loc_str)."
                    )
                elseif spd_max > divergence_velocity_limit
                    lon_loc, lat_loc, dep_loc = velocity_peak_location(s, loc; coords = coords_cached)
                    loc_str = format_geographic_location(lon_loc, lat_loc, dep_loc; planar = planar_cached)
                    error(
                        "Velocity magnitude exceeded divergence_velocity_limit ($(divergence_velocity_limit) m/s): " *
                        "max(|u|,|v|) = $(round(spd_max, digits=2)) m/s at iteration $(iteration(s)) " *
                        "($(prettytime(s))), located at $(loc_str)."
                    )
                elseif spd_max > warn_limit && (iteration(s) % 50 == 0)
                    lon_loc, lat_loc, dep_loc = velocity_peak_location(s, loc; coords = coords_cached)
                    loc_str = format_geographic_location(lon_loc, lat_loc, dep_loc; planar = planar_cached)
                    @warn(
                        "Elevated interior velocity magnitude: max(|u|,|v|) = " *
                        "$(round(spd_max, digits=2)) m/s exceeds the warning threshold " *
                        "$(warn_limit) m/s at iteration $(iteration(s)) ($(prettytime(s))), " *
                        "located at $(loc_str)."
                    )
                end
            end
        end
        sim.callbacks[:watchdog] = Callback(stability_check, IterationInterval(50))
    end

    # Field output writing
    if enable_output
        outputs_dict = Dict{Symbol, Any}(
            :u => model.velocities.u,
            :v => model.velocities.v,
            :w => model.velocities.w
        )
        for tracer_name in keys(model.tracers)
            outputs_dict[tracer_name] = model.tracers[tracer_name]
        end
        if hasproperty(model, :free_surface) && hasproperty(model.free_surface, :η)
            outputs_dict[:η] = model.free_surface.η
        end

        if include_diagnostics
            # Model-native vertical mixing, published under the closure's own field
            # names at their native staggering (CATKE's coefficients are face fields).
            merge!(outputs_dict, native_mixing_diagnostics(model))

            # Model-native stratification (ρ, N²) and vorticity (ζ), evaluated by
            # Oceananigans on the model's own grid rather than re-derived downstream.
            strat_dict = native_stratification_diagnostics(model)
            merge!(outputs_dict, strat_dict)
        else
            strat_dict = Dict{Symbol, Any}()
        end

        make_out_sched() = output_schedule isa Int ?
            IterationInterval(output_schedule) : TimeInterval(output_schedule)

        # Construct independent schedule instances for the callback and JLD2Writer so
        # advancing one does not suppress the other.
        if include_diagnostics && haskey(strat_dict, :ρ)
            sim.callbacks[:stratification] = Callback(
                s -> refresh_stratification_diagnostics!(strat_dict, s.model),
                make_out_sched()
            )
        end

        writer = JLD2Writer(
            model,
            outputs_dict,
            filename = full_output_path,
            schedule = make_out_sched(),
            overwrite_files = resolved_overwrite
        )
        sim.output_writers[:fields] = writer

        # Persist the grid coordinate vectors as plain numeric arrays.
        #
        # The writer also stores a `serialized/grid` entry, but deserialising it yields an
        # opaque `JLD2.ReconstructedStatic` rather than a usable grid (the grid's type
        # parameters cannot be resolved in the reading session), so consumers such as
        # `create_flow_interpolator_from_jld2` cannot read coordinates off it. Writing the
        # vectors explicitly is version-independent and removes the dependency on JLD2 type
        # reconstruction entirely.
        write_grid_coordinates(model, full_output_path; projection = projection)
    end

    # Prognostic state checkpointing
    if enable_checkpoint
        cp_sched_val = (isnothing(checkpoint_schedule) ||
                        (checkpoint_schedule isa Real && checkpoint_schedule <= 0)) ?
            output_schedule : checkpoint_schedule

        # Each scheduled activity (output writer vs callback) requires its own schedule
        # instance. Oceananigans' `TimeInterval` is a mutable struct that tracks internal
        # actuation state (`actuations`). Sharing a single `TimeInterval` between a callback
        # and an output writer causes the callback (which executes first in `time_step!`)
        # to consume the actuation, advancing `next_actuation_time` into the next interval
        # and causing the output writer check to evaluate to false, suppressing checkpoints.
        make_cp_schedule() = if cp_sched_val isa Int
            IterationInterval(cp_sched_val)
        else
            TimeInterval(cp_sched_val)
        end

        checkpointer = Checkpointer(
            model,
            schedule = make_cp_schedule(),
            dir = cp_dir,
            prefix = resolved_cp_prefix,
            overwrite_files = true,
            cleanup = false
        )
        sim.output_writers[:checkpointer] = checkpointer

        effective_keep = checkpoint_keep > 0 ? checkpoint_keep : (cleanup_checkpoints ? 1 : 0)
        if effective_keep > 0
            prune_cb = Oceananigans.Callback(
                s -> prune_checkpoints!(cp_dir; prefix = resolved_cp_prefix, keep = effective_keep),
                make_cp_schedule()
            )
            sim.callbacks[:checkpoint_pruner] = prune_cb
        end
    end

    if haskey(_MODEL_BOUNDARY_UPDATERS, model)
        sim.model.clock.time > 0 && update_monthly_boundary_targets!(sim)
        sim.callbacks[:monthly_boundary_updater] = Oceananigans.Callback(
            update_monthly_boundary_targets!,
            TimeInterval(86400.0)
        )
    end

    if haskey(_MODEL_SEA_ICE, model)
        sim.callbacks[:sea_ice_updater] = Oceananigans.Callback(
            update_sea_ice!,
            TimeInterval(_SEA_ICE_UPDATE_INTERVAL)
        )
    end

    if haskey(_MODEL_OBS_UPDATERS, model)
        update_observation_nudging!(sim)
        sim.callbacks[:observation_nudging_updater] = Oceananigans.Callback(
            update_observation_nudging!,
            TimeInterval(86400.0)
        )
    end

    return sim
end

"""
    run_hydrodynamic_simulation!(
        simulation;
        pickup::Union{Bool, Symbol, String, Int} = :auto,
        checkpoint_at_end::Bool = true,
        verbose::Bool = true
    ) -> Simulation

Execute time integration of the ocean hydrodynamic simulation with error diagnostics,
automated checkpoint pickup, and graceful emergency checkpointing on interruption.

# Mathematical Formulation & Time Integration
Advances prognostic primitive equation variables:
```math
\\boldsymbol{q}^{n+1} = \\boldsymbol{q}^n + \\int_{t^n}^{t^{n+1}} \\mathcal{F}(\\boldsymbol{q}, t) \\, dt
```
When `pickup` is specified or auto-detected, restores prognostic state `q^k`
from discrete checkpoint iteration `k` without recomputing preceding time steps.

# Inputs
- `simulation::Simulation`: Oceananigans simulation to execute.
- `pickup::Union{Bool, Symbol, String, Int}`: Checkpoint pickup specification.
  - `:auto` (default): Picks up from latest checkpoint in `:checkpointer` if present.
  - `true`: Resumes from most recently modified checkpoint in `:checkpointer`.
  - `filepath::String`: Resumes from specified checkpoint archive path.
  - `false`: Integrates from model's current initialized state without checkpoint pickup.
- `checkpoint_at_end::Bool`: Automatically serialize final state upon stopping (default `true`).
- `verbose::Bool`: Whether to log progress, elapsed wall-clock time, and completion.

# Outputs
- `Simulation`: Completed or paused simulation instance.

# References
- Ramadhan, A., et al. (2020). *JOSS*, 5(53), 2018.
"""
function run_hydrodynamic_simulation!(
    simulation;
    pickup::Union{Bool, Symbol, String, Int} = :auto,
    checkpoint_at_end::Bool = true,
    verbose::Bool = true,
    divergence_velocity_limit::Real = 20.0
)
    # Resolve pickup target
    actual_pickup = if pickup === :auto
        if haskey(simulation.output_writers, :checkpointer)
            cp_writer = simulation.output_writers[:checkpointer]
            candidates = list_candidate_checkpoints(cp_writer.dir, prefix = cp_writer.prefix)
            m_dim = size(simulation.model.velocities.u.data)
            g = simulation.model.grid
            base_g = hasproperty(g, :underlying_grid) ? g.underlying_grid : g
            m_halos = (base_g.Hx, base_g.Hy, base_g.Hz)
            valid_cp = nothing
            for cp in candidates
                if verify_checkpoint_compatibility(
                    cp, m_dim; halos = m_halos, divergence_velocity_limit = divergence_velocity_limit
                )
                    valid_cp = cp
                    break
                else
                    @warn "Skipping invalid or incompatible candidate checkpoint: $(cp)"
                end
            end
            if !isnothing(valid_cp)
                @info "Picking up hydrodynamic simulation from validated checkpoint: $(valid_cp)"
                valid_cp
            else
                false
            end
        else
            false
        end
    else
        pickup
    end

    if verbose
        @info "Starting hydrodynamic simulation..."
        @info "Initial Δt: $(simulation.Δt) s, Stop time: $(prettytime(simulation.stop_time))"
        if actual_pickup != false
            @info "Pickup enabled: $(actual_pickup)"
        end
    end

    pickup_iter = if actual_pickup isa AbstractString
        m_pk = match(r"_iteration(\d+)\.jld2$", basename(actual_pickup))
        !isnothing(m_pk) ? something(tryparse(Int, m_pk.captures[1]), 0) : iteration(simulation)
    elseif actual_pickup === true
        # Resolve the latest checkpoint iteration so the emergency checkpoint guard is accurate.
        cp_writer = get(simulation.output_writers, :checkpointer, nothing)
        if !isnothing(cp_writer)
            latest_cp = find_latest_checkpoint(cp_writer.dir; prefix = cp_writer.prefix)
            if !isnothing(latest_cp)
                m_pk = match(r"_iteration(\d+)\.jld2$", basename(latest_cp))
                !isnothing(m_pk) ? something(tryparse(Int, m_pk.captures[1]), 0) : 0
            else
                iteration(simulation)
            end
        else
            iteration(simulation)
        end
    else
        iteration(simulation)
    end

    reclaim_gpu_memory!()
    start_wall_time = time()
    try
        run!(simulation; pickup = actual_pickup, checkpoint_at_end = checkpoint_at_end)
        flush_output_callback!(simulation)
        if haskey(simulation.callbacks, :checkpoint_pruner)
            simulation.callbacks[:checkpoint_pruner].func(simulation)
        end
    catch err
        try
            flush_output_callback!(simulation)
        catch
        end
        if err isa InterruptException
            @warn(
                "Hydrodynamic simulation interrupted at iteration $(iteration(simulation)), " *
                "time: $(prettytime(simulation))."
            )
            # Perform emergency state checkpoint if numerically stable
            if haskey(simulation.output_writers, :checkpointer)
                try
                    stable, max_spd = is_model_velocity_stable(
                        simulation.model;
                        divergence_velocity_limit = divergence_velocity_limit
                    )
                    if stable
                        checkpoint(simulation)
                        cp_w = simulation.output_writers[:checkpointer]
                        if haskey(simulation.callbacks, :checkpoint_pruner)
                            simulation.callbacks[:checkpoint_pruner].func(simulation)
                        end
                        @info "Emergency restart checkpoint safely saved to directory: $(cp_w.dir)"
                    else
                        @warn "Skipping emergency checkpoint: model velocity diverges ($(round(max_spd, digits=2)) m/s)."
                    end
                catch cp_err
                    @error "Failed to save emergency checkpoint during interruption: $(cp_err)"
                end
            end
            @info "Simulation state safely preserved on disk. Resume anytime with --restart."
            return simulation

        else
            @error(
                "Simulation failed at iteration $(iteration(simulation)), " *
                "time: $(prettytime(simulation))",
                exception = (err, catch_backtrace())
            )
            # Attempt emergency state serialization only if the run made meaningful progress
            # past pickup and remains numerically stable; do not prune earlier checkpoints.
            if haskey(simulation.output_writers, :checkpointer) &&
               iteration(simulation) > pickup_iter + 10
                try
                    stable, max_spd = is_model_velocity_stable(
                        simulation.model;
                        divergence_velocity_limit = divergence_velocity_limit
                    )
                    if stable
                        checkpoint(simulation)
                        cp_w = simulation.output_writers[:checkpointer]
                        @info "Emergency restart checkpoint safely saved to: $(cp_w.dir)"
                    end
                catch cp_err
                    @warn "Could not save emergency checkpoint on failure: $(cp_err)"
                end
            end
            rethrow(err)
        end
    end

    elapsed_time = time() - start_wall_time
    if verbose
        @info "Simulation completed successfully in $(round(elapsed_time, digits=2)) seconds."
    end
    return simulation
end

"""
    _interior_centers(raw, N, H; name = "field") -> Array{Float64}

Map an array as written by `JLD2Writer` onto the `N = (N_1, ..., N_D)` interior cell centres.

The stored length ``s_d`` along each dimension identifies the storage, given the interior
count ``N_d`` and the halo width ``H_d`` from the grid sidecar:

| ``s_d``             | storage                | operation                                     |
|:--------------------|:-----------------------|:----------------------------------------------|
| ``N_d``             | interior centres       | identity                                      |
| ``N_d + 1``         | interior faces         | ``\\phi^c_i = (\\phi^f_i + \\phi^f_{i+1}) / 2``     |
| ``N_d + 2H_d``      | centres with halo      | indices ``H_d + 1 : H_d + N_d``               |
| ``N_d + 2H_d + 1``  | faces with halo        | faces ``H_d + 1 : H_d + N_d + 1``, then average |

Assumes faces in a `Bounded` direction (``N_d + 1`` interior faces). A face-located field in a
`Periodic` direction has ``N_d`` faces and is indistinguishable from a centred field by shape;
it would be returned without the half-cell average.

# Inputs
- `raw::AbstractArray`: stored array, `ndims(raw) == D`.
- `N::NTuple{D, Int}`: interior cell counts.
- `H::NTuple{D, Int}`: halo widths.
- `name`: label used in the error message.

# Outputs
- `Array{Float64, D}` of size `N`. Throws if any ``s_d`` matches none of the rows above, rather
  than truncating to an arbitrary sub-block.
"""
function _interior_centers(raw::AbstractArray, N::NTuple{D, Int}, H::NTuple{D, Int};
                           name::AbstractString = "field") where {D}
    ndims(raw) == D || error(
        "$(name): stored array has $(ndims(raw)) dimension(s), expected $(D).")
    out = Float64.(raw)
    for d in 1:D
        s, n, h = size(out, d), N[d], H[d]
        out = if s == n
            out
        elseif s == n + 1
            0.5 .* (selectdim(out, d, 1:n) .+ selectdim(out, d, 2:(n + 1)))
        elseif h > 0 && s == n + 2h
            collect(selectdim(out, d, (h + 1):(h + n)))
        elseif h > 0 && s == n + 2h + 1
            0.5 .* (selectdim(out, d, (h + 1):(h + n)) .+
                    selectdim(out, d, (h + 2):(h + n + 1)))
        else
            error("$(name): stored size $(size(raw)) does not match interior $(N) with " *
                  "halo $(H) along dimension $(d) (length $(s); expected $(n), $(n + 1), " *
                  "$(n + 2h) or $(n + 2h + 1)). Check the grid sidecar against the archive.")
        end
    end
    return out
end

"""
    create_flow_interpolator_from_jld2(
        jld2_filepath::AbstractString;
        variables::Tuple = (:u, :v, :w, :T)
    )

Construct a high-performance 4D spatiotemporal interpolator function `(lon, lat, z, t)`
from saved Oceananigans JLD2 simulation outputs.

# Mathematical Formulation
Given discrete grid nodes \$(x_i, y_j, z_k)\$ and time levels \$t_m\$, queries at
arbitrary Lagrangian particle positions \$(\\lambda, \\phi, z, t)\$ are evaluated via
trilinear spatial interpolation followed by linear temporal interpolation:
```math
f(\\boldsymbol{x}, t) = (1 - \\theta) f(\\boldsymbol{x}, t_m) + \\theta f(\\boldsymbol{x}, t_{m+1})
```
where \$\\theta = (t - t_m) / (t_{m+1} - t_m)\$.

# Inputs
- `jld2_filepath::AbstractString`: Path to the simulation `.jld2` output file.
- `variables::Tuple`: Tuple of variable symbols to load (`:u, :v, :w, :T`).
- `t_window::Union{Nothing, Tuple{<:Real, <:Real}}`: Optional `(t_start, t_end)` in **seconds**
  restricting which snapshots are loaded. Queries outside the window are clamped to its edges.
  Particle tracking usually covers a small fraction of a long simulation (e.g. a 60-day larval
  window inside a 2-year run), and loading only that window is what keeps the interpolator within
  memory. `nothing` (the default) loads every snapshot.
- `max_snapshots::Union{Nothing, Integer}`: Optional hard cap on the number of snapshots retained,
  applied by evenly subsampling the selected window if the window still exceeds this many. A final
  backstop against running out of memory on a very long or very high-cadence record.
- `time_range_out::Union{Nothing, Vector{Float64}}`: Optional two-element output vector, resized to
  `[t_start, t_end]` (seconds) to report the span actually retained. Use this to size a run from the
  hydrodynamics rather than assuming a duration: queries outside the retained span are clamped to
  the edge snapshot, so tracking past `t_end` would integrate a frozen field.

# Outputs
- `Function`: Callable `(lon, lat, z, t) -> NamedTuple` returning interpolated field values.

# Memory
A production `snowcrab` simulation stores thousands of snapshots on a 345x245x20 grid. Materialising
all of them as `Float64` for `u, v, w, T` needs hundreds of gigabytes, so an unrestricted load
fails with `OutOfMemoryError` and the caller silently substitutes an analytical flow — which is a
scientifically wrong result, not a graceful degradation. Pass `t_window` (and/or `max_snapshots`) so
the resident set matches the part of the record actually being interrogated.

# Storage layout
Fields are written with halos and on the staggered C-grid. Each stored array is reduced to
interior cell centres by [`_interior_centers`](@ref), using the interior size and halo widths
from the `<base>_grid.jld2` sidecar.

# Multi-part runs
Parts are merged on the physical time axis `timeseries/t`. Where two parts carry the same time
(a seam, or a run restarted from t = 0), the snapshot from the most recently written part is
kept.

# References
- Marshall, J., et al. (1997). *J. Geophys. Res. Oceans*, 102(C3), 5753-5766.
"""
function create_flow_interpolator_from_jld2 end

"""
    resolve_hydro_model_paths(filepath::AbstractString) -> Vector{String}

Return every archive belonging to one simulation, in chronological part order.

A run that is extended appends to its existing archive: Oceananigans' `JLD2Writer`
(0.113) opens an existing file in append mode when `overwrite_files = false`, which
is the mode the pickup path uses, so the base file keeps growing rather than being
rewritten. Archives split into `_partN` files by the writer's file-splitting option,
or left by older runs, still exist on disk, so the parts are stitched together here
on read.

Naming is `<base>_partN.jld2`, ordered **numerically**. Sorting the suffixes as strings
would place `_part10` before `_part2`, and the resulting time axis would run backwards at
that point -- which looks like a corrupt simulation rather than a lexicographic slip.

The un-suffixed file is part 1. A run writes the plain `<base>.jld2` on its first invocation
and `_partN` files on each subsequent extension, so the resolver returns the base **and** the
parts. Treating the base as separate and returning only the parts would silently discard the
first increment of every extended run -- the commonest case, and the one a short run would
never reveal.

A run that was never extended has no `_part*` files, so the base is returned on its own.
That keeps every existing archive and every existing call site working unchanged.
"""
function resolve_hydro_model_paths(filepath::AbstractString)
    base, ext = splitext(filepath)
    isfile(filepath) || error("Simulation output file not found at: $(filepath)")
    dir = dirname(filepath)
    isdir(dir) || return [filepath]

    stem = basename(base)
    # Escape the stem before interpolating it into a pattern: a stem containing regex
    # metacharacters would otherwise match (or fail to match) the wrong files.
    esc = replace(stem, r"([\\^\$.|?*+()\[\]{}])" => s"\\\1")
    # `\$` is escaped because a bare `$` immediately before the closing quote is parsed as an
    # interpolation rather than as a regex anchor.
    pat = Regex("^" * esc * "_part([0-9]+)\$")

    # Parts live in a `parts/` subdirectory, not alongside the base archive. A long run can
    # accumulate a dozen multi-GB files, and interleaving them with the inputs, checkpoints
    # and figures makes the output directory hard to read and easy to copy by mistake.
    pdir = joinpath(dir, "parts")
    isdir(pdir) || return [filepath]

    parts = String[]
    for f in readdir(pdir; join = true)
        name, fext = splitext(f)
        fext == ext || continue
        # Match on the BASE NAME. The pattern is anchored with `^` to the stem, so testing it
        # against the full path -- which starts with the directory -- can never match, and the
        # resolver silently returned the single un-extended path instead of every part.
        m = match(pat, basename(name))
        m === nothing && continue
        push!(parts, f)
    end
    isempty(parts) && return [filepath]

    num = Dict(f => parse(Int, match(pat, basename(splitext(f)[1])).captures[1]) for f in parts)
    sort!(parts, by = f -> num[f])
    # The base file is the first increment; the parts follow it.
    all_parts = vcat([filepath], parts)
    println("Reassembling $(length(all_parts)) simulation part(s): " *
            join(basename.(all_parts), ", "))
    return all_parts
end

function create_flow_interpolator_from_jld2(
    jld2_filepath::AbstractString;
    variables::Tuple = (:u, :v, :w, :T),
    domain_lon::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    domain_lat::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    t_window::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    max_snapshots::Union{Nothing, Integer} = nothing,
    time_range_out::Union{Nothing, Vector{Float64}} = nothing
)
if !isfile(jld2_filepath)
        error("Simulation output file not found at: $(jld2_filepath)")
    end

    # An archive may be split into several files: the JLD2 writer's file-splitting
    # option renames the first part and continues in `_partN` files, and older runs left
    # them under `parts/`. Current runs append to one file (0.113's writer opens an
    # existing file in append mode when `overwrite_files = false`, which is what pickup
    # uses), but split archives still exist on disk. They are stitched here, in one
    # place, rather than in each reader that opens this file -- otherwise the
    # compatibility check and the time-span query would each describe part 1 alone.
    parts = resolve_hydro_model_paths(jld2_filepath)
    multi = length(parts) > 1

    # ---- Pass 1: the time axes of every part, and no field data.
    #
    # The combined axis must exist before any array is sized, for two reasons pulling the
    # same way: the window and the snapshot cap must be applied to the WHOLE run -- subsample
    # each part first and the concatenation has an unevenly spaced axis, which the
    # interpolator accepts silently -- and selection must stay ahead of allocation, which is
    # what bounds peak memory on a long run. Only `timeseries/t` and the key lists are read,
    # so this costs one pass of metadata rather than a pass over the fields.
    local part_keys = Vector{Vector{String}}(undef, length(parts))
    local part_times = Vector{Vector{Float64}}(undef, length(parts))
    for (pi, p) in enumerate(parts)
        jldopen(p, "r") do file
            haskey(file, "timeseries/u") || error(
                "JLD2 file $(p) is missing required 'timeseries/u' group.")
            g = file["timeseries/u"]
            ks = filter(k -> !isnothing(tryparse(Float64, k)), collect(keys(g)))
            isempty(ks) && error(
                "JLD2 timeseries 'timeseries/u' in $(p) contains no numeric time keys.")
            sort!(ks, by = k -> parse(Float64, k))
            # The snapshot KEYS are not times -- they are elapsed-second stamps written by the
            # checkpointer. The physical time of each snapshot lives in `timeseries/t`, and
            # selecting on the keys would select on checkpointer indices, so a `t_window` in
            # seconds would pick the wrong snapshots or none.
            t = if haskey(file, "timeseries/t")
                o = file["timeseries/t"]
                o isa JLD2.Group ? [Float64(o[k]) for k in ks] : collect(Float64, o)
            else
                [parse(Float64, k) for k in ks]
            end
            if length(t) != length(ks)
                error(
                    "JLD2 file $(p): 'timeseries/t' holds $(length(t)) time(s) but " *
                    "'timeseries/u' holds $(length(ks)) snapshot key(s). Refusing to " *
                    "truncate one to the other: the temporal axis would silently " *
                    "disagree with the fields it indexes."
                )
            end
            part_keys[pi] = ks
            part_times[pi] = t
        end
    end

    # Flatten to (part, index) pairs, ordered by TIME. Parts are written in order, but
    # sorting on the time value is what actually guarantees a monotonic axis.
    want_all = [(pi, k) for pi in eachindex(parts) for k in eachindex(part_keys[pi])]
    all_t = [part_times[pi][k] for (pi, k) in want_all]
    # Ties in time are ordered latest part first, so the de-duplication below keeps the
    # most recently written snapshot. At a true seam the two are the same state; after a
    # restart from t = 0 the later part is the one that ran to completion.
    perm = sortperm([(all_t[i], -want_all[i][1]) for i in eachindex(all_t)])
    want_all = want_all[perm]
    all_t = all_t[perm]

    # Drop repeated times. A part ends at the instant its successor resumes from, so a seam
    # can carry the same time twice; two snapshots at one instant give the temporal
    # interpolator a zero-length interval, which is a division by zero rather than a warning.
    uniq = trues(length(all_t))
    for i in 2:length(all_t)
        all_t[i] == all_t[i - 1] && (uniq[i] = false)
    end
    ndup = length(all_t) - sum(uniq)
    ndup > 0 && println("  dropped $(ndup) duplicate time(s) across parts " *
                        "(kept the most recently written part at each).")
    want_all = want_all[uniq]
    all_t = all_t[uniq]
    isempty(all_t) && error(
        "No time snapshots found across $(length(parts)) simulation part(s).")

    nt_total = length(all_t)
    t_lo, t_hi = all_t[1], all_t[end]

    keep = trues(nt_total)
    if !isnothing(t_window)
        lo, hi = Float64(t_window[1]), Float64(t_window[2])
        lo <= hi || throw(ArgumentError("t_window requires lo <= hi, got $(t_window)."))
        (hi >= t_lo && lo <= t_hi) || throw(ArgumentError(
            "Requested t_window=$(t_window) does not overlap available span ($t_lo, $t_hi)."
        ))
        keep .= (all_t .>= lo) .& (all_t .<= hi)
        if !any(keep)
            idx_hi = searchsortedfirst(all_t, lo)
            idx_lo = max(1, idx_hi - 1)
            keep[idx_lo] = true
            keep[min(nt_total, idx_hi)] = true
        end
    end

    selected = findall(keep)
    if !isnothing(max_snapshots) && max_snapshots > 0 && length(selected) > max_snapshots
        s2 = unique!(round.(Int, range(1, length(selected), length = max_snapshots)))
        selected = selected[s2]
    end
    isempty(selected) && error(
        "No snapshots retained from $(length(parts)) simulation part(s): the selection is " *
        "empty (t_window=$(t_window), max_snapshots=$(max_snapshots)).")

    want = want_all[selected]
    t_vec = all_t[selected]
    nt = length(want)
    if nt < nt_total || multi
        @info "create_flow_interpolator_from_jld2: retained $nt of $nt_total snapshots " *
              "from $(length(parts)) part(s) (t_window=$(t_window), " *
              "max_snapshots=$(max_snapshots)); covering " *
              "$(round(t_vec[1], digits=1)) .. $(round(t_vec[end], digits=1)) s " *
              "($(round((t_vec[end] - t_vec[1]) / 86400, digits=2)) days)"
    end
    if !isnothing(time_range_out)
        resize!(time_range_out, 2)
        time_range_out[1] = t_vec[1]
        time_range_out[2] = t_vec[end]
    end

    # Grid geometry comes from the sidecar written alongside the FIRST part, which holds plain
    # numeric vectors. `serialized/grid` is deliberately not read: deserialising it yields an
    # opaque `JLD2.ReconstructedStatic`, because the grid's type parameters cannot be
    # resolved in the reading session.
    first_part = parts[1]
    grid_path = string(first(splitext(first_part)), "_grid.jld2")
    coords = if isfile(grid_path)
        JLD2.jldopen(grid_path, "r") do cf
            raw_lons = cf["lons"]
            raw_lats = cf["lats"]
            if ndims(raw_lons) == 2
                max_lon_dev = maximum(abs.(raw_lons .- raw_lons[:, 1:1]))
                if max_lon_dev > 1e-6
                    throw(ArgumentError(
                        "2D JLD2 grid lons are not separable (max deviation $(max_lon_dev)); " *
                        "rotated or curvilinear grids are not supported by create_flow_interpolator_from_jld2"
                    ))
                end
            end
            if ndims(raw_lats) == 2
                max_lat_dev = maximum(abs.(raw_lats .- raw_lats[1:1, :]))
                if max_lat_dev > 1e-6
                    throw(ArgumentError(
                        "2D JLD2 grid lats are not separable (max deviation $(max_lat_dev)); " *
                        "rotated or curvilinear grids are not supported by create_flow_interpolator_from_jld2"
                    ))
                end
            end
            lons_1d = ndims(raw_lons) == 2 ?
                Float64.(raw_lons[:, 1]) : collect(Float64, raw_lons)
            lats_1d = ndims(raw_lats) == 2 ?
                Float64.(raw_lats[1, :]) : collect(Float64, raw_lats)
            (lons = lons_1d, lats = lats_1d,
             depths = collect(Float64, cf["depths"]),
             halo = Int.(collect(cf["halo"])), size = Int.(collect(cf["size"])))
        end
    else
        nothing
    end

    Nx = isnothing(coords) ? 0 : coords.size[1]
    Ny = isnothing(coords) ? 0 : coords.size[2]
    Nz = isnothing(coords) ? 0 : coords.size[3]
    Hx = isnothing(coords) ? 0 : coords.halo[1]
    Hy = isnothing(coords) ? 0 : coords.halo[2]
    Hz = isnothing(coords) ? 0 : coords.halo[3]
    if Nx == 0
        # No sidecar: halos are unknown and taken as zero. The interior size is read from a
        # cell-centred field when one exists, because `u` carries an extra x-face.
        jldopen(first_part, "r") do file
            key0 = part_keys[first(want)[1]][first(want)[2]]
            ref = haskey(file, "timeseries/T") ? "timeseries/T/$(key0)" :
                                                 "timeseries/u/$(key0)"
            s2 = size(file[ref])
            Nx, Ny, Nz = s2[1], s2[2], s2[3]
        end
    end

    # Every part must describe the SAME grid. Asserted rather than trusted: stitching two
    # different grids would either throw obscurely or, worse, interleave them into an array
    # that is internally consistent and physically meaningless. The comparison is between
    # STORED layouts (halo and staggering included), since that is what pass 2 reads;
    # comparing a stored shape with the interior size rejects every haloed archive.
    stored_layout(file, pi) = Tuple(
        haskey(file, "timeseries/$(v)") ? size(file["timeseries/$(v)/$(part_keys[pi][1])"]) :
                                          ()
        for v in ("u", "v", "w", "T"))
    ref_layout = jldopen(f -> stored_layout(f, 1), parts[1], "r")
    for (pi, p) in enumerate(parts)
        lay = pi == 1 ? ref_layout : jldopen(f -> stored_layout(f, pi), p, "r")
        lay == ref_layout || error(
            "Simulation part $(basename(p)) stores (u, v, w, T) with sizes $(lay) but " *
            "$(basename(parts[1])) stores $(ref_layout). Parts of one simulation must share " *
            "a grid; these cannot be stitched.")
    end
    NN = (Nx, Ny, Nz)
    HH = (Hx, Hy, Hz)

    lon_raw = if isnothing(coords)
        isnothing(domain_lon) && error(
            "No sidecar grid coordinates ($(grid_path)) and no `domain_lon` supplied. Pass " *
            "the configured study-domain range from the TOML `[domain]` section.")
        collect(range(Float64(domain_lon[1]), Float64(domain_lon[2]), length = Nx))
    else
        coords.lons
    end
    lat_raw = if isnothing(coords)
        isnothing(domain_lat) && error(
            "No sidecar grid coordinates ($(grid_path)) and no `domain_lat` supplied. Pass " *
            "the configured study-domain range from the TOML `[domain]` section.")
        collect(range(Float64(domain_lat[1]), Float64(domain_lat[2]), length = Ny))
    else
        coords.lats
    end
    dep_raw = isnothing(coords) ? collect(range(-1000.0, 0.0, length = Nz)) : coords.depths

    i_c = (1 + Hx):(Nx + Hx)
    j_c = (1 + Hy):(Ny + Hy)
    k_c = (1 + Hz):(Nz + Hz)
    lons_vec = length(lon_raw) >= (Nx + 2 * Hx) ? lon_raw[i_c] :
               (length(lon_raw) >= Nx ? lon_raw[1:Nx] :
                collect(range(first(lon_raw), last(lon_raw), length = Nx)))
    lats_vec = length(lat_raw) >= (Ny + 2 * Hy) ? lat_raw[j_c] :
               (length(lat_raw) >= Ny ? lat_raw[1:Ny] :
                collect(range(first(lat_raw), last(lat_raw), length = Ny)))
    deps_vec = length(dep_raw) >= (Nz + 2 * Hz) ? dep_raw[k_c] :
               (length(dep_raw) >= Nz ? dep_raw[1:Nz] :
                collect(range(first(dep_raw), last(dep_raw), length = Nz)))

    # ---- Pass 2: field data, one part at a time.
    #
    # Each part is opened once and only the selected snapshots are read from it, so a long run
    # never holds two parts' data resident at the same time.
    u_arr = Array{Float64}(undef, Nx, Ny, Nz, nt)
    v_arr = Array{Float64}(undef, Nx, Ny, Nz, nt)
    w_arr = Array{Float64}(undef, Nx, Ny, Nz, nt)
    T_arr = Array{Float64}(undef, Nx, Ny, Nz, nt)
    η_arr = Array{Float64}(undef, Nx, Ny, nt)
    have_eta = false

    for (m, (pi, k)) in enumerate(want)
        jldopen(parts[pi], "r") do file
            key = part_keys[pi][k]
            read3(v) = _interior_centers(file["timeseries/$(v)/$(key)"], NN, HH;
                                         name = "$(basename(parts[pi])):$(v)@$(key)")
            u_arr[:, :, :, m] = read3("u")
            v_arr[:, :, :, m] = read3("v")
            w_arr[:, :, :, m] = haskey(file, "timeseries/w") ? read3("w") : zeros(NN)
            T_arr[:, :, :, m] = haskey(file, "timeseries/T") ? read3("T") : zeros(NN)
            if haskey(file, "timeseries/η")
                have_eta = true
                raw_η = file["timeseries/η/$(key)"]
                # The free surface is a single z-level; drop that singleton dimension.
                if ndims(raw_η) == 3
                    size(raw_η, 3) == 1 || error(
                        "η@$(key): expected one vertical level, found size $(size(raw_η)).")
                    raw_η = raw_η[:, :, 1]
                end
                η_arr[:, :, m] = _interior_centers(raw_η, (Nx, Ny), (Hx, Hy);
                                                   name = "η@$(key)")
            end
        end
    end
    have_eta || (η_arr = Array{Float64}(undef, 0, 0, 0))
has_eta = have_eta
    sorted_keys = String[part_keys[pi][k] for (pi, k) in want]

    nx, ny, nz, nt = size(u_arr)

    @inline function _bracket_weight(vals::AbstractVector{<:Real}, x::Real)
        n = length(vals)
        n <= 1 && return (1, 0.0)
        xv = Float64(x)
        v1 = Float64(vals[1])
        vn = Float64(vals[n])
        xv <= v1 && return (1, 0.0)
        xv >= vn && return (n - 1, 1.0)
        raw = searchsortedlast(vals, xv)
        idx = ifelse(raw < 1, 1, ifelse(raw >= n, n - 1, raw))
        vi = Float64(vals[idx])
        denom = Float64(vals[idx + 1]) - vi
        w = denom != 0.0 ? (xv - vi) / denom : 0.0
        return (idx, ifelse(w < 0.0, 0.0, ifelse(w > 1.0, 1.0, w)))
    end

    function flow_interpolator(lon::Real, lat::Real, z::Real, t::Real)
        # Find spatial and temporal brackets with boundary-hold semantics
        i, sx = _bracket_weight(lons_vec, lon)
        j, sy = _bracket_weight(lats_vec, lat)
        k, sz = _bracket_weight(deps_vec, z)
        m, θ  = _bracket_weight(t_vec, t)

        function sample_at_time(arr, time_idx)
            i_next = nx > 1 ? i + 1 : i
            j_next = ny > 1 ? j + 1 : j
            k_next = nz > 1 ? k + 1 : k

            v000 = arr[i,      j,      k,      time_idx]
            v100 = arr[i_next, j,      k,      time_idx]
            v010 = arr[i,      j_next, k,      time_idx]
            v110 = arr[i_next, j_next, k,      time_idx]
            v001 = arr[i,      j,      k_next, time_idx]
            v101 = arr[i_next, j,      k_next, time_idx]
            v011 = arr[i,      j_next, k_next, time_idx]
            v111 = arr[i_next, j_next, k_next, time_idx]

            return (1.0 - sx) * (1.0 - sy) * (1.0 - sz) * v000 +
                   sx         * (1.0 - sy) * (1.0 - sz) * v100 +
                   (1.0 - sx) * sy         * (1.0 - sz) * v010 +
                   sx         * sy         * (1.0 - sz) * v110 +
                   (1.0 - sx) * (1.0 - sy) * sz         * v001 +
                   sx         * (1.0 - sy) * sz         * v101 +
                   (1.0 - sx) * sy         * sz         * v011 +
                   sx         * sy         * sz         * v111
        end

        function sample_eta_at_time(time_idx)
            i_next = nx > 1 ? i + 1 : i
            j_next = ny > 1 ? j + 1 : j
            e00 = η_arr[i,      j,      time_idx]
            e10 = η_arr[i_next, j,      time_idx]
            e01 = η_arr[i,      j_next, time_idx]
            e11 = η_arr[i_next, j_next, time_idx]
            return (1.0 - sx) * (1.0 - sy) * e00 +
                   sx         * (1.0 - sy) * e10 +
                   (1.0 - sx) * sy         * e01 +
                   sx         * sy         * e11
        end

        function interp(arr)
            val0 = sample_at_time(arr, m)
            if nt > 1 && θ > 0.0
                val1 = sample_at_time(arr, m + 1)
                return (1.0 - θ) * val0 + θ * val1
            else
                return val0
            end
        end

        function interp_eta()
            if !has_eta
                return 0.0
            end
            val0 = sample_eta_at_time(m)
            if nt > 1 && θ > 0.0
                val1 = sample_eta_at_time(m + 1)
                return (1.0 - θ) * val0 + θ * val1
            else
                return val0
            end
        end

        return (
            u = interp(u_arr),
            v = interp(v_arr),
            w = interp(w_arr),
            T = interp(T_arr),
            η = interp_eta()
        )
    end

    return flow_interpolator
end
