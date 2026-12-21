"""
    shared_figures.jl

Shared figure utilities.

Helpers used by more than one figure family: the depth mask and the generic
multi-panel dashboard.
"""

using CairoMakie
import CairoMakie: record

"""
    mask_bathy!(mat::AbstractMatrix, bathy::AbstractMatrix, k::Int) -> AbstractMatrix

Mask matrix values below bathymetry (land cells) to NaN for transparent rendering.

A cell is masked when the seabed is at or above the rendered level or when the
seabed is unknown: a non-finite bathymetry carries no information about the water
column there, and drawing it unmasked would show water the run never had. The
same policy is used by the Zarr readers in `interactive_html.jl`.

# Inputs
- `mat`: Matrix to mask in-place
- `bathy`: Bathymetry matrix (same dimensions as mat), metres, negative in the ocean
- `k`: Vertical level index (unused but kept for API consistency)
- `z_val`: Depth of the rendered level in metres; positive (below the surface) and
  negative (signed z) forms are both accepted and normalized to signed z

# Outputs
- `mat`: Modified matrix with land cells set to NaN
"""
function mask_bathy!(mat::AbstractMatrix, bathy::AbstractMatrix, k::Int; z_val::Real = 0.0)
    nx, ny = size(mat)
    z_signed = z_val > 0 ? -Float64(z_val) : Float64(z_val)
    for i in 1:nx, j in 1:ny
        if !isfinite(bathy[i, j]) || bathy[i, j] >= z_signed
            mat[i, j] = NaN
        end
    end
    return mat
end

"""
    plot_multi_panel_dashboard(
        hydrodynamics::Any;
        trajectories::Union{Nothing, NamedTuple} = nothing,
        bathymetry::Union{Nothing, NamedTuple} = nothing,
        connectivity::Union{Nothing, NamedTuple} = nothing,
        time_seconds::Union{Nothing, Real} = nothing,
        time_index::Union{Nothing, Int} = 1,
        output_path::Union{Nothing, AbstractString} = "outputs/multi_panel_dashboard.png",
        title::Union{Nothing, AbstractString} = nothing
    ) -> Figure

Generate a 6-panel figure of hydrodynamic fields and Lagrangian particle diagnostics.

Panels:
1. Horizontal current speed (|u_h|) with vector field quiver overlay
2. Potential temperature (T) with isotherm contours
3. Vertical eddy diffusivity (κ_v) log-scale
4. Buoyancy frequency squared (N²) stratification
5. Vertical cross-section along central latitude (temperature)
6. Particle trajectories with stage coloration (if trajectories provided)

# Inputs
- `hydrodynamics`: JLD2 file, Zarr storage, model instance, or NamedTuple from `extract_hydrodynamic_dataset`
- `trajectories`: Optional Lagrangian tracking output from `track_larval_cohort`
- `bathymetry`: Optional bathymetry NamedTuple for background contours
- `connectivity`: Optional connectivity matrix from `compute_empirical_connectivity`
- `time_seconds`: Simulation time in seconds (nearest snapshot selected)
- `time_index`: Snapshot index (1-based, overrides `time_seconds`)
- `output_path`: Destination file path
- `title`: Optional custom title
- `domain_lon`, `domain_lat`: Optional exact map bounds; defaults to the data extent.

# Outputs
- `Figure`: CairoMakie figure with 6 panels and shared colorbars

# Notes
- Seafloor masking applied to all panels (values below bathymetry set to NaN)
- Cross-section panel uses central latitude of domain
- Particle panel shows all stages with developmental color mapping
"""
function plot_multi_panel_dashboard(
    hydrodynamics::Any;
    trajectories::Union{Nothing, NamedTuple} = nothing,
    bathymetry::Union{Nothing, NamedTuple} = nothing,
    connectivity::Union{Nothing, NamedTuple} = nothing,
    time_seconds::Union{Nothing, Real} = nothing,
    time_index::Union{Nothing, Int} = 1,
    output_path::Union{Nothing, AbstractString} = "outputs/multi_panel_dashboard.png",
    title::Union{Nothing, AbstractString} = nothing,
    domain_lon::Union{Nothing, Tuple{<:Real, <:Real}} = nothing,
    domain_lat::Union{Nothing, Tuple{<:Real, <:Real}} = nothing
)::Figure
    hydro = extract_hydrodynamic_dataset(hydrodynamics; time_seconds = time_seconds, time_index = time_index)
    lons = hydro.lons
    lats = hydro.lats
    depths = hydro.depths
    k_surf = argmin(abs.(depths))  # surface layer

    # The seabed, on the model's own grid, is what says where the sea floor is: it is
    # what decides which cells are land and which are water, and a bathymetry carried at
    # another resolution cannot index a model field. So the store's own seabed is used
    # when it has the field's shape, the caller's is the fallback, and a bathymetry of
    # either kind that does not match is ignored rather than applied.
    #
    # With neither, the panels are drawn unmasked. That is the honest rendering: the
    # alternative -- masking against a fabricated flat plane -- would invent a water
    # column that the run never had, and the panels that call `mask_bathy!` below would
    # fail on a missing mask instead of drawing what there is.
    bathy = resolve_bathymetry_for_plot(
        lons, lats;
        sources = (hydro.bathymetry,
                   hasproperty(bathymetry, :elevation) ? bathymetry.elevation : nothing),
        fallback = nothing)
    has_bathy = !isnothing(bathy) && size(bathy) == (length(lons), length(lats))

    t_hr = round(hydro.time_seconds / 3600.0, digits = 1)
    fig_title = isnothing(title) ?
        "Multi-Panel Hydrodynamic & Lagrangian Dashboard [t = $(t_hr) h]" : title

    fig = Figure(size = (1800, 1400), fontsize = 11)
    # Four columns per row: an axis, its colorbar, an axis, its colorbar. A colorbar
    # placed in the cell the next axis occupies is drawn on top of it, which is how the
    # temperature and stratification panels ended up hidden under a stack of colorbars.
    Label(fig[0, 1:4], fig_title, fontsize = 16, font = :bold)

    # Panel 1: Current Speed + Vectors
    ax1 = Axis(fig[1, 1], title = "Surface Current Speed |u_h| (cm/s)",
               xlabel = "Longitude (°E)", ylabel = "Latitude (°N)", aspect = DataAspect())
    speed_surf = Float64.(hydro.speed[:, :, k_surf] .* 100.0)
    has_bathy && mask_bathy!(speed_surf, bathy, k_surf; z_val = depths[k_surf])
    hm1 = heatmap!(
        ax1, lons, lats, speed_surf;
        colormap = :viridis,
        colorrange = _field_colorrange(speed_surf),
        nan_color = :transparent
    )
    # Arrows over the surface current. `quiver!` is deprecated in Makie in favour of
    # `arrows2d!`, and `arrowsize` in favour of `tipwidth`/`tiplength`; the advection
    # figure already draws its vectors that way, and a figure that warns is a figure
    # whose next failure is a warning nobody reads.
    q_pts = Point2f[]
    q_dirs = Vec2f[]
    u_surf = Float64.(hydro.u[:, :, k_surf]) .* 100.0
    v_surf = Float64.(hydro.v[:, :, k_surf]) .* 100.0
    if has_bathy
        mask_bathy!(u_surf, bathy, k_surf; z_val = depths[k_surf])
        mask_bathy!(v_surf, bathy, k_surf; z_val = depths[k_surf])
    end
    for j in 1:3:length(lats), i in 1:3:length(lons)
        uu = u_surf[i, j]
        vv = v_surf[i, j]
        (isfinite(uu) && isfinite(vv)) || continue
        push!(q_pts, Point2f(lons[i], lats[j]))
        push!(q_dirs, Vec2f(uu, vv))
    end
    if !isempty(q_pts)
        max_mag = maximum(d -> hypot(d[1], d[2]), q_dirs)
        if max_mag > 0.0f0
            span = max(abs(Float64(lons[end] - lons[1])), abs(Float64(lats[end] - lats[1])))
            scale = Float32((0.035 * span) / max_mag)
            q_dirs .= [Vec2f(d[1] * scale, d[2] * scale) for d in q_dirs]
        end
        if isdefined(Makie, :arrows2d!)
            arrows2d!(ax1, q_pts, q_dirs,
                      tipwidth = 6, tiplength = 10, lengthscale = 1.0,
                      tipcolor = :white, shaftcolor = :white)
        else
            arrows!(ax1, q_pts, q_dirs,
                    tipwidth = 6, tiplength = 10, lengthscale = 1.0,
                    tipcolor = :white, shaftcolor = :white)
        end
    end
    Colorbar(fig[1, 2], hm1, label = "cm/s", height = Relative(0.8))
    focus_on_domain!(ax1, lons, lats; domain_lon, domain_lat)

    # Panel 2: Temperature + Isotherms
    ax2 = Axis(fig[1, 3], title = "Surface Temperature (°C)",
               xlabel = "Longitude (°E)", ylabel = "Latitude (°N)", aspect = DataAspect())
    temp_surf = Float64.(hydro.temperature[:, :, k_surf])
    has_bathy && mask_bathy!(temp_surf, bathy, k_surf; z_val = depths[k_surf])
    hm2 = heatmap!(
        ax2, lons, lats, temp_surf;
        colormap = :thermal,
        colorrange = _field_colorrange(temp_surf),
        nan_color = :transparent
    )
    finite_temp = filter(isfinite, vec(temp_surf))
    if length(finite_temp) >= 2 && minimum(finite_temp) < maximum(finite_temp)
        contour!(ax2, lons, lats, temp_surf, levels = -2:1:20, color = :white, linewidth = 0.5)
    end
    Colorbar(fig[1, 4], hm2, label = "°C", height = Relative(0.8))
    focus_on_domain!(ax2, lons, lats; domain_lon, domain_lat)

    # Panel 3: Vertical Eddy Diffusivity (log scale)
    ax3 = Axis(fig[2, 1], title = "Vertical Eddy Diffusivity κ_v (log10, m²/s)",
               xlabel = "Longitude (°E)", ylabel = "Latitude (°N)", aspect = DataAspect())
    diff_surf = Float64.(hydro.diffusion[:, :, k_surf])
    has_bathy && mask_bathy!(diff_surf, bathy, k_surf; z_val = depths[k_surf])
    diff_log = log10.(ifelse.(diff_surf .> 0.0, diff_surf, NaN))
    hm3 = heatmap!(
        ax3, lons, lats, diff_log;
        colormap = :turbid,
        colorrange = _field_colorrange(diff_log),
        nan_color = :transparent
    )
    Colorbar(fig[2, 2], hm3, label = "log10(κ_v)", height = Relative(0.8))
    focus_on_domain!(ax3, lons, lats; domain_lon, domain_lat)

    # Panel 4: Stratification N²
    ax4 = Axis(fig[2, 3], title = "Buoyancy Frequency N² (10⁻⁴ s⁻²)",
               xlabel = "Longitude (°E)", ylabel = "Latitude (°N)", aspect = DataAspect())
    strat_surf = Float64.(hydro.stratification[:, :, k_surf] .* 10000.0)
    has_bathy && mask_bathy!(strat_surf, bathy, k_surf; z_val = depths[k_surf])
    hm4 = heatmap!(
        ax4, lons, lats, strat_surf;
        colormap = :ice,
        colorrange = _field_colorrange(strat_surf),
        nan_color = :transparent
    )
    Colorbar(fig[2, 4], hm4, label = "10⁻⁴ s⁻²", height = Relative(0.8))
    focus_on_domain!(ax4, lons, lats; domain_lon, domain_lat)

    # Panel 5: Vertical Cross-Section (Temperature)
    ax5 = Axis(fig[3, 1], title = "Temperature Cross-Section (Central Latitude)",
               xlabel = "Longitude (°E)", ylabel = "Depth (m)")
    j_mid = argmin(abs.(lats .- mean(lats)))
    nx, nz = length(lons), length(depths)
    sec_temp = zeros(Float64, nx, nz)
    b_section = has_bathy ? bathy[:, j_mid] : fill(NaN, nx)
    for i in 1:nx, k in 1:nz
        z_val = depths[k]
        b_val = b_section[i]
        if !isnan(b_val) && z_val < b_val
            sec_temp[i, k] = NaN
        else
            sec_temp[i, k] = hydro.temperature[i, j_mid, k]
        end
    end
    co5 = contourf!(ax5, lons, depths, sec_temp, colormap = :thermal, levels = 16)
    has_bathy && lines!(ax5, lons, b_section, color = :black, linewidth = 2.5)
    Colorbar(fig[3, 2], co5, label = "°C", height = Relative(0.8))
    # The cross-section runs along the configured domain when one was supplied.
    lon_bounds = isnothing(domain_lon) ? extrema(lons) : domain_lon
    CairoMakie.xlims!(ax5, lon_bounds...)

    # Panel 6: Particle Trajectories (if provided)
    if !isnothing(trajectories)
        ax6 = Axis(fig[3, 3:4], title = "Larval Trajectories (Stage Coloration)",
                   xlabel = "Longitude (°E)", ylabel = "Latitude (°N)", aspect = DataAspect())
        n_p, n_t = size(trajectories.lons)
        stage_colors = Dict(
            :zoea1 => :lightblue, :zoea2 => :dodgerblue, :megalopa => :orange,
            :instar1 => :green, :dead => :red, :settled => :purple
        )
        for p in 1:n_p
            if hasproperty(trajectories, :alive) && !isnothing(trajectories.alive)
                is_alive = ndims(trajectories.alive) == 1 ? trajectories.alive[p] : trajectories.alive[p, end]
                is_alive || continue
            end
            stage_final = trajectories.stages[p, end]
            col = get(stage_colors, stage_final, :gray)
            lines!(ax6, trajectories.lons[p, :], trajectories.lats[p, :],
                   color = (col, 0.6), linewidth = 1.5)
            scatter!(ax6, trajectories.lons[p, end], trajectories.lats[p, end],
                     color = col, markersize = 6, strokecolor = :white, strokewidth = 0.5)
        end
        # Bathymetry contours
        has_bathy && contour!(ax6, lons, lats, bathy, levels = [-200, -500, -1000, -2000],
                              color = :gray, linewidth = 0.8, linestyle = :dash)
    else
        # Fallback: Connectivity matrix if provided
        if !isnothing(connectivity)
            src_labels = string.(connectivity.source_labels)
            dst_labels = string.(connectivity.dest_labels)
            ax6 = Axis(
                fig[3, 3],
                title = "Regional Connectivity P_ij",
                xlabel = "Destination Stratum",
                ylabel = "Source Stratum",
                xticks = (1:length(src_labels), src_labels),
                yticks = (1:length(dst_labels), dst_labels)
            )
            hm6 = heatmap!(ax6, 1:length(src_labels), 1:length(dst_labels),
                          connectivity.matrix, colormap = :blues)
            Colorbar(fig[3, 4], hm6, label = "P_ij")
        else
            ax6 = Axis(fig[3, 3], title = "Surface Salinity (PSU)")
            sal_surf = Float64.(field_or_nan(hydro, :salinity)[:, :, k_surf])
            has_bathy && mask_bathy!(sal_surf, bathy, k_surf; z_val = depths[k_surf])
            hm6 = heatmap!(
                ax6, lons, lats, sal_surf;
                colormap = :haline,
                colorrange = _field_colorrange(sal_surf),
                nan_color = :transparent
            )
            Colorbar(fig[3, 4], hm6, label = "PSU", height = Relative(0.8))
            focus_on_domain!(ax6, lons, lats; domain_lon, domain_lat)
        end
    end
    if !isnothing(trajectories)
        focus_on_domain!(ax6, lons, lats; domain_lon, domain_lat)
    end

    if !isnothing(output_path)
        mkpath(dirname(output_path))
        save(output_path, fig)
    end

    return fig
end
