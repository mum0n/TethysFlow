"""
    tidal_forcing.jl

Tidal forcing recipes for the Oceananigans flow model.

The production tide enters through TPXO9 velocity harmonics, which `driver.jl`
reads directly and reduces to a compact `TidalCoefficientGrid` (see
`utils/tides.jl`). The harmonic and coefficient recipes that duplicated that path
here, the `resolve_tidal_forcing` selector that chose between them, and the
provenance table that selector consulted were dead code and have been removed.

What remains is `_tidal_forcing_analytic`, the spatially uniform fallback the
driver selects for `tides_source = "analytic"` or `"synthetic"`.

# Placement

Where a tidal signal enters the model is chosen by
`build_hydrodynamic_model(; tidal_placement)`:

- `:boundary` (the default) relaxes toward the tide at the open edges only, so
  the tide propagates inward as it does in the real field. This is the placement
  that matches how tide enters, and the one that avoids the resonance a
  domain-wide body forcing produced (8-13 m/s on the Scotian Shelf, with the
  watchdog tripped within six simulated hours).
- `:interior` applies a tidal body forcing across the domain. Only appropriate
  when the flow has no boundary constraint at all.
- `:both` applies both, and is only correct when they are different tides.
"""

# --- Analytic uniform sines (diagnostic/plumbing check only) ---
# Spatially uniform forcing (u_tide = 0.12 sin(...)) is resonant on shallow shelves
# and reaches 8-13 m/s on the Scotian Shelf; use only to verify boundary wiring.
function _tidal_forcing_analytic(;
    grid = nothing,
    projection = nothing,
    tides_source::Symbol = :tpxo9,
    constituents::Vector{Symbol} = [:M2, :S2],
    active_edges::Union{Nothing, Vector{Symbol}} = nothing,
    time_interval = nothing,
    tidal_u_amp::Real = 0.12,
    tidal_v_amp::Real = 0.08,
    s2_u_amp::Real = 0.05,
    s2_v_amp::Real = 0.03,
    verbose::Bool = true
)
    verbose && println("Tides: WARNING -- the analytic recipe is a spatially uniform " *
        "amplitude. It diverged on the Scotian Shelf (8-13 m/s, watchdog tripped within " *
        "6 simulated hours). Use it to test the plumbing, not to run physics.")

    omega_M2 = get_tidal_frequency(:M2)
    omega_S2 = get_tidal_frequency(:S2)
    u_m2 = Float64(tidal_u_amp)
    u_s2 = Float64(s2_u_amp)
    v_m2 = Float64(tidal_v_amp)
    v_s2 = Float64(s2_v_amp)
    u(x, y, z, t) = u_m2 * sin(omega_M2 * Float64(t)) + u_s2 * sin(omega_S2 * Float64(t))
    v(x, y, z, t) = v_m2 * cos(omega_M2 * Float64(t)) + v_s2 * cos(omega_S2 * Float64(t))
    return (u = u, v = v)
end
