---
title: "TethysFlow.jl: A Regional Hydrodynamic Ocean Circulation Model and Historical Reanalysis Framework"
subtitle: "Physical formulation, GPU-accelerated Oceananigans implementation, observation assimilation, and Scotian Shelf validation"
author: "Jae S. Choi"
date: "December 2026"
abstract: |
  This manuscript documents the conceptual architecture, physical formulation, numerical discretization, forcing design, observation assimilation, and quantitative validation of the TethysFlow regional hydrodynamic circulation model, configured for the Scotian Shelf, southern Gulf of St. Lawrence, and southwestern Newfoundland continental margin. Built in Julia on the Oceananigans.jl GPU-accelerated hydrostatic finite-volume dynamical core and paired with the Tethys geospatial lakehouse, the model integrates the three-dimensional Boussinesq primitive equations at 2.0 km horizontal resolution on a shelf-aligned Lambert Conformal Conic grid with 32 stretched z-levels extending to 500 m depth. We couple coastal Jerlov Type III penetrative shortwave radiation, spatially varying ERA5 bulk air-sea fluxes, a 0-layer thermodynamic sea-ice parameterization, monthly GLORYS12V1 lateral sponge boundaries, boundary-only TPXO9 astronomical tides, and time-windowed gridded Optimal Interpolation assimilation of historical bottom-temperature and CTD profile archives, achieving a 1.00 °C bottom-temperature RMSE (r = 0.951, N = 2,104 subsampled; full daily archive N = 15,996: RMSE = 1.03 °C, r = 0.954, Bias = -0.34 °C) across the Scotian Shelf (assimilated fit, not an independent validation). Across the full 2020 annual cycle, the hindcast resolves a pronounced northeast-to-southwest benthic thermal gradient from Southern GSL (2.49 ± 3.27 °C, 78.8% <= 4 °C) and Misaine Bank (3.24 ± 1.60 °C, 79.5% <= 4 °C) through Sable Island Bank (7.28 ± 2.71 °C) to Emerald Basin (8.16 ± 2.45 °C) and Western / Browns Bank (9.14 ± 2.83 °C, 3.1% <= 4 °C), partitioning snow crab Crab Fishing Areas from cold N-ENS (4.02 ± 2.08 °C, 98.2% <= 7 °C) through transitional S-ENS (6.27 ± 2.25 °C, 64.0% <= 7 °C) to warm CFA 4X (8.30 ± 2.32 °C, 29.1% <= 7 °C).
bibliography: references.bib
papersize: letter
fontsize: 10pt
geometry: margin=2.0cm
header-includes:
  - \usepackage{etoolbox}
  - \usepackage{listings}
  - \AtBeginEnvironment{longtable}{\scriptsize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.15}}
  - \lstset{basicstyle=\ttfamily\scriptsize,breaklines=true,breakatwhitespace=false,columns=fullflexible,keepspaces=true,frame=none}
  - \setlength{\emergencystretch}{1.5em}
  - \sloppy
---

*Bedford Institute of Oceanography, Fisheries and Oceans Canada, Dartmouth, Nova Scotia, Canada. Contact: `choi.jae.seok@gmail.com`, ORCID: `0000-0003-3632-5723`. Code: [github.com/mum0n/TethysFlow](https://github.com/mum0n/TethysFlow). Interactive animation: [mum0n.github.io/TethysFlow](https://mum0n.github.io/TethysFlow/).*

# Introduction

Shelf circulation along the northwestern Atlantic continental margin (spanning the southwestern Newfoundland shelf, the southern Gulf of St. Lawrence, the Laurentian Channel, and the Scotian Shelf) governs regional heat and freshwater budgets, benthic thermal habitat, and the transport of planktonic and larval stages [@Smith_Schwing_1991; @Loder_et_al_1998]. The region sits at the confluence of two contrasting water masses: cold, relatively fresh subpolar waters exiting the Gulf of St. Lawrence through Cabot Strait and warm, saline Slope Water encroaching from the continental slope through deep cross-shelf channels and gullies [@Petrie_Drinkwater_1993; @Hannah_et_al_2001]. Beneath a seasonally varying surface mixed layer, a Cold Intermediate Layer (CIL; roughly $30$ to $100\ \text{m}$) insulates cold mid-depth waters from summer surface heating, while warmer Slope Water occupies deep shelf basins such as Emerald and LaHave Basins and the $450$ to $500\ \text{m}$ thalweg of the Laurentian Channel [@Brickman_et_al_2018]. Superimposed on this baroclinic structure are strong semidiurnal barotropic tides whose dissipation over shallow offshore banks (Sable, Banquereau, and Browns Banks) drives localized vertical mixing fronts [@Simpson_Hunter_1974; @Hannah_et_al_2001].

Global ocean reanalyses such as `GLORYS12V1` at $1/12^\circ$ ($\approx 6$ to $9\ \text{km}$ at mid-latitudes) [@Lellouche_et_al_2021] capture large-scale boundary water masses and low-frequency offshore forcing, yet they under-resolve narrow coastal currents, steep bank flanks, shelf-break bathymetric steps, and sub-mesoscale topographic steering. Conversely, legacy regional ocean models compiled in Fortran often impose substantial operational overhead when coupling geospatial data ingestion, automated provenance tracking, GPU acceleration, and downstream ecological or Lagrangian transport workflows.

To address both physical resolution and workflow reproducibility, regional shelf circulation is modeled here with `TethysFlow`, a Julia [@Bezanson_et_al_2017] circulation engine built on the `Oceananigans.jl` GPU-accelerated hydrostatic finite-volume dynamical core [@Ramadhan_et_al_2020] and paired with the `Tethys` geospatial data layer. Rather than treating data acquisition, coordinate reprojection, hydrodynamic integration, and output persistence as ad-hoc external scripts, `TethysFlow` organizes the modeling workflow into deterministic, provenance-tracked segments backed by a shared Lakehouse store. The configuration documented here resolves the three-dimensional seasonal circulation, bottom thermal regime, and tidal mixing structure of the Scotian Shelf and adjacent margins at $2.0\ \text{km}$ horizontal resolution on commodity GPU hardware, producing self-describing four-dimensional flow fields suitable for benthic habitat analysis and offline Lagrangian particle tracking.

# Methods

## Conceptual Overview and Model Structure

At its simplest, `TethysFlow` represents the coastal ocean as a three-dimensional box of seawater bounded below by real seafloor topography, above by a moving sea surface forced by atmospheric winds and heat exchange, and along its four open sides by external ocean currents, tides, temperature, and salinity. The workflow separates data preparation, physics integration, and output translation into five sequential stages:

```text
  [1. External Data & Projection (Tethys)]
       CHS/ETOPO bathymetry + ERA5 hourly weather + GLORYS12V1 monthly ocean + TPXO9 tides
                                      |
                                      v
  [2. Computational Box & Immersed Seabed]
       Rotated 2 km Lambert grid (576 x 448 x 32 cells, 0 to 500 m depth)
       Solid seafloor cells embedded directly inside the Cartesian box
                                      |
                                      v
  [3. Hydrostatic Ocean Dynamical Core (Oceananigans.jl on GPU)]
       Prognostic state: horizontal flow (u, v), sea level (eta), T, S, turbulence (e)
       Diagnostic state: vertical flow (w), density (TEOS-10), vertical mixing (CATKE)
                                      |
                                      v
  [4. Boundary Controls & Adaptive Time Stepper]
       4-edge radiation + 50 km quadratic sponge + boundary-only M2/S2/N2 tides
       Adaptive dt guarded by 3D advective, seabed-drag, and 2D gravity-wave CFL
                                      |
                                      v
  [5. Archiving & Geographic Reprojection]
       5-day JLD2 hydrodynamic checkpoints (u, v, eta, T, S, e); 3-hourly Zarr snapshots
       masked on native grid, rotated back to true East/North, and reprojected onto (lon, lat)
```

Every physical variable in the dynamical core is either *prognostic* (stepped forward in time from its governing conservation law) or *diagnostic* (recomputed algebraically at each step from the prognostic state). Variables are arranged on a staggered Arakawa C-grid so mass and tracer fluxes across cell walls remain locally conservative (Table 1).

| Variable | Symbol | Role | Grid Location | Physical Meaning & Units |
|:---|:---|:---|:---|:---|
| Along-shelf velocity | $u$ | Prognostic | $x$-faces | Horizontal flow along rotated shelf axis ($\text{m s}^{-1}$) |
| Cross-shelf velocity | $v$ | Prognostic | $y$-faces | Horizontal flow across shelf / shelf break ($\text{m s}^{-1}$) |
| Vertical velocity | $w$ | Diagnostic | $z$-faces | Upward/downward flow from incompressibility ($\text{m s}^{-1}$) |
| Free-surface height | $\eta$ | Prognostic (substepped) | Surface centers | Sea-surface displacement driving barotropic pressure ($\text{m}$) |
| Temperature | $T$ | Prognostic | Cell centers | Water temperature evolving under advection, mixing, air-sea flux ($^\circ\text{C}$) |
| Salinity | $S$ | Prognostic | Cell centers | Practical salinity evolving under advection, mixing, boundary inflow ($\text{PSU}$) |
| Turbulent kinetic energy | $e$ | Prognostic | Cell centers | Subgrid vertical turbulence intensity for `CATKE` ($\text{m}^2\,\text{s}^{-2}$) |
| Seawater density | $\rho$ | Diagnostic | Cell centers | Nonlinear TEOS-10 density $\rho(T, S, z)$ ($\text{kg m}^{-3}$) |

: Core prognostic and diagnostic state variables of the `TethysFlow` hydrodynamic model.

In operational terms, one baroclinic time step $\Delta t$ executes five sequential actions:

1. **Evaluate external forcing**: Sample hourly ERA5 surface wind stress and compute net air-sea heat flux interactively against the current surface temperature $T_s$; evaluate the instantaneous boundary tidal velocity from `M2`, `S2`, and `N2` harmonics; and apply daily-blended `GLORYS12V1` target profiles inside the lateral sponge band.
2. **Advance fast surface gravity waves**: Subcycle the depth-integrated barotropic flow and sea-surface height $\eta$ over the substepper's $32$ executed substeps ($45$ requested; Oceananigans trims the averaging kernel to its positive weights) so fast gravity waves ($\approx 70\ \text{m s}^{-1}$ in $500\ \text{m}$ water) remain stable without forcing the entire three-dimensional model to take tiny time steps.
3. **Compute three-dimensional tendencies**: Calculate hydrostatic pressure gradients from TEOS-10 density, rotated Coriolis deflection, fifth-order `WENO` advection of momentum and tracers, vertical turbulent mixing via `CATKE`, horizontal scalar diffusion, quadratic seabed friction, and open-boundary relaxation.
4. **Update prognostic fields and diagnose vertical motion**: Advance $(u, v, T, S, e)$ forward by $\Delta t$ using a quasi-second-order Adams-Bashforth scheme, then integrate horizontal divergence upward from the seafloor to obtain $w$.
5. **Adapt $\Delta t$ and persist output**: Recompute the next $\Delta t$ from the three numerical stability bounds (advection, seabed drag, and two-dimensional barotropic wave speed), check for numerical divergence, and write Zarr snapshots or JLD2 checkpoints on schedule.

## Domain, Coordinate Architecture, and Bathymetry

The computational framework supports both spherical geographic coordinates (`LatitudeLongitudeGrid`) and projected planar Cartesian coordinates (`RectilinearGrid` using Lambert Conformal Conic, UTM, Mercator, or local tangent-plane projections). For the Scotian Shelf production configuration (`configs/scotian_shelf.toml`), a rotated Lambert Conformal Conic projection [@Snyder_1987] is adopted, centered at $61.5^\circ\text{W}$, $45.95^\circ\text{N}$ with standard parallels at $42.5^\circ\text{N}$ and $48.5^\circ\text{N}$ and rotated $\theta_r = 24.5^\circ$ counter-clockwise from east. Aligning the computational $x$-axis with the northeast-southwest strike of the Nova Scotia coastline and the $200\ \text{m}$ shelf break reduces cross-grid numerical diffusion along the equatorward Nova Scotia Current [@Hannah_et_al_2001], simplifies along-shelf and cross-shelf section analysis, and minimizes inactive inland cells (Figure 1).

The horizontal domain spans $L_x = 1152.0\ \text{km}$ along-shelf by $L_y = 896.0\ \text{km}$ cross-shelf at an isotropic horizontal grid spacing of $\Delta x = \Delta y = 2.0\ \text{km}$ ($N_x \times N_y = 576 \times 448$ interior cells; Table 2). Both horizontal dimensions are divisible by $64$ to maintain regular GPU thread-block tiling. The inverse-projected footprint covers approximately $40.06^\circ$ to $51.67^\circ\text{N}$ and $70.88^\circ$ to $52.61^\circ\text{W}$, encompassing the entire Scotian Shelf, the southern Gulf of St. Lawrence, Cabot Strait, the Laurentian Channel, and the southwestern Newfoundland shelf (St. Pierre, Green, and Whale Banks). External forcing and boundary datasets are ingested over an enclosing geographic envelope of $[-72.0^\circ, -51.5^\circ]\text{E} \times [39.0^\circ, 52.5^\circ]\text{N}$ so that every inverse-projected model cell falls inside the source data bounds.

Vertical discretization employs $N_z = 32$ stretched $z$-levels bounded by $33$ cell interfaces extending from $z = 0.0\ \text{m}$ to $z = -500.0\ \text{m}$ (full 33-face vector in `configs/scotian_shelf.toml`):

$$z_f = -\{0, 3, 6.5, 10.5, 15, 20, 25.5, 31.5, 38.5, 46.5, 55.5, 66, 78, 91.5, 107, 125, \dots, 400, 430, 463, 500\}\ \text{m}.$$

Layer thicknesses are refined to $3.0$ to $5.0\ \text{m}$ in the upper $20\ \text{m}$ to resolve diurnal mixed-layer dynamics and wind-driven Ekman shear, expand smoothly through the seasonal pycnocline and CIL ($30$ to $100\ \text{m}$), maintain $18$ to $20\ \text{m}$ spacing across shelf basins ($125$ to $400\ \text{m}$), and reach $30$ to $37\ \text{m}$ down to $500\ \text{m}$ so the full depth of the Laurentian Channel thalweg is represented without artificial truncation.

Seafloor topography is constructed from Canadian Hydrographic Service 15-arc-second Northwest Atlantic soundings (`nwa_bathymetry`), gridded onto a $1/60^\circ$ ($\approx 1.85\ \text{km}$) intermediate raster with isolated marine-void interpolation, or from global ETOPO2022 relief [@NOAA_NCEI_2022] where regional soundings are absent. Non-finite land cells are mapped to $0.0\ \text{m}$ prior to bilinear regridding onto interior cell centers. The regridded bathymetry is conditioned by enforcing a minimum wet coastal depth of $10.0\ \text{m}$ to prevent drying-cliff singularities, applying two passes of Laplacian smoothing ($\alpha = 0.5$) to suppress grid-scale topographic steps while preserving bank and channel relief, and masking the hypertidal upper Bay of Fundy as solid land so localized shallow-water resonances do not dictate the global time step. The conditioned seabed elevation $z_b(x, y)$ is embedded into the dynamical core as a `GridFittedBottom` immersed boundary (`ImmersedBoundaryGrid`) [@Marshall_et_al_1997; @Ramadhan_et_al_2020].

| Parameter | Symbol / Key | Scotian Shelf Value |
|:---|:---|:---|
| Map projection | `crs` | Rotated Lambert Conformal Conic ($\phi_1 = 42.5^\circ$, $\phi_2 = 48.5^\circ$) |
| Projection center & rotation | `lon_center`, `lat_center`, `rotation_deg` | $61.5^\circ\text{W}$, $45.95^\circ\text{N}$, $24.5^\circ$ CCW |
| Horizontal extent & resolution | $L_x \times L_y$, $\Delta x = \Delta y$ | $1152\ \text{km} \times 896\ \text{km}$, $2.0\ \text{km}$ ($576 \times 448$) |
| Vertical discretization | $N_z$, $z \in [z_{\min}, 0]$ | $32$ levels ($33$ faces), $[-500, 0]\ \text{m}$, $\Delta z \in [3.0, 37.0]\ \text{m}$ |
| Horizontal viscosity & diffusivity | $\nu_h$, $\kappa_h$ | $200.0\ \text{m}^2\,\text{s}^{-1}$, $5.0\ \text{m}^2\,\text{s}^{-1}$ |
| Vertical turbulence closure | `turbulence_closure` | Prognostic CATKE TKE (`catke`; `nemotke` is a legacy alias) |
| Quadratic seabed drag | $c_d$ | $2.5 \times 10^{-3}$ |
| Open-boundary sponge | $L_s$, $\tau_{\text{relax}}$ | $50.0\ \text{km}$ (all four edges), $3600\ \text{s}$ |
| Tidal constituents | `tidal_constituents` | `M2`, `S2`, `N2` (TPXO9, boundary-only) |
| Adaptive step bounds | $[\Delta t_{\min}, \Delta t_{\max}]$, `target_cfl`, `target_wave_cfl` | $[5.0, 600.0]\ \text{s}$, $0.55$, $0.70$ (2D substep) |
| Integration & spin-up | `sim_duration_hours` (after spin-up), `spinup_hours` | $12408\ \text{h}$ ($517\ \text{d}$ archived), $744\ \text{h}$ ($31\ \text{d}$ Dec 2019) |
| Output & checkpoint cadence | `output_schedule_seconds`, `checkpoint_schedule_seconds` | $10800\ \text{s}$ ($3\ \text{h}$), $432000\ \text{s}$ ($5\ \text{d}$) |

: Summary of geometric, physical, forcing, and numerical parameters for the Scotian Shelf production configuration (`configs/scotian_shelf.toml`).

## Governing Equations and Subgrid Parameterizations

The model integrates the three-dimensional Boussinesq hydrostatic primitive equations [@Marshall_et_al_1997; @Ramadhan_et_al_2020] for horizontal velocity $\mathbf{u}_h = (u, v)$, diagnostic vertical velocity $w$, free-surface displacement $\eta$, potential temperature $T$, and salinity $S$:

$$\frac{\partial \mathbf{u}_h}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u}_h + f\,\hat{\mathbf{k}} \times \mathbf{u}_h = -\frac{1}{\rho_0}\nabla_h p_{\text{hyd}} - g\nabla_h \eta + \nabla_h \cdot (\nu_h \nabla_h \mathbf{u}_h) + \frac{\partial}{\partial z}\left(\nu_v \frac{\partial \mathbf{u}_h}{\partial z}\right) + \mathcal{F}_{\mathbf{u}},$$

$$\frac{\partial p_{\text{hyd}}}{\partial z} = -\rho(T, S, z)\,g, \qquad \nabla_h \cdot \mathbf{u}_h + \frac{\partial w}{\partial z} = 0,$$

$$\frac{\partial C}{\partial t} + \nabla \cdot (\mathbf{u}\,C) = \nabla_h \cdot (\kappa_h \nabla_h C) + \frac{\partial}{\partial z}\left(\kappa_v \frac{\partial C}{\partial z}\right) + \mathcal{F}_C, \qquad C \in \{T, S\},$$

where $\rho_0 = 1025.0\ \text{kg m}^{-3}$ is the reference Boussinesq density, $g = 9.80665\ \text{m s}^{-2}$ is gravitational acceleration, $p_{\text{hyd}}$ is hydrostatic pressure anomaly, $\nu_h$ and $\kappa_h$ are horizontal eddy viscosity and diffusivity, $\nu_v$ and $\kappa_v$ are vertical eddy viscosity and diffusivity, and $\mathcal{F}_{\mathbf{u}}, \mathcal{F}_C$ denote lateral sponge and tidal relaxation tendencies. Seawater density $\rho(T, S, z)$ is computed via the 55-term nonlinear TEOS-10 polynomial equation of state [@IOC_2010; @Roquet_et_al_2015]. Momentum and active tracers are advected using fifth-order weighted essentially non-oscillatory (`WENO`) schemes [@Jiang_Shu_1996] to preserve frontal and pycnocline gradients without dispersive ringing.

Coriolis acceleration is represented by `HydrostaticSphericalCoriolis` on geographic grids and by a rotated beta-plane (`ProjectedBetaPlane`) on projected planar grids. Because the computational axes are rotated by the local grid convergence angle $\theta_g$ relative to geographic east and north, the Coriolis parameter varies linearly along true geographic north as

$$f(x, y) = f_0 + \beta\left[(x - x_0)\sin\theta_g + (y - y_0)\cos\theta_g\right],$$

where $f_0 = 2\Omega\sin\phi_0$, $\beta = 2\Omega\cos\phi_0 / R_E$, $\Omega$ is Earth's rotation rate, $R_E$ is Earth's mean radius, and $(x_0, y_0)$ is the domain reference point at latitude $\phi_0$ set by `coriolis_latitude` ($44.5^\circ\text{N}$ by default). With $\theta_g$ the counter-clockwise bearing of the grid $x$-axis from east, a grid displacement $(x, y)$ has northward component $x\sin\theta_g + y\cos\theta_g$. Retaining the rotation angle in $f(x, y)$ prevents spurious tilting of planetary vorticity gradients across the $1152\ \text{km}$ shelf domain.

Fast barotropic gravity waves are separated from slower baroclinic motions via a `SplitExplicitFreeSurface` solver [@Shchepetkin_McWilliams_2005; @Ramadhan_et_al_2020] configured with $45$ requested barotropic substeps per baroclinic step ($32$ execute after the averaging kernel is trimmed; $f_{\text{sub}} \approx 0.04404$). Subgrid-scale vertical mixing is parameterized by `CATKEVerticalDiffusivity`, a one-equation prognostic turbulent kinetic energy (`TKE`) closure in the classical TKE tradition [@Gaspar_et_al_1990], which evolves a prognostic TKE tracer $e$ forced by surface wind stress, buoyancy flux, vertical shear production, and dissipation to diagnose $\nu_v$ and $\kappa_v$ dynamically; convective adjustment, Smagorinsky-Lilly [@Smagorinsky_1963], and anisotropic minimum dissipation closures remain selectable alternatives. Horizontal dissipation uses `HorizontalScalarDiffusivity` with $\nu_h = 200.0\ \text{m}^2\,\text{s}^{-1}$ and $\kappa_h = 5.0\ \text{m}^2\,\text{s}^{-1}$, chosen to damp grid-scale noise over steep shelf-break bathymetry while limiting artificial cross-isobath $z$-level diffusion of Warm Slope Water onto the shelf. Seabed friction is enforced on both the flat bottom and all immersed seabed faces using a quadratic `BulkDrag` boundary condition with dimensionless drag coefficient $c_d = 2.5 \times 10^{-3}$.

## Surface and Lateral Boundary Forcing

Surface meteorological forcing is acquired from hourly ERA5 reanalysis fields [@Hersbach_et_al_2020] via Open-Meteo over a regional $4 \times 3$ spatial lattice covering the domain envelope. Ten-meter winds $(u_{10}, v_{10})$ are converted to kinematic surface momentum stress $(\tau_x, \tau_y)$ using the wind-speed-dependent drag formulation of Large and Pond [-@Large_Pond_1981] (with Garratt [-@Garratt_1977] drag physics noted as a classical reference). Vector stress components are rotated at every geographic node into the projected model-grid axes and persisted to a run-local sidecar before model assembly.

To resolve regional meteorological gradients between the colder northern Gulf of St. Lawrence and warmer southern Slope Water without exceeding GPU kernel memory limits, hourly wind stress and bulk thermodynamic inputs ($2\ \text{m}$ air temperature $T_a$, surface pressure $p_s$, relative humidity $r_h$, cloud fraction $c_f$, all-sky downwelling shortwave radiation $Q_{\text{sw}}^{\downarrow}$, and kinematic stress magnitude $|\boldsymbol{\tau}|$) are bilinearly regridded onto a compact $16 \times 12 \times n_t$ `Float32` model-coordinate lattice. Surface net heat flux $Q_{\text{net}}(x, y, t, T_s)$ ($\text{W m}^{-2}$, downward positive) is evaluated interactively against the model's prognostic sea-surface temperature $T_s$ following standard bulk radiative and aerodynamic formulas [@Fairall_et_al_2003]:

$$Q_{\text{net}} = (1 - \alpha)\,Q_{\text{sw}}^{\downarrow} - Q_{\text{lw}}^{\text{net}}(T_s, T_a, e_a, c_f) - Q_{\text{sens}}(T_s, T_a, U_{10}) - Q_{\text{lat}}(T_s, q_a, U_{10}),$$

where $\alpha = 0.06$ is open-water sea-surface albedo, $e_a$ and $q_a$ are near-surface vapor pressure and specific humidity, $U_{10}$ is inverted consistently from $|\boldsymbol{\tau}|$, and $Q_{\text{lw}}^{\text{net}}$ uses a linear mid-latitude North Atlantic cloud factor $(1 - 0.6\,c_f)$ [@Clark_et_al_1974]. Shortwave irradiance is distributed vertically across depth cells via two-band coastal Jerlov Type III optical attenuation ($R = 0.78$, $\zeta_1 = 1.4\ \text{m}$, $\zeta_2 = 7.9\ \text{m}$) [@Paulson_Simpson_1977], conserving total column heating without overheating shallow banks. Spatially and seasonally varying Haney sea-surface temperature restoring [@Haney_1971] (`sst_damping_coefficient = 15.0` $\text{W m}^{-2}\ \text{K}^{-1}$) and 30-day surface salinity restoring (`sss_restoring_timescale = 2592000.0` $\text{s}$) toward the monthly `GLORYS12V1` surface state prevent multi-season radiative drift and halocline erosion, while a lightweight 0-layer thermodynamic sea-ice parameterization (`enable_sea_ice = true`) represents freezing-point clamping, brine rejection, ice albedo ($\alpha_{\text{ice}} = 0.65$), wind attenuation, and spring meltwater cooling/freshening. When observational archives are supplied (`[observations]`), daily-updated, wet-masked Gaussian Optimal Interpolation nudging (`GriddedObservationNudging`, default $\tau = 1\ \text{day}$, internal correlation scales $L_h = 25\ \text{km}$, $L_z = 15\ \text{m}$, effective $\pm 21\ \text{day}$ temporal cutoff widened automatically from the configured $15\ \text{day}$ window to $3\sigma_t$ with $\sigma_t = 7\ \text{days}$, and equal variance weights $B = R = 1.0$) assimilates year-partitioned Parquet bottom-temperature and 3D CTD profile records, reverting to free-running physics ($w = 0$) during sporadic data gaps.

All four open lateral margins (`east`, `west`, `south`, `north`) are constrained by a dual mechanism combining open-boundary inflow relaxation (retained configuration label `obc_type = "flather_chapman"` in `configs/scotian_shelf.toml`, which does not implement a Flather-Chapman radiation condition; all non-`:clamped` labels install Oceananigans `PerturbationAdvection` with `inflow_timescale = inflow_tau` and `outflow_timescale = Inf`, paired with `ValueBoundaryCondition` on $T, S$ [@Blayo_Debreu_2005]) with a $50\ \text{km}$ quadratic lateral sponge layer (`buffer_km = 50.0`). Within the sponge band, each prognostic variable $\psi \in \{u, v, T, S\}$ receives the tendency

$$\mathcal{F}_\psi = -\frac{\gamma(x, y)}{\tau_{\text{relax}}}\left(\psi - \psi_{\text{target}}\right),$$

where $\tau_{\text{relax}} = 3600\ \text{s}$ and the non-dimensional weight $\gamma = \max(\gamma_e, \gamma_w, \gamma_n, \gamma_s) \in [0, 1]$ increases quadratically from $0$ at the inner sponge edge to $1$ at each active outer boundary. Boundary target fields ($T, S, u, v$) are derived from 12-month `GLORYS12V1` $1/12^\circ$ monthly-mean (`P1M-m`) reanalysis fields [@Lellouche_et_al_2021] for the post-spin-up target year (`2020`), anchored to mid-month water masses and linearly blended in time at daily intervals. Prior to vertical extrapolation onto deep levels, missing coastal `GLORYS` cells adjacent to land masks are flood-filled horizontally (30 passes for $T, S$; 2 passes for $u, v$) so nearshore water masses inherit local coastal properties rather than domain-mean offshore Slope Water. When astronomical tides are enabled, the velocity open-boundary inflow timescale is softened to $\max(\tau_{\text{relax}}, 10800\ \text{s})$ so incoming barotropic tidal waves are not overly damped at the domain perimeter. Keyless World Ocean Atlas 2023 (`WOA23`) climatology [@Reagan_et_al_2024] remains available when `GLORYS` credentials are absent.

## Tidal Forcing and Free-Surface Dynamics

Astronomical tidal forcing is constructed from harmonic barotropic velocity constituents (`M2`, `S2`, and `N2` in the Scotian Shelf run) extracted from the TPXO9-Atlas global inverse tidal solution [@Egbert_Erofeeva_2002]. Complex velocity amplitudes $(u_{\text{Re}}, u_{\text{Im}}, v_{\text{Re}}, v_{\text{Im}})$ are resampled onto a model-coordinate coefficient lattice, rotated into projected grid axes, and adjusted by astronomical equilibrium arguments $V_0$ and nodal factors $(f, u)$ referenced to the simulation epoch (`2019-12-01T00:00:00Z`) [@Pugh_Woodworth_2014]. At each evaluation, the target tidal velocity component is reconstructed in real form as

$$u_{\text{tide}}(x, y, t) = \sum_{k=1}^{N_c} \left[u_{\text{Re}, k}(x, y)\cos(\omega_k t) + u_{\text{Im}, k}(x, y)\sin(\omega_k t)\right],$$

with an analogous expression for $v_{\text{tide}}$ and constituent angular frequencies $\omega_k$ ($\text{rad s}^{-1}$).

Applying barotropic tidal velocity relaxation across the full domain interior over steep shelf-break topography ($\nabla H \gg 0$) imposes artificial horizontal volume-flux divergences and large diagnostic vertical velocities $w = -\int_{-H}^z \nabla_h \cdot \mathbf{u}_h\,dz$. Tidal relaxation is therefore restricted to the open-boundary sponge zone (`tidal_placement = "boundary"`), allowing barotropic tidal waves to enter at the margins and propagate freely across shelf banks and basins under the shallow-water momentum balance. Inside the sponge band, the tidal forcing tendency is algebraically combined with the background velocity sponge so that the net damping rate does not double-count relaxation toward the mean inflow. To characterize the expected transition between tidally mixed shallow banks and thermally stratified shelf basins, the model reports the Simpson-Hunter stratification parameter [@Simpson_Hunter_1974],

$$\chi = \log_{10}\!\left(\frac{h}{U^3}\right),$$

where $h$ is local water depth ($\text{m}$) and $U$ is tidal current amplitude ($\text{m s}^{-1}$), evaluated in SI units ($\text{m}$ and $\text{m s}^{-1}$) so $\chi < 1.5$ indicates tidally well-mixed water columns and $\chi > 2.0$ indicates seasonal thermal stratification.

## Time Integration, Stability Control, GPU Architecture, and Persistence

Prognostic equations are advanced with a quasi-second-order Adams-Bashforth (`QuasiAdamsBashforth2`) time stepper under an adaptive step controller bounded by $\Delta t \in [5.0, 600.0]\ \text{s}$. At each iteration, $\Delta t$ is governed by three explicit stability constraints:

- **Three-dimensional advective Courant number**:
  $$\text{CFL}_{\text{adv}} = \max\!\left(\frac{|u|_{\max}\Delta t}{\Delta x},\ \frac{|v|_{\max}\Delta t}{\Delta y},\ \max_{k=1..N_z}\frac{\max(|w|_k, |w|_{k+1})\Delta t}{\Delta z_k}\right) \le C_{\text{target}},$$
  with $C_{\text{target}} = 0.55$.
- **Layer-resolved quadratic seabed-drag stability**:
  $$\text{CFL}_{\text{drag}} = \max_{k \in \mathcal{K}_{\text{bed}}}\left(\frac{c_d\,|\mathbf{u}_h|_{\max, k}\,\Delta t}{\Delta z_k}\right) \le C_{\text{target}},$$
  where $\mathcal{K}_{\text{bed}}$ is the set of vertical levels containing at least one active seabed or immersed-bottom face. Pairing each seabed-bearing level's horizontal speed with its own thickness $\Delta z_k$ avoids spurious step collapse caused by pairing wind-driven surface jets against the thin $3.0\ \text{m}$ surface layer where seabed drag does not act.
- **Two-dimensional split-explicit barotropic gravity-wave substep CFL**:
  $$\text{CFL}_{\text{wave}, 2\text{D}} = \sqrt{g H_{\max}}\,\left(\Delta t \cdot f_{\text{sub}}\right)\sqrt{\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}} \le C_{\text{wave}},$$
  where $H_{\max} = 500\ \text{m}$ is the maximum domain depth, $f_{\text{sub}}$ is the `SplitExplicitFreeSurface` substepper's actual `fractional_step_size` ($f_{\text{sub}} \approx 0.04404$ for the $45$ requested substeps, of which $32$ execute), and $C_{\text{wave}} = 0.70 < 1.0$. Using $f_{\text{sub}}$ and the two-dimensional diagonal metric $\sqrt{\Delta x^{-2} + \Delta y^{-2}}$ rather than the one-dimensional reciprocal of averaging-weight count prevents barotropic substep blowups during early spin-up when advective velocities are small.

To fit the $(576, 448, 32)$ `Float64` prognostic state within a $6\ \text{GiB}$ workstation GPU (`NVIDIA RTX 1000 Ada`), several device-memory and kernel-parameter optimizations are enforced: the four three-dimensional lateral sponge target fields ($u, v, T, S$) and the Bay of Fundy tidal mask are stored in `Float32` and staged via host buffers; the six spatiotemporal bulk-flux forcing arrays are packed into a single contiguous $(6, 16, 12, n_t)$ `Float32` device array; each `TidalVelocityField` carries only its own velocity component's harmonic tuples ($2.4\ \text{KB}$ combined across $u$ and $v$); and explicit host garbage collection plus CUDA pool reclamation (`reclaim_gpu_memory!`) runs across segment boundaries and immediately prior to time integration.

The production simulation integrates $548\ \text{days}$ total: a $31$-day ($744\ \text{h}$) December 2019 spin-up followed by $517\ \text{days}$ (`2020-01-01` through `2021-06-01`) of archived output (`sim_duration_hours` is the post-spin-up length). Hydrodynamic restart checkpoints are serialized every $5\ \text{days}$ ($432000\ \text{s}$) in JLD2 format for fault-tolerant continuation (`auto_restart = true`); these checkpoints preserve prognostic $(u, v, \eta, T, S, e)$ only, whereas the external 0-layer sea-ice thickness `h_ice` (stored in a `WeakKeyDict` outside Oceananigans prognostic fields) resets to zero on restart. Prognostic fields ($u, v, w, T, S$) are archived every $3\ \text{hours}$ ($10800\ \text{s}$) down to $500\ \text{m}$ into Blosc+Zstd compressed, 12-bit mantissa-rounded Zarr stores with multi-step temporal chunk buffering. On projected runs, immersed solid-seabed cells are masked to `NaN` on the native computational grid *prior* to bilinear geographic reprojection (with bilinear weights renormalized across finite wet corners) so zero-valued solid-land cells never bleed artificially cold or stagnant values into adjacent bottom water. Horizontal velocity vectors are rotated back to true geographic East and North via the local meridian convergence angle before persistence.

# Results and Quantitative Validation

The 548-day Scotian Shelf integration (31-day December 2019 spin-up followed by the 517-day archived window from `2020-01-01` through `2021-06-01`, `4,137` three-hourly snapshots) completed cleanly with `scripts/validate_hindcast.jl` providing automated bottom-temperature skill, tidal harmonic, and velocity stability diagnostics.

## Quantitative Bottom-Temperature Skill and Velocity Stability

Evaluated across `2,104` bottom-temperature records from the Lakehouse Parquet archive (2020 to 2021), the assimilated 2.0 km hindcast achieves an overall Scotian Shelf RMSE of $1.00\ ^\circ\text{C}$ ($\text{MAE} = 0.62\ ^\circ\text{C}$, $\text{Bias} = -0.30\ ^\circ\text{C}$, $r = 0.951$), improving on `GLORYS12V1 (2020)` ($\text{RMSE} = 1.39\ ^\circ\text{C}$, $n = 1,773$) in every shelf bank and basin subregion:

| Region | $N$ | TethysFlow Bias ($^\circ\text{C}$) | TethysFlow RMSE ($^\circ\text{C}$) | MAE ($^\circ\text{C}$) | $r$ | GLORYS12V1 Bias / RMSE ($^\circ\text{C}$) |
|:---|---:|---:|---:|---:|---:|:---|
| **All Scotian Shelf** | 2,104 | -0.30 | 1.00 | 0.62 | 0.951 | +0.07 / 1.39 ($n=1773$) |
| Misaine Bank | 222 | -0.54 | 1.07 | 0.82 | 0.797 | +0.51 / 1.30 ($n=221$) |
| Banquereau | 8 | +0.64 | 1.14 | 0.92 | 0.980 | +1.53 / 2.39 ($n=8$) |
| French / Middle Bank | 7 | -0.31 | 0.47 | 0.36 | 0.990 | -1.53 / 1.92 ($n=3$) |
| Sable Island Bank | 5 | -0.22 | 0.38 | 0.35 | 0.963 | +0.19 / 1.66 ($n=5$) |
| Emerald Basin / Central | 848 | -0.24 | 0.81 | 0.51 | 0.945 | -0.35 / 1.18 ($n=641$) |
| Western / Browns Bank | 22 | +0.07 | 0.58 | 0.41 | 0.937 | -0.21 / 1.21 ($n=22$) |
| Southern GSL | 123 | -0.22 | 1.63 | 1.31 | 0.694 | +1.39 / 2.92 ($n=99$) |
| Other / Slope | 869 | -0.32 | 1.03 | 0.59 | 0.919 | +0.12 / 1.26 ($n=774$) |

: In-sample assimilated bottom-temperature skill summary from `scripts/validate_hindcast.jl` (subsampled to at most `120` unique 3-hourly snapshot dates from `hydrodynamics.zarr`, `N = 2,104` records across 2020 to 2021). By contrast, Figure 3 evaluates the un-subsampled daily archive (`habitat_daily.zarr`, `N = 15,996`, Bias $-0.34\,^\circ\text{C}$, RMSE $1.03\,^\circ\text{C}$, $r = 0.954$). `GLORYS12V1` columns cover year 2020 only (`n = 1,773`).

Because these records were assimilated into the production hindcast, the metrics above represent assimilated fit; `load_observation_store` supports deterministic cast-level holdout (`holdout_fraction`) for independent out-of-sample cross-validation. Across 36 evenly sampled archive snapshots, global horizontal speed remained bounded at $\max |\mathbf{u}_h| = 2.332\ \text{m s}^{-1}$ and $\max |w| = 0.0513\ \text{m s}^{-1}$, with zero cells exceeding $3.0\ \text{m s}^{-1}$. Thirty-day least-squares harmonic fits of depth-averaged currents yield realistic `S2/M2` amplitude ratios ($0.09$ to $0.15$) across Halifax Approach, Cabot Strait, Sable Bank, and Browns Bank.

![Model domain bathymetry (m) in the shelf-aligned Lambert Conformal Conic projection (2.0 km isotropic spacing) showing major Scotian Shelf banks, basins, and Cabot Strait.](media/fig_domain_bathymetry.png)

![Seasonal contrast in simulated bottom temperature (°C) between late winter (2020-03-15, left) and mid-summer (2020-08-15, right) in the projected Lambert Conformal Conic frame.](media/fig_bottom_temp_seasons.png)

![Observed versus simulated bottom temperature (°C) across the 2020 to 2021 Scotian Shelf hindcast window from the Lakehouse Parquet archive.](media/fig_validation_skill.png)

## Regional Characterization and Bottom-Temperature Regime

To characterize physical habitat differences across the model domain, we summarize calendar year 2020 (`366` daily fields from `outputs/habitat_daily.zarr`, archived in `media/regional_hydrography_summary.csv`) across ten physiographic subregions (consistent with `scripts/validate_hindcast.jl` plus adjacent channels and margins) and the three DFO snow crab Crab Fishing Areas (`N-ENS`, `S-ENS`, and `CFA 4X`). Metrics include median depth (with 10th to 90th percentile span), annual and seasonal bottom temperature ($T_{\text{bot}}$), seasonal amplitude (maximum minus minimum daily spatial median), benthic thermal habitat fractions ($\le 4\,^\circ\text{C}$ core snow crab habitat and $\le 7\,^\circ\text{C}$ larval settlement ceiling), annual mean bottom salinity ($S_{\text{bot}}$), summer surface-to-bottom thermal stratification ($\Delta T_{\text{JAS}} = T_{\text{surf}} - T_{\text{bot}}$), and near-bed current speed:

| Region ($n$ cells) | Depth med (p10-p90, m) | $T_{\text{bot}}$ mean $\pm$ SD ($^\circ$C) | JFM / AMJ / JAS / OND ($^\circ$C) | Amp. ($^\circ$C) | $\le 4$ / $\le 7\,^\circ$C (%) | $S_{\text{bot}}$ (PSU) | $\Delta T_{\text{JAS}}$ ($^\circ$C) | Speed mean / p90 (m s$^{-1}$) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Misaine Bank** (6,138) | 116 (61-174) | 3.24 $\pm$ 1.60 | 3.30 / 2.48 / 3.35 / 3.82 | 1.89 | 79.5 / 97.0 | 33.80 | 13.15 | 0.049 / 0.106 |
| **Banquereau** (3,948) | 61 (42-174) | 5.60 $\pm$ 2.59 | 4.80 / 4.93 / 5.17 / 7.48 | 4.39 | 35.1 / 71.1 | 33.60 | 11.92 | 0.055 / 0.112 |
| **French / Middle Bank** (2,700) | 116 (61-154) | 7.11 $\pm$ 1.88 | 7.27 / 6.06 / 7.37 / 7.73 | 3.72 | 6.8 / 40.3 | 33.80 | 11.05 | 0.045 / 0.087 |
| **Sable Island Bank** (3,135) | 61 (28-99) | 7.28 $\pm$ 2.71 | 5.44 / 6.18 / 8.00 / 9.46 | 5.46 | 11.9 / 43.5 | 33.18 | 10.56 | 0.053 / 0.102 |
| **Emerald Basin / Central** (5,033) | 134 (72-214) | 8.16 $\pm$ 2.45 | 8.63 / 7.63 / 8.03 / 8.36 | 2.58 | 9.8 / 23.1 | 34.18 | 10.49 | 0.052 / 0.100 |
| **Western / Browns Bank** (9,013) | 99 (35-174) | 9.14 $\pm$ 2.83 | 8.48 / 7.98 / 8.56 / 11.51 | 5.43 | 3.1 / 19.0 | 34.24 | 10.19 | 0.061 / 0.125 |
| **Southern GSL** (22,943) | 51 (8-99) | 2.49 $\pm$ 3.27 | 1.68 / 2.07 / 3.25 / 2.93 | 1.82 | 78.8 / 93.8 | 31.75 | 13.45 | 0.040 / 0.081 |
| **Cabot Strait / Laurentian Ch.** (5,866) | 415 (314-446) | 4.93 $\pm$ 1.07 | 5.15 / 4.54 / 5.01 / 5.04 | 2.33 | 25.3 / 99.8 | 34.63 | 11.07 | 0.062 / 0.120 |
| **SW Nfld. / St. Pierre** (16,299) | 99 (42-194) | 5.63 $\pm$ 3.71 | 4.18 / 4.89 / 6.17 / 7.26 | 5.25 | 38.9 / 62.7 | 33.58 | 9.13 | 0.050 / 0.102 |
| **Scotian Slope / Deep** (47,293) | 482 (482-482) | 6.83 $\pm$ 1.07 | 6.84 / 6.66 / 6.74 / 7.08 | 0.81 | 1.0 / 62.2 | 35.04 | 13.77 | 0.086 / 0.160 |
| *N-ENS (CFA North)* (5,484) | 314 (51-446) | 4.02 $\pm$ 2.08 | 3.42 / 3.45 / 4.43 / 4.76 | 1.83 | 48.3 / 98.2 | 33.90 | 11.80 | 0.065 / 0.128 |
| *S-ENS (CFA South)* (54,620) | 415 (61-482) | 6.27 $\pm$ 2.25 | 6.22 / 5.78 / 6.13 / 6.96 | 1.34 | 19.3 / 64.0 | 34.39 | 12.73 | 0.068 / 0.136 |
| *CFA 4X* (27,974) | 194 (72-482) | 8.30 $\pm$ 2.32 | 7.83 / 7.70 / 8.38 / 9.29 | 2.15 | 2.7 / 29.1 | 34.57 | 11.84 | 0.075 / 0.151 |

: Annual and seasonal regional hydrography and bottom-temperature characterization for calendar year 2020 (`habitat_daily.zarr`, equal-pixel averages; `Amp.` is `max - min` of daily spatial medians). Integer depths use round-half-to-even (`134.5 -> 134`, `8.5 -> 8`, `446.5 -> 446`, `481.5 -> 482`). Depths at `Scotian Slope / Deep` saturate at the `481.5 m` deepest wet cell center within the `500 m` archive limit; unclipped `S-ENS` and `CFA 4X` polygons also include `481.5 m` slope cells (`p90`). Note that `French / Middle Bank` and `Scotian Slope / Deep` are omitted from Figure 4A for visual clarity.

![Seasonal bottom-temperature cycles across Scotian Shelf, Gulf of St. Lawrence, and margin subregions (Panel A, spatial medians) and DFO snow crab Crab Fishing Areas (Panel B, spatial medians and interquartile ranges) during calendar year 2020.](media/fig_regional_bottom_temp_cycles.png)

Distinct physical regimes emerge across the domain (Table 3 and Figure 4):

- **Cold, buoyant subpolar refugia (Southern GSL and Misaine Bank)**: The shallow Southern GSL (median $51\ \text{m}$, $S_{\text{bot}} = 31.75\ \text{PSU}$) experiences sub-zero winter surface water ($T_{\text{surf, JFM}} = -0.94\,^\circ\text{C}$), strong summer stratification ($\Delta T_{\text{JAS}} = 13.45\,^\circ\text{C}$), and the coldest annual bottom temperature ($2.49 \pm 3.27\,^\circ\text{C}$, $78.8\% \le 4\,^\circ\text{C}$). Misaine Bank ($116\ \text{m}$) forms the coldest eastern Scotian Shelf refuge ($3.24 \pm 1.60\,^\circ\text{C}$), with minimal seasonal swing ($1.89\,^\circ\text{C}$), $79.5\%$ of benthic area-days $\le 4\,^\circ\text{C}$, and $97.0\% \le 7\,^\circ\text{C}$.
- **Thermally stable deep-channel conduits (Cabot Strait / Laurentian Channel and Scotian Slope)**: Beneath the Cold Intermediate Layer, the deep Laurentian Channel ($415\ \text{m}$, $S_{\text{bot}} = 34.63\ \text{PSU}$) remains buffered at $4.93 \pm 1.07\,^\circ\text{C}$ ($99.8\% \le 7\,^\circ\text{C}$), while the Scotian Slope ($S_{\text{bot}} = 35.04\ \text{PSU}$) holds $6.83 \pm 1.07\,^\circ\text{C}$ with the smallest seasonal amplitude ($0.81\,^\circ\text{C}$) and strongest near-bed currents (mean $0.086$, p90 $0.160\ \text{m s}^{-1}$).
- **Seasonally ventilated outer banks (Banquereau, Sable Island, SW Newfoundland / St. Pierre)**: Shallow outer banks ($61$ to $99\ \text{m}$) exhibit the largest seasonal bottom-temperature swings ($4.39$ to $5.46\,^\circ\text{C}$) as autumn mixing erodes the seasonal thermocline and warms the seabed rapidly from spring minima to autumn maxima (e.g., Sable Island Bank rises from $5.44\,^\circ\text{C}$ in JFM to $9.46\,^\circ\text{C}$ in OND; Banquereau from $4.80$ to $7.48\,^\circ\text{C}$).
- **Slope-Water-influenced central basins and warm western shelf (Emerald Basin, French / Middle Bank, Western / Browns Bank)**: Deep central basins such as Emerald Basin ($134\ \text{m}$, $S_{\text{bot}} = 34.18\ \text{PSU}$) stay persistently warm ($8.16 \pm 2.45\,^\circ\text{C}$, only $9.8\% \le 4\,^\circ\text{C}$), reflecting warm Slope Water intrusion through the Scotian Gulf. Western / Browns Bank is the warmest subregion ($9.14 \pm 2.83\,^\circ\text{C}$, peaking at $11.51\,^\circ\text{C}$ in OND), with only $3.1\%$ of area-days $\le 4\,^\circ\text{C}$ and $19.0\% \le 7\,^\circ\text{C}$.
- **Management-scale gradient across snow crab CFAs**: Aggregating the daily fields onto DFO polygon boundaries separates **N-ENS** (mean $4.02 \pm 2.08\,^\circ\text{C}$, $48.3\% \le 4\,^\circ\text{C}$, $98.2\% \le 7\,^\circ\text{C}$), transitional **S-ENS** ($6.27 \pm 2.25\,^\circ\text{C}$, $19.3\% \le 4\,^\circ\text{C}$, $64.0\% \le 7\,^\circ\text{C}$), and thermally marginal **CFA 4X** ($8.30 \pm 2.32\,^\circ\text{C}$, $2.7\% \le 4\,^\circ\text{C}$, $29.1\% \le 7\,^\circ\text{C}$). This $4.28\,^\circ\text{C}$ northeast-to-southwest contrast directly explains the habitat-viability gradient reported in coupled `TethysDrift` simulations, where $100\%$ of N-ENS releases originate in viable habitat compared with only $9.0\%$ in CFA 4X.

## Numerical Stability, Time-Stepping, and Computational Performance

- **GPU memory and throughput**: On a `6.0 GiB` (`6.44 GB`) NVIDIA RTX 1000 Ada GPU, model assembly on the $(576, 448, 32)$ grid leaves `2.47 GB` of free device memory entering `run!` (`2.07 GB` free after initial kernel compilation and stepping). After initial JIT compilation ($\approx 30\ \text{s}$), sustained integration proceeds at $\approx 1.0$ to $1.3\ \text{s}$ per baroclinic iteration.
- **Adaptive step behavior**: During initial adjustment from rest, $\Delta t$ ramps from the configured floor ($5.0\ \text{s}$) to the two-dimensional barotropic gravity-wave cap ($\Delta t = 321.0\ \text{s}$ at $C_{\text{wave}} = 0.70$, iterations $6$ to $12$) without triggering barotropic instabilities or non-finite TEOS-10 density evaluations. Once baroclinic and boundary currents spin up, the controller holds $\Delta t \approx 220$ to $315\ \text{s}$, while free-surface displacement ($\eta \in [-0.59, 0.28]\ \text{m}$), temperature ($T \in [-1.32, 20.66]\ ^\circ\text{C}$), and salinity ($S \in [0, 36.27]\ \text{PSU}$) remain bounded.

## Water-Mass Structure and Seasonal Thermal Evolution

Spatial maps (Figure 2), regional summary tables (Table 3), and full-year 2020 seasonal cycles (Figure 4) extracted at the deepest wet $z$-level above the immersed seabed resolve sharp contrasts between cold subpolar refugia (Southern GSL, Misaine Bank, N-ENS), seasonally ventilated outer banks (Banquereau, Sable Island, Browns Bank), and Slope-Water-influenced deep basins (Emerald Basin). Across `2,104` bottom-temperature records (2020 to 2021), assimilated hindcast RMSE is $1.00\,^\circ\text{C}$ ($r = 0.951$, Bias $-0.30\,^\circ\text{C}$), outperforming `GLORYS12V1` ($1.39\,^\circ\text{C}$) across every shelf subregion; the un-subsampled daily archive (`habitat_daily.zarr`, `N = 15,996`) yields RMSE $1.03\,^\circ\text{C}$, $r = 0.954$, and Bias $-0.34\,^\circ\text{C}$.

## Tidal Design Check

Illustrative Simpson-Hunter stratification values computed at model setup confirm the contrast between shallow offshore banks ($h = 40\ \text{m}$, $U = 1.1\ \text{m s}^{-1}$, $\chi = 1.48$, tidally well-mixed) and deeper shelf basins ($h = 150\ \text{m}$, $U = 0.2\ \text{m s}^{-1}$, $\chi = 4.27$, thermally stratified). These reflect prescribed $h$ and $U$ design checks rather than values extracted from the archived fields.

# Model Assumptions, Weaknesses, and Implications

Every numerical ocean model trades physical generality for computational tractability. Making those simplifications explicit clarifies which physical phenomena are resolved mechanistically, where systematic biases may arise, and how model outputs should be interpreted in downstream oceanographic and ecological analyses (Table 4).

| Model Component | Core Assumption | Structural Weakness | Practical Implication |
|:---|:---|:---|:---|
| Hydrostatic & Boussinesq dynamics | Vertical pressure balance ($\partial_z p = -\rho g$) and constant $\rho_0$ in inertia | Cannot resolve non-hydrostatic overturning, internal hydraulic jumps, or steric volume change | Appropriate at $2\ \text{km}$ shelf scales ($H/L \ll 1$); fine-scale bank-edge mixing relies on `CATKE` rather than resolved plumes |
| $z$-level immersed seabed | Staircase bathymetry (`GridFittedBottom`) with $10\ \text{m}$ minimum depth | Bottom boundary layer averaged over $18$ to $37\ \text{m}$ in basins/channels; drying flats excluded | Avoids $\sigma$-grid pressure-gradient errors over steep slopes, but smooths thin near-bed thermal gradients and intertidal zones |
| Horizontal resolution ($2.0\ \text{km}$) | Resolves mesoscale banks, gullies, and shelf-break jets | Under-resolves embayments, narrow coastal straits, and sub-mesoscale fronts ($< 2\ \text{km}$) | Reliable for shelf-wide transport and habitat maps; unsuitable for harbour flushing or fine nearshore retention |
| Lateral boundaries (`GLORYS12V1` `P1M-m`) | Monthly-mean seasonal water masses blended daily across $50\ \text{km}$ sponges | Filters out synoptic Gulf Stream warm-core rings and episodic offshore eddies | Captures seasonal cycle cleanly, but underestimates event-scale warm Slope Water intrusions [@Brickman_et_al_2018] |
| Surface weather (`ERA5` $4 \times 3$ lattice) | Smooth regional meteorological gradients; weak Haney SST restoring toward the monthly GLORYS surface state | Smooths coastal wind jets and storm cores; unchecked bulk-flux bias can drift over multi-year runs | Preserves natural north-south air-sea gradients while damping multi-season drift, requiring observational SST validation |
| Tidal forcing (`M2, S2, N2`, boundary-only) | Semidiurnal barotropic waves enter at edges; upper Bay of Fundy masked | Omits diurnal tides (`K1, O1`), Fundy resonance, and sub-$2\ \text{km}$ internal-tide generation | Stable shelf-wide spring-neap mixing, but western-shelf currents lack full Fundy-Gulf of Maine exchange |
| Freshwater & sea ice | St. Lawrence runoff implicit in boundary salinity; 0-layer thermodynamic ice | No explicit river-plume buoyancy source; ice has no dynamics, snow cover, or JLD2 checkpoint state (`h_ice` resets to zero on restart) | May overestimate winter cooling in the southern Gulf of St. Lawrence and under-stratify nearshore spring plumes; ice extent and export are crude |
| Subgrid closures (`CATKE` + constant $\nu_h, \kappa_h$) | One-equation vertical TKE and fixed horizontal scalar diffusion | Parameterized mixing rates are model-dependent proxies rather than first-principles turbulence | CIL erosion rate and cross-shelf-break heat exchange remain sensitive to $(\nu_h, \kappa_h)$ and `CATKE` calibration |

: Summary of core physical and numerical assumptions, corresponding structural weaknesses, and operational implications for the Scotian Shelf configuration.

## Implications for Physical and Ecological Interpretation

- **Scope of valid inference**: At $2.0\ \text{km}$ horizontal resolution with `WENO-5` advection, `CATKE` vertical mixing, and `TEOS-10` thermodynamics, `TethysFlow` is well suited to investigating seasonal shelf circulation, topographic steering around offshore banks, three-layer vertical stratification (surface mixed layer, CIL, and deep Slope Water), and regional benthic thermal habitat structure. It should not be treated as a substitute for sub-kilometre nearshore coastal models or coupled sea-ice/estuarine models.
- **Sensitivity to boundary and air-sea forcing**: Because the Haney SST restoring ($15\ \text{W m}^{-2}\,\text{K}^{-1}$) is a modest term beside the bulk fluxes, simulated sea-surface and shallow-bank temperatures respond mostly to the bulk aerodynamic and radiative flux formulation. Any systematic bias in ERA5 downwelling radiation, cloud cover, or bulk transfer coefficients will accumulate in upper-ocean heat content over multi-season integrations and must be audited against independent satellite SST and AZMP hydrography. Similarly, using monthly-mean `GLORYS12V1` boundaries implies that simulated interannual or event-scale deep-basin warming will lag or attenuate relative to observations during major Gulf Stream warm-core ring impingements.
- **Vertical coordinate trade-offs near the seabed**: Embedding `GridFittedBottom` bathymetry inside a $z$-level grid eliminates the horizontal pressure-gradient truncation errors common to terrain-following ($\sigma$) models over steep continental slopes, which is advantageous along the $200$ to $500\ \text{m}$ Scotian Slope and Laurentian Channel walls. The corresponding trade-off is coarser vertical sampling immediately above deep-basin floors ($18$ to $20\ \text{m}$ at $125$ to $400\ \text{m}$, $30$ to $37\ \text{m}$ at $400$ to $500\ \text{m}$), meaning archived "bottom temperature" represents a layer-averaged near-bed state rather than a centimeter-scale benthic boundary measurement.
- **Implications for numerical stability and model configuration**: Operational testing confirmed that three numerical design choices materially govern stability and physical realism: (a) evaluating split-explicit barotropic wave CFL with `fractional_step_size` and the two-dimensional diagonal metric $\sqrt{\Delta x^{-2} + \Delta y^{-2}}$ rather than one-dimensional weight counts prevents sudden barotropic blowups; (b) restricting tidal velocity relaxation to the open-boundary sponge zone avoids artificial topographic divergence over steep shelf breaks; and (c) masking immersed solid-seabed cells on the native computational grid prior to NaN-normalized geographic reprojection prevents artificial cold/zero-value bleed into bottom-water diagnostics.
- **Implications for downstream Lagrangian coupling**: Because `TethysFlow` exports native-masked, geographically reprojected, self-describing Zarr stores with provenance metadata (`resolved_config.toml` and Lakehouse catalog entries), downstream particle-tracking models (e.g., `TethysDrift`) can advect biological stages without handling staggered C-grid offsets, halo indices, or map projections. However, coupled runs must disable analytic tidal superposition in the particle tracker whenever astronomical tides are already resolved in the hydrodynamic store, and trajectories entering the masked upper Bay of Fundy or coastal zones narrower than $2\ \text{km}$ must be interpreted with appropriate spatial caution.

# Conclusions

`TethysFlow` provides a self-contained, GPU-accelerated regional ocean modeling framework in Julia capable of integrating the $2.0\ \text{km}$, 32-level Scotian Shelf, southern Gulf of St. Lawrence, and southwestern Newfoundland margin within a $6\ \text{GiB}$ GPU memory budget. Combining a shelf-aligned Lambert Conformal Conic grid with rotated $\beta$-plane Coriolis, $500\ \text{m}$ Laurentian Channel vertical coverage, spatially resolved ERA5 bulk air-sea fluxes, four-edge `GLORYS12V1` radiation/sponge boundaries with coastal flood-filling, boundary-only TPXO9 tidal forcing, exact two-dimensional split-explicit barotropic wave CFL control, and `Float32` sponge/forcing device optimization yields stable, physically consistent integration at $\Delta t \approx 220$ to $320\ \text{s}$. Across the 2020 annual cycle, the hindcast achieves a $1.00\,^\circ\text{C}$ bottom-temperature RMSE ($r = 0.951$, $N = 2,104$ subsampled; full daily archive $N = 15,996$: RMSE $1.03\,^\circ\text{C}$, $r = 0.954$, Bias $-0.34\,^\circ\text{C}$) and characterizes the full $4.28\,^\circ\text{C}$ northeast-to-southwest benthic thermal gradient separating cold subpolar refugia (Southern GSL $2.49\,^\circ\text{C}$, Misaine Bank $3.24\,^\circ\text{C}$, N-ENS $4.02\,^\circ\text{C}$) from warm, Slope-Water-influenced central basins and western banks (Emerald Basin $8.16\,^\circ\text{C}$, CFA 4X $8.30\,^\circ\text{C}$, Western / Browns Bank $9.14\,^\circ\text{C}$).

Recognizing the model's explicit assumptions (hydrostatic $z$-level dynamics, monthly-mean lateral boundaries, coarse sea-ice thermodynamics without checkpointed `h_ice`, no explicit river plumes, and masked upper Bay of Fundy geometry), the completed 517-day production run leaves the following next steps:

- quantitative out-of-sample skill assessment using `holdout_fraction` against DFO/AZMP hydrographic transects, multispecies trawl bottom-temperature surveys, current-meter moorings, and seasonal Cabot Strait / Halifax Line volume-transport benchmarks (Sv) [@Loder_et_al_1998];
- extended `visualize.jl` diagnostics including kinetic energy, volume-averaged $T$/$S$ drift, adaptive $\Delta t$ distributions, cross-shelf transects (Halifax and Louisbourg), and spatial `M2/S2/N2` tidal-ellipse maps;
- transition from monthly-mean (`P1M-m`) to daily time-varying `GLORYS` lateral boundaries to capture synoptic Gulf Stream warm-core ring intrusions;
- incorporation of explicit St. Lawrence freshwater runoff and checkpointed sea-ice thermodynamics (dynamics, snow cover) for the southern Gulf of St. Lawrence; and
- coupling of the archived 3-hourly velocity and bottom-temperature fields to offline Lagrangian dispersal and benthic habitat models.

# Data and Visualization Availability

Source code, model configuration (`configs/scotian_shelf.toml`), validation scripts (`scripts/validate_hindcast.jl`), and regional characterization scripts (`media/characterize_regions.jl`) are available at [https://github.com/mum0n/TethysFlow](https://github.com/mum0n/TethysFlow). The interactive hydrodynamic temperature animation is published via GitHub Pages at [https://mum0n.github.io/TethysFlow/](https://mum0n.github.io/TethysFlow/) (built from `outputs/hydrodynamic_temperature_animation.mp4` via `make gh-pages`). Regional hydrography summaries in Table 3 and Figure 4 are archived in `media/regional_hydrography_summary.csv`.

# References

::: {#refs}
:::
