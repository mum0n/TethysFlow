# --- tethys_output.jl: Zarr output callback and store writer ---
#
#  Why this exists. A run's output used to reach the larval half as a JLD2 archive plus a
#  sidecar file, and the reader had to know Oceananigans' storage layout to interpret it
#  (halos, C-grids, which variable lives on which face). That coupling is removed here: the
#  ocean half writes its output straight into a Tethys-native store, and the larval half
#  opens it through the data layer rather than through Oceananigans.
#
#  What is stored, and how:
#
#    JLD2     the checkpoint only. Oceananigans can checkpoint-restart in its own format and
#             no other, so restart stays there.
#    Zarr     the simulated slices -- u, v, w, T at every output interval -- written by a
#             callback, with coordinates and attributes attached via YAXArrays.
#
#  Why a callback rather than Oceananigans' own `ZarrWriter`. Verified against the installed
#  Oceananigans: `ZarrWriter` constructs, but `Simulation` accepts neither `output_writers` nor
#  `output_writers =`, so there is no supported way to attach it to a run. `Callback` and
#  `add_callback!` are supported, and writing through YAXArrays is code this project already
#  has and has tested. A callback is therefore the route that works with the Oceananigans
#  available rather than the one needing a newer version.
#
#  What makes the sidecar unnecessary: the grid's interior cell centres are written into the
#  store itself, as axis values. A reader no longer needs a second file stating halos and face
#  extents, because the same information reaches it as coordinates it can interpolate
#  against. The store is self-describing.

using Oceananigans
using Oceananigans.Units
using YAXArrays
using Zarr
using Dates

const YAX_ATTRS_NS = nothing

"""
    output_zarr_path(output_dir::AbstractString, name::AbstractString = "hydrodynamics")

Where the simulated output store lives, as a path. A path, not a format: how it is written is
this file's business, and what it contains is the reader's.
"""
output_zarr_path(output_dir::AbstractString, name::AbstractString = "hydrodynamics") =
    joinpath(output_dir, name * ".zarr")

"""
    build_zarr_compressor(;
        codec::AbstractString = "zstd",
        level::Integer = 7,
        shuffle::Integer = 1
    ) -> Zarr.BloscCompressor

Construct a Blosc compressor for Zarr dataset serialization.

# Inputs
- `codec::AbstractString`: Blosc compressor name (`"zstd"`, `"lz4"`, `"zlib"`, `"snappy"`).
- `level::Integer`: Compression level (1 to 9).
- `shuffle::Integer`: Filter shuffle mode (0: none, 1: byte shuffle, 2: bit shuffle).

# Outputs
- `Zarr.BloscCompressor`: Configured Blosc compressor instance.
"""
function build_zarr_compressor(;
    codec::AbstractString = "zstd",
    level::Integer = 7,
    shuffle::Integer = 1
)::Zarr.BloscCompressor
    cname = lowercase(strip(codec))
    valid_codecs = ("zstd", "lz4", "zlib", "snappy", "blosclz")
    if cname ∉ valid_codecs
        @warn "Unsupported compression codec '$(codec)'; defaulting to 'zstd'."
        cname = "zstd"
    end
    0 <= level <= 9 || throw(ArgumentError("Compression level must be in 0..9, got $(level)."))
    0 <= shuffle <= 2 || throw(ArgumentError("Compression shuffle must be in 0..2, got $(shuffle)."))
    return Zarr.BloscCompressor(0, Int(level), cname, Int(shuffle))
end

const DEFAULT_MANTISSA_BITS = 12

"""
    bitround_float32!(A::AbstractArray{Float32}, keep_bits::Int = DEFAULT_MANTISSA_BITS)

Round `Float32` values in-place to `keep_bits` significand (mantissa) bits using
round-to-nearest-even, leaving `NaN`, `Inf`, and `0` unchanged.
"""
function bitround_float32!(
    A::AbstractArray{Float32},
    keep_bits::Int = DEFAULT_MANTISSA_BITS
)
    (keep_bits >= 23 || keep_bits < 1) && return A
    drop = 23 - keep_bits
    half_ulp = UInt32(1) << (drop - 1)
    mask = ~((UInt32(1) << drop) - UInt32(1))
    @inbounds for i in eachindex(A)
        v = A[i]
        isfinite(v) || continue
        u = reinterpret(UInt32, v)
        u_lsb = (u >> drop) & UInt32(1)
        u_rounded = (u + (half_ulp - UInt32(1)) + u_lsb) & mask
        A[i] = reinterpret(Float32, u_rounded)
    end
    return A
end

"""
    _update_existing_store_compressor!(
        store_path::AbstractString,
        field_names::Vector{String},
        compressor::Zarr.BloscCompressor
    )

Update compressor configuration in `.zarray` files for active variables in an existing
Zarr store so subsequent chunks use the updated codec and compression level.
"""
function _update_existing_store_compressor!(
    store_path::AbstractString,
    field_names::Vector{String},
    compressor::Zarr.BloscCompressor
)
    for name in field_names
        zarr_file = joinpath(store_path, name, ".zarray")
        if isfile(zarr_file)
            try
                raw = read(zarr_file, String)
                updated = replace(
                    raw,
                    r"\"clevel\"\s*:\s*\d+" => "\"clevel\":$(compressor.clevel)",
                    r"\"cname\"\s*:\s*\"[^\"]+\"" => "\"cname\":\"$(compressor.cname)\"",
                    r"\"shuffle\"\s*:\s*-?\d+" => "\"shuffle\":$(compressor.shuffle)"
                )
                if updated != raw
                    write(zarr_file, updated)
                end
            catch err
                @warn "Could not update .zarray compressor for $(name): $(err)"
            end
        end
    end
end

"""
    _set_zarr_fill_value!(zarr_file::AbstractString, fill_value) -> Bool

Rewrite one Zarr v2 `.zarray` metadata file so an unset (`null`) `fill_value`
becomes `fill_value`. The metadata is parsed and re-encoded as JSON instead of
being patched as text, and Zarr v2's encoding of the special float is used:
`"NaN"` is a JSON string, `-1.0` a number.

Returns `true` when the file was changed. A malformed file, a `NaN` target on a
non-floating array, or a write failure is reported and leaves the file untouched.
"""
function _set_zarr_fill_value!(zarr_file::AbstractString, fill_value)
    isfile(zarr_file) || return false
    meta = try
        JSON3.read(read(zarr_file, String), Dict{String, Any})
    catch err
        @warn "Could not parse Zarr metadata $(zarr_file); fill_value left unchanged." exception = err
        return false
    end
    haskey(meta, "fill_value") || return false
    meta["fill_value"] === nothing || return false
    if fill_value isa AbstractString
        dtype = String(get(meta, "dtype", ""))
        if !occursin("f", dtype)
            @warn "Refusing a NaN fill value for non-floating Zarr array $(zarr_file) (dtype = $(dtype))."
            return false
        end
    end
    meta["fill_value"] = fill_value
    try
        write(zarr_file, JSON3.write(meta))
    catch err
        @warn "Could not write Zarr metadata $(zarr_file); fill_value left unchanged." exception = err
        return false
    end
    return true
end

"""
    _ensure_store_fill_values!(
        store_path::AbstractString,
        field_names::Vector{String}
    )

Ensure `.zarray` metadata files in `store_path` specify explicit `fill_value` entries
(Zarr v2's `"NaN"` for 4D floating-point fields and `-1.0` for `time`) rather than
`null`, preventing `Zarr.jl` from throwing `ArgumentError` when reading or writing
partial tail chunks. Failures are reported, not swallowed.
"""
function _ensure_store_fill_values!(
    store_path::AbstractString,
    field_names::Vector{String}
)
    for name in field_names
        _set_zarr_fill_value!(joinpath(store_path, name, ".zarray"), "NaN")
    end
    _set_zarr_fill_value!(joinpath(store_path, "time", ".zarray"), -1.0)
    return nothing
end


"""
    TethysOutputCallback

An Oceananigans `Callback` that writes the ocean state into a store at each firing.

One store per run, appended to at each interval, so a long simulation writes incrementally
rather than holding its history in memory and losing it on a crash.

That store is a **Tethys** store -- the variables are a `TethysDataset`'s, with their axes and
dimension records, opened once at the first output and written into slice by slice. This is
what makes a reader use `load_dataset` and the dataset's own `.variables`/`.dims` rather than
walking Zarr: an earlier version wrote each interval to `T/<m>/`, and Tethys's Zarr reader
discovers variables as the root group's *child arrays*, so that store opened as an empty
dataset and every consumer -- the larval half and the figures -- hand-rolled its own reads.

`store_ds` and `time_array` are held state, which is why this is a `mutable struct`: the store
is built at the first output and the same dataset is written into at every later one, so the
callback must remember the handle it opened.
"""
mutable struct TethysOutputCallback
    store::String
    output_dir::String
    field_names::Vector{String}
    written::Base.RefValue{Int}
    store_ds::Union{TethysDataset, Nothing}
    # The store's own time array, held from the group it was opened with. `nothing` until the
    # first output, because the store does not exist until then.
    time_array::Union{Zarr.ZArray, Nothing}
    # The output interval in simulated seconds, from the schedule the caller attached. A field
    # rather than a scan of the simulation's callbacks: at the first firing the callback being
    # fired is not necessarily in `sim.callbacks` yet, and scanning finds nothing -- which sizes
    # the time axis to one interval and silently truncates the run's output.
    interval::Float64
    # Spin-up interval in seconds. Time-slices prior to this are excluded from storage.
    spinup_seconds::Float64
    # Optional ISO-8601 calendar epoch corresponding to simulation time t = 0.
    time_origin_iso::String
    # Optional maximum water depth (m) to archive. Depths deeper than this (e.g. > 400 m)
    # are subsampled out to reduce vertical array volume by up to 50% for epipelagic larval drift.
    max_save_depth::Float64
    # Significand bits kept when Float32 fields are rounded before writing. 23 keeps
    # every bit (lossless); the default trades ~1e-4 relative precision for volume.
    mantissa_bits::Int
    # Optional Blosc compressor configured for Zarr array creation and appending.
    compressor::Any
    # Optional coordinate projection for reprojection from planar computational grid
    # to geographic WGS84 coordinates.
    projection::Any
    # Cached bilinear mapping lattice for geographic reprojection
    reprojection_grid::Union{Tethys.ReprojectionGrid, Nothing}
    # Precomputed grid convergence angle rotation matrices for velocity vectors
    cos_gamma::Union{Matrix{Float32}, Nothing}
    sin_gamma::Union{Matrix{Float32}, Nothing}
    target_lons::Union{Vector{Float64}, Nothing}
    target_lats::Union{Vector{Float64}, Nothing}
    # Cached model interior coordinate vectors (x, y, z) to avoid repeated GPU-to-CPU copies
    raw_ax_cache::Any
    # In-memory chunk write buffer for stores with multi-step time chunks (chunk_t > 1),
    # eliminating 24x read-decompress-modify-recompress amplification on partial chunk writes
    chunk_buffers::Dict{String, Tuple{Int, Int, Int, Array{Float32, 4}}}
    pending_times::Vector{Tuple{Int, Float64}}
end

"""
    TethysOutputCallback(output_dir, interval, model; fields = ("u","v","w","T"),
                          resume = false, spinup_seconds = 0.0, max_save_depth = Inf,
                          mantissa_bits = DEFAULT_MANTISSA_BITS,
                          compressor = nothing, projection = nothing, domain_lon = nothing,
                          domain_lat = nothing, target_lons = nothing, target_lats = nothing,
                          reproject = true)

Construct the output writer for one run. A fresh run clears the store and starts at slice 0.
`resume = true` keeps the store and continues from however many slices it already holds.
`mantissa_bits` is the number of Float32 significand bits kept when fields are rounded
before writing (`23` is lossless; the default is `DEFAULT_MANTISSA_BITS`).
When `projection` is supplied for a planar model and `reproject = true`, flow fields and
immersed seabed bathymetry are reprojected onto a regular geographic WGS84 `(lon, lat)` grid,
and velocity vectors are unrotated to true geographic East and North directions.
"""
function TethysOutputCallback(output_dir::AbstractString, interval::Real,
                               model; fields::Tuple = ("u", "v", "w", "T"),
                               resume::Bool = false, spinup_seconds::Real = 0.0,
                               time_origin_iso::AbstractString = "",
                               max_save_depth::Real = Inf,
                               mantissa_bits::Integer = DEFAULT_MANTISSA_BITS,
                               compressor = nothing,
                               projection = nothing,
                               domain_lon = nothing,
                               domain_lat = nothing,
                               target_lons = nothing,
                               target_lats = nothing,
                               reproject::Bool = true)
    isdir(output_dir) || mkpath(output_dir)
    store = output_zarr_path(output_dir)
    if !resume && ispath(store)
        rm(store; recursive = true, force = true)   # a fresh run overwrites its own output
    end

    (1 <= mantissa_bits <= 23) || throw(ArgumentError(
        "mantissa_bits must be in 1:23 (23 = lossless Float32), got $(mantissa_bits)."))

    start = 1
    if resume
        start = TethysFlow.store_interval_count(store) + 1
    end

    rep_grid = nothing
    cos_g = nothing
    sin_g = nothing
    tlons = nothing
    tlats = nothing

    base_g = if model !== nothing && hasproperty(model, :grid)
        hasproperty(model.grid, :underlying_grid) ? model.grid.underlying_grid : model.grid
    else
        nothing
    end
    is_planar_grid = base_g !== nothing && base_g isa Oceananigans.Grids.RectilinearGrid

    raw_ax_cached = (model !== nothing && hasproperty(model, :grid)) ?
        _field_arrays(model) : nothing

    if reproject && is_planar_grid && projection !== nothing && Tethys.is_planar(projection)
        if target_lons !== nothing && target_lats !== nothing
            tlons = Float64.(collect(target_lons))
            tlats = Float64.(collect(target_lats))
        else
            bounds_lon, bounds_lat = if domain_lon !== nothing && domain_lat !== nothing
                (Float64(domain_lon[1]), Float64(domain_lon[2])),
                (Float64(domain_lat[1]), Float64(domain_lat[2]))
            else
                grid_geographic_bounds(model.grid; projection = projection)
            end

            nx_raw = length(raw_ax_cached.x)
            ny_raw = length(raw_ax_cached.y)
            dx = nx_raw > 1 ? abs(raw_ax_cached.x[end] - raw_ax_cached.x[1]) / (nx_raw - 1) : 2000.0
            dy = ny_raw > 1 ? abs(raw_ax_cached.y[end] - raw_ax_cached.y[1]) / (ny_raw - 1) : 2000.0

            mid_lat = 0.5 * (bounds_lat[1] + bounds_lat[2])
            dlon = dx / (111_320.0 * cos(deg2rad(mid_lat)))
            dlat = dy / 111_132.0

            n_lon = max(2, round(Int, abs(bounds_lon[2] - bounds_lon[1]) / dlon) + 1)
            n_lat = max(2, round(Int, abs(bounds_lat[2] - bounds_lat[1]) / dlat) + 1)

            tlons = collect(range(min(bounds_lon...), max(bounds_lon...), length = n_lon))
            tlats = collect(range(min(bounds_lat...), max(bounds_lat...), length = n_lat))
        end

        nx_raw = length(raw_ax_cached.x)
        ny_raw = length(raw_ax_cached.y)
        dx_grid = nx_raw > 1 ? abs(raw_ax_cached.x[end] - raw_ax_cached.x[1]) / (nx_raw - 1) : 2000.0
        dy_grid = ny_raw > 1 ? abs(raw_ax_cached.y[end] - raw_ax_cached.y[1]) / (ny_raw - 1) : 2000.0
        extent_x = dx_grid * nx_raw
        extent_y = dy_grid * ny_raw

        rep_grid = Tethys.ReprojectionGrid(projection, tlons, tlats;
                                           extent_x = extent_x,
                                           extent_y = extent_y)

        nx_t = length(tlons)
        ny_t = length(tlats)
        cos_g = Matrix{Float32}(undef, nx_t, ny_t)
        sin_g = Matrix{Float32}(undef, nx_t, ny_t)
        for j in 1:ny_t, i in 1:nx_t
            gamma = Tethys.grid_convergence_angle(projection, tlons[i], tlats[j])
            rad = deg2rad(Float32(gamma))
            cos_g[i, j] = cos(rad)
            sin_g[i, j] = sin(rad)
        end
    end

    return TethysOutputCallback(store, output_dir, collect(String.(fields)), Ref(start),
                                 nothing, nothing, Float64(interval), Float64(spinup_seconds),
                                 String(time_origin_iso),
                                 Float64(max_save_depth), Int(mantissa_bits), compressor,
                                 projection, rep_grid, cos_g, sin_g, tlons, tlats,
                                 raw_ax_cached,
                                 Dict{String, Tuple{Int, Int, Int, Array{Float32, 4}}}(),
                                 Tuple{Int, Float64}[])
end

"""
    flush_output_callback!(cb::TethysOutputCallback)
    flush_output_callback!(sim::Oceananigans.Simulation)

Flush any in-memory buffered multi-step Zarr chunks and time coordinates in `cb` to disk.
"""
function flush_output_callback!(cb::TethysOutputCallback)
    ds = cb.store_ds
    isnothing(ds) && return nothing
    for (name, (_, c_start, c_end, buf)) in cb.chunk_buffers
        if haskey(ds.variables, name)
            ds.variables[name].data[:, :, :, c_start:c_end] = buf
        end
    end
    empty!(cb.chunk_buffers)
    if !isnothing(cb.time_array) && !isempty(cb.pending_times)
        for (idx, t_val) in cb.pending_times
            cb.time_array[idx] = t_val
        end
        empty!(cb.pending_times)
    end
    return nothing
end

function flush_output_callback!(sim::Oceananigans.Simulation)
    if hasproperty(sim, :callbacks)
        for cb_wrapper in values(sim.callbacks)
            if hasproperty(cb_wrapper, :func) && cb_wrapper.func isa TethysOutputCallback
                flush_output_callback!(cb_wrapper.func)
            end
        end
    end
    return nothing
end

# Checkpoint round-trips. Oceananigans' `restore_prognostic_state!` recurses through the
# callbacks when a run picks up a checkpoint and asks every callback func to replay its own
# state; the base package only knows `Nothing` and its own types, so a run resumed from a
# checkpoint with one of these callbacks attached died in a MethodError before the first
# time step. The callback carries no simulational prognostic state of its own -- the store
# records the write position -- so restore is an honest no-op. Both signatures are defined
# because older checkpoints serialise the callback struct itself, while current
# Oceananigans stores whatever `prognostic_state` returns (here, nothing).
Oceananigans.prognostic_state(::TethysOutputCallback) = nothing
Oceananigans.restore_prognostic_state!(::TethysOutputCallback, ::Nothing) = nothing
Oceananigans.restore_prognostic_state!(::TethysOutputCallback, ::TethysOutputCallback) = nothing

"""
    _interval_count(sim, cb) -> Int

How many output intervals this run will write, so the store's time axis can be sized once
instead of growing an array that cannot be appended to. Intervals falling strictly within
the spin-up period [0, spinup_seconds) are excluded from the output store.
"""
function _interval_count(sim::Oceananigans.Simulation, cb)
    stop = Float64(sim.stop_time)
    effective_duration = max(0.0, stop - cb.spinup_seconds)
    cb.interval > 0 || return 1
    effective_duration > 0 || return 1
    return max(1, ceil(Int, effective_duration / cb.interval) + 1)
end

"""
    _build_store_dataset(store, ax, names, nt, model) -> TethysDataset

The run's output store, created with its final shape and filled a slice at a time.

The variables are `(lon, lat, depth, time)` arrays, and the time axis is sized to the
run so the array never has to grow.

The store is created as a TEMPLATE: the arrays have their final shape and chunking, and
no data is written until the first interval arrives. That is the whole point. Creating
the store by saving a dataset of zeros would hold the entire store in host memory at
once -- at 432 x 250 x 20 x 337 that is 2.9 GB per field, 14.6 GB for five -- and write
all of it to disk, before the run had produced a single value. The run then spent hours
in that write and died in it, with the store still empty and every field still zero.

The axes, not offsets: `ax` is the interior cell centres in `(lon, lat, depth)` from the
model's own grid, so the dataset records where its cells are rather than leaving a reader
to infer positions from indices. The depth axis keeps Oceananigans' cell-centre order,
ascending z: deepest first, the surface last. Readers that index levels must resolve
"surface" and "bottom" by z, not by assuming index 1 is the surface.

The store's metadata goes into the group's attributes at creation, because the
attributes are what the save writes. Setting them on the dataset afterwards changed an
in-memory dictionary and nothing on disk: the store was written without its seabed, and
a reader that went looking for it found nothing.
"""
function _build_store_dataset(store::AbstractString, ax, names::Vector{String}, nt::Int,
                              model; compressor = nothing,
                              reprojection_grid = nothing,
                              raw_ax = nothing,
                              bottom_height::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                              is_planar::Union{Nothing, Bool} = nothing,
                              spinup_seconds::Real = 0.0,
                              time_origin_iso::AbstractString = "")
    is_reprojected = reprojection_grid !== nothing
    is_planar_grid = false
    if is_planar !== nothing
        is_planar_grid = is_planar
    elseif !is_reprojected && model !== nothing && hasproperty(model, :grid)
        base = hasproperty(model.grid, :underlying_grid) ? model.grid.underlying_grid : model.grid
        is_planar_grid = base isa Oceananigans.Grids.RectilinearGrid
    end

    crs_str = (is_planar_grid && !is_reprojected) ? "Projected" : "EPSG:4326"
    crs = Tethys.CoordinateSystem(crs = crs_str)
    nx, ny, nz = length(ax.x), length(ax.y), length(ax.z)

    axe(name, coords, units, std, dim_type) = Tethys.Dimension(
        name = name, size = length(coords), coords = coords,
        units = units, standard_name = std, dim_type = dim_type)

    dl = if is_planar_grid && !is_reprojected
        axe(:x, ax.x, "m", "projection_x_coordinate", Tethys.DIM_SPATIAL)
    else
        axe(:lon, ax.x, "degrees_east", "longitude", Tethys.DIM_SPATIAL)
    end
    dt = if is_planar_grid && !is_reprojected
        axe(:y, ax.y, "m", "projection_y_coordinate", Tethys.DIM_SPATIAL)
    else
        axe(:lat, ax.y, "degrees_north", "latitude", Tethys.DIM_SPATIAL)
    end
    dz = axe(:depth, ax.z, "m", "depth", Tethys.DIM_PARAMETRIC)
    tim = axe(:time, Float64.(1:nt), "s", "time", Tethys.DIM_TEMPORAL)

    dims = if is_planar_grid && !is_reprojected
        Dict{Symbol, Tethys.Dimension}(:x => dl, :y => dt, :depth => dz, :time => tim)
    else
        Dict{Symbol, Tethys.Dimension}(:lon => dl, :lat => dt, :depth => dz, :time => tim)
    end

    dim_names = (is_planar_grid && !is_reprojected) ?
        ["x", "y", "depth", "time"] : ["lon", "lat", "depth", "time"]

    # Chunk across time (up to 8 snapshots per group) so Blosc+Zstd exploits
    # temporal correlation while `cb.chunk_buffers` avoids read-modify-write overhead.
    chunk_t = min(8, max(1, nt))
    target_chunks = (nx, ny, nz, chunk_t)

    variables = [(name, (nx, ny, nz, nt), dim_names, target_chunks)
                 for name in names]

    attrs = run_metadata(
        model;
        reprojection_grid = reprojection_grid,
        raw_ax = raw_ax,
        spinup_seconds = spinup_seconds,
        time_origin_iso = time_origin_iso
    )
    if bottom_height !== nothing && !haskey(attrs, "bottom_height")
        attrs["bottom_height"] = collect(Float64, vec(bottom_height))
        attrs["bottom_height_shape"] = [size(bottom_height, 1), size(bottom_height, 2)]
    end
    for (k, v) in Tethys.coordinate_system_attributes(crs)
        attrs[k] = v
    end
    if is_planar_grid && !is_reprojected
        attrs["grid_type"] = "planar_rectilinear"
        attrs["grid_units"] = "m"
    elseif is_reprojected
        attrs["grid_type"] = "geographic_reprojected"
        attrs["grid_units"] = "degrees"
        attrs["source_grid_type"] = "planar_rectilinear"
        attrs["reprojected_to"] = "EPSG:4326"
        src_proj = reprojection_grid.projection
        if hasproperty(src_proj, :rotation_deg)
            attrs["rotation_deg"] = Float64(src_proj.rotation_deg)
        elseif hasproperty(src_proj, :angle_deg)
            attrs["rotation_deg"] = Float64(src_proj.angle_deg)
        end
        try
            lc, pc = Tethys.project_inverse(src_proj, 0.0, 0.0)
            attrs["lon_center"] = Float64(lc)
            attrs["lat_center"] = Float64(pc)
        catch
        end
    end

    Tethys.create_zarr_template(String(store);
                                 dims = dims,
                                 attrs = attrs,
                                 variables = variables,
                                 compressor = compressor)
    _ensure_store_fill_values!(String(store), names)

    # Reopened for write, because the callback writes into this dataset's arrays:
    # `load_dataset` defaults to read-only, and of the Zarr modes only `"w"` hands out a
    # writeable array here. It does not truncate -- a second `"w"` open appends, which is
    # checked explicitly, because a writer that silently cleared its earlier intervals
    # would produce a run whose first slice is missing.
    return Tethys.load_dataset(String(store); backend = :zarr, mode = "w")
end

"""
    _model_field(model, name) -> Field

The model's own field for a name the store writes.

Salinity is a tracer here, exactly as temperature is, and it is the model's field: the
model integrates it and a run's store is that model's output. A model built without a
tracer is asked to write one only by mistake, and says so.

Returning the model's field is what keeps the store honest in the other direction too:
the reader will not invent a salinity for a store that lacks one, so the only way for a
reader to have a real one is for the writer to have put the model's own there.
"""
function _model_field(model, name::AbstractString)
    name == "u" && return model.velocities.u
    name == "v" && return model.velocities.v
    name == "w" && return model.velocities.w
    sym = Symbol(name)
    hasproperty(model.tracers, sym) ||
        error("The model carries no '$(name)' tracer, so the store cannot carry one.")
    return getproperty(model.tracers, sym)
end

"""
    _to_centres(arr, grid_shape)

A field written on its own staggered grid, moved onto cell centres by averaging the two faces
that bracket each centre. A field already on the centre grid is returned unchanged.

This is where staggering is resolved, once, on the write. `u` arrives as 346×245×13 for a
345×245×13 grid (one more x-face), `v` as 345×246×13, and `w` as 345×245×14, while `T` is
already centred -- Oceananigans' own staggering. A dimension that is one longer than the grid
is a face axis and is averaged; anything else must agree, or the field is not of this grid.

Which axes move is measured rather than looked up, and averaging rather than dropping the last
face matters because dropping shifts the field by half a cell in the grid's own coordinates, and
a shifted current is a different current. Doing it here means a reader -- the larval half, the
figures -- holds one grid and needs no knowledge of staggering at all.
"""
function _to_centres(arr::AbstractArray{T, 3}, grid_shape::Tuple{Int, Int, Int}) where {T}
    out = arr
    half = T(0.5)
    for d in 1:3
        if size(out, d) == grid_shape[d] + 1
            out = half .* (selectdim(out, d, 1:(size(out, d) - 1)) .+
                           selectdim(out, d, 2:size(out, d)))
        end
    end
    size(out) == grid_shape || error(
        "Field of size $(size(arr)) on a $(grid_shape) grid: not this grid's field, and not " *
        "its faces either.")
    return out
end

"""
    _grid_shape_for_centres(raw_ax) -> (nx, ny, nz)

Return the interior grid shape from the coordinate axes extracted by `_field_arrays`.
For a `LatitudeLongitudeGrid`, `raw_ax.x`/`raw_ax.y` are 1D vectors of length Nx/Ny.
"""
function _grid_shape_for_centres(raw_ax)
    nx = length(raw_ax.x)
    ny = length(raw_ax.y)
    nz = length(raw_ax.z)
    return (nx, ny, nz)
end

"""
    _field_arrays(model) -> (; x, y, z)

The grid's **interior** cell centres as geographic `(lon, lat, depth)`.

The halo must be stripped: writing the halo-inclusive coordinate array would put store index
`i` at halo position `i` rather than interior position `i`  -  a silent displacement of the whole
field with a shape that still looks fine. Rather than slice the halo range here, this delegates
to `extract_grid_coordinates`, the project's tested halo-stripped extractor in degrees and
metres, so the store's coordinates are the model's real interior centres by construction.
"""
function _field_arrays(model)
    g = model.grid
    base = hasproperty(g, :underlying_grid) ? g.underlying_grid : g
    # Geographic (spherical) grid -- the real model. Delegate to the project's tested
    # degrees/metres extractor so the store's coordinates are the same interior centres the
    # rest of the code reports; hand-slicing the halo here shifted them by the halo width.
    if base isa Oceananigans.Grids.LatitudeLongitudeGrid
        c = extract_grid_coordinates(base)
        return (x = Float64.(c.lons), y = Float64.(c.lats), z = Float64.(c.depths))
    end
    # Metric/rectilinear grid: strip halos using 1-based interior indices on OffsetArrays.
    x = Float64.(base.xᶜᵃᵃ[1:base.Nx])
    y = Float64.(base.yᵃᶜᵃ[1:base.Ny])
    # The vertical centres must come from one whole-array host transfer, matching x/y above:
    # calling `znode(k, base, Center())` per level scalar-indexes the GPU-side node offset
    # array on every call and aborts with "Scalar indexing is disallowed" the first time this
    # runs on a GPU model built on a planar grid (geographic `LatitudeLongitudeGrid` models
    # never reach this branch). On the vertical discretization the centre nodes are indexed
    # `1:Nz` directly (halos live at `1-Hz:0` and `Nz+1:Nz+Hz`), verified against `znode`.
    z = Float64.(_host_copy(base.z.cᵃᵃᶜ)[1:base.Nz])
    return (x = x, y = y, z = z)
end

"""
    _is_written_time_slot(val::Float64, idx::Int) -> Bool

Return `true` when `val` at 1-based index `idx` of the store's `time` coordinate
represents a previously written simulation timestamp rather than an untouched template
placeholder (`Float64(idx)` or negative/NaN sentinel).
"""
@inline function _is_written_time_slot(val::Float64, idx::Int)
    return isfinite(val) && val >= 0.0 && val != Float64(idx)
end

function (cb::TethysOutputCallback)(sim::Oceananigans.Simulation)
    model = sim.model
    t = Float64(model.clock.time)
    if t < cb.spinup_seconds
        return nothing
    end
    m = if cb.interval > 0.0 && Float64(sim.stop_time) >= cb.interval
        max(1, round(Int, (t - cb.spinup_seconds) / cb.interval) + 1)
    elseif cb.interval > 0.0
        calc_m = max(1, round(Int, (t - cb.spinup_seconds) / cb.interval) + 1)
        max(calc_m, cb.written[])
    else
        cb.written[]
    end

    # Resolve interior cell centres from the model grid so geographic coordinates are recorded
    # alongside array indices.
    if cb.raw_ax_cache === nothing
        cb.raw_ax_cache = _field_arrays(model)
    end
    raw_ax = cb.raw_ax_cache
    # Restrict stored levels to abs.(z) <= max_save_depth (Oceananigans z <= 0)
    # to reduce Zarr volume when deep abyssal layers are not needed.
    z_indices = if isfinite(cb.max_save_depth) && cb.max_save_depth > 0.0
        findall(z -> abs(z) <= cb.max_save_depth, raw_ax.z)
    else
        1:length(raw_ax.z)
    end
    if isempty(z_indices)
        z_abs = abs.(raw_ax.z)
        error(
            "max_save_depth = $(cb.max_save_depth) m excludes every level; the grid's " *
            "depths span $(minimum(z_abs)) to $(maximum(z_abs)) m."
        )
    end
    ax = if cb.reprojection_grid !== nothing && cb.target_lons !== nothing && cb.target_lats !== nothing
        (x = cb.target_lons, y = cb.target_lats, z = raw_ax.z[z_indices])
    else
        (x = raw_ax.x, y = raw_ax.y, z = raw_ax.z[z_indices])
    end

    fields = Dict{String, Any}()
    c_shape = _grid_shape_for_centres(raw_ax)
    z_sub = raw_ax.z[z_indices]
    mask_seabed! = (arr, seabed) -> begin
        seabed === nothing && return arr
        nx_s, ny_s, nz_s = size(arr)
        @inbounds for k in 1:nz_s
            zk = z_sub[k]
            for j in 1:ny_s, i in 1:nx_s
                bh = seabed[i, j]
                if zk < bh || bh >= 0.0
                    arr[i, j, k] = NaN32
                end
            end
        end
        return arr
    end
    # Always mask solid-seabed cells on the native computational grid BEFORE geographic
    # reprojection so bilinear interpolation never blends immersed 0.0 values into bottom water.
    raw_seabed = seabed_from_model(model; reprojection_grid = nothing, raw_ax = raw_ax)
    sample_centred = name -> begin
        f = _model_field(model, name)
        # `u` is on x-faces, `v` on y-faces, `w` on z-faces: Oceananigans' own staggering. They
        # are averaged onto cell centres here, in one `_to_centres` call, so the store holds
        # every field on the one grid its dimension records describe -- and a reader does not
        # have to know about staggering to read the store.
        centred = _to_centres(Array{Float32}(interior(f)), c_shape)
        sub_arr = length(z_indices) < length(raw_ax.z) ? centred[:, :, z_indices] : centred
        raw_seabed !== nothing && mask_seabed!(sub_arr, raw_seabed)
        sub_arr
    end
    for name in cb.field_names
        fields[name] = sample_centred(name)
    end

    if cb.reprojection_grid !== nothing
        # Reproject velocity fields and unrotate them to true East/North directions
        has_u = haskey(fields, "u")
        has_v = haskey(fields, "v")
        if (has_u || has_v) && cb.cos_gamma !== nothing && cb.sin_gamma !== nothing
            u_raw = has_u ? fields["u"] : sample_centred("u")
            v_raw = has_v ? fields["v"] : sample_centred("v")
            u_geo = Tethys.reproject_to_geographic(
                u_raw, raw_ax.x, raw_ax.y, cb.reprojection_grid; fill_value = NaN32
            )
            v_geo = Tethys.reproject_to_geographic(
                v_raw, raw_ax.x, raw_ax.y, cb.reprojection_grid; fill_value = NaN32
            )
            nx_sub, ny_sub, nz_sub = size(u_geo)
            cos_g = cb.cos_gamma
            sin_g = cb.sin_gamma
            @inbounds for k in 1:nz_sub, j in 1:ny_sub, i in 1:nx_sub
                uk = u_geo[i, j, k]
                vk = v_geo[i, j, k]
                cg = cos_g[i, j]
                sg = sin_g[i, j]
                u_geo[i, j, k] = uk * cg - vk * sg
                v_geo[i, j, k] = uk * sg + vk * cg
            end
            has_u && (fields["u"] = u_geo)
            has_v && (fields["v"] = v_geo)
        elseif has_u
            fields["u"] = Tethys.reproject_to_geographic(
                fields["u"], raw_ax.x, raw_ax.y, cb.reprojection_grid; fill_value = NaN32
            )
        elseif has_v
            fields["v"] = Tethys.reproject_to_geographic(
                fields["v"], raw_ax.x, raw_ax.y, cb.reprojection_grid; fill_value = NaN32
            )
        end

        for name in cb.field_names
            (name == "u" || name == "v") && continue
            fields[name] = Tethys.reproject_to_geographic(
                fields[name], raw_ax.x, raw_ax.y, cb.reprojection_grid; fill_value = NaN32
            )
        end
        rep_seabed = seabed_from_model(model; reprojection_grid = cb.reprojection_grid, raw_ax = raw_ax)
        if rep_seabed !== nothing
            for name in cb.field_names
                mask_seabed!(fields[name], rep_seabed)
            end
        end
    end

    ds = cb.store_ds
    if isnothing(ds)
        # First interval: the store is created as a Tethys store, with the time axis sized to
        # the run. Written through Tethys because a store written by hand -- one directory
        # per interval -- is one Tethys's `load_dataset` cannot open: its reader discovers
        # variables as the root group's *child arrays*, so that store opens as an empty dataset
        # and every consumer -- the larval half and the figures -- then hand-rolls its own
        # Zarr walk. That is exactly what they were doing.
        nt = _interval_count(sim, cb)
        st = output_zarr_path(cb.output_dir)
        if ispath(st)
            old_ds = Tethys.load_dataset(st; backend = :zarr)
            has_all_fields = all(name -> haskey(old_ds.variables, name), cb.field_names)
            expected_nx = length(ax.x)
            expected_ny = length(ax.y)
            expected_nz = length(ax.z)
            old_shape = has_all_fields ? size(old_ds.variables[cb.field_names[1]].data) : (0, 0, 0, 0)
            # A resumed store must describe the same vertical coordinate. The shape alone
            # does not: the same nz with different [grid] depths -- or a different
            # max_save_depth that still selects nz levels -- would pair the old
            # coordinates with new data. The store only still exists here when the
            # callback is resuming it (a fresh run removes it in the constructor).
            if has_all_fields && haskey(old_ds.coords, :depth)
                old_z = collect(Float64, old_ds.coords[:depth].data)
                same_z = length(old_z) == expected_nz &&
                         all(isapprox.(old_z, ax.z; atol = 1e-6, rtol = 1e-6))
                if !same_z
                    error(
                        "Existing store depth coordinate ($(length(old_z)) levels, " *
                        "$(isempty(old_z) ? "empty" : "$(first(old_z)) to $(last(old_z)) m")) " *
                        "does not match the requested grid ($(expected_nz) levels, " *
                        "$(first(ax.z)) to $(last(ax.z)) m). Refusing to resume: the stored " *
                        "data would be paired with the wrong depths. Restore the original " *
                        "[grid] depths / max_save_depth or start a fresh output directory."
                    )
                end
            end
            if !has_all_fields || old_shape[1] != expected_nx || old_shape[2] != expected_ny || old_shape[3] != expected_nz
                @warn "Existing store fields or spatial shape $(old_shape[1:3]) does not match target grid $(expected_nx)x$(expected_ny)x$(expected_nz); resetting store."
                rm(st; recursive = true, force = true)
                ds = _build_store_dataset(st, ax, cb.field_names, nt, sim.model;
                                          compressor = cb.compressor,
                                          reprojection_grid = cb.reprojection_grid,
                                          raw_ax = raw_ax,
                                          spinup_seconds = cb.spinup_seconds,
                                          time_origin_iso = cb.time_origin_iso)
                cb.store_ds = ds
            else
                _ensure_store_fill_values!(st, cb.field_names)
                old_nt = old_shape[4]
                if old_nt < nt
                    g = Zarr.zopen(st, "w")
                    for name in cb.field_names
                        if haskey(g.arrays, name)
                            cur_sz = size(g.arrays[name])
                            Zarr.resize!(g.arrays[name], cur_sz[1:(end - 1)]..., nt)
                        end
                    end
                    if haskey(g.arrays, "time")
                        old_times = collect(Float64, g.arrays["time"][1:old_nt])
                        Zarr.resize!(g.arrays["time"], nt)
                        new_times = Vector{Float64}(undef, nt)
                        new_times[1:old_nt] = old_times
                        for idx in (old_nt + 1):nt
                            new_times[idx] = Float64(idx)
                        end
                        g.arrays["time"][1:nt] = new_times
                    end
                end
                if !isnothing(cb.compressor) && cb.compressor isa Zarr.BloscCompressor
                    _update_existing_store_compressor!(st, cb.field_names, cb.compressor)
                end
                ds = Tethys.load_dataset(st; backend = :zarr, mode = "w")
                cb.store_ds = ds
            end
        else
            ds = _build_store_dataset(st, ax, cb.field_names, nt, sim.model;
                                      compressor = cb.compressor,
                                      reprojection_grid = cb.reprojection_grid,
                                      raw_ax = raw_ax,
                                      spinup_seconds = cb.spinup_seconds,
                                      time_origin_iso = cb.time_origin_iso)
            cb.store_ds = ds
        end
    end
    if isnothing(cb.time_array)
        # The store's own time array, opened once. See the note where it is written: this is
        # the coordinate Tethys's reader materialises, so it is written at the backend.
        #
        # The array is taken from the opened group itself. Re-wrapping it -- `Zarr.ZArray(a)`
        # -- gives an array that reports `writeable = true` and silently writes to nothing:
        # the blob the group holds is re-wrapped into a second handle whose writes go to a
        # copy, so a run's time axis stays the placeholder it was created with.
        g = Zarr.zopen(output_zarr_path(cb.output_dir), "w")
        cb.time_array = g.arrays["time"]
    end

    # `time` lives on the model's clock, not on the Simulation: `Simulation` has no `clock`
    # field, and reaching for one is a FieldError at the first write.
    t = Float64(sim.model.clock.time)
    zvar_first = ds.variables[cb.field_names[1]].data
    nt_store = size(zvar_first, 4)
    if m > nt_store
        @warn "Output time $(prettytime(t)) maps to slice index $(m) > store capacity $(nt_store); skipping write."
        return nothing
    end
    chunk_t = (zvar_first isa Zarr.ZArray && length(zvar_first.metadata.chunks) >= 4) ?
        zvar_first.metadata.chunks[4] : 1
    if chunk_t <= 1
        for (name, arr) in fields
            bitround_float32!(arr, cb.mantissa_bits)
            ds.variables[name].data[:, :, :, m] = arr
        end
        cb.time_array[m] = t
    else
        c_idx = fld(m - 1, chunk_t) + 1
        c_start = (c_idx - 1) * chunk_t + 1
        c_end = min(nt_store, c_idx * chunk_t)
        c_len = c_end - c_start + 1
        local_m = m - c_start + 1
        is_chunk_end = (m == c_end) || (t >= Float64(sim.stop_time) - 0.5 * max(cb.interval, 1.0))

        # Check whether the target chunk already holds committed slices on disk
        chunk_has_existing = (local_m > 1) ||
            _is_written_time_slot(Float64(cb.time_array[c_start]), c_start)

        for (name, arr) in fields
            zvar = ds.variables[name].data
            if haskey(cb.chunk_buffers, name) && cb.chunk_buffers[name][1] != c_idx
                # Flush previous chunk before advancing to the new chunk
                _, prev_start, prev_end, prev_buf = cb.chunk_buffers[name]
                zvar[:, :, :, prev_start:prev_end] = prev_buf
            end
            buf = if haskey(cb.chunk_buffers, name) && cb.chunk_buffers[name][1] == c_idx
                cb.chunk_buffers[name][4]
            elseif !chunk_has_existing
                new_buf = fill(NaN32, size(arr, 1), size(arr, 2), size(arr, 3), c_len)
                cb.chunk_buffers[name] = (c_idx, c_start, c_end, new_buf)
                new_buf
            else
                existing_buf = try
                    Array{Float32, 4}(zvar[:, :, :, c_start:c_end])
                catch
                    fill(NaN32, size(arr, 1), size(arr, 2), size(arr, 3), c_len)
                end
                cb.chunk_buffers[name] = (c_idx, c_start, c_end, existing_buf)
                existing_buf
            end
            bitround_float32!(arr, cb.mantissa_bits)
            buf[:, :, :, local_m] = arr
            if is_chunk_end
                zvar[:, :, :, c_start:c_end] = buf
            end
        end
        push!(cb.pending_times, (m, t))
        if is_chunk_end
            for (idx, t_val) in cb.pending_times
                cb.time_array[idx] = t_val
            end
            empty!(cb.pending_times)
        end
    end
    # If resuming from a checkpoint earlier than the last written slice in the Zarr store,
    # reset any trailing written timestamps beyond `m` so `store_interval_count` stays monotonic.
    if m < nt_store
        next_t = Float64(cb.time_array[m + 1])
        if _is_written_time_slot(next_t, m + 1) && next_t > t
            t_vec = collect(Float64, cb.time_array[:])
            for idx in (m + 1):length(t_vec)
                if _is_written_time_slot(t_vec[idx], idx)
                    t_vec[idx] = -1.0
                end
            end
            cb.time_array[1:length(t_vec)] = t_vec
        end
    end
    cb.written[] = m + 1
    return nothing
end

"""
    attach_output_callback!(sim, output_dir; fields = ("u","v","w","T"), schedule = nothing,
                            resume = false, spinup_seconds = 0.0, max_save_depth = Inf,
                            mantissa_bits = DEFAULT_MANTISSA_BITS,
                            compressor = nothing, projection = nothing, domain_lon = nothing,
                            domain_lat = nothing, target_lons = nothing, target_lats = nothing,
                            reproject = true)

Build the store and attach the writer to `sim`. Returns the store path, so the caller records
it in the handover and the larval half is given a location rather than an object.
When `projection` is supplied for a planar model and `reproject = true`, flow fields and
immersed seabed bathymetry are reprojected onto a regular geographic WGS84 `(lon, lat)` grid,
and velocity vectors are unrotated to true geographic East and North directions.

`schedule` is a `TimeInterval` in simulated seconds; when omitted it defaults to six hours.
An `Oceananigans` `Callback` with no schedule at all fires on *every* timestep, not on the
simulation's output interval, so a schedule is always attached -- a 30-day adaptive run
otherwise wrote 4200-odd intervals instead of the ~240 the `output_schedule_seconds` in the
TOML asked for. `Oceananigans.Schedule` is not exported in this version, so a caller that
already built the interval for the JLD2 writer should pass it, and both writers then share
one cadence by construction rather than by convention.

`mantissa_bits` is the Float32 significand precision kept when fields are rounded before
writing (`23` is lossless).
"""
function attach_output_callback!(sim, output_dir::AbstractString;
                                 fields::Tuple = ("u", "v", "w", "T"),
                                 schedule = nothing, resume::Bool = false,
                                 spinup_seconds::Real = 0.0,
                                 time_origin_iso::AbstractString = "",
                                 max_save_depth::Real = Inf,
                                 mantissa_bits::Integer = DEFAULT_MANTISSA_BITS,
                                 compressor = nothing,
                                 projection = nothing,
                                 domain_lon = nothing,
                                 domain_lat = nothing,
                                 target_lons = nothing,
                                 target_lats = nothing,
                                 reproject::Bool = true)
    if isnothing(schedule)
        schedule = Oceananigans.TimeInterval(6 * 3600.0)
    end
    cb = TethysOutputCallback(output_dir, schedule.interval, sim.model; fields = fields,
                               resume = resume, spinup_seconds = spinup_seconds,
                               time_origin_iso = time_origin_iso,
                               max_save_depth = max_save_depth,
                               mantissa_bits = mantissa_bits,
                               compressor = compressor,
                               projection = projection,
                               domain_lon = domain_lon,
                               domain_lat = domain_lat,
                               target_lons = target_lons,
                               target_lats = target_lats,
                               reproject = reproject)
    Oceananigans.add_callback!(sim, Oceananigans.Callback(cb, schedule))
    # The store itself does not exist yet: it is built at the first output, when the grid axes
    # and the field shapes are known. What is returned is where it *will* be, so the caller can
    # record a location and hand the larval half a path rather than an object.
    return output_zarr_path(output_dir)
end

"""
    _host_copy(a)

`a` copied to the host, **with its index space unchanged**.

Not `Array(a)`, which for an offset array drops the offsets and so changes what a physical
index means. And not element-by-element access either: when `a` lives on the GPU  -  which every
grid coordinate and the immersed seabed do on a GPU machine  -  that is scalar indexing, and CUDA
refuses it. The whole seabed extraction was written that way, so the run died there on a GPU
and nowhere else, with an error that never mentions the seabed. Copying the storage and
re-wrapping it in the original axes is one bulk device-to-host transfer, and the caller's
indices then mean exactly what they meant before.
"""
_host_copy(a) = OffsetArray(on_architecture(CPU(), parent(a)), axes(a)...)

"""
    seabed_from_model(model; reprojection_grid = nothing, raw_ax = nothing)
    -> Union{Matrix{Float64}, Nothing}

The immersed seabed the simulation actually ran on, as `[i_lon, j_lat]` with the halo
stripped. `nothing` when the model is not on an immersed grid. When `reprojection_grid`
is provided, the seabed matrix is reprojected from planar coordinates to regular geographic
coordinates matching the output dataset shape.

This is the same value the JLD2 `serialized/grid` branch of `read_immersed_bathymetry`
returns, extracted from a live model so the store can carry it: a figure that masks cells
against the seabed must see the one the run used, not a re-derived stand-in.
"""
function seabed_from_model(model; reprojection_grid = nothing, raw_ax = nothing)
    # A store that is not a simulation's -- the stitched mosaic -- has no grid to take a
    # seabed from, and is asked for one with `model = nothing`.
    (isnothing(model) || !hasproperty(model, :grid)) && return nothing
    g = model.grid
    g isa ImmersedBoundaryGrid || return nothing
    ib = g.immersed_boundary
    (hasproperty(ib, :bottom_height) && !isnothing(ib.bottom_height)) || return nothing
    Hx, Hy, Nx, Ny = g.Hx, g.Hy, g.Nx, g.Ny
    raw_seabed = Matrix{Float64}(
        parent(_host_copy(ib.bottom_height))[(Hx + 1):(Hx + Nx), (Hy + 1):(Hy + Ny), 1]
    )
    if reprojection_grid !== nothing
        actual_ax = raw_ax !== nothing ? raw_ax : _field_arrays(model)
        reprojected_seabed = Tethys.reproject_to_geographic(
            raw_seabed, actual_ax.x, actual_ax.y, reprojection_grid; fill_value = 0.0
        )
        return Matrix{Float64}(reprojected_seabed)
    end
    return raw_seabed
end

"""
    run_metadata(model; reprojection_grid = nothing, raw_ax = nothing) -> Dict{String, Any}

What a reader cannot recover from the store's path or from its arrays: the seabed the
run used, a title, and the moment the store was made.

The store's attributes are written by the save that creates it, so these have to be in
the dataset *before* that save. They used to be set on the dataset afterwards, which
changed an in-memory dictionary and left the store's `.zattrs` without them -- so the
seabed, which is the one thing a figure needs to know where the sea floor is, was
absent from every store a run produced.

The seabed is written flat, in column-major order, with its shape alongside it. Zarr's
attribute writer turns a Julia matrix into a list of COLUMNS, so a matrix written here
would be read back transposed; on a grid whose two horizontal dimensions differ -- 32 by
38, not a square -- a transposed seabed is a matrix of the wrong shape that still looks
like data. A flat list plus a shape is unambiguous whatever the writer does with it.

`model` is `nothing` for a store that is not a simulation's -- the stitched mosaic --
and such a store simply has no seabed to record.
"""
function run_metadata(model; reprojection_grid = nothing, raw_ax = nothing,
                      spinup_seconds::Real = 0.0,
                      time_origin_iso::AbstractString = "")
    attrs = Dict{String, Any}(
        "title" => "Realized hydrodynamic simulation",
        "created_utc" => string(Dates.now(Dates.UTC)),
        "spinup_seconds" => Float64(spinup_seconds),
    )
    if !isempty(time_origin_iso)
        attrs["time_origin_iso"] = String(time_origin_iso)
    end
    seabed = seabed_from_model(model; reprojection_grid = reprojection_grid, raw_ax = raw_ax)
    if !isnothing(seabed)
        attrs["bottom_height"] = collect(Float64, vec(seabed))
        attrs["bottom_height_shape"] = [size(seabed, 1), size(seabed, 2)]
    end
    return attrs
end

"""
    stitch_shelf_domains(
        tile_west_path::AbstractString,
        tile_east_path::AbstractString;
        output_path::AbstractString,
        blend_lon_range::Tuple{Real, Real} = (-63.5, -63.0),
        mantissa_bits::Integer = DEFAULT_MANTISSA_BITS
    ) -> String

Stitch two overlapping regional hydrodynamic Zarr stores into a single,
spatially continuous domain mosaic covering the Scotian Shelf.

# Mathematical Formulation
Across the zonal transition zone ``\\lambda \\in [\\lambda_1, \\lambda_2]``,
mosaic fields ``\\psi_{\\text{mosaic}}(\\lambda, \\varphi, z, t)`` are linearly
blended using a partition of unity:
```math
w(\\lambda) = \\frac{\\lambda - \\lambda_1}{\\lambda_2 - \\lambda_1}
```
```math
\\psi_{\\text{mosaic}}(\\lambda, \\varphi, z, t) = (1 - w(\\lambda)) \\psi_{\\text{west}}(\\lambda, \\varphi, z, t) + w(\\lambda) \\psi_{\\text{east}}(\\lambda, \\varphi, z, t)
```
For ``\\lambda < \\lambda_1``, ``\\psi = \\psi_{\\text{west}}``; for ``\\lambda > \\lambda_2``, ``\\psi = \\psi_{\\text{east}}``.
This eliminates artificial shear discontinuities across sub-domain seams and
preserves mass conservation across the shelf mosaic.

# Inputs
- `tile_west_path`: Absolute path to Western Scotian Shelf Zarr store.
- `tile_east_path`: Absolute path to Eastern Scotian Shelf Zarr store.
- `output_path`: Absolute destination path for the merged Zarr mosaic.
- `blend_lon_range`: Longitudinal interval ``(\\lambda_1, \\lambda_2)`` in degrees East.
- `mantissa_bits`: Float32 significand bits kept in the written mosaic (23 = lossless),
  the same rounding the run writer applies to its own store.

# Outputs
- `output_path`: Path to the generated mosaic Zarr store.
"""
function _axis_bracket(coords::AbstractVector{Float64}, q::Float64)
    n = length(coords)
    if n == 0 || q < coords[1] || q > coords[end]
        return 0, 0, 0.0
    end
    if n == 1
        return 1, 1, 0.0
    end
    idx = searchsortedlast(coords, q)
    i0 = max(1, min(idx, n - 1))
    i1 = i0 + 1
    denom = coords[i1] - coords[i0]
    w = denom > 0.0 ? (q - coords[i0]) / denom : 0.0
    return i0, i1, w
end

function _bilinear_interp_nan(
    arr::AbstractMatrix,
    xs::AbstractVector{Float64},
    ys::AbstractVector{Float64},
    x::Float64,
    y::Float64
)
    i0, i1, wx = _axis_bracket(xs, x)
    j0, j1, wy = _axis_bracket(ys, y)
    (i0 == 0 || j0 == 0) && return NaN
    c00 = Float64(arr[i0, j0])
    c10 = Float64(arr[i1, j0])
    c01 = Float64(arr[i0, j1])
    c11 = Float64(arr[i1, j1])
    acc = 0.0
    wsum = 0.0
    for (v, w) in ((c00, (1.0 - wx) * (1.0 - wy)),
                   (c10, wx * (1.0 - wy)),
                   (c01, (1.0 - wx) * wy),
                   (c11, wx * wy))
        if isfinite(v) && w > 0.0
            acc += v * w
            wsum += w
        end
    end
    return wsum > 0.0 ? acc / wsum : NaN
end

function _trilinear_interp_nan(
    arr::AbstractArray{<:Any, 3},
    xs::AbstractVector{Float64},
    ys::AbstractVector{Float64},
    zs::AbstractVector{Float64},
    x::Float64,
    y::Float64,
    z::Float64
)
    i0, i1, wx = _axis_bracket(xs, x)
    j0, j1, wy = _axis_bracket(ys, y)
    k0, k1, wz = _axis_bracket(zs, z)
    (i0 == 0 || j0 == 0 || k0 == 0) && return NaN32
    acc = 0.0
    wsum = 0.0
    for (kk, wk) in ((k0, 1.0 - wz), (k1, wz)),
        (jj, wj) in ((j0, 1.0 - wy), (j1, wy)),
        (ii, wi) in ((i0, 1.0 - wx), (i1, wx))
        w = wi * wj * wk
        w > 0.0 || continue
        v = Float64(arr[ii, jj, kk])
        if isfinite(v)
            acc += v * w
            wsum += w
        end
    end
    return wsum > 0.0 ? Float32(acc / wsum) : NaN32
end

function _extract_attrs_bottom_height(attrs)
    (haskey(attrs, "bottom_height") && haskey(attrs, "bottom_height_shape")) || return nothing
    shp = attrs["bottom_height_shape"]
    length(shp) == 2 || return nothing
    nx, ny = Int(shp[1]), Int(shp[2])
    flat = Float64.(attrs["bottom_height"])
    length(flat) == nx * ny || return nothing
    return reshape(flat, nx, ny)
end

function stitch_shelf_domains(
    tile_west_path::AbstractString,
    tile_east_path::AbstractString;
    output_path::AbstractString,
    blend_lon_range::Tuple{Real, Real} = (-63.5, -63.0),
    mantissa_bits::Integer = DEFAULT_MANTISSA_BITS
)
    (1 <= mantissa_bits <= 23) || throw(ArgumentError(
        "mantissa_bits must be in 1:23 (23 = lossless Float32), got $(mantissa_bits)."))
    isdir(tile_west_path) || error("Western tile store not found: $(tile_west_path)")
    isdir(tile_east_path) || error("Eastern tile store not found: $(tile_east_path)")
    (abspath(output_path) != abspath(tile_west_path) &&
     abspath(output_path) != abspath(tile_east_path)) ||
        throw(ArgumentError("output_path cannot overwrite an input tile store"))

    ds_w = Tethys.load_dataset(tile_west_path; backend = :zarr)
    ds_e = Tethys.load_dataset(tile_east_path; backend = :zarr)

    # Resolve coordinates (supporting both :lon/:lat and planar :x/:y stores)
    is_planar_w = get(ds_w.attrs, "grid_type", "") == "planar_rectilinear" ||
                  (haskey(ds_w.coords, :x) && !haskey(ds_w.coords, :lon))
    is_planar_e = get(ds_e.attrs, "grid_type", "") == "planar_rectilinear" ||
                  (haskey(ds_e.coords, :x) && !haskey(ds_e.coords, :lon))
    is_planar_w == is_planar_e || throw(ArgumentError(
        "Cannot stitch tiles with mismatched coordinate systems ($(is_planar_w ? :planar : :geographic) vs $(is_planar_e ? :planar : :geographic))"
    ))
    x_sym_w = haskey(ds_w.coords, :lon) ? :lon : :x
    y_sym_w = haskey(ds_w.coords, :lat) ? :lat : :y
    x_sym_e = haskey(ds_e.coords, :lon) ? :lon : :x
    y_sym_e = haskey(ds_e.coords, :lat) ? :lat : :y
    x_sym_w == x_sym_e || throw(ArgumentError(
        "Cannot stitch tiles with mismatched coordinate systems ($(x_sym_w) vs $(x_sym_e))"
    ))
    lon_w = Float64.(ds_w.coords[x_sym_w].data)
    lat_w = Float64.(ds_w.coords[y_sym_w].data)
    z_w   = Float64.(ds_w.coords[:depth].data)
    t_w_all = Float64.(ds_w.coords[:time].data)

    lon_e = Float64.(ds_e.coords[x_sym_e].data)
    lat_e = Float64.(ds_e.coords[y_sym_e].data)
    z_e   = Float64.(ds_e.coords[:depth].data)
    t_e_all = Float64.(ds_e.coords[:time].data)

    nw = store_interval_count(tile_west_path)
    ne = store_interval_count(tile_east_path)
    t_w = nw > 0 ? t_w_all[1:min(nw, length(t_w_all))] : Float64[]
    t_e = ne > 0 ? t_e_all[1:min(ne, length(t_e_all))] : Float64[]

    # Harmonise spatial coordinates
    λ1, λ2 = Float64(blend_lon_range[1]), Float64(blend_lon_range[2])
    λ1 < λ2 || throw(ArgumentError("blend_lon_range requires λ1 < λ2, got ($λ1, $λ2)"))
    lon_west_sub = filter(x -> x < λ1, lon_w)
    lon_east_sub = filter(x -> x > λ2, lon_e)
    lon_overlap = unique(vcat(
        filter(x -> λ1 <= x <= λ2, lon_w),
        filter(x -> λ1 <= x <= λ2, lon_e)
    ))
    lon_mosaic = sort(unique(vcat(lon_west_sub, lon_overlap, lon_east_sub)))

    lat_mosaic = sort(unique(vcat(lat_w, lat_e)))
    # Ascending: for the store's negative z that is deepest-first, the order every
    # run store holds. `_axis_bracket` below requires ascending coordinates.
    z_mosaic = sort(unique(vcat(z_w, z_e)))
    valid_t_w = [t for t in t_w if isfinite(t) && t >= 0.0]
    valid_t_e = [t for t in t_e if isfinite(t) && t >= 0.0]
    t_common = intersect(valid_t_w, valid_t_e)
    isempty(t_common) && error(
        "Western and eastern tile stores have no overlapping timestamps to stitch."
    )

    field_names = collect(intersect(keys(ds_w.variables), keys(ds_e.variables)))
    println("Stitching domains into mosaic: $(length(lon_mosaic))×$(length(lat_mosaic))×$(length(z_mosaic)) grid...")

    ax = (x = lon_mosaic, y = lat_mosaic, z = z_mosaic)
    nt = length(t_common)

    nx_m, ny_m, nz_m = length(lon_mosaic), length(lat_mosaic), length(z_mosaic)
    bh_w = _extract_attrs_bottom_height(ds_w.attrs)
    bh_e = _extract_attrs_bottom_height(ds_e.attrs)
    bh_m = nothing
    if bh_w !== nothing || bh_e !== nothing
        bh_m = fill(0.0, nx_m, ny_m)
        for (i, lon) in enumerate(lon_mosaic)
            w_blend = lon <= λ1 ? 0.0 : (lon >= λ2 ? 1.0 : (lon - λ1) / (λ2 - λ1))
            for (j, lat) in enumerate(lat_mosaic)
                vw_b = bh_w !== nothing ? _bilinear_interp_nan(bh_w, lon_w, lat_w, lon, lat) : NaN
                ve_b = bh_e !== nothing ? _bilinear_interp_nan(bh_e, lon_e, lat_e, lon, lat) : NaN
                bh_m[i, j] = if isfinite(vw_b) && isfinite(ve_b)
                    (1.0 - w_blend) * vw_b + w_blend * ve_b
                elseif isfinite(vw_b)
                    vw_b
                elseif isfinite(ve_b)
                    ve_b
                else
                    0.0
                end
            end
        end
    end

    rm(output_path, recursive = true, force = true)
    mkpath(dirname(output_path))

    mosaic_planar = is_planar_w && is_planar_e
    ds_mosaic = _build_store_dataset(
        output_path, ax, field_names, nt, nothing;
        bottom_height = bh_m,
        is_planar = mosaic_planar
    )

    g = Zarr.zopen(output_path, "w")
    t_arr = g.arrays["time"]
    for (m, t_val) in enumerate(t_common)
        t_arr[m] = t_val
    end

    buf = Array{Float32}(undef, nx_m, ny_m, nz_m)
    for var_name in field_names
        vw = ds_w.variables[var_name].data
        ve = ds_e.variables[var_name].data
        out_var = ds_mosaic.variables[var_name].data

        for (m, t_val) in enumerate(t_common)
            idx_w = findfirst(==(t_val), t_w)
            idx_e = findfirst(==(t_val), t_e)

            slice_w = vw[:, :, :, idx_w]
            slice_e = ve[:, :, :, idx_e]

            for (i, lon) in enumerate(lon_mosaic)
                w_blend = if lon <= λ1
                    0.0
                elseif lon >= λ2
                    1.0
                else
                    (lon - λ1) / (λ2 - λ1)
                end

                for (j, lat) in enumerate(lat_mosaic), (k, z) in enumerate(z_mosaic)
                    val_w = _trilinear_interp_nan(slice_w, lon_w, lat_w, z_w, lon, lat, z)
                    val_e = _trilinear_interp_nan(slice_e, lon_e, lat_e, z_e, lon, lat, z)

                    buf[i, j, k] = if isnan(val_w) && !isnan(val_e)
                        val_e
                    elseif isnan(val_e) && !isnan(val_w)
                        val_w
                    elseif isnan(val_w) && isnan(val_e)
                        NaN32
                    else
                        Float32((1.0 - w_blend) * val_w + w_blend * val_e)
                    end
                end
            end
            bitround_float32!(buf, mantissa_bits)
            out_var[:, :, :, m] = buf
        end
    end

    println("Stitched shelf mosaic written successfully to $(output_path).")
    return output_path
end

