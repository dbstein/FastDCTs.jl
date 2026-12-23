################################################################################
# Batches: many segments of long vectors, each transformed on its own, in one call
#
# Segments with the same (N, n) form a class and share one DCTPlan. When the plan is made, the
# segments are put in the order of their inputs' positions and split into pieces of about equal
# work, about four per task. Each call checks the arrays and the segments' ranges, takes the
# scratch matrices of all its tasks from the caller's Bumper buffer (spawned tasks don't use
# Bumper), and runs the single-segment transform on each segment, reading and writing through
# pointers into the arrays. The tasks (the calling one and the spawned ones) take the pieces in
# turn from a shared counter, so a task on a slower core takes fewer.

"""
    Segments(N, value_starts, coefficient_starts; n = N)

The layout of a batch: segments of long vectors, each transformed on its own, all in one call.
Segment `f` has `N[f]` values, which start at element `value_starts[f]` of the vector of values,
and `n[f]` coefficients (`1 ≤ n[f] ≤ N[f]`), which start at element `coefficient_starts[f]` of
the vector of coefficients. Each argument is a vector with one entry per segment, or an integer
for all of them. Plans made from a `Segments` are described at [`BatchedDCTPlan`](@ref).

Starts count elements of the array they index into. A value of the plan's value type `V` takes
`sizeof(V) ÷ sizeof(eltype(A))` consecutive elements of an array `A`: one element of a
`Vector{V}`, three of a `Vector{Float64}` that holds `SVector{3, Float64}` values. So the same
`Segments` serves arrays of either kind, and `Float32`, `Float64` and `ForwardDiff.Dual`s of any
width alike.

Segments may sit anywhere and in any order, with gaps between them, but the outputs of two
segments must not overlap (checked on every call).

# Example
```julia
N = [8, 16, 8]                        # three segments, values packed in x
n = [6, 12, 6]                        # coefficients kept
s = Segments(N, [1, 9, 25], [1, 10, 30]; n)
x = rand(32); c = zeros(35)
p = plan_chebyshev_transform(x, s)
mul!(c, p, x)       # c[1:6]: the first 6 coefficients of x[1:8]; c[10:21] of x[9:24]; …
mul!(x, inv(p), c)  # back (the dropped coefficients are taken as zero)
```
"""
struct Segments
    N::Vector{Int}
    n::Vector{Int}
    value_starts::Vector{Int}
    coefficient_starts::Vector{Int}
    function Segments(N::Vector{Int}, n::Vector{Int}, value_starts::Vector{Int},
                      coefficient_starts::Vector{Int})
        count = length(N)
        length(n) == length(value_starts) == length(coefficient_starts) == count ||
            throw(DimensionMismatch("Segments: N, n, value_starts and coefficient_starts must have one entry per segment"))
        for f in 1:count
            N[f] >= 1 || throw(ArgumentError("Segments: segment $f has N = $(N[f]) values; it must be ≥ 1"))
            1 <= n[f] <= N[f] ||
                throw(ArgumentError("Segments: segment $f has n = $(n[f]) coefficients; it must be in 1:N = 1:$(N[f])"))
            value_starts[f] >= 1 ||
                throw(ArgumentError("Segments: segment $f starts at value $(value_starts[f]); starts must be ≥ 1"))
            coefficient_starts[f] >= 1 ||
                throw(ArgumentError("Segments: segment $f starts at coefficient $(coefficient_starts[f]); starts must be ≥ 1"))
        end
        return new(N, n, value_starts, coefficient_starts)
    end
end

function Segments(N, value_starts, coefficient_starts; n = N)
    args = (N, n, value_starts, coefficient_starts)
    any(a -> !(a isa Integer), args) ||
        throw(ArgumentError("Segments: give at least one of the arguments as a vector, with one entry per segment"))
    count = length(first(a for a in args if !(a isa Integer)))
    all(a -> a isa Integer || length(a) == count, args) ||
        throw(DimensionMismatch("Segments: N, n, value_starts and coefficient_starts must have one entry per segment"))
    expand(a) = a isa Integer ? fill(Int(a), count) : collect(Int, a)   # (copied)
    return Segments(expand(N), expand(n), expand(value_starts), expand(coefficient_starts))
end

Base.length(s::Segments) = length(s.N)
Base.:(==)(a::Segments, b::Segments) = a.N == b.N && a.n == b.n &&
    a.value_starts == b.value_starts && a.coefficient_starts == b.coefficient_starts
Base.hash(s::Segments, h::UInt) =
    hash(s.coefficient_starts, hash(s.value_starts, hash(s.n, hash(s.N, hash(:Segments, h)))))
Base.show(io::IO, s::Segments) =
    print(io, "Segments(", length(s), length(s) == 1 ? " segment" : " segments", ")")

################################################################################
# The plan types

"""
    FastDCTs.AbstractBatchedDCTPlan{K, T, M}

A plan for a batch ([`Segments`](@ref)): a [`BatchedDCTPlan`](@ref) (CPU, FFTW, threads) or a
[`GPUBatchedDCTPlan`](@ref) (GPU, FFTL). `K`, `T` and `M` are as for a [`DCTPlan`](@ref).
"""
abstract type AbstractBatchedDCTPlan{K <: TransformKind, T <: Union{Float32, Float64}, M} end

"""
    BatchedDCTPlan{K, T, M, P}

A planned transform of kind `K` (see [`FastDCTs.TransformKind`](@ref)) of every segment of a
batch ([`Segments`](@ref)) at once, for values made of `M` values of the float type `T` (as
for a [`DCTPlan`](@ref)), on the CPU. Made by the batch forms of the plan functions:

    plan_chebyshev_transform(X::AbstractVector, s::Segments; ordering = :increasing, flags = FFTW.MEASURE, ntasks = Threads.nthreads())
    plan_chebyshev_transform(V::Type, s::Segments; ordering, flags, ntasks, backend = nothing)

and likewise `plan_ichebyshev_transform`, `plan_dct2` and `plan_dct3` (these two without
`ordering`). The value type `V` is `eltype(X)` in the first form; give it as a type when the
array's elements aren't whole values (a `Vector{Float64}` holding `SVector{3, Float64}`
values, for example). `ordering` and `flags` are as for single vectors
([`plan_chebyshev_transform`](@ref)). Made from a GPU array, or with `backend` a GPU backend,
the plan is a [`GPUBatchedDCTPlan`](@ref) instead (which also takes the keyword `onepass`).

Apply it with `mul!(Y, p, X)`: segment `f` of the source `X` (its values for
`plan_chebyshev_transform`, its coefficients for `plan_ichebyshev_transform`) is transformed
into segment `f` of the destination `Y`. Elements of `Y` outside the segments are left as they
are. `X` and `Y`:
- are contiguous vectors (`Vector`s, or views of contiguous ranges of them), which must not
  share memory;
- have elements made of the plan's float type `T`, each holding a whole value or an equal part
  of one (the element type may differ between `X` and `Y`, and between calls).

`inv(p)` is the inverse plan, from `Y` back to `X`; it is made anew on each call, so keep it.

`ntasks` is the number of tasks that share the segments, the calling one included (at most one
per segment). Batches whose transforms would take less than about 70 µs on one thread run in
the calling task alone: spawning tasks costs about 25 µs a call. A call in one task allocates
nothing. Plans are immutable and may be used from any number of threads at once.

Properties: `segments`, `ordering`, `flags`, `ntasks` (as given), `tasks` (as used).
"""
# For arrays of r elements per value: the last element of the source and of the destination
# that the segments take, and whether their outputs overlap. A plan works these out for each r
# that divides M when it is made, so that a call checks its arrays in constant time.
struct _Extent
    r::Int
    input_end::Int
    output_end::Int
    overlap::Bool
end

function _extents(::Type{K}, ::Val{M}, s::Segments, output_order::Vector{Int}) where {K, M}
    in_starts, in_lengths = K <: ForwardKind ? (s.value_starts, s.N) : (s.coefficient_starts, s.n)
    out_starts, out_lengths = K <: ForwardKind ? (s.coefficient_starts, s.n) : (s.value_starts, s.N)
    map(filter(r -> M % r == 0, 1:M)) do r
        input_end = maximum((in_starts[f] - 1 + r * in_lengths[f] for f in eachindex(in_starts)); init = 0)
        output_end, overlap = 0, false
        for f in output_order
            overlap |= out_starts[f] <= output_end
            output_end = max(output_end, out_starts[f] - 1 + r * out_lengths[f])
        end
        _Extent(r, input_end, output_end, overlap)
    end
end

struct BatchedDCTPlan{K <: TransformKind, T <: Union{Float32, Float64}, M, P} <: AbstractBatchedDCTPlan{K, T, M}
    segments::Segments
    plans::Vector{DCTPlan{K, T, M, P}}   # one per class: the segments of one (N, n)
    class::Vector{Int}                   # each segment's class
    order::Vector{Int}                   # the segments by where their inputs start
    pieces::Vector{UnitRange{Int}}       # ranges of `order` of about equal work
    tasks::Int                           # the tasks that share the pieces, the calling one included
    output_order::Vector{Int}            # the segments by where their outputs start
    extents::Vector{_Extent}
    maxN::Int                            # largest N: the size of the scratch
    ordering::Symbol
    flags::UInt32
    ntasks::Int                          # as given
end

# where the segments' inputs and outputs start, and their lengths
_input_starts(p::AbstractBatchedDCTPlan{<:ForwardKind}) = p.segments.value_starts
_input_starts(p::AbstractBatchedDCTPlan{<:InverseKind}) = p.segments.coefficient_starts
_output_starts(p::AbstractBatchedDCTPlan{<:ForwardKind}) = p.segments.coefficient_starts
_output_starts(p::AbstractBatchedDCTPlan{<:InverseKind}) = p.segments.value_starts
_input_lengths(p::AbstractBatchedDCTPlan{<:ForwardKind}) = p.segments.N
_input_lengths(p::AbstractBatchedDCTPlan{<:InverseKind}) = p.segments.n
_output_lengths(p::AbstractBatchedDCTPlan{<:ForwardKind}) = p.segments.n
_output_lengths(p::AbstractBatchedDCTPlan{<:InverseKind}) = p.segments.N

################################################################################
# Construction

# `backend`: nothing for the CPU; a GPU backend (KernelAbstractions) for a GPUBatchedDCTPlan.
# Made from an array, the plan runs where the array is. `onepass` applies only on GPUs (as
# `flags` and `ntasks` only on the CPU).
plan_chebyshev_transform(X::AbstractVector, s::Segments; backend = _backend(X), kwargs...) =
    plan_chebyshev_transform(eltype(X), s; backend, kwargs...)
plan_chebyshev_transform(::Type{V}, s::Segments; ordering::Symbol = :increasing,
                         flags::Integer = FFTW.MEASURE, ntasks::Integer = Threads.nthreads(),
                         backend = nothing, onepass::Bool = false) where V =
    _batched_plan(ValuesToCoefficients, V, s, _check_ordering(ordering), flags, ntasks, backend, onepass)

plan_ichebyshev_transform(C::AbstractVector, s::Segments; backend = _backend(C), kwargs...) =
    plan_ichebyshev_transform(eltype(C), s; backend, kwargs...)
plan_ichebyshev_transform(::Type{V}, s::Segments; ordering::Symbol = :increasing,
                          flags::Integer = FFTW.MEASURE, ntasks::Integer = Threads.nthreads(),
                          backend = nothing, onepass::Bool = false) where V =
    _batched_plan(CoefficientsToValues, V, s, _check_ordering(ordering), flags, ntasks, backend, onepass)

plan_dct2(X::AbstractVector, s::Segments; backend = _backend(X), kwargs...) =
    plan_dct2(eltype(X), s; backend, kwargs...)
plan_dct2(::Type{V}, s::Segments; flags::Integer = FFTW.MEASURE, ntasks::Integer = Threads.nthreads(),
          backend = nothing, onepass::Bool = false) where V =
    _batched_plan(DCT2, V, _check_square(s), :none, flags, ntasks, backend, onepass)
plan_dct3(X::AbstractVector, s::Segments; backend = _backend(X), kwargs...) =
    plan_dct3(eltype(X), s; backend, kwargs...)
plan_dct3(::Type{V}, s::Segments; flags::Integer = FFTW.MEASURE, ntasks::Integer = Threads.nthreads(),
          backend = nothing, onepass::Bool = false) where V =
    _batched_plan(DCT3, V, _check_square(s), :none, flags, ntasks, backend, onepass)

function _check_square(s::Segments)
    s.n == s.N || throw(ArgumentError("the orthonormal DCTs keep every coefficient: n must equal N for every segment"))
    return s
end

function _batched_plan(::Type{K}, ::Type{V}, s::Segments, ordering::Symbol, flags::Integer,
                       ntasks::Integer, backend, onepass::Bool) where {K, V}
    T, M = _check_value_type(V)
    backend === nothing || return _gpu_batched_plan(backend, K, T, Val(M), s, ordering, onepass)
    ntasks >= 1 || throw(ArgumentError("ntasks must be ≥ 1, got $ntasks"))
    return _batched_plan(K, T, Val(M), s, ordering, UInt32(flags), Int(ntasks))
end
function _batched_plan(::Type{K}, ::Type{T}, ::Val{M}, s::Segments, ordering::Symbol,
                       flags::UInt32, ntasks::Int) where {K, T, M}
    sizes = sort!(unique!(collect(zip(s.N, s.n))))
    class_of = Dict(size => c for (c, size) in enumerate(sizes))
    class = [class_of[size] for size in zip(s.N, s.n)]
    P = _fftw_plan_type(T, K)
    plans = DCTPlan{K, T, M, P}[_plan(K, T, Val(M), N, n, ordering, flags, 1) for (N, n) in sizes]
    in_starts = K <: ForwardKind ? s.value_starts : s.coefficient_starts
    out_starts = K <: ForwardKind ? s.coefficient_starts : s.value_starts
    order = sortperm(in_starts)
    tasks, pieces = _pieces(order, s.N, M, ntasks)
    output_order = sortperm(out_starts)
    maxN = maximum(s.N; init = 0)
    return BatchedDCTPlan{K, T, M, P}(s, plans, class, order, pieces, tasks, output_order,
                                      _extents(K, Val(M), s, output_order), maxN, ordering, flags, ntasks)
end

# Below this much work (in units of _work) a batch runs in one task: about 70 µs on one thread.
# Measured on a Xeon Gold 6244: at this size, 8 tasks took half the time of one, and 2 tasks
# the same time (spawning and waiting for tasks cost about 25 µs a call).
const _MIN_SPAWN_WORK = 1 << 18
# the work of one segment of N values made of M floats, roughly proportional to its time
_work(N::Int, M::Int) = M * N * (4 + log2(N))

# The number of tasks to use, and `order` split into contiguous ranges of about equal work: one
# range for one task, else about four per task, so that tasks on faster cores can take more.
function _pieces(order::Vector{Int}, N::Vector{Int}, M::Int, ntasks::Int)
    isempty(order) && return 1, UnitRange{Int}[]
    cumulative = cumsum(_work(N[f], M) for f in order)
    total = cumulative[end]
    tasks = total < _MIN_SPAWN_WORK ? 1 : min(ntasks, length(order))
    count = tasks == 1 ? 1 : min(4tasks, length(order))
    bounds = [0; [searchsortedfirst(cumulative, total * t / count) for t in 1:count-1]; length(order)]
    return tasks, filter!(!isempty, [bounds[t]+1:bounds[t+1] for t in 1:count])
end

################################################################################
# Applying a plan

function LinearAlgebra.mul!(Y::AbstractVector, p::BatchedDCTPlan{K, T, M}, X::AbstractVector) where {K, T, M}
    rx = _elements_per_value(eltype(X), T, Val(M))
    ry = _elements_per_value(eltype(Y), T, Val(M))
    _is_contiguous(X) || _throw_not_contiguous("source", X)
    _is_contiguous(Y) || _throw_not_contiguous("destination", Y)
    _in_host_memory(X) || _throw_not_host("source", X)
    _in_host_memory(Y) || _throw_not_host("destination", Y)
    Base.mightalias(X, Y) && throw(ArgumentError("the source and destination of a batched transform must not share memory"))
    _check_input_ranges(p, length(X), rx)
    _check_output_ranges(p, length(Y), ry)
    isempty(p.pieces) && return Y
    GC.@preserve X Y begin
        px, sx = Ptr{T}(pointer(X)), sizeof(eltype(X))
        py, sy = Ptr{T}(pointer(Y)), sizeof(eltype(Y))
        @no_escape begin
            nbytes = _scratch_nbytes(T, M, p.maxN)
            scratch = @alloc_ptr(p.tasks * nbytes)
            _run_pieces!(p, py, sy, px, sx, scratch, nbytes)
            nothing
        end
    end
    return Y
end

# Task t uses the scratch at scratch + (t - 1) * nbytes.
function _run_pieces!(p::BatchedDCTPlan, py, sy, px, sx, scratch::Ptr, nbytes::Int)
    if p.tasks == 1
        for piece in p.pieces
            _run_piece!(p, piece, py, sy, px, sx, scratch)
        end
    else
        next = Threads.Atomic{Int}(1)        # the next piece to take
        @sync begin
            for t in 2:p.tasks
                Threads.@spawn _take_pieces!(next, p, py, sy, px, sx, scratch + (t - 1) * nbytes)
            end
            _take_pieces!(next, p, py, sy, px, sx, scratch)
        end
    end
    return nothing
end

function _take_pieces!(next::Threads.Atomic{Int}, p::BatchedDCTPlan, py, sy, px, sx, scratch::Ptr)
    while (i = Threads.atomic_add!(next, 1)) <= length(p.pieces)
        _run_piece!(p, p.pieces[i], py, sy, px, sx, scratch)
    end
    return nothing
end

# The segments order[piece], from the source at px to the destination at py (elements of sx
# and sy bytes), through the scratch at `scratch`. Nothing is checked.
function _run_piece!(p::BatchedDCTPlan{K, T, M}, piece::UnitRange{Int}, py::Ptr{T}, sy::Int,
                     px::Ptr{T}, sx::Int, scratch::Ptr) where {K, T, M}
    in_starts, out_starts = _input_starts(p), _output_starts(p)
    for i in piece
        f = p.order[i]
        q = p.plans[p.class[f]]
        xr = _segment(T, Val(M), px + (in_starts[f] - 1) * sx, _input_length(q))
        yr = _segment(T, Val(M), py + (out_starts[f] - 1) * sy, _output_length(q))
        _transform!(yr, q, xr, _scratch(scratch, T, M, q.N)...)
    end
    return nothing
end

# The M×len real matrix of a segment of len values at ptr, viewed as for single vectors
# (_as_real_matrix), with M in its type: with M a run-time size (an M×len UnsafeArray), LLVM
# vectorized the loads along every other value with gathers, several times slower.
@inline _segment(::Type{T}, ::Val{M}, ptr::Ptr{T}, len::Int) where {T, M} =
    _as_real_matrix(T, Val(M), UnsafeArray(Ptr{NTuple{M, T}}(ptr), (len,)))
@inline _segment(::Type{T}, ::Val{1}, ptr::Ptr{T}, len::Int) where T =
    _as_real_matrix(T, Val(1), UnsafeArray(ptr, (len,)))

# How many elements of type E one value takes (folded at compile time): E must be made of T,
# and of a number of floats that divides M.
@inline function _elements_per_value(::Type{E}, ::Type{T}, ::Val{M}) where {E, T, M}
    layout = _layout(E)
    (layout !== nothing && layout[1] === T && M % layout[2] == 0) || _throw_batch_eltype(E, T, M)
    return M ÷ layout[2]
end
@noinline _throw_batch_eltype(::Type{E}, ::Type{T}, M::Int) where {E, T} =
    throw(ArgumentError(lazy"elements of type $E don't fit the plan's values, made of $M values of type $T: elements must be made of $T values, and of a number of them that divides $M"))

_is_contiguous(A::StridedVector) = stride(A, 1) == 1
_is_contiguous(::AbstractVector) = false
@noinline _throw_not_contiguous(what::String, A) =
    throw(ArgumentError(lazy"the $what of a batched transform must be a contiguous vector (a Vector or a view of a range of one), got a $(typeof(A))"))
# (a GPU array's pointer is a device pointer; folded at compile time)
_in_host_memory(A::AbstractArray) = pointer(A) isa Ptr
@noinline _throw_not_host(what::String, A) =
    throw(ArgumentError(lazy"the $what is a $(typeof(A)), not in CPU memory: for GPU arrays, make the plan from a GPU array (with FFTL loaded, `using FFTL`)"))

function _check_input_ranges(p::AbstractBatchedDCTPlan, len::Int, r::Int)
    _extent(p, r).input_end <= len && return nothing
    starts, lengths = _input_starts(p), _input_lengths(p)
    for f in eachindex(starts)
        last = starts[f] - 1 + r * lengths[f]
        last <= len || _throw_range("source", f, starts[f], last, len)
    end
    return nothing
end
# the outputs, by where they start: each must start after the previous one ends
function _check_output_ranges(p::AbstractBatchedDCTPlan, len::Int, r::Int)
    e = _extent(p, r)
    !e.overlap && e.output_end <= len && return nothing
    starts, lengths = _output_starts(p), _output_lengths(p)
    previous, previous_end = 0, 0
    for f in p.output_order
        starts[f] > previous_end || _throw_overlap(previous, f)
        previous, previous_end = f, starts[f] - 1 + r * lengths[f]
    end
    previous_end <= len || _throw_range("destination", previous, starts[previous], previous_end, len)
    return nothing
end
function _extent(p::AbstractBatchedDCTPlan, r::Int)
    for e in p.extents
        e.r == r && return e
    end
    throw(ArgumentError(lazy"no extents for $r elements per value"))
end
@noinline _throw_range(what::String, f::Int, first::Int, last::Int, len::Int) =
    throw(DimensionMismatch(lazy"segment $f takes elements $first:$last of the $what, which has $len"))
@noinline _throw_overlap(f::Int, g::Int) =
    throw(ArgumentError(lazy"segments $f and $g overlap in the destination"))

################################################################################
# Inverse, show

Base.inv(p::BatchedDCTPlan{K, T, M}) where {K, T, M} =
    _batched_plan(_inverse_kind(K), T, Val(M), p.segments, p.ordering, p.flags, p.ntasks)

_describe_batch(::Type{ValuesToCoefficients}, p) = "Chebyshev transforms (values → coefficients), $(p.ordering) points"
_describe_batch(::Type{CoefficientsToValues}, p) = "inverse Chebyshev transforms (coefficients → values), $(p.ordering) points"
_describe_batch(::Type{DCT2}, p) = "orthonormal DCT-IIs"
_describe_batch(::Type{DCT3}, p) = "orthonormal DCT-IIIs"
function _show_batch(io::IO, p::AbstractBatchedDCTPlan{K, T, M}) where {K, T, M}
    count = length(p.segments)
    sizes = length(unique(zip(p.segments.N, p.segments.n)))
    elements = M == 1 ? "$T" : "elements of $M $T"
    print(io, "batch of ", count, " ", _describe_batch(K, p), ", of ", elements, ", in ",
          sizes, sizes == 1 ? " size" : " sizes")
end
function Base.show(io::IO, p::BatchedDCTPlan)
    _show_batch(io, p)
    print(io, " and ", p.tasks, p.tasks == 1 ? " task" : " tasks")
end

################################################################################
# Serialization (see SerializedDCTPlan)

struct SerializedBatchedDCTPlan
    kind::Symbol
    T::DataType
    M::Int
    segments::Segments
    ordering::Symbol
    flags::UInt32
    ntasks::Int
end
SerializedBatchedDCTPlan(p::BatchedDCTPlan{K, T, M}) where {K, T, M} =
    SerializedBatchedDCTPlan(nameof(K), T, M, p.segments, p.ordering, p.flags, p.ntasks)

function BatchedDCTPlan(s::SerializedBatchedDCTPlan)
    K = get(_KINDS, s.kind, nothing)
    K === nothing && throw(ArgumentError("unknown transform kind $(repr(s.kind))"))
    return _batched_plan(K, s.T, Val(s.M), s.segments, s.ordering, s.flags, s.ntasks)
end
