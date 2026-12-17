"""
Differentiable FFT-Based Chebyshev Transforms
"""

################################################################################
# DCT and IDCT structs — kept separate to enable zero-overhead dispatch
# in _load! and _unload! without requiring a runtime type tag.

"""
    PlannedDCT{T, PT, ET}

Non-allocating, thread-safe, ForwardDiff-differentiable plan for a Type-II DCT
(`:typeII`) or a Chebyshev values-to-modes transform (`:values2modes`).

Construction (FFTW planning) is serialized by FFTW.jl's planner lock; once
constructed, `mul!` is thread-safe.

Supports scalar element types `ET <: Real`, vector element types
`ET = SVector{M, <:Real}` (batched transform), and ForwardDiff dual numbers.

Type parameters:
- `T`: underlying real float type used for the FFT
- `PT`: concrete FFTW plan type
- `ET`: element type of the input/output vectors

See also: `PlannedIDCT`, `getPlannedDCT`, `chebyshev_points`
"""
struct PlannedDCT{T, PT, ET}
    plan::PT
    scaled_twiddles::Vector{Complex{T}} # precomputed twiddle factors
    N::Int
    M::Int
    dct_type::Symbol
    ordering::Symbol     # :increasing or :decreasing (Chebyshev kinds), :none (DCT kinds)
    flags::UInt32        # FFTW planner flags
    num_threads::Int
end

"""
    PlannedIDCT{T, PT, ET}

Non-allocating, thread-safe, ForwardDiff-differentiable plan for a Type-III DCT
(`:typeIII`) or a Chebyshev modes-to-values transform (`:modes2values`).

See also: `PlannedDCT`, `getPlannedIDCT`, `chebyshev_points`
"""
struct PlannedIDCT{T, PT, ET}
    plan::PT
    scaled_twiddles::Vector{Complex{T}} # precomputed twiddle factors
    N::Int
    M::Int
    dct_type::Symbol
    ordering::Symbol     # :increasing or :decreasing (Chebyshev kinds), :none (DCT kinds)
    flags::UInt32        # FFTW planner flags
    num_threads::Int
end

################################################################################

################################################################################
# Twiddle Factors for the different transform types

function get_twiddles(
    N::Int,
    ::Type{T},
    ::Union{Val{:typeII}, Val{:values2modes}}
) where T
    r = T.(0:(N-1))
    return r, exp.(-1im * π .* r ./ (2N))
end
# The Chebyshev kinds take values at the first-kind nodes in decreasing order
# (x_j = cos((2j-1)π/2N), the natural order of the DCT) to coefficients. For
# nodes in increasing order the coefficient of T_k picks up a factor (-1)^k,
# since T_k(-x) = (-1)^k T_k(x): it is folded into the twiddles.
_alternate!(twiddles, r, ordering::Symbol) = ordering === :increasing ? (twiddles .*= (-1).^r) : twiddles

function get_scaled_twiddles(N::Int, ::Type{T}, ::Val{:typeII}, ::Symbol) where T
    r, twiddles = get_twiddles(N, T, Val(:typeII))
    scaled_twiddles = twiddles .* sqrt(2/N)
    scaled_twiddles[1] /= sqrt(2)
    return scaled_twiddles
end
function get_scaled_twiddles(N::Int, ::Type{T}, ::Val{:values2modes}, ordering::Symbol) where T
    r, twiddles = get_twiddles(N, T, Val(:values2modes))
    scaled_twiddles = _alternate!(twiddles .* (2/N), r, ordering)
    scaled_twiddles[1] /= 2
    return scaled_twiddles
end
function get_twiddles(
    N::Int,
    ::Type{T},
    ::Union{Val{:typeIII}, Val{:modes2values}}
) where T
    r = T.(0:(N-1))
    return r, exp.(1im * π .* r ./ (2N))
end
function get_scaled_twiddles(N::Int, ::Type{T}, ::Val{:typeIII}, ::Symbol) where T
    r, twiddles = get_twiddles(N, T, Val(:typeIII))
    scaled_twiddles = twiddles .* sqrt(N/2)
    scaled_twiddles[1] *= sqrt(2)
    return scaled_twiddles
end
function get_scaled_twiddles(N::Int, ::Type{T}, ::Val{:modes2values}, ordering::Symbol) where T
    r, twiddles = get_twiddles(N, T, Val(:modes2values))
    scaled_twiddles = _alternate!(twiddles .* (N/2), r, ordering)
    scaled_twiddles[1] *= 2
    return scaled_twiddles
end

# Twiddle Factors for the different transform types
################################################################################

################################################################################

################################################################################
# Construction functions for the planned transforms

const _FORWARD_KINDS = (:typeII, :values2modes)
const _INVERSE_KINDS = (:typeIII, :modes2values)
const _CHEBYSHEV_KINDS = (:values2modes, :modes2values)
const _ORDERINGS = (:increasing, :decreasing)

# Throw unless `dct_type` is one of `kinds` (the forward or the inverse kinds).
function _check_kind(dct_type::Symbol, kinds, plan_name::String, other_name::String)
    dct_type in kinds && return nothing
    if dct_type in (_FORWARD_KINDS..., _INVERSE_KINDS...)
        throw(ArgumentError("$(repr(dct_type)) is not a $plan_name transform: use $other_name"))
    end
    throw(ArgumentError("dct_type must be one of :typeII, :typeIII, :values2modes, :modes2values, got $(repr(dct_type))"))
end

# The node ordering of a plan of kind `dct_type`: for the Chebyshev kinds `nothing` selects
# :increasing; the DCT kinds have no nodes, and take `nothing` (or :none) only.
function _resolve_ordering(dct_type::Symbol, ordering::Union{Nothing, Symbol})
    if dct_type in _CHEBYSHEV_KINDS
        ordering === nothing && return :increasing
        ordering in _ORDERINGS && return ordering
        throw(ArgumentError("ordering must be :increasing or :decreasing, got $(repr(ordering))"))
    end
    (ordering === nothing || ordering === :none) && return :none
    throw(ArgumentError("ordering applies only to :values2modes and :modes2values, not $(repr(dct_type))"))
end

function _check_plan_args(::Type{T}, ::Type{ET}, N::Int) where {T, ET}
    T <: Union{Float32, Float64} ||
        throw(ArgumentError("the base float type T must be Float32 or Float64 (FFTW), got $T"))
    N >= 1 || throw(ArgumentError("transform length N must be ≥ 1, got $N"))
    (isbitstype(ET) && sizeof(ET) >= sizeof(T) && sizeof(ET) % sizeof(T) == 0) ||
        throw(ArgumentError("element type $ET is not a bits type made of $T values"))
    return nothing
end

"""
    PlannedDCT(::Type{T}, ::Type{ET}, dct_type::Symbol, N::Int; ordering, flags, num_threads, kwargs...)
    PlannedIDCT(::Type{T}, ::Type{ET}, dct_type::Symbol, N::Int; ordering, flags, num_threads, kwargs...)

Construct a forward (`PlannedDCT`: `:typeII`, `:values2modes`) or inverse
(`PlannedIDCT`: `:typeIII`, `:modes2values`) transform plan.

Arguments:
- `T`: underlying real float type, `Float32` or `Float64`
- `ET`: element type of input/output vectors (e.g. `Float64`, `SVector{3,Float64}`,
  or `ForwardDiff.Dual`)
- `dct_type`: `:typeII` / `:typeIII` (orthonormal DCT-II / DCT-III, as `FFTW.dct` / `FFTW.idct`)
  or `:values2modes` / `:modes2values` (values at the first-kind Chebyshev points ↔
  Chebyshev coefficients)
- `N`: transform length, ≥ 1
- `ordering`: for the Chebyshev kinds, the order of the nodes: `:increasing` (the default)
  or `:decreasing` (x_j = cos((2j-1)π/2N), j = 1..N). See `chebyshev_points`.
  Not accepted by the DCT kinds.
- `flags`: FFTW planner flags (default `FFTW.ESTIMATE`)
- `num_threads`: FFTW threads (default 1)
- `kwargs...`: forwarded to `plan_fft!` / `plan_ifft!` (e.g. `timelimit`)

See also: `getPlannedDCT`, `getPlannedIDCT`
"""
function PlannedDCT(
    ::Type{T},
    ::Type{ET},
    dct_type::Symbol,
    N::Int;
    kwargs...
) where {T <: Real, ET}
    _check_kind(dct_type, _FORWARD_KINDS, "forward", "PlannedIDCT / getPlannedIDCT")
    return _build_plan(PlannedDCT, plan_fft!, T, ET, dct_type, N; kwargs...)
end
function PlannedIDCT(
    ::Type{T},
    ::Type{ET},
    dct_type::Symbol,
    N::Int;
    kwargs...
) where {T <: Real, ET}
    _check_kind(dct_type, _INVERSE_KINDS, "inverse", "PlannedDCT / getPlannedDCT")
    return _build_plan(PlannedIDCT, plan_ifft!, T, ET, dct_type, N; kwargs...)
end

function _build_plan(
    ::Type{P},
    plan_func,
    ::Type{T},
    ::Type{ET},
    dct_type::Symbol,
    N::Int;
    ordering::Union{Nothing, Symbol}=nothing,
    num_threads::Integer=1,
    flags::Integer=FFTW.ESTIMATE,
    kwargs...
) where {P, T, ET}
    _check_plan_args(T, ET, N)
    ordering = _resolve_ordering(dct_type, ordering)
    M = sizeof(ET) ÷ sizeof(T)
    # Plan on an array with the alignment of the scratch buffers it will be applied to
    # (a plain Array may be only 16-byte aligned): see "Aligned scratch buffers" below.
    store = Vector{UInt8}(undef, _aligned_nbytes(Complex{T}, M, N))
    plan = GC.@preserve store begin
        A = _aligned_matrix(pointer(store), Complex{T}, M, N)
        fill!(A, zero(Complex{T}))
        plan_func(A, 2; num_threads, flags=UInt32(flags), kwargs...)
    end
    scaled_twiddles = get_scaled_twiddles(N, T, Val(dct_type), ordering)
    return P{T, typeof(plan), ET}(plan, scaled_twiddles, N, M, dct_type, ordering, UInt32(flags), Int(num_threads))
end

# Construction functions for the planned transforms
################################################################################

################################################################################
# Aligned scratch buffers
#
# FFTW uses its SIMD codelets only on arrays aligned like the array a plan was made on;
# a plan made with FFTW.UNALIGNED accepts any alignment but is 1.5-3× slower. Bumper
# allocates without alignment, so the scratch buffers are aligned by hand: _ALIGN - 1
# extra bytes are allocated and the matrix starts at the first aligned address. Plans
# are made on a matrix aligned the same way, so their recorded alignment always matches.

const _ALIGN = 64   # bytes: covers FFTW's SSE2 (16), AVX (32) and AVX-512 (64) requirements

# bytes to allocate for an aligned M×N matrix of eltype C
@inline _aligned_nbytes(::Type{C}, M::Int, N::Int) where C = M * N * sizeof(C) + _ALIGN - 1
# the M×N matrix of eltype C at the first _ALIGN-aligned address at or after ptr
@inline function _aligned_matrix(ptr::Ptr, ::Type{C}, M::Int, N::Int) where C
    address = (UInt(ptr) + UInt(_ALIGN - 1)) & ~UInt(_ALIGN - 1)
    return UnsafeArray(Ptr{C}(address), (M, N))
end

# Aligned scratch buffers
################################################################################

################################################################################
# Load, Twiddle, Unload Core Functions

# loading, forward transform
function _load!(
    buff::AbstractMatrix{Complex{T}},
    p::PlannedDCT{T},
    x::AbstractMatrix{T},
) where T <: Real
    half = (p.N - 1) ÷ 2
    even = iseven(p.N)
    offset1 = half + (even ? 1 : 0)
    offset2 = p.N + 2 + (even ? 0 : 1)
    if even
        for i in 1:half+1
            for j in 1:p.M
                @inbounds buff[j, i] = x[j, 2i-1]
                @inbounds buff[j, offset1+i] = x[j, offset2-2i]
            end
        end
    else
        for j in 1:p.M
            @inbounds buff[j, 1] = x[j, 1]
        end
        for i in 2:half+1
            for j in 1:p.M
                @inbounds buff[j, i] = x[j, 2i-1]
                @inbounds buff[j, offset1+i] = x[j, offset2-2i]
            end
        end
    end
    return nothing
end
# load and twiddle, reverse transform
# x may have fewer than N columns (rectangular transforms): the missing
# high modes are zero.
function _load!(
    buff::AbstractMatrix{Complex{T}},
    p::PlannedIDCT{T},
    x::AbstractMatrix{T},
) where T <: Real
    n = size(x, 2)
    # With increasing ordering the twiddle of column i carries (-1)^(i-1), but its
    # partner x[:, N-i+2] needs (-1)^(N-i+1): they differ by (-1)^N.
    oddity = (isodd(p.N) && p.ordering === :increasing) ? -1 : 1
    imoddity = im*oddity
    for j in 1:p.M
        @inbounds buff[j, 1] = x[j, 1] * p.scaled_twiddles[1]
    end
    # Column i pairs x[:, i] with x[:, N-i+2]; the partner exists (≤ n) for i ≥ a.
    # The ranges below partition 2:N; for n == N only the first is non-empty.
    a = p.N - n + 2
    for i in max(2, a):n                    # both present
        for j in 1:p.M
            @inbounds buff[j, i] = p.scaled_twiddles[i] * (x[j, i] - imoddity*x[j, p.N - i + 2])
        end
    end
    for i in 2:min(n, a - 1)                # only x[:, i]
        for j in 1:p.M
            @inbounds buff[j, i] = p.scaled_twiddles[i] * x[j, i]
        end
    end
    for i in max(n + 1, a):p.N              # only the partner
        for j in 1:p.M
            @inbounds buff[j, i] = p.scaled_twiddles[i] * (-imoddity*x[j, p.N - i + 2])
        end
    end
    for i in (n + 1):(a - 1)                # neither
        for j in 1:p.M
            @inbounds buff[j, i] = zero(Complex{T})
        end
    end
    return nothing
end

# unload and twiddle, forward transform
# y may have fewer than N columns (rectangular transforms): only the first
# size(y, 2) modes are written.
function _unload!(
    y::AbstractMatrix{T},
    p::PlannedDCT{T},
    buff::AbstractMatrix{Complex{T}},
) where T <: Real
    # loop here is a little faster than @. y = real(buff * p.scaled_twiddles)
    for i in 1:size(y, 2)
        for j in 1:p.M
            @inbounds y[j, i] = real(buff[j, i] * p.scaled_twiddles[i])
        end
    end
    return nothing
end
# unload, reverse transform, scalar
function _unload!(
    y::AbstractMatrix{T},
    p::PlannedIDCT{T},
    buff::AbstractMatrix{Complex{T}},
) where T <: Real
    half = (p.N - 1) ÷ 2
    offset = isodd(p.N) ? 1 : 0
    for i in 1:half+1
        for j in 1:p.M
            @inbounds y[j, 2i-1] = real(buff[j, i])
        end
    end
    for i in 1:half+(1-offset)
        for j in 1:p.M
            @inbounds y[j, p.N+2-2i-offset] = real(buff[j, half+1+i])
        end
    end
    return nothing
end

# Load, Twiddle, Unload Core Functions
################################################################################

################################################################################
# Core DCT / IDCT functions

function _mul!(
    y::AbstractMatrix{T},
    p::Union{PlannedDCT{T}, PlannedIDCT{T}},
    x::AbstractMatrix{T},
    buff::AbstractMatrix{Complex{T}},
) where T <: Real
    # load data into buffer, possibly twiddling at the same time
    _load!(buff, p, x)
    # call the plan
    p.plan * buff
    # unload data from buffer, possibly twiddling at the same time
    _unload!(y, p, buff)
    return y
end

# Core DCT / IDCT functions
################################################################################

################################################################################
# Interface to LinearAlgebra.mul! and Base.:*

# forward mul!, vector
# maybe I don't need restrictions on ET?
# forcing the T compatability here makes it hard
# to allow everything this is compatible with (i.e. MVectors)
function LinearAlgebra.mul!(
    y::AbstractVector{ET},
    p::Union{PlannedDCT{T}, PlannedIDCT{T}},
    x::AbstractVector{ET},
) where {
    T <: Real,
    ET <: Union{
        T,
        <:SVector{M, T} where M,
        <:ForwardDiff.Dual{F, T} where F,
        <:SVector{M, <:ForwardDiff.Dual{F, T} where F} where M,
    },
}
    M = sizeof(ET) ÷ sizeof(T)
    length(x) == p.N || _throw_length("input", p.N, length(x))
    length(y) == p.N || _throw_length("output", p.N, length(y))
    M == p.M || _throw_eltype(ET, T, p.M)
    xr = _as_real_matrix(T, x)
    yr = _as_real_matrix(T, y)
    @no_escape begin
        complex_buffer = _aligned_matrix(@alloc_ptr(_aligned_nbytes(Complex{T}, M, p.N)), Complex{T}, M, p.N)
        _mul!(yr, p, xr, complex_buffer)
        nothing
    end
    return y
end

# The M×N real matrix view of a vector of N elements each made of M values of type T.
# (A 1×N adjoint for scalars; reinterpret(reshape, T, x) of a scalar vector is the vector.)
@inline _as_real_matrix(::Type{T}, x::AbstractVector{T}) where T = x'
@inline _as_real_matrix(::Type{T}, x::AbstractVector) where T = reinterpret(reshape, T, x)

# (lazy strings: the message is built only if the error is shown, which keeps the
# callers free of runtime dispatch)
@noinline _throw_length(what::String, expected::Int, got::Int) =
    throw(DimensionMismatch(lazy"$what vector must have length $expected, got $got"))
@noinline _throw_eltype(::Type{ET}, ::Type{T}, M::Int) where {ET, T} =
    throw(DimensionMismatch(lazy"element type $ET holds $(sizeof(ET) ÷ sizeof(T)) values of type $T; the plan is for $M"))
# Base.:* allocating version, for convenience
function Base.:*(
    p::Union{PlannedDCT, PlannedIDCT},
    x::AbstractVector,
)
    return mul!(similar(x), p, x)
end

# Interface to LinearAlgebra.mul! and Base.:*
################################################################################

################################################################################
# Allocation-Free Dict Access

# Plans are cached by everything that makes them differ: (T, ET, dct_type, N, ordering,
# num_threads, flags). Types and symbols enter the key as their cache_index.
const _PlanKey = NTuple{7, Int}
@inline _plan_key(::Type{T}, ::Type{ET}, dct_type::Symbol, N::Int, ordering::Symbol, num_threads::Integer, flags::Integer) where {T, ET} =
    (cache_index(T), cache_index(ET), cache_index(dct_type), N, cache_index(ordering), Int(num_threads), Int(flags))
const DCT_Plan_Cache = LazyCache{_PlanKey, PlannedDCT}()
const IDCT_Plan_Cache = LazyCache{_PlanKey, PlannedIDCT}()

"""
    getPlannedDCT(T, ET, dct_type, N; ordering=nothing, num_threads=1, flags=FFTW.ESTIMATE) -> PlannedDCT
    getPlannedIDCT(T, ET, dct_type, N; ordering=nothing, num_threads=1, flags=FFTW.ESTIMATE) -> PlannedIDCT

The cached forward (`:typeII`, `:values2modes`) or inverse (`:typeIII`, `:modes2values`)
plan with these parameters, built on first use (see `PlannedDCT` for the arguments).
Lookups are lock-free and allocation-free; every distinct combination of arguments,
including `ordering`, `num_threads` and `flags`, is a distinct plan.
"""
function getPlannedDCT(
    ::Type{T},
    ::Type{ET},
    dct_type::Symbol,
    N::Int;
    ordering::Union{Nothing, Symbol}=nothing,
    num_threads::Integer=1,
    flags::Integer=FFTW.ESTIMATE,
) where {T <: Real, ET}
    _check_kind(dct_type, _FORWARD_KINDS, "forward", "PlannedIDCT / getPlannedIDCT")
    ordering = _resolve_ordering(dct_type, ordering)
    key = _plan_key(T, ET, dct_type, N, ordering, num_threads, flags)
    return (@cached DCT_Plan_Cache key PlannedDCT(T, ET, dct_type, N; ordering, num_threads, flags)
           )::PlannedDCT{T, _fftw_forward_plan_type(T), ET}
end

@doc (@doc getPlannedDCT)
function getPlannedIDCT(
    ::Type{T},
    ::Type{ET},
    dct_type::Symbol,
    N::Int;
    ordering::Union{Nothing, Symbol}=nothing,
    num_threads::Integer=1,
    flags::Integer=FFTW.ESTIMATE,
) where {T <: Real, ET}
    _check_kind(dct_type, _INVERSE_KINDS, "inverse", "PlannedDCT / getPlannedDCT")
    ordering = _resolve_ordering(dct_type, ordering)
    key = _plan_key(T, ET, dct_type, N, ordering, num_threads, flags)
    return (@cached IDCT_Plan_Cache key PlannedIDCT(T, ET, dct_type, N; ordering, num_threads, flags)
           )::PlannedIDCT{T, _fftw_backward_plan_type(T), ET}
end

# Allocation-Free Dict Access
################################################################################

################################################################################
# Serialization and Deserialization

struct SerializedPlannedDCT
    T::Type
    ET::Type
    dct_type::Symbol
    N::Int
    ordering::Symbol
    num_threads::Int
    flags::UInt32
end
struct SerializedPlannedIDCT
    T::Type
    ET::Type
    dct_type::Symbol
    N::Int
    ordering::Symbol
    num_threads::Int
    flags::UInt32
end

JLD2.writeas(::Type{<:PlannedDCT}) = SerializedPlannedDCT
JLD2.writeas(::Type{<:PlannedIDCT}) = SerializedPlannedIDCT
function JLD2.wconvert(
    ::Type{SerializedPlannedDCT},
    P::PlannedDCT{T, PT, ET}
) where {T, PT, ET}
    return SerializedPlannedDCT(T, ET, P.dct_type, P.N, P.ordering, P.num_threads, P.flags)
end
function JLD2.wconvert(
    ::Type{SerializedPlannedIDCT},
    P::PlannedIDCT{T, PT, ET}
) where {T, PT, ET}
    return SerializedPlannedIDCT(T, ET, P.dct_type, P.N, P.ordering, P.num_threads, P.flags)
end
function JLD2.rconvert(
    ::Type{<:PlannedDCT},
    x::SerializedPlannedDCT,
)
    return getPlannedDCT(
        x.T,
        x.ET,
        x.dct_type,
        x.N;
        ordering=x.ordering,
        num_threads=x.num_threads,
        flags=x.flags,
    )
end
function JLD2.rconvert(
    ::Type{<:PlannedIDCT},
    x::SerializedPlannedIDCT,
)
    return getPlannedIDCT(
        x.T,
        x.ET,
        x.dct_type,
        x.N;
        ordering=x.ordering,
        num_threads=x.num_threads,
        flags=x.flags,
    )
end
################################################################################
