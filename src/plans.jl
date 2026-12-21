################################################################################
# Transform kinds

"""
    FastDCTs.TransformKind

The kind of transform a [`DCTPlan`](@ref) performs, its first type parameter:

- `ValuesToCoefficients`: values at the `N` first-kind Chebyshev points → the first `n`
  Chebyshev coefficients ([`plan_chebyshev_transform`](@ref))
- `CoefficientsToValues`: `n` Chebyshev coefficients, the others taken as zero → values at the
  `N` points ([`plan_ichebyshev_transform`](@ref))
- `DCT2`, `DCT3`: the orthonormal DCT-II and DCT-III, as `FFTW.dct` and `FFTW.idct`
  ([`plan_dct2`](@ref), [`plan_dct3`](@ref))
"""
abstract type TransformKind end
struct ValuesToCoefficients <: TransformKind end
struct CoefficientsToValues <: TransformKind end
struct DCT2 <: TransformKind end
struct DCT3 <: TransformKind end

# Forward kinds reorder their input and twiddle while unloading the FFT; inverse kinds twiddle
# while loading and reorder while unloading.
const ForwardKind = Union{ValuesToCoefficients, DCT2}
const InverseKind = Union{CoefficientsToValues, DCT3}
const ChebyshevKind = Union{ValuesToCoefficients, CoefficientsToValues}

_inverse_kind(::Type{ValuesToCoefficients}) = CoefficientsToValues
_inverse_kind(::Type{CoefficientsToValues}) = ValuesToCoefficients
_inverse_kind(::Type{DCT2}) = DCT3
_inverse_kind(::Type{DCT3}) = DCT2

const _ORDERINGS = (:increasing, :decreasing)

################################################################################
# Element types

# (T, M) if V is made of M values of one float type T (Float32 or Float64) and nothing else
# (no other field types, no padding), else nothing. Fields of size zero are allowed.
function _value_layout(::Type{V}) where V
    leaves = _float_leaves(V)
    leaves === nothing && return nothing
    T, m = leaves
    (T === Union{} || sizeof(V) != m * sizeof(T)) && return nothing
    return (T, m)
end
_float_leaves(::Type{T}) where {T <: Union{Float32, Float64}} = (T, 1)
function _float_leaves(::Type{V}) where V
    (isconcretetype(V) && isbitstype(V)) || return nothing
    T, m = Union{}, 0
    for i in 1:fieldcount(V)
        leaves = _float_leaves(fieldtype(V, i))
        leaves === nothing && return nothing
        S, k = leaves
        k == 0 && continue
        (T === Union{} || T === S) || return nothing
        T, m = S, m + k
    end
    return (T, m)          # a primitive type other than Float32/Float64 gives (Union{}, 0)
end
# the same, as a compile-time constant
@generated _layout(::Type{V}) where V = (layout = _value_layout(V); :($layout))

function _check_value_type(::Type{V}) where V
    _layout(V) === nothing && throw(ArgumentError(
        "element type $V is not made only of Float32 or Float64 values (a float, or a bits " *
        "type such as an SVector, a ForwardDiff.Dual or a Complex whose fields are all of " *
        "one of these float types)"))
    return _layout(V)
end

# folded at compile time: throws only if V doesn't match the plan
@inline _check_eltype(::Type{V}, ::Type{T}, ::Val{M}) where {V, T, M} =
    _layout(V) === (T, M) ? nothing : _throw_eltype(V, T, M)
@noinline _throw_eltype(::Type{V}, ::Type{T}, M::Int) where {V, T} =
    throw(ArgumentError(lazy"elements of type $V don't match the plan, which is for elements made of $M values of type $T"))

################################################################################
# The plan type

"""
    DCTPlan{K, T, M, P} <: AbstractFFTs.Plan{T}

A planned transform of kind `K` (a [`FastDCTs.TransformKind`](@ref)) between vectors whose
elements are each made of `M` values of the float type `T`: `T` itself (`M = 1`), or a bits
type such as `SVector{M, T}`, a `ForwardDiff.Dual` over `T`, or `Complex{T}` (`M = 2`). The
transform acts on each of the `M` values independently; it depends only on `T` and `M`, so one
plan serves, for example, `ForwardDiff.Dual`s of any tag.

Made by [`plan_chebyshev_transform`](@ref), [`plan_ichebyshev_transform`](@ref),
[`plan_dct2`](@ref) and [`plan_dct3`](@ref). Apply it with `mul!(y, p, x)` (no allocations),
`p * x`, `p \\ y` or `ldiv!(x, p, y)`; `inv(p)` is the inverse plan. Plans are immutable and
may be used from any number of threads at once.

Properties: `N` (number of values), `n` (number of coefficients, `≤ N`), `ordering`
(`:increasing` or `:decreasing`; `:none` for the DCT kinds), `flags` and `num_threads` (as
given to FFTW).
"""
struct DCTPlan{K <: TransformKind, T <: Union{Float32, Float64}, M, P} <: AbstractFFTs.Plan{T}
    fft::P                         # FFTW real FFT (forward kinds) or its inverse, along the columns of N×M scratch
    twiddles::Vector{Complex{T}}   # scaled twiddle factors, the ordering's signs included
    N::Int                         # values
    n::Int                         # coefficients, 1 ≤ n ≤ N
    ordering::Symbol               # :increasing or :decreasing; :none for DCT2 and DCT3
    flags::UInt32                  # FFTW planner flags
    num_threads::Int               # FFTW threads
end

# lengths of the input and output vectors
_input_length(p::DCTPlan{<:ForwardKind}) = p.N
_input_length(p::DCTPlan{<:InverseKind}) = p.n
_output_length(p::DCTPlan{<:ForwardKind}) = p.n
_output_length(p::DCTPlan{<:InverseKind}) = p.N

################################################################################
# Construction

"""
    plan_chebyshev_transform(x::AbstractVector; n = length(x), ordering = :increasing, flags = FFTW.MEASURE, num_threads = 1)
    plan_chebyshev_transform(V::Type, N::Integer; n = N, ordering, flags, num_threads)

Plan the transform from the values of a function at the `N` first-kind Chebyshev points
[`chebyshev_points`](@ref)`(N; ordering)` to its first `n` Chebyshev coefficients (`1 ≤ n ≤ N`):
the coefficients `c` of the polynomial `f(x) = Σₖ c[k+1] Tₖ(x)` of degree `< N` through the
values, truncated to `n`. Elements are of type `V` (`eltype(x)` for the first form): a float or
a type made of floats, see [`DCTPlan`](@ref).

- `ordering`: the order of the points, `:increasing` (from `-cos(π/2N)` to `cos(π/2N)`) or
  `:decreasing` (`xⱼ = cos((2j-1)π/2N)`, `j = 1..N`, the usual one)
- `flags`, `num_threads`: FFTW planner flags and threads, see below

Making a plan is cheap after the first one with the same `eltype`'s float type and width, `N`,
`flags` and `num_threads`, whose FFTW plan it shares. Keep plans rather than making them in a
hot loop.

With the default `flags = FFTW.MEASURE`, FFTW times several algorithms when the first plan of
a float type, element width and `N` is made (tens to hundreds of milliseconds, once per
session) and keeps the fastest: from `N = 128` up, as much as 1.5× faster than the one
`FFTW.ESTIMATE` picks without timing. Which algorithm is fastest can change from run to run,
and with it the rounding of the results. For results that are the same in every run, and
plans made at once, pass `flags = FFTW.ESTIMATE`.

# Examples
```jldoctest
julia> x = chebyshev_points(8);

julia> p = plan_chebyshev_transform(x);

julia> c = p * (4x.^3 - 3x);       # T₃

julia> round.(c; digits = 12) == [0, 0, 0, 1, 0, 0, 0, 0]
true
```

See also: [`plan_ichebyshev_transform`](@ref), [`chebyshev_points`](@ref)
"""
plan_chebyshev_transform(x::AbstractVector; n::Integer = length(x), kwargs...) =
    plan_chebyshev_transform(eltype(x), length(x); n, kwargs...)
plan_chebyshev_transform(::Type{V}, N::Integer; n::Integer = N, ordering::Symbol = :increasing,
                         flags::Integer = FFTW.MEASURE, num_threads::Integer = 1) where V =
    _plan(ValuesToCoefficients, V, N, n, _check_ordering(ordering), flags, num_threads)

"""
    plan_ichebyshev_transform(c::AbstractVector; N = length(c), ordering = :increasing, flags = FFTW.MEASURE, num_threads = 1)
    plan_ichebyshev_transform(V::Type, N::Integer; n = N, ordering, flags, num_threads)

Plan the transform from `n` Chebyshev coefficients (`length(c)` in the first form) to the
values of `Σₖ c[k+1] Tₖ(x)` at the `N ≥ n` first-kind Chebyshev points
[`chebyshev_points`](@ref)`(N; ordering)`. The inverse of [`plan_chebyshev_transform`](@ref)
with the same arguments; see there for the keywords.
"""
plan_ichebyshev_transform(c::AbstractVector; N::Integer = length(c), kwargs...) =
    plan_ichebyshev_transform(eltype(c), N; n = length(c), kwargs...)
plan_ichebyshev_transform(::Type{V}, N::Integer; n::Integer = N, ordering::Symbol = :increasing,
                          flags::Integer = FFTW.MEASURE, num_threads::Integer = 1) where V =
    _plan(CoefficientsToValues, V, N, n, _check_ordering(ordering), flags, num_threads)

"""
    plan_dct2(x::AbstractVector; flags = FFTW.MEASURE, num_threads = 1)
    plan_dct2(V::Type, N::Integer; flags, num_threads)
    plan_dct3(x::AbstractVector; flags, num_threads)
    plan_dct3(V::Type, N::Integer; flags, num_threads)

Plan the orthonormal DCT-II (`plan_dct2`, as `FFTW.dct`) or DCT-III (`plan_dct3`, its inverse,
as `FFTW.idct`) of length `N`, for elements of type `V`, see [`DCTPlan`](@ref).
"""
plan_dct2(x::AbstractVector; kwargs...) = plan_dct2(eltype(x), length(x); kwargs...)
plan_dct2(::Type{V}, N::Integer; flags::Integer = FFTW.MEASURE, num_threads::Integer = 1) where V =
    _plan(DCT2, V, N, N, :none, flags, num_threads)
@doc (@doc plan_dct2)
plan_dct3(x::AbstractVector; kwargs...) = plan_dct3(eltype(x), length(x); kwargs...)
plan_dct3(::Type{V}, N::Integer; flags::Integer = FFTW.MEASURE, num_threads::Integer = 1) where V =
    _plan(DCT3, V, N, N, :none, flags, num_threads)

function _check_ordering(ordering::Symbol)
    ordering in _ORDERINGS ||
        throw(ArgumentError("ordering must be :increasing or :decreasing, got $(repr(ordering))"))
    return ordering
end

function _plan(::Type{K}, ::Type{V}, N::Integer, n::Integer, ordering::Symbol,
               flags::Integer, num_threads::Integer) where {K, V}
    T, M = _check_value_type(V)
    N >= 1 || throw(ArgumentError("the number of values N must be ≥ 1, got $N"))
    1 <= n <= N || throw(ArgumentError("the number of coefficients n must be in 1:N = 1:$N, got $n"))
    num_threads >= 1 || throw(ArgumentError("num_threads must be ≥ 1, got $num_threads"))
    return _plan(K, T, Val(M), Int(N), Int(n), ordering, UInt32(flags), Int(num_threads))
end
function _plan(::Type{K}, ::Type{T}, ::Val{M}, N::Int, n::Int, ordering::Symbol,
               flags::UInt32, num_threads::Int) where {K, T, M}
    fft = _fftw_plan(T, K, M, N, flags, num_threads)
    twiddles = _twiddles(T, K, N, ordering)
    return DCTPlan{K, T, M, typeof(fft)}(fft, twiddles, N, n, ordering, flags, num_threads)
end

################################################################################
# FFTW plans and twiddle factors, cached
#
# A forward FFTW plan serves every forward kind with the same (T, M, N, flags, num_threads), a
# backward one every inverse kind. The caches have lock-free reads, so making a DCTPlan costs
# two lookups once these exist.

const _FFTW_PLANS = LazyCache{NTuple{6, Int}, Any}()    # (T, forward, M, N, flags, num_threads)
const _TWIDDLES = LazyCache{NTuple{4, Int}, Any}()      # (T, kind, N, ordering)

# The FFTW plans: the real-to-complex FFT along the columns of an N×M real matrix (forward
# kinds) and the unnormalized complex-to-real one back (inverse kinds: the 1/N is in their
# twiddles), out of place. Made with FFTW.jl's plan constructors, on the scratch matrices'
# alignment (FFTW.plan_brfft would add PRESERVE_INPUT, which the scratch doesn't need, and
# both plan functions plan on arrays of their own).
_rfftw_plan(::Type{<:ForwardKind}, r::AbstractMatrix{T}, z, flags) where T =
    FFTW.rFFTWPlan{T, FFTW.FORWARD, false, 2}(r, z, 1, flags, FFTW.NO_TIMELIMIT)
_rfftw_plan(::Type{<:InverseKind}, r::AbstractMatrix{T}, z, flags) where T =
    FFTW.rFFTWPlan{Complex{T}, FFTW.BACKWARD, false, 2}(z, r, 1, flags, FFTW.NO_TIMELIMIT)

# The concrete FFTW plan types, asserted on lookups so that making a plan is type-stable.
for T in (Float32, Float64), K in (ValuesToCoefficients, CoefficientsToValues)
    plan_type = typeof(_rfftw_plan(K, zeros(T, 1, 1), zeros(Complex{T}, 1, 1), FFTW.ESTIMATE))
    @eval _fftw_plan_type(::Type{$T}, ::Type{<:$(K <: ForwardKind ? ForwardKind : InverseKind)}) = $plan_type
end

function _fftw_plan(::Type{T}, ::Type{K}, M::Int, N::Int, flags::UInt32, num_threads::Int) where {T, K}
    key = (cache_index(T), Int(K <: ForwardKind), M, N, Int(flags), num_threads)
    return (@cached _FFTW_PLANS key _make_fftw_plan(T, K, M, N, flags, num_threads)
           )::_fftw_plan_type(T, K)
end
function _make_fftw_plan(::Type{T}, ::Type{K}, M::Int, N::Int, flags::UInt32, num_threads::Int) where {T, K}
    # Planned on matrices with the alignment of the scratch matrices it is applied to (a plain
    # Array may be only 16-byte aligned): see "Aligned scratch buffers" in transforms.jl.
    store = Vector{UInt8}(undef, _scratch_nbytes(T, M, N))
    return GC.@preserve store begin
        r, z = _scratch(pointer(store), T, M, N)
        fill!(r, zero(T))
        fill!(z, zero(Complex{T}))
        FFTW.set_num_threads(() -> _rfftw_plan(K, r, z, flags), num_threads)
    end
end

function _twiddles(::Type{T}, ::Type{K}, N::Int, ordering::Symbol) where {T, K}
    key = (cache_index(T), cache_index(K), N, cache_index(ordering))
    return (@cached _TWIDDLES key _make_twiddles(T, K, N, ordering))::Vector{Complex{T}}
end

# Forward kinds: y[k] = Re(w[k] · F[k]), F the FFT of the reordered input.
# Inverse kinds: the backward FFT of w[k] · (x[k] - i x[N-k]), reordered.
# w[k] = s(k) · exp(∓iπk/2N), k = 0..N-1, with the kind's scale s(k), and a factor (-1)^k for
# the Chebyshev kinds with :increasing points: the Chebyshev kinds take values at the
# first-kind points in decreasing order (xⱼ = cos((2j-1)π/2N), the DCT's natural order), and
# reversing the points multiplies the coefficient of Tₖ by (-1)^k, since Tₖ(-x) = (-1)^k Tₖ(x).
function _make_twiddles(::Type{T}, ::Type{K}, N::Int, ordering::Symbol) where {T, K}
    direction = K <: ForwardKind ? -1 : 1
    return Complex{T}[(ordering === :increasing && isodd(k) ? -1 : 1) * _twiddle_scale(K, N, k) *
                      cispi(direction * k / (2N)) for k in 0:N-1]
end
_twiddle_scale(::Type{ValuesToCoefficients}, N, k) = k == 0 ? 1 / N : 2 / N
_twiddle_scale(::Type{CoefficientsToValues}, N, k) = k == 0 ? 1.0 : 0.5
_twiddle_scale(::Type{DCT2}, N, k) = k == 0 ? sqrt(1 / N) : sqrt(2 / N)
_twiddle_scale(::Type{DCT3}, N, k) = k == 0 ? sqrt(1 / N) : sqrt(1 / (2N))

################################################################################
# AbstractFFTs interface

Base.size(p::DCTPlan) = (_input_length(p),)
AbstractFFTs.output_size(p::DCTPlan) = (_output_length(p),)
AbstractFFTs.plan_inv(p::DCTPlan{K, T, M}) where {K, T, M} =
    _plan(_inverse_kind(K), T, Val(M), p.N, p.n, p.ordering, p.flags, p.num_threads)
# (AbstractFFTs caches the inverse in a field; making it again is cheap here)
Base.inv(p::DCTPlan) = AbstractFFTs.plan_inv(p)

_describe(::Type{ValuesToCoefficients}, p) = "Chebyshev transform, $(p.N) values → $(p.n) coefficients, $(p.ordering) points"
_describe(::Type{CoefficientsToValues}, p) = "inverse Chebyshev transform, $(p.n) coefficients → $(p.N) values, $(p.ordering) points"
_describe(::Type{DCT2}, p) = "orthonormal DCT-II of length $(p.N)"
_describe(::Type{DCT3}, p) = "orthonormal DCT-III of length $(p.N)"
function Base.show(io::IO, p::DCTPlan{K, T, M}) where {K, T, M}
    elements = M == 1 ? "$T" : "elements of $M $T"
    print(io, _describe(K, p), ", of ", elements)
end

################################################################################
# Serialization
#
# What JLD2 stores for a DCTPlan (ext/FastDCTsJLD2Ext.jl): its parameters, from which loading
# makes it again, sharing the FFTW plan of this session.

struct SerializedDCTPlan
    kind::Symbol
    T::DataType
    M::Int
    N::Int
    n::Int
    ordering::Symbol
    flags::UInt32
    num_threads::Int
end
SerializedDCTPlan(p::DCTPlan{K, T, M}) where {K, T, M} =
    SerializedDCTPlan(nameof(K), T, M, p.N, p.n, p.ordering, p.flags, p.num_threads)

const _KINDS = Dict(nameof(K) => K for K in (ValuesToCoefficients, CoefficientsToValues, DCT2, DCT3))
function DCTPlan(s::SerializedDCTPlan)
    K = get(_KINDS, s.kind, nothing)
    K === nothing && throw(ArgumentError("unknown transform kind $(repr(s.kind))"))
    return _plan(K, s.T, Val(s.M), s.N, s.n, s.ordering, s.flags, s.num_threads)
end
