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

Construction via `PlannedDCT(T, ET, dct_type, N; kwargs...)` is **not** thread-safe
(calls FFTW planners). Once constructed, `mul!` is thread-safe.

Supports scalar element types `ET <: Real`, vector element types
`ET = SVector{M, <:Real}` (batched transform), and ForwardDiff dual numbers.

Type parameters:
- `T`: underlying real float type used for the FFT
- `PT`: concrete FFTW plan type
- `ET`: element type of the input/output vectors

See also: `PlannedIDCT`, `getPlannedDCT`
"""
struct PlannedDCT{T, PT, ET}
    plan::PT
    scaled_twiddles::Vector{Complex{T}} # precomputed twiddle factors
    N::Int
    M::Int
    dct_type::Symbol
end

"""
    PlannedIDCT{T, PT, ET}

Non-allocating, thread-safe, ForwardDiff-differentiable plan for a Type-III DCT
(`:typeIII`) or a Chebyshev modes-to-values transform (`:modes2values`).

See also: `PlannedDCT`, `getPlannedIDCT`
"""
struct PlannedIDCT{T, PT, ET}
    plan::PT
    scaled_twiddles::Vector{Complex{T}} # precomputed twiddle factors
    N::Int
    M::Int
    dct_type::Symbol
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
function get_scaled_twiddles(N::Int, ::Type{T}, ::Val{:typeII}) where T
    r, twiddles = get_twiddles(N, T, Val(:typeII))
    scaled_twiddles = twiddles .* sqrt(2/N)
    scaled_twiddles[1] /= sqrt(2)
    return scaled_twiddles
end
function get_scaled_twiddles(N::Int, ::Type{T}, ::Val{:values2modes}) where T
    r, twiddles = get_twiddles(N, T, Val(:values2modes))
    scaled_twiddles = twiddles .* (2/N) .* (-1).^r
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
function get_scaled_twiddles(N::Int, ::Type{T}, ::Val{:typeIII}) where T
    r, twiddles = get_twiddles(N, T, Val(:typeIII))
    scaled_twiddles = twiddles .* sqrt(N/2)
    scaled_twiddles[1] *= sqrt(2)
    return scaled_twiddles
end
function get_scaled_twiddles(N::Int, ::Type{T}, ::Val{:modes2values}) where T
    r, twiddles = get_twiddles(N, T, Val(:modes2values))
    scaled_twiddles = twiddles .* (N/2) .* (-1).^r
    scaled_twiddles[1] *= 2
    return scaled_twiddles
end

# Twiddle Factors for the different transform types
################################################################################

################################################################################

################################################################################
# Construction functions for the planned transforms

"""
    PlannedDCT(::Type{T}, ::Type{ET}, dct_type::Symbol, N::Int; kwargs...)

Factory constructor for DCT/IDCT plans. Returns a `PlannedDCT` for forward transforms
(`:typeII`, `:values2modes`) and a `PlannedIDCT` for inverse transforms
(`:typeIII`, `:modes2values`).

Arguments:
- `T`: underlying real float type (e.g. `Float64`)
- `ET`: element type of input/output vectors (e.g. `Float64`, `SVector{3,Float64}`,
  or `ForwardDiff.Dual`)
- `dct_type`: one of `:typeII`, `:typeIII`, `:values2modes`, `:modes2values`
- `N`: transform length
- `flags`: FFTW planner flags (default `FFTW.ESTIMATE`). `FFTW.UNALIGNED` is always
  OR'd in because plans are applied to Bumper-allocated buffers with unpredictable alignment.
- `kwargs...`: forwarded to `plan_fft!` / `plan_ifft!` (e.g. `num_threads=4`)

See also: `getPlannedDCT`, `getPlannedIDCT`
"""
function PlannedDCT(
    ::Type{T},
    ::Type{ET},
    dct_type::Symbol,
    N::Int;
    num_threads::Int=1,
    flags::UInt32=FFTW.ESTIMATE,
    kwargs...
) where {T <: Real, ET}
    M = sizeof(ET) ÷ sizeof(T)
    @assert dct_type ∈ (:typeII, :typeIII, :values2modes, :modes2values) "dct_type must be one of :typeII, :typeIII, :values2modes, :modes2values"
    plan_func = dct_type ∈ (:typeII, :values2modes) ? plan_fft! : plan_ifft!
    # Always set UNALIGNED: plans are applied to Bumper-allocated UnsafeArrays
    # whose alignment may differ from the planning array.
    plan = plan_func(zeros(Complex{T}, M, N), 2; num_threads, flags=flags | FFTW.UNALIGNED, kwargs...)
    scaled_twiddles = get_scaled_twiddles(N, T, Val(dct_type))
    Plan_func = dct_type ∈ (:typeII, :values2modes) ? PlannedDCT : PlannedIDCT
    return Plan_func{T, typeof(plan), ET}(plan, scaled_twiddles, N, M, dct_type)
end

# Construction functions for the planned transforms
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
function _load!(
    buff::AbstractMatrix{Complex{T}},
    p::PlannedIDCT{T},
    x::AbstractMatrix{T},
) where T <: Real
    oddity = (isodd(p.N) && p.dct_type == :modes2values) ? -1 : 1
    imoddity = im*oddity
    for j in 1:p.M
        @inbounds buff[j, 1] = x[j, 1] * p.scaled_twiddles[1]
    end
    for i in 2:p.N
        for j in 1:p.M
            @inbounds buff[j, i] = p.scaled_twiddles[i] * (x[j, i] - imoddity*x[j, p.N - i + 2])
        end
    end
    return nothing
end

# unload and twiddle, forward transform
function _unload!(
    y::AbstractMatrix{T},
    p::PlannedDCT{T},
    buff::AbstractMatrix{Complex{T}},
) where T <: Real
    # loop here is a little faster than @. y = real(buff * p.scaled_twiddles)
    for i in 1:p.N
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
    @assert length(x) == p.N "Input vector must have length $(p.N)"
    @assert length(y) == p.N "Output vector must have length $(p.N)"
    @assert M == p.M "Element type of input vector not compatible with plan"
    (xr, yr) = if T == ET
        (x', y')
    else
        (reinterpret(reshape, T, x), reinterpret(reshape, T, y))
    end
    @no_escape begin
        complex_buffer = @alloc(Complex{T}, M, p.N)
        _mul!(yr, p, xr, complex_buffer)
        nothing
    end
    return y
end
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

const DCT_Plan_Cache = LazyCache{Tuple{Int, Int, Int, Int}, PlannedDCT}()
function getPlannedDCT(
    ::Type{T},
    ::Type{ET},
    dct_type::Symbol,
    N::Int;
    kwargs...,
) where {T <: Real, ET}
    return (@cached DCT_Plan_Cache (cache_index(T), cache_index(ET), cache_index(dct_type), N) PlannedDCT(T, ET, dct_type, N; kwargs...)
           )::PlannedDCT{T, _fftw_forward_plan_type(T), ET}
end

const IDCT_Plan_Cache = LazyCache{Tuple{Int, Int, Int, Int}, PlannedIDCT}()
function getPlannedIDCT(
    ::Type{T},
    ::Type{ET},
    dct_type::Symbol,
    N::Int;
    kwargs...,
) where {T <: Real, ET}
    # PlannedDCT is the unified factory constructor: it returns a PlannedIDCT
    # when dct_type ∈ (:typeIII, :modes2values).
    return (@cached IDCT_Plan_Cache (cache_index(T), cache_index(ET), cache_index(dct_type), N) PlannedDCT(T, ET, dct_type, N; kwargs...)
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
end
struct SerializedPlannedIDCT
    T::Type
    ET::Type
    dct_type::Symbol
    N::Int
end

JLD2.writeas(::Type{<:PlannedDCT}) = SerializedPlannedDCT
JLD2.writeas(::Type{<:PlannedIDCT}) = SerializedPlannedIDCT
function JLD2.wconvert(
    ::Type{SerializedPlannedDCT},
    P::PlannedDCT{T, PT, ET}
) where {T, PT, ET}
    return SerializedPlannedDCT(T, ET, P.dct_type, P.N)
end
function JLD2.wconvert(
    ::Type{SerializedPlannedIDCT},
    P::PlannedIDCT{T, PT, ET}
) where {T, PT, ET}
    return SerializedPlannedIDCT(T, ET, P.dct_type, P.N)
end
function JLD2.rconvert(
    ::Type{<:PlannedDCT}, 
    x::SerializedPlannedDCT,
)
    return getPlannedDCT(
        x.T,
        x.ET,
        x.dct_type,
        x.N,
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
        x.N,
    )
end
################################################################################
