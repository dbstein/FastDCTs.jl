"""
Rectangular FFT-Based Chebyshev Transforms

Non-allocating rectangular transforms between `Nsmall` Chebyshev coefficients
and `N` Chebyshev values (where `Nsmall ≤ N`).

- Coefficients → Values: zero-pad `Nsmall` coefficients to `N`, then apply modes2values.
- Values → Coefficients: apply values2modes on `N` values, then truncate to `Nsmall`.
"""

"""
    PlannedRectangularDCT{T, PT, ET}

Non-allocating rectangular Chebyshev values-to-modes transform.
Wraps a square `PlannedDCT` of size `N` and truncates the output to `Nsmall` coefficients.

See also: PlannedRectangularIDCT, getPlannedRectangularDCT
"""
struct PlannedRectangularDCT{T, PT <: PlannedDCT{T}, ET}
    square_plan::PT
    N::Int
    Nsmall::Int
    M::Int
end

"""
    PlannedRectangularIDCT{T, PT, ET}

Non-allocating rectangular Chebyshev modes-to-values transform.
Wraps a square `PlannedIDCT` of size `N` and zero-pads from `Nsmall` to `N` before
applying the transform.

See also: PlannedRectangularDCT, getPlannedRectangularIDCT
"""
struct PlannedRectangularIDCT{T, PT <: PlannedIDCT{T}, ET}
    square_plan::PT
    N::Int
    Nsmall::Int
    M::Int
end

################################################################################
# Construction

function _check_rectangular_sizes(N::Int, Nsmall::Int)
    1 <= Nsmall <= N || throw(ArgumentError("need 1 ≤ Nsmall ≤ N, got Nsmall = $Nsmall, N = $N"))
    return nothing
end

"""
    PlannedRectangularDCT(::Type{T}, ::Type{ET}, N, Nsmall; ordering=nothing, num_threads=1, flags=FFTW.ESTIMATE)

Construct a rectangular values-to-modes plan that transforms `N` values and
returns `Nsmall` coefficients (`1 ≤ Nsmall ≤ N`). The keywords are those of `PlannedDCT`.
"""
function PlannedRectangularDCT(
    ::Type{T},
    ::Type{ET},
    N::Int,
    Nsmall::Int;
    kwargs...,
) where {T <: Real, ET}
    _check_rectangular_sizes(N, Nsmall)
    p = getPlannedDCT(T, ET, :values2modes, N; kwargs...)
    M = sizeof(ET) ÷ sizeof(T)
    return PlannedRectangularDCT{T, typeof(p), ET}(p, N, Nsmall, M)
end

"""
    PlannedRectangularIDCT(::Type{T}, ::Type{ET}, N, Nsmall; ordering=nothing, num_threads=1, flags=FFTW.ESTIMATE)

Construct a rectangular modes-to-values plan that transforms `Nsmall` coefficients
(zero-padded to `N`) and returns `N` values (`1 ≤ Nsmall ≤ N`). The keywords are those
of `PlannedIDCT`.
"""
function PlannedRectangularIDCT(
    ::Type{T},
    ::Type{ET},
    N::Int,
    Nsmall::Int;
    kwargs...,
) where {T <: Real, ET}
    _check_rectangular_sizes(N, Nsmall)
    p = getPlannedIDCT(T, ET, :modes2values, N; kwargs...)
    M = sizeof(ET) ÷ sizeof(T)
    return PlannedRectangularIDCT{T, typeof(p), ET}(p, N, Nsmall, M)
end

# Construction
################################################################################

################################################################################
# mul! interface
#
# The square plan's _load! / _unload! take the narrower side as it is: values2modes
# writes only the first Nsmall modes, modes2values reads the missing modes as zero.
# Inputs and outputs are only indexed, so any AbstractVector works (views with
# strides, reversed views, ranges, Bumper/UnsafeArrays).

"""
    mul!(y::AbstractVector, p::PlannedRectangularDCT, x::AbstractVector)

Rectangular values-to-modes: transform `N` values in `x` and write the first
`Nsmall` coefficients to `y`.
"""
function LinearAlgebra.mul!(
    y::AbstractVector{ET},
    p::PlannedRectangularDCT{T, PT, ET},
    x::AbstractVector{ET},
) where {T <: Real, PT, ET}
    length(x) == p.N || _throw_length("input", p.N, length(x))
    length(y) == p.Nsmall || _throw_length("output", p.Nsmall, length(y))
    xr = _as_real_matrix(T, x)
    yr = _as_real_matrix(T, y)
    @no_escape begin
        complex_buffer = _aligned_matrix(@alloc_ptr(_aligned_nbytes(Complex{T}, p.M, p.N)), Complex{T}, p.M, p.N)
        _mul!(yr, p.square_plan, xr, complex_buffer)
        nothing
    end
    return y
end

"""
    mul!(y::AbstractVector, p::PlannedRectangularIDCT, x::AbstractVector)

Rectangular modes-to-values: zero-pad `Nsmall` coefficients in `x` to length `N`,
transform, and write `N` values to `y`.
"""
function LinearAlgebra.mul!(
    y::AbstractVector{ET},
    p::PlannedRectangularIDCT{T, PT, ET},
    x::AbstractVector{ET},
) where {T <: Real, PT, ET}
    length(x) == p.Nsmall || _throw_length("input", p.Nsmall, length(x))
    length(y) == p.N || _throw_length("output", p.N, length(y))
    xr = _as_real_matrix(T, x)
    yr = _as_real_matrix(T, y)
    @no_escape begin
        complex_buffer = _aligned_matrix(@alloc_ptr(_aligned_nbytes(Complex{T}, p.M, p.N)), Complex{T}, p.M, p.N)
        _mul!(yr, p.square_plan, xr, complex_buffer)
        nothing
    end
    return y
end

# mul! interface
################################################################################

################################################################################
# Allocation-Free Dict Access

# keyed by (T, ET, N, Nsmall, ordering, num_threads, flags)
const RectDCT_Plan_Cache = LazyCache{NTuple{7, Int}, PlannedRectangularDCT}()

"""
    getPlannedRectangularDCT(T, ET, N, Nsmall; ordering=nothing, num_threads=1, flags=FFTW.ESTIMATE)

Retrieve or create a cached `PlannedRectangularDCT` for the given parameters.
"""
function getPlannedRectangularDCT(
    ::Type{T},
    ::Type{ET},
    N::Int,
    Nsmall::Int;
    ordering::Union{Nothing, Symbol}=nothing,
    num_threads::Integer=1,
    flags::Integer=FFTW.ESTIMATE,
) where {T <: Real, ET}
    ordering = _resolve_ordering(:values2modes, ordering)
    key = (cache_index(T), cache_index(ET), N, Nsmall, cache_index(ordering), Int(num_threads), Int(flags))
    return (@cached RectDCT_Plan_Cache key PlannedRectangularDCT(T, ET, N, Nsmall; ordering, num_threads, flags)
           )::PlannedRectangularDCT{T, PlannedDCT{T, _fftw_forward_plan_type(T), ET}, ET}
end

# keyed by (T, ET, N, Nsmall, ordering, num_threads, flags)
const RectIDCT_Plan_Cache = LazyCache{NTuple{7, Int}, PlannedRectangularIDCT}()

"""
    getPlannedRectangularIDCT(T, ET, N, Nsmall; ordering=nothing, num_threads=1, flags=FFTW.ESTIMATE)

Retrieve or create a cached `PlannedRectangularIDCT` for the given parameters.
"""
function getPlannedRectangularIDCT(
    ::Type{T},
    ::Type{ET},
    N::Int,
    Nsmall::Int;
    ordering::Union{Nothing, Symbol}=nothing,
    num_threads::Integer=1,
    flags::Integer=FFTW.ESTIMATE,
) where {T <: Real, ET}
    ordering = _resolve_ordering(:modes2values, ordering)
    key = (cache_index(T), cache_index(ET), N, Nsmall, cache_index(ordering), Int(num_threads), Int(flags))
    return (@cached RectIDCT_Plan_Cache key PlannedRectangularIDCT(T, ET, N, Nsmall; ordering, num_threads, flags)
           )::PlannedRectangularIDCT{T, PlannedIDCT{T, _fftw_backward_plan_type(T), ET}, ET}
end

# Allocation-Free Dict Access
################################################################################
