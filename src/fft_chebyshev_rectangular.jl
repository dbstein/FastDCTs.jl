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

"""
    PlannedRectangularDCT(::Type{T}, ::Type{ET}, N, Nsmall; kwargs...)

Construct a rectangular values-to-modes plan that transforms `N` values and
returns `Nsmall` coefficients.
"""
function PlannedRectangularDCT(
    ::Type{T},
    ::Type{ET},
    N::Int,
    Nsmall::Int;
    kwargs...,
) where {T <: Real, ET}
    @assert Nsmall <= N "Nsmall must be ≤ N"
    p = getPlannedDCT(T, ET, :values2modes, N; kwargs...)
    M = sizeof(ET) ÷ sizeof(T)
    return PlannedRectangularDCT{T, typeof(p), ET}(p, N, Nsmall, M)
end

"""
    PlannedRectangularIDCT(::Type{T}, ::Type{ET}, N, Nsmall; kwargs...)

Construct a rectangular modes-to-values plan that transforms `Nsmall` coefficients
(zero-padded to `N`) and returns `N` values.
"""
function PlannedRectangularIDCT(
    ::Type{T},
    ::Type{ET},
    N::Int,
    Nsmall::Int;
    kwargs...,
) where {T <: Real, ET}
    @assert Nsmall <= N "Nsmall must be ≤ N"
    p = getPlannedIDCT(T, ET, :modes2values, N; kwargs...)
    M = sizeof(ET) ÷ sizeof(T)
    return PlannedRectangularIDCT{T, typeof(p), ET}(p, N, Nsmall, M)
end

# Construction
################################################################################

################################################################################
# mul! interface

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
    @assert length(x) == p.N "Input vector must have length $(p.N)"
    @assert length(y) == p.Nsmall "Output vector must have length $(p.Nsmall)"
    M = p.M
    @no_escape begin
        # Copy input into stack matrix (avoids reinterpret wrapper allocations on non-Vector)
        xr = @alloc(T, M, p.N)
        GC.@preserve x Base.unsafe_copyto!(Ptr{T}(pointer(xr)), Ptr{T}(pointer(x)), M * p.N)
        full_out = @alloc(T, M, p.N)
        complex_buffer = @alloc(Complex{T}, M, p.N)
        _mul!(full_out, p.square_plan, xr, complex_buffer)
        # Truncate: copy first Nsmall columns to y
        GC.@preserve y Base.unsafe_copyto!(Ptr{T}(pointer(y)), Ptr{T}(pointer(full_out)), M * p.Nsmall)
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
    @assert length(x) == p.Nsmall "Input vector must have length $(p.Nsmall)"
    @assert length(y) == p.N "Output vector must have length $(p.N)"
    M = p.M
    @no_escape begin
        padded = @alloc(T, M, p.N)
        # Copy Nsmall coefficients into first columns
        GC.@preserve x Base.unsafe_copyto!(Ptr{T}(pointer(padded)), Ptr{T}(pointer(x)), M * p.Nsmall)
        # Zero the padding region
        for i in (p.Nsmall+1):p.N
            for j in 1:M
                @inbounds padded[j, i] = zero(T)
            end
        end
        complex_buffer = @alloc(Complex{T}, M, p.N)
        yr = @alloc(T, M, p.N)
        _mul!(yr, p.square_plan, padded, complex_buffer)
        # Copy result to y
        GC.@preserve y Base.unsafe_copyto!(Ptr{T}(pointer(y)), Ptr{T}(pointer(yr)), M * p.N)
        nothing
    end
    return y
end

# mul! interface
################################################################################

################################################################################
# Allocation-Free Dict Access

const RectDCT_Plan_Cache = LazyCache{Tuple{Int, Int, Int, Int}, PlannedRectangularDCT}()

"""
    getPlannedRectangularDCT(T, ET, N, Nsmall; kwargs...)

Retrieve or create a cached `PlannedRectangularDCT` for the given parameters.
"""
function getPlannedRectangularDCT(
    ::Type{T},
    ::Type{ET},
    N::Int,
    Nsmall::Int;
    kwargs...,
) where {T <: Real, ET}
    return (@cached RectDCT_Plan_Cache (cache_index(T), cache_index(ET), N, Nsmall) PlannedRectangularDCT(T, ET, N, Nsmall; kwargs...)
           )::PlannedRectangularDCT{T, PlannedDCT{T, _fftw_forward_plan_type(T), ET}, ET}
end

const RectIDCT_Plan_Cache = LazyCache{Tuple{Int, Int, Int, Int}, PlannedRectangularIDCT}()

"""
    getPlannedRectangularIDCT(T, ET, N, Nsmall; kwargs...)

Retrieve or create a cached `PlannedRectangularIDCT` for the given parameters.
"""
function getPlannedRectangularIDCT(
    ::Type{T},
    ::Type{ET},
    N::Int,
    Nsmall::Int;
    kwargs...,
) where {T <: Real, ET}
    return (@cached RectIDCT_Plan_Cache (cache_index(T), cache_index(ET), N, Nsmall) PlannedRectangularIDCT(T, ET, N, Nsmall; kwargs...)
           )::PlannedRectangularIDCT{T, PlannedIDCT{T, _fftw_backward_plan_type(T), ET}, ET}
end

# Allocation-Free Dict Access
################################################################################
