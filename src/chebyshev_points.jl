"""
    chebyshev_points([T = Float64,] N::Integer; ordering = :increasing) -> Vector{T}

The `N` Chebyshev points of the first kind, `xⱼ = cos((2j-1)π/2N)`, `j = 1..N`: the points
whose values [`plan_chebyshev_transform`](@ref) takes and [`plan_ichebyshev_transform`](@ref)
returns, in the same `ordering`:

- `:increasing` (the default): from `-cos(π/2N)` up to `cos(π/2N)`
- `:decreasing`: the order of the formula above, from `cos(π/2N)` down

# Examples
```jldoctest
julia> chebyshev_points(3)
3-element Vector{Float64}:
 -0.8660254037844386
  0.0
  0.8660254037844386
```
"""
chebyshev_points(N::Integer; kwargs...) = chebyshev_points(Float64, N; kwargs...)
function chebyshev_points(::Type{T}, N::Integer; ordering::Symbol = :increasing) where T <: AbstractFloat
    N >= 1 || throw(ArgumentError("the number of points N must be ≥ 1, got $N"))
    _check_ordering(ordering)
    # cos((2j-1)π/2N) = sin((N-2j+1)π/2N): the sinpi form is exactly antisymmetric about 0,
    # with an exact 0 in the middle for odd N (the sign goes inside, so that it is +0.0, not -0.0)
    s = ordering === :decreasing ? 1 : -1
    return T[sinpi(T(s * (N - 2j + 1)) / (2N)) for j in 1:N]
end
