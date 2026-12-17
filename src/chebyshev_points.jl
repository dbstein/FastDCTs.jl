"""
    chebyshev_points(N, T=Float64; ordering=:increasing) -> Vector{T}

The `N` Chebyshev points of the first kind, `x_j = cos((2j-1)π/(2N))`, `j = 1..N`: the
nodes on which the `:values2modes` and `:modes2values` transforms act.

- `ordering = :increasing` (the default): from `-cos(π/2N)` up to `cos(π/2N)`
- `ordering = :decreasing`: the order of the formula above, from `cos(π/2N)` down

A transform planned with a given `ordering` expects (or returns) values at the points
in that order.

# Examples
```julia-repl
julia> chebyshev_points(3)
3-element Vector{Float64}:
 -0.8660254037844386
  0.0
  0.8660254037844386
```
"""
function chebyshev_points(N::Integer, ::Type{T}=Float64; ordering::Symbol=:increasing) where T <: AbstractFloat
    N >= 1 || throw(ArgumentError("number of points N must be ≥ 1, got $N"))
    ordering in _ORDERINGS || throw(ArgumentError("ordering must be :increasing or :decreasing, got $(repr(ordering))"))
    # cos((2j-1)π/2N) = sin((N-2j+1)π/2N): the sinpi form is exactly antisymmetric
    # about 0, with an exact 0 in the middle for odd N (the sign goes inside, so that
    # it is +0.0, not -0.0)
    s = ordering === :decreasing ? 1 : -1
    return T[sinpi(T(s * (N - 2j + 1)) / (2N)) for j in 1:N]
end
