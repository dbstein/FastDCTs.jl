# Test helpers. assert_noalloc and myrand are copied from JellySim.jl
# (test/test_utils.jl and src/utils/random.jl); the Chebyshev reference
# functions replace JellySim's ChebyshevTPoints / ChebyshevVandermondeMatrix
# so that the tests do not need Polynomials.jl.

"""
    assert_noalloc(f)

Assert that `f()` allocates zero bytes. Calls `f()` once first to ensure the
function is compiled, then checks `@allocated(f()) == 0`.
"""
function assert_noalloc(f)
    f()
    @test @allocated(f()) == 0
end

myrand(::Type{T}) where T = rand(T)
myrand(::Type{T}) where T <: SVector = rand(T)
function myrand(::Type{ForwardDiff.Dual{F, T, M}}) where {F, T, M}
    return ForwardDiff.Dual{F, T, M}(
        rand(T),
        ForwardDiff.Partials{M, T}(Tuple(rand(T) for _ in 1:M))
    )
end
function myrand(::Type{T}, N::Int) where T
    return T[myrand(T) for _ in 1:N]
end

# First-kind Chebyshev nodes cos((2j-1)π/2N) on [-1, 1], in increasing (default)
# or decreasing order; computed independently of the package's chebyshev_points
function ChebyshevTPoints(N::Integer, ::Type{T}=Float64; ordering::Symbol=:increasing) where T
    x = cos.(T(π) * (2*(1:N) .- 1) / (2*N))
    return ordering === :increasing ? reverse(x) : x
end

# V[i, k+1] = T_k(x_i) on the nodes above, so that V * f̂ = f
function ChebyshevVandermondeMatrix(N::Integer, ::Type{T}=Float64; ordering::Symbol=:increasing) where T
    x = ChebyshevTPoints(N, T; ordering)
    return [cos(k * acos(xi)) for xi in x, k in 0:N-1]
end

# All the floats in a vector, flattened. Use to compare vectors of Duals:
# ≈ on Duals compares only their values, not their partials.
flat(v) = collect(reinterpret(basefloat(eltype(v)), collect(v)))
basefloat(::Type{T}) where T <: AbstractFloat = T
basefloat(::Type{<:SVector{N, T}}) where {N, T} = basefloat(T)
basefloat(::Type{<:ForwardDiff.Dual{G, T}}) where {G, T} = basefloat(T)
