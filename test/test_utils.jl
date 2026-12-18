# Test helpers. assert_noalloc and myrand are adapted from JellySim.jl (test/test_utils.jl and
# src/utils/random.jl).

"""
    assert_noalloc(f)

Assert that `f()` allocates zero bytes. Calls `f()` once first to ensure the function is
compiled, then checks `@allocated(f()) == 0`.
"""
function assert_noalloc(f)
    f()
    @test @allocated(f()) == 0
end

# A user type made of floats, with a field of size zero: transformable like an SVector{3}.
struct Triple
    a::Float64
    bc::NTuple{2, Float64}
    nothing_here::Tuple{}
end

const DT = ForwardDiff.Dual{Nothing, Float64, 4}

# random values, with random partials for Duals
myrand(::Type{T}) where T = rand(T)
myrand(::Type{ForwardDiff.Dual{F, T, M}}) where {F, T, M} =
    ForwardDiff.Dual{F, T, M}(rand(T), ForwardDiff.Partials{M, T}(ntuple(_ -> rand(T), M)))
myrand(::Type{SVector{K, T}}) where {K, T} = SVector{K, T}(ntuple(_ -> myrand(T), K))
myrand(::Type{Triple}) = Triple(rand(), (rand(), rand()), ())
myrand(::Type{T}, N::Int) where T = T[myrand(T) for _ in 1:N]

# The float type an element type is made of
basefloat(::Type{T}) where T <: AbstractFloat = T
basefloat(::Type{V}) where V = basefloat(fieldtype(V, 1))

# The floats of a vector, as a matrix with one column per element; and flattened. Compare
# vectors of Duals with these: ≈ on Duals compares only their values, not their partials.
floats(v) = reshape(collect(reinterpret(basefloat(eltype(v)), collect(v))), :, length(v))
flat(v) = vec(floats(v))

# y is the matrix A applied to x, element by element and float by float, to the accuracy of
# x's float type (compared in Float64)
function matches(y, A, x)
    T = basefloat(eltype(x))
    return isapprox(Float64.(floats(y)), Float64.(floats(x)) * transpose(A);
                    rtol = T === Float32 ? 1e-5 : 1e-13)
end

# First-kind Chebyshev points cos((2j-1)π/2N), and V[j, k+1] = Tₖ(xⱼ) (so V * c = values),
# computed independently of the package
function reference_points(N::Integer, ::Type{T} = Float64; ordering::Symbol = :increasing) where T
    x = cos.(T(π) * (2 * (1:N) .- 1) / (2N))
    return ordering === :increasing ? reverse(x) : x
end
function chebyshev_matrix(N::Integer; ordering::Symbol = :increasing)
    V = [cospi(k * (2j - 1) / (2N)) for j in 1:N, k in 0:N-1]
    return ordering === :increasing ? V[end:-1:1, :] : V
end
# the orthonormal DCT-II matrix (its transpose is the DCT-III)
dct_matrix(N::Integer) = [(k == 0 ? sqrt(1 / N) : sqrt(2 / N)) * cospi(k * (2j + 1) / (2N)) for k in 0:N-1, j in 0:N-1]

# A random layout of segments with the given (N, n): in random order, with random gaps, in
# arrays whose elements are 1/rx (values) and 1/rc (coefficients) of a value. Returns the
# Segments and the lengths the two arrays need (with a little room at the end).
function random_segments(sizes; rx = 1, rc = 1)
    N, n = first.(sizes), last.(sizes)
    function place(lengths, r)
        starts, position = zeros(Int, length(lengths)), 1
        for f in sortperm(rand(length(lengths)))
            position += rand(0:2)
            starts[f] = position
            position += r * lengths[f]
        end
        return starts, position - 1 + rand(0:2)
    end
    value_starts, Lx = place(N, rx)
    coefficient_starts, Lc = place(n, rc)
    return Segments(N, value_starts, coefficient_starts; n), Lx, Lc
end
