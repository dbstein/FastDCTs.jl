################################################################################
# The transforms: a DCT of length N through a complex FFT of length N (Makhoul's algorithm).
#
# The input is viewed as an M×N real matrix (one column per element) and transformed along
# its rows, in a complex scratch buffer:
# - forward kinds: load the even-indexed values, then the odd-indexed ones reversed; FFT;
#   unload the real part of the twiddled result
# - inverse kinds: load the twiddled combinations x[k] - i x[N-k]; backward FFT; unload the
#   result reordered (the inverse of the forward load)

################################################################################
# Aligned scratch buffers
#
# FFTW uses its SIMD codelets only on arrays aligned like the array a plan was made on; a plan
# made with FFTW.UNALIGNED accepts any alignment but is 1.5-3× slower. Bumper allocates without
# alignment, so the scratch buffers are aligned by hand: _ALIGN - 1 extra bytes are allocated
# and the matrix starts at the first aligned address. Plans are made on a matrix aligned the
# same way, so their recorded alignment always matches.

const _ALIGN = 64   # bytes: covers FFTW's SSE2 (16), AVX (32) and AVX-512 (64) requirements

# bytes to allocate for an aligned M×N matrix of eltype C
@inline _aligned_nbytes(::Type{C}, M::Int, N::Int) where C = M * N * sizeof(C) + _ALIGN - 1
# the M×N matrix of eltype C at the first _ALIGN-aligned address at or after ptr
@inline function _aligned_matrix(ptr::Ptr, ::Type{C}, M::Int, N::Int) where C
    address = (UInt(ptr) + UInt(_ALIGN - 1)) & ~UInt(_ALIGN - 1)
    return UnsafeArray(Ptr{C}(address), (M, N))
end

################################################################################
# Load and unload

# forward kinds: buffer = [x₀, x₂, x₄, …, …, x₅, x₃, x₁] (0-based columns)
function _load!(buffer::AbstractMatrix{Complex{T}}, p::DCTPlan{<:ForwardKind, T, M},
                x::AbstractMatrix{T}) where {T, M}
    N = p.N
    half = (N - 1) ÷ 2
    even = iseven(N)
    offset1 = half + (even ? 1 : 0)
    offset2 = N + 2 + (even ? 0 : 1)
    if !even
        for j in 1:M
            @inbounds buffer[j, 1] = x[j, 1]
        end
    end
    for i in (even ? 1 : 2):half+1
        for j in 1:M
            @inbounds buffer[j, i] = x[j, 2i-1]
            @inbounds buffer[j, offset1+i] = x[j, offset2-2i]
        end
    end
    return nothing
end

# inverse kinds: x has n ≤ N columns, the missing high modes are zero
function _load!(buffer::AbstractMatrix{Complex{T}}, p::DCTPlan{<:InverseKind, T, M},
                x::AbstractMatrix{T}) where {T, M}
    N, n, w = p.N, p.n, p.twiddles
    # With :increasing points the twiddle of column i carries (-1)^(i-1), but its partner
    # x[:, N-i+2] needs (-1)^(N-i+1): they differ by (-1)^N.
    imoddity = Complex{T}(0, (isodd(N) && p.ordering === :increasing) ? -1 : 1)
    for j in 1:M
        @inbounds buffer[j, 1] = x[j, 1] * w[1]
    end
    # Column i pairs x[:, i] with x[:, N-i+2]; the partner exists (≤ n) for i ≥ a.
    # The ranges below partition 2:N; for n == N only the first is non-empty.
    a = N - n + 2
    for i in max(2, a):n                    # both present
        for j in 1:M
            @inbounds buffer[j, i] = w[i] * (x[j, i] - imoddity * x[j, N-i+2])
        end
    end
    for i in 2:min(n, a - 1)                # only x[:, i]
        for j in 1:M
            @inbounds buffer[j, i] = w[i] * x[j, i]
        end
    end
    for i in max(n + 1, a):N                # only the partner
        for j in 1:M
            @inbounds buffer[j, i] = w[i] * (-imoddity * x[j, N-i+2])
        end
    end
    for i in (n + 1):(a - 1)                # neither
        for j in 1:M
            @inbounds buffer[j, i] = zero(Complex{T})
        end
    end
    return nothing
end

# forward kinds: the first n modes
function _unload!(y::AbstractMatrix{T}, p::DCTPlan{<:ForwardKind, T, M},
                  buffer::AbstractMatrix{Complex{T}}) where {T, M}
    w = p.twiddles
    for i in 1:p.n
        for j in 1:M
            @inbounds y[j, i] = real(buffer[j, i] * w[i])
        end
    end
    return nothing
end

# inverse kinds: the inverse of the forward load
function _unload!(y::AbstractMatrix{T}, p::DCTPlan{<:InverseKind, T, M},
                  buffer::AbstractMatrix{Complex{T}}) where {T, M}
    N = p.N
    half = (N - 1) ÷ 2
    offset = isodd(N) ? 1 : 0
    for i in 1:half+1
        for j in 1:M
            @inbounds y[j, 2i-1] = real(buffer[j, i])
        end
    end
    for i in 1:half+(1-offset)
        for j in 1:M
            @inbounds y[j, N+2-2i-offset] = real(buffer[j, half+1+i])
        end
    end
    return nothing
end

################################################################################
# mul! and *

"""
    mul!(y::AbstractVector, p::DCTPlan, x::AbstractVector) -> y

Apply the plan `p` to `x`, writing the result to `y`, without allocating. The vectors may be
any `AbstractVector`s (views, reversed views, ranges, …) whose elements match the plan (see
[`DCTPlan`](@ref)), with `length(x) == size(p, 1)` and
`length(y) == AbstractFFTs.output_size(p, 1)`. `y` may be `x`.
"""
function LinearAlgebra.mul!(y::AbstractVector, p::DCTPlan{K, T, M}, x::AbstractVector) where {K, T, M}
    _check_eltype(eltype(x), T, Val(M))
    _check_eltype(eltype(y), T, Val(M))
    length(x) == _input_length(p) || _throw_length("input", _input_length(p), length(x))
    length(y) == _output_length(p) || _throw_length("output", _output_length(p), length(y))
    xr = _as_real_matrix(T, Val(M), x)
    yr = _as_real_matrix(T, Val(M), y)
    @no_escape begin
        buffer = _aligned_matrix(@alloc_ptr(_aligned_nbytes(Complex{T}, M, p.N)), Complex{T}, M, p.N)
        _transform!(yr, p, xr, buffer)
        nothing
    end
    return y
end

# The transform of the real matrix xr into yr, through the aligned M×N scratch matrix buffer.
# Nothing is checked.
@inline function _transform!(yr::AbstractMatrix{T}, p::DCTPlan{K, T, M}, xr::AbstractMatrix{T},
                             buffer::AbstractMatrix{Complex{T}}) where {K, T, M}
    _load!(buffer, p, xr)
    p.fft * buffer
    _unload!(yr, p, buffer)
    return nothing
end

Base.:*(p::DCTPlan, x::AbstractVector) = mul!(similar(x, _output_length(p)), p, x)

# The M×N real matrix view of a vector of N elements each made of M values of type T
# (1×N for M == 1: reinterpret(reshape, T, x) would be the vector itself)
@inline _as_real_matrix(::Type{T}, ::Val{1}, x::AbstractVector) where T = transpose(reinterpret(T, x))
@inline _as_real_matrix(::Type{T}, ::Val{M}, x::AbstractVector) where {T, M} = reinterpret(reshape, T, x)

# (lazy strings: the message is built only if the error is shown, which keeps the callers free
# of runtime dispatch)
@noinline _throw_length(what::String, expected::Int, got::Int) =
    throw(DimensionMismatch(lazy"$what vector must have length $expected, got $got"))
