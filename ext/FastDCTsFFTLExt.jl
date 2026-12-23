# Batched transforms on GPUs (GPUBatchedDCTPlan), through FFTL's real DCTs.
#
# Segments with the same (N, n) form a class. Each class goes through FFTL's real DCT (REDFT10,
# a DCT-II, for forward kinds; REDFT01, a DCT-III, for inverse kinds), reading the source and
# writing the destination in place: FFTL indexes its arrays linearly, and the arrays it gets
# (_SegmentArray) map its indices to the class's segments, with the scaling, the ordering's
# signs ((-1)^k for coefficient k with :increasing points), the zeros past the n coefficients of
# inverse kinds and the truncation to n coefficients of forward kinds. For even N whose N/2 has
# only small prime factors, FFTL does the whole DCT in one kernel (Makhoul's permutation, a
# complex FFT of N/2 and the post-processing), so that the class takes one pass through memory.
# (On CUDA, FFTL compiles its kernels for arrays of other types than CuArray from the branch
# array-hooks of github.com/dbstein/FFTL.jl on, which is not yet in a release; from its commit
# 1e4f9cf on, its DCTs take a segment's start once per segment, see FFTL.itembase below.)
#
# Until December 2026 classes whose N is a power of two went through a kernel of our own, which
# transformed them in local memory in one pass; FFTL in place came within 1.0–1.6× of it either
# way, and was faster for wide values, so it went (docs/design/api-redesign.md).
module FastDCTsFFTLExt

using FastDCTs: FastDCTs, Segments, GPUBatchedDCTPlan, ValuesToCoefficients, CoefficientsToValues,
    DCT2, DCT3, ForwardKind, InverseKind, ChebyshevKind, _elements_per_value, _check_input_ranges,
    _check_output_ranges, _extents
import FFTL
import KernelAbstractions as KA
import Adapt
using GPUArraysCore: AbstractGPUArray, AbstractGPUVector
using LinearAlgebra: LinearAlgebra, mul!

FastDCTs._backend(X::AbstractGPUArray) = KA.get_backend(X)

# A class: its segments' starts in the source and in the destination
# (device, 0-based elements, S of them: the live ones, then the padding, see _padded), and
# FFTL's DCT of its array (see _SegmentArray)
struct FFTLClass{I, T, P}
    N::Int
    n::Int
    S::Int                # segments, padding included
    live::Int             # segments without the padding
    in_starts::I
    out_starts::I
    scales::NTuple{2, T}  # of coefficient 0 and of the others
    fft::P
end

struct Execution{F, S}
    fftl::Vector{F}       # the classes
    streams::S            # their streams, or nothing (FastDCTs._class_streams)
end

# The scales of coefficient 0 and of the others, between the coefficients and FFTL's DCTs:
# REDFT10 gives Yₖ = 2 Σⱼ xⱼ cos(πk(2j+1)/2N); REDFT01 gives yⱼ = X₀ + 2 Σₖ Xₖ cos(πk(2j+1)/2N).
_scales(::Type{ValuesToCoefficients}, N) = (1 / (2N), 1 / N)
_scales(::Type{CoefficientsToValues}, N) = (1.0, 0.5)
_scales(::Type{DCT2}, N) = (sqrt(1 / N) / 2, sqrt(1 / (2N)))
_scales(::Type{DCT3}, N) = (sqrt(1 / N), sqrt(1 / (2N)))

_fftl_kind(::Type{<:ForwardKind}) = FFTL.REDFT10
_fftl_kind(::Type{<:InverseKind}) = FFTL.REDFT01

FastDCTs._gpu_batched_plan(::KA.CPU, ::Type{K}, ::Type{T}, ::Val{M}, s::Segments,
                           ordering::Symbol) where {K, T, M} =
    throw(ArgumentError("batched transforms on the CPU use FFTW: leave `backend` out"))

function FastDCTs._gpu_batched_plan(backend::KA.Backend, ::Type{K}, ::Type{T}, ::Val{M}, s::Segments,
                                    ordering::Symbol) where {K, T, M}
    _check_fftl(backend)
    in_starts = K <: ForwardKind ? s.value_starts : s.coefficient_starts
    out_starts = K <: ForwardKind ? s.coefficient_starts : s.value_starts
    sizes = sort!(unique!(collect(zip(s.N, s.n))))
    class_of = Dict(size => c for (c, size) in enumerate(sizes))
    members = [Int[] for _ in sizes]
    for f in sortperm(in_starts)          # within a class, by where the inputs start
        push!(members[class_of[(s.N[f], s.n[f])]], f)
    end
    # 32-bit indices when every index fits: into the arrays, and into the arrays FFTL transforms
    bound = max(M * (max(maximum(in_starts; init = 0), maximum(out_starts; init = 0)) + maximum(s.N; init = 0)),
                maximum((M * N * _padded(length(m)) for ((N, _), m) in zip(sizes, members)); init = 0))
    I = bound < typemax(Int32) ? Int32 : Int64

    strided = _strided(M)
    fftl_classes = map(sizes, members) do (N, n), own
        live = length(own)
        S = _padded(live)
        # (the padding reads the first segment and writes nothing)
        ins = I[in_starts[own] .- 1; fill(in_starts[own[1]] - 1, S - live)]
        outs = I[out_starts[own] .- 1; zeros(I, S - live)]
        fft = FFTL.plan_ka_r2r(backend, T, strided ? (M, N, S) : (N, M * S), (_fftl_kind(K),);
                               region = strided ? (2:2) : (1:1))
        FFTLClass(N, n, S, live, _to_device(backend, ins), _to_device(backend, outs), T.(_scales(K, N)), fft)
    end
    exec = Execution(fftl_classes, FastDCTs._class_streams(backend, length(fftl_classes)))
    output_order = sortperm(out_starts)
    return GPUBatchedDCTPlan{K, T, M, typeof(backend), typeof(exec)}(
        s, output_order, _extents(K, Val(M), s, output_order), ordering, backend, exec)
end

# FFTL compiles its CUDA kernels for the plan's CuArrays; for other array types (as
# _SegmentArray) from the branch array-hooks of github.com/dbstein/FFTL.jl on.
function _check_fftl(backend)
    nameof(typeof(backend)) === :CUDABackend || return nothing
    isdefined(Base.get_extension(FFTL, :FFTLKernelAbstractionsExt), :other_kernel) ||
        throw(ArgumentError("batched transforms on CUDA GPUs need FFTL's kernels for other array types: " *
                            "FFTL from the branch array-hooks of https://github.com/dbstein/FFTL.jl"))
    return nothing
end

function _to_device(backend, A::Array)
    D = KA.allocate(backend, eltype(A), size(A))
    copyto!(D, A)
    return D
end

################################################################################
# Applying a plan

function LinearAlgebra.mul!(Y::AbstractVector, p::GPUBatchedDCTPlan{K, T, M}, X::AbstractVector) where {K, T, M}
    rx = _elements_per_value(eltype(X), T, Val(M))
    ry = _elements_per_value(eltype(Y), T, Val(M))
    _check_device_array(p, "source", X)
    _check_device_array(p, "destination", Y)
    Base.mightalias(X, Y) && throw(ArgumentError("the source and destination of a batched transform must not share memory"))
    _check_input_ranges(p, length(X), rx)
    _check_output_ranges(p, length(Y), ry)
    e = p.exec
    flip = K <: ChebyshevKind && p.ordering === :increasing
    y, x = reinterpret(T, Y), reinterpret(T, X)
    fftl(i) = (c = e.fftl[i]; _fftl!(y, x, c, K, Val(M), Val(c.N), Val(_strided(M)), flip, M ÷ rx, M ÷ ry))
    FastDCTs._run_classes(fftl, e.streams, length(e.fftl))
    return Y
end

function _check_device_array(p::GPUBatchedDCTPlan, what::String, A::AbstractVector)
    A isa AbstractGPUVector ||
        throw(ArgumentError("the $what of a batched transform on a GPU must be a GPU vector (or a contiguous view of one), got a $(typeof(A))"))
    typeof(KA.get_backend(A)) === typeof(p.backend) ||
        throw(ArgumentError("the $what is on $(KA.get_backend(A)), the plan on $(p.backend)"))
    return nothing
end

################################################################################
# FFTL: the classes' arrays

# The array FFTL transforms for a class (S segments, padding included, of N values of M floats):
# - plain layout: N × (M·S), the DCTs along dimension 1. Line l = s·M + m (0-based) is float m
#   of the values of segment s, its element j at index l·N + j.
# - strided layout: M × N × S, the DCTs along dimension 2. Float m of value j of segment s is at
#   index m + M·j + M·N·s, M·j + m past the segment's start, where the segment keeps it.
# FFTL reads a line of the plain layout element by element, so that neighbouring threads read
# floats M apart. In the strided layout they read neighbouring floats, but FFTL's workgroups
# take one segment each (their lines divide M). The strided layout's time over the plain one's
# for 10⁵ segments, N from 32 to 256 or from 48 to 224, on an RTX A6000: Float32 1.4 (M = 2),
# 1.05–1.2 (M = 3), 0.9–1.0 (M = 4), 0.4 (M = 15); Float64 1.8–3.4 (M = 2 to 4) and 0.9–1.0
# (M = 15), where the A6000's Float64 arithmetic is the limit. On an H100, with FFTL's item
# hooks (FFTL.itembase, below), for 24000 segments of N = 96, forward and inverse: Float32 1.3
# and 1.8 (M = 3), 0.36 and 0.37 (M = 15); Float64 0.9 and 1.4 (M = 3), 0.3 and 0.5 (M = 15).
_strided(M) = M >= 4

# A class's segment count, padded: FFTL compiles its kernels for each array size, and takes the
# lines of a workgroup as a divisor of the number of lines (a small one if that number has a
# large prime factor). The next multiple of the largest power of two ≤ S/8: at most 1/8 more.
_padded(S) = S < 16 ? S : (q = prevpow(2, S ÷ 8); cld(S, q) * q)

# A class's array for FFTL, over the source (W = :read) or the destination (W = :write), in the
# strided layout (ST) or the plain one. Reading, elements j ≥ n are zero; writing, only the
# elements j < n of the live segments go out (segments from `live` on are the padding, whose
# starts are the first segment's in the source). With SC, the elements are multiplied by the
# scale of coefficient j (sc0 for j = 0, else sc1, negated for odd j with flip).
struct _SegmentArray{W, T, N, M, ST, SC, J, D, I, R} <: AbstractArray{T, R}
    data::D             # the source or destination, as floats
    starts::I           # per segment: where it starts, in elements of the source or destination (0-based)
    E::J                # floats per element
    S::J                # segments, padding included
    live::J
    n::J
    sc0::T
    sc1::T
    flip::Bool
end

_SegmentArray{W, T, N, M, ST, SC}(data::D, starts::I, E::J, S::J, live::J, n::J, sc0, sc1,
                                  flip::Bool) where {W, T, N, M, ST, SC, J, D, I} =
    _SegmentArray{W, T, N, M, ST, SC, J, D, I, ST ? 3 : 2}(data, starts, E, S, live, n, T(sc0), T(sc1), flip)

Base.size(A::_SegmentArray{W, T, N, M, false}) where {W, T, N, M} = (N, M * Int(A.S))
Base.size(A::_SegmentArray{W, T, N, M, true}) where {W, T, N, M} = (M, N, Int(A.S))
Base.IndexStyle(::Type{<:_SegmentArray}) = IndexLinear()

_rewrap(A::_SegmentArray{W, T, N, M, ST, SC}, data, starts) where {W, T, N, M, ST, SC} =
    _SegmentArray{W, T, N, M, ST, SC}(data, starts, A.E, A.S, A.live, A.n, A.sc0, A.sc1, A.flip)
Adapt.adapt_structure(to, A::_SegmentArray) = _rewrap(A, Adapt.adapt(to, A.data), Adapt.adapt(to, A.starts))
# (FFTL's CUDA kernels read their source through Base.Experimental.Const)
Base.Experimental.Const(A::_SegmentArray{:read}) =
    _rewrap(A, Base.Experimental.Const(A.data), Base.Experimental.Const(A.starts))

# The segment s, value j and the float's place r in the segment (0-based) of linear index i
@inline function _locate(A::_SegmentArray{W, T, N, M, false}, i) where {W, T, N, M}
    U = unsigned(typeof(A.S))
    i0 = (i - one(i)) % U
    l = i0 ÷ U(N)
    j = i0 - l * U(N)
    s = l ÷ U(M)
    return s, j, U(M) * j + (l - s * U(M))
end
@inline function _locate(A::_SegmentArray{W, T, N, M, true}, i) where {W, T, N, M}
    U = unsigned(typeof(A.S))
    i0 = (i - one(i)) % U
    s = i0 ÷ U(M * N)
    r = i0 - s * U(M * N)
    return s, r ÷ U(M), r
end

# where that float is in the source or destination (1-based)
@inline _float_index(A::_SegmentArray, s, r) =
    (@inbounds A.starts[s + one(s)]) * A.E + r % typeof(A.E) + one(A.E)

# The scale of coefficient k: sc0 for k = 0, sc1 for the others, negated for odd k if flip.
@inline _coefficient_scale(sc0, sc1, k, flip::Bool) = k == 0 ? sc0 : ifelse(flip & isodd(k), -sc1, sc1)

@inline _scaled(A::_SegmentArray{W, T, N, M, ST, true}, v, j) where {W, T, N, M, ST} =
    v * _coefficient_scale(A.sc0, A.sc1, j, A.flip)
@inline _scaled(A::_SegmentArray{W, T, N, M, ST, false}, v, j) where {W, T, N, M, ST} = v

@inline function Base.getindex(A::_SegmentArray{:read, T}, i::Integer) where T
    s, j, r = _locate(A, i)
    j < A.n % typeof(j) || return zero(T)
    return _scaled(A, @inbounds(A.data[_float_index(A, s, r)]), j)
end
Base.getindex(::_SegmentArray{:write}, ::Integer) =
    throw(ArgumentError("the destination FFTL writes for a batched transform can't be read"))

@inline function Base.setindex!(A::_SegmentArray{:write}, v, i::Integer)
    s, j, r = _locate(A, i)
    if (j < A.n % typeof(j)) & (s < A.live % typeof(s))
        @inbounds A.data[_float_index(A, s, r)] = _scaled(A, v, j)
    end
    return A
end

# FFTL's DCT kernels read and write a batch item from its base (FFTL.itembase, from commit
# 1e4f9cf of the branch array-hooks of github.com/dbstein/FFTL.jl on), so that a segment's start is looked up once per
# item and not for every element. An item is a segment (strided layout: its element r is float
# r mod M of value ⌊r/M⌋) or a line (plain layout: line s·M + m, its element r is float m of
# value r). The base is where the item's element 0 is in the source or destination, in floats
# (0-based); -1 for the padding segments in the destination. Linear indexing stays for FFTL's
# other kernels.
@static if isdefined(FFTL, :itembase)
    @inline function FFTL.itembase(A::_SegmentArray{W, T, N, M, ST}, o, len) where {W, T, N, M, ST}
        J = typeof(A.E)
        U = unsigned(J)
        q = o % U
        s = ST ? q : q ÷ U(M)
        m = ST ? zero(J) : (q - s * U(M)) % J
        W === :read || s < A.live % U || return -one(J)
        return (@inbounds A.starts[s + one(U)]) * A.E + m
    end

    # value j of the item's element r, and where the element is past the base
    @inline function _item_place(A::_SegmentArray{W, T, N, M, ST}, r) where {W, T, N, M, ST}
        J = typeof(A.E)
        U = unsigned(J)
        j = ST ? r % U ÷ U(M) : r % U
        return j, ST ? r % J : J(M) * (r % J)
    end

    @inline function FFTL.loaditem(A::_SegmentArray{:read, T}, b, r) where T
        j, k = _item_place(A, r)
        j < A.n % typeof(j) || return zero(T)
        return _scaled(A, @inbounds(A.data[b + k + one(k)]), j)
    end

    @inline function FFTL.storeitem!(A::_SegmentArray{:write}, b, r, v)
        j, k = _item_place(A, r)
        if (j < A.n % typeof(j)) & (b >= zero(b))
            @inbounds A.data[b + k + one(k)] = _scaled(A, v, j)
        end
        return nothing
    end
end

# Class c's DCT, FFTL reading the source x and writing the destination y (both as floats, Ex
# and Ey floats per element)
function _fftl!(y, x, c::FFTLClass{I, T}, ::Type{K}, ::Val{M}, ::Val{N}, ::Val{ST}, flip::Bool,
                Ex, Ey) where {I, T, K, M, N, ST}
    J = eltype(I)
    S, live = J(c.S), J(c.live)
    if K <: ForwardKind      # the values in; the first n coefficients out, scaled
        X = _SegmentArray{:read, T, N, M, ST, false}(x, c.in_starts, J(Ex), S, live, J(N), 1, 1, false)
        Y = _SegmentArray{:write, T, N, M, ST, true}(y, c.out_starts, J(Ey), S, live, J(c.n), c.scales..., flip)
    else                     # the n coefficients in, scaled; the values out
        X = _SegmentArray{:read, T, N, M, ST, true}(x, c.in_starts, J(Ex), S, live, J(c.n), c.scales..., flip)
        Y = _SegmentArray{:write, T, N, M, ST, false}(y, c.out_starts, J(Ey), S, live, J(N), 1, 1, false)
    end
    mul!(Y, c.fft, X)
    return nothing
end

end
