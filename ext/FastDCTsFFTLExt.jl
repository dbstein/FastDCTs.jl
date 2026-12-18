# Batched transforms on GPUs (GPUBatchedDCTPlan), with FFTL's real DCTs and KernelAbstractions
# kernels.
#
# Segments with the same (N, n) form a class. Each class has an (M·S) × N matrix in a scratch
# buffer (S segments of that class, M floats per value): row (s-1)·M + m holds float m of the
# values (or coefficients) of the class's s-th segment, which puts the segments next to each
# other along the rows, the layout in which FFTL's DCTs along dimension 2 are fastest. A call:
# 1. gather: one kernel copies every segment from the source into its class's matrix (inverse
#    kinds: the coefficients scaled, the missing ones as zero);
# 2. one FFTL DCT per class, into a second scratch buffer of the same layout (forward kinds:
#    REDFT10, a DCT-II; inverse kinds: REDFT01, a DCT-III);
# 3. scatter: one kernel copies the results into the destination (forward kinds: the first n
#    modes, scaled).
# The ordering's signs ((-1)^k for coefficient k with :increasing points) go into the scaling.
module FastDCTsFFTLExt

using FastDCTs: FastDCTs, Segments, GPUBatchedDCTPlan, ValuesToCoefficients, CoefficientsToValues,
    DCT2, DCT3, ForwardKind, InverseKind, ChebyshevKind, _elements_per_value, _check_input_ranges,
    _check_output_ranges
import FFTL
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index, @Const
using GPUArraysCore: AbstractGPUArray, AbstractGPUVector
using LinearAlgebra: LinearAlgebra, mul!

FastDCTs._backend(X::AbstractGPUArray) = KA.get_backend(X)

# Rows of the class table (one column per class). Item counts are of floats; ends are
# cumulative over the classes, so class c has items end[c-1]:end[c]-1 (0-based).
const GATHER_END = 1    # gather items: M·S·N
const SCATTER_END = 2   # scatter items: M·S·n (forward kinds) or M·S·N (inverse kinds)
const BASE = 3          # where the class's matrix starts in the scratch buffers (0-based)
const FIRST = 4         # the class's first segment in the segment table (0-based)
const SIZE_N = 5        # N
const SIZE_n = 6        # n
const COUNT = 7         # S, its number of segments

struct Execution{I, R, A, X, P}
    classes::I            # device, 7 × classes: the rows above
    members::I            # device, 2 × segments, by class: where their inputs and outputs start
                          # (0-based elements of the source and destination)
    scales::R             # device, 2 × classes: the scale of coefficient 0, and of the others
    gather_items::Int
    scatter_items::Int
    input::A              # device scratch: the gathered inputs of all classes
    output::A             # device scratch: their DCTs
    inputs::Vector{X}     # per class: its (M·S) × N matrix in `input`
    outputs::Vector{X}    # and in `output`
    ffts::Vector{P}       # per class: FFTL's DCT along dimension 2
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
    forward = K <: ForwardKind
    in_starts = forward ? s.value_starts : s.coefficient_starts
    out_starts = forward ? s.coefficient_starts : s.value_starts
    sizes = sort!(unique!(collect(zip(s.N, s.n))))
    class_of = Dict(size => c for (c, size) in enumerate(sizes))
    members = [Int[] for _ in sizes]
    for f in sortperm(in_starts)          # within a class, by where the inputs start
        push!(members[class_of[(s.N[f], s.n[f])]], f)
    end

    classes = zeros(Int, 7, length(sizes))
    table = zeros(Int, 2, length(s))
    scales = zeros(T, 2, length(sizes))
    gather_end = scatter_end = base = first = 0
    for (c, (N, n)) in enumerate(sizes)
        S = length(members[c])
        gather_end += M * S * N
        scatter_end += M * S * (forward ? n : N)
        classes[:, c] .= (gather_end, scatter_end, base, first, N, n, S)
        for (i, f) in enumerate(members[c])
            table[:, first + i] .= (in_starts[f] - 1, out_starts[f] - 1)
        end
        scales[:, c] .= _scales(K, N)
        base += M * S * N
        first += S
    end
    # 32-bit indices when every index into the arrays fits (faster on GPUs)
    bound = max(base, M * (maximum(table; init = 0) + maximum(s.N; init = 0)))
    I = bound < typemax(Int32) ? Int32 : Int64

    input = KA.zeros(backend, T, base)
    output = KA.zeros(backend, T, base)
    matrix(buffer, c) = (S = classes[COUNT, c]; N = classes[SIZE_N, c]; b = classes[BASE, c];
                         reshape(view(buffer, b+1:b+M*S*N), M * S, N))
    inputs = [matrix(input, c) for c in eachindex(sizes)]
    outputs = [matrix(output, c) for c in eachindex(sizes)]
    ffts = [FFTL.plan_ka_r2r(backend, T, size(inputs[c]), (_fftl_kind(K),); region = 2:2)
            for c in eachindex(sizes)]
    exec = Execution(_to_device(backend, I.(classes)), _to_device(backend, I.(table)),
                     _to_device(backend, scales), gather_end, scatter_end, input, output,
                     inputs, outputs, ffts)
    return GPUBatchedDCTPlan{K, T, M, typeof(backend), typeof(exec)}(
        s, sortperm(out_starts), ordering, backend, exec)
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
    e.gather_items == 0 && return Y
    I = eltype(e.classes)
    flip = K <: ChebyshevKind && p.ordering === :increasing
    _gather!(p.backend, 256)(e.input, reinterpret(T, X), e.classes, e.members, e.scales,
                             Val(M), Val(K <: InverseKind), flip, I(M ÷ rx); ndrange = e.gather_items)
    for c in eachindex(e.ffts)
        mul!(e.outputs[c], e.ffts[c], e.inputs[c])
    end
    _scatter!(p.backend, 256)(reinterpret(T, Y), e.output, e.classes, e.members, e.scales,
                              Val(M), Val(K <: ForwardKind), flip, I(M ÷ ry); ndrange = e.scatter_items)
    return Y
end

function _check_device_array(p::GPUBatchedDCTPlan, what::String, A::AbstractVector)
    A isa AbstractGPUVector ||
        throw(ArgumentError("the $what of a batched transform on a GPU must be a GPU vector (or a contiguous view of one), got a $(typeof(A))"))
    typeof(KA.get_backend(A)) === typeof(p.backend) ||
        throw(ArgumentError("the $what is on $(KA.get_backend(A)), the plan on $(p.backend)"))
    return nothing
end

# The class of item g (0-based), by the row `which` of item ends, and g's index in its class.
@inline function _class_of(classes, which::Int, g)
    c = 1
    @inbounds while classes[which, c] <= g
        c += 1
    end
    @inbounds start = c == 1 ? zero(g) : classes[which, c - 1]
    return c, g - start
end

@inline _scale(scales, c, k, flip::Bool) =
    @inbounds (k == 0 ? scales[1, c] : scales[2, c]) * ifelse(flip & isodd(k), -1, 1)

# Item i of class c: float m of value (or coefficient) j of the class's s-th segment, in this
# order (m fastest), so that neighbouring items read neighbouring floats of the source.
@kernel function _gather!(buffer, @Const(x), @Const(classes), @Const(members), @Const(scales),
                          ::Val{M}, ::Val{inverse}, flip::Bool, E) where {M, inverse}
    I = eltype(classes)
    g = (@index(Global, Linear) - 1) % I
    c, i = _class_of(classes, GATHER_END, g)
    @inbounds begin
        N, n, S = classes[SIZE_N, c], classes[SIZE_n, c], classes[COUNT, c]
        Mi = I(M)
        m = i % Mi
        t = i ÷ Mi
        j = t % N
        s = t ÷ N
        member = classes[FIRST, c] + s + one(I)
        to = classes[BASE, c] + s * Mi + m + j * (Mi * S) + one(I)
        if inverse
            v = zero(eltype(buffer))
            if j < n
                v = x[members[1, member] * E + j * Mi + m + one(I)] * _scale(scales, c, j, flip)
            end
            buffer[to] = v
        else
            buffer[to] = x[members[1, member] * E + j * Mi + m + one(I)]
        end
    end
end

# Item i of class c: float m of output k of the class's s-th segment (m fastest), so that
# neighbouring items write neighbouring floats of the destination.
@kernel function _scatter!(y, @Const(buffer), @Const(classes), @Const(members), @Const(scales),
                           ::Val{M}, ::Val{forward}, flip::Bool, E) where {M, forward}
    I = eltype(classes)
    g = (@index(Global, Linear) - 1) % I
    c, i = _class_of(classes, SCATTER_END, g)
    @inbounds begin
        N, n, S = classes[SIZE_N, c], classes[SIZE_n, c], classes[COUNT, c]
        L = forward ? n : N
        Mi = I(M)
        m = i % Mi
        t = i ÷ Mi
        k = t % L
        s = t ÷ L
        member = classes[FIRST, c] + s + one(I)
        v = buffer[classes[BASE, c] + s * Mi + m + k * (Mi * S) + one(I)]
        if forward
            v *= _scale(scales, c, k, flip)
        end
        y[members[2, member] * E + k * Mi + m + one(I)] = v
    end
end

end
