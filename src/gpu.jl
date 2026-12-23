################################################################################
# Batches on GPUs: the plan type. Making and applying these plans needs FFTL.jl and
# KernelAbstractions.jl, in ext/FastDCTsFFTLExt.jl.

"""
    GPUBatchedDCTPlan{K, T, M}

A batched plan (see [`BatchedDCTPlan`](@ref)) on a GPU. Made by the batch forms of the plan
functions from a GPU array, or with `backend` a KernelAbstractions GPU backend:

    plan_chebyshev_transform(X::AbstractGPUVector, s::Segments; ordering = :increasing, onepass = false)
    plan_chebyshev_transform(V::Type, s::Segments; ordering, backend = CUDABackend(), onepass)

and likewise `plan_ichebyshev_transform`, `plan_dct2` and `plan_dct3`. Needs FFTL.jl
(`using FFTL`) as well as the GPU's package (CUDA.jl, Metal.jl, AMDGPU.jl, oneAPI.jl).

Apply it with `mul!(Y, p, X)`, as a `BatchedDCTPlan`, where `X` and `Y` are GPU vectors on the
plan's backend (or contiguous views of them). Differences from the CPU:
- The call returns once the work is queued, on the task's stream, like other GPU operations.
  On CUDA GPUs the batch's sizes run on streams of the plan's own, side by side, after the work
  queued before the call on the task's stream and before the work queued after it.
- FFTL's plans for some sizes hold scratch memory on the device, so a plan must not run on
  two streams at once (from two tasks, for example). Make one plan per stream.
- The segments go through FFTL's real DCTs (one per size of the batch), which read the
  segments and write the results in place; on CUDA GPUs this needs FFTL from the branch
  `array-hooks` of github.com/dbstein/FFTL.jl until it is in a release. The results agree with
  the CPU's to rounding (not bitwise).
- With `onepass = true`, sizes N that are powers of two, from 4 up, go through one kernel of
  this package's own instead, all of them in one launch, in the GPU's local memory (if a
  segment's values fit in a little under 32 KiB); the other sizes still go through FFTL. This
  is faster for small batches in several sizes, where FFTL's launch per size dominates: on an
  Apple M3 Max, for up to 10³ segments of `SVector{3, Float32}` values, 1.8–3.2 times faster;
  on CUDA GPUs 1.1–2.2 times for 10² segments. For larger batches FFTL is about as fast or
  faster, except for some value types on some GPUs (see the README's benchmarks).
- `flags` and `ntasks` don't apply; `onepass` applies only on GPUs.

Properties: `segments`, `ordering`, `onepass`, `backend`.
"""
struct GPUBatchedDCTPlan{K, T, M, B, E} <: AbstractBatchedDCTPlan{K, T, M}
    segments::Segments
    output_order::Vector{Int}    # the segments by where their outputs start
    extents::Vector{_Extent}
    ordering::Symbol
    onepass::Bool                # powers of two through the one-pass kernel
    backend::B                   # a KernelAbstractions GPU backend
    exec::E                      # device tables and FFTL plans (ext/FastDCTsFFTLExt.jl)
end

# Where an array is: nothing for the CPU, else its KernelAbstractions backend (GPU arrays,
# ext/FastDCTsFFTLExt.jl).
_backend(::AbstractArray) = nothing

# made in ext/FastDCTsFFTLExt.jl for KernelAbstractions GPU backends
_gpu_batched_plan(backend, ::Type{K}, ::Type{T}, ::Val{M}, s::Segments, ordering::Symbol,
                  onepass::Bool) where {K, T, M} =
    throw(ArgumentError("no batched transforms for the backend $backend: GPU backends need FFTL.jl " *
                        "and KernelAbstractions.jl (`using FFTL`, with the GPU's package); " *
                        "for the CPU, leave `backend` out"))

# Running a GPU plan's work: the classes through FFTL (f(i) queues class i, of n) and the
# one-pass kernel (g(), which queues nothing without it). By default all on the task's stream,
# one after another; with CUDA (ext/FastDCTsCUDAExt.jl) each FFTL class on a stream of the
# plan's own, so that the small kernels of small batches run side by side. `_class_streams`
# makes the plan's streams for n FFTL classes, when there is more than one kernel to run (with
# the one-pass kernel, `more`).
_class_streams(backend, n::Int, more::Bool) = nothing
function _run_classes(f, g, ::Nothing, n::Int)
    g()
    for i in 1:n
        f(i)
    end
    return nothing
end

Base.inv(p::GPUBatchedDCTPlan{K, T, M}) where {K, T, M} =
    _gpu_batched_plan(p.backend, _inverse_kind(K), T, Val(M), p.segments, p.ordering, p.onepass)

function Base.show(io::IO, p::GPUBatchedDCTPlan)
    _show_batch(io, p)
    p.onepass && print(io, ", powers of two in one pass")
    print(io, ", on ", nameof(typeof(p.backend)))
end

################################################################################
# Serialization (see SerializedDCTPlan): the backend is stored as it is, so loading needs the
# GPU's package and FFTL.

struct SerializedGPUBatchedDCTPlan
    kind::Symbol
    T::DataType
    M::Int
    segments::Segments
    ordering::Symbol
    onepass::Bool
    backend::Any
end
SerializedGPUBatchedDCTPlan(p::GPUBatchedDCTPlan{K, T, M}) where {K, T, M} =
    SerializedGPUBatchedDCTPlan(nameof(K), T, M, p.segments, p.ordering, p.onepass, p.backend)

function GPUBatchedDCTPlan(s::SerializedGPUBatchedDCTPlan)
    K = get(_KINDS, s.kind, nothing)
    K === nothing && throw(ArgumentError("unknown transform kind $(repr(s.kind))"))
    return _gpu_batched_plan(s.backend, K, s.T, Val(s.M), s.segments, s.ordering, s.onepass)
end
