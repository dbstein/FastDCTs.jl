"""
    FastDCTs

Fast discrete cosine transforms and Chebyshev transforms (values at the first-kind Chebyshev
points ↔ Chebyshev coefficients), built on FFTW, of vectors whose elements are floats or bits
types made of floats (`SVector`s, ForwardDiff `Dual`s, complex numbers). Planned once, then
applied without allocating, from any number of threads. Batches transform many segments of
long vectors in one call, on CPU threads or, with FFTL.jl loaded, on GPUs.

- [`plan_chebyshev_transform`](@ref), [`plan_ichebyshev_transform`](@ref), [`chebyshev_points`](@ref)
- [`plan_dct2`](@ref), [`plan_dct3`](@ref)
- batches: [`Segments`](@ref), [`BatchedDCTPlan`](@ref), on GPUs [`GPUBatchedDCTPlan`](@ref)
"""
module FastDCTs

using LinearAlgebra
using AbstractFFTs
using Bumper
using FFTW
using UnsafeArrays: UnsafeArray

include("lazy_cache.jl")
include("plans.jl")
include("transforms.jl")
include("batches.jl")
include("gpu.jl")
include("chebyshev_points.jl")

export plan_chebyshev_transform, plan_ichebyshev_transform, plan_dct2, plan_dct3
export Segments
export chebyshev_points

end # module FastDCTs
