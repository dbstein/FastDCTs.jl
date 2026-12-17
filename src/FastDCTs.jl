"""
    FastDCTs

Non-allocating, thread-safe, ForwardDiff-differentiable FFT-based discrete cosine
transforms (Type-II / Type-III) and Chebyshev values <-> coefficients transforms,
including rectangular (truncating / zero-padding) variants.

Extracted from JellySim.jl (src/math/fft_chebyshev.jl,
src/math/fft_chebyshev_rectangular.jl, src/math/lazy_cache.jl).
"""
module FastDCTs

using LinearAlgebra
using StaticArrays
using ForwardDiff
using Bumper
using FFTW
using JLD2
using UnsafeArrays: UnsafeArray

include("lazy_cache.jl")
include("fftw_plan_types.jl")
include("fft_chebyshev.jl")
include("fft_chebyshev_rectangular.jl")
include("chebyshev_points.jl")

export PlannedDCT, getPlannedDCT, PlannedIDCT, getPlannedIDCT
export PlannedRectangularDCT, getPlannedRectangularDCT, PlannedRectangularIDCT, getPlannedRectangularIDCT
export chebyshev_points

end # module FastDCTs
