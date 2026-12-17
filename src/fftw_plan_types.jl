################################################################################
# Concrete FFTW plan types.
# Copied from JellySim.jl src/math/fft_fourier.jl, where they also serve the
# RFFT plans. The plan getters use these for type assertions so that return
# types are concrete, avoiding dynamic dispatch (and isbits argument boxing)
# in callers that operate on UnsafeArray or SubArray inputs.

const _FFTWForwardPlanType = typeof(plan_fft!(zeros(ComplexF64, 1, 1), 2;
    flags=FFTW.ESTIMATE | FFTW.UNALIGNED, num_threads=1))
const _FFTWBackwardPlanType = typeof(plan_ifft!(zeros(ComplexF64, 1, 1), 2;
    flags=FFTW.ESTIMATE | FFTW.UNALIGNED, num_threads=1))
const _FFTWForwardPlanType32 = typeof(plan_fft!(zeros(ComplexF32, 1, 1), 2;
    flags=FFTW.ESTIMATE | FFTW.UNALIGNED, num_threads=1))
const _FFTWBackwardPlanType32 = typeof(plan_ifft!(zeros(ComplexF32, 1, 1), 2;
    flags=FFTW.ESTIMATE | FFTW.UNALIGNED, num_threads=1))
# the plan types of the transforms of base precision T
_fftw_forward_plan_type(::Type{Float64}) = _FFTWForwardPlanType
_fftw_forward_plan_type(::Type{Float32}) = _FFTWForwardPlanType32
_fftw_backward_plan_type(::Type{Float64}) = _FFTWBackwardPlanType
_fftw_backward_plan_type(::Type{Float32}) = _FFTWBackwardPlanType32
