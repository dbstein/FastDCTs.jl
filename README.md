# FastDCTs.jl

Non-allocating, thread-safe, ForwardDiff-differentiable FFT-based discrete cosine
transforms, built on FFTW:

- `:typeII` / `:typeIII` — orthonormal DCT-II / DCT-III (match `FFTW.dct` / `FFTW.idct`)
- `:values2modes` / `:modes2values` — values at first-kind Chebyshev nodes (increasing
  order) ↔ Chebyshev coefficients
- rectangular variants that truncate (`N` values → `Nsmall` coefficients) or zero-pad
  (`Nsmall` coefficients → `N` values)

Element types can be real scalars, `SVector{M, <:Real}` (batched), or `ForwardDiff.Dual`.

```julia
using FastDCTs, LinearAlgebra
p = getPlannedDCT(Float64, Float64, :values2modes, 16)   # cached, lock-free lookup
x̂ = similar(x); mul!(x̂, p, x)
```

## Provenance

Extracted from JellySim.jl:

| here | JellySim.jl |
|---|---|
| `src/fft_chebyshev.jl` | `src/math/fft_chebyshev.jl` (verbatim) |
| `src/fft_chebyshev_rectangular.jl` | `src/math/fft_chebyshev_rectangular.jl` (verbatim) |
| `src/lazy_cache.jl` | `src/math/lazy_cache.jl` (verbatim) |
| `src/fftw_plan_types.jl` | plan-type constants from `src/math/fft_fourier.jl` |
| `test/*` | `test/math/test_fft_chebyshev*.jl`, `test/math/test_lazy_cache.jl` (adapted) |
