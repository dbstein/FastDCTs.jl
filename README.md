# FastDCTs.jl

Non-allocating, thread-safe, ForwardDiff-differentiable FFT-based discrete cosine
transforms, built on FFTW:

- `:typeII` / `:typeIII` — orthonormal DCT-II / DCT-III (match `FFTW.dct` / `FFTW.idct`)
- `:values2modes` / `:modes2values` — values at the first-kind Chebyshev points
  `cos((2j-1)π/2N)` ↔ Chebyshev coefficients, with the points in either order
  (`ordering = :increasing`, the default, or `:decreasing`)
- rectangular variants that truncate (`N` values → `Nsmall` coefficients) or zero-pad
  (`Nsmall` coefficients → `N` values)

Element types can be real scalars, `SVector{M, <:Real}` (batched), or `ForwardDiff.Dual`.
Inputs and outputs can be any `AbstractVector` (views, ranges, Bumper arrays).

```julia
using FastDCTs, LinearAlgebra
x = chebyshev_points(16)                                  # increasing; ordering=:decreasing also
f = exp.(x)
p = getPlannedDCT(Float64, Float64, :values2modes, 16)   # cached, lock-free lookup
c = similar(f); mul!(c, p, f)                             # f ≈ Σ c[k+1] T_k(x)

q = getPlannedDCT(Float64, Float64, :values2modes, 16; ordering=:decreasing)
q * reverse(f) ≈ c                                        # true
```

Every distinct set of arguments (including `ordering`, `flags`, `num_threads`) is a
distinct cached plan.

## Provenance

Extracted from JellySim.jl:

| here | JellySim.jl |
|---|---|
| `src/fft_chebyshev.jl` | `src/math/fft_chebyshev.jl` (verbatim) |
| `src/fft_chebyshev_rectangular.jl` | `src/math/fft_chebyshev_rectangular.jl` (verbatim) |
| `src/lazy_cache.jl` | `src/math/lazy_cache.jl` (verbatim) |
| `src/fftw_plan_types.jl` | plan-type constants from `src/math/fft_fourier.jl` |
| `test/*` | `test/math/test_fft_chebyshev*.jl`, `test/math/test_lazy_cache.jl` (adapted) |
