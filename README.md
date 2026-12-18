# FastDCTs.jl

Fast discrete cosine transforms and Chebyshev transforms, built on FFTW, for vectors whose
elements are floats or bits types made of floats: `SVector`s, ForwardDiff `Dual`s (so the
transforms are differentiable), complex numbers, your own structs. Planned once, then applied
without allocating, from any number of threads.

- `plan_chebyshev_transform`: values at the `N` first-kind Chebyshev points
  `cos((2j-1)π/2N)` → the first `n ≤ N` Chebyshev coefficients
- `plan_ichebyshev_transform`: `n` coefficients (the rest taken as zero) → values at the
  `N` points
- `plan_dct2`, `plan_dct3`: the orthonormal DCT-II and DCT-III (as `FFTW.dct`, `FFTW.idct`)
- `chebyshev_points`: the points, in either order (`ordering = :increasing`, the default,
  or `:decreasing`, the usual one)

```julia
using FastDCTs, LinearAlgebra
x = chebyshev_points(16)                     # increasing
f = exp.(x)
p = plan_chebyshev_transform(f)              # or plan_chebyshev_transform(Float64, 16)
c = p * f                                    # f ≈ Σ c[k+1] Tₖ(x)
mul!(c, p, f)                                # without allocating
p \ c ≈ f                                    # inv(p) is the inverse plan

q = plan_chebyshev_transform(Float64, 16; n = 10, ordering = :decreasing)
q * reverse(f) ≈ c[1:10]                     # true
```

Plans are `AbstractFFTs.Plan`s. A plan depends only on the float type and the number of
floats in an element, so one plan serves `SVector{5, Float64}` and `ForwardDiff.Dual`s of
any tag with 4 partials. Making a plan is cheap once an FFTW plan with the same float type,
element width, `N`, `flags` and `num_threads` exists (they are cached), but keep plans rather
than making them in hot loops.

Loading JLD2 enables saving plans (for example inside a saved simulation state): a plan is
stored as its parameters and made again on loading.

## Provenance

Extracted from JellySim.jl (`src/math/fft_chebyshev.jl`, `src/math/fft_chebyshev_rectangular.jl`,
`src/math/lazy_cache.jl` and their tests), then redesigned: see `docs/design/api-redesign.md`.
