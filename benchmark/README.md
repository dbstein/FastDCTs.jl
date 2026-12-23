# Benchmarks

Median times of FastDCTs.jl's transforms, values → coefficients (`n = N`), with the default
plans (so `FFTW.MEASURE` on the CPU).

- **CPU:** a workstation with two Intel Xeon Gold 6244 (16 cores in all), Julia 1.12.6.
- **GPUs:** an NVIDIA RTX A6000 (in the same workstation), an H100 and an RTX PRO 6000
  Blackwell (in other machines), all running the same code.
- **Mac:** an Apple M3 Max (12 performance and 4 efficiency cores, 40-core GPU), Julia 1.12.7,
  on 12 threads. Its GPU runs through Metal, which has no `Float64`: only `Float32` runs there.
- GPU times include waiting for the result, but not the first call's compilation.

## Reproducing

From the package directory:

```
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark -t <cores> benchmark/run.jl        # add `gpu` for the GPU tables only
```

On a Mac, with Metal and one thread per performance core (`sysctl -n hw.perflevel0.physicalcpu`):

```
julia --project=benchmark/metal -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark/metal -t <performance cores> benchmark/run.jl
```

`run.jl` prints the tables below as Markdown. The benchmark environments take FFTL from the
branch `array-hooks` of [github.com/dbstein/FFTL.jl](https://github.com/dbstein/FFTL.jl), which
has the changes the batches need on NVIDIA GPUs, until they are in an FFTL release.

## One vector, one thread

FFTW's own DCT-II (`REDFT10`, also planned with `FFTW.MEASURE`) of the same `Float64` vector is
shown for comparison: it is the bare transform, without the scaling to Chebyshev coefficients.
A value of m floats is m transforms (a `Dual{4}` is 5 floats: the value and 4 partials); the
time per transform is in parentheses.

| N | FFTW's DCT-II, `Float64` | `Float64` | `SVector{3, Float64}`, 3 transforms | `SVector{3, Dual{4, Float64}}`, 15 transforms |
|---:|---:|---:|---:|---:|
| 16 | 137 ns | 73.2 ns | 129 ns (43.0 ns/transform) | 414 ns (27.6 ns/transform) |
| 32 | 192 ns | 113 ns | 237 ns (79.1 ns/transform) | 948 ns (63.2 ns/transform) |
| 64 | 283 ns | 180 ns | 458 ns (153 ns/transform) | 1.92 µs (128 ns/transform) |
| 128 | 511 ns | 287 ns | 766 ns (255 ns/transform) | 3.88 µs (259 ns/transform) |
| 256 | 1.00 µs | 503 ns | 1.53 µs (511 ns/transform) | 7.38 µs (492 ns/transform) |
| 1024 | 4.44 µs | 2.25 µs | 6.43 µs (2.14 µs/transform) | 30.0 µs (2.00 µs/transform) |

- The Chebyshev transform of a `Float64` vector takes 50–65% of the time of FFTW's DCT-II.
- Per transform, values of several floats are as fast as `Float64` or faster at every N: the
  fixed cost of a call is shared by more transforms.

## Batches

The values of all segments ("fibers") in one `Vector{SVector{3, T}}`, and their coefficients
in one flat `Vector{T}`, segment after segment. CPU times are on 1 and on 16 cores; GPUs
transform the segments with FFTL, reading and writing them in place.

N from 32, 64, 128 and 256 (120 on average):

| fibers | values | CPU, 1 thread | CPU, 16 threads | RTX A6000 | H100 | RTX PRO 6000 Blackwell | Apple M3 Max |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 10³ | `SVector{3, Float64}` | 865 µs | 178 µs | 58.9 µs | 33.5 µs | 41.7 µs | — |
| 10⁴ | | 12.9 ms | 2.02 ms | 324 µs | 95.5 µs | 120 µs | — |
| 10⁵ | | 144 ms | 27.9 ms | 3.02 ms | 692 µs | 1.24 ms | — |
| 10³ | `SVector{3, Float32}` | 724 µs | 139 µs | 29.4 µs | 30.3 µs | 32.6 µs | 274 µs |
| 10⁴ | | 9.68 ms | 960 µs | 76.0 µs | 47.7 µs | 41.9 µs | 337 µs |
| 10⁵ | | 119 ms | 16.3 ms | 609 µs | 329 µs | 429 µs | 1.41 ms |
| 10³ | `SVector{3, Dual{4, Float64}}` | 5.24 ms | 586 µs | 197 µs | 36.5 µs | 75.9 µs | — |
| 10⁴ | | 59.0 ms | 15.6 ms | 1.57 ms | 220 µs | 729 µs | — |
| 10⁵ | | 604 ms | 167 ms | 13.4 ms | 1.87 ms | 5.02 ms | — |

N from 48, 96, 160 and 224 (132 on average):

| fibers | values | CPU, 1 thread | CPU, 16 threads | RTX A6000 | H100 | RTX PRO 6000 Blackwell | Apple M3 Max |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 10³ | `SVector{3, Float64}` | 936 µs | 179 µs | 67.0 µs | 33.6 µs | 46.5 µs | — |
| 10⁴ | | 14.9 ms | 2.30 ms | 444 µs | 92.7 µs | 306 µs | — |
| 10⁵ | | 166 ms | 35.2 ms | 4.18 ms | 716 µs | 1.61 ms | — |
| 10³ | `SVector{3, Float32}` | 810 µs | 149 µs | 30.5 µs | 31.4 µs | 32.7 µs | 290 µs |
| 10⁴ | | 10.1 ms | 1.13 ms | 72.6 µs | 46.2 µs | 42.0 µs | 384 µs |
| 10⁵ | | 137 ms | 18.3 ms | 614 µs | 354 µs | 309 µs | 1.67 ms |
| 10³ | `SVector{3, Dual{4, Float64}}` | 5.68 ms | 634 µs | 237 µs | 40.8 µs | 94.9 µs | — |
| 10⁴ | | 65.5 ms | 17.2 ms | 2.08 ms | 238 µs | 905 µs | — |
| 10⁵ | | 667 ms | 193 ms | 18.1 ms | 2.01 ms | 6.68 ms | — |

- On 16 cores (two sockets) the CPU is 3.5–10× faster than on one.
- For powers of two, the RTX A6000 is 3.0–27× faster than the 16 cores, and the H100 4.6–89×.
  For the other sizes, 2.7–30× and 4.7–96×.
- In `Float32` the RTX PRO 6000 is about as fast as the H100 at 10³ fibers, and 1.1× faster at
  10⁴ fibers, where its 128 MB L2 cache holds the whole batch. At 10⁵ fibers the H100 is 1.3×
  faster for powers of two, and the RTX PRO 6000 1.15× faster for the other sizes. The H100
  has more memory bandwidth: a plain copy moves 1.78 TB/s on it, 1.23 TB/s on the RTX PRO 6000.
- In `Float64` and with Duals the RTX PRO 6000 is 1.2–3.8× slower than the H100, consistent
  with its low FP64 throughput.
- On the Apple M3 Max, in `Float32`, the GPU is 2.6–2.9× faster than its 12 performance cores
  at 10⁵ fibers (1.41 and 1.67 ms, against 3.73 and 4.87 ms) and 1.2–1.3× at 10⁴. At 10³ fibers
  the cores are 3.2–4.9× faster: waiting for a result on Metal takes about 150 µs, however small
  the call. At 10⁵ fibers the M3 Max is 2.3–2.7× slower than the RTX A6000, and 3.3–5.4× slower
  than the H100 and the RTX PRO 6000; a plain copy moves 327 GB/s on it.

## The cost of reading segments in place

FFTL reading and writing the segments in place, against FFTL's DCTs of plain arrays of the same
sizes (as if the values were already laid out for FFTL), for 10⁵ fibers:

| values | N | GPU | in place | FFTL's DCTs alone |
|:---|:---|:---|---:|---:|
| `SVector{3, Float64}` | 32–256 | RTX A6000 | 3.02 ms | 2.68 ms |
| | | H100 | 693 µs | 419 µs |
| | | RTX PRO 6000 | 1.19 ms | 1.07 ms |
| | 48–224 | RTX A6000 | 4.17 ms | 3.77 ms |
| | | H100 | 717 µs | 457 µs |
| | | RTX PRO 6000 | 1.60 ms | 1.46 ms |
| `SVector{3, Float32}` | 32–256 | RTX A6000 | 610 µs | 490 µs |
| | | H100 | 329 µs | 208 µs |
| | | RTX PRO 6000 | 429 µs | 428 µs |
| | | M3 Max | 1.37 ms | 1.08 ms |
| | 48–224 | RTX A6000 | 614 µs | 536 µs |
| | | H100 | 355 µs | 238 µs |
| | | RTX PRO 6000 | 417 µs | 430 µs |
| | | M3 Max | 1.69 ms | 1.23 ms |
| `SVector{3, Dual{4, Float64}}` | 32–256 | RTX A6000 | 13.9 ms | 12.3 ms |
| | | H100 | 1.87 ms | 1.74 ms |
| | | RTX PRO 6000 | 5.00 ms | 4.53 ms |
| | 48–224 | RTX A6000 | 18.5 ms | 16.3 ms |
| | | H100 | 2.01 ms | 1.93 ms |
| | | RTX PRO 6000 | 6.68 ms | 6.05 ms |

Reading and writing in place costs 1.0–1.2× the time of the plain DCTs on the RTX A6000 and the
RTX PRO 6000. On the H100 it costs 1.0–1.1× with Duals, and 1.5–1.7× with 3 floats per value,
where FFTL's neighbouring threads read floats 3 apart. On the M3 Max it costs 1.3–1.4×.

## The one-pass kernel

FFTL (the default) against the one-pass kernel (`onepass = true`), N from 32, 64, 128 and 256:
the time of each, and how many times faster the one-pass kernel is.

| fibers | values | RTX A6000 | H100 | RTX PRO 6000 Blackwell | Apple M3 Max |
|---:|:---|---:|---:|---:|---:|
| 10² | `SVector{3, Float64}` | 35.1 → 17.0 µs (2.1×) | 31.7 → 14.3 µs (2.2×) | 37.5 → 20.0 µs (1.9×) | — |
| 10³ | | 54.6 → 50.2 µs (1.1×) | 33.4 → 18.6 µs (1.8×) | 42.2 → 28.8 µs (1.5×) | — |
| 10⁴ | | 310 → 353 µs (0.9×) | 98.5 → 68.2 µs (1.4×) | 119 → 150 µs (0.8×) | — |
| 10⁵ | | 2.98 → 3.35 ms (0.9×) | 691 → 568 µs (1.2×) | 1.24 → 1.32 ms (0.9×) | — |
| 10² | `SVector{3, Float32}` | 26.3 → 12.0 µs (2.2×) | 29.6 → 15.7 µs (1.9×) | 31.2 → 16.3 µs (1.9×) | 299 → 158 µs (1.9×) |
| 10³ | | 28.3 → 15.4 µs (1.8×) | 30.1 → 17.8 µs (1.7×) | 32.6 → 17.0 µs (1.9×) | 268 → 174 µs (1.5×) |
| 10⁴ | | 76.3 → 64.6 µs (1.2×) | 47.4 → 46.7 µs (1.0×) | 41.7 → 29.8 µs (1.4×) | 330 → 301 µs (1.1×) |
| 10⁵ | | 593 → 577 µs (1.0×) | 331 → 358 µs (0.9×) | 391 → 357 µs (1.1×) | 1.36 → 1.27 ms (1.1×) |
| 10² | `SVector{3, Dual{4, Float64}}` | 48.5 → 45.5 µs (1.1×) | 33.3 → 21.1 µs (1.6×) | 48.6 → 41.9 µs (1.2×) | — |
| 10³ | | 185 → 215 µs (0.9×) | 36.3 → 40.2 µs (0.9×) | 75.9 → 86.2 µs (0.9×) | — |
| 10⁴ | | 1.58 → 1.81 ms (0.9×) | 218 → 258 µs (0.8×) | 701 → 771 µs (0.9×) | — |
| 10⁵ | | 13.5 → 15.4 ms (0.9×) | 1.89 → 2.44 ms (0.8×) | 5.00 → 5.68 ms (0.9×) | — |

- For 10² fibers the one-pass kernel is faster on all three NVIDIA GPUs: 1.9–2.2× with 3
  floats per value, 1.1–1.6× with Duals.
- For 10³ fibers it is 1.7–1.9× faster in `Float32` and 1.1–1.8× in `Float64`, but FFTL is
  1.1–1.2× faster with Duals.
- From 10⁴ fibers FFTL is about as fast or faster (up to 1.3×). The exceptions are `Float64` on
  the H100 (one pass 1.2–1.4× faster) and `Float32` at 10⁴ fibers on the RTX A6000 and the RTX
  PRO 6000 (1.2× and 1.4×).
- On the Apple M3 Max, FFTL's launches for the sizes run one after another, and the times of
  small batches vary from run to run. Over several runs, with `SVector{3, Float32}` values,
  FFTL took 1.9–3.3× the one-pass kernel's time for 10² fibers, 1.4–2.9× for 10³, 0.7–1.5× for
  10⁴ and 1.04–1.12× for 10⁵. With `SVector{3, Dual{4, Float32}}` (not in the table), it took
  1.6–2.1× for 10² fibers, and about the same (0.9–1.2×) from 10⁴ on.
