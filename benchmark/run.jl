# The README's benchmarks: single transforms on one CPU thread, and batches of fibers on the
# CPU (one thread and all of them) and, when CUDA or Metal works, on the GPU, where FFTL's DCTs
# reading and writing the segments in place are also compared with FFTL's DCTs of plain arrays,
# and with the one-pass kernel (onepass = true). From the package directory, with one thread
# per core:
#
#     julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'     # once
#     julia --project=benchmark -t <cores> benchmark/run.jl
#
# On a Mac, with Metal in place of CUDA and one thread per performance core
# (`sysctl -n hw.perflevel0.physicalcpu`). Metal has no Float64: only the Float32 batches run
# on its GPU.
#
#     julia --project=benchmark/metal -e 'using Pkg; Pkg.instantiate()'     # once
#     julia --project=benchmark/metal -t <performance cores> benchmark/run.jl
#
# `benchmark/run.jl gpu` times only the GPU (the same batches), for a GPU on another machine.
#
# Prints markdown tables of median times (Chairmarks). Plans are made with the default flags,
# FFTW.MEASURE, and so is FFTW's own DCT-II they are compared with.

using FastDCTs, LinearAlgebra, StaticArrays, ForwardDiff, FFTW, Chairmarks, Statistics, Printf, Random
import FFTL, TOML

# The GPU's package: CUDA, or Metal, whichever the active environment has.
if haskey(TOML.parsefile(Base.active_project())["deps"], "CUDA")
    using CUDA
else
    using Metal
end
@static if @isdefined CUDA
    const GPU_PACKAGE = "CUDA.jl"
    gpu_functional() = CUDA.functional()
    gpu_name() = CUDA.name(CUDA.device())
    const DeviceArray = CuArray
    const var"@gpu_sync" = CUDA.var"@sync"
    gpu_free() = CUDA.reclaim()
    gpu_supports(::Type) = true
    device_rand(::Type{F}, dims) where F = CUDA.rand(F, dims)
    device_zeros(::Type{F}, dims) where F = CUDA.zeros(F, dims)
    const COPY_FLOAT = Float64
else
    const GPU_PACKAGE = "Metal.jl"
    gpu_functional() = Metal.functional()
    gpu_name() = String(Metal.device().name)
    const DeviceArray = MtlArray
    const var"@gpu_sync" = Metal.var"@sync"
    gpu_free() = nothing                                    # (no pool: GC.gc() frees the arrays)
    gpu_supports(::Type{T}) where T = basefloat(T) !== Float64    # Metal has no Float64
    device_rand(::Type{F}, dims) where F = Metal.rand(F, dims)
    device_zeros(::Type{F}, dims) where F = Metal.zeros(F, dims)
    const COPY_FLOAT = Float32
end

const Dual4{T} = ForwardDiff.Dual{Nothing, T, 4}

randvalue(::Type{T}) where {T <: AbstractFloat} = rand(T)
randvalue(::Type{ForwardDiff.Dual{G, T, P}}) where {G, T, P} =
    ForwardDiff.Dual{G, T, P}(rand(T), ForwardDiff.Partials{P, T}(ntuple(_ -> rand(T), P)))
randvalue(::Type{SVector{K, T}}) where {K, T} = SVector{K, T}(ntuple(_ -> randvalue(T), K))
randvalues(::Type{V}, n) where V = [randvalue(V) for _ in 1:n]

seconds(b) = median(b).time

# a time with 3 significant digits, in ns, µs or ms
function timestr(t)
    value, unit = t < 1e-6 ? (1e9t, "ns") : t < 1e-3 ? (1e6t, "µs") : (1e3t, "ms")
    digits = value >= 100 ? 0 : value >= 10 ? 1 : 2
    return Printf.format(Printf.Format("%.$(digits)f"), value) * " " * unit
end

typename(::Type{SVector{3, T}}) where T = "SVector{3, $(typename(T))}"
typename(::Type{ForwardDiff.Dual{Nothing, T, P}}) where {T, P} = "Dual{$P, $T}"
typename(::Type{T}) where T = string(T)

basefloat(::Type{T}) where {T <: AbstractFloat} = T
basefloat(::Type{ForwardDiff.Dual{G, T, P}}) where {G, T, P} = T

# Values → coefficients for one vector, on one thread, against FFTW's own (unnormalized) DCT-II
# of the same Float64 vector. A value of m floats is m transforms: its time is also given per
# transform.
transforms(::Type{V}) where V = sizeof(V) ÷ sizeof(Float64)
header(::Type{V}) where V = transforms(V) == 1 ? typename(V) : "$(typename(V)), $(transforms(V)) transforms"
cell(t, ::Type{V}) where V =
    transforms(V) == 1 ? timestr(t) : "$(timestr(t)) ($(timestr(t / transforms(V)))/transform)"
function single_transforms(Ns = (16, 32, 64, 128, 256, 1024))
    types = (Float64, SVector{3, Float64}, SVector{3, Dual4{Float64}})
    println("| N | FFTW's DCT-II (`REDFT10`), Float64 | ", join(header.(types), " | "), " |")
    println("|---:|---:|", repeat("---:|", length(types)))
    for N in Ns
        x, y = rand(N), zeros(N)
        f = FFTW.plan_r2r(x, FFTW.REDFT10; flags = FFTW.MEASURE)      # planned as our default plans are
        cells = [timestr(seconds(@be mul!($y, $f, $x) seconds = 0.5))]
        for V in types
            p = plan_chebyshev_transform(V, N)
            v, c = randvalues(V, N), zeros(V, N)
            push!(cells, cell(seconds(@be mul!($c, $p, $v) seconds = 0.5), V))
        end
        println("| $N | ", join(cells, " | "), " |")
    end
end

# A batch stored as JellySim stores fibers: the values of all fibers in one vector of
# SVector{3}s, their coefficients in one vector of floats (or Duals), fiber after fiber; each
# fiber has N values, N drawn from `sizes`, and N coefficients: powers of two, and other sizes
# with small prime factors and about the same average. (The same fibers for the same number of
# them, in every run.)
const POWERS_OF_TWO = (32, 64, 128, 256)
const OTHER_SIZES = (48, 96, 160, 224)
function batch(::Type{T}, fibers, sizes) where T
    Random.seed!(fibers)
    N = rand(sizes, fibers)
    s = Segments(N, cumsum([1; N[1:end-1]]), cumsum([1; 3N[1:end-1]]))
    return s, randvalues(SVector{3, T}, sum(N)), zeros(T, 3sum(N))
end

# (cpu = false: the GPU's column only)
function batches(sizes; fibers = (10^3, 10^4, 10^5), cpu = true, gpu = gpu_functional())
    threads = Threads.nthreads()
    columns = ["fibers", "values"]
    cpu && append!(columns, ["CPU, 1 thread", "CPU, $threads threads"])
    gpu && push!(columns, "GPU")
    cpu && gpu && push!(columns, "GPU speedup over $threads threads")
    println("| ", join(columns, " | "), " |")
    println("|", repeat("---:|", length(columns)))
    for T in (Float64, Float32, Dual4{Float64}), F in fibers
        V = SVector{3, T}
        s, X, C = batch(T, F, sizes)
        row = Any[F, typename(V)]
        if cpu
            plans = [plan_chebyshev_transform(V, s; ntasks) for ntasks in (1, threads)]
            times = [seconds(@be mul!($C, $p, $X) seconds = 1) for p in plans]
            append!(row, timestr.(times))
        else
            mul!(C, plan_chebyshev_transform(V, s; ntasks = threads), X)    # (for the check below)
        end
        if gpu && gpu_supports(T)
            Xd, Cd = DeviceArray(X), DeviceArray(C)
            q = plan_chebyshev_transform(Xd, s)
            @gpu_sync mul!(Cd, q, Xd)                         # compiles FFTL's kernels
            t = seconds(@be @gpu_sync(mul!($Cd, $q, $Xd)) seconds = 1)
            # (C holds the CPU's coefficients: the GPU's agree to rounding)
            check(Cd, DeviceArray(C), T, "GPU and CPU differ")
            push!(row, timestr(t))
            if cpu
                ratio = times[2] / t                          # (two digits below 1×)
                push!(row, string(ratio < 1 ? round(ratio; sigdigits = 2) : round(Int, ratio), "×"))
            end
            Xd = Cd = q = nothing
        elseif gpu
            push!(row, "—")
            cpu && push!(row, "—")
        end
        println("| ", join(row, " | "), " |")
        X = C = nothing
        GC.gc(); gpu && gpu_free()
    end
end

# The largest difference between the floats of a and b (on the GPU), relative to b's largest
function check(a, b, ::Type{T}, message) where T
    fa, fb = reinterpret(basefloat(T), a), reinterpret(basefloat(T), b)
    error = maximum(abs.(fa .- fb)) / maximum(abs, fb)
    error < 1e-4 || @warn message T error
end

# On the GPU: the batches through FFTL in place (FFTL's real DCTs, one per size, reading and
# writing the segments), against FFTL's DCTs of plain arrays of the same sizes, as if the values
# were already in FFTL's layout. The same batches as the tables'.
function inplace_vs_plain(sizes; fibers = 10^5)
    println("| values | in place | FFTL's DCTs alone | in place / alone |")
    println("|:---|---:|---:|---:|")
    for T in (Float64, Float32, Dual4{Float64})
        gpu_supports(T) || continue
        V = SVector{3, T}
        F = basefloat(T)
        s, X, C = batch(T, fibers, sizes)
        Xd, Cd = DeviceArray(X), DeviceArray(C)
        q = plan_chebyshev_transform(Xd, s)
        @gpu_sync mul!(Cd, q, Xd)                             # (compiles)
        plain = [(device_rand(F, size(c.fft)), device_zeros(F, size(c.fft)), c.fft) for c in q.exec.fftl]
        # (side by side on the plan's streams, as the plan runs them; no one-pass kernel)
        fftl_dcts() = @gpu_sync FastDCTs._run_classes(i -> mul!(plain[i][2], plain[i][3], plain[i][1]),
                                                      () -> nothing, q.exec.streams, length(plain))
        t1 = seconds(@be @gpu_sync(mul!($Cd, $q, $Xd)) seconds = 1)
        t2 = seconds(@be fftl_dcts() seconds = 1)
        println("| `", typename(V), "` | ", timestr(t1), " | ", timestr(t2), " | ",
                Printf.format(Printf.Format("%.1f"), t1 / t2), "× |")
        Xd = Cd = q = plain = nothing
        GC.gc(); gpu_free()
    end
end

# On the GPU, for N that are powers of two: the default plans (FFTL) against plans made with
# onepass = true (the one-pass kernel), from small batches to large. The same batches as the
# tables' (and for 10² fibers, made the same way).
function onepass_vs_fftl(sizes; fibers = (10^2, 10^3, 10^4, 10^5))
    println("| fibers | values | FFTL (default) | one pass | FFTL / one pass |")
    println("|---:|:---|---:|---:|---:|")
    for T in (Float64, Float32, Dual4{Float64}), F in fibers
        gpu_supports(T) || continue
        V = SVector{3, T}
        s, X, C = batch(T, F, sizes)
        Xd, Cd, Co = DeviceArray(X), DeviceArray(C), DeviceArray(C)
        q = plan_chebyshev_transform(Xd, s)
        r = plan_chebyshev_transform(Xd, s; onepass = true)
        @gpu_sync mul!(Cd, q, Xd)                             # (compiles)
        @gpu_sync mul!(Co, r, Xd)
        check(Co, Cd, T, "the one-pass kernel and FFTL differ")
        t1 = seconds(@be @gpu_sync(mul!($Cd, $q, $Xd)) seconds = 1)
        t2 = seconds(@be @gpu_sync(mul!($Co, $r, $Xd)) seconds = 1)
        println("| ", F, " | `", typename(V), "` | ", timestr(t1), " | ", timestr(t2), " | ",
                Printf.format(Printf.Format("%.1f"), t1 / t2), "× |")
        Xd = Cd = Co = q = r = nothing
        GC.gc(); gpu_free()
    end
end

# the bandwidth of a plain copy on the GPU (read and write), for comparison
function copy_bandwidth()
    a = device_rand(COPY_FLOAT, 10^8)
    b = similar(a)
    return round(Int, 2sizeof(a) / seconds(@be @gpu_sync(copyto!($b, $a)) seconds = 1) / 1e9)
end

const GPU_ONLY = "gpu" in ARGS
GPU_ONLY && !gpu_functional() && error("`gpu`, but $GPU_PACKAGE finds no usable GPU")
Random.seed!(1)
println("CPU: ", Sys.cpu_info()[1].model, ", ", Threads.nthreads(), " threads; Julia ", VERSION)
gpu_functional() && println("GPU: ", gpu_name(), "; a plain copy moves ", copy_bandwidth(), " GB/s")
if !GPU_ONLY
    println("\nValues → coefficients, one vector, one thread:\n")
    single_transforms()
end
for sizes in (POWERS_OF_TWO, OTHER_SIZES)
    println("\nValues → coefficients, batches of fibers with N from $(sizes) (N coefficients each):\n")
    batches(sizes; cpu = !GPU_ONLY)
end
if gpu_functional()
    for sizes in (POWERS_OF_TWO, OTHER_SIZES)
        println("\nOn the GPU, $(10^5) fibers with N from $(sizes): FFTL in place against FFTL's DCTs alone:\n")
        inplace_vs_plain(sizes)
    end
    println("\nOn the GPU, fibers with N from $(POWERS_OF_TWO): FFTL (the default) against the one-pass kernel (`onepass = true`):\n")
    onepass_vs_fftl(POWERS_OF_TWO)
end
