# The lazily filled caches (src/lazy_cache.jl). Adapted from JellySim.jl
# test/math/test_lazy_cache.jl, keeping the parts that concern LazyCache itself
# and the DCT plan getters:
# - LazyCache refuses a key type that is not isbits, and every cache of the package is a LazyCache;
# - `cache_index`: one index per type or symbol, stable, different for different objects;
# - `@cached`: the first lookup builds, later ones return the same object; a build that waits
#   (yields) while other tasks look the key up runs once, and every task gets its value;
#   a build that throws leaves the key absent;
# - no plan lookup allocates, through a function barrier.

@noinline lc_dct(::Type{T}, ::Type{ET}, N) where {T, ET} = FastDCTs.getPlannedDCT(T, ET, :values2modes, N)
@noinline lc_idct(::Type{T}, ::Type{ET}, N) where {T, ET} = FastDCTs.getPlannedIDCT(T, ET, :modes2values, N)
@noinline lc_rdct(::Type{T}, ::Type{ET}, N, n) where {T, ET} = FastDCTs.getPlannedRectangularDCT(T, ET, N, n)
@noinline lc_ridct(::Type{T}, ::Type{ET}, N, n) where {T, ET} = FastDCTs.getPlannedRectangularIDCT(T, ET, N, n)
# the bytes of a warm call, measured inside a barrier specialized on the call
function lc_alloc(f::F) where F
    f(); f()
    return @allocated f()
end

function test_lazy_cache()
    @testset "LazyCache" begin
        @testset "isbits keys only; every cache of the package" begin
            @test_throws ArgumentError FastDCTs.LazyCache{Tuple{Int, DataType}, Vector}()
            @test_throws ArgumentError FastDCTs.LazyCache{Tuple{Int, Symbol}, Vector}()
            caches = [getfield(FastDCTs, n) for n in names(FastDCTs; all=true)
                      if isdefined(FastDCTs, n) && getfield(FastDCTs, n) isa FastDCTs.LazyCache]
            @test length(caches) == 4
            @test all(C -> isbitstype(keytype((@atomic C.table))), caches)
        end

        @testset "cache_index" begin
            i = FastDCTs.cache_index.((Float64, Float32, ForwardDiff.Dual{Nothing, Float64, 1}, :a, :b))
            @test allunique(i) && all(>(0), i)
            @test FastDCTs.cache_index(Float64) == i[1] && FastDCTs.cache_index(:b) == i[5]
        end

        @testset "@cached: built once, the same object after" begin
            C = FastDCTs.LazyCache{Tuple{Int, Int}, Vector{Float64}}()
            builds = Threads.Atomic{Int}(0)
            build(k) = (Threads.atomic_add!(builds, 1); yield(); fill(Float64(k), 3))
            tasks = [Threads.@spawn(FastDCTs.@cached(C, (mod(j, 4), 1), build(mod(j, 4)))) for j in 1:64]
            vals = fetch.(tasks)
            @test builds[] == 4                                                 # each key built once
            @test all(vals[j] === FastDCTs.@cached(C, (mod(j, 4), 1), build(-1)) for j in 1:64)
            @test all(vals[j] == fill(Float64(mod(j, 4)), 3) for j in 1:64)
            @test_throws ErrorException FastDCTs.@cached(C, (9, 9), error("no"))
            @test !haskey((@atomic C.table), (9, 9))                            # a failed build stores nothing
            @test FastDCTs.@cached(C, (9, 9), [1.0]) == [1.0]
        end

        @testset "no lookup allocates" begin
            calls = (() -> lc_dct(Float64, Float64, 16), () -> lc_idct(Float64, Float64, 16),
                     () -> lc_rdct(Float64, Float64, 16, 12), () -> lc_ridct(Float64, Float64, 16, 12))
            for f in calls
                @test lc_alloc(f) == 0
            end
        end
    end
end

test_lazy_cache()
