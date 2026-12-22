# Aqua.jl's checks of the package (ambiguities, unbound type parameters, piracy, stale and
# compat-less dependencies, test-only packages, undefined exports, undocumented names, tasks
# left running after loading). Aqua looks only at the package's own module, so the extensions
# loaded here get the checks that apply to them: no ambiguities, no piracy beyond extending
# FastDCTs's own functions and types, no unbound type parameters. JLD2's is always loaded in
# the tests; FFTL's with "gpu"; CUDA's where CUDA.jl is loaded.

@testset "Aqua" begin
    Aqua.test_all(FastDCTs; undocumented_names = true)

    extensions = filter(!isnothing, [Base.get_extension(FastDCTs, e) for e in (:FastDCTsJLD2Ext, :FastDCTsFFTLExt, :FastDCTsCUDAExt)])
    owned = Any[]
    for name in names(FastDCTs; all = true)
        isdefined(FastDCTs, name) || continue
        x = getfield(FastDCTs, name)
        (x isa Function || x isa Type) && push!(owned, x)
    end
    @testset "extensions: $(nameof(e))" for e in extensions
        @test isempty(Test.detect_ambiguities(FastDCTs, e; recursive = true))
        Aqua.test_piracies(e; treat_as_own = owned)
        Aqua.test_unbound_args(e)
    end
end
