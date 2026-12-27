using QuantumNLDiffEq
using Yao: Add, EasyBuild, Ry, Z, chain, dispatch, expect, nparameters, parameters, put,
    zero_state
using SciMLBase: ODEProblem
using Test
using Zygote: gradient

@testset "Precompile workload" begin
    @test isnothing(QuantumNLDiffEq._precompile_workload())
end

@testset "Variational circuit reuse across shifts" begin
    dqc = DQCType(
        afm = QuantumNLDiffEq.Product(),
        fm = chain(2, [put(i => Ry(0.0)) for i in 1:2]),
        cost = [Add([put(2, i => Z) for i in 1:2])],
        var = EasyBuild.variational_circuit(2, 1),
        N = 2,
    )
    x = 0.25
    theta = collect(range(0.1, 0.7; length = nparameters(dqc.var)))
    shifted_loss(p) = QuantumNLDiffEq.calculate_diff_evalue(dqc, dqc.cost, p, x)
    function reference(p)
        shifted(j, shift) = expect(
            Add(dqc.cost), zero_state(dqc.N) => QuantumNLDiffEq.new_circuit(dqc, x, p, j, shift)
        )
        value = ComplexF64(0.0)
        for j in 1:dqc.N
            pos = shifted(j, pi / 2)
            neg = shifted(j, -pi / 2)
            dphi = only(gradient(t -> QuantumNLDiffEq.phi(t, dqc.afm), x))
            value += (pos - neg) * dphi
        end
        return real(value / 2)
    end

    for p in (theta, reverse(theta))
        @test shifted_loss(p) == reference(p)
        @test gradient(shifted_loss, p) == gradient(reference, p)
    end
    @test_throws BoundsError shifted_loss(Float64[])
    dqc.N = 0
    @test shifted_loss(Float64[]) === 0.0
end

# Regression test for the precompile workload corrupting Zygote's cached
# adjoints. `DQCType.afm` is abstractly typed, so the closure differentiated
# inside `calculate_diff_evalue` has the same type for every feature map. When
# the precompile workload ran `loss`/`train!`, the `@generated` Zygote pullback
# compiled for the workload's feature map was baked into the package image and
# reused for all other feature maps, so `loss` and `train!` errored for every
# feature map except the one exercised by the workload.
@testset "Differentiation works for every feature map" begin
    nqubits = 2
    mesh = range(0; stop = 0.3, length = 3)
    problem = ODEProblem((u, p, t) -> -p[1] .* u, [1.0], (0.0, 0.3), [0.5])
    config = DQCConfig(
        abh = QuantumNLDiffEq.Floating(), loss = (a, b) -> (a - b)^2
    )

    function build(mapping)
        template = EasyBuild.variational_circuit(nqubits, 1)
        return [
            QuantumNLDiffEq.DQCType(
                afm = mapping,
                fm = chain(nqubits, [put(i => Ry(0.0)) for i in 1:nqubits]),
                cost = [Add([put(nqubits, i => Z) for i in 1:nqubits])],
                var = dispatch(template, zeros(nparameters(template))),
                N = nqubits
            ),
        ]
    end

    mappings = (
        "Product" => QuantumNLDiffEq.Product(),
        "ChebyshevSparse" => QuantumNLDiffEq.ChebyshevSparse(2),
        "ChebyshevTower" => QuantumNLDiffEq.ChebyshevTower(2),
    )

    for (name, mapping) in mappings
        @testset "$name" begin
            dqc = build(mapping)
            params = [parameters(dqc[1].var)]
            @test isfinite(QuantumNLDiffEq.loss(dqc, problem, config, mesh, params))
            QuantumNLDiffEq.train!(dqc, problem, config, mesh, params; steps = 1)
            @test isfinite(QuantumNLDiffEq.loss(dqc, problem, config, mesh, params))
        end
    end
end
