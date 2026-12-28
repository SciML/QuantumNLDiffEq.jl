"""
    map_to_circuit(a, j, map::AbstractFeatureMap)

Return the feature-map derivative contribution for circuit index `j`.

# Arguments

- `a`: Derivative of [`phi`](@ref) at the current mesh coordinate.
- `j`: Positive circuit index.
- `map`: Feature-map configuration.

# Returns

Returns the scalar factor multiplying the parameter-shift expectation
difference for circuit index `j`.

# Rules

Extensions may define a method only for an [`AbstractFeatureMap`](@ref) subtype
they own. The result must preserve the derivative of the angles returned by
[`load`](@ref) for that circuit index.
"""
function map_to_circuit(a, ::Real, ::Union{ChebyshevSparse, Product})
    return a
end

function map_to_circuit(a, b::Real, ::ChebyshevTower)
    return a * b
end

function calculate_diff_evalue(DQC::DQCType, cost::Vector{<:AbstractBlock}, theta, x)
    DQC.N < 1 && return 0.0
    diff_evalue = ComplexF64(0.0)
    var_circuit = dispatch(DQC.var, theta)
    for j in 1:DQC.N
        diff_evalue_pos = expect(
            Add(cost), zero_state(DQC.N) => _new_circuit(
                DQC, x, var_circuit, j, pi / 2
            )
        )
        diff_evalue_neg = expect(
            Add(cost), zero_state(DQC.N) => _new_circuit(
                DQC, x, var_circuit, j, -pi / 2
            )
        )
        diff_evalue += (diff_evalue_pos - diff_evalue_neg) *
            map_to_circuit(gradient(_x -> phi(_x, DQC.afm), x)[1], j, DQC.afm)
    end
    diff_evalue /= 2
    return real(diff_evalue)
end
