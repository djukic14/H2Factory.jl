"""
    AbstractInteractions{T}

Base type for the interactions of an operator between test and trial values, evaluated on
request instead of stored, with scalar type `T`.

Concrete interactions implement:

  - `Base.size(interactions)`: the `(ntestvalues, ntrialvalues)` size of the full matrix.
  - `interactions(block, testvalues, trialvalues)`: add the interactions of `testvalues`
    with `trialvalues` to `block`.

`testvalues` and `trialvalues` are global indices. Each may be an integer or a collection
of integers; `block` keeps a two-dimensional shape of
`(length(testvalues), length(trialvalues))` in both cases. The call accumulates, so callers
that need the plain values pass a zero-initialized `block`.
"""
abstract type AbstractInteractions{T} end

Base.eltype(::Type{<:AbstractInteractions{T}}) where {T} = T

function Base.size(interactions::AbstractInteractions, dim::Integer)
    return size(interactions)[dim]
end

# Without this fallback a missing block method surfaces as a `MethodError` on a callable
# object, which does not name the protocol the subtype failed to implement.
function (interactions::AbstractInteractions)(block, testvalues, trialvalues)
    return error(
        "$(typeof(interactions)) does not implement block evaluation. Define " *
        "`(interactions::$(nameof(typeof(interactions))))(block, testvalues, " *
        "trialvalues)` to add the interactions of `testvalues` with `trialvalues` to " *
        "`block`.",
    )
end

# The defaults of the near-assembly hooks; their contracts are documented in `Interfaces`.

function buildinteractions(operator, testspace, trialspace, evaluation)
    return error(
        "buildinteractions is not implemented for operator::$(typeof(operator)), " *
        "testspace::$(typeof(testspace)), trialspace::$(typeof(trialspace)), " *
        "evaluation::$(typeof(evaluation)). Load the extension providing this kernel " *
        "family or define `H2Factory.buildinteractions` for these types.",
    )
end

defaultevaluation(operator, testspace, trialspace) = nothing

symmetricentries(interactions) = false

blockinteractions(interactions, testvalues, trialvalues) = interactions

isgalerkinsymmetric(operator) = isgalerkinsymmetric(typeof(operator))
isgalerkinsymmetric(::Type) = false
