"""
    PointInteractions{T}(functor, testpoints, trialpoints)

Interactions `functor(testpoints[i], trialpoints[j])` of type `T`.

`testpoints` and `trialpoints` are indexable collections; their lengths give the size of the
interactions. Concurrent block evaluation is safe when `functor` is.
"""
struct PointInteractions{T,Functor,TestPoints,TrialPoints} <: AbstractInteractions{T}
    functor::Functor
    testpoints::TestPoints
    trialpoints::TrialPoints

    function PointInteractions{T}(functor, testpoints, trialpoints) where {T}
        return new{T,typeof(functor),typeof(testpoints),typeof(trialpoints)}(
            functor, testpoints, trialpoints
        )
    end
end

function Base.size(interactions::PointInteractions)
    return (length(interactions.testpoints), length(interactions.trialpoints))
end

function (interactions::PointInteractions)(block, testvalues, trialvalues)
    for (n, trialvalue) in enumerate(trialvalues), (m, testvalue) in enumerate(testvalues)
        block[m, n] += interactions.functor(
            interactions.testpoints[testvalue], interactions.trialpoints[trialvalue]
        )
    end
    return nothing
end

"""
    buildinteractions(operator, testpoints::AbstractVector{<:SVector},
        trialpoints::AbstractVector{<:SVector}, ::Nothing) -> PointInteractions

Build the [`PointInteractions`](@ref) with entries
`operator(testpoints[i], trialpoints[j])`. `operator` is callable on two points and defines
`Base.eltype(operator)`, the scalar type of its values. Point kernels take `nothing` as evaluation;
[`DummyEvaluation`](@ref) and [`RandomEvaluation`](@ref) give a [`DummyInteractions`](@ref) and
a [`RandomInteractions`](@ref) of the same size and scalar type.

A plain function has no scalar type of its own. It is inferred from the point types without
evaluating the function. Only if inference gives no concrete type is it taken from the
first entry, with a warning.
"""
function buildinteractions(
    operator,
    testpoints::AbstractVector{<:SVector},
    trialpoints::AbstractVector{<:SVector},
    ::Nothing,
)
    T = pointscalartype(operator, testpoints, trialpoints)
    return PointInteractions{T}(operator, testpoints, trialpoints)
end

function buildinteractions(
    operator,
    testpoints::AbstractVector{<:SVector},
    trialpoints::AbstractVector{<:SVector},
    ::DummyEvaluation,
)
    T = pointscalartype(operator, testpoints, trialpoints)
    return DummyInteractions{T}(length(testpoints), length(trialpoints))
end

function buildinteractions(
    operator,
    testpoints::AbstractVector{<:SVector},
    trialpoints::AbstractVector{<:SVector},
    ::RandomEvaluation,
)
    T = pointscalartype(operator, testpoints, trialpoints)
    return RandomInteractions{T}(length(testpoints), length(trialpoints))
end

# A functor states its scalar type through `eltype`.
pointscalartype(operator, testpoints, trialpoints) = eltype(operator)

# `eltype` of a plain function is `Any`, which would make every entry boxed. Inference
# needs no evaluation, so a dummy or random kernel never calls the function.
function pointscalartype(operator::Function, testpoints, trialpoints)
    T = Base.promote_op(operator, eltype(testpoints), eltype(trialpoints))
    isconcretetype(T) && return T
    T = typeof(operator(first(testpoints), first(trialpoints)))
    @warn "The scalar type of a plain function could not be inferred; using $T, the type " *
        "of its first entry. " *
        "Define a functor with `Base.eltype` to set the scalar type."
    return T
end
