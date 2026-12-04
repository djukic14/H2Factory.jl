"""
    RandomEvaluation()

Evaluation selecting [`RandomInteractions`](@ref) in [`buildinteractions`](@ref). Use it
as `evaluation` of an [`AssemblyStrategy`](@ref) to assemble a near field with the sparsity
of the real one but random entries, e.g. to check or measure storage and multiplication
without evaluating the kernel.
"""
struct RandomEvaluation end

"""
    RandomInteractions{T}(nrows, ncolumns)

Interactions with independent, normally distributed random values `randn(T)`: zero mean,
as for an oscillatory kernel, rather than all positive. Unlike
[`DummyInteractions`](@ref) they have the near blocks of the tree, so assembling them walks the
tree and gives the sparsity of the real near field.

Every evaluation draws new values; the entries are not reproducible between calls. The
values come from the task-local default generator, so blocks may be evaluated concurrently.
"""
struct RandomInteractions{T} <: AbstractInteractions{T}
    nrows::Int
    ncolumns::Int

    function RandomInteractions{T}(nrows::Integer, ncolumns::Integer) where {T}
        return new{T}(nrows, ncolumns)
    end
end

Base.size(interactions::RandomInteractions) = (interactions.nrows, interactions.ncolumns)

function (::RandomInteractions{T})(block, testvalues, trialvalues) where {T}
    for n in 1:length(trialvalues), m in 1:length(testvalues)
        block[m, n] += randn(T)
    end
    return nothing
end
