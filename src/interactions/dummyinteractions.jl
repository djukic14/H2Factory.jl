"""
    DummyEvaluation()

Evaluation selecting [`DummyInteractions`](@ref) in [`buildinteractions`](@ref). Use it
as `evaluation` of an [`AssemblyStrategy`](@ref) to switch the near field off, e.g. to check
or measure the far field on its own.
"""
struct DummyEvaluation end

"""
    DummyInteractions{T}(nrows, ncolumns)
    DummyInteractions{T}(tree)

Interactions that are all zero. They have no near blocks, so assembling them neither
walks the tree nor evaluates a block, and returns an empty matrix in the selected format.

The second form takes the size from `tree`: the number of values of a single tree, or of the
test and trial trees of a block tree. It needs no operator, spaces or kernel family, e.g. to
switch the near field off for a far-field-only map.
"""
struct DummyInteractions{T} <: AbstractInteractions{T}
    nrows::Int
    ncolumns::Int

    function DummyInteractions{T}(nrows::Integer, ncolumns::Integer) where {T}
        return new{T}(nrows, ncolumns)
    end
end

DummyInteractions{T}(tree) where {T} = DummyInteractions{T}(treesize(tree)...)

# The `(nrows, ncolumns)` of the matrix whose near interactions `tree` organizes.
treesize(tree) = treesize(tree, H2Trees.treetrait(tree))

function treesize(tree, ::H2Trees.isBlockTree)
    return (
        H2Trees.numberofvalues(H2Trees.testtree(tree)),
        H2Trees.numberofvalues(H2Trees.trialtree(tree)),
    )
end

function treesize(tree, ::H2Trees.AbstractTreeTrait)
    n = H2Trees.numberofvalues(tree)
    return (n, n)
end

Base.size(interactions::DummyInteractions) = (interactions.nrows, interactions.ncolumns)

# Adding zero entries leaves `block` unchanged.
(::DummyInteractions)(block, testvalues, trialvalues) = nothing
