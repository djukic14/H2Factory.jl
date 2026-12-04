"""
    BEASTInteractions{T,A} <: AbstractInteractions{T}

Interactions of a BEAST integral operator between a test and a trial space. Requires BEAST
to be loaded.

    BEASTInteractions{T}(operator, testspace, trialspace[, quadstrat])
    BEASTInteractions(operator, testspace, trialspace[, quadstrat])

`quadstrat` defaults to `BEAST.defaultquadstrat(operator, testspace, trialspace)`. Without
`T`, the scalar type is `BEAST.scalartype(operator, testspace, trialspace)`. An explicit `T`
only sets the type entries are stored in; BEAST evaluates them in its own scalar type.

The BEAST block assembler `blockassembler::A` is built once on construction and shared by
all blocks. It is safe to evaluate blocks from concurrent tasks.
"""
struct BEASTInteractions{T,A} <: AbstractInteractions{T}
    blockassembler::A
    nrows::Int
    ncolumns::Int

    function BEASTInteractions{T}(
        blockassembler, nrows::Integer, ncolumns::Integer
    ) where {T}
        return new{T,typeof(blockassembler)}(blockassembler, nrows, ncolumns)
    end
end

Base.size(interactions::BEASTInteractions) = (interactions.nrows, interactions.ncolumns)
