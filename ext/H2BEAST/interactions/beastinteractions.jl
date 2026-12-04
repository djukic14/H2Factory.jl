function H2Factory.BEASTInteractions{T}(
    operator::BEAST.IntegralOperator,
    testspace::BEAST.Space,
    trialspace::BEAST.Space,
    quadstrat=BEAST.defaultquadstrat(operator, testspace, trialspace),
) where {T}
    # BEAST wraps `quadstrat` itself when one geometry refines the other, and builds the
    # primer from the wrapped strategy.
    blockassembler = BEAST.blockassembler(operator, testspace, trialspace; quadstrat)
    return H2Factory.BEASTInteractions{T}(
        blockassembler, numfunctions(testspace), numfunctions(trialspace)
    )
end

function H2Factory.BEASTInteractions(
    operator::BEAST.IntegralOperator,
    testspace::BEAST.Space,
    trialspace::BEAST.Space,
    quadstrat=BEAST.defaultquadstrat(operator, testspace, trialspace),
)
    T = BEAST.scalartype(operator, testspace, trialspace)
    return H2Factory.BEASTInteractions{T}(operator, testspace, trialspace, quadstrat)
end

function H2Factory.defaultevaluation(
    operator::BEAST.IntegralOperator, testspace::BEAST.Space, trialspace::BEAST.Space
)
    return BEAST.defaultquadstrat(operator, testspace, trialspace)
end

function H2Factory.buildinteractions(
    operator::BEAST.IntegralOperator,
    testspace::BEAST.Space,
    trialspace::BEAST.Space,
    quadstrat,
)
    return H2Factory.BEASTInteractions(operator, testspace, trialspace, quadstrat)
end

# The same space on both sides and a Galerkin-symmetric operator give symmetric entries.
function H2Factory.symmetricentries(interactions::H2Factory.BEASTInteractions)
    assembler = interactions.blockassembler
    return assembler.tfs === assembler.bfs && isgalerkinsymmetric(assembler.biop)
end

struct BlockStoreFunctor{M}
    block::M
end

function (f::BlockStoreFunctor)(v, m, n)
    # BEAST passes indices local to the requested block.
    f.block[m, n] += v
    return nothing
end

# BEAST expects index collections; a single index becomes a one-element range.
_blockindices(index::Integer) = index:index
_blockindices(indices) = indices

function (interactions::H2Factory.BEASTInteractions)(block, testvalues, trialvalues)
    interactions.blockassembler(
        _blockindices(testvalues), _blockindices(trialvalues), BlockStoreFunctor(block)
    )
    return nothing
end

function H2Factory.buildinteractions(
    operator::BEAST.IntegralOperator,
    testspace::BEAST.Space,
    trialspace::BEAST.Space,
    ::H2Factory.DummyEvaluation,
)
    T = BEAST.scalartype(operator, testspace, trialspace)
    return H2Factory.DummyInteractions{T}(numfunctions(testspace), numfunctions(trialspace))
end

function H2Factory.buildinteractions(
    operator::BEAST.IntegralOperator,
    testspace::BEAST.Space,
    trialspace::BEAST.Space,
    ::H2Factory.RandomEvaluation,
)
    T = BEAST.scalartype(operator, testspace, trialspace)
    nrows, ncolumns = numfunctions(testspace), numfunctions(trialspace)
    return H2Factory.RandomInteractions{T}(nrows, ncolumns)
end
