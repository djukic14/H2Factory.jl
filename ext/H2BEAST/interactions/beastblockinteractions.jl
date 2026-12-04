"""
    BEASTBlockInteractions{T} <: AbstractInteractions{T}

[`BEASTInteractions`](@ref) of the block of `testvalues` and `trialvalues`, prepared for
evaluating a single test value against `trialvalues` and a single trial value against
`testvalues`. Built by [`blockinteractions`](@ref) for `BEAST.DoubleNumQStrat`, the regular
quadrature of well-separated blocks.

The single-test-value data reduces the trial side to the elements of `trialvalues`, and the
single-trial-value data reduces the test side to the elements of `testvalues`, so a single
value integrates only over these elements. A test value against exactly the prepared
`trialvalues`, or a trial value against exactly the prepared `testvalues`, uses this data;
any other request is passed to the wrapped interactions. Either data is `nothing` if that
side is never used. The data holds mutable scratch: one prepared object serves one task.

`testvalues` and `trialvalues` must not contain duplicates: BEAST's reduced assembly data
keeps one position per index, so a duplicate would silently lose values.

Both spaces must store their functions in `fns` and `pos`, and `BEAST.subset` must copy them:
a single value is evaluated by overwriting the function of a one-function subset. Composed
bases, such as a space multiplied by a `BEAST.FunctionWrapper`, have neither and are rejected
with an `ArgumentError`; BEAST's block assembler does not support them either.
"""
struct BEASTBlockInteractions{T,I,TV,RV,TD,RD} <: H2Factory.AbstractInteractions{T}
    interactions::I
    # Copies of the prepared indices: the data below is valid for these only.
    testvalues::TV
    trialvalues::RV
    singletestdata::TD
    singletrialdata::RD

    function BEASTBlockInteractions(
        interactions::H2Factory.BEASTInteractions{T}, testvalues, trialvalues
    ) where {T}
        testvalues = _preparedindices(testvalues, "testvalues")
        trialvalues = _preparedindices(trialvalues, "trialvalues")
        assembler = interactions.blockassembler
        singletestdata = _singletestdata(assembler, trialvalues)
        singletrialdata = _singletrialdata(assembler, testvalues)
        return new{
            T,
            typeof(interactions),
            typeof(testvalues),
            typeof(trialvalues),
            typeof(singletestdata),
            typeof(singletrialdata),
        }(
            interactions, testvalues, trialvalues, singletestdata, singletrialdata
        )
    end
end

_preparedindices(::Nothing, name) = nothing

function _preparedindices(indices, name)
    allunique(indices) || throw(
        ArgumentError(
            "blockinteractions: `$name` contains duplicate indices. BEAST's reduced assembly data " *
            "keeps one position per index, so duplicates would lose values.",
        ),
    )
    return collect(Int, indices)
end

# Whether a request is against exactly the prepared indices, so the prepared data applies.
_isprepared(::Nothing, indices) = false
_isprepared(prepared, indices) = prepared == indices

Base.size(prepared::BEASTBlockInteractions) = size(prepared.interactions)

function H2Factory.blockinteractions(
    interactions::H2Factory.BEASTInteractions, testvalues, trialvalues
)
    quadstrat = interactions.blockassembler.quadstrat
    return _blockinteractions(interactions, testvalues, trialvalues, quadstrat)
end

# Single values reuse the regular quadrature data of the whole space; singular strategies
# keep the block path.
_blockinteractions(interactions, testvalues, trialvalues, quadstrat) = interactions

function _blockinteractions(interactions, testvalues, trialvalues, ::BEAST.DoubleNumQStrat)
    return BEASTBlockInteractions(interactions, testvalues, trialvalues)
end

# The prepared data reads the functions of both spaces from `fns` and `pos`.
function _checkfunctions(space, side)
    hasproperty(space, :fns) && hasproperty(space, :pos) && return space
    return throw(
        ArgumentError(
            "blockinteractions: the $side space $(nameof(typeof(space))) does not store its " *
            "functions in `fns` and `pos`, so single values cannot be prepared. Composed " *
            "bases are not supported.",
        ),
    )
end

# The one-function space whose function each single value overwrites. It must own its `fns`
# and `pos`, or overwriting them would change the space of the interactions.
function _scratchsubset(space, side)
    _checkfunctions(space, side)
    scratch = BEAST.subset(space, 1:1)
    owns =
        hasproperty(scratch, :fns) &&
        hasproperty(scratch, :pos) &&
        !Base.mightalias(scratch.fns, space.fns) &&
        !Base.mightalias(scratch.pos, space.pos)
    owns || throw(
        ArgumentError(
            "blockinteractions: `BEAST.subset` of the $side space $(nameof(typeof(space))) " *
            "does not copy its `fns` and `pos`, so preparing single values would overwrite " *
            "the space's own functions.",
        ),
    )
    return scratch
end

# The sorted elements supporting the functions `ids` of `space`, as BEAST's block
# assembler computes them.
function _activeelements(space, ids)
    cells = collect(Int, shape.cellid for id in ids for shape in space.fns[id])
    return unique!(sort!(cells))
end

# BEAST integrates in its own scalar type; an explicit `T` only sets the stored type.
function _localzlocal(assembler)
    T = BEAST.scalartype(assembler.biop, assembler.tfs, assembler.bfs)
    ntestshapes = size(assembler.testassemblydata.data, 2)
    ntrialshapes = size(assembler.trialassemblydata.data, 2)
    return zeros(T, ntestshapes, ntrialshapes)
end

_singletestdata(assembler, ::Nothing) = nothing

function _singletestdata(assembler, trialvalues)
    testspace = assembler.tfs
    trialspace = _checkfunctions(assembler.bfs, "trial")
    # A one-function test space whose function is replaced by the single test value.
    scratch = _scratchsubset(testspace, "test")
    trialelements = _activeelements(trialspace, trialvalues)
    return (;
        testspace=scratch,
        testshapes=BEAST.refspace(testspace),
        trialspace,
        trialelements=view(assembler.trialelements, trialelements),
        trialassemblydata=BEAST.reduce_assembly_data(
            assembler.trialassemblydata, trialvalues, trialelements
        ),
        trialshapes=BEAST.refspace(trialspace),
        quadraturedata=(
            assembler.quadraturedata[1], view(assembler.quadraturedata[2], :, trialelements)
        ),
        zlocal=_localzlocal(assembler),
    )
end

_singletrialdata(assembler, ::Nothing) = nothing

function _singletrialdata(assembler, testvalues)
    testspace = _checkfunctions(assembler.tfs, "test")
    trialspace = assembler.bfs
    # A one-function trial space whose function is replaced by the single trial value.
    scratch = _scratchsubset(trialspace, "trial")
    testelements = _activeelements(testspace, testvalues)
    return (;
        testspace,
        testelements=view(assembler.testelements, testelements),
        testassemblydata=BEAST.reduce_assembly_data(
            assembler.testassemblydata, testvalues, testelements
        ),
        testshapes=BEAST.refspace(testspace),
        trialspace=scratch,
        trialshapes=BEAST.refspace(trialspace),
        quadraturedata=(
            view(assembler.quadraturedata[1], :, testelements), assembler.quadraturedata[2]
        ),
        zlocal=_localzlocal(assembler),
    )
end

# A single test value against the prepared `trialvalues`; other trial values take the
# block path.
function (prepared::BEASTBlockInteractions)(
    block, testvalue::Integer, trialvalues::AbstractVector{<:Integer}
)
    _isprepared(prepared.trialvalues, trialvalues) ||
        return prepared.interactions(block, testvalue, trialvalues)
    data = prepared.singletestdata
    assembler = prepared.interactions.blockassembler
    testspace = data.testspace
    testspace.fns[1] = assembler.tfs.fns[testvalue]
    testspace.pos[1] = assembler.tfs.pos[testvalue]
    BEAST.assemblerow_body!(
        assembler.biop,
        testspace,
        assembler.testelements,
        data.testshapes,
        data.trialassemblydata,
        data.trialspace,
        data.trialelements,
        data.trialshapes,
        data.zlocal,
        data.quadraturedata,
        BlockStoreFunctor(block);
        quadstrat=assembler.quadstrat,
    )
    return nothing
end

# A single trial value against the prepared `testvalues`; other test values take the block
# path.
function (prepared::BEASTBlockInteractions)(
    block, testvalues::AbstractVector{<:Integer}, trialvalue::Integer
)
    _isprepared(prepared.testvalues, testvalues) ||
        return prepared.interactions(block, testvalues, trialvalue)
    data = prepared.singletrialdata
    assembler = prepared.interactions.blockassembler
    trialspace = data.trialspace
    trialspace.fns[1] = assembler.bfs.fns[trialvalue]
    trialspace.pos[1] = assembler.bfs.pos[trialvalue]
    BEAST.assemblecol_body!(
        assembler.biop,
        data.testassemblydata,
        data.testspace,
        data.testelements,
        data.testshapes,
        trialspace,
        assembler.trialelements,
        data.trialshapes,
        data.zlocal,
        data.quadraturedata,
        BlockStoreFunctor(block);
        quadstrat=assembler.quadstrat,
    )
    return nothing
end

function (prepared::BEASTBlockInteractions)(block, testvalue::Integer, trialvalue::Integer)
    return prepared.interactions(block, testvalue, trialvalue)
end

function (prepared::BEASTBlockInteractions)(block, testvalues, trialvalues)
    return prepared.interactions(block, testvalues, trialvalues)
end
