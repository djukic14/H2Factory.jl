module TestBEASTInteractions

using Test
using SparseArrays
using BEAST, CompScienceMeshes, BlockSparseMatrices, H2Factory, H2Trees
using OhMyThreads: SerialScheduler, StaticScheduler, DynamicScheduler, GreedyScheduler

@testset "BEASTInteractions against BEAST.assemble" begin
    X = raviartthomas(meshsphere(0.5, 0.5))
    Y = raviartthomas(meshsphere(0.5, 0.35))
    @test numfunctions(X) != numfunctions(Y)
    operator = Maxwell3D.singlelayer(; wavenumber=2π)
    quadrature = BEAST.DoubleNumWiltonSauterQStrat(1, 1, 1, 1, 1, 1, 1, 1)

    for trial in (X, Y)
        kernel = H2Factory.buildinteractions(operator, X, trial, quadrature)
        @test kernel isa H2Factory.BEASTInteractions{ComplexF64}
        @test size(kernel) == (numfunctions(X), numfunctions(trial))

        reference = BEAST.assemble(operator, X, trial; quadstrat=quadrature)
        block = zeros(ComplexF64, size(kernel))
        kernel(block, 1:numfunctions(X), 1:numfunctions(trial))
        @test block ≈ reference rtol = 1e-12

        # A single entry and a scattered block use BEAST's block-local indices.
        entry = zeros(ComplexF64, 1, 1)
        kernel(entry, 3, 2)
        @test entry[1, 1] ≈ reference[3, 2] rtol = 1e-12

        rows, columns = [5, 1, 4], [2, 6]
        block = zeros(ComplexF64, length(rows), length(columns))
        kernel(block, rows, columns)
        @test block ≈ reference[rows, columns] rtol = 1e-12
    end
end

@testset "BEASTInteractions constructors" begin
    X = raviartthomas(meshsphere(0.5, 0.5))
    operator = Maxwell3D.singlelayer(; wavenumber=2π)

    # The default quadrature and scalar type are BEAST's.
    kernel = H2Factory.BEASTInteractions(operator, X, X)
    @test kernel isa H2Factory.BEASTInteractions{ComplexF64}
    @test size(kernel) == (numfunctions(X), numfunctions(X))

    reference = BEAST.assemble(operator, X, X)
    block = zeros(ComplexF64, 2, 3)
    kernel(block, [1, 2], [3, 4, 5])
    @test block ≈ reference[[1, 2], [3, 4, 5]] rtol = 1e-12

    # An explicit scalar type sets the stored type.
    kernel = H2Factory.BEASTInteractions{ComplexF32}(operator, X, X)
    @test eltype(kernel) == ComplexF32

    # The default evaluation is BEAST's default quadrature.
    @test H2Factory.defaultevaluation(operator, X, X) ==
        BEAST.defaultquadstrat(operator, X, X)
end

@testset "Sparse near interactions through the operator" begin
    X = raviartthomas(meshsphere(0.5, 0.5))
    Y = raviartthomas(meshsphere(0.5, 0.35))
    operator = Maxwell3D.singlelayer(; wavenumber=2π)
    quadrature = BEAST.DoubleNumWiltonSauterQStrat(1, 1, 1, 1, 1, 1, 1, 1)
    builder = TwoNTreeBuilder(; minhalfsize=0.125, minvalues=0)
    interaction = H2Factory.InteractionStrategy()
    strategy = H2Factory.AssemblyStrategy(quadrature, H2Factory.SparseFormat())

    for trial in (X, Y)
        tree = if trial === X
            buildtree(X; builder=builder)
        else
            buildtree(X, trial; builder=BlockTreeBuilder(; test=builder, trial=builder))
        end
        actual = H2Factory.assemblenearinteractions(
            operator, X, trial, tree, strategy, interaction
        )
        reference = H2Factory.nearinteractions(
            BEAST.assemble(operator, X, trial; quadstrat=quadrature),
            tree,
            H2Factory.nearcriterion(interaction)(tree),
        )
        @test actual isa SparseMatrixCSC{ComplexF64,Int}
        @test size(actual) == size(reference)
        @test nnz(actual) > 0
        @test actual ≈ reference rtol = 1e-12

        # Random entries walk the same tree: the pattern is that of the real near field.
        randomstrategy = H2Factory.AssemblyStrategy(
            H2Factory.RandomEvaluation(), H2Factory.SparseFormat()
        )
        random = H2Factory.assemblenearinteractions(
            operator, X, trial, tree, randomstrategy, interaction
        )
        @test random isa SparseMatrixCSC{ComplexF64,Int}
        @test findnz(random)[1:2] == findnz(actual)[1:2]
    end
end

@testset "Dummy near interactions through the operator" begin
    X = raviartthomas(meshsphere(0.5, 0.5))
    operator = Maxwell3D.singlelayer(; wavenumber=2π)
    strategy = H2Factory.AssemblyStrategy(
        H2Factory.DummyEvaluation(), H2Factory.SparseFormat()
    )

    kernel = H2Factory.buildinteractions(operator, X, X, H2Factory.DummyEvaluation())
    @test kernel isa H2Factory.DummyInteractions{ComplexF64}

    # `nothing` as the tree: the dummy path walks none.
    A = H2Factory.assemblenearinteractions(
        operator, X, X, nothing, strategy, H2Factory.InteractionStrategy()
    )
    @test A == spzeros(ComplexF64, numfunctions(X), numfunctions(X))
end

# The entries of `kernel[rows, columns]`, evaluated through the block path.
function blockentries(kernel, rows, columns)
    block = zeros(eltype(kernel), length(rows), length(columns))
    kernel(block, rows, columns)
    return block
end

# Rows, columns, blocks and single entries of `prepared` against the block path of
# `kernel`. Indices outside the prepared sets exercise the fallback to `kernel`.
function testlocalsampling(prepared, kernel, rows, columns, otherrows, othercolumns)
    # Both paths sum the same products in a different order.
    tolerance = 1e4 * eps(real(eltype(kernel)))
    reference = blockentries(kernel, rows, columns)
    for (i, row) in enumerate(rows)
        block = zeros(eltype(kernel), 1, length(columns))
        prepared(block, row, columns)
        @test block ≈ reference[i:i, :] rtol = tolerance
    end
    for (j, column) in enumerate(columns)
        block = zeros(eltype(kernel), length(rows), 1)
        prepared(block, rows, column)
        @test block ≈ reference[:, j:j] rtol = tolerance
    end
    @test blockentries(prepared, rows, columns) ≈ reference rtol = tolerance
    entry = zeros(eltype(kernel), 1, 1)
    prepared(entry, rows[2], columns[3])
    @test entry[1, 1] ≈ reference[2, 3] rtol = tolerance

    # A row of an unprepared index against the prepared columns, and vice versa.
    reference = blockentries(kernel, otherrows, columns)
    block = zeros(eltype(kernel), 1, length(columns))
    prepared(block, otherrows[1], columns)
    @test block ≈ reference[1:1, :] rtol = tolerance
    reference = blockentries(kernel, rows, othercolumns)
    block = zeros(eltype(kernel), length(rows), 1)
    prepared(block, rows, othercolumns[1])
    @test block ≈ reference[:, 1:1] rtol = tolerance
    return nothing
end

@testset "blockinteractions for BEAST interactions" begin
    X = raviartthomas(meshsphere(0.5, 0.5))
    Y = raviartthomas(meshsphere(0.5, 0.35))
    operator = Maxwell3D.singlelayer(; wavenumber=2π)
    farquadrature = BEAST.DoubleNumQStrat(2, 3)
    extension = Base.get_extension(H2Factory, :H2BEAST)

    for trial in (X, Y)
        kernel = H2Factory.buildinteractions(operator, X, trial, farquadrature)
        m, n = numfunctions(X), numfunctions(trial)
        rows, columns = [5, 1, 3], [2, 7, 4, 9]
        otherrows, othercolumns = [m, m - 1], [n - 2, n]

        prepared = H2Factory.blockinteractions(kernel, rows, columns)
        @test prepared isa extension.BEASTBlockInteractions
        @test prepared isa H2Factory.AbstractInteractions{ComplexF64}
        @test size(prepared) == size(kernel)
        testlocalsampling(prepared, kernel, rows, columns, otherrows, othercolumns)

        # One-sided preparation: the unprepared side uses the block path.
        for (localrows, localcolumns) in ((rows, nothing), (nothing, columns))
            prepared = H2Factory.blockinteractions(kernel, localrows, localcolumns)
            @test prepared isa extension.BEASTBlockInteractions
            @test (prepared.singletestdata === nothing) == (localcolumns === nothing)
            @test (prepared.singletrialdata === nothing) == (localrows === nothing)
            testlocalsampling(prepared, kernel, rows, columns, otherrows, othercolumns)
        end
    end

    # An explicit scalar type sets the stored type; BEAST integrates in its own.
    kernel = H2Factory.BEASTInteractions{ComplexF32}(operator, X, X, farquadrature)
    prepared = H2Factory.blockinteractions(kernel, [1, 2], [3, 4, 5])
    @test eltype(prepared) == ComplexF32
    testlocalsampling(prepared, kernel, [1, 2], [3, 4, 5], [6], [7])

    # Singular quadrature keeps the block path: the kernel itself is returned.
    kernel = H2Factory.buildinteractions(
        operator, X, X, BEAST.defaultquadstrat(operator, X, X)
    )
    @test H2Factory.blockinteractions(kernel, [1, 2], [3, 4]) === kernel
end

@testset "blockinteractions: only the prepared indices use the prepared data" begin
    X = raviartthomas(meshsphere(0.5, 0.5))
    operator = Maxwell3D.singlelayer(; wavenumber=2π)
    kernel = H2Factory.buildinteractions(operator, X, X, BEAST.DoubleNumQStrat(2, 3))
    @test numfunctions(X) >= 14
    tolerance = 1e4 * eps(Float64)
    rows, columns = [5, 1, 3], [2, 7, 4, 9]

    # Duplicates would lose entries in BEAST's reduced assembly data: rejected.
    @test_throws ArgumentError H2Factory.blockinteractions(kernel, [1, 2, 1], columns)
    @test_throws ArgumentError H2Factory.blockinteractions(kernel, rows, [3, 3])
    @test_throws ArgumentError H2Factory.blockinteractions(kernel, nothing, [3, 3])

    prepared = H2Factory.blockinteractions(kernel, rows, columns)

    # A row against other columns: same length, shorter, longer and permuted.
    for other in ([11, 12, 13, 14], [2, 7, 4], [2, 7, 4, 9, 10], [7, 2, 4, 9])
        block = zeros(ComplexF64, 1, length(other))
        prepared(block, 5, other)
        @test block ≈ blockentries(kernel, [5], other) rtol = tolerance
    end

    # A column against other rows: same length, shorter, longer and permuted.
    for other in ([6, 8, 10], [5, 1], [5, 1, 3, 6], [1, 5, 3])
        block = zeros(ComplexF64, length(other), 1)
        prepared(block, other, 2)
        @test block ≈ blockentries(kernel, other, [2]) rtol = tolerance
    end

    # The prepared indices are a copy: changing the caller's vector afterwards does not
    # make the prepared data apply to the new indices.
    columns[1] = 11
    block = zeros(ComplexF64, 1, length(columns))
    prepared(block, 5, columns)
    @test block ≈ blockentries(kernel, [5], columns) rtol = tolerance
end

# Functions in `fns` and `pos`, with a `subset` that returns the space itself rather than a
# copy. No BEAST space does this; it stands for one that would.
struct SharedSubsetSpace
    fns::Vector{Int}
    pos::Vector{Int}
end
BEAST.subset(space::SharedSubsetSpace, indices) = space

@testset "blockinteractions: spaces whose functions cannot be prepared" begin
    # Single values are evaluated by overwriting the function of a one-function subset.
    extension = Base.get_extension(H2Factory, :H2BEAST)
    mesh = meshsphere(0.5, 0.5)
    composed = BEAST._BasisTimes(
        lagrangecxd0(mesh), BEAST.FunctionWrapper{Float64}(x -> 2.0 + x[1])
    )
    operator = Helmholtz3D.singlelayer(; wavenumber=2π)
    @test numfunctions(composed) >= 10
    original = deepcopy(composed.el1)

    # A composed basis has no `fns` of its own: rejected on either side, and the space keeps
    # its functions.
    kernel = H2Factory.buildinteractions(
        operator, composed, composed, BEAST.DoubleNumQStrat(2, 3)
    )
    for (rows, columns) in (([1, 2], [5, 6, 7]), ([1, 2], nothing), (nothing, [5, 6, 7]))
        @test_throws ArgumentError H2Factory.blockinteractions(kernel, rows, columns)
    end
    @test composed.el1.fns == original.fns
    @test composed.el1.pos == original.pos

    # A `subset` that shares `fns` and `pos` would let a single value overwrite the space.
    shared = SharedSubsetSpace([1, 2, 3], [4, 5, 6])
    @test_throws ArgumentError extension._scratchsubset(shared, "test")
    @test shared.fns == [1, 2, 3] && shared.pos == [4, 5, 6]

    # BEAST's own spaces copy: the scratch space does not alias the original.
    X = raviartthomas(mesh)
    scratch = extension._scratchsubset(X, "test")
    @test !Base.mightalias(scratch.fns, X.fns)
    @test !Base.mightalias(scratch.pos, X.pos)
end

@testset "blockinteractions for BEAST interactions (2D)" begin
    line = meshsegment(1.0, 0.05)
    testspace = lagrangec0d1(line)
    trialspace = lagrangec0d1(translate(line, [0.0, 2.0]))
    farquadrature = BEAST.DoubleNumQStrat(3, 4)
    extension = Base.get_extension(H2Factory, :H2BEAST)
    rows, columns = collect(2:6), collect(8:15)

    for operator in (
        Helmholtz2D.singlelayer(; wavenumber=2π),
        Helmholtz2D.doublelayer(; wavenumber=2π),
        Helmholtz2D.hypersingular(; wavenumber=2π),
    )
        kernel = H2Factory.buildinteractions(operator, testspace, trialspace, farquadrature)
        prepared = H2Factory.blockinteractions(kernel, rows, columns)
        @test prepared isa extension.BEASTBlockInteractions
        testlocalsampling(prepared, kernel, rows, columns, [1, 7], [1, 16])
    end
end

# The dense matrix of a block-sparse near matrix, one column at a time. Blocks are disjoint,
# so each entry of a column comes from one block, whatever order the blocks are stored in.
function densecolumns(A)
    M = zeros(eltype(A), size(A))
    e = zeros(eltype(A), size(A, 2))
    for j in axes(M, 2)
        e[j] = 1
        M[:, j] = A * e
        e[j] = 0
    end
    return M
end

@testset "One BEAST block assembler shared by all tasks" begin
    # Every task evaluates its blocks through the same `BEAST.blockassembler`. Blocks are
    # evaluated independently, so the scheduler must not change a single entry; a race in
    # the shared assembler would show up as differences far below the tolerance of the
    # comparisons against BEAST. Only threaded runs (`JULIA_NUM_THREADS > 1`) can catch one.
    #
    # The entries are compared, not products: H2Trees returns the near blocks in an order
    # that varies between calls in a threaded run, and a block-sparse product sums the
    # blocks in their stored order, so products of two assemblies differ in the last bits
    # even with a serial scheduler.
    X = raviartthomas(meshsphere(1.0, 0.2))
    operator = Maxwell3D.singlelayer(; wavenumber=2π)
    quadrature = BEAST.DoubleNumWiltonSauterQStrat(1, 1, 1, 1, 1, 1, 1, 1)
    tree = buildtree(X; builder=TwoNTreeBuilder(; minhalfsize=0.2, minvalues=0))
    interaction = H2Factory.InteractionStrategy()
    schedulers = (
        StaticScheduler(),
        DynamicScheduler(),
        DynamicScheduler(; ntasks=4 * Threads.nthreads()),
        GreedyScheduler(),
    )

    for galerkinsymmetric in (false, true)
        function assemble(format, scheduler)
            strategy = H2Factory.AssemblyStrategy(
                quadrature, format; scheduler=scheduler, galerkinsymmetric=galerkinsymmetric
            )
            return H2Factory.assemblenearinteractions(
                operator, X, X, tree, strategy, interaction
            )
        end

        serial = assemble(H2Factory.SparseFormat(), SerialScheduler())
        @test nnz(serial) > 0
        serialblock = densecolumns(
            assemble(H2Factory.BlockSparseFormat(), SerialScheduler())
        )
        @test serialblock == Matrix(serial)
        for scheduler in schedulers
            @test assemble(H2Factory.SparseFormat(), scheduler) == serial
            @test densecolumns(assemble(H2Factory.BlockSparseFormat(), scheduler)) ==
                serialblock
        end
    end
end

end # module TestBEASTInteractions
