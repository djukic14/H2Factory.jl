module TestH2BlockSparseSmoke

using Test
using LinearAlgebra
using BEAST, CompScienceMeshes, BlockSparseMatrices
using H2Factory
using H2Trees
using OhMyThreads: SerialScheduler, DynamicScheduler

# `BlockSparseFormat` builds its matrix in the H2BlockSparse extension, which needs only
# BlockSparseMatrices. Deeper numerical coverage against the sparse format lives in
# `test/nearinteractions/test_nearinteractions.jl`.

@testset "BlockSparseFormat with a point kernel" begin
    testpoints = collect(range(0.0, 1.0; length=6))
    trialpoints = collect(range(0.5, 2.0; length=4))
    kernel = H2Factory.PointInteractions{Float64}(
        (x, y) -> 1 / (1 + abs(x - y)), testpoints, trialpoints
    )
    rows = [[1, 2, 3], [4, 5, 6]]
    columns = [[1, 2], [3, 4]]
    reference = zeros(6, 4)
    for (r, c) in zip(rows, columns)
        reference[r, c] .= [
            1 / (1 + abs(x - y)) for x in testpoints[r], y in trialpoints[c]
        ]
    end

    for format in (
        H2Factory.BlockSparseFormat(),
        H2Factory.BlockSparseFormat(; scheduler=DynamicScheduler()),
    )
        A = H2Factory.assembleblocks(kernel, rows, columns, format, DynamicScheduler())
        @test A isa BlockSparseMatrix
        @test size(A) == (6, 4)
        x = randn(4)
        @test A * x ≈ reference * x
        y = randn(6)
        @test transpose(A) * y ≈ transpose(reference) * y
    end
end

@testset "BlockSparseFormat without near blocks" begin
    # An empty block list must not reach the coloring of a non-serial scheduler.
    kernel = H2Factory.DummyInteractions{ComplexF64}(5, 3)
    strategy = H2Factory.AssemblyStrategy(
        H2Factory.DummyEvaluation(),
        H2Factory.BlockSparseFormat(; scheduler=DynamicScheduler()),
    )
    A = H2Factory.assemblenearinteractions(
        kernel, nothing, strategy, H2Factory.InteractionStrategy()
    )
    @test A isa BlockSparseMatrix
    @test size(A) == (5, 3)
    @test A * ones(ComplexF64, 3) == zeros(ComplexF64, 5)
end

@testset "BlockSparseFormat: symmetric assembly" begin
    # Entries that are not symmetric, so the test sees which triangle was evaluated.
    f(x, y) = x + 2y
    points = collect(1.0:7.0)
    kernel = H2Factory.PointInteractions{Float64}(f, points, points)
    selfvalues = [[1, 2, 3], [4, 5], [6, 7]]
    rows = [[4, 5], [6, 7]]
    columns = [[1, 2, 3], [1, 2, 3, 4, 5]]

    reference = zeros(7, 7)
    for leaf in selfvalues, (c, j) in enumerate(leaf), (r, i) in enumerate(leaf)
        reference[i, j] = r >= c ? f(points[i], points[j]) : f(points[j], points[i])
    end
    for (blockrows, blockcolumns) in zip(rows, columns), j in blockcolumns, i in blockrows
        reference[i, j] = reference[j, i] = f(points[i], points[j])
    end

    for format in (
        H2Factory.BlockSparseFormat(),
        H2Factory.BlockSparseFormat(; scheduler=DynamicScheduler()),
    )
        A = H2Factory.assemblesymmetricnearblocks(
            kernel, selfvalues, rows, columns, format, DynamicScheduler()
        )
        @test A isa SymmetricBlockMatrix
        @test size(A) == (7, 7)
        x = randn(7)
        @test A * x ≈ reference * x
        @test transpose(A) * x ≈ reference * x
        @test adjoint(A) * x ≈ reference * x
    end

    # Without off-diagonal blocks: block diagonal, which `SymmetricBlockMatrix` cannot
    # color.
    A = H2Factory.assemblesymmetricnearblocks(
        kernel,
        selfvalues,
        Vector{Int}[],
        Vector{Int}[],
        H2Factory.BlockSparseFormat(; scheduler=DynamicScheduler()),
        SerialScheduler(),
    )
    @test A isa BlockSparseMatrix
    blockdiagonal = zeros(7, 7)
    for leaf in selfvalues
        blockdiagonal[leaf, leaf] .= reference[leaf, leaf]
    end
    x = randn(7)
    @test A * x ≈ blockdiagonal * x
end

@testset "BlockSparseFormat with a BEAST operator" begin
    λ = 1.0
    κ = 2 * π / λ
    X = raviartthomas(meshsphere(0.5 * λ, λ / 3))
    op = Maxwell3D.singlelayer(; wavenumber=κ)
    quadstrat = BEAST.DoubleNumWiltonSauterQStrat(1, 1, 1, 1, 1, 1, 1, 1)
    tree = buildtree(X; builder=TwoNTreeBuilder(; minhalfsize=λ / 3, minvalues=0))
    interaction = H2Factory.InteractionStrategy()

    blockstrategy = H2Factory.AssemblyStrategy(quadstrat, H2Factory.BlockSparseFormat())
    sparsestrategy = H2Factory.AssemblyStrategy(quadstrat, H2Factory.SparseFormat())
    A_block = H2Factory.assemblenearinteractions(op, X, X, tree, blockstrategy, interaction)
    A_sparse = H2Factory.assemblenearinteractions(
        op, X, X, tree, sparsestrategy, interaction
    )

    @test A_block isa BlockSparseMatrix
    @test size(A_block) == (numfunctions(X), numfunctions(X))
    x = randn(ComplexF64, numfunctions(X))
    @test norm(A_block * x - A_sparse * x) / norm(A_sparse * x) < 1e-13
end

@testset "BlockSparseFormat: wrong arguments are a MethodError" begin
    # With BlockSparseMatrices loaded, a call that matches no method of the extension is a
    # `MethodError`, not the message about a missing package.
    format = H2Factory.BlockSparseFormat()
    @test Base.get_extension(H2Factory, :H2BlockSparse) !== nothing
    @test_throws MethodError format([zeros(2, 2)], [[1, 2]], [[1, 2]], (2, 2, 2))
    @test_throws MethodError format(1, 2)
end

@testset "BlockSparseFormat without BlockSparseMatrices" begin
    # A separate process, since this one has BlockSparseMatrices loaded.
    script = """
    using H2Factory
    Base.get_extension(H2Factory, :H2BlockSparse) === nothing || error("extension loaded")
    try
        H2Factory.BlockSparseFormat()([zeros(1, 1)], [[1]], [[1]], (1, 1))
    catch exception
        print(sprint(showerror, exception))
    end
    """
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    message = read(command, String)
    @test occursin("BlockSparseFormat needs the BlockSparseMatrices package", message)
end

end # module TestH2BlockSparseSmoke
