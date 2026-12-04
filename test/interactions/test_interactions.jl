module TestInteractions

using Test
using SparseArrays
using StaticArrays
using LinearAlgebra: norm
using H2Factory
using OhMyThreads: SerialScheduler, StaticScheduler, DynamicScheduler

# Interactions and block assembly need no mesh, no quadrature and no BEAST: a point
# kernel and hand-made blocks pin the format and scheduling against a dense reference.

struct InverseDistance end
(::InverseDistance)(x, y) = 1 / (1 + abs(x - y))

const TESTPOINTS = collect(range(0.0, 1.0; length=7))
const TRIALPOINTS = collect(range(0.5, 2.0; length=5))
const DENSE = [InverseDistance()(x, y) for x in TESTPOINTS, y in TRIALPOINTS]

# Disjoint blocks covering part of the matrix, including a single row and a single column.
const ROWS = [[1, 2, 3], [4], [5, 6, 7], [2, 3]]
const COLUMNS = [[1, 2], [3, 4, 5], [1], [5]]

function blockreference()
    reference = zeros(size(DENSE))
    for (rows, columns) in zip(ROWS, COLUMNS)
        reference[rows, columns] .= DENSE[rows, columns]
    end
    return reference
end

function pointkernel()
    return H2Factory.PointInteractions{Float64}(InverseDistance(), TESTPOINTS, TRIALPOINTS)
end

@testset "PointInteractions" begin
    kernel = pointkernel()

    @test kernel isa H2Factory.AbstractInteractions{Float64}
    @test size(kernel) == (7, 5)
    @test size(kernel, 1) == 7
    @test eltype(kernel) == Float64

    block = zeros(3, 2)
    kernel(block, [1, 2, 3], [4, 5])
    @test block == DENSE[1:3, 4:5]

    # Blocks are added to, not overwritten.
    kernel(block, [1, 2, 3], [4, 5])
    @test block == 2 * DENSE[1:3, 4:5]

    # Single indices behave like one-element collections.
    entry = zeros(1, 1)
    kernel(entry, 6, 2)
    @test entry[1, 1] == DENSE[6, 2]
end

# A point operator: callable on two points, with its scalar type as `eltype`.
struct PointDistance end
(::PointDistance)(x, y) = ComplexF64(1 / (1 + norm(x - y)))
Base.eltype(::PointDistance) = ComplexF64

@testset "buildinteractions for point collections" begin
    testpoints = [SVector(x, 0.0, 0.0) for x in TESTPOINTS]
    trialpoints = [SVector(0.0, y, 1.0) for y in TRIALPOINTS]
    operator = PointDistance()

    kernel = H2Factory.buildinteractions(operator, testpoints, trialpoints, nothing)
    @test kernel isa H2Factory.PointInteractions{ComplexF64}
    @test size(kernel) == (length(testpoints), length(trialpoints))

    block = zeros(ComplexF64, 2, 3)
    kernel(block, [4, 1], [5, 2, 3])
    @test block == [operator(testpoints[i], trialpoints[j]) for i in [4, 1], j in [5, 2, 3]]

    dummy = H2Factory.buildinteractions(
        operator, testpoints, trialpoints, H2Factory.DummyEvaluation()
    )
    @test dummy isa H2Factory.DummyInteractions{ComplexF64}
    @test size(dummy) == size(kernel)

    # Point kernels take `nothing` as evaluation: anything else is not silently ignored.
    @test_throws ErrorException H2Factory.buildinteractions(
        operator, testpoints, trialpoints, :quadstrat
    )
    @test H2Factory.defaultevaluation(operator, testpoints, trialpoints) === nothing

    # A functor states its scalar type: no warning.
    @test_logs H2Factory.buildinteractions(operator, testpoints, trialpoints, nothing)

    # A plain function has its scalar type inferred: no warning.
    distance(x, y) = norm(x - y)
    kernel = @test_logs H2Factory.buildinteractions(
        distance, testpoints, trialpoints, nothing
    )
    @test kernel isa H2Factory.PointInteractions{Float64}
    block = zeros(2, 2)
    kernel(block, [1, 3], [2, 5])
    @test block == [distance(testpoints[i], trialpoints[j]) for i in [1, 3], j in [2, 5]]

    # A dummy or random kernel needs no entry, so the function is never evaluated.
    calls = Ref(0)
    counted = (x, y) -> (calls[] += 1; norm(x - y))
    dummy = @test_logs H2Factory.buildinteractions(
        counted, testpoints, trialpoints, H2Factory.DummyEvaluation()
    )
    @test dummy isa H2Factory.DummyInteractions{Float64}
    random = @test_logs H2Factory.buildinteractions(
        counted, testpoints, trialpoints, H2Factory.RandomEvaluation()
    )
    @test random isa H2Factory.RandomInteractions{Float64}
    @test calls[] == 0

    # Without a concrete inferred type, the first entry gives it, with a warning.
    mixed(x, y) = x[1] > 0.5 ? 1.0 : 1
    @test !isconcretetype(Base.promote_op(mixed, eltype(testpoints), eltype(trialpoints)))
    kernel = @test_logs (:warn,) H2Factory.buildinteractions(
        mixed, testpoints, trialpoints, nothing
    )
    @test kernel isa H2Factory.PointInteractions{Int}

    random = H2Factory.buildinteractions(
        operator, testpoints, trialpoints, H2Factory.RandomEvaluation()
    )
    @test random isa H2Factory.RandomInteractions{ComplexF64}
    @test size(random) == size(kernel)
end

@testset "RandomInteractions" begin
    kernel = H2Factory.RandomInteractions{ComplexF32}(7, 5)
    @test kernel isa H2Factory.AbstractInteractions{ComplexF32}
    @test size(kernel) == (7, 5)
    @test eltype(kernel) == ComplexF32

    block = zeros(ComplexF32, 3, 2)
    kernel(block, [1, 4, 6], [2, 5])
    @test all(x -> isfinite(x) && !iszero(x), block)

    # Single indices behave like one-element collections.
    entry = zeros(ComplexF32, 1, 1)
    kernel(entry, 6, 2)
    @test !iszero(entry[1, 1])

    # Standard normal values: zero mean and unit variance. Uniform values from `rand` would
    # have mean 1/2 and variance 1/12. With 10^4 samples the standard error of the mean is
    # 0.01, so these bounds are 10 standard errors wide.
    samples = zeros(100, 100)
    H2Factory.RandomInteractions{Float64}(100, 100)(samples, 1:100, 1:100)
    mean = sum(samples) / length(samples)
    variance = sum(abs2, samples .- mean) / (length(samples) - 1)
    @test abs(mean) < 0.1
    @test abs(variance - 1) < 0.1

    # The blocks are evaluated: the stored pattern is that of the requested blocks.
    A = H2Factory.assembleblocks(
        H2Factory.RandomInteractions{Float64}(7, 5),
        ROWS,
        COLUMNS,
        H2Factory.SparseFormat(),
        DynamicScheduler(),
    )
    @test A isa SparseMatrixCSC{Float64,Int}
    @test nnz(A) == sum(length.(ROWS) .* length.(COLUMNS))
    @test (A .!= 0) == (blockreference() .!= 0)
end

@testset "SparseFormat with $(nameof(typeof(scheduler)))" for scheduler in (
    SerialScheduler(), StaticScheduler(), DynamicScheduler()
)
    kernel = pointkernel()
    format = H2Factory.SparseFormat()
    A = H2Factory.assembleblocks(kernel, ROWS, COLUMNS, format, scheduler)

    @test A isa SparseMatrixCSC{Float64,Int}
    @test size(A) == size(kernel)
    @test nnz(A) == sum(length.(ROWS) .* length.(COLUMNS))
    # Disjoint blocks: every stored entry is written once, so the result is exact.
    @test A == blockreference()
end

@testset "SparseFormat reports progress" begin
    A = H2Factory.assembleblocks(
        pointkernel(),
        ROWS,
        COLUMNS,
        H2Factory.SparseFormat(),
        SerialScheduler();
        verbose=true,
    )
    @test A == blockreference()
end

@testset "SparseFormat keeps the kernel's scalar type" begin
    kernel = H2Factory.PointInteractions{ComplexF32}(
        (x, y) -> ComplexF32(x - y), TESTPOINTS, TRIALPOINTS
    )
    A = H2Factory.assembleblocks(
        kernel, ROWS, COLUMNS, H2Factory.SparseFormat(), SerialScheduler()
    )
    @test eltype(A) == ComplexF32
end

# Interactions that implement only `size`.
struct SizeOnlyKernelMatrix <: H2Factory.AbstractInteractions{Float64} end
Base.size(::SizeOnlyKernelMatrix) = (2, 2)

@testset "AbstractInteractions protocol" begin
    @test eltype(H2Factory.PointInteractions{ComplexF32}) == ComplexF32

    # A missing block method names the protocol instead of failing silently.
    @test_throws ErrorException SizeOnlyKernelMatrix()(zeros(1, 1), 1, 1)

    # No permissive default for unknown kernel families.
    @test_throws ErrorException H2Factory.buildinteractions(
        :operator, :testspace, :trialspace, :evaluation
    )

    kernel = pointkernel()
    @test H2Factory.blockinteractions(kernel, [1, 2], [3]) === kernel
end

@testset "AssemblyStrategy" begin
    strategy = H2Factory.AssemblyStrategy(:evaluation, H2Factory.SparseFormat())
    @test strategy isa H2Factory.AbstractAssemblyStrategy
    @test H2Factory.evaluation(strategy) === :evaluation
    @test H2Factory.format(strategy) === H2Factory.SparseFormat()
    @test H2Factory.scheduler(strategy) isa DynamicScheduler

    strategy = H2Factory.AssemblyStrategy(
        :evaluation, H2Factory.SparseFormat(); scheduler=SerialScheduler()
    )
    @test H2Factory.scheduler(strategy) isa SerialScheduler

    # Symmetric assembly is opt-in, in every constructor form.
    @test !H2Factory.galerkinsymmetric(strategy)
    @test !H2Factory.galerkinsymmetric(
        H2Factory.AssemblyStrategy(:evaluation, H2Factory.SparseFormat(), SerialScheduler())
    )
    @test H2Factory.galerkinsymmetric(
        H2Factory.AssemblyStrategy(
            :evaluation, H2Factory.SparseFormat(); galerkinsymmetric=true
        ),
    )
    @test H2Factory.galerkinsymmetric(
        H2Factory.AssemblyStrategy(
            :evaluation, H2Factory.SparseFormat(), SerialScheduler(), true
        ),
    )
end

# Entries that are NOT symmetric, so a test sees which triangle was evaluated and which was
# mirrored. Symmetric assembly is told they are; it must keep the evaluated lower triangle.
struct LowerTriangleProbe end
(::LowerTriangleProbe)(x, y) = x + 2y

const SYMMETRICPOINTS = collect(1.0:7.0)
# Three leaves; leaf 3 is near leaves 1 and 2, leaf 2 near leaf 1.
const SELFVALUES = [[1, 2, 3], [4, 5], [6, 7]]
const LOWERROWS = [[4, 5], [6, 7]]
const LOWERCOLUMNS = [[1, 2, 3], [1, 2, 3, 4, 5]]

function symmetricreference()
    f(i, j) = LowerTriangleProbe()(SYMMETRICPOINTS[i], SYMMETRICPOINTS[j])
    S = zeros(7, 7)
    for leaf in SELFVALUES, (c, j) in enumerate(leaf), (r, i) in enumerate(leaf)
        S[i, j] = r >= c ? f(i, j) : f(j, i)
    end
    for (rows, columns) in zip(LOWERROWS, LOWERCOLUMNS), j in columns, i in rows
        S[i, j] = f(i, j)
        S[j, i] = f(i, j)
    end
    return S
end

function symmetricprobekernel()
    return H2Factory.PointInteractions{Float64}(
        LowerTriangleProbe(), SYMMETRICPOINTS, SYMMETRICPOINTS
    )
end

@testset "SparseFormat: symmetric assembly keeps the lower triangle" begin
    reference = symmetricreference()
    @test reference == transpose(reference)
    @test reference !=
        [LowerTriangleProbe()(x, y) for x in SYMMETRICPOINTS, y in SYMMETRICPOINTS]

    for scheduler in (SerialScheduler(), DynamicScheduler())
        A = H2Factory.assemblesymmetricnearblocks(
            symmetricprobekernel(),
            SELFVALUES,
            LOWERROWS,
            LOWERCOLUMNS,
            H2Factory.SparseFormat(),
            scheduler,
        )
        @test A isa SparseMatrixCSC{Float64,Int}
        @test A == reference
        @test nnz(A) == count(!iszero, reference)
    end

    # Only self blocks: nothing to mirror between leaves.
    A = H2Factory.assemblesymmetricnearblocks(
        symmetricprobekernel(),
        SELFVALUES,
        Vector{Int}[],
        Vector{Int}[],
        H2Factory.SparseFormat(),
        SerialScheduler(),
    )
    selfonly = zeros(7, 7)
    for leaf in SELFVALUES
        selfonly[leaf, leaf] .= reference[leaf, leaf]
    end
    @test A == selfonly
end

@testset "Symmetric assembly is opt-in and needs symmetric entries" begin
    @test !H2Factory.symmetricentries(pointkernel())
    @test !H2Factory.symmetricentries(H2Factory.DummyInteractions{Float64}(3, 3))

    # Without symmetric entries the strategy's consent changes nothing, and the tree is not
    # even inspected: `nothing` as the tree.
    kernel = H2Factory.DummyInteractions{Float64}(3, 3)
    strategy = H2Factory.AssemblyStrategy(
        H2Factory.DummyEvaluation(), H2Factory.SparseFormat(); galerkinsymmetric=true
    )
    A = H2Factory.assemblenearinteractions(
        kernel, nothing, strategy, H2Factory.InteractionStrategy()
    )
    @test A == spzeros(3, 3)
end

# Deliberately different field names from `AssemblyStrategy`'s, so the default accessors
# cannot satisfy it: a direct field read would fail here.
struct RenamedFieldAssemblyStrategy{D,S,C} <: H2Factory.AbstractAssemblyStrategy
    data::D
    store::S
    tasks::C
end
H2Factory.evaluation(s::RenamedFieldAssemblyStrategy) = s.data
H2Factory.format(s::RenamedFieldAssemblyStrategy) = s.store
H2Factory.scheduler(s::RenamedFieldAssemblyStrategy) = s.tasks

@testset "AbstractAssemblyStrategy: assembly reads the accessors" begin
    # A strategy without the field does not use symmetry.
    @test !H2Factory.galerkinsymmetric(
        RenamedFieldAssemblyStrategy(nothing, nothing, nothing)
    )
    kernel = H2Factory.DummyInteractions{Float64}(3, 2)
    strategy = RenamedFieldAssemblyStrategy(
        H2Factory.DummyEvaluation(), H2Factory.SparseFormat(), SerialScheduler()
    )
    A = H2Factory.assemblenearinteractions(
        kernel, nothing, strategy, H2Factory.InteractionStrategy()
    )
    @test A == spzeros(3, 2)
end

@testset "DummyInteractions walk no tree" begin
    kernel = H2Factory.DummyInteractions{ComplexF64}(4, 3)
    @test size(kernel) == (4, 3)
    @test eltype(kernel) == ComplexF64

    # `nothing` as the tree: any traversal would fail.
    rows, columns = H2Factory.nearvalues(kernel, nothing, H2Factory.InteractionStrategy())
    @test isempty(rows) && isempty(columns)

    A = H2Factory.assemblenearinteractions(
        kernel,
        nothing,
        H2Factory.AssemblyStrategy(H2Factory.DummyEvaluation(), H2Factory.SparseFormat()),
        H2Factory.InteractionStrategy(),
    )
    @test A isa SparseMatrixCSC{ComplexF64,Int}
    @test A == spzeros(ComplexF64, 4, 3)
end

end # module TestInteractions
