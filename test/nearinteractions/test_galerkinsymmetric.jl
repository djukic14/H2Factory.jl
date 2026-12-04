module TestGalerkinSymmetricNearInteractions

using Test
using SparseArrays, LinearAlgebra
using BEAST, CompScienceMeshes, BlockSparseMatrices
using H2Factory
using H2Trees

# Galerkin-symmetric near assembly: one triangle of near blocks is evaluated and mirrored.
# BEAST's entries are symmetric only up to quadrature error, which is what lets these tests
# see which triangle was kept.

const MESH = meshsphere(1.0, 0.2)
const X = raviartthomas(MESH)
const Y = raviartthomas(meshsphere(1.0, 0.3))
const BUILDER = TwoNTreeBuilder(; minhalfsize=0.2, minvalues=0)
# Accurate enough that the asymmetry of the evaluated entries is small (about 1e-3).
const QUADSTRAT = BEAST.DoubleNumWiltonSauterQStrat(2, 3, 2, 3, 4, 4, 4, 4)
const INTERACTION = H2Factory.InteractionStrategy()

strategy(format; galerkinsymmetric) =
    H2Factory.AssemblyStrategy(QUADSTRAT, format; galerkinsymmetric=galerkinsymmetric)

function assemble(
    operator, testspace, trialspace, tree, format; galerkinsymmetric, verbose=false
)
    return H2Factory.assemblenearinteractions(
        operator,
        testspace,
        trialspace,
        tree,
        strategy(format; galerkinsymmetric=galerkinsymmetric),
        INTERACTION;
        verbose=verbose,
    )
end

# An interaction strategy whose near criterion is the default one, restricted to one
# direction: near pairs that are not symmetric.
struct OneSidedInteractionStrategy <: H2Factory.AbstractInteractionStrategy end

function H2Factory.nearcriterion(::OneSidedInteractionStrategy)
    return function (tree)
        isnear = H2Factory.nearcriterion(INTERACTION)(tree)
        return (tree, a, b) -> isnear(tree, a, b) && a <= b
    end
end

# A format with only the full assembly: a dense matrix.
struct DenseFormat <: H2Factory.AbstractFormat end

function H2Factory.assembleblocks(
    interactions, testvalues, trialvalues, ::DenseFormat, scheduler; verbose=false
)
    return Matrix(
        H2Factory.assembleblocks(
            interactions, testvalues, trialvalues, H2Factory.SparseFormat(), scheduler
        ),
    )
end

@testset "symmetricentries of BEAST interactions" begin
    singlelayer = Maxwell3D.singlelayer(; wavenumber=2π)
    @test H2Factory.symmetricentries(
        H2Factory.buildinteractions(singlelayer, X, X, QUADSTRAT)
    )
    @test H2Factory.symmetricentries(
        H2Factory.buildinteractions(Maxwell3D.doublelayer(; wavenumber=2π), X, X, QUADSTRAT)
    )
    # Different spaces, or an equal space that is another object: no symmetry is assumed.
    @test !H2Factory.symmetricentries(
        H2Factory.buildinteractions(singlelayer, X, Y, QUADSTRAT)
    )
    @test !H2Factory.symmetricentries(
        H2Factory.buildinteractions(singlelayer, X, raviartthomas(MESH), QUADSTRAT)
    )
    # An operator not declared Galerkin symmetric.
    L = lagrangec0d1(MESH)
    @test !H2Factory.symmetricentries(
        H2Factory.buildinteractions(
            Helmholtz3D.doublelayer(; wavenumber=2π), L, L, QUADSTRAT
        ),
    )
end

@testset "Galerkin-symmetric assembly of $(nameof(typeof(operator)))" for operator in (
    Maxwell3D.singlelayer(; wavenumber=2π), Maxwell3D.doublelayer(; wavenumber=2π)
)
    tree = buildtree(X; builder=BUILDER)

    # Precondition: the tree has off-diagonal near blocks, so mirroring is exercised.
    selfvalues, rows, columns = H2Factory.symmetricnearvalues(tree, INTERACTION)
    @test length(selfvalues) > 1
    @test !isempty(rows)
    # Leaves are numbered by their smallest value, whatever order H2Trees returns them in.
    @test issorted(selfvalues; by=minimum)

    full = assemble(operator, X, X, tree, H2Factory.SparseFormat(); galerkinsymmetric=false)
    symmetric = assemble(
        operator, X, X, tree, H2Factory.SparseFormat(); galerkinsymmetric=true
    )

    # The declaration is plausible: the evaluated entries are symmetric up to quadrature
    # error. A wrong declaration (e.g. an antisymmetric operator) would give O(1) here.
    asymmetry = norm(full - transpose(full))
    @test asymmetry / norm(full) < 1e-2

    @test symmetric isa SparseMatrixCSC{ComplexF64,Int}
    @test symmetric == transpose(symmetric)
    @test findnz(symmetric)[1:2] == findnz(full)[1:2]
    # Each entry is either the evaluated one or its mirror image, so the result differs from
    # full assembly by at most the asymmetry of the evaluated entries.
    @test norm(symmetric - full) <= asymmetry * (1 + 1e-10)

    # Off-diagonal entries of the kept triangle are the evaluated ones.
    leafof = zeros(Int, size(full, 1))
    for (leaf, values) in enumerate(selfvalues), value in values
        leafof[value] = leaf
    end
    I, J, V = findnz(full)
    kept = [leafof[i] > leafof[j] for (i, j) in zip(I, J)]
    @test any(kept)
    @test [symmetric[i, j] for (i, j) in zip(I[kept], J[kept])] ≈ V[kept] rtol = 1e-12

    # The same matrix on every call, also when H2Trees returns leaves in another order.
    @test assemble(
        operator, X, X, tree, H2Factory.SparseFormat(); galerkinsymmetric=true
    ) == symmetric

    block = assemble(
        operator, X, X, tree, H2Factory.BlockSparseFormat(); galerkinsymmetric=true
    )
    @test block isa SymmetricBlockMatrix
    x = randn(ComplexF64, size(full, 2))
    reference = symmetric * x
    @test norm(block * x - reference) / norm(reference) < 1e-12
    @test norm(transpose(block) * x - reference) / norm(reference) < 1e-12
    @test norm(adjoint(block) * x - adjoint(symmetric) * x) / norm(reference) < 1e-12
end

@testset "Galerkin-symmetric assembly falls back to full assembly" begin
    singlelayer = Maxwell3D.singlelayer(; wavenumber=2π)

    # A block tree has separate test and trial partitions: assembled in full.
    blocktree = buildtree(X, X; builder=BlockTreeBuilder(; test=BUILDER, trial=BUILDER))
    full = assemble(
        singlelayer, X, X, blocktree, H2Factory.SparseFormat(); galerkinsymmetric=false
    )
    @test assemble(
        singlelayer, X, X, blocktree, H2Factory.SparseFormat(); galerkinsymmetric=true
    ) == full
    @test full != transpose(full)
    # Silent by default; `verbose` says why the symmetry was not used.
    @test_logs assemble(
        singlelayer, X, X, blocktree, H2Factory.SparseFormat(); galerkinsymmetric=true
    )
    @test_logs (:info, r"not used: a block tree") match_mode = :any assemble(
        singlelayer,
        X,
        X,
        blocktree,
        H2Factory.SparseFormat();
        galerkinsymmetric=true,
        verbose=true,
    )

    # Petrov-Galerkin: no symmetric entries.
    petrovtree = buildtree(X, Y; builder=BlockTreeBuilder(; test=BUILDER, trial=BUILDER))
    @test assemble(
        singlelayer, X, Y, petrovtree, H2Factory.SparseFormat(); galerkinsymmetric=true
    ) == assemble(
        singlelayer, X, Y, petrovtree, H2Factory.SparseFormat(); galerkinsymmetric=false
    )

    # An operator not declared Galerkin symmetric, on a single tree.
    L = lagrangec0d1(MESH)
    doublelayer = Helmholtz3D.doublelayer(; wavenumber=2π)
    tree = buildtree(L; builder=BUILDER)
    full = assemble(
        doublelayer, L, L, tree, H2Factory.SparseFormat(); galerkinsymmetric=false
    )
    @test assemble(
        doublelayer, L, L, tree, H2Factory.SparseFormat(); galerkinsymmetric=true
    ) == full
    @test full != transpose(full)
    @test_logs (:info, r"not used: the interactions are not symmetric") match_mode = :any assemble(
        doublelayer,
        L,
        L,
        tree,
        H2Factory.SparseFormat();
        galerkinsymmetric=true,
        verbose=true,
    )

    # Petrov-Galerkin is reported as not symmetric; a request that applies is not reported.
    singletree = buildtree(X; builder=BUILDER)
    @test_logs (:info, r"not used: the interactions are not symmetric") match_mode = :any assemble(
        singlelayer,
        X,
        Y,
        petrovtree,
        H2Factory.SparseFormat();
        galerkinsymmetric=true,
        verbose=true,
    )
    logs = Test.collect_test_logs() do
        assemble(
            singlelayer,
            X,
            X,
            singletree,
            H2Factory.SparseFormat();
            galerkinsymmetric=true,
            verbose=true,
        )
    end[1]
    @test !any(log -> occursin("not used", string(log.message)), logs)
end

@testset "A format without Galerkin-symmetric support raises an error" begin
    singlelayer = Maxwell3D.singlelayer(; wavenumber=2π)
    tree = buildtree(X; builder=BUILDER)

    # Full assembly works with the format.
    full = assemble(singlelayer, X, X, tree, DenseFormat(); galerkinsymmetric=false)
    @test full isa Matrix{ComplexF64}
    @test full == Matrix(
        assemble(singlelayer, X, X, tree, H2Factory.SparseFormat(); galerkinsymmetric=false)
    )

    # The symmetric request applies, so it fails with a message naming the method to add,
    # rather than a `MethodError` or a silent fall back.
    @test_throws r"not implemented for the format .*DenseFormat.*assemblesymmetricnearblocks" assemble(
        singlelayer, X, X, tree, DenseFormat(); galerkinsymmetric=true
    )
end

@testset "Galerkin-symmetric assembly rejects an asymmetric near criterion" begin
    tree = buildtree(X; builder=BUILDER)
    # Near in one direction only: mirroring would add entries the far field also covers.
    onesided = OneSidedInteractionStrategy()
    @test_throws ErrorException H2Factory.symmetricnearvalues(tree, onesided)
    @test_throws ErrorException H2Factory.assemblenearinteractions(
        Maxwell3D.singlelayer(; wavenumber=2π),
        X,
        X,
        tree,
        strategy(H2Factory.SparseFormat(); galerkinsymmetric=true),
        onesided,
    )
end

# Symmetric assembly agrees with full assembly: the same pattern, a symmetric matrix, and
# entries that differ from the full ones by at most the asymmetry of the evaluated entries.
function testagreeswithfull(symmetric, full)
    asymmetry = norm(full - transpose(full))
    @test asymmetry / norm(full) < 1e-2
    @test symmetric == transpose(symmetric)
    @test findnz(symmetric)[1:2] == findnz(full)[1:2]
    @test norm(symmetric - full) <= asymmetry * (1 + 1e-10)
end

# Splits a ball-tree node at the median of its longest axis, so the test needs no
# clustering package.
function axissplitter(points, values, numsplits)
    coordinates = [points[value] for value in values]
    lower = reduce((a, b) -> min.(a, b), coordinates)
    upper = reduce((a, b) -> max.(a, b), coordinates)
    axis = argmax(upper - lower)
    sorted = values[sortperm([point[axis] for point in coordinates])]
    partitions = [
        collect(part) for
        part in Iterators.partition(sorted, cld(length(sorted), numsplits))
    ]
    centers = [sum(points[value] for value in part) / length(part) for part in partitions]
    radii = [
        maximum(norm(points[value] - center) for value in part) for
        (part, center) in zip(partitions, centers)
    ]
    return partitions, centers, radii
end

@testset "Galerkin-symmetric assembly on a ball tree" begin
    # A ball tree has another near criterion and leaves of another shape than a TwoNTree.
    singlelayer = Maxwell3D.singlelayer(; wavenumber=2π)
    builder = BoundingBallTreeBuilder(; splitter=axissplitter, numsplits=2, minvalues=40)
    # H2Trees builds ball trees of BEAST spaces only through its clustering extensions; the
    # tree of the function positions has the same values.
    tree = buildtree(BEAST.positions(X); builder=builder)
    @test tree isa H2Trees.BoundingBallTree
    @test H2Trees.numberofvalues(tree) == numfunctions(X)

    selfvalues, rows, _ = H2Factory.symmetricnearvalues(tree, INTERACTION)
    @test length(selfvalues) > 1
    @test !isempty(rows)

    full = assemble(
        singlelayer, X, X, tree, H2Factory.SparseFormat(); galerkinsymmetric=false
    )
    symmetric = assemble(
        singlelayer, X, X, tree, H2Factory.SparseFormat(); galerkinsymmetric=true
    )
    testagreeswithfull(symmetric, full)

    block = assemble(
        singlelayer, X, X, tree, H2Factory.BlockSparseFormat(); galerkinsymmetric=true
    )
    @test block isa SymmetricBlockMatrix
    x = randn(ComplexF64, size(full, 2))
    @test norm(block * x - symmetric * x) / norm(symmetric * x) < 1e-12
end

# A map that only holds near interactions, to apply them through `nearmul`.
struct NearOnlyMap{T,N,TREE,ISNEAR} <: H2Factory.GalerkinH2Map{T}
    nearinteractions::N
    tree::TREE
    isnear::ISNEAR
    function NearOnlyMap(
        nearinteractions::N, tree::TREE, isnear::ISNEAR
    ) where {N,TREE,ISNEAR}
        return new{eltype(N),N,TREE,ISNEAR}(nearinteractions, tree, isnear)
    end
end

@testset "nearmul with a SymmetricBlockMatrix" begin
    singlelayer = Maxwell3D.singlelayer(; wavenumber=2π)
    tree = buildtree(X; builder=BUILDER)
    isnear = H2Factory.nearcriterion(INTERACTION)(tree)
    symmetric = assemble(
        singlelayer, X, X, tree, H2Factory.SparseFormat(); galerkinsymmetric=true
    )
    block = assemble(
        singlelayer, X, X, tree, H2Factory.BlockSparseFormat(); galerkinsymmetric=true
    )
    @test block isa SymmetricBlockMatrix
    map = NearOnlyMap(block, tree, isnear)
    @test eltype(map) == ComplexF64

    x = randn(ComplexF64, size(symmetric, 2))
    relativeerror(a, b) = norm(a - b) / norm(b)
    @test relativeerror(H2Factory.nearmul(map, x), symmetric * x) < 1e-12
    @test relativeerror(H2Factory.nearmul(transpose(map), x), transpose(symmetric) * x) <
        1e-12
    @test relativeerror(H2Factory.nearmul(adjoint(map), x), adjoint(symmetric) * x) < 1e-12

    y = randn(ComplexF64, size(symmetric, 1))
    α, β = randn(ComplexF64), randn(ComplexF64)
    expected = α * (symmetric * x) + β * y
    @test relativeerror(H2Factory.nearmul!(copy(y), map, x, α, β), expected) < 1e-12
    expected = α * (adjoint(symmetric) * x) + β * y
    @test relativeerror(H2Factory.nearmul!(copy(y), adjoint(map), x, α, β), expected) <
        1e-12
end

@testset "Galerkin-symmetric assembly stores an explicit scalar type" begin
    singlelayer = Maxwell3D.singlelayer(; wavenumber=2π)
    tree = buildtree(X; builder=BUILDER)
    symmetric64 = assemble(
        singlelayer, X, X, tree, H2Factory.SparseFormat(); galerkinsymmetric=true
    )
    interactions = H2Factory.BEASTInteractions{ComplexF32}(singlelayer, X, X, QUADSTRAT)
    @test H2Factory.symmetricentries(interactions)

    function assemble32(format)
        return H2Factory.assemblenearinteractions(
            interactions, tree, strategy(format; galerkinsymmetric=true), INTERACTION
        )
    end

    sparse32 = assemble32(H2Factory.SparseFormat())
    @test sparse32 isa SparseMatrixCSC{ComplexF32,Int}
    @test sparse32 == transpose(sparse32)
    # The same entries, rounded to the stored type: BEAST adds its contributions to each
    # entry in the stored type, so the rounding is not that of the final entry.
    @test norm(sparse32 - symmetric64) / norm(symmetric64) < 1e-6

    block32 = assemble32(H2Factory.BlockSparseFormat())
    @test block32 isa SymmetricBlockMatrix
    @test eltype(block32) == ComplexF32
    x = randn(ComplexF32, size(sparse32, 2))
    @test norm(block32 * x - sparse32 * x) / norm(sparse32 * x) < 1e-5
end

@testset "Galerkin-symmetric assembly with BEAST's default quadrature" begin
    singlelayer = Maxwell3D.singlelayer(; wavenumber=2π)
    tree = buildtree(X; builder=BUILDER)
    quadrature = BEAST.defaultquadstrat(singlelayer, X, X)
    function assembledefault(galerkinsymmetric)
        return H2Factory.assemblenearinteractions(
            singlelayer,
            X,
            X,
            tree,
            H2Factory.AssemblyStrategy(
                quadrature, H2Factory.SparseFormat(); galerkinsymmetric=galerkinsymmetric
            ),
            INTERACTION,
        )
    end
    testagreeswithfull(assembledefault(true), assembledefault(false))
end

end # module TestGalerkinSymmetricNearInteractions
