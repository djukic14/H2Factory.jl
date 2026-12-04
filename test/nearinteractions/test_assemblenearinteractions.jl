module TestAssembleNearInteractions

using Test
using SparseArrays, LinearAlgebra
using BEAST, CompScienceMeshes, BlockSparseMatrices
using H2Factory
using H2Trees

# What the removed legacy assemblers offered, through the interactions API: interactions that
# need no kernel family, and values stored in a scalar type other than BEAST's.

const X = raviartthomas(meshsphere(0.5, 0.5))
const Y = raviartthomas(meshsphere(0.5, 0.35))
const OPERATOR = Maxwell3D.singlelayer(; wavenumber=2π)
const QUADSTRAT = BEAST.DoubleNumWiltonSauterQStrat(1, 1, 1, 1, 1, 1, 1, 1)
const BUILDER = TwoNTreeBuilder(; minhalfsize=0.125, minvalues=0)
const INTERACTION = H2Factory.InteractionStrategy()

# A Galerkin tree over `X` and a block tree over `X` and `Y`, with the trial space of each.
function trees()
    return (
        (buildtree(X; builder=BUILDER), X),
        (buildtree(X, Y; builder=BlockTreeBuilder(; test=BUILDER, trial=BUILDER)), Y),
    )
end

@testset "DummyInteractions take their size from the tree" begin
    strategy = H2Factory.AssemblyStrategy(
        H2Factory.DummyEvaluation(), H2Factory.SparseFormat()
    )
    for (tree, trial) in trees()
        m, n = numfunctions(X), numfunctions(trial)
        for T in (ComplexF64, ComplexF32, Float64)
            interactions = H2Factory.DummyInteractions{T}(tree)
            @test size(interactions) == (m, n)
            A = assemblenearinteractions(interactions, tree, strategy, INTERACTION)
            @test A isa SparseMatrixCSC{T,Int}
            @test A == spzeros(T, m, n)
        end
    end
end

@testset "BEASTInteractions store their values in an explicit scalar type" begin
    for (tree, trial) in trees()
        reference = assemblenearinteractions(
            OPERATOR,
            X,
            trial,
            tree,
            H2Factory.AssemblyStrategy(QUADSTRAT, H2Factory.SparseFormat()),
            INTERACTION,
        )
        @test eltype(reference) == ComplexF64
        @test nnz(reference) > 0
        x = randn(ComplexF64, size(reference, 2))
        y = reference * x
        x32 = ComplexF32.(x)

        # BEAST's scalar type, given explicitly: the matrix of the operator form.
        interactions64 = H2Factory.BEASTInteractions{ComplexF64}(
            OPERATOR, X, trial, QUADSTRAT
        )
        sparse64 = assemblenearinteractions(
            interactions64,
            tree,
            H2Factory.AssemblyStrategy(QUADSTRAT, H2Factory.SparseFormat()),
            INTERACTION,
        )
        @test sparse64 isa SparseMatrixCSC{ComplexF64,Int}
        @test sparse64 == reference

        # Another type sets the stored type; the values are BEAST's, rounded to it.
        interactions32 = H2Factory.BEASTInteractions{ComplexF32}(
            OPERATOR, X, trial, QUADSTRAT
        )
        sparse32 = assemblenearinteractions(
            interactions32,
            tree,
            H2Factory.AssemblyStrategy(QUADSTRAT, H2Factory.SparseFormat()),
            INTERACTION,
        )
        @test sparse32 isa SparseMatrixCSC{ComplexF32,Int}
        @test findnz(sparse32)[1:2] == findnz(reference)[1:2]
        @test norm(sparse32 * x32 - y) / norm(y) < 1e-6

        block32 = assemblenearinteractions(
            interactions32,
            tree,
            H2Factory.AssemblyStrategy(QUADSTRAT, H2Factory.BlockSparseFormat()),
            INTERACTION,
        )
        @test block32 isa BlockSparseMatrix
        @test eltype(block32) == ComplexF32
        @test norm(block32 * x32 - y) / norm(y) < 1e-6
    end
end

end # module TestAssembleNearInteractions
