module H2BlockSparse
using H2Factory
using BlockSparseMatrices
using OhMyThreads: SerialScheduler

function (format::H2Factory.BlockSparseFormat)(
    blocks::AbstractVector{<:AbstractMatrix}, testvalues, trialvalues, size::Tuple{Int,Int}
)
    # Coloring an empty block list fails, and there is no work to distribute.
    scheduler = isempty(blocks) ? SerialScheduler() : format.scheduler
    return BlockSparseMatrix(blocks, testvalues, trialvalues, size; scheduler=scheduler)
end

function (format::H2Factory.BlockSparseFormat)(
    diagonals::AbstractVector{<:AbstractMatrix},
    diagonalindices,
    offdiagonals::AbstractVector{<:AbstractMatrix},
    testvalues,
    trialvalues,
    size::Tuple{Int,Int},
)
    # `SymmetricBlockMatrix` colors its blocks for every scheduler, and coloring an empty
    # block list fails. Without off-diagonal blocks the matrix is block diagonal.
    isempty(offdiagonals) &&
        return format(diagonals, diagonalindices, diagonalindices, size)
    return SymmetricBlockMatrix(
        diagonals,
        diagonalindices,
        offdiagonals,
        testvalues,
        trialvalues,
        size;
        scheduler=format.scheduler,
    )
end

end # module H2BlockSparse
