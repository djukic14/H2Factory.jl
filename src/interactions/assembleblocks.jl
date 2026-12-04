"""
    AbstractFormat

Base type for the stored formats of assembled blocks. An [`AssemblyStrategy`](@ref) holds one and
[`assembleblocks`](@ref) dispatches on it to select the stored format.
"""
abstract type AbstractFormat end

"""
    SparseFormat()

Store assembled blocks in one `SparseMatrixCSC`.
"""
struct SparseFormat <: AbstractFormat end

"""
    BlockSparseFormat(; scheduler=SerialScheduler())

Store assembled blocks as a `BlockSparseMatrix`. Requires BlockSparseMatrices to be loaded.

Calling `format(blocks, testvalues, trialvalues, size)` returns the `BlockSparseMatrix` of the dense
`blocks` with global indices `testvalues[i]` and `trialvalues[i]`. Calling
`format(diagonals, diagonalindices, offdiagonals, testvalues, trialvalues, size)` returns the
`SymmetricBlockMatrix` that applies each off-diagonal block and its transpose. Its
matrix-vector products use `scheduler`, which is independent of the assembly scheduler.
"""
struct BlockSparseFormat{Scheduler} <: AbstractFormat
    scheduler::Scheduler
end

BlockSparseFormat(; scheduler=SerialScheduler()) = BlockSparseFormat(scheduler)

# The BlockSparseMatrices extension adds the methods for dense blocks and a
# `(nrows, ncolumns)` size, which return the `BlockSparseMatrix` or `SymmetricBlockMatrix`
# using `format.scheduler`. Without the extension every call ends here; with it, only a call
# that matches none of its methods, which is a `MethodError` rather than a missing package.
function (format::BlockSparseFormat)(arguments...)
    isnothing(Base.get_extension(@__MODULE__, :H2BlockSparse)) && error(
        "BlockSparseFormat needs the BlockSparseMatrices package. Load " *
        "BlockSparseMatrices to assemble into `BlockSparseFormat`.",
    )
    return throw(MethodError(format, arguments))
end

# Methods for the formats defined here; see `Interfaces` for the contract.
function assembleblocks(
    interactions::AbstractInteractions,
    testvalues,
    trialvalues,
    ::SparseFormat,
    scheduler;
    verbose=false,
)
    @assert length(testvalues) == length(trialvalues)
    pbar = progressbar(length(testvalues) + 2, verbose; desc="Computing nearinteractions")
    I, J, V, _ = assembletriplets(interactions, testvalues, trialvalues, scheduler, pbar)
    return sparsefromtriplets(interactions, I, J, V, pbar)
end

# Evaluate the blocks into sparse triplets. Block `i` owns `(offsets[i] + 1):offsets[i + 1]`,
# its values in column-major order.
function assembletriplets(interactions, testvalues, trialvalues, scheduler, pbar)
    T = eltype(interactions)

    # Prefix sums give each block a separate slice of the triplet buffers.
    offsets = Vector{Int}(undef, length(testvalues) + 1)
    offsets[begin] = 0
    tforeach(eachindex(testvalues); scheduler=scheduler) do i
        offsets[i + 1] = length(testvalues[i]) * length(trialvalues[i])
        return nothing
    end
    cumsum!(offsets, offsets)

    I = Vector{Int}(undef, offsets[end])
    J = Vector{Int}(undef, offsets[end])
    V = zeros(T, offsets[end])

    tforeach(eachindex(testvalues); scheduler=scheduler) do i
        slice = (offsets[i] + 1):offsets[i + 1]
        blockrows = testvalues[i]
        blockcolumns = trialvalues[i]
        nrows = length(blockrows)
        # Column-major order matches the reshaped value block below.
        for (n, column) in enumerate(blockcolumns), (m, row) in enumerate(blockrows)
            k = offsets[i] + (n - 1) * nrows + m
            I[k] = row
            J[k] = column
        end
        block = reshape(view(V, slice), nrows, length(blockcolumns))
        interactions(block, blockrows, blockcolumns)
        next!(pbar)
        return nothing
    end

    return I, J, V, offsets
end

function sparsefromtriplets(interactions, I, J, V, pbar)
    next!(pbar; desc="Computing sparse representation")
    matrix = SparseArrays.sparse(I, J, V, size(interactions)...)
    next!(pbar; desc="Finished computation of nearinteractions")
    finish!(pbar)

    return matrix
end

# Copy the lower triangle of a square self block onto its upper triangle.
function mirrorlower!(block)
    for column in axes(block, 2), row in first(axes(block, 1)):(column - 1)
        block[row, column] = block[column, row]
    end
    return block
end

# A format without Galerkin-symmetric support fails with a message naming the method to add,
# rather than a `MethodError` or a silent fall back: the request applies, the format is what
# is incomplete.
function assemblesymmetricnearblocks(
    interactions::AbstractInteractions,
    selfvalues,
    testvalues,
    trialvalues,
    format,
    scheduler;
    verbose=false,
)
    return error(
        "Galerkin-symmetric near assembly is not implemented for the format " *
        "$(typeof(format)). Implement `H2Factory.assemblesymmetricnearblocks` for it, or " *
        "assemble with `galerkinsymmetric=false`.",
    )
end

# For a format with Galerkin-symmetric support; see `Interfaces`.
function assemblesymmetricnearblocks(
    interactions::AbstractInteractions,
    selfvalues,
    testvalues,
    trialvalues,
    ::SparseFormat,
    scheduler;
    verbose=false,
)
    @assert length(testvalues) == length(trialvalues)
    nself = length(selfvalues)
    blockrows = vcat(selfvalues, testvalues)
    blockcolumns = vcat(selfvalues, trialvalues)
    pbar = progressbar(length(blockrows) + 2, verbose; desc="Computing nearinteractions")
    I, J, V, offsets = assembletriplets(
        interactions, blockrows, blockcolumns, scheduler, pbar
    )

    tforeach(1:nself; scheduler=scheduler) do k
        n = length(selfvalues[k])
        mirrorlower!(reshape(view(V, (offsets[k] + 1):offsets[k + 1]), n, n))
        return nothing
    end

    # The off-diagonal blocks a second time, transposed.
    offdiagonal = (offsets[nself + 1] + 1):offsets[end]
    rowindices = I[offdiagonal]
    columnindices = J[offdiagonal]
    append!(I, columnindices)
    append!(J, rowindices)
    append!(V, V[offdiagonal])

    return sparsefromtriplets(interactions, I, J, V, pbar)
end

function assemblesymmetricnearblocks(
    interactions::AbstractInteractions,
    selfvalues,
    testvalues,
    trialvalues,
    format::BlockSparseFormat,
    scheduler;
    verbose=false,
)
    @assert length(testvalues) == length(trialvalues)
    T = eltype(interactions)
    diagonals = Vector{Matrix{T}}(undef, length(selfvalues))
    offdiagonals = Vector{Matrix{T}}(undef, length(testvalues))

    pbar = progressbar(
        length(selfvalues) + length(testvalues) + 2,
        verbose;
        desc="Computing nearinteractions",
    )

    tforeach(eachindex(selfvalues); scheduler=scheduler) do k
        n = length(selfvalues[k])
        block = zeros(T, n, n)
        interactions(block, selfvalues[k], selfvalues[k])
        diagonals[k] = mirrorlower!(block)
        next!(pbar)
        return nothing
    end

    tforeach(eachindex(testvalues); scheduler=scheduler) do i
        block = zeros(T, length(testvalues[i]), length(trialvalues[i]))
        interactions(block, testvalues[i], trialvalues[i])
        offdiagonals[i] = block
        next!(pbar)
        return nothing
    end

    next!(pbar; desc="Computing block-sparse representation")
    matrix = format(
        diagonals, selfvalues, offdiagonals, testvalues, trialvalues, size(interactions)
    )
    next!(pbar; desc="Finished computation of nearinteractions")
    finish!(pbar)

    return matrix
end

function assembleblocks(
    interactions::AbstractInteractions,
    testvalues,
    trialvalues,
    format::BlockSparseFormat,
    scheduler;
    verbose=false,
)
    @assert length(testvalues) == length(trialvalues)
    T = eltype(interactions)
    blocks = Vector{Matrix{T}}(undef, length(testvalues))

    pbar = progressbar(length(testvalues) + 2, verbose; desc="Computing nearinteractions")

    tforeach(eachindex(testvalues); scheduler=scheduler) do i
        block = zeros(T, length(testvalues[i]), length(trialvalues[i]))
        interactions(block, testvalues[i], trialvalues[i])
        blocks[i] = block
        next!(pbar)
        return nothing
    end

    next!(pbar; desc="Computing block-sparse representation")
    matrix = format(blocks, testvalues, trialvalues, size(interactions))
    next!(pbar; desc="Finished computation of nearinteractions")
    finish!(pbar)

    return matrix
end
