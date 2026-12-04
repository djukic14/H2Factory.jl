"""
    assemblenearinteractions(operator, testspace, trialspace, tree, assemblystrategy, interactionstrategy; verbose=false)
    assemblenearinteractions(interactions, tree, assemblystrategy, interactionstrategy; verbose=false)

Assemble the near interactions of `tree` into the format selected by
`format(assemblystrategy)`.

The first form builds the interactions with [`buildinteractions`](@ref) from
`evaluation(assemblystrategy)`. The near pairs follow `nearcriterion(interactionstrategy)`,
the predicate the far-field plans use. The stored entries have type `eltype(interactions)`.

With [`galerkinsymmetric`](@ref) set and [`symmetricentries`](@ref) holding for the
interactions, a single tree is assembled from one triangle of near blocks and mirrored: into a
`SparseMatrixCSC` for [`SparseFormat`](@ref), into a `SymmetricBlockMatrix` for
[`BlockSparseFormat`](@ref). Otherwise it is assembled in full; with `verbose=true` assembly
says why.
"""
function assemblenearinteractions(
    operator,
    testspace,
    trialspace,
    tree,
    assemblystrategy::AbstractAssemblyStrategy,
    interactionstrategy::AbstractInteractionStrategy;
    verbose=false,
)
    interactions = buildinteractions(
        operator, testspace, trialspace, evaluation(assemblystrategy)
    )
    return assemblenearinteractions(
        interactions, tree, assemblystrategy, interactionstrategy; verbose=verbose
    )
end

function assemblenearinteractions(
    interactions::AbstractInteractions,
    tree,
    assemblystrategy::AbstractAssemblyStrategy,
    interactionstrategy::AbstractInteractionStrategy;
    verbose=false,
)
    if usesymmetry(interactions, tree, assemblystrategy; verbose=verbose)
        selfvalues, testvalues, trialvalues = symmetricnearvalues(tree, interactionstrategy)
        return assemblesymmetricnearblocks(
            interactions,
            selfvalues,
            testvalues,
            trialvalues,
            format(assemblystrategy),
            scheduler(assemblystrategy);
            verbose=verbose,
        )
    end
    testvalues, trialvalues = nearvalues(interactions, tree, interactionstrategy)
    return assembleblocks(
        interactions,
        testvalues,
        trialvalues,
        format(assemblystrategy),
        scheduler(assemblystrategy);
        verbose=verbose,
    )
end

# The default near blocks; the contract is documented in `Interfaces`.
function nearvalues(::AbstractInteractions, tree, interactionstrategy)
    isnear = nearcriterion(interactionstrategy)(tree)
    return H2Trees.nearinteractions(tree; isnear=isnear, extractselfvalues=false)
end

nearvalues(::DummyInteractions, tree, interactionstrategy) = (Vector{Int}[], Vector{Int}[])

# Symmetric assembly needs the strategy's consent, symmetric entries, and one tree: a block
# tree partitions the test and trial sides separately, so its blocks have no mirror image.
# Without symmetry or with a block tree the request does not apply and assembly is full,
# silently: one strategy can serve Galerkin and Petrov-Galerkin operators alike. `verbose`
# says why, so a missing `isgalerkinsymmetric` declaration can be found.
function usesymmetry(interactions, tree, assemblystrategy; verbose=false)
    galerkinsymmetric(assemblystrategy) || return false
    reason = if !symmetricentries(interactions)
        "the interactions are not symmetric (see `symmetricentries`)"
    elseif H2Trees.treetrait(tree) isa H2Trees.isBlockTree
        "a block tree has separate test and trial partitions"
    else
        return true
    end
    verbose &&
        @info "Galerkin-symmetric near assembly not used: $reason. Assembling in full."
    return false
end

# The near blocks of a single tree for symmetric assembly: every nonempty leaf as a self
# block, and each off-diagonal block restricted to the near leaves with a lower leaf number.
# The kept blocks and their transposes cover each near pair exactly once.
#
# The triangle is cut from the full near lists after the walk rather than by an asymmetric
# predicate during it: H2Trees' near-list cache and its ancestor search on unbalanced trees
# are not specified for asymmetric predicates. Mirroring is only valid if the near relation
# is symmetric and pairs whole leaves, so this is checked before anything is evaluated.
function symmetricnearvalues(tree, interactionstrategy)
    isnear = nearcriterion(interactionstrategy)(tree)
    selfvalues, values, nearvalues = H2Trees.nearinteractions(
        tree; isnear=isnear, extractselfvalues=true
    )
    # H2Trees collects the leaves concurrently, so their order varies between calls. The
    # leaf numbers decide which triangle is evaluated, and the evaluated entries are only
    # symmetric up to quadrature error: numbering leaves by their smallest value keeps the
    # result the same on every call.
    selfvalues = sort!(filter(!isempty, selfvalues); by=minimum)

    leafof = zeros(Int, H2Trees.numberofvalues(tree))
    for (leaf, leafvalues) in enumerate(selfvalues), value in leafvalues
        iszero(leafof[value]) ||
            error("Galerkin-symmetric near assembly: value $value is in two leaves.")
        leafof[value] = leaf
    end
    any(iszero, leafof) &&
        error("Galerkin-symmetric near assembly: not every value is in a leaf.")
    checksymmetricnearpairs(leafof, selfvalues, values, nearvalues)

    testvalues = Vector{Int}[]
    trialvalues = Vector{Int}[]
    for (blockvalues, blocknearvalues) in zip(values, nearvalues)
        leaf = leafof[first(blockvalues)]
        lower = filter(value -> leafof[value] < leaf, blocknearvalues)
        isempty(lower) && continue
        push!(testvalues, blockvalues)
        push!(trialvalues, lower)
    end
    return selfvalues, testvalues, trialvalues
end

# Each off-diagonal block must be one whole leaf against whole leaves, and leaf `a` near
# leaf `b` must imply leaf `b` near leaf `a`. Otherwise mirroring would add or drop entries.
function checksymmetricnearpairs(leafof, selfvalues, values, nearvalues)
    counts = Dict{Tuple{Int,Int},Int}()
    for (blockvalues, blocknearvalues) in zip(values, nearvalues)
        leaf = leafof[first(blockvalues)]
        (
            length(blockvalues) == length(selfvalues[leaf]) &&
            all(value -> leafof[value] == leaf, blockvalues)
        ) || error(
            "Galerkin-symmetric near assembly: a near block's test values are not one whole leaf.",
        )
        for value in blocknearvalues
            key = (leaf, leafof[value])
            counts[key] = get(counts, key, 0) + 1
        end
    end
    for ((a, b), count) in counts
        a == b && error(
            "Galerkin-symmetric near assembly: the near blocks of leaf $a repeat its " *
            "self interactions.",
        )
        count == length(selfvalues[b]) || error(
            "Galerkin-symmetric near assembly: leaf $a is near $count of the " *
            "$(length(selfvalues[b])) values of leaf $b; mirroring needs whole leaves.",
        )
        haskey(counts, (b, a)) || error(
            "Galerkin-symmetric near assembly: leaf $a is near leaf $b, but not the " *
            "reverse. The near criterion is not symmetric; assemble without " *
            "`galerkinsymmetric`.",
        )
    end
    return nothing
end
