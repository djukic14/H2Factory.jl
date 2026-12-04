# Computing near interactions

Near interactions are evaluated directly rather than through the far-field
expansion. There are three choices: which interactions are near, how their
entries are computed, and how the results are stored.

## Select the interactions

```julia
interaction = H2Factory.InteractionStrategy(isnear=nearfunctor)
plans = H2Factory.assembleplans(tree, interaction)
predicate = H2Factory.nearcriterion(interaction)(tree)
```

`nearfunctor` is a tree-independent H2Trees criterion. Calling it on `tree`
binds it to that geometry. Use the same partition for near assembly and far
plans; otherwise interactions can be omitted or counted twice.

`InteractionStrategy` also sets the translating-node iterator, aggregation-node
selection, and traversal mode. It belongs to the whole interaction partition,
not only the near field. H2Trees documents the geometric predicates and plans.

## Assemble the near interactions

```text
H2Factory.assemblenearinteractions(op, testspace, trialspace, tree,
    assemblystrategy, interaction; verbose=false)
```

The operator and spaces define their interactions and its scalar type. The
assembly strategy says how the interactions are evaluated, in which format they
are stored and how the work is scheduled:

```text
H2Factory.AssemblyStrategy(evaluation, format; scheduler=DynamicScheduler())
```

- `evaluation` is passed to `H2Factory.buildinteractions(op, testspace,
  trialspace, evaluation)`. For a BEAST operator it is the quadrature strategy,
  and the [H2BEAST extension](../extensions.md) returns
  `H2Factory.BEASTInteractions`.
- `format` is `H2Factory.SparseFormat()` for a `SparseMatrixCSC` or
  `H2Factory.BlockSparseFormat()` for a `BlockSparseMatrix`, which needs the
  H2BlockSparse extension.
- `scheduler` is the OhMyThreads scheduler that distributes the near blocks.

Interactions built elsewhere, such as `H2Factory.PointInteractions`, are
assembled with the same strategies:

```text
H2Factory.assemblenearinteractions(interactions, tree, assemblystrategy,
    interaction; verbose=false)
```

## Write interactions

Interactions subtype `H2Factory.AbstractInteractions{T}`, implement `size`,
and add their values to a block:

```text
(interactions::MyInteractions)(block, testvalues, trialvalues)
```

`testvalues` and `trialvalues` are global indices, and `block[m, n]` receives
the interaction of `testvalues[m]` with `trialvalues[n]`. The indices of a
block need not be contiguous or sorted, so do not treat them as a range.
Blocks are evaluated concurrently, so the call must be safe for concurrent
tasks.
`H2Factory.buildinteractions` methods for the kernel family map an operator,
spaces and evaluation onto the interactions.

## Use existing data

`H2Factory.DummyEvaluation()` as evaluation selects
`H2Factory.DummyInteractions`. They have no near blocks, so assembly walks no
tree and returns an empty matrix in the selected format. Use it for tests or
an intentionally far-only map; it is not a complete physical near field.

`H2Factory.RandomEvaluation()` selects `H2Factory.RandomInteractions` of the
same size and scalar type. Assembly walks the tree as for the real kernel, so
the near matrix has the real sparsity, but its entries are random. Use it to
check or measure storage and multiplication without evaluating the kernel.

Without an operator or spaces, `H2Factory.DummyInteractions{T}(tree)` takes its
size from the tree and is assembled with the second form above.

An already assembled near matrix needs no assembly: store it on the core
directly. It must match the map's tree and spaces.

## Use the symmetry of Galerkin operators

```text
H2Factory.AssemblyStrategy(evaluation, format; galerkinsymmetric=true)
```

Interactions whose values satisfy `A[i, j] == A[j, i]` report it through
`H2Factory.symmetricentries`. With BEAST loaded, `BEASTInteractions` do when
the test and trial spaces are the same object and
`H2Factory.isgalerkinsymmetric` holds for the operator. Symmetry here means
`transpose`, not Hermitian.

With `galerkinsymmetric=true`, such interactions on a single tree evaluate only
the self blocks and the near blocks of one triangle, and mirror them into the
other. Leaves are numbered by their smallest value, so the same triangle is
kept on every call. `SparseFormat` stores the mirrored entries explicitly;
`BlockSparseFormat` returns a `SymmetricBlockMatrix` that applies each
off-diagonal block and its transpose.

Before anything is evaluated, assembly checks that the near criterion pairs
whole leaves symmetrically, and raises an error otherwise.

Where the request does not apply, assembly is full without an error: for a
block tree, and for interactions without symmetry, such as a Petrov-Galerkin
operator or an operator not declared Galerkin symmetric. One strategy can so
serve every operator. With `verbose=true` assembly says why it did not use the
symmetry, which finds a missing `isgalerkinsymmetric` declaration.

A storage format supports the symmetric path by implementing
`H2Factory.assemblesymmetricnearblocks`. For a format without it the request
applies but cannot be met, so assembly raises an error instead of falling back.

The mirrored entries replace the separately evaluated ones. The result is
exactly symmetric and differs from full assembly by the asymmetry of the
evaluated values, for BEAST the quadrature error. The saving is the evaluation
of one triangle of the off-diagonal near blocks; the self blocks are still
evaluated in full.

Next: [storage and multiplication](storage.md).
