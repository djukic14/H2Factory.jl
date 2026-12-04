"""
    AbstractAssemblyStrategy

Base type for strategies that configure how interactions are assembled into stored
form. Near-interaction assembly uses it; the far field is meant to use it as well.

Subtypes provide [`evaluation`](@ref), [`format`](@ref), [`scheduler`](@ref) and
[`galerkinsymmetric`](@ref). The defaults read fields with these names, except
`galerkinsymmetric`, which defaults to `false`; other layouts override the accessors.
"""
abstract type AbstractAssemblyStrategy end

"""
    AssemblyStrategy(evaluation, format; scheduler=DynamicScheduler(), galerkinsymmetric=false)
    AssemblyStrategy(evaluation, format, scheduler[, galerkinsymmetric])

Hold the settings for assembling interactions into stored form.

  - `evaluation`: passed to [`buildinteractions`](@ref); selects how interactions are
    evaluated, e.g. a quadrature strategy.
  - `format`: selects the stored format of the assembled entries.
  - `scheduler`: the OhMyThreads scheduler distributing the assembly work.
  - `galerkinsymmetric`: evaluate only one triangle of the near blocks of interactions
    with [`symmetricentries`](@ref) on a single tree, and mirror the other. See
    [`galerkinsymmetric`](@ref).
"""
struct AssemblyStrategy{Evaluation,Format,Scheduler} <: AbstractAssemblyStrategy
    evaluation::Evaluation
    format::Format
    scheduler::Scheduler
    galerkinsymmetric::Bool
end

function AssemblyStrategy(evaluation, format, scheduler)
    return AssemblyStrategy(evaluation, format, scheduler, false)
end

function AssemblyStrategy(
    evaluation, format; scheduler=DynamicScheduler(), galerkinsymmetric::Bool=false
)
    return AssemblyStrategy(evaluation, format, scheduler, galerkinsymmetric)
end

# The accessors' contracts are documented in `Interfaces`.
evaluation(strategy::AbstractAssemblyStrategy) = strategy.evaluation
format(strategy::AbstractAssemblyStrategy) = strategy.format
scheduler(strategy::AbstractAssemblyStrategy) = strategy.scheduler
galerkinsymmetric(::AbstractAssemblyStrategy) = false
galerkinsymmetric(strategy::AssemblyStrategy) = strategy.galerkinsymmetric
