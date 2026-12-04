module TestInteractionsGroup

using Test

@testset verbose = true "Interactions" begin
    include("test_interactions.jl")
end

end # module TestInteractionsGroup
