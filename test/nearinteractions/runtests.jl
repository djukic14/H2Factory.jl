module TestNearInteractionsGroup

using Test

@testset verbose = true "Near interactions" begin
    include("test_nearinteractions.jl")
    include("test_strategies.jl")
    include("test_strategycontract.jl")
    include("test_assemblenearinteractions.jl")
    include("test_galerkinsymmetric.jl")
end

end # module TestNearInteractionsGroup
