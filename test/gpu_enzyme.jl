using TensorOperations, VectorInterface
using Test
using Adapt
using Enzyme, EnzymeTestUtils
using CUDACore, AMDGPU

if VERSION < v"1.11"
    Enzyme.Compiler.RunAttributor[] = false
end

test_result(a::AbstractArray, b::AbstractArray; kwargs...) =
    isapprox(collect(a), collect(b); kwargs...)

function compare(f, AT::Type, xs...; kwargs...)
    cpu_in = map(deepcopy, xs) # copy on CPU
    gpu_in = map(adapt(AT), xs) # adapt on GPU

    cpu_out = f(cpu_in...)
    gpu_out = f(gpu_in...)

    return test_result(cpu_out, gpu_out; kwargs...)
end

# types to test for
ATs = []
CUDACore.functional() && push!(ATs, CuArray)
AMDGPU.functional() && push!(ATs, ROCArray)

# the full testsuite is really intensive
# let's not run all of it
is_ci = get(ENV, "CI", "false") == "true"

# The rules are tested by seeding the output cotangent `ΔC` directly, rather than by differentiating
# a scalar loss such as `sum(abs2, C)`: Enzyme only has a rule for GPU reductions with `f = identity`,
# and otherwise tries (and fails) to differentiate the reduction kernel itself.
@testset "tensorcontract! ($AT)" for AT in ATs
    pAB = ((3, 2, 4, 1), ())
    pA = ((2, 4, 5), (1, 3))
    pB = ((2, 1), (3,))
    @testset "($T₁, $T₂)" for (T₁, T₂) in (
            (Float64, Float64),
            (ComplexF64, ComplexF64),
        )
        T = promote_type(T₁, T₂)

        hA = rand(T₁, (2, 3, 4, 2, 5))
        hB = rand(T₂, (4, 2, 3))
        hC = rand(T, (5, 2, 3, 3))
        hΔA = rand(T₁, (2, 3, 4, 2, 5))
        hΔB = rand(T₂, (4, 2, 3))
        hΔC = rand(T, (5, 2, 3, 3))

        dA = adapt(AT, hA) 
        dB = adapt(AT, hB)
        dC = adapt(AT, hC)
        dΔA = adapt(AT, hΔA) 
        dΔB = adapt(AT, hΔB)
        dΔC = adapt(AT, hΔC)

        α = randn(T)
        β = randn(T)
        Enzyme.autodiff(Reverse, tensorcontract!, Const, Duplicated(hC, hΔC), Duplicated(hA, hΔA), Const(pA), Const(false), Duplicated(hB, hΔB), Const(pB), Const(false), Const(pAB), Const(α), Const(β))
        Enzyme.autodiff(Reverse, tensorcontract!, Const, Duplicated(dC, dΔC), Duplicated(dA, dΔA), Const(pA), Const(false), Duplicated(dB, dΔB), Const(pB), Const(false), Const(pAB), Const(α), Const(β))
        @test hΔA ≈ collect(dΔA)
        @test hΔB ≈ collect(dΔB)
        @test hΔC ≈ collect(dΔC)
    end
end

@testset "tensoradd! ($AT)" for AT in ATs
    pA = ((2, 1, 4, 3, 5), ())
    @testset "($T₁, $T₂)" for (T₁, T₂) in (
            (Float64, Float64),
            (ComplexF64, ComplexF64),
        )
        T = promote_type(T₁, T₂)

        hA = rand(T₁, (2, 3, 4, 2, 1))
        hΔA = rand(T₁, (2, 3, 4, 2, 1))
        hC = rand(T₂, size.(Ref(hA), pA[1]))
        hΔC = rand(T₂, size.(Ref(hΔA), pA[1]))
        
        dA = adapt(AT, hA) 
        dC = adapt(AT, hC)
        dΔA = adapt(AT, hΔA) 
        dΔC = adapt(AT, hΔC)

        α = randn(T)
        β = randn(T)

        Enzyme.autodiff(Reverse, tensoradd!, Const, Duplicated(hC, hΔC), Duplicated(hA, hΔA), Const(pA), Const(false), Const(α), Const(β))
        Enzyme.autodiff(Reverse, tensoradd!, Const, Duplicated(dC, dΔC), Duplicated(dA, dΔA), Const(pA), Const(false), Const(α), Const(β))
        @test hΔA ≈ collect(dΔA)
        @test hΔC ≈ collect(dΔC)
    end
end

@testset "tensortrace! ($AT)" for AT in ATs
    p = ((3, 5, 2), ())
    q = ((1,), (4,))
    @testset "($T₁, $T₂)" for (T₁, T₂) in
        (
            (Float64, Float64),
            (ComplexF64, ComplexF64),
        )
        T = promote_type(T₁, T₂)

        hA = rand(T₁, (2, 3, 4, 2, 5))
        hC = rand(T₂, size.(Ref(hA), p[1]))
        hΔA = rand(T₁, (2, 3, 4, 2, 5))
        hΔC = rand(T₂, size.(Ref(hΔA), p[1]))
        dA = adapt(AT, hA)
        dΔA = adapt(AT, hΔA)
        dC = adapt(AT, hC)
        dΔC = adapt(AT, hΔC)

        α = randn(T)
        β = randn(T)

        Enzyme.autodiff(Reverse, tensortrace!, Const, Duplicated(hC, hΔC), Duplicated(hA, hΔA), Const(p), Const(q), Const(false), Const(α), Const(β))
        Enzyme.autodiff(Reverse, tensortrace!, Const, Duplicated(dC, dΔC), Duplicated(dA, dΔA), Const(p), Const(q), Const(false), Const(α), Const(β))
        @test hΔA ≈ collect(dΔA)
        @test hΔC ≈ collect(dΔC)
    end
end

@testset "tensorscalar ($AT) ($T)" for AT in ATs, T in (Float32, Float64)
    hC = Array{T, 0}(undef, ())
    fill!(hC, rand(T))
    hΔC = Array{T, 0}(undef, ())
    fill!(hΔC, rand(T))
    dC = adapt(AT, hC)
    dΔC = adapt(AT, hΔC)
    
    Enzyme.autodiff(Reverse, tensorscalar, Duplicated(hC, hΔC))
    Enzyme.autodiff(Reverse, tensorscalar, Duplicated(dC, dΔC))
    @test hΔC ≈ collect(dΔC)
end
