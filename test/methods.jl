backendlist = (BaseCopy(), BaseView(), StridedNative(), StridedBLAS())

# test simple methods
#---------------------
@testset "simple methods with backend = $b" for b in backendlist
    @testset "tensorcopy" begin
        A = randn(Float64, (3, 5, 4, 6))
        p = (3, 1, 4, 2)
        C1 = permutedims(A, p)
        C2 = @inferred tensorcopy((p...,), A, (1:4...,); backend = b)
        C3 = @inferred tensorcopy(A, (p, ()), false, 1, b)
        @test C1 ≈ C2
        @test C2 == C3
        @test C1 ≈ ncon(Any[A], Any[[-2, -4, -1, -3]])
        @test_throws IndexError tensorcopy(1:4, A, 1:3)
        @test_throws IndexError tensorcopy(1:4, A, [1, 2, 2, 4])
    end

    @testset "tensoradd" begin
        A = randn(Float64, (3, 5, 4, 6))
        B = randn(Float64, (5, 6, 3, 4))
        p = (3, 1, 4, 2)
        C1 = A + permutedims(B, p)
        C2 = @inferred tensoradd(A, p, B, (1:4...,); backend = b)
        C3 = @inferred tensoradd(A, ((1:4...,), ()), false, B, (p, ()), false, 1.0, 1.0, b)
        @test C1 ≈ C2
        @test C2 == C3
        @test C1 ≈ A + ncon(Any[B], Any[[-2, -4, -1, -3]]; backend = b)
        @test_throws DimensionMismatch tensoradd(A, 1:4, B, 1:4)
    end

    @testset "tensortrace" begin
        A = randn(Float64, (50, 100, 100))
        C1 = zeros(50)
        for i in 1:50
            for j in 1:100
                C1[i] += A[i, j, j]
            end
        end
        C2 = tensortrace(A, [:a, :b, :b]; backend = b)
        C3 = ncon(Any[A], Any[[-1, 1, 1]]; backend = b)
        @test C1 ≈ C2
        @test C2 == C3
        A = randn(Float64, (3, 20, 5, 3, 20, 4, 5))
        C1 = zeros(4, 3, 3)
        for i1 in 1:4, i2 in 1:3, i3 in 1:3
            for j1 in 1:20, j2 in 1:5
                C1[i1, i2, i3] += A[i2, j1, j2, i3, j1, i1, j2]
            end
        end
        C2 = @inferred tensortrace((:e, :a, :d), A, (:a, :b, :c, :d, :b, :e, :c); backend = b)
        C3 = @inferred tensortrace(A, ((6, 1, 4), ()), ((2, 3), (5, 7)), false, 1.0, b)
        C4 = ncon(Any[A], Any[[-2, 1, 2, -3, 1, -1, 2]]; backend = b)
        @test C1 ≈ C2
        @test C2 == C3 == C4
        @test_throws IndexError tensortrace(
            randn(2, 2, 2, 2, 2, 2, 2), ((1,), (3, 2)), ((1, 5), (2, 6)), false
        )
    end

    @testset "tensorcontract" begin
        A = randn(Float64, (3, 20, 5, 3, 4))
        B = randn(Float64, (5, 6, 20, 3))
        C1 = zeros(3, 3, 4, 3, 6)
        for a in 1:3, b in 1:20, c in 1:5, d in 1:3, e in 1:4, f in 1:6, g in 1:3
            C1[a, g, e, d, f] += A[a, b, c, d, e] * B[c, f, b, g]
        end
        C2 = @inferred tensorcontract(
            (:a, :g, :e, :d, :f), A, (:a, :b, :c, :d, :e), B, (:c, :f, :b, :g);
            backend = b
        )
        C3 = @inferred tensorcontract(
            A, ((1, 4, 5), (2, 3)), false, B, ((3, 1), (2, 4)),
            false, ((1, 5, 3, 2, 4), ()), 1.0, b
        )
        C4 = @inferred tensorcontract(
            A, ((1, 4, 5), (2, 3)), false, B, ((3, 1), (2, 4)),
            false, ((1, 5, 3, 2, 4), ()), 1.0, b,
            ManualAllocator()
        )
        C5 = ncon(
            Any[A, B], Any[[-1, 1, 2, -4, -3], [2, -5, 1, -2]]; backend = b,
            allocator = ManualAllocator()
        )

        @test C1 ≈ C2
        @test C2 == C3 == C4 == C5
        @test_throws IndexError tensorcontract(A, [:a, :b, :c, :d], B, [:c, :f, :b, :g])
        @test_throws IndexError tensorcontract(A, [:a, :b, :c, :a, :e], B, [:c, :f, :b, :g])
    end

    @testset "tensorproduct" begin
        A = randn(Float64, (5, 5, 5, 5))
        B = rand(ComplexF64, (5, 5, 5, 5))
        C1 = kron(reshape(B, (25, 25)), reshape(A, (25, 25)))
        C2 = reshape(
            (
                @inferred tensorproduct(
                    (1, 2, 5, 6, 3, 4, 7, 8), A, (1, 2, 3, 4), B, (5, 6, 7, 8); backend = b
                )
            ),
            (5 * 5 * 5 * 5, 5 * 5 * 5 * 5)
        )
        @test C1 ≈ C2
        @test_throws IndexError tensorproduct(
            A, [:a, :b, :c, :d], B, [:d, :e, :f, :g]
        )
        @test_throws IndexError tensorproduct(
            [:a, :b, :c, :d, :e, :f, :g, :i], A, [:a, :b, :c, :d], B, [:e, :f, :g, :h]
        )

        A = rand(1, 2)
        B = rand(4, 5)
        C1 = zeros(2, 4, 1, 5)
        for i in axes(C1, 1), j in axes(C1, 2), k in axes(C1, 3), l in axes(C1, 4)
            C1[i, j, k, l] = A[k, i] * B[j, l]
        end
        C2 = tensorcontract(
            (-1, -2, -3, -4), A, (-3, -1), false, B, (-2, -4), false;
            backend = b
        )
        C3 = tensorproduct(
            A, ((1, 2), ()), false, B, ((), (1, 2)), false,
            ((2, 3, 1, 4), ()), 1.0, b
        )
        C4 = tensorproduct(
            A, ((1, 2), ()), false, B, ((), (1, 2)), false,
            ((2, 3, 1, 4), ()), 1.0, b, ManualAllocator()
        )
        @test C1 ≈ C2
        @test C2 == C3 == C4
    end
end

# test in-place methods
#-----------------------
# test different versions of in-place methods,
# with changing element type and with nontrivial strides
@testset "in-place methods with backend $b" for b in backendlist
    @testset "tensorcopy!" begin
        Abig = randn(Float64, (30, 30, 30, 30))
        A = view(Abig, 1 .+ 3 * (0:9), 2 .+ 2 * (0:6), 5 .+ 4 * (0:6), 4 .+ 3 * (0:8))
        p = (3, 1, 4, 2)
        Cbig = zeros(ComplexF64, (50, 50, 50, 50))
        C = view(Cbig, 13 .+ (0:6), 11 .+ 4 * (0:9), 15 .+ 4 * (0:8), 4 .+ 3 * (0:6))
        Acopy = tensorcopy(A, 1:4)
        Ccopy = tensorcopy(C, 1:4)
        pA = (p, ())
        α = randn(Float64)
        tensorcopy!(C, A, pA, false, α, b)
        tensorcopy!(Ccopy, Acopy, pA, false, 1.0, b)
        @test C ≈ α * Ccopy
        @test_throws IndexError tensorcopy!(C, A, ((1, 2, 3), ()), false, 1.0, b)
        @test_throws DimensionMismatch tensorcopy!(C, A, ((1, 2, 3, 4), ()), false, 1.0, b)
        @test_throws IndexError tensorcopy!(C, A, ((1, 2, 2, 3), ()), false, 1.0, b)
    end

    @testset "tensoradd!" begin
        Abig = randn(Float64, (30, 30, 30, 30))
        A = view(Abig, 1 .+ 3 * (0:9), 2 .+ 2 * (0:6), 5 .+ 4 * (0:6), 4 .+ 3 * (0:8))
        p = (3, 1, 4, 2)
        Cbig = zeros(ComplexF64, (50, 50, 50, 50))
        C = view(Cbig, 13 .+ (0:6), 11 .+ 4 * (0:9), 15 .+ 4 * (0:8), 4 .+ 3 * (0:6))
        Acopy = tensorcopy(p, A, 1:4)
        Ccopy = tensorcopy(1:4, C, 1:4)
        α = randn(Float64)
        β = randn(Float64)
        tensoradd!(C, A, (p, ()), false, α, β, b)
        Ccopy = β * Ccopy + α * Acopy
        @test C ≈ Ccopy
        @test_throws IndexError tensoradd!(C, A, ((1, 2, 3), ()), false, 1.2, 0.5, b)
        @test_throws DimensionMismatch tensoradd!(
            C, A, ((1, 2, 3, 4), ()), false, 1.2, 0.5, b
        )
        @test_throws IndexError tensoradd!(C, A, ((1, 1, 2, 3), ()), false, 1.2, 0.5, b)
    end

    @testset "tensortrace!" begin
        Abig = rand(Float64, (30, 30, 30, 30))
        A = view(Abig, 1 .+ 3 * (0:8), 2 .+ 2 * (0:14), 5 .+ 4 * (0:6), 7 .+ 2 * (0:8))
        Bbig = rand(ComplexF64, (50, 50))
        B = view(Bbig, 13 .+ (0:14), 3 .+ 5 * (0:6))
        Acopy = tensorcopy(A, 1:4)
        Bcopy = tensorcopy(B, 1:2)
        α = randn(Float64)
        β = randn(Float64)
        tensortrace!(B, A, ((2, 3), ()), ((1,), (4,)), false, α, β, b)
        Bcopy = β * Bcopy
        for i in 1 .+ (0:8)
            Bcopy += α * view(A, i, :, :, i)
        end
        @test B ≈ Bcopy
        @test_throws IndexError tensortrace!(B, A, ((1,), ()), ((2,), (3,)), false, α, β, b)
        @test_throws DimensionMismatch tensortrace!(
            B, A, ((1, 4), ()), ((2,), (3,)), false, α, β, b
        )
        @test_throws IndexError tensortrace!(
            B, A, ((1, 4), ()), ((1, 1), (4,)), false, α, β, b
        )
        @test_throws IndexError tensortrace!(
            B, A, ((1, 4), ()), ((1,), (3,)), false, α, β, b
        )
    end

    @testset "tensorcontract! with allocator = $allocator" for allocator in
        (DefaultAllocator(), ManualAllocator(), BufferAllocator())
        Abig = rand(Float64, (30, 30, 30, 30))
        A = view(Abig, 1 .+ 3 * (0:8), 2 .+ 2 * (0:14), 5 .+ 4 * (0:6), 7 .+ 2 * (0:8))
        Bbig = rand(ComplexF64, (50, 50, 50))
        B = view(Bbig, 3 .+ 5 * (0:6), 7 .+ 2 * (0:7), 13 .+ (0:14))
        Cbig = rand(ComplexF32, (40, 40, 40))
        C = view(Cbig, 3 .+ 2 * (0:8), 13 .+ (0:8), 7 .+ 3 * (0:7))
        Acopy = tensorcopy(A, 1:4)
        Bcopy = tensorcopy(B, 1:3)
        Ccopy = tensorcopy(C, 1:3)
        α = randn(Float64)
        β = randn(Float64)
        Ccopy = β * Ccopy
        for d in 1 .+ (0:8), a in 1 .+ (0:8), e in 1 .+ (0:7)
            for b in 1 .+ (0:14), c in 1 .+ (0:6)
                Ccopy[d, a, e] += α * A[a, b, c, d] * conj(B[c, e, b])
            end
        end
        tensorcontract!(
            C, A, ((4, 1), (2, 3)), false, B, ((3, 1), (2,)), true,
            ((1, 2, 3), ()), α, β, b, allocator
        )
        @test C ≈ Ccopy
        @test_throws IndexError tensorcontract!(
            C,
            A, ((4, 1), (2, 4)), false,
            B, ((1, 3), (2,)), false,
            ((1, 2, 3), ()), α, β, b
        )
        @test_throws IndexError tensorcontract!(
            C,
            A, ((4, 1), (2, 3)), false,
            B, ((1, 3), ()), false,
            ((1, 2, 3), ()), α, β, b
        )
        @test_throws IndexError tensorcontract!(
            C,
            A, ((4, 1), (2, 3)), false,
            B, ((1, 3), (2,)), false,
            ((1, 2), ()), α, β, b
        )
        @test_throws DimensionMismatch tensorcontract!(
            C,
            A, ((4, 1), (2, 3)), false,
            B, ((1, 3), (2,)), false,
            ((1, 3, 2), ()), α, β, b
        )
    end
end

# β = 0 must act as a strong zero: uninitialized output must not leak NaNs
#-------------------------------------------------------------------------
@testset "strong zero β with Diagonal ($T)" for T in (Float64, ComplexF64)
    Zero = TensorOperations.VectorInterface.Zero
    n = 4
    d = randn(T, n)
    S = Diagonal(d)
    A = randn(T, n, n, n, n)
    F = randn(T, n, n)
    poison(dims...) = fill(T(NaN), dims...)

    # C[i,j,k,l] = A[i,j,k,a] * S[a,l]
    C1 = poison(n, n, n, n)
    tensorcontract!(
        C1, A, ((1, 2, 3), (4,)), false, S, ((1,), (2,)), false,
        ((1, 2, 3, 4), ()), 1, Zero()
    )
    @test C1 ≈ [A[i, j, k, l] * d[l] for i in 1:n, j in 1:n, k in 1:n, l in 1:n]

    # C[i,j] = A[i,j,a,b] * S[a,b]
    C2 = poison(n, n)
    tensorcontract!(
        C2, A, ((1, 2), (3, 4)), false, S, ((1, 2), ()), false,
        ((1, 2), ()), 1, Zero()
    )
    @test C2 ≈ [sum(A[i, j, a, a] * d[a] for a in 1:n) for i in 1:n, j in 1:n]

    # C[a,c,b,d] = F[a,b] * S[c,d]
    C3 = poison(n, n, n, n)
    tensorcontract!(
        C3, F, ((1, 2), ()), false, S, ((), (1, 2)), false,
        ((1, 3, 2, 4), ()), 1, Zero()
    )
    @test C3 ≈ [F[a, b] * (c == e ? d[c] : zero(T)) for a in 1:n, c in 1:n, b in 1:n, e in 1:n]

    # C[i,k] = S[i,j] * S[j,k], into a dense matrix and into a Diagonal
    C4 = poison(n, n)
    tensorcontract!(
        C4, S, ((1,), (2,)), false, S, ((1,), (2,)), false,
        ((1, 2), ()), 1, Zero()
    )
    @test C4 ≈ Array(S * S)

    C5 = Diagonal(poison(n))
    tensorcontract!(
        C5, S, ((1,), (2,)), false, S, ((1,), (2,)), false,
        ((1, 2), ()), 1, Zero()
    )
    @test C5 ≈ S * S
end

@testset "Static conjugation flags" begin
    Zero = TensorOperations.VectorInterface.Zero
    A = randn(ComplexF64, 3, 3)
    B = randn(ComplexF64, 3, 3)
    D = Diagonal(diag(B))
    p = ((1,), (2,))
    pAB = ((1, 2), ())
    for backend in (TensorOperations.DefaultBackend(), backendlist...)
        @test tensorcopy(A, (1, 2), ConjFlag(); backend) ≈ conj(A)
        @test tensortrace(A, (1, 1), ConjFlag(); backend)[] ≈ conj(tr(A))
        @test tensoradd(A, (1, 2), IdentityFlag(), B, (1, 2), ConjFlag(); backend) ≈ A + conj(B)
        for flagA in (IdentityFlag(), ConjFlag()), flagB in (IdentityFlag(), ConjFlag())
            C = similar(A)
            tensorcontract!(C, A, p, flagA, B, p, flagB, pAB, 1, Zero(), backend)
            @test C ≈ (Bool(flagA) ? conj(A) : A) * (Bool(flagB) ? conj(B) : B)
        end
    end
    @tensor C[i, j] := conj(A[i, k]) * conj(D[k, j])
    @test C ≈ conj(A) * conj(D)
    @test tensorcontract(A, p, ConjFlag(), B, p, false, pAB) ≈ conj(A) * B
    @test ncon((A, B), ([-1, 1], [1, -2]), (true, false)) ≈ conj(A) * B
end

struct FlagTestTensor end
struct StaticFlagTestBackend end
struct BoolFlagTestBackend end

function TensorOperations.select_backend(
        ::Union{typeof(tensoradd!), typeof(tensortrace!), typeof(tensorcontract!)},
        ::FlagTestTensor, ::FlagTestTensor, ::FlagTestTensor...
    )
    return StaticFlagTestBackend()
end

function TensorOperations.tensoradd!(
        ::FlagTestTensor, ::FlagTestTensor, ::Index2Tuple,
        flag::Union{IdentityFlag, ConjFlag}, ::Number, ::Number, ::StaticFlagTestBackend, allocator
    )
    return flag
end

function TensorOperations.tensortrace!(
        ::FlagTestTensor, ::FlagTestTensor, ::Index2Tuple, ::Index2Tuple,
        flag::Union{IdentityFlag, ConjFlag}, ::Number, ::Number, ::StaticFlagTestBackend, allocator
    )
    return flag
end

function TensorOperations.tensorcontract!(
        ::FlagTestTensor, ::FlagTestTensor, ::Index2Tuple, flagA::Union{IdentityFlag, ConjFlag},
        ::FlagTestTensor, ::Index2Tuple, flagB::Union{IdentityFlag, ConjFlag},
        ::Index2Tuple, ::Number, ::Number, ::StaticFlagTestBackend, allocator
    )
    return flagA, flagB
end

function TensorOperations.tensorcontract!(
        ::FlagTestTensor, ::FlagTestTensor, ::Index2Tuple, flagA::Bool,
        ::FlagTestTensor, ::Index2Tuple, flagB::Bool,
        ::Index2Tuple, ::Number, ::Number, ::BoolFlagTestBackend, allocator
    )
    return flagA, flagB
end

@testset "Conjugation flags at the backend boundary" begin
    A = FlagTestTensor()
    p = ((1,), (2,))
    q = ((), ())
    @test tensoradd!(A, A, p, ConjFlag()) === ConjFlag()
    @test tensortrace!(A, A, p, q, IdentityFlag()) === IdentityFlag()
    @test tensorcontract!(A, A, p, ConjFlag(), A, p, IdentityFlag(), p) ===
        (ConjFlag(), IdentityFlag())
    @test tensorcontract!(A, A, p, ConjFlag(), A, p, IdentityFlag(), p, 1, 0, BoolFlagTestBackend()) ===
        (true, false)
end
