backendlist = (BaseCopy(), BaseView(), StridedNative(), StridedBLAS())

@testset "StridedNative coefficient representations" for T in (Float64, ComplexF64)
    backend = StridedNative()
    A = randn(T, 3, 3)
    B = randn(T, 3, 3)
    X = randn(T, 3, 3, 2, 2)
    C = fill(T(NaN), 3, 3)
    α = T(2)

    @tensor backend = backend C[i, j] = α * conj(A[i, j])
    @test C ≈ α * conj(A)
    @tensor backend = backend C[i, j] += X[i, j, k, k]
    @test C ≈ α * conj(A) + X[:, :, 1, 1] + X[:, :, 2, 2]

    @tensor backend = backend C[i, j] = conj(A[i, k]) * B[k, j]
    @tensor backend = backend C[i, j] += α * A[i, k] * conj(B[k, j])
    @test C ≈ conj(A) * B + α * A * conj(B)
end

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

@testset "StridedBLAS contraction coefficients" for T in (Float64, ComplexF64)
    A = randn(T, 3, 4)
    B = randn(T, 4, 2)
    C = fill(T(NaN), 3, 2)
    p = ((1,), (2,))
    pAB = ((1, 2), ())
    backend = StridedBLAS()
    α = T(2)
    @tensor backend = backend C[i, j] = α * conj(A[i, k]) * B[k, j]
    @test C ≈ α * conj(A) * B
    @tensor backend = backend C[i, j] += A[i, k] * B[k, j]
    @test C ≈ α * conj(A) * B + A * B
    tensorcontract!(C, A, p, false, B, p, false, pAB, 2, -0.5, backend)
    @test C ≈ 2 * A * B - 0.5 * (α * conj(A) * B + A * B)
end

@testset "StridedView inputs and output" for T in (Float64, ComplexF64)
    SV = TensorOperations.StridedView
    A = SV(view(randn(T, 6, 3), 1:2:6, :))
    B = SV(randn(T, 3, 3))
    X = SV(randn(T, 3, 3, 2, 2))
    storage = fill(T(NaN), 6, 3)
    C = SV(view(storage, 1:2:6, :))
    p = ((1,), (2,))
    q = ((1, 2), ())
    backend = StridedNative()
    for c in (false, true)
        a = c ? conj.(Array(A)) : Array(A)
        @test tensoradd!(C, A, ((2, 1), ()), c, 0.625, 0, backend) === C
        @test Array(C) ≈ 0.625 * transpose(a)
        @test tensortrace!(C, X, q, ((3,), (4,)), c, 1, 1, backend) === C
        trX = Array(X)[:, :, 1, 1] + Array(X)[:, :, 2, 2]
        @test Array(C) ≈ 0.625 * transpose(a) + (c ? conj.(trX) : trX)
        for b in (backend, StridedBLAS()), cb in (false, true)
            @test tensorcontract!(C, A, p, c, B, p, cb, q, 1, 0, b) === C
            @test Array(C) ≈ a * (cb ? conj.(Array(B)) : Array(B))
        end
    end
    @test all(isnan, storage[2:2:6, :])
end

@testset "BLAS validation precedes scalar conversion" begin
    A, B, C = randn(2, 2), randn(2, 2), zeros(2, 2)
    p = ((1,), (2,))
    q = ((1, 2), ())
    # A non-real coefficient cannot be converted to the element type of C.
    contract!(dst, perm) = tensorcontract!(
        dst, A, p, false, B, p, false, perm, 1 + im, 0, StridedBLAS()
    )
    @test_throws IndexError contract!(C, ((1, 1), ()))
    @test_throws DimensionMismatch contract!(zeros(2, 3), q)
    @test_throws ArgumentError contract!(A, q)
    @test_throws InexactError contract!(C, q)
end

@testset "Dense BLAS matrix coefficients" for T in (Float32, Float64, ComplexF32, ComplexF64)
    A, B = randn(T, 3, 4), randn(T, 4, 2)
    C = fill(T(NaN), 3, 2)
    p = ((1,), (2,))
    q = ((1, 2), ())
    backend = StridedBLAS()
    α, β = TensorOperations.One(), TensorOperations.Zero()
    @test tensorcontract!(C, A, p, false, B, p, false, q, α, β, backend) === C
    @test C ≈ A * B
    @test tensorcontract!(C, A, p, false, B, p, false, q, α, α, backend) === C
    @test C ≈ 2 * (A * B)
    @test tensorcontract!(C, A, p, true, B, p, true, q, T(2), T(-1), backend) === C
    @test C ≈ 2 * conj.(A * B) - 2 * (A * B) atol = precision(T)
    @test_throws IndexError tensorcontract!(C, A, p, false, B, p, false, ((1, 1), ()), α, β, backend)
    @test_throws DimensionMismatch tensorcontract!(A, A, p, false, B, p, false, q, α, β, backend)
end

@testset "BLAS input permutations and temporary storage" begin
    for alloc in (DefaultAllocator(), BufferAllocator(; sizehint = 8192), ManualAllocator())
        A = randn(ComplexF64, 2, 4, 3)
        B = randn(ComplexF64, 5, 4, 2)
        C = randn(ComplexF64, 2, 5, 3, 2)
        pA, pB, pC = ((1, 3), (2,)), ((2,), (1, 3)), ((1, 3, 2, 4), ())
        X = reshape(permutedims(A, (1, 3, 2)), 6, 4)
        Y = reshape(permutedims(B, (2, 1, 3)), 4, 10)
        for ca in (false, true), cb in (false, true)
            Z = (ca ? conj.(X) : X) * (cb ? conj.(Y) : Y)
            expected = permutedims(reshape(Z, 2, 3, 5, 2), (1, 3, 2, 4))
            old = copy(C)
            @test tensorcontract!(
                C, A, pA, ca, B, pB, cb, pC, 0.5 + 0.25im, -0.5 + 0.0im,
                StridedBLAS(), alloc
            ) === C
            @test C ≈ (0.5 + 0.25im) * expected - 0.5 * old
            if alloc isa BufferAllocator
                @test alloc.offset == 0
            end
        end
    end
end

@testset "BLAS vector contractions" for n in (0, 4)
    A = randn(ComplexF64, 3, n)
    x = randn(ComplexF64, n)
    y = randn(Float32, n)
    C = fill(ComplexF64(NaN), 3)
    backend = StridedBLAS()

    @tensor backend = backend C[i] = A[i, k] * x[k]
    @test C ≈ A * x
    @tensor backend = backend C[i] += x[k] * A[i, k]
    @test C ≈ 2 * (A * x)

    # An empty input can require conversion even when its packing cost is zero.
    fill!(C, NaN)
    @tensor backend = backend C[i] = A[i, k] * y[k]
    @test C ≈ A * y
end

@testset "BLAS reversed contraction avoids an output temporary" begin
    A = randn(ComplexF64, 2, 3, 4)
    B = randn(ComplexF64, 4, 5)
    C = zeros(ComplexF64, 5, 2, 3)
    alloc = BufferAllocator()
    # C[j, i, l] = A[i, l, k] * B[k, j] can be written directly as Bᵀ * Aᵀ.
    tensorcontract!(
        C, A, ((1, 2), (3,)), false, B, ((1,), (2,)), false,
        ((3, 1, 2), ()), 1, 0, StridedBLAS(), alloc
    )
    @test C ≈ reshape(transpose(reshape(A, 6, 4) * B), 5, 2, 3)
    @test alloc.max_offset == 0
end
