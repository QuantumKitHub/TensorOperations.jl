const StridedViewOrDiagonal = Union{StridedView, Diagonal}

select_backend(::typeof(tensoradd!), C::StridedView, A::StridedView) = StridedNative()
select_backend(::typeof(tensortrace!), C::StridedView, A::StridedView) = StridedNative()

select_backend(::typeof(tensorcontract!), C::StridedView, A::StridedView, B::StridedView) =
    eltype(C) <: LinearAlgebra.BlasFloat ? StridedBLAS() : StridedNative()
select_backend(::typeof(tensorcontract!), C::StridedViewOrDiagonal, A::StridedViewOrDiagonal, B::StridedViewOrDiagonal) =
    StridedNative()

#-------------------------------------------------------------------------------------------
# Force strided implementation on AbstractArray instances with Strided backend
#-------------------------------------------------------------------------------------------
const SV = StridedView

# Normalize coefficients in the caller so different scalar types share the same
# view construction and conjugation branches in the non-inlined helpers.
@inline function tensoradd!(
        C::AbstractArray,
        A::AbstractArray, pA::Index2Tuple, conjA::Bool,
        α::Number, β::Number,
        backend::StridedBackend, allocator = DefaultAllocator()
    )
    @nospecialize backend allocator

    # standardize input types for compilation time
    α′ = standardize_scalartype(C, α)
    β′ = standardize_scalartype(C, β)
    return _strided_add!(C, A, pA, conjA, α′, β′)
end

@noinline function _strided_add!(C, A, pA, conjA, α, β)
    p = linearize(pA)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA
        stridedtensoradd!(SV(C), conj(SV(A)), p, α, β)
    else
        stridedtensoradd!(SV(C), SV(A), p, α, β)
    end

    return C
end

@inline function tensortrace!(
        C::AbstractArray,
        A::AbstractArray, p::Index2Tuple, q::Index2Tuple, conjA::Bool,
        α::Number, β::Number,
        backend::StridedBackend, allocator = DefaultAllocator()
    )
    @nospecialize backend allocator

    # standardize input types for compilation time
    α′ = standardize_scalartype(C, α)
    β′ = standardize_scalartype(C, β)
    return _strided_trace!(C, A, p, q, conjA, α′, β′)
end

@noinline function _strided_trace!(C, A, p, q, conjA, α, β)
    p′ = linearize(p)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA
        stridedtensortrace!(SV(C), conj(SV(A)), p′, q, α, β)
    else
        stridedtensortrace!(SV(C), SV(A), p′, q, α, β)
    end

    return C
end

@inline function tensorcontract!(
        C::AbstractArray,
        A::AbstractArray, pA::Index2Tuple, conjA::Bool,
        B::AbstractArray, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple,
        α::Number, β::Number,
        backend::StridedBLAS, allocator = DefaultAllocator()
    )
    α′ = standardize_scalartype(C, α)
    β′ = standardize_scalartype(C, β)
    return _blas_contract_checked!(C, A, pA, conjA, B, pB, conjB, pAB, α′, β′, backend, allocator)
end

# Share the checks and BLAS setup across scalar representations such as One(), Zero() and T.
@noinline function _blas_contract_checked!(
        C::AbstractArray,
        A::AbstractArray, pA::Index2Tuple, conjA::Bool,
        B::AbstractArray, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple,
        α::Number, β::Number,
        backend::StridedBLAS, allocator
    )
    argcheck_tensorcontract(C, A, pA, B, pB, pAB)
    dimcheck_tensorcontract(C, A, pA, B, pB, pAB)

    (Base.mightalias(C, A) || Base.mightalias(C, B)) &&
        throw(ArgumentError("output tensor must not be aliased with input tensor"))

    pAB′ = linearize(pAB)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA && conjB
        blas_contract!(SV(C), conj(SV(A)), pA, conj(SV(B)), pB, pAB′, α, β, backend, allocator)
    elseif conjA
        blas_contract!(SV(C), conj(SV(A)), pA, SV(B), pB, pAB′, α, β, backend, allocator)
    elseif conjB
        blas_contract!(SV(C), SV(A), pA, conj(SV(B)), pB, pAB′, α, β, backend, allocator)
    else
        blas_contract!(SV(C), SV(A), pA, SV(B), pB, pAB′, α, β, backend, allocator)
    end

    return C
end

@inline function tensorcontract!(
        C::AbstractArray,
        A::AbstractArray, pA::Index2Tuple, conjA::Bool,
        B::AbstractArray, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple,
        α::Number, β::Number,
        backend::StridedNative, allocator = DefaultAllocator()
    )
    @nospecialize backend allocator

    # standardize input types for compilation time
    α′ = standardize_scalartype(C, α)
    β′ = standardize_scalartype(C, β)
    return _strided_contract!(C, A, pA, conjA, B, pB, conjB, pAB, α′, β′)
end

@noinline function _strided_contract!(C, A, pA, conjA, B, pB, conjB, pAB, α, β)
    pAB′ = linearize(pAB)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA && conjB
        stridedtensorcontract!(SV(C), conj(SV(A)), pA, conj(SV(B)), pB, pAB′, α, β)
    elseif conjA
        stridedtensorcontract!(SV(C), conj(SV(A)), pA, SV(B), pB, pAB′, α, β)
    elseif conjB
        stridedtensorcontract!(SV(C), SV(A), pA, conj(SV(B)), pB, pAB′, α, β)
    else
        stridedtensorcontract!(SV(C), SV(A), pA, SV(B), pB, pAB′, α, β)
    end

    return C
end

#-------------------------------------------------------------------------------------------
# StridedView implementation
#-------------------------------------------------------------------------------------------
struct Adder end
(::Adder)(x, y) = VectorInterface.add(x, y)
struct Scaler{T}
    α::T
end
(s::Scaler)(x) = scale(x, s.α)
(s::Scaler)(x, y) = scale(x * y, s.α)

function stridedtensoradd!(
        C::StridedView, A::StridedView, pA::IndexTuple, α::Number, β::Number,
    )
    argcheck_tensoradd(C, A, pA)
    dimcheck_tensoradd(C, A, pA)
    !istrivialpermutation(pA) && Base.mightalias(C, A) &&
        throw(ArgumentError("output tensor must not be aliased with input tensor"))
    Ap = permutedims(A, pA)
    if iszero(β)
        Strided._mapreducedim!(Scaler(α), nothing, nothing, size(C), (C, Ap))
    else
        Strided._mapreducedim!(Scaler(α), Adder(), Scaler(β), size(C), (C, Ap))
    end
    return C
end

function stridedtensortrace!(
        C::StridedView, A::StridedView, p::IndexTuple, q::Index2Tuple, α::Number, β::Number,
    )
    argcheck_tensortrace(C, A, p, q)
    dimcheck_tensortrace(C, A, p, q)
    Base.mightalias(C, A) &&
        throw(ArgumentError("output tensor must not be aliased with input tensor"))
    newsize = linearize(size(C), TupleTools.getindices(size(A), q[1]))
    stA = strides(A)
    newstrides = linearize(
        TupleTools.getindices(stA, p),
        TupleTools.getindices(stA, q[1]) .+ TupleTools.getindices(stA, q[2])
    )
    A′ = SV(A.parent, newsize, newstrides, A.offset, A.op)
    Strided._mapreducedim!(Scaler(α), Adder(), Scaler(β), newsize, (C, A′))
    return C
end

function stridedtensorcontract!(
        C::StridedView,
        A::StridedView, pA::Index2Tuple,
        B::StridedView, pB::Index2Tuple,
        pAB::IndexTuple,
        α::Number, β::Number,
        backend::StridedBLAS, allocator
    )

    blas_contract!(C, A, pA, B, pB, pAB, α, β, backend, allocator)
    return C
end

function stridedtensorcontract!(
        C::StridedView,
        A::StridedView, pA::Index2Tuple,
        B::StridedView, pB::Index2Tuple,
        pAB::IndexTuple,
        α::Number, β::Number
    )
    argcheck_tensorcontract(C, A, pA, B, pB, pAB)
    dimcheck_tensorcontract(C, A, pA, B, pB, pAB)

    sizeA = size(A)
    sizeB = size(B)
    csizeA = TupleTools.getindices(sizeA, pA[2])
    csizeB = TupleTools.getindices(sizeB, pB[1])
    osizeA = TupleTools.getindices(sizeA, pA[1])
    osizeB = TupleTools.getindices(sizeB, pB[2])

    AS = sreshape(permutedims(A, linearize(pA)), (osizeA..., one.(osizeB)..., csizeA...))
    BS = sreshape(
        permutedims(B, linearize(reverse(pB))),
        (one.(osizeA)..., osizeB..., csizeB...)
    )
    CS = sreshape(
        permutedims(C, invperm(pAB)),
        (osizeA..., osizeB..., one.(csizeA)...)
    )
    tsize = (osizeA..., osizeB..., csizeA...)

    Strided._mapreducedim!(Scaler(α), Adder(), Scaler(β), tsize, (CS, AS, BS))
    return C
end
