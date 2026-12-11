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
function tensoradd!(
        C::AbstractArray,
        A::AbstractArray, pA::Index2Tuple, conjA::Bool,
        α::Number, β::Number,
        backend::StridedBackend, allocator = DefaultAllocator()
    )
    @nospecialize backend allocator

    # standardize input types for compilation time
    α′ = standardize_scalartype(C, α)
    β′ = standardize_scalartype(C, β)
    p = linearize(pA)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA
        stridedtensoradd!(SV(C), conj(SV(A)), p, α′, β′)
    else
        stridedtensoradd!(SV(C), SV(A), p, α′, β′)
    end

    return C
end

function tensortrace!(
        C::AbstractArray,
        A::AbstractArray, p::Index2Tuple, q::Index2Tuple, conjA::Bool,
        α::Number, β::Number,
        backend::StridedBackend, allocator = DefaultAllocator()
    )
    @nospecialize backend allocator

    # standardize input types for compilation time
    α′ = standardize_scalartype(C, α)
    β′ = standardize_scalartype(C, β)
    p′ = linearize(p)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA
        stridedtensortrace!(SV(C), conj(SV(A)), p′, q, α′, β′)
    else
        stridedtensortrace!(SV(C), SV(A), p′, q, α′, β′)
    end

    return C
end

function tensorcontract!(
        C::AbstractArray,
        A::AbstractArray, pA::Index2Tuple, conjA::Bool,
        B::AbstractArray, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple,
        α::Number, β::Number,
        backend::StridedBLAS, allocator = DefaultAllocator()
    )
    argcheck_tensorcontract(C, A, pA, B, pB, pAB)
    dimcheck_tensorcontract(C, A, pA, B, pB, pAB)

    (Base.mightalias(C, A) || Base.mightalias(C, B)) &&
        throw(ArgumentError("output tensor must not be aliased with input tensor"))

    # standardize input types for compilation time
    α′ = standardize_scalartype(C, α)
    β′ = standardize_scalartype(C, β)
    pAB′ = linearize(pAB)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA && conjB
        blas_contract!(SV(C), conj(SV(A)), pA, conj(SV(B)), pB, pAB′, α′, β′, backend, allocator)
    elseif conjA
        blas_contract!(SV(C), conj(SV(A)), pA, SV(B), pB, pAB′, α′, β′, backend, allocator)
    elseif conjB
        blas_contract!(SV(C), SV(A), pA, conj(SV(B)), pB, pAB′, α′, β′, backend, allocator)
    else
        blas_contract!(SV(C), SV(A), pA, SV(B), pB, pAB′, α′, β′, backend, allocator)
    end

    return C
end

function tensorcontract!(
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
    pAB′ = linearize(pAB)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA && conjB
        stridedtensorcontract!(SV(C), conj(SV(A)), pA, conj(SV(B)), pB, pAB′, α′, β′)
    elseif conjA
        stridedtensorcontract!(SV(C), conj(SV(A)), pA, SV(B), pB, pAB′, α′, β′)
    elseif conjB
        stridedtensorcontract!(SV(C), SV(A), pA, conj(SV(B)), pB, pAB′, α′, β′)
    else
        stridedtensorcontract!(SV(C), SV(A), pA, SV(B), pB, pAB′, α′, β′)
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
# `β * c + α * a`, to compute `C = β * C + α * A` as a single map over `(C, C, A)`
struct Axpby{Tα, Tβ}
    α::Tα
    β::Tβ
end
(f::Axpby)(c, a) = VectorInterface.add(c, a, f.α, f.β)

# Views that are only handed to the Strided kernels are constructed with
# `unsafe_stridedview`, which skips the normalization of the strides of size 1 dimensions
# (the kernels never use those), and which can directly encode dimensions along which an
# array is broadcast or reduced as zero strides with the full size, so that `promoteshape`
# has nothing left to do.
#
# `p` has to be a valid permutation of the dimensions of `A`; this is not checked.
function unsafe_permutedview(A::StridedView, p::IndexTuple)
    return StridedViews.unsafe_stridedview(
        A, unsafe_getindices(size(A), p), unsafe_getindices(strides(A), p)
    )
end

function stridedtensoradd!(
        C::StridedView, A::StridedView, pA::IndexTuple, α::Number, β::Number,
    )
    argcheck_tensoradd(C, A, pA)
    dimcheck_tensoradd(C, A, pA)
    !istrivialpermutation(pA) && Base.mightalias(C, A) &&
        throw(ArgumentError("output tensor must not be aliased with input tensor"))
    isempty(C) && return C
    Ap = unsafe_permutedview(A, pA)
    # The sizes have been checked above, so this skips `_mapreducedim!` (which only adds the
    # handling of empty arrays and `promoteshape`) and calls the inlined pipeline entry
    # point directly. Inlining it here lets the compiler keep the views in registers instead
    # of passing them through a function call, which saves 5-20 ns for small arrays.
    if iszero(β)
        Strided._mapreduce_order!(Scaler(α), nothing, nothing, (C, Ap))
    else
        # a single pass over `C`, instead of an `initop` pass and a reduction kernel
        Strided._mapreduce_order!(Axpby(α, β), nothing, nothing, (C, C, Ap))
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
    szA, stA = size(A), strides(A)
    traceszA = TupleTools.getindices(szA, q[1])
    newsize = (size(C)..., traceszA...)
    A′ = StridedViews.unsafe_stridedview(
        A, newsize,
        (
            TupleTools.getindices(stA, p)...,
            (TupleTools.getindices(stA, q[1]) .+ TupleTools.getindices(stA, q[2]))...,
        )
    )
    # `C` is passed with its own size, so that it is still scaled by `β` if a traced
    # dimension is empty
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

    sizeA, stridesA = size(A), strides(A)
    sizeB, stridesB = size(B), strides(B)
    csizeA = TupleTools.getindices(sizeA, pA[2])
    osizeA = TupleTools.getindices(sizeA, pA[1])
    osizeB = TupleTools.getindices(sizeB, pB[2])
    tsize = (osizeA..., osizeB..., csizeA...)

    # loop over (outA..., outB..., contracted...), with zero strides along the dimensions
    # that an array does not have
    AS = StridedViews.unsafe_stridedview(
        A, tsize,
        (
            TupleTools.getindices(stridesA, pA[1])..., map(zero, osizeB)...,
            TupleTools.getindices(stridesA, pA[2])...,
        )
    )
    BS = StridedViews.unsafe_stridedview(
        B, tsize,
        (
            map(zero, osizeA)..., TupleTools.getindices(stridesB, pB[2])...,
            TupleTools.getindices(stridesB, pB[1])...,
        )
    )
    # `CS` has size 1 along the contracted dimensions, so that it is still scaled by `β` if
    # one of them is empty
    CS = StridedViews.unsafe_stridedview(
        C, (osizeA..., osizeB..., map(one, csizeA)...),
        (TupleTools.getindices(strides(C), invperm(pAB))..., map(zero, csizeA)...)
    )

    Strided._mapreducedim!(Scaler(α), Adder(), Scaler(β), tsize, (CS, AS, BS))
    return C
end
