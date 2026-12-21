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

# With prebuilt views only the conjugation branch and the kernel call remain.
# Let the inliner handle that case. Share view construction across coefficient
# types otherwise. Return C here to avoid passing view descriptors back by value.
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
    _strided_add!(C, A, pA, conjA, α′, β′)
    return C
end

function _strided_add!(C, A, pA, conjA, α, β)
    p = linearize(pA)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA
        stridedtensoradd!(SV(C), conj(SV(A)), p, α, β)
    else
        stridedtensoradd!(SV(C), SV(A), p, α, β)
    end

    return nothing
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
    _strided_trace!(C, A, p, q, conjA, α′, β′)
    return C
end

function _strided_trace!(C, A, p, q, conjA, α, β)
    p′ = linearize(p)

    # resolve conj flags and absorb into StridedView constructor to avoid type instabilities later on
    if conjA
        stridedtensortrace!(SV(C), conj(SV(A)), p′, q, α, β)
    else
        stridedtensortrace!(SV(C), SV(A), p′, q, α, β)
    end

    return nothing
end

# Fold One and Zero before validation only when conversion cannot fail.
_blas_matrix_coefficients(C, A, B, α, β) = false
function _blas_matrix_coefficients(
        C::Matrix{T}, A::Matrix{T}, B::Matrix{T},
        α::Union{T, One, Zero}, β::Union{T, One, Zero}
    ) where {T <: BlasFloat}
    return isconcretetype(T)
end

function _blas_matrix_coefficients(
        C::Vector{T}, A::Vector{T}, B::Matrix{T},
        α::Union{T, One, Zero}, β::Union{T, One, Zero}
    ) where {T <: BlasFloat}
    return isconcretetype(T)
end

@inline function tensorcontract!(
        C::AbstractArray,
        A::AbstractArray, pA::Index2Tuple, conjA::Bool,
        B::AbstractArray, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple,
        α::Number, β::Number,
        backend::StridedBLAS, allocator = DefaultAllocator()
    )
    Base.@constprop :none
    if _blas_matrix_coefficients(C, A, B, α, β)
        T = eltype(C)
        α′ = convert(T, α)
        β′ = convert(T, β)
        _blas_contract_checked!(C, A, pA, conjA, B, pB, conjB, pAB, α′, β′, backend, allocator)
        return C
    end

    # Validate before a potentially throwing conversion. Share the checks
    # across coefficient types on this path.
    @noinline _check_blas_contract(C, A, pA, B, pB, pAB)
    α′ = standardize_scalartype(C, α)
    β′ = standardize_scalartype(C, β)
    _blas_contract_setup!(C, A, pA, conjA, B, pB, conjB, pAB, α′, β′, backend, allocator)
    return C
end

# On the dense path the coefficients already have type T. Keep validation
# and setup together so small products need only one call from the wrapper.
function _blas_contract_checked!(
        C, A, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator
    )
    @inline _check_blas_contract(C, A, pA, B, pB, pAB)
    @inline _blas_contract_setup!(C, A, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator)
    return nothing
end

function _check_blas_contract(C, A, pA, B, pB, pAB)
    argcheck_tensorcontract(C, A, pA, B, pB, pAB)
    dimcheck_tensorcontract(C, A, pA, B, pB, pAB)

    (Base.mightalias(C, A) || Base.mightalias(C, B)) &&
        throw(ArgumentError("output tensor must not be aliased with input tensor"))
    return nothing
end

function _blas_contract_setup!(
        C, A, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator
    )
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

    return nothing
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
    _strided_contract!(C, A, pA, conjA, B, pB, conjB, pAB, α′, β′)
    return C
end

function _strided_contract!(C, A, pA, conjA, B, pB, conjB, pAB, α, β)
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

    return nothing
end

#-------------------------------------------------------------------------------------------
# StridedView implementation
#-------------------------------------------------------------------------------------------
struct Adder end
(::Adder)(x, y) = VectorInterface.add(x, y)
# `α * x` and `α * x * y`, for nonzero `α`
struct Scaler{T}
    α::T
end
@inline (s::Scaler)(x) = x * s.α
@inline (s::Scaler)(x, y) = x * y * s.α
# `β * c + x`, to compute `C = β * C + α * A` by updating `C` in place, for nonzero `β`
struct Rescaled{T}
    β::T
end
@inline (f::Rescaled)(c, x) = muladd(c, f.β, x)

# The kernels below are called through `Strided._mapreduce_order!`, skipping the overhead of
# `_mapreducedim!`. All views therefore have the full loop size, with zero strides along
# broadcast or reduced dimensions. Empty arrays and zero coefficients are handled separately,
# such that the kernels need no checks per element.

function stridedtensoradd!(
        C::StridedView, A::StridedView, pA::IndexTuple, α::Number, β::Number,
    )
    argcheck_tensoradd(C, A, pA)
    dimcheck_tensoradd(C, A, pA)
    !istrivialpermutation(pA) && Base.mightalias(C, A) &&
        throw(ArgumentError("output tensor must not be aliased with input tensor"))
    isempty(C) && return C
    if iszero(α)
        scale!(C, β)
        return C
    end
    A′ = unsafe_stridedview(A, size(C), unsafe_getindices(strides(A), pA))
    if iszero(β)
        Strided._mapreduce_order!(Scaler(α), nothing, nothing, (C, A′))
    else
        Strided._mapreduce_order!(Scaler(α), Rescaled(β), nothing, (C, A′))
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
    stA = strides(A)
    # loop over the dimensions of `C`, followed by the traced dimensions
    tsize = linearize(size(C), unsafe_getindices(size(A), q[1]))
    stAt = unsafe_getindices(stA, q[1]) .+ unsafe_getindices(stA, q[2])
    A′ = unsafe_stridedview(A, tsize, linearize(unsafe_getindices(stA, p), stAt))
    C′ = unsafe_stridedview(C, tsize, linearize(strides(C), map(zero, q[1])))
    if iszero(α) || isempty(C′) # `C` itself can be non-empty if a traced dimension is empty
        scale!(C, β)
    else
        # `scale` also zeroes `C` for `β = 0`, and is applied once per entry of `C`
        Strided._mapreduce_order!(Scaler(α), Adder(), Base.Fix2(scale, β), (C′, A′))
    end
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
    stA, stB = strides(A), strides(B)
    # loop over the dimensions of `C`, followed by the contracted dimensions
    tsize = linearize(size(C), unsafe_getindices(size(A), pA[2]))
    stAC = unsafe_getindices(linearize(unsafe_getindices(stA, pA[1]), map(zero, pB[2])), pAB)
    stBC = unsafe_getindices(linearize(map(zero, pA[1]), unsafe_getindices(stB, pB[2])), pAB)
    A′ = unsafe_stridedview(A, tsize, linearize(stAC, unsafe_getindices(stA, pA[2])))
    B′ = unsafe_stridedview(B, tsize, linearize(stBC, unsafe_getindices(stB, pB[1])))
    C′ = unsafe_stridedview(C, tsize, linearize(strides(C), map(zero, pA[2])))
    if iszero(α) || isempty(C′) # `C` itself can be non-empty if a contracted dimension is empty
        scale!(C, β)
    else
        Strided._mapreduce_order!(Scaler(α), Adder(), Base.Fix2(scale, β), (C′, A′, B′))
    end
    return C
end
