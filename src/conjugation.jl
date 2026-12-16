"""
    IdentityFlag()

Use the tensor operand as-is. This is the static equivalent of a `false` conjugation flag.
"""
struct IdentityFlag end
Base.Bool(::IdentityFlag) = false

"""
    ConjFlag()

Conjugate the tensor operand. This is the static equivalent of a `true` conjugation flag.
"""
struct ConjFlag end
Base.Bool(::ConjFlag) = true

const ConjugationFlag = Union{Bool, IdentityFlag, ConjFlag}

conjugationflag(conjugated::Bool) = conjugated ? ConjFlag() : IdentityFlag()
