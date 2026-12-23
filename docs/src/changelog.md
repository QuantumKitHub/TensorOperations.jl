# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased](https://github.com/QuantumKitHub/TensorOperations.jl/compare/v5.8.6...HEAD)

### Added

### Changed

### Deprecated

### Removed

### Fixed

### Performance

## [5.8.6](https://github.com/QuantumKitHub/TensorOperations.jl/compare/v5.8.5...v5.8.6) - 2026-12-22

### Changed

- The minimum supported versions are now Strided 2.7 and StridedViews 0.5.5 ([#334](https://github.com/QuantumKitHub/TensorOperations.jl/pull/334)).
- Real scalars are standardized to `real(scalartype(C))` for complex output tensors `C`, avoiding complex-by-complex scaling ([#334](https://github.com/QuantumKitHub/TensorOperations.jl/pull/334)).

### Fixed

- The Enzyme rules accept any activity annotation for the allocator, `AMDAllocator` and `BufferAllocator` are marked inactive for Enzyme, and the rules for `tensoralloc` only apply to `AbstractArray` types, so custom wrapper types allocate correctly ([#337](https://github.com/QuantumKitHub/TensorOperations.jl/pull/337)).
- The Enzyme rules are no longer inlined ([#343](https://github.com/QuantumKitHub/TensorOperations.jl/pull/343)).

### Performance

- The Strided backend has less overhead for small arrays: `tensoradd!`, trace and contraction call the Strided kernels directly with views that are built without normalizing their strides, and zero `α` is handled up front ([#334](https://github.com/QuantumKitHub/TensorOperations.jl/pull/334)).
- `blas_contract!` skips costing the swapped contraction order when the given order needs no copies ([#334](https://github.com/QuantumKitHub/TensorOperations.jl/pull/334)).
- The tensor macros and Mooncake pullbacks no longer box captured variables in closures ([#345](https://github.com/QuantumKitHub/TensorOperations.jl/pull/345)).

## [5.8.5](https://github.com/QuantumKitHub/TensorOperations.jl/compare/v5.8.4...v5.8.5) - 2026-12-02

### Changed

- Compat with JLArrays is extended to include 0.5 ([#326](https://github.com/QuantumKitHub/TensorOperations.jl/pull/326)).

### Fixed

- In tensor index notation, `r[;]` now denotes a tensor with no indices, just like `r[]` ([#325](https://github.com/QuantumKitHub/TensorOperations.jl/issues/325)).

## [5.8.4](https://github.com/QuantumKitHub/TensorOperations.jl/compare/v5.8.3...v5.8.4) - 2026-11-16

### Fixed

- Reverse-mode differentiation with ChainRules, Enzyme and Mooncake gives correct gradients when temporaries are allocated with `ManualAllocator`: temporaries needed in the reverse pass are no longer freed, and their shadows are zero-initialized ([#327](https://github.com/QuantumKitHub/TensorOperations.jl/pull/327)).

## [5.8.3](https://github.com/QuantumKitHub/TensorOperations.jl/compare/v5.8.2...v5.8.3) - 2026-11-02

### Added

- `cuTENSORBackend` accepts a `workspace` keyword (`:min`, `:default` or `:max`) to set cuTENSOR's workspace preference for contractions ([#318](https://github.com/QuantumKitHub/TensorOperations.jl/pull/318)).

### Changed

- Compat with GPUArrays is extended to include 12, and with JLArrays to include 0.4 ([#313](https://github.com/QuantumKitHub/TensorOperations.jl/pull/313)).

### Fixed

- `ncon` can be differentiated with Zygote, including networks with traces ([#314](https://github.com/QuantumKitHub/TensorOperations.jl/pull/314)).
- `ncon` accepts traces in networks whose index lists are given as row matrices, e.g. `[1 1 -1]` ([#314](https://github.com/QuantumKitHub/TensorOperations.jl/pull/314)).
- Contractions using the `StridedBLAS` backend no longer heap allocate a view of an input tensor when an allocator such as Bumper's is used ([#273](https://github.com/QuantumKitHub/TensorOperations.jl/issues/273), [#314](https://github.com/QuantumKitHub/TensorOperations.jl/pull/314)).
- `BufferAllocator` now records the full buffer size a pass needs when it overflows its limit, so it no longer under-sizes the buffer on resize and fits everything on the next pass ([#310](https://github.com/QuantumKitHub/TensorOperations.jl/pull/310)).
- The ChainRules, Enzyme and Mooncake rules cover `tensorfree!(C)` and `tensorfree!(C, allocator)`; the ChainRules rule previously had the wrong signature ([#321](https://github.com/QuantumKitHub/TensorOperations.jl/pull/321)).

### Performance

- `ncon` has significantly less overhead: the network analysis and contraction tree construction are type stable, and every pairwise contraction goes through a single dynamic dispatch ([#314](https://github.com/QuantumKitHub/TensorOperations.jl/pull/314)).
- Contractions of `Array`s that require a permuted copy of an input no longer suffer from a type instability ([#314](https://github.com/QuantumKitHub/TensorOperations.jl/pull/314)).
- Index labels given as vectors, as in `ncon` or the method syntax `tensorcontract(IC, A, IA, B, IB)`, are converted to index permutations in a type-stable manner, which avoids compiling the conversion for every combination of numbers of indices ([#314](https://github.com/QuantumKitHub/TensorOperations.jl/pull/314)).
- `ncon` partitions its intermediates as `(open indices of A; open indices of B)` instead of placing all indices in the codomain, which avoids repartitioning copies for tensor types such as `TensorMap`s with symmetries ([#311](https://github.com/QuantumKitHub/TensorOperations.jl/issues/311), [#312](https://github.com/QuantumKitHub/TensorOperations.jl/pull/312)).

## [5.8.2](https://github.com/QuantumKitHub/TensorOperations.jl/compare/v5.8.1...v5.8.2) - 2026-09-30

### Changed

- Compat with VectorInterface is extended to include 0.7 ([#306](https://github.com/QuantumKitHub/TensorOperations.jl/pull/306)).

### Fixed

- `dβ` in the Enzyme rule for `tensoradd!` when an `Active` `β` is zero: `C` was cached based on the value of `β` instead of its activity ([#307](https://github.com/QuantumKitHub/TensorOperations.jl/pull/307)).
- The Enzyme rules no longer write into a shadow that aliases the primal (`dval === val`) under runtime activity, and skip the unneeded copy of `C` ([#305](https://github.com/QuantumKitHub/TensorOperations.jl/pull/305)).

### Performance

- The ChainRules rules no longer copy or retain `C` when `β = Zero()` ([#308](https://github.com/QuantumKitHub/TensorOperations.jl/pull/308)).

## [5.8.1](https://github.com/QuantumKitHub/TensorOperations.jl/compare/v5.8.0...v5.8.1) - 2026-09-15

### Added

- `tensorfree!` for GPU arrays with `DefaultAllocator` ([#300](https://github.com/QuantumKitHub/TensorOperations.jl/pull/300)).

## [5.8.0](https://github.com/QuantumKitHub/TensorOperations.jl/compare/v5.7.0...v5.8.0) - 2026-08-13

### Added

- `TBLISBackend`, an opt-in backend routing `tensoradd!`, `tensortrace!` and `tensorcontract!` through [TBLIS.jl](https://github.com/QuantumKitHub/TBLIS.jl), available as a package extension. This supersedes the standalone TensorOperationsTBLIS.jl ([#290](https://github.com/QuantumKitHub/TensorOperations.jl/pull/290)).
- Buffer-backed allocators for GPU array types, which serve temporaries from a single preallocated device buffer: `CUDABufferAllocator`, `AMDBufferAllocator` and `JLBufferAllocator` ([#293](https://github.com/QuantumKitHub/TensorOperations.jl/pull/293), [#295](https://github.com/QuantumKitHub/TensorOperations.jl/pull/295), [#296](https://github.com/QuantumKitHub/TensorOperations.jl/pull/296)).

### Fixed

- Plan leak in the cuTENSOR implementation of `tensortrace!`, which retained the reduction workspace until finalization ([#294](https://github.com/QuantumKitHub/TensorOperations.jl/pull/294)).

### Performance

- `tensoradd!` bypasses `PermutedDimsArray` for `Diagonal` arguments ([#297](https://github.com/QuantumKitHub/TensorOperations.jl/pull/297)).
