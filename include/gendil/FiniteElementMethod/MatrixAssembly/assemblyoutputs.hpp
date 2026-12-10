// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Describe independent matrices that share one numerical assembly.
 *
 * Supply a format and optional selection policy, assembly strategy, and matrix
 * application backend to @ref gendil::Output. @ref gendil::Outputs collects these
 * requests in result order; neither factory allocates a matrix. Pass the
 * collection with a weak form,
 * context, and quadrature rules to @ref gendil::PrepareAssembly or
 * @ref gendil::AssembleSparseMatrices to obtain reusable storage or owned
 * assembled matrices.
 * @code
 * using namespace gendil;
 * using enum MatrixAssemblyType;
 * auto requests = Outputs(
 *    Output<CSR>(),
 *    Output<CSR>(DiagonalSelection{}));
 * @endcode
 * This requests the full matrix followed by its diagonal, both with the original
 * dimensions. @ref gendil::Compose combines transformations of one output.
 * Descriptors store arguments by value but preserve borrowing; policy data must
 * live through
 * preparation. See README.md for construction routes and the reuse workflow.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/outputconstruction.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/defaultbackend.hpp"
#include <tuple>
#include <type_traits>
#include <utility>

namespace gendil {

/**
 * Let preparation choose the construction route. Pass this empty option to
 * @ref Output or @ref Target. Supported CSR requests use direct accumulation;
 * others retain separate contributions for later reduction.
 */
struct AutoAssembly {};
/**
 * Require separate numerical contributions before finalization. Pass this empty
 * option to @ref Output or @ref Target. RawCOO retains duplicate coordinates;
 * canonical formats sum them using the reduction schedule cached by preparation.
 */
struct ViaRawCOO {};
/**
 * Require direct accumulation into CSR. Pass this empty option to @ref Output
 * or @ref Target with format @c CSR.
 * Preparation requires supported contiguous scalar/vector DG restrictions in one
 * trial/test cell-space pair. Unsupported requests are diagnosed; selected CSR
 * addresses may be analytical or stored explicitly.
 */
struct DirectDG {};

/**
 * Declare whether a custom global policy supports direct CSR preparation.
 * @tparam Policy Original custom global policy type passed to @ref Output,
 * before execution-space binding. Specialize this Boolean to @c true to promise
 * fixed coordinate selection and inserted values for the preparation. Local
 * policies qualify automatically; @ref DirichletElimination opts in below. This
 * does not bypass policy validation or source checks.
 */
template<class Policy>
inline constexpr bool enable_direct_assembly_policy = false;
template<>
inline constexpr bool enable_direct_assembly_policy<DirichletElimination> = true;

/**
 * Hold one destination's format, strategy, and application backend.
 * @ref Target constructs this descriptor; it stores choices by value, not matrix
 * data. @ref Output pairs it with an independent construction policy.
 *
 * @tparam Format Sparse storage format recorded in @c format.
 * @tparam Strategy Construction route held in @c strategy.
 * @tparam Backend Matrix-application backend held in @c backend.
 */
template<MatrixAssemblyType Format, class Strategy, class Backend>
struct SparseAssemblyTarget
{
   static constexpr auto format = Format;
   using strategy_type = Strategy;
   Strategy strategy;
   Backend backend;
};

/**
 * Describe a destination's sparse format, construction route, and backend.
 *
 * @tparam Format Sparse storage format: @c RawCOO, @c COO, @c CSR, @c CSC, or
 * optional @c HypreCSR.
 * @param[in] strategy Construction route, defaulting to @ref AutoAssembly.
 * @param[in] backend Matrix-application backend, defaulting to the build's choice.
 * @return A @ref SparseAssemblyTarget storing the choices by value, without
 * allocating a matrix. A target alone is not a complete @ref Outputs request.
 *
 * @ref DirectDG requires @c CSR. The backend controls matrix application;
 * @c KernelPolicy on the assembly call selects numerical execution. @c RawCOO
 * has no application backend.
 */
template<MatrixAssemblyType Format, class Strategy = AutoAssembly,
   class Backend = DefaultBackendFor_t<Format>>
auto Target(Strategy strategy = {}, Backend backend = {})
{
   static_assert(Format != MatrixAssemblyType::BSR && Format != MatrixAssemblyType::SGBSR,
      "Fused assembly targets support algebraic RawCOO-derived formats only.");
   static_assert(std::is_same_v<Strategy, AutoAssembly> ||
      std::is_same_v<Strategy, ViaRawCOO> || std::is_same_v<Strategy, DirectDG>,
      "Unknown sparse assembly strategy.");
   static_assert(!std::is_same_v<Strategy, DirectDG> || Format == MatrixAssemblyType::CSR,
      "DirectDG assembly requires CSR output.");
   return SparseAssemblyTarget<Format, Strategy, Backend>{strategy, std::move(backend)};
}

/**
 * Hold one requested matrix's destination and selection/insertion policy.
 * @ref Output supplies both by value; borrowed policy data remains borrowed.
 * Preparation consumes these choices to construct the actual matrix.
 *
 * @tparam TargetType Destination descriptor stored in @c target.
 * @tparam Policy Selection/insertion descriptor stored in @c policy.
 */
template<class TargetType, class Policy>
struct SparseAssemblyOutput
{
   TargetType target;
   Policy policy;
};

/**
 * Request one matrix with its own selection and construction choices.
 *
 * @tparam Format Sparse storage format supported by @ref Target.
 * @param[in] policy Selection/insertion policy; the default retains all contributions.
 * @param[in] strategy Construction route, defaulting to @ref AutoAssembly.
 * @param[in] backend Matrix-application backend, defaulting to the build's choice.
 * @return A @ref SparseAssemblyOutput to place in @ref Outputs. Selection preserves
 * algebraic numbering and dimensions; it does not invert diagonal or block matrices.
 *
 * Use @ref Compose in local/global order for multiple policies. For a strategy
 * alone, write <tt>Output&lt;CSR&gt;(Compose(), DirectDG{})</tt>. Preparation checks
 * policy
 * extents, including square/common-numbering requirements for
 * @ref DirichletElimination and @ref BlockDiagonalSelection. Arguments are stored
 * by value with borrowing preserved; keep referenced policy data valid through
 * preparation.
 */
template<MatrixAssemblyType Format, class Policy = details::OutputPolicySequence<>,
   class Strategy = AutoAssembly, class Backend = DefaultBackendFor_t<Format>>
auto Output(Policy policy = {}, Strategy strategy = {}, Backend backend = {})
{
   static_assert(details::IsOutputPolicy<Policy>, "Output requires an output construction policy.");
   auto target = Target<Format>(strategy, std::move(backend));
   return SparseAssemblyOutput<decltype(target), Policy>{std::move(target), std::move(policy)};
}

/**
 * Hold output requests in their eventual result order.
 * @ref Outputs owns the supplied descriptors in @c requests; matrices are built
 * later.
 *
 * @tparam Requests Descriptor types in the order matrices will be returned.
 */
template<class... Requests>
struct SparseAssemblyOutputs { std::tuple<Requests...> requests; };

/**
 * Collect one or more @ref Output requests for shared numerical evaluation.
 *
 * @param[in] requests Descriptors in the desired matrix result order.
 * @return An owning @ref SparseAssemblyOutputs collection for @ref PrepareAssembly
 * or @ref AssembleSparseMatrices, with borrowing inside its arguments preserved.
 * Move the collection into preparation when it contains move-only backends.
 * An empty request list is rejected.
 *
 * Assembly computes each weighted contribution once, then dispatches it to each
 * output; storage, address resolution, and finalization remain per-output work.
 */
template<class... Requests>
auto Outputs(Requests... requests)
{
   static_assert(sizeof...(Requests) != 0, "Outputs requires at least one result.");
   return SparseAssemblyOutputs<Requests...>{{std::move(requests)...}};
}

} // namespace gendil
