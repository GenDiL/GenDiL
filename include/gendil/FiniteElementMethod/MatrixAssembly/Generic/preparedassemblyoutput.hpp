// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Build each requested matrix and its cached numerical destinations.
 *
 * These internal helpers take a shared @ref gendil::details::AssemblyStructure
 * and output requests, apply their policies, and return owners of matrix storage
 * and execution maps. Preparation records structure and fixed insertions;
 * @ref gendil::AssembleInto evaluates weak-form values later.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/assemblyoutputs.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/outputcontribution.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/preparedsparsematrixassembly.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/preparedpolicies.hpp"
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace gendil::details {

/**
 * @brief Determine whether every policy permits direct assembly selection.
 *
 * @tparam Policy Output policy descriptor or @c OutputPolicySequence to inspect.
 * The inherited @c value reports eligibility. @ref FilterStage::Local policies
 * qualify automatically; @ref FilterStage::Global policies must opt in through
 * @ref enable_direct_assembly_policy. Source eligibility is checked separately.
 */
template<class Policy, bool = HasValidOutputPolicyStage<Policy>>
struct CanLowerPreparedPolicy : std::false_type {};
template<class Policy>
struct CanLowerPreparedPolicy<Policy, true> : std::bool_constant<
   Policy::stage == FilterStage::Local || enable_direct_assembly_policy<Policy>> {};
template<class... Policies>
struct CanLowerPreparedPolicy<OutputPolicySequence<Policies...>, false>
   : std::bool_constant<(CanLowerPreparedPolicy<Policies>::value && ...)> {};

/**
 * @brief Check whether source restrictions permit direct DG assembly.
 *
 * @param[in] structure Original blocks and recorded restriction eligibility.
 * @param[in] selected_piece Source piece to inspect, or @c InactiveAssemblyEntry
 * to inspect all blocks.
 * @return Whether the selected sources form one eligible trial/test cell-space
 * pair. Empty sources use recorded eligibility.
 *
 * This does not check addressing of the final selected CSR pattern.
 */
inline bool DirectSourceEligible(const AssemblyStructure& structure,
   GlobalIndex selected_piece = InactiveAssemblyEntry)
{
   GlobalIndex test_part = InactiveAssemblyEntry, trial_part = InactiveAssemblyEntry;
   if (selected_piece != InactiveAssemblyEntry && !structure.piece_direct_eligible.empty())
   {
      GENDIL_VERIFY(selected_piece < structure.piece_direct_eligible.size(),
         "Direct assembly target has no source piece.");
      if (!structure.piece_direct_eligible[selected_piece]) return false;
   }
   for (const auto& block : structure.blocks)
   {
      if (selected_piece != InactiveAssemblyEntry && block.piece != selected_piece) continue;
      if (!block.direct_eligible) return false;
      if (test_part == InactiveAssemblyEntry)
      { test_part = block.test_part; trial_part = block.trial_part; }
      if (test_part != block.test_part || trial_part != block.trial_part) return false;
   }
   if (test_part == InactiveAssemblyEntry)
      return selected_piece == InactiveAssemblyEntry ? structure.empty_direct_eligible :
         (structure.piece_direct_eligible.empty() || structure.piece_direct_eligible[selected_piece]);
   return true;
}

/**
 * @brief Allocate a matrix and cache destinations for selected contributions.
 *
 * @param[in] structure Original source coordinates, blocks, and matrix extents.
 * @param[in] stream Retained sources and fixed insertions for this matrix.
 * @param[in] target Format, strategy, and backend request; its backend is moved
 * into the returned owner.
 * @param[in] selected_piece Source piece for the eligibility check, or
 * @c InactiveAssemblyEntry for all sources.
 * @return A @ref PreparedSparseMatrixAssembly owning storage and execution maps,
 * before numerical assembly.
 * @tparam KernelPolicy Execution policy for preparing numerical storage.
 * @tparam PoliciesPermitDirect Whether all output policies admit direct assembly.
 * @tparam Format Requested sparse matrix format.
 * @tparam Strategy Construction strategy selected by @p target.
 * @tparam Backend Matrix application backend selected by @p target.
 *
 * @ref AutoAssembly may fall back to stream assembly; @ref DirectDG requires
 * source and policy admission. The initial atomic flag covers partition
 * destinations; source-target binding disables it for cell-owned phases.
 */
template<class KernelPolicy, bool PoliciesPermitDirect, MatrixAssemblyType Format,
   class Strategy, class Backend>
auto PrepareTargetLeaf(const AssemblyStructure& structure,
   const std::vector<OutputContribution>& stream,
   SparseAssemblyTarget<Format, Strategy, Backend> target,
   GlobalIndex selected_piece = InactiveAssemblyEntry)
{
   constexpr bool explicit_direct = std::is_same_v<Strategy, DirectDG>;
   static_assert(!explicit_direct || PoliciesPermitDirect,
      "DirectDG requires enable_direct_assembly_policy for every custom global policy.");
   const bool eligible = DirectSourceEligible(structure, selected_piece);
   if constexpr (explicit_direct)
      GENDIL_VERIFY(eligible,
         "DirectDG requires contiguous DG restrictions within one trial/test cell-space pair.");
   const bool direct = Format == MatrixAssemblyType::CSR && PoliciesPermitDirect && eligible &&
      !std::is_same_v<Strategy, ViaRawCOO>;
   return PrepareSparseMatrixAssembly<Format, KernelPolicy>(structure, stream,
      std::move(target.backend), direct, structure.partition);
}

/**
 * @brief Borrow a copyable execution handle for one output.
 * @param[in] leaf Owner of the output's maps and numerical buffers.
 * @return A copy of @c leaf.execution; it does not extend the storage lifetime.
 */
template<class Leaf>
auto OutputExecution(const Leaf& leaf) { return leaf.execution; }
/**
 * @brief Borrow the matrix owned by one output.
 * @param[in] leaf Output owner that must outlive the returned reference.
 * @return A const reference to @c leaf.matrix; no data is copied.
 */
template<class Leaf>
const auto& BorrowOutput(const Leaf& leaf) { return leaf.matrix; }
/**
 * @brief Transfer one output's matrix into the result.
 * @param[in,out] leaf Output owner whose @c matrix is moved from.
 * @return The owned matrix. The enclosing preparation must be consumed.
 */
template<class Leaf>
auto TakeOutput(Leaf& leaf) { return std::move(leaf.matrix); }
/**
 * @brief Prepare one requested matrix from shared source coordinates.
 *
 * @param[in] structure Original coordinates, source blocks, and matrix extents.
 * @param[in] request Target and output policy; its backend is transferred into
 * the returned owner.
 * @return Owned matrix storage and cached assembly maps, with policy decisions
 * and fixed insertions snapshotted before weak-form values are evaluated.
 * @tparam KernelPolicy Execution policy for policy evaluation and storage setup.
 * @tparam TargetType Sparse target descriptor carried by @p request.
 * @tparam Policy Output construction policy carried by @p request.
 */
template<class KernelPolicy, class TargetType, class Policy>
auto PrepareAssemblyOutput(const AssemblyStructure& structure,
   SparseAssemblyOutput<TargetType, Policy> request)
{
   auto stream = PrepareOutputStream<KernelPolicy>(structure, request.policy);
   using Sequence = decltype(AsOutputPolicySequence(request.policy));
   return PrepareTargetLeaf<KernelPolicy, CanLowerPreparedPolicy<Sequence>::value>(
      structure, stream, std::move(request.target));
}

} // namespace gendil::details
