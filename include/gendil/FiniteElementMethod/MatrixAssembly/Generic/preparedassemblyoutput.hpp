// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Build each requested matrix and its cached numerical destinations.
 *
 * These internal helpers take a shared @ref gendil::details::AssemblyStructure
 * and output requests, apply their policies, and return owners of matrix storage
 * and execution maps. Preparing an ordinary request produces one matrix;
 * preparing a @ref gendil::PiecewiseOutput produces separate cell and interface
 * matrices plus one matrix for global insertions. All use the original
 * algebraic dimensions.
 * Preparation records structure and fixed insertions;
 * @ref gendil::AssembleInto evaluates weak-form values later.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/assemblyoutputs.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/outputcontribution.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/preparedsparsematrixassembly.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/preparedpolicies.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/pieceassemblymap.hpp"
#include "gendil/Algebra/SparseMatrixTypes/Composite/piecewisematrix.hpp"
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
 * @brief Expand source-block routing into one piece index per scalar source.
 * @param[in] structure Original contribution blocks with source-slot ranges
 * and destination piece identities.
 * @return A host vector of length @c structure.source_count. Covered slots
 * contain the block's piece index; uncovered slots contain @c InactiveAssemblyEntry.
 * Piece indices follow cell parts, then cross-part interfaces. They are not
 * offsets into a matrix's values. Invalid block ranges or overflow are rejected.
 */
inline std::vector<GlobalIndex> SourcePieces(const AssemblyStructure& structure)
{
   std::vector<GlobalIndex> pieces(structure.source_count, InactiveAssemblyEntry);
   for (const auto& block : structure.blocks)
   {
      const auto count = CheckedMultiply(block.test_count, block.trial_count,
         "Assembly block extent overflow.");
      GENDIL_VERIFY(block.begin <= structure.source_count && count <= structure.source_count - block.begin,
         "Assembly block lies outside its logical source extent.");
      for (GlobalIndex i = 0; i < count; ++i) pieces[block.begin + i] = block.piece;
   }
   return pieces;
}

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
 * @brief Own the matrices and routing needed to update one additive output.
 *
 * @ref PrepareAssemblyOutput builds this from selected contributions and the
 * requested formats. @c leaves owns the cell and interface matrix preparations;
 * @c insertions owns a canonical COO preparation for entries created by global
 * policies. Their sum is the logical operator exposed by @ref BorrowOutput or
 * @ref TakeOutput. No numerical weak-form values are evaluated during preparation.
 *
 * @tparam Leaves Tuple of @ref PreparedSparseMatrixAssembly owners, ordered by
 * cell parts followed by cross-part interfaces.
 * @tparam Insertions Preparation type owning the once-per-output insertion matrix.
 *
 * Each update calls @ref Reset, emits through @c execution, then calls
 * @ref Finish. The execution handle borrows arrays owned here and in the child
 * preparations. The enclosing driver orders these phases and completes device
 * work before results are used or storage is released; updates must not overlap.
 */
template<class Leaves, class Insertions>
struct PreparedPiecewiseOutput
{
   /// Concrete cell/interface matrices and their cached assembly metadata.
   Leaves leaves;
   /// Fixed global insertions, reduced independently of the routed pieces.
   Insertions insertions;
   /// Original source slot to destination piece; owns @c execution's routing data.
   SyncHostDeviceArray<GlobalIndex> source_pieces;
   /// Borrowed numerical map/writer captured by the shared traversal.
   PieceOutputExecution<std::tuple_size_v<Leaves>> execution;
   /// Common algebraic dimensions, including empty regions in individual pieces.
   GlobalIndex num_rows = 0, num_cols = 0;

   /**
    * @brief Start an overwrite update of every piece's numerical buffers.
    * Restores source slots to zero and fixed insertion values once in
    * @c insertions. Coordinates, routing, and allocations remain unchanged.
    * This delegates to each child preparation and does not wait for device work.
    */
   void Reset()
   {
      std::apply([](auto&... leaf) { (leaf.Reset(), ...); }, leaves);
      insertions.Reset();
   }
   /**
    * @brief Complete each piece's cached reduction into its final matrix values.
    * Emission must be complete or ordered before this call. RawCOO and direct
    * CSR pieces need no reduction; other pieces overwrite their canonical values.
    * This method does not wait for device completion.
    */
   void Finish()
   {
      std::apply([](auto&... leaf) { (leaf.Finish(), ...); }, leaves);
      insertions.Finish();
   }
};

/**
 * @brief Borrow a copyable execution handle for one output.
 * @param[in] leaf Owner of the output's maps and numerical buffers.
 * @return A copy of @c leaf.execution; it does not extend the storage lifetime.
 */
template<class Leaf>
auto OutputExecution(const Leaf& leaf) { return leaf.execution; }
/**
 * @brief Borrow the routed numerical sink for a piecewise output.
 * @param[in] output Owner of piece storage and source-to-piece routing.
 * @return A copy of @c output.execution borrowing those allocations.
 */
template<class Leaves, class Insertions>
auto OutputExecution(const PreparedPiecewiseOutput<Leaves, Insertions>& output)
{
   return output.execution;
}

/**
 * @brief Borrow the matrix owned by one output.
 * @param[in] leaf Output owner that must outlive the returned reference.
 * @return A const reference to @c leaf.matrix; no data is copied.
 */
template<class Leaf>
const auto& BorrowOutput(const Leaf& leaf) { return leaf.matrix; }
/**
 * @brief View the separately stored matrices as one additive operator.
 * @param[in] output Preparation that must remain alive, unmoved, and unconsumed
 * during use.
 * @return A @ref PiecewiseMatrix containing const references to every piece and
 * the insertion matrix. Copying this lightweight result does not copy values;
 * later updates to @p output are visible through it.
 */
template<class Leaves, class Insertions>
auto BorrowOutput(const PreparedPiecewiseOutput<Leaves, Insertions>& output)
{
   auto pieces = std::apply([](const auto&... leaf)
      { return std::tuple<const std::remove_reference_t<decltype(leaf.matrix)>&...>{leaf.matrix...}; },
      output.leaves);
   return PiecewiseMatrix<decltype(pieces), const std::remove_reference_t<decltype(output.insertions.matrix)>&>{
      output.num_rows, output.num_cols, std::move(pieces), output.insertions.matrix, {}};
}

/**
 * @brief Transfer one output's matrix into the result.
 * @param[in,out] leaf Output owner whose @c matrix is moved from.
 * @return The owned matrix. The enclosing preparation must be consumed.
 */
template<class Leaf>
auto TakeOutput(Leaf& leaf) { return std::move(leaf.matrix); }
/**
 * @brief Transfer the piece matrices into an owning additive operator.
 * @param[in,out] output Preparation whose child matrices are moved from.
 * @return A @ref PiecewiseMatrix owning the cell, interface, and insertion matrices.
 * The enclosing preparation must be consumed; borrowed results cannot be reused.
 */
template<class Leaves, class Insertions>
auto TakeOutput(PreparedPiecewiseOutput<Leaves, Insertions>& output)
{
   auto pieces = std::apply([](auto&... leaf)
      { return std::tuple{std::move(leaf.matrix)...}; }, output.leaves);
   auto insertions = std::move(output.insertions.matrix);
   return PiecewiseMatrix<decltype(pieces), decltype(insertions)>{
      output.num_rows, output.num_cols, std::move(pieces), std::move(insertions), {}};
}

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

/**
 * @brief Prepare independently stored pieces of one requested logical matrix.
 *
 * @param[in] structure Partition contribution coordinates, routing, and extents.
 * @param[in] request Cell/interface targets and the policy for their combined
 * output. Target backends are transferred into the resulting matrix owners.
 * @return A @ref PreparedPiecewiseOutput with reusable storage and borrowed
 * execution maps, ready for numerical assembly.
 * @tparam KernelPolicy Execution space for policy evaluation and storage setup.
 * @tparam Cells Tuple of targets in partition cell-part order.
 * @tparam Interfaces Tuple of targets in cross-part interior-face order.
 * @tparam Policy Construction policy applied to the complete logical output.
 *
 * Selection and global insertion ordering are resolved before retained original
 * contributions are divided among pieces. Inserted entries go once to a dedicated
 * canonical COO matrix, including when no original entries remain. Each routed
 * matrix uses its own format, strategy, and direct-assembly eligibility; all keep
 * the common algebraic dimensions. Nonpartition inputs, incomplete target lists,
 * and unrouted retained sources are rejected.
 */
template<class KernelPolicy, class Cells, class Interfaces, class Policy>
auto PrepareAssemblyOutput(const AssemblyStructure& structure,
   PiecewiseAssemblyOutput<Cells, Interfaces, Policy> request)
{
   GENDIL_VERIFY(structure.partition, "PiecewiseOutput requires a partition integration domain.");
   GENDIL_VERIFY(std::tuple_size_v<Cells> == structure.cell_piece_count &&
      std::tuple_size_v<Interfaces> == structure.interface_piece_count,
      "PiecewiseOutput targets must cover every cell part and cross-part interior-face part in order.");
   using Sequence = decltype(AsOutputPolicySequence(request.policy));
   constexpr bool direct = CanLowerPreparedPolicy<Sequence>::value;
   const auto stream = PrepareOutputStream<KernelPolicy>(structure, request.policy);
   const auto source_piece = SourcePieces(structure);
   std::vector<std::vector<OutputContribution>> streams(
      structure.cell_piece_count + structure.interface_piece_count);
   std::vector<OutputContribution> insertions;
   for (const auto& entry : stream)
   {
      if (entry.source == InactiveAssemblyEntry) insertions.push_back(entry);
      else
      {
         GENDIL_VERIFY(source_piece[entry.source] < streams.size(),
            "PiecewiseOutput received an unrouted assembly contribution.");
         streams[source_piece[entry.source]].push_back(entry);
      }
   }
   auto targets = std::tuple_cat(std::move(request.cells), std::move(request.interfaces));
   auto leaves = [&]<size_t... I>(std::index_sequence<I...>)
   {
      return std::tuple{PrepareTargetLeaf<KernelPolicy, direct>(structure, streams[I],
         std::move(std::get<I>(targets)), static_cast<GlobalIndex>(I))...};
   }(std::make_index_sequence<std::tuple_size_v<decltype(targets)>>{});
   auto inserted = PrepareSparseMatrixAssembly<MatrixAssemblyType::COO, KernelPolicy>(
      structure, insertions, DefaultBackendFor_t<MatrixAssemblyType::COO>{}, false, false);
   auto routes = MakePreparedArray(source_piece);
   constexpr size_t count = std::tuple_size_v<decltype(leaves)>;
   auto execution = std::apply([&](const auto&... leaf)
   {
      return PieceOutputExecution<count>{{
         ReadPreparedArray<is_device_configuration_v<KernelPolicy>>(routes),
         MakePieceEntryMaps(leaf.execution...)}, MakePieceEntryWriters(leaf.execution...)};
   }, leaves);
   return PreparedPiecewiseOutput<decltype(leaves), decltype(inserted)>{
      std::move(leaves), std::move(inserted), std::move(routes), execution,
      structure.num_rows, structure.num_cols};
}

} // namespace gendil::details
