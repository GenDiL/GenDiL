// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Select contributions and fixed insertions before numerical assembly.
 *
 * Supply original coordinates, matrix dimensions, and output policies to
 * @ref gendil::details::PrepareOutputStream. It returns an owning host vector of
 * @ref gendil::details::OutputContribution records, preserving source-slot
 * identities for later numerical assembly.
 * Inserted records hold fixed values and have no original source. Duplicates
 * remain separate until output storage combines them when its format requires.
 *
 * Policies run left to right, with @ref gendil::FilterStage::Local selection
 * stages before @ref gendil::FilterStage::Global stages that may also insert
 * entries. Each stage preserves survivor order, then appends insertions in
 * @c InsertedEntry index order. Insertions meet only later predicates;
 * an empty stream still receives insertions. Matrix dimensions and algebraic
 * numbering are unchanged.
 *
 * For example, <tt>Compose(DiagonalSelection{}, DirichletElimination{essential})</tt>
 * keeps unconstrained diagonal contributions and inserts unit diagonals at
 * essential DoFs. These decisions and constants are fixed during preparation;
 * changing their effect requires preparing the output again.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/outputconstruction.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/outputcontribution.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoooutputconstruction.hpp"
#include <vector>

namespace gendil::details {

/**
 * @brief Mark records retained by a bound coordinate predicate.
 *
 * @param[in] entries Preallocated input of @p count contribution records,
 * including earlier insertions; records are unchanged.
 * @param[in] count Number of records to inspect.
 * @param[in] policy Bound policy supplying the @c Keep predicate.
 * @param[out] flags Preallocated buffer of @p count flags, each overwritten with
 * one when @c policy.Keep(row,col) retains the record, zero otherwise.
 * @tparam OnDevice Select device execution when @c true, host execution otherwise.
 * @tparam Policy Kernel-copyable bound policy type.
 *
 * The policy and both arrays must be usable in the space selected by @p OnDevice
 * and remain valid until completion. Wait before reading @p flags on the host.
 */
template<bool OnDevice, class Policy>
void FlagPreparedStream(const OutputContribution* entries, GlobalIndex count,
   const Policy& policy, GlobalIndex* flags)
{
   KernelLoop<OnDevice>(count,
      [=] GENDIL_HOST_DEVICE (GlobalIndex i)
      { flags[i] = policy.Keep(entries[i].row, entries[i].col) ? 1 : 0; });
}

/**
 * @brief Write fixed insertions with no original source identity.
 *
 * @param[in] policy Bound policy supplying the @c InsertedEntry hook.
 * @param[in] count Number of insertions to produce; not validated here.
 * @param[in] num_rows Full matrix row extent for coordinate validation.
 * @param[in] num_cols Full matrix column extent for coordinate validation.
 * @param[out] entries Preallocated buffer of @p count insertion records in the
 * selected execution space. Invalid coordinates become sentinel records for
 * the caller's diagnostic.
 * @tparam OnDevice Select device execution when @c true, host execution otherwise.
 * @tparam Policy Kernel-copyable bound insertion policy type.
 *
 * The inserting policy's @c Keep predicate is skipped. Policy data and @p entries
 * must be accessible in the space selected by @p OnDevice and remain valid until
 * the asynchronous writes finish.
 */
template<bool OnDevice, class Policy>
void FillPreparedInsertions(const Policy& policy, GlobalIndex count,
   GlobalIndex num_rows, GlobalIndex num_cols, OutputContribution* entries)
{
   KernelLoop<OnDevice>(count,
      [=] GENDIL_HOST_DEVICE (GlobalIndex i)
      {
         const auto entry = policy.InsertedEntry(i);
         if (!ValidOutputConstructionCoordinate(entry.row, num_rows) ||
             !ValidOutputConstructionCoordinate(entry.col, num_cols))
            entries[i] = {InactiveAssemblyEntry, InactiveAssemblyEntry, InactiveAssemblyEntry, Real{0}};
         else entries[i] = {static_cast<GlobalIndex>(entry.row),
            static_cast<GlobalIndex>(entry.col), InactiveAssemblyEntry,
            static_cast<Real>(entry.value)};
      });
}

/**
 * @brief Apply one policy to a contribution stream without changing its extents.
 *
 * @param[in] structure Original source metadata and unchanged matrix dimensions.
 * @param[in] stream Contribution records transferred by value for filtering.
 * @param[in] policy Bound coordinate-selection and optional insertion policy.
 * @return An owning host vector of survivors in incoming order, followed by
 * fixed insertions in @c InsertedEntry index order. Source identities and
 * duplicates remain separate; an empty stream still processes insertions.
 * @tparam KernelPolicy Execution policy for predicate and insertion evaluation.
 * @tparam Policy Bound output policy type.
 *
 * The bound policy must provide @c Keep and any @c InsertedEntry in the execution
 * space selected by @p KernelPolicy, plus any @c InsertedEntryCount on the host.
 * Matrix extents, insertion counts/coordinates, and allocation sizes are
 * validated. Device work finishes before host reads or temporary storage
 * release.
 */
template<class KernelPolicy, class Policy>
std::vector<OutputContribution> PreparePolicyStage(
   const AssemblyStructure& structure, std::vector<OutputContribution> stream,
   const Policy& policy)
{
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   ValidateBoundOutputPolicy<Policy>();
   ValidateOutputPolicyExtents(policy, structure.num_rows, structure.num_cols);
   const auto count = static_cast<GlobalIndex>(stream.size());
   (void)CheckedMultiply(count, static_cast<GlobalIndex>(sizeof(OutputContribution)),
      "Prepared output coordinate allocation overflow.");
   auto entries = MakeSyncHostDeviceArray<OutputContribution>(count);
   auto* host_entries = WriteHost(entries);
   for (GlobalIndex i = 0; i < count; ++i) host_entries[i] = stream[i];
   auto flags = MakeSyncHostDeviceArray<GlobalIndex>(count);
   FlagPreparedStream<device>(ReadOutputConstructionArray<device>(entries), count,
      policy, WriteOutputConstructionArray<device>(flags));
   if constexpr (device) { GENDIL_DEVICE_SYNC; }
   const auto* selected = ReadHost(flags);
   GlobalIndex retained = 0;
   for (GlobalIndex i = 0; i < count; ++i)
      if (selected[i]) stream[retained++] = stream[i];
   stream.resize(retained);

   if constexpr (HasInsertedEntry<Policy>)
   {
      const auto inserted = CheckedOutputConstructionCount(policy.InsertedEntryCount());
      const auto total = CheckedAdd(retained, inserted,
         "Prepared output insertion count overflow.");
      (void)CheckedMultiply(total, static_cast<GlobalIndex>(sizeof(OutputContribution)),
         "Prepared output insertion allocation overflow.");
      auto extra = MakeSyncHostDeviceArray<OutputContribution>(inserted);
      FillPreparedInsertions<device>(policy, inserted, structure.num_rows, structure.num_cols,
         WriteOutputConstructionArray<device>(extra));
      if constexpr (device) { GENDIL_DEVICE_SYNC; }
      const auto* host_extra = ReadHost(extra);
      stream.reserve(total);
      for (GlobalIndex i = 0; i < inserted; ++i)
      {
         GENDIL_VERIFY(host_extra[i].row < structure.num_rows && host_extra[i].col < structure.num_cols,
            "Output policy inserted an out-of-range coordinate.");
         stream.push_back(host_extra[i]);
      }
   }
   return stream;
}

/**
 * @brief Preserve the current contribution list for an empty composition.
 * @param[in] stream Contribution records transferred by value.
 * @return The unchanged owning list, including source identities and duplicates.
 */
template<class KernelPolicy>
std::vector<OutputContribution> PreparePolicySequence(
   const AssemblyStructure&, std::vector<OutputContribution> stream,
   const OutputPolicySequence<>&)
{ return stream; }

/**
 * @brief Apply bound policies left to right to one contribution list.
 * @param[in] structure Original source metadata and matrix dimensions.
 * @param[in] stream Contribution records transferred by value.
 * @param[in] policies Bound policy sequence in validated stage order.
 * @return The owning list produced by successive @ref PreparePolicyStage calls.
 */
template<class KernelPolicy, class Head, class... Tail>
std::vector<OutputContribution> PreparePolicySequence(
   const AssemblyStructure& structure, std::vector<OutputContribution> stream,
   const OutputPolicySequence<Head, Tail...>& policies)
{
   stream = PreparePolicyStage<KernelPolicy>(structure, std::move(stream), policies.head);
   return PreparePolicySequence<KernelPolicy>(structure, std::move(stream), policies.tail);
}

/**
 * @brief Prepare retained sources and fixed insertions for one logical output.
 *
 * @param[in] structure Original coordinates and matrix dimensions; unchanged.
 * @param[in] policy Output policy descriptor or composition to bind and evaluate.
 * @return An owning host vector of @ref OutputContribution records. Original
 * records retain their source-slot indices and unused @c value fields;
 * insertions have @c source equal to @c InactiveAssemblyEntry and fixed values.
 * @tparam KernelPolicy Execution policy for predicate and insertion evaluation.
 * @tparam Policy Output construction policy or composition type.
 *
 * @c structure.rows and @c structure.cols must each hold @c source_count entries.
 * All original coordinates are validated, including ones later discarded.
 * Binding checks stage ordering, policy protocol, and policy-specific extents.
 * @c Keep and @c InsertedEntry run in the space selected by @p KernelPolicy;
 * @c InsertedEntryCount runs on the host. Policy state and borrowed data must
 * stay valid and stable until return. Device work finishes before host compaction,
 * temporary storage release, and return.
 */
template<class KernelPolicy, class Policy>
std::vector<OutputContribution> PrepareOutputStream(
   const AssemblyStructure& structure, const Policy& policy)
{
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   ValidateOutputPolicyExtents(policy, structure.num_rows, structure.num_cols);
   const auto bound = BindOutputPolicies<device>(policy);
   std::vector<OutputContribution> stream;
   stream.reserve(structure.source_count);
   for (GlobalIndex i = 0; i < structure.source_count; ++i)
   {
      GENDIL_VERIFY(structure.rows[i] < structure.num_rows && structure.cols[i] < structure.num_cols,
         "Assembly source contains an invalid algebraic coordinate.");
      stream.push_back({structure.rows[i], structure.cols[i], i, Real{0}});
   }
   return PreparePolicySequence<KernelPolicy>(structure, std::move(stream), bound);
}

} // namespace gendil::details
