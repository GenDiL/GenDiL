// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Keep assembly layouts and bind them to numerical output sinks.
 *
 * A source owns potential contribution coordinates and cell/facet layouts.
 * @ref gendil::details::LocalAssemblySource::MakeTargets and
 * @ref gendil::details::PartitionAssemblySource::MakeTargets bind layouts to a sink receiving
 * weighted values through @c Add. Each source slot identifies one local
 * test/trial restriction-entry pair;
 * a block groups the pairs for two elements. Slots may share matrix coordinates.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/outputcontribution.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/assemblyentryvisitor.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoolayout.hpp"
#include "gendil/Utilities/checkedarithmetic.hpp"

#include <initializer_list>
#include <tuple>

namespace gendil::details {

/**
 * @brief Count reserved element-pair blocks, including repeated pairs.
 * @param[in] layout Cell layout supplying the raw capacity and block entry count.
 * @return Reserved block count, or zero when each block has zero entries.
 */
inline GlobalIndex AssemblyLayoutBlockCount(const RawCOOAssemblyLayout& layout)
{ return layout.block_entry_count ? layout.nnz_raw / layout.block_entry_count : 0; }
/**
 * @brief Count reserved blocks in an entity layout, including repeated pairs.
 * @param[in] layout Entity layout supplying the raw capacity and block entry count.
 * @return Reserved block count, or zero when each block has zero entries.
 */
inline GlobalIndex AssemblyLayoutBlockCount(const RawCOOEntityBlockLayout& layout)
{ return layout.block_entry_count ? layout.nnz_raw / layout.block_entry_count : 0; }
/**
 * @brief Count blocks across all four test-side/trial-side facet pairings.
 * @param[in] layout Layout collection for the four side pairings.
 * @return Sum of their reserved block counts, checked for overflow.
 */
template<class MM, class MP, class PM, class PP>
GlobalIndex AssemblyLayoutBlockCount(const RawCOOInteriorFaceTargets<MM, MP, PM, PP>& layout)
{
   GlobalIndex n = 0;
   for (auto count : {AssemblyLayoutBlockCount(layout.minus_minus),
      AssemblyLayoutBlockCount(layout.minus_plus), AssemblyLayoutBlockCount(layout.plus_minus),
      AssemblyLayoutBlockCount(layout.plus_plus)})
      n = CheckedAdd(n, count, "Assembly source block count overflow.");
   return n;
}

/**
 * @brief Count all reserved blocks in a host layout tuple.
 * @param[in] layouts Tuple whose entries support @ref AssemblyLayoutBlockCount.
 * @return Sum of their reserved block counts, checked for overflow.
 */
template<class Tuple>
GlobalIndex AssemblyTupleBlockCount(const Tuple& layouts)
{
   GlobalIndex n = 0;
   std::apply([&](const auto&... layout)
   { ((n = CheckedAdd(n, AssemblyLayoutBlockCount(layout), "Assembly source block count overflow.")), ...); }, layouts);
   return n;
}

/**
 * @brief Configure a sink copy for the requested numerical traversal.
 *
 * @param[in] sink Prepared output sink, copied before configuring its write mode.
 * @param[in] global_faces Select potentially shared face destinations when @c true,
 * cell-owned work otherwise.
 * @return A sink copy with the phase's write mode; no numerical values are written.
 *
 * Direct writers retain their atomic-update flag for faces and disable it for
 * cells. Raw source slots need no atomic updates.
 * Collections are configured recursively; a custom @c SetAtomicUpdates member
 * handles its own children. The driver must order cell and global-facet phases
 * when they share direct destinations; this helper neither writes values nor
 * orders kernels.
 */
template<class Sink>
auto SetAssemblyAtomicUpdates(Sink sink, bool global_faces)
{
   if constexpr (requires { sink.SetAtomicUpdates(global_faces); })
      sink.SetAtomicUpdates(global_faces);
   else if constexpr (requires { sink.head; sink.tail; })
   {
      sink.head = SetAssemblyAtomicUpdates(sink.head, global_faces);
      sink.tail = SetAssemblyAtomicUpdates(sink.tail, global_faces);
   }
   else if constexpr (requires { sink.writer.atomic_updates; })
      sink.writer.atomic_updates = global_faces && sink.writer.atomic_updates;
   else if constexpr (requires { sink.atomic_updates; })
      sink.atomic_updates = global_faces && sink.atomic_updates;
   return sink;
}

/**
 * @brief Connect a cell layout to a numerical output sink.
 *
 * @param[in] layout Cell layout supplying reserved blocks and their offsets.
 * @param[in,out] source Starting source-slot number, advanced past this layout.
 * @param[in,out] block Starting block number, advanced past this layout.
 * @param[in] sink Prepared numerical sink copied with cell-owned writes.
 * @return A @ref CellAssemblyTarget borrowing selected-space offsets from
 * @p layout and holding the sink copy.
 * @tparam OnDevice Select device offsets when @c true, host offsets otherwise.
 *
 * Sink storage must already be ready in the selected space. The layout and
 * output-storage owners must outlive target use.
 */
template<bool OnDevice, class Sink>
auto BindAssemblySourceTarget(const RawCOOAssemblyLayout& layout,
   GlobalIndex& source, GlobalIndex& block, Sink sink)
{
   auto target = CellAssemblyTarget<Sink>{GetKernelReadView<OnDevice>(layout), source, block,
      SetAssemblyAtomicUpdates(sink, false)};
   source = CheckedAdd(source, layout.nnz_raw, "Assembly source offset overflow.");
   block = CheckedAdd(block, AssemblyLayoutBlockCount(layout), "Assembly block offset overflow.");
   return target;
}
/**
 * @brief Connect an entity layout to a sink with shared-destination write mode.
 *
 * @param[in] layout Face layout supplying one block per entity.
 * @param[in,out] source Starting source-slot number, advanced past this layout.
 * @param[in,out] block Starting block number, advanced past this layout.
 * @param[in] sink Prepared numerical sink retaining its shared-write capability.
 * @return An @ref EntityAssemblyTarget containing copies of @p layout and @p sink.
 * @tparam OnDevice Execution-space selection shared with the cell overload.
 *
 * The sink has the same access/lifetime contract as the cell overload.
 */
template<bool OnDevice, class Sink>
auto BindAssemblySourceTarget(const RawCOOEntityBlockLayout& layout,
   GlobalIndex& source, GlobalIndex& block, Sink sink)
{
   auto target = EntityAssemblyTarget<Sink>{layout, source, block,
      SetAssemblyAtomicUpdates(sink, true)};
   source = CheckedAdd(source, layout.nnz_raw, "Assembly source offset overflow.");
   block = CheckedAdd(block, AssemblyLayoutBlockCount(layout), "Assembly block offset overflow.");
   return target;
}
/**
 * @brief Bind all four facet-side pairings with consecutive slot/block numbers.
 *
 * @param[in] layout Layout collection in test-side/trial-side pairing order.
 * @param[in,out] source Starting source-slot number, advanced past all pairings.
 * @param[in,out] block Starting block number, advanced past all pairings.
 * @param[in] sink Numerical sink copied into each bound target.
 * @return A @ref RawCOOInteriorFaceTargets collection of bound targets.
 * @tparam OnDevice Execution-space selection forwarded to each pairing.
 *
 * Advancement follows minus-minus, minus-plus, plus-minus, plus-plus order;
 * the first sign selects the test side, the second the trial.
 */
template<bool OnDevice, class MM, class MP, class PM, class PP, class Sink>
auto BindAssemblySourceTarget(const RawCOOInteriorFaceTargets<MM, MP, PM, PP>& layout,
   GlobalIndex& source, GlobalIndex& block, Sink sink)
{
   return RawCOOInteriorFaceTargets{
      BindAssemblySourceTarget<OnDevice>(layout.minus_minus, source, block, sink),
      BindAssemblySourceTarget<OnDevice>(layout.minus_plus, source, block, sink),
      BindAssemblySourceTarget<OnDevice>(layout.plus_minus, source, block, sink),
      BindAssemblySourceTarget<OnDevice>(layout.plus_plus, source, block, sink)};
}
/**
 * @brief Bind a tuple of layouts to a numerical sink.
 * @param[in] layouts Layouts visited in tuple order.
 * @param[in,out] source Starting source-slot number, advanced past the tuple.
 * @param[in,out] block Starting block number, advanced past the tuple.
 * @param[in] sink Numerical sink copied into each target.
 * @return A host tuple containing one bound target per layout.
 * @tparam OnDevice Execution-space selection forwarded to each binding.
 */
template<bool OnDevice, class Tuple, class Sink>
auto BindAssemblySourceTargets(const Tuple& layouts, GlobalIndex& source, GlobalIndex& block, Sink sink)
{
   return std::apply([&](const auto&... layout)
   { return std::tuple{BindAssemblySourceTarget<OnDevice>(layout, source, block, sink)...}; }, layouts);
}

/**
 * @brief Own coordinates and a cell layout for one trial/test cell-space pair.
 *
 * @c structure holds the enumerated @ref AssemblyStructure; @c layout owns the
 * cell-block offsets. @ref LocalAssemblySource::MakeTargets binds them to a sink
 * without numerical work.
 * Cell and facet self terms share a cell's diagonal block; directed neighbor
 * blocks remain separate. Zero forms use an empty layout, even for partitions.
 */
struct LocalAssemblySource
{
   AssemblyStructure structure;
   RawCOOAssemblyLayout layout;

   /**
    * @brief Bind the owned layout to a sink using zero-based slot/block numbering.
    * @param[in] sink Prepared numerical output sink copied into the target.
    * @return A @ref CellAssemblyTarget borrowing the owned layout offsets.
    * @tparam OnDevice Select device offsets when @c true, host offsets otherwise.
    *
    * Source/output storage must outlive target use.
    */
   template<bool OnDevice, class Sink>
   auto MakeTargets(Sink sink) const
   {
      GlobalIndex source = 0, block = 0;
      return BindAssemblySourceTarget<OnDevice>(layout, source, block, sink);
   }
};

/**
 * @brief Own coordinates and phase-specific layout tuples for a partition.
 *
 * @c structure holds the enumerated @ref AssemblyStructure; @c cells,
 * @c boundaries, and @c interiors hold layouts in partition order.
 * @ref PartitionAssemblySource::MakeTargets returns grouped targets borrowing
 * cell offsets and copying face metadata and the supplied sink. Source/output
 * storage must outlive use.
 * @tparam Cells Host tuple type for cell-part layouts.
 * @tparam Boundaries Host tuple type for attached-boundary layouts.
 * @tparam Interiors Host tuple type for interior-face layout collections.
 *
 * Slots/blocks run across cells, boundaries, then interiors with four side
 * pairings per part, matching coordinate enumeration.
 */
template<class Cells, class Boundaries, class Interiors>
struct PartitionAssemblySource
{
   AssemblyStructure structure;
   Cells cells;
   Boundaries boundaries;
   Interiors interiors;

   /**
    * @brief Bind every partition phase to a sink with its accumulation mode.
    * @param[in] sink Prepared numerical output sink copied into each target.
    * @return @ref PartitionAssemblyTargets borrowing cell offsets and copying
    * face metadata. Binding writes no numerical values.
    * @tparam OnDevice Select device offsets when @c true, host offsets otherwise.
    */
   template<bool OnDevice, class Sink>
   auto MakeTargets(Sink sink) const
   {
      GlobalIndex source = 0, block = 0;
      return PartitionAssemblyTargets{
         BindAssemblySourceTargets<OnDevice>(cells, source, block, sink),
         BindAssemblySourceTargets<OnDevice>(boundaries, source, block, sink),
         BindAssemblySourceTargets<OnDevice>(interiors, source, block, sink)};
   }
};

} // namespace gendil::details
