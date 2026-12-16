// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Enumerate the algebraic coordinates of potential assembly contributions.
 *
 * Given layouts, trial/test restrictions, connectivity, and writable buffers,
 * enumeration records coordinates for each source slot: one reserved local
 * test/trial restriction-entry pair. Repeated coordinates remain separate and
 * receive no weights. @ref gendil::details::CompleteAssemblyCoordinates transfers the buffers'
 * records to host metadata after enumeration in the selected execution space.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/outputcontribution.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/localrestrictionentrylayout.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoolayout.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoooutputconstruction.hpp"
#include "gendil/FiniteElementMethod/Restrictions/restrictionoperations.hpp"
#include "gendil/FiniteElementMethod/MatrixFreeOperators/KernelOperators/LoopHelpers/localdofloop.hpp"
#include "gendil/Utilities/KernelContext/kernelplacementtraits.hpp"
#include "gendil/Utilities/Loop/kernelloop.hpp"
#include "gendil/Utilities/checkedarithmetic.hpp"

namespace gendil::details {

/**
 * @brief Own initially empty coordinate and block-record arrays.
 *
 * @ref PrepareAssemblyCoordinateBuffers sizes @c rows, @c cols, and @c blocks
 * for enumeration; @ref CompleteAssemblyCoordinates reads them into metadata.
 */
struct AssemblyCoordinateBuffers
{
   SyncHostDeviceArray<GlobalIndex> rows;
   SyncHostDeviceArray<GlobalIndex> cols;
   SyncHostDeviceArray<AssemblySourceBlock> blocks;
};
/**
 * @brief Borrow writable host/device arrays for coordinate enumeration.
 *
 * @c rows and @c cols are indexed by source slot; @c blocks is indexed by block
 * number. The arrays must cover the assigned ranges and outlive enumeration.
 */
struct AssemblyCoordinateWriter
{
   GlobalIndex* rows;
   GlobalIndex* cols;
   AssemblySourceBlock* blocks;
};
/**
 * @brief Locate a layout within the complete source contribution stream.
 *
 * @c source and @c block are its slot and block origins; @c test_part and
 * @c trial_part identify cell parts. @c piece selects the destination cell part
 * or interface, and @c direct records direct-assembly eligibility. Enumeration
 * copies these identities into @ref AssemblySourceBlock records. Defaults start
 * at zero with eligibility unset; advancement changes only the origins.
 */
struct AssemblySourceSegment
{
   GlobalIndex source = 0, block = 0;
   GlobalIndex test_part = 0, trial_part = 0, piece = 0;
   bool direct = false;
};

/**
 * @brief Allocate temporary coordinate storage for source slots and blocks.
 *
 * @param[out] buffers Owner whose arrays are replaced by newly sized storage.
 * @param[in] count Number of source slots requiring row/column coordinates.
 * @param[in] blocks Number of element-pair block records.
 * @return A borrowed @ref AssemblyCoordinateWriter into @p buffers.
 * @tparam OnDevice Select device pointers when @c true, host pointers otherwise.
 *
 * Byte sizes are checked for overflow. This call does not synchronize.
 * Enumeration must fill every expected entry before completion reads it.
 */
template<bool OnDevice>
AssemblyCoordinateWriter PrepareAssemblyCoordinateBuffers(
   AssemblyCoordinateBuffers& buffers, GlobalIndex count, GlobalIndex blocks)
{
   (void)CheckedMultiply(count, GlobalIndex(sizeof(GlobalIndex)), "Assembly coordinate allocation overflow.");
   (void)CheckedMultiply(blocks, GlobalIndex(sizeof(AssemblySourceBlock)), "Assembly block allocation overflow.");
   buffers.rows = MakeSyncHostDeviceArray<GlobalIndex>(count);
   buffers.cols = MakeSyncHostDeviceArray<GlobalIndex>(count);
   buffers.blocks = MakeSyncHostDeviceArray<AssemblySourceBlock>(blocks);
   return {WriteOutputConstructionArray<OnDevice>(buffers.rows),
      WriteOutputConstructionArray<OnDevice>(buffers.cols),
      WriteOutputConstructionArray<OnDevice>(buffers.blocks)};
}

/**
 * @brief Write coordinates and metadata for one element-pair contribution block.
 *
 * @param[in] trial Trial space supplying column restrictions.
 * @param[in] test Test space supplying row restrictions.
 * @param[in] row_element Element index within @p test.
 * @param[in] col_element Element index within @p trial.
 * @param[in] local_base Active, block-aligned slot offset within the layout.
 * @param[in] segment Layout origins and part/piece identities.
 * @param[out] out Borrowed writer receiving the block's row/column coordinates
 * and one @ref AssemblySourceBlock record. Other ranges are untouched.
 *
 * Equal coordinates remain separate and weights are ignored. Expanded trial
 * and test ordinals @c t and @c r include components and every algebraic entry
 * of each local DoF. With @c nr test and @c nc trial entries, the source slot is
 * `segment.source + local_base + t * nr + r`; test entries vary fastest.
 * The block number is `segment.block + local_base / (nr * nc)`. Numerical
 * emission uses this native ordering after accounting for facet orientation.
 *
 * Each invocation must have a unique writable output range. Empty trial or
 * test expansion writes nothing.
 */
template<class Trial, class Test>
GENDIL_HOST_DEVICE void EnumerateAssemblySourceBlock(
   const Trial& trial, const Test& test, GlobalIndex row_element, GlobalIndex col_element,
   GlobalIndex local_base, AssemblySourceSegment segment, AssemblyCoordinateWriter out)
{
   constexpr GlobalIndex nr = CountElementRestrictionEntries<Test>();
   constexpr GlobalIndex nc = CountElementRestrictionEntries<Trial>();
   if constexpr (nr != 0 && nc != 0)
   {
      const GlobalIndex begin = segment.source + local_base;
      out.blocks[segment.block + local_base / (nr * nc)] = AssemblySourceBlock{
         begin, nr, nc, row_element, col_element, segment.test_part,
         segment.trial_part, segment.piece, segment.direct};
      ForEachLocalDof(trial, [&](auto tc, const auto& ti)
      {
         const auto tdof = MakeRestrictionLocalDof(trial, tc, ti);
         GlobalIndex tk = 0;
         ForEachRestrictionEntry(GetRestriction(trial), col_element, tdof,
            [&](GlobalIndex col, const auto&)
            {
               const auto t = FlattenLocalRestrictionEntry(trial, tc, ti, tk++);
               ForEachLocalDof(test, [&](auto rc, const auto& ri)
               {
                  const auto rdof = MakeRestrictionLocalDof(test, rc, ri);
                  GlobalIndex rk = 0;
                  ForEachRestrictionEntry(GetRestriction(test), row_element, rdof,
                     [&](GlobalIndex row, const auto&)
                     {
                        const auto r = FlattenLocalRestrictionEntry(test, rc, ri, rk++);
                        out.rows[begin + t * nr + r] = row;
                        out.cols[begin + t * nr + r] = col;
                     });
               });
            });
      });
   }
}

/**
 * @brief Enumerate coordinates and block records for a cell layout.
 *
 * @param[in] layout Reserved self/neighbor blocks and their offsets.
 * @param[in] mesh Cell connectivity used to find neighbors.
 * @param[in] trial Trial space supplying column restrictions.
 * @param[in] test Test space supplying row restrictions.
 * @param[in] segment Slot/block origins and part/piece identities for this layout.
 * @param[out] out Borrowed writer receiving the layout's records; other ranges
 * are untouched, and each cell iteration owns its written range.
 * @tparam KernelPolicy Execution policy selecting host or device enumeration.
 * @tparam IncludeInterior Enable directed neighbor blocks when @c true.
 *
 * Allocated self blocks are always written, including those reserved only for
 * facet terms. Connectivity, restrictions, and output storage must stay
 * accessible through completion; this helper does not synchronize.
 */
template<class KernelPolicy, bool IncludeInterior, class Mesh, class Trial, class Test>
void EnumerateAssemblyCellSource(const RawCOOAssemblyLayout& layout,
   const Mesh& mesh, const Trial& trial, const Test& test,
   AssemblySourceSegment segment, AssemblyCoordinateWriter out)
{
   if (layout.nnz_raw == 0) return;
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   const auto view = GetKernelReadView<device>(layout);
   KernelLoop<device>(layout.num_elements,
      [view, mesh, trial, test, segment, out] GENDIL_HOST_DEVICE (GlobalIndex element)
      {
         (void)mesh;
         const auto diagonal = view.diagonal_offsets[element];
         if (diagonal != RawCOOInactiveOffset)
            EnumerateAssemblySourceBlock(trial, test, element, element, diagonal, segment, out);
         if constexpr (IncludeInterior)
            InteriorFaceLoop(mesh, element, [&](const auto& face)
            {
               const auto base = view.offdiag_offsets[
                  RawCOOFaceOffsetArrayIndex(view, element, RawCOOLocalFaceIndex(face))];
               if (base != RawCOOInactiveOffset)
                  EnumerateAssemblySourceBlock(trial, test, element,
                     face.NeighborSide().GetCellIndex(), base, segment, out);
            });
      });
}

/**
 * @brief Enumerate one test-side/trial-side block per face in a facet layout.
 *
 * @param[in] layout Reserved face blocks and their entry count.
 * @param[in] faces Global-face connectivity supplying adjacent cell indices.
 * @param[in] trial Trial space supplying column restrictions.
 * @param[in] test Test space supplying row restrictions.
 * @param[in] segment Slot/block origins and part/piece identities for this layout.
 * @param[out] out Borrowed writer receiving this layout's disjoint record ranges.
 * @tparam KernelPolicy Execution policy selecting host or device enumeration.
 * @tparam TestPlus Select plus-side test cells when @c true, minus-side otherwise.
 * @tparam TrialPlus Select plus-side trial cells when @c true, minus-side otherwise.
 *
 * Equal coordinates remain separate. Execution and storage lifetimes follow
 * @ref EnumerateAssemblyCellSource; this helper does not synchronize.
 */
template<class KernelPolicy, bool TestPlus, bool TrialPlus, class Faces, class Trial, class Test>
void EnumerateAssemblyFaceSource(const RawCOOEntityBlockLayout& layout,
   const Faces& faces, const Trial& trial, const Test& test,
   AssemblySourceSegment segment, AssemblyCoordinateWriter out)
{
   if (layout.nnz_raw == 0) return;
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   KernelLoop<device>(layout.num_entities,
      [=] GENDIL_HOST_DEVICE (GlobalIndex entity)
      {
         const auto face = faces.GetGlobalFaceInfo(entity);
         const auto row = [&] {
            if constexpr (TestPlus) return face.PlusSide().GetCellIndex();
            else return face.MinusSide().GetCellIndex();
         }();
         const auto col = [&] {
            if constexpr (TrialPlus) return face.PlusSide().GetCellIndex();
            else return face.MinusSide().GetCellIndex();
         }();
         EnumerateAssemblySourceBlock(trial, test, row, col,
            entity * layout.block_entry_count, segment, out);
      });
}

/**
 * @brief Copy completed coordinate and block records into host structure metadata.
 *
 * @param[in,out] buffers Filled enumeration arrays, synchronized for host reads.
 * @param[in,out] result Structure supplying @c source_count and algebraic extents;
 * its corresponding host vectors are replaced for nonempty buffer ranges.
 * @tparam OnDevice Wait for device enumeration before reading when @c true.
 *
 * Counts and extents in @p result must already describe @p buffers. Coordinates
 * are checked against the extents; source order and duplicates are preserved.
 * The temporary storage in @p buffers may be released after this call.
 */
template<bool OnDevice>
void CompleteAssemblyCoordinates(AssemblyCoordinateBuffers& buffers, AssemblyStructure& result)
{
   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
   if (result.source_count)
   {
      const auto* rows = ReadHost(buffers.rows);
      const auto* cols = ReadHost(buffers.cols);
      result.rows.assign(rows, rows + result.source_count);
      result.cols.assign(cols, cols + result.source_count);
      for (GlobalIndex k = 0; k < result.source_count; ++k)
         GENDIL_VERIFY(rows[k] < result.num_rows && cols[k] < result.num_cols,
            "Assembly source coordinates exceed the algebraic extents.");
   }
   if (GetSize(buffers.blocks))
   {
      const auto* blocks = ReadHost(buffers.blocks);
      result.blocks.assign(blocks, blocks + GetSize(buffers.blocks));
   }
}

} // namespace gendil::details
