// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Convert computed local FE values into weighted algebraic contributions.
 *
 * Assembly has already evaluated the local operator for one trial DoF when it
 * reaches this header. The resulting test-space residual supplies the local
 * matrix coefficients. This traversal expands their test/trial restrictions,
 * resolves algebraic coordinates, and passes each weighted scalar to a visitor
 * or an output sink. It is shared by cell and facet assembly.
 *
 * For example, a local coefficient of 3, a trial restriction weight of 2, and
 * a test restriction weight of -1 produce a contribution of -6 at the resolved
 * (test row, trial column). If either restriction has several entries, each
 * test/trial pair produces a separate contribution. Equal algebraic coordinates
 * are not merged here.
 *
 * VisitAssemblyBlockEntries provides the coordinate/value callback used by
 * RawCOO insertion. The generic targets additionally construct an AssemblyEntry
 * and call sink.Add(entry, weighted_value). A sink can forward that same value
 * to several destinations, sharing restriction expansion and weighting.
 * Weighting occurs before any destination-specific filtering.
 *
 * These helpers run within the caller's host or device execution context. They
 * do not evaluate a weak form, launch kernels, allocate storage, clear outputs,
 * or synchronize work. Callers prepare accessible layout/restriction data and
 * choose safe write ownership or atomic accumulation through their sinks.
 * Borrowed storage must remain alive until the enclosing kernels finish.
 *
 * @see AssemblyEntry, CellAssemblyTarget, EntityAssemblyTarget
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/assemblyentrymap.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/localrestrictionentrylayout.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoolayout.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/localdoforientation.hpp"
#include "gendil/FiniteElementMethod/Restrictions/restrictionoperations.hpp"
#include "gendil/FiniteElementMethod/MatrixFreeOperators/KernelOperators/LoopHelpers/localdofloop.hpp"

namespace gendil {

namespace details {

/**
 * @brief Visit each expanded restriction-entry pair for one local trial DoF.
 *
 * native_trial identifies the trial DoF in native element ordering. residual
 * contains the computed test coefficients; ForEachLocalResidualDof reads them
 * using kernel's thread/register decomposition. orient_test maps each residual
 * descriptor to its native test DoF before restriction lookup. Use the identity
 * map for native cell data, or a reference-to-native map for oriented facet data.
 * The residual's numerical values are not permuted or reevaluated here.
 *
 * visit(r, t, row, col, weighted) receives native expanded test/trial ordinals
 * r and t, followed by algebraic test/trial coordinates row and col. Ordinals
 * include component, native local DoF, and restriction-entry position; see
 * FlattenLocalRestrictionEntry. They are not global coordinates or callback
 * sequence numbers. Thread distribution and orientation need not visit them
 * in ascending order.
 *
 * For every expanded pair, the value is computed as
 * ApplyAdjointRestrictionWeight(test_weight,
 *    ApplyRestrictionWeight(trial_weight, value)). The current real weights
 * give w_test * (w_trial * value); unit and signed restrictions use the same
 * protocol. This computation happens once per pair, before invoking visit.
 * No selection or duplicate reduction is performed, even for equal coordinates.
 *
 * Spaces must provide the static native restriction-entry layout expected by
 * the flattening helpers. Host debug assertions compare actual visitation counts
 * with that layout. The callback executes immediately in the calling context;
 * it must not retain references to the supplied temporary weighted value.
 */
template<class Kernel, class Trial, class Test, class TrialDof, class Residual,
   class OrientTest, class Visitor>
GENDIL_HOST_DEVICE void VisitAssemblyBlockEntries(
   const Kernel& kernel, const Trial& trial, const Test& test,
   GlobalIndex row_element, GlobalIndex col_element,
   const TrialDof& native_trial, const Residual& residual,
   const OrientTest& orient_test, Visitor&& visit)
{
   using TrialDescriptor = std::remove_cvref_t<TrialDof>;
   const auto tc = typename TrialDescriptor::component{};
   const auto tdof = MakeRestrictionLocalDof(trial, tc, native_trial.indices);
   GlobalIndex tk = 0;
   ForEachRestrictionEntry(GetRestriction(trial), col_element, tdof,
      [&](GlobalIndex col, const auto& trial_weight)
      {
         const auto t = FlattenLocalRestrictionEntry(trial, tc, native_trial.indices, tk++);
         ForEachLocalResidualDof(kernel, test, residual,
            [&](const auto& reference_test, const auto& value)
            {
               const auto native_test = orient_test(reference_test);
               using TestDescriptor = std::remove_cvref_t<decltype(native_test)>;
               const auto rc = typename TestDescriptor::component{};
               const auto rdof = MakeRestrictionLocalDof(test, rc, native_test.indices);
               GlobalIndex rk = 0;
               ForEachRestrictionEntry(GetRestriction(test), row_element, rdof,
                  [&](GlobalIndex row, const auto& test_weight)
                  {
                     const auto r = FlattenLocalRestrictionEntry(test, rc, native_test.indices, rk++);
                     const auto weighted = ApplyAdjointRestrictionWeight(test_weight,
                        ApplyRestrictionWeight(trial_weight, value));
                     visit(r, t, row, col, weighted);
                  });
               GENDIL_ASSERT(rk == CountLocalDofRestrictionEntries(test, rc, native_test.indices),
                  "Assembly restriction visitation disagrees with its static test-row count.");
            });
      });
   GENDIL_ASSERT(tk == CountLocalDofRestrictionEntries(trial, tc, native_trial.indices),
      "Assembly restriction visitation disagrees with its static trial-row count.");
}

} // namespace details

/**
 * @brief Route cell-owned self and directed-neighbor blocks to an output sink.
 *
 * The layout describes logical contribution blocks, independently of the
 * destination matrix format. Its offset arrays are borrowed. The sink is stored
 * by value and must implement Add(const AssemblyEntry&, weighted_value); it may
 * dispatch to several destinations. For kernel use, the target must be copyable
 * into that kernel and all referenced storage must be accessible there.
 *
 * source_base counts logical contribution slots; block_base counts blocks.
 * These bases identify this layout within the complete source traversal and
 * do not describe final sparse storage addresses.
 */
template<class Sink>
struct CellAssemblyTarget
{
   /// Borrowed self-block and directed-neighbor offsets in logical slots.
   RawCOOAssemblyLayoutView<const GlobalIndex> layout;
   /// Logical slot origin of this layout in the complete source traversal.
   GlobalIndex source_base = 0;
   /// Block-number origin of this layout in the complete source traversal.
   GlobalIndex block_base = 0;
   /// Destination adapter; referenced output storage remains caller-owned.
   Sink sink;
};

/**
 * @brief Route a uniform entity-block layout, such as one facet-side pairing.
 *
 * Each entity reserves block_entry_count logical slots. Unlike the cell target,
 * layout metadata is stored by value without borrowed offset arrays. The sink
 * and source/block bases have the same contracts as CellAssemblyTarget.
 *
 * One target represents one chosen test/trial-side pairing. Interior facets
 * need the caller to supply and visit all required pairings separately.
 */
template<class Sink>
struct EntityAssemblyTarget
{
   /// Uniform entity count, block size, and logical capacity.
   RawCOOEntityBlockLayout layout;
   /// Logical slot origin of this layout in the complete source traversal.
   GlobalIndex source_base = 0;
   /// Block-number origin of this layout in the complete source traversal.
   GlobalIndex block_base = 0;
   /// Destination adapter with the same access/lifetime contract as the cell sink.
   Sink sink;
};

namespace details {

/**
 * @brief Attach source identities to weighted contributions and call the sink.
 *
 * local_base is the first logical slot of the selected block within the target
 * layout. With ntest expanded test entries, the generated identifiers are:
 * @code
 * entry.source = target.source_base + local_base + t * ntest + r;
 * entry.block  = target.block_base + local_base / target.layout.block_entry_count;
 * @endcode
 * Test entries vary fastest in this logical layout. For ntest=3, block size=6,
 * local_base=6, source_base=100, block_base=10, r=2, and t=1, these are source
 * slot 111 and block 11. They identify source contributions, not CSR offsets or
 * retained RawCOO positions. Repeated contributions may reuse the same identity.
 *
 * The entry also carries r/t, algebraic row/column, and test/trial element IDs.
 * Its fields and weighted value are passed to sink.Add; the sink selects the
 * destination and accumulation behavior. It must consume or copy this transient
 * entry rather than retain a reference to it.
 *
 * The caller supplies a block-aligned, active local_base and a consistent
 * static block size, with representable source/block sums. An empty expanded
 * test or trial axis emits nothing. This helper provides no output clearing,
 * cross-thread coordination, or device synchronization.
 */
template<class Kernel, class Trial, class Test, class TrialDof, class Residual,
   class OrientTest, class Target>
GENDIL_HOST_DEVICE void EmitAssemblyBlockEntries(
   const Kernel& kernel, const Trial& trial, const Test& test,
   GlobalIndex row_element, GlobalIndex col_element,
   const TrialDof& native_trial, const Residual& residual,
   const OrientTest& orient_test, GlobalIndex local_base, Target& target)
{
   constexpr GlobalIndex ntest = CountElementRestrictionEntries<Test>();
   constexpr GlobalIndex ntrial = CountElementRestrictionEntries<Trial>();
   if constexpr (ntest == 0 || ntrial == 0) { return; }
   const auto count = target.layout.block_entry_count;
   GENDIL_VERIFY(count != 0 && local_base != RawCOOInactiveOffset &&
      local_base < target.layout.nnz_raw,
      "Assembly received an inactive source block.");
   const auto source_begin = target.source_base + local_base;
   const auto block = target.block_base + local_base / count;
   VisitAssemblyBlockEntries(kernel, trial, test, row_element, col_element,
      native_trial, residual, orient_test,
      [&](GlobalIndex r, GlobalIndex t, GlobalIndex row, GlobalIndex col, const auto& value)
      {
         const AssemblyEntry entry{source_begin + t * ntest + r, block,
            r, t, row, col, row_element, col_element};
         target.sink.Add(entry, value);
      });
}

} // namespace details

/**
 * @brief Emit a cell-owned self block using native local DoF ordering.
 *
 * Test and trial element IDs both equal element. The diagonal layout block may
 * accumulate cell, boundary-self, and interior-self terms through repeated
 * calls. It denotes a full element block, not just the algebraic diagonal.
 */
template<class Kernel, class Trial, class Test, class TrialDof, class Residual, class Sink>
GENDIL_HOST_DEVICE void AddSparseMatrixEntry(
   const Kernel& kernel, const Trial& trial, const Test& test, GlobalIndex element,
   const TrialDof& trial_dof, const Residual& residual, CellAssemblyTarget<Sink>& target)
{
   details::EmitAssemblyBlockEntries(kernel, trial, test, element, element,
      trial_dof, residual, [](const auto& dof) { return dof; },
      target.layout.diagonal_offsets[element], target);
}

/**
 * @brief Emit a directed current-test/neighbor-trial block in native ordering.
 *
 * The test row belongs to element and the trial column to the face's neighbor.
 * The caller has already prepared native local descriptors and residual data;
 * this adapter selects the directed off-diagonal block without reorienting them.
 */
template<class Kernel, class Trial, class Test, class Face, class TrialDof,
   class Residual, class Sink>
GENDIL_HOST_DEVICE void AddSparseMatrixEntry(
   const Kernel& kernel, const Trial& trial, const Test& test, GlobalIndex element,
   const Face& face, const TrialDof& trial_dof, const Residual& residual,
   CellAssemblyTarget<Sink>& target)
{
   const auto offset = target.layout.offdiag_offsets[
      RawCOOFaceOffsetArrayIndex(target.layout, element, RawCOOLocalFaceIndex(face))];
   details::EmitAssemblyBlockEntries(kernel, trial, test, element,
      face.NeighborSide().GetCellIndex(), trial_dof, residual,
      [](const auto& dof) { return dof; }, offset, target);
}

/**
 * @brief Emit one facet block by mapping reference descriptors to native DoFs.
 *
 * The caller chooses the test/trial sides, their element IDs, and each side's
 * orientation. The trial descriptor is mapped once; test descriptors are mapped
 * during visitation. Restriction lookup and slot ordinals therefore use native
 * rows while numerical values are read from the reference-ordered residual.
 *
 * entity is an index in the target's face/entity layout, not an element ID; its
 * block starts at entity * block_entry_count. The adapter emits only this side
 * pairing. Boundary or interior traversal supplies the other required blocks.
 */
template<class Kernel, class Trial, class Test, class TrialOrientation,
   class TestOrientation, class TrialDof, class Residual, class Sink>
GENDIL_HOST_DEVICE void AddOrientedAssemblyEntityBlockEntries(
   const Kernel& kernel, const Trial& trial, const Test& test,
   GlobalIndex row_element, GlobalIndex col_element,
   const TrialOrientation& trial_orientation, const TestOrientation& test_orientation,
   const TrialDof& reference_trial, const Residual& residual, GlobalIndex entity,
   EntityAssemblyTarget<Sink>& target)
{
   GENDIL_VERIFY(entity < target.layout.num_entities, "Assembly entity is out of range.");
   const auto native_trial = OrientReferenceDofToNative(trial, reference_trial, trial_orientation);
   details::EmitAssemblyBlockEntries(kernel, trial, test, row_element, col_element,
      native_trial, residual,
      [&](const auto& dof) { return OrientReferenceDofToNative(test, dof, test_orientation); },
      entity * target.layout.block_entry_count, target);
}

} // namespace gendil
