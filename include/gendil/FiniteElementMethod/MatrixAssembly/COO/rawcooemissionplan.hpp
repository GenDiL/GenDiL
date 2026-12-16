// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoolayout.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoooutputconstruction.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/localrestrictionentrylayout.hpp"
#include "gendil/FiniteElementMethod/MatrixFreeOperators/KernelOperators/LoopHelpers/localdofloop.hpp"
#include "gendil/Utilities/MemoryManagement/hostdevicepointer.hpp"
#include "gendil/Utilities/MemoryManagement/synchostdevicearray.hpp"

namespace gendil::details {

/**
 * Map logical entries directly in a host or device kernel.
 *
 * The map borrows immutable prefixes from a scoped RawCOOEmissionPlan. Its
 * factory prepares the pointer for the selected execution space; copying the
 * map performs no allocation or synchronization. The owner must retain the
 * allocation until every kernel using the map has completed.
 */
struct RawCOOAssemblyEntryMap
{
   HostDevicePointer<const GlobalIndex> offsets;
   GlobalIndex source_slot_count = 0;

   GENDIL_HOST_DEVICE GlobalIndex SourceCapacity(GlobalIndex) const
   { return source_slot_count; }

   GENDIL_HOST_DEVICE GlobalIndex operator()(GlobalIndex slot) const
   {
      GENDIL_ASSERT(slot < source_slot_count, "RawCOO source slot is out of range.");
      return offsets[slot] == offsets[slot + 1] ? RawCOOInactiveOffset : offsets[slot];
   }

   RawCOOAssemblyEntryMap Slice(GlobalIndex begin, GlobalIndex count) const
   {
      GENDIL_VERIFY(begin <= source_slot_count && count <= source_slot_count - begin,
         "RawCOO emission-plan slice is out of range.");
      auto slice = *this;
      // Slice each prepared pointer explicitly. Implicit pointer conversion on
      // the host would select the host address even for a device assembly map.
      if (slice.offsets.host_pointer) { slice.offsets.host_pointer += begin; }
#if defined(GENDIL_USE_DEVICE)
      if (slice.offsets.device_pointer) { slice.offsets.device_pointer += begin; }
#endif
      slice.source_slot_count = count;
      return slice;
   }
};

/** Own the prefixes while exposing an already prepared, copyable entry map. */
struct RawCOOEmissionPlan
{
   RawCOOAssemblyEntryMap entry_map;
   GlobalIndex retained_slot_count = 0;
   SyncHostDeviceArray<GlobalIndex, GlobalIndex> offsets;
};

GENDIL_HOST_DEVICE inline GlobalIndex ResolveRawCOOSlot(
   const RawCOOAssemblyEntryMap& map, GlobalIndex slot)
{ return map(slot); }

/** Enumerate native restriction entries, including aliases, without weights. */
template<class TrialSpace, class TestSpace, class Policies>
GENDIL_HOST_DEVICE void FlagRawCOOBlock(
   const TrialSpace& trial, const TestSpace& test,
   GlobalIndex row_element, GlobalIndex col_element,
   GlobalIndex base, GlobalIndex* flags, const Policies& policies)
{
   constexpr GlobalIndex ntest = CountElementRestrictionEntries<TestSpace>();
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
                     flags[base + t * ntest + r] =
                        KeepLocalOutputEntry(policies, row, col) ? 1 : 0;
                  });
            });
         });
   });
}

/** Visit each shared diagonal block once, and each directed neighbor block. */
template<class KernelPolicy, bool IncludeInterior, class Mesh,
   class TrialSpace, class TestSpace, class Policies>
void FlagRawCOOCellLayout(
   const RawCOOAssemblyLayout& layout, const Mesh& mesh,
   const TrialSpace& trial, const TestSpace& test,
   const Policies& policies, GlobalIndex* flags, GlobalIndex source_base)
{
   if (layout.nnz_raw == 0) { return; }
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   const auto view = gendil::GetKernelReadView<device>(layout);
   KernelLoop<device>(layout.num_elements,
      [view, mesh, trial, test, policies, flags, source_base]
      GENDIL_HOST_DEVICE (GlobalIndex element)
      {
         (void)mesh; // Keep the capture valid for cell-only specializations.
         const auto diagonal = view.diagonal_offsets[element];
         if (diagonal != RawCOOInactiveOffset)
         {
            FlagRawCOOBlock(trial, test, element, element,
               source_base + diagonal, flags, policies);
         }
         if constexpr (IncludeInterior)
         {
            InteriorFaceLoop(mesh, element, [&](const auto& face)
            {
               const auto offset = view.offdiag_offsets[
                  RawCOOFaceOffsetArrayIndex(view, element, RawCOOLocalFaceIndex(face))];
               if (offset != RawCOOInactiveOffset)
               {
                  FlagRawCOOBlock(trial, test, element,
                     face.NeighborSide().GetCellIndex(), source_base + offset,
                     flags, policies);
               }
            });
         }
      });
}

/** Native-row planning covers every face orientation without permuting slots. */
template<class KernelPolicy, bool TestPlus, bool TrialPlus, class FaceMesh,
   class TrialSpace, class TestSpace, class Policies>
void FlagRawCOOFaceLayout(
   const RawCOOEntityBlockLayout& layout, const FaceMesh& faces,
   const TrialSpace& trial, const TestSpace& test,
   const Policies& policies, GlobalIndex* flags, GlobalIndex source_base)
{
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   KernelLoop<device>(layout.num_entities,
      [=] GENDIL_HOST_DEVICE (GlobalIndex entity)
      {
         const auto face = faces.GetGlobalFaceInfo(entity);
         const auto row = [&]
         {
            if constexpr (TestPlus) { return face.PlusSide().GetCellIndex(); }
            else { return face.MinusSide().GetCellIndex(); }
         }();
         const auto col = [&]
         {
            if constexpr (TrialPlus) { return face.PlusSide().GetCellIndex(); }
            else { return face.MinusSide().GetCellIndex(); }
         }();
         FlagRawCOOBlock(trial, test, row, col,
            source_base + entity * layout.block_entry_count, flags, policies);
      });
}

// Keep the extended device lambda out of templates containing local enumeration
// closure types, which NVCC does not admit as enclosing template arguments.
template<class KernelPolicy>
void ClearRawCOOSelectionFlags(GlobalIndex count, GlobalIndex* flags)
{
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   KernelLoop<device>(count,
      [=] GENDIL_HOST_DEVICE (GlobalIndex i) { flags[i] = 0; });
}

/**
 * Build an injective retained-entry map ready for KernelPolicy execution.
 * Equal coordinates remain separate. Only the selected memory-space pointer
 * is prepared, avoiding transfers to an unused mirror. The scoped result owns
 * the prefixes; capture its entry_map directly when launching kernels.
 */
template<class KernelPolicy, class Enumerate>
RawCOOEmissionPlan MakeRawCOOEmissionPlan(GlobalIndex source_count, Enumerate&& enumerate)
{
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   (void)CheckedMultiply(source_count, static_cast<GlobalIndex>(sizeof(GlobalIndex)),
      "RawCOO emission flag allocation overflow.");
   auto flags = MakeSyncHostDeviceArray<GlobalIndex>(source_count);
   auto* data = [&] {
      if constexpr (device) { return WriteDevice(flags); }
      else { return WriteHost(flags); }
   }();
   ClearRawCOOSelectionFlags<KernelPolicy>(source_count, data);
   enumerate(data);
   if constexpr (device) { GENDIL_DEVICE_SYNC; }
   auto scan = ScanRawCOOSelection<KernelPolicy>(flags);
   RawCOOEmissionPlan plan{
      {{}, source_count}, scan.retained_count, std::move(scan.offsets)};
   if constexpr (device)
   {
#if defined(GENDIL_USE_DEVICE)
      plan.entry_map.offsets.device_pointer = ReadDevice(plan.offsets);
#else
      static_assert(!device, "Device RawCOO entry maps require a device backend.");
#endif
   }
   else
   {
      plan.entry_map.offsets.host_pointer = ReadHost(plan.offsets);
   }
   return plan;
}

/** Plan all partition segments in the same order as numerical target binding. */
template<class KernelPolicy, class Partition, class Trial, class Test,
   class Cells, class Boundaries, class Interiors, class Policies>
auto MakePartitionRawCOOEmissionPlan(
   GlobalIndex source_count, const Partition& partition,
   const Trial& trial, const Test& test,
   const Cells& cells, const Boundaries& boundaries, const Interiors& interiors,
   const Policies& policies)
{
   return MakeRawCOOEmissionPlan<KernelPolicy>(source_count, [&](GlobalIndex* flags)
   {
      GlobalIndex base = 0;
      auto advance = [&](GlobalIndex n)
      {
         base = CheckedAdd(base, n, "Partition RawCOO planning offset overflow.");
      };
      ConstexprLoop<std::tuple_size_v<Cells>>([&](auto p)
      {
         constexpr size_t P = decltype(p)::value;
         const auto& layout = std::get<P>(cells);
         FlagRawCOOCellLayout<KernelPolicy, false>(layout,
            std::get<P>(partition.CellParts()).mesh,
            trial.template GetCellFiniteElementSpace<P>(),
            test.template GetCellFiniteElementSpace<P>(), policies, flags, base);
         advance(layout.nnz_raw);
      });
      ConstexprLoop<std::tuple_size_v<Boundaries>>([&](auto p)
      {
         constexpr size_t P = decltype(p)::value;
         const auto& part = std::get<P>(partition.BoundaryFaceParts());
         constexpr size_t C = std::remove_cvref_t<decltype(part)>::cell_index;
         const auto& layout = std::get<P>(boundaries);
         FlagRawCOOFaceLayout<KernelPolicy, false, false>(layout, part.face_mesh,
            trial.template GetCellFiniteElementSpace<C>(),
            test.template GetCellFiniteElementSpace<C>(), policies, flags, base);
         advance(layout.nnz_raw);
      });
      ConstexprLoop<std::tuple_size_v<Interiors>>([&](auto p)
      {
         constexpr size_t P = decltype(p)::value;
         const auto& part = std::get<P>(partition.InteriorFaceParts());
         using Part = std::remove_cvref_t<decltype(part)>;
         const auto& layouts = std::get<P>(interiors);
         const auto& tm = trial.template GetCellFiniteElementSpace<Part::minus_cell_index>();
         const auto& tp = trial.template GetCellFiniteElementSpace<Part::plus_cell_index>();
         const auto& rm = test.template GetCellFiniteElementSpace<Part::minus_cell_index>();
         const auto& rp = test.template GetCellFiniteElementSpace<Part::plus_cell_index>();
         auto block = [&]<bool R, bool C>(const auto& layout, const auto& t, const auto& r)
         {
            FlagRawCOOFaceLayout<KernelPolicy, R, C>(layout, part.face_mesh,
               t, r, policies, flags, base);
            advance(layout.nnz_raw);
         };
         block.template operator()<false, false>(layouts.minus_minus, tm, rm);
         block.template operator()<false, true>(layouts.minus_plus, tp, rm);
         block.template operator()<true, false>(layouts.plus_minus, tm, rp);
         block.template operator()<true, true>(layouts.plus_plus, tp, rp);
      });
      GENDIL_VERIFY(base == source_count,
         "Partition RawCOO emission plan does not cover all logical slots.");
   });
}

} // namespace gendil::details
