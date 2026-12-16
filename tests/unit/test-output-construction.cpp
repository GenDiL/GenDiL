// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoooutputconstruction.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcooemissionplan.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/coofinalization.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/CSR/csrfinalization.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/CSC/cscfinalization.hpp"
#ifdef GENDIL_USE_HYPRE
#include "gendil/FiniteElementMethod/MatrixAssembly/HypreCSR/hyprecsrfinalization.hpp"
#endif

#include <array>
#include <cmath>
#include <iostream>
#include <type_traits>
#include <utility>

using namespace gendil;

namespace custom_policy {
struct BorrowedMask
{
   static constexpr auto stage = FilterStage::Global;
   const SyncHostDeviceArray<GlobalIndex>* mask;
};
struct MaskView
{
   static constexpr auto stage = FilterStage::Global;
   const GlobalIndex* mask;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex row, GlobalIndex col) const
   {
      return mask[row] && mask[col];
   }
};
template<bool OnDevice>
auto BindOutputPolicy(const BorrowedMask& policy)
{
   if constexpr (OnDevice) return MaskView{ReadDevice(*policy.mask)};
   else return MaskView{ReadHost(*policy.mask)};
}
} // namespace custom_policy

namespace {

bool Check(bool condition, const char* message)
{
   if (!condition) std::cerr << message << '\n';
   return condition;
}

using EntryMap = details::RawCOOAssemblyEntryMap;
static_assert(std::is_copy_constructible_v<EntryMap>);
static_assert(std::is_copy_assignable_v<EntryMap>);
static_assert(std::is_trivially_destructible_v<EntryMap>);
static_assert(!std::is_copy_constructible_v<details::RawCOOEmissionPlan>);
static_assert(std::is_move_constructible_v<details::RawCOOEmissionPlan>);
static_assert(std::is_same_v<
   decltype(std::declval<const EntryMap&>().offsets[GlobalIndex{}]),
   const GlobalIndex&>);

// A named helper keeps extended device lambdas out of the planner's local
// enumeration closure type, which NVCC cannot use as an enclosing template.
template<bool OnDevice>
void SelectEntryMapFixture(GlobalIndex* flags)
{
   KernelLoop<OnDevice>(GlobalIndex{6},
      [=] GENDIL_HOST_DEVICE (GlobalIndex i)
      {
         flags[i] = i != 1 && i != 4;
      });
}

template<class KernelPolicy>
bool TestPreparedEntryMap()
{
   constexpr bool OnDevice = is_device_configuration_v<KernelPolicy>;
   details::RawCOOEmissionPlan owner;
   EntryMap map;
   {
      auto source = details::MakeRawCOOEmissionPlan<KernelPolicy>(
         6, [](GlobalIndex* flags) { SelectEntryMapFixture<OnDevice>(flags); });
      map = source.entry_map;
      owner = std::move(source);
   }
   // The source owner is gone. The copied map still borrows the allocation now
   // held by owner, and its slice must retain global compact destinations.
   const auto slice = map.Slice(2, 3);
   bool ok = Check(owner.retained_slot_count == 4 &&
      map.SourceCapacity(4) == 6 && slice.SourceCapacity(4) == 3,
      "Prepared entry map confused logical and retained capacities.");
#ifdef GENDIL_USE_DEVICE
   if constexpr (OnDevice)
      ok = Check(map.offsets.device_pointer != nullptr &&
         map.offsets.host_pointer == nullptr &&
         slice.offsets.device_pointer == map.offsets.device_pointer + 2 &&
         slice.offsets.host_pointer == nullptr,
         "Device entry-map slicing must preserve the prepared memory space.") && ok;
   else
      ok = Check(map.offsets.host_pointer != nullptr &&
         map.offsets.device_pointer == nullptr &&
         slice.offsets.host_pointer == map.offsets.host_pointer + 2 &&
         slice.offsets.device_pointer == nullptr,
         "Host entry-map slicing must preserve the prepared memory space.") && ok;
#endif

   auto result = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{11});
   auto* host_result = WriteHost(result);
   for (GlobalIndex i = 0; i < 11; ++i) host_result[i] = 99;
   auto* output = [&]
   {
      if constexpr (OnDevice) return ReadWriteDevice(result);
      else return ReadWriteHost(result);
   }();
   KernelLoop<OnDevice>(GlobalIndex{6},
      [map, slice, output] GENDIL_HOST_DEVICE (GlobalIndex i)
      {
         output[i + 1] = map(i);
         if (i < 3) output[i + 7] = slice(i);
      });
   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }

   const auto* actual = ReadHost(result);
   constexpr std::array<GlobalIndex, 11> expected{
      99, 0, RawCOOInactiveOffset, 1, 2, RawCOOInactiveOffset, 3,
      1, 2, RawCOOInactiveOffset, 99};
   for (GlobalIndex i = 0; i < expected.size(); ++i)
      ok = Check(actual[i] == expected[i],
         "Directly captured entry map or nonzero slice has an incorrect destination.") && ok;

   auto rejected = details::MakeRawCOOEmissionPlan<KernelPolicy>(
      6, [](GlobalIndex*) {});
   const auto rejected_map = rejected.entry_map;
   output = [&]
   {
      if constexpr (OnDevice) return ReadWriteDevice(result);
      else return ReadWriteHost(result);
   }();
   KernelLoop<OnDevice>(GlobalIndex{6},
      [rejected_map, output] GENDIL_HOST_DEVICE (GlobalIndex i)
      {
         output[i + 1] = rejected_map(i);
      });
   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
   actual = ReadHost(result);
   ok = Check(rejected.retained_slot_count == 0,
      "All-rejected entry map allocated retained entries.") && ok;
   for (GlobalIndex i = 1; i <= 6; ++i)
      ok = Check(actual[i] == RawCOOInactiveOffset,
         "All-rejected entry map exposed an active destination.") && ok;

   auto empty = details::MakeRawCOOEmissionPlan<KernelPolicy>(
      0, [](GlobalIndex*) {});
   const auto empty_slice = empty.entry_map.Slice(0, 0);
   ok = Check(empty.retained_slot_count == 0 && empty_slice.SourceCapacity(99) == 0,
      "Empty entry map must retain an empty logical extent.") && ok;
   return ok;
}

using Dense = std::array<Real, 16>;
constexpr Dense constrained{
   5, 0, 0, 0,
   0, 1, 0, 0,
  -2, 0, 5, 0,
   0, 0, 0, 1};

auto MakeFixture()
{
   constexpr std::array<GlobalIndex, 10> rows{0, 1, 0, 1, 0, 2, 2, 3, 3, 0};
   constexpr std::array<GlobalIndex, 10> cols{0, 1, 0, 0, 1, 2, 0, 3, 3, 3};
   constexpr std::array<Real, 10> values{2, 4, 3, 7, 7, 5, -2, 0, 6, 9};
   auto raw = MakeRawCOOTripletBuffer(4UL, 4UL, rows.size());
   const auto v = GetHostWriteView(raw);
   for (GlobalIndex k = 0; k < rows.size(); ++k)
   {
      v.rows[k] = rows[k]; v.cols[k] = cols[k]; v.values[k] = values[k];
   }
   return raw;
}

bool CheckDense(const Dense& actual, const Dense& expected)
{
   bool ok = true;
   for (GlobalIndex k = 0; k < actual.size(); ++k)
      ok = Check(std::isfinite(actual[k]) && actual[k] == expected[k],
         "Output matrix differs from the literal dense oracle.") && ok;
   return ok;
}

template<class KernelPolicy>
bool CheckFinalizers(const RawCOOTripletBuffer<>& raw, const Dense& expected,
                     GlobalIndex expected_nnz = 5)
{
   auto coo = FinalizeRawCOOToCOO<KernelPolicy>(raw, HostCOOBackend<>{});
   auto csr = FinalizeRawCOOToCSR<KernelPolicy>(raw, HostCSRBackend<>{});
   auto csc = FinalizeRawCOOToCSC<KernelPolicy>(raw, HostCSCBackend<>{});
   bool ok = Check(coo.nnz == expected_nnz && csr.nnz == expected_nnz && csc.nnz == expected_nnz,
      "Finalization reduced or retained the wrong number of coordinates.");
   Dense coo_dense{}, csr_dense{}, csc_dense{};
   const auto cv = GetHostReadView(coo);
   const auto rv = GetHostReadView(csr);
   const auto sv = GetHostReadView(csc);
   for (GlobalIndex k = 0; k < cv.nnz; ++k)
   {
      coo_dense[4 * cv.rows[k] + cv.cols[k]] += cv.values[k];
      if (k) ok = Check(cv.rows[k - 1] < cv.rows[k] ||
         (cv.rows[k - 1] == cv.rows[k] && cv.cols[k - 1] < cv.cols[k]),
         "COO finalization did not produce canonical coordinates.") && ok;
   }
   for (GlobalIndex row = 0; row < 4; ++row)
      for (GlobalIndex k = rv.row_ptr[row]; k < rv.row_ptr[row + 1]; ++k)
      {
         csr_dense[4 * row + rv.col_ind[k]] += rv.values[k];
         if (k > rv.row_ptr[row]) ok = Check(rv.col_ind[k - 1] < rv.col_ind[k],
            "CSR columns are not strictly increasing.") && ok;
      }
   for (GlobalIndex col = 0; col < 4; ++col)
      for (GlobalIndex k = sv.col_ptr[col]; k < sv.col_ptr[col + 1]; ++k)
      {
         csc_dense[4 * sv.row_ind[k] + col] += sv.values[k];
         if (k > sv.col_ptr[col]) ok = Check(sv.row_ind[k - 1] < sv.row_ind[k],
            "CSC rows are not strictly increasing.") && ok;
      }
   ok = CheckDense(coo_dense, expected) && CheckDense(csr_dense, expected) &&
        CheckDense(csc_dense, expected) && ok;
#ifdef GENDIL_USE_HYPRE
   auto hypre = FinalizeRawCOOToHypreCSR<KernelPolicy>(raw, HypreCSRHostBackend{});
   const auto hv = GetHostReadView(hypre.csr);
   Dense hd{};
   ok = Check(hypre.csr.nnz == expected_nnz, "HypreCSR has the wrong entry count.") && ok;
   for (GlobalIndex row = 0; row < 4; ++row)
   {
      for (auto k = hv.row_ptr[row]; k < hv.row_ptr[row + 1]; ++k)
         hd[4 * row + hv.col_ind[k]] += hv.values[k];
      if (expected[4 * row + row] != 0)
         ok = Check(hv.row_ptr[row] != hv.row_ptr[row + 1] &&
            hv.col_ind[hv.row_ptr[row]] == row, "HypreCSR diagonal is not first.") && ok;
   }
   ok = CheckDense(hd, expected) && ok;
#endif
   return ok;
}

struct DropDiagonal
{
   static constexpr auto stage = FilterStage::Global;
   GlobalIndex index;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex row, GlobalIndex col) const
   { return row != index || col != index; }
};

struct InsertCancellingDuplicates
{
   static constexpr auto stage = FilterStage::Global;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex, GlobalIndex) const { return true; }
   GENDIL_HOST_DEVICE GlobalIndex InsertedEntryCount() const { return 2; }
   GENDIL_HOST_DEVICE auto InsertedEntry(GlobalIndex k) const
   { return details::ConstructedOutputEntry{0, 2, k == 0 ? Real{4} : Real{-4}}; }
};

template<class KernelPolicy>
bool TestPolicies()
{
   constexpr bool OnDevice = is_device_configuration_v<KernelPolicy>;
   const std::array<GlobalIndex, 3> indices{3, 1, 3};
   auto essential = MakeEssentialDofs(4, indices);
   auto raw = MakeFixture();
   auto result = details::ApplyRawCOOOutputPolicy<KernelPolicy>(raw, DirichletElimination{essential});
   bool ok = Check(result.nnz_raw == 6, "Dirichlet output must retain raw duplicates.");
#ifdef GENDIL_USE_DEVICE
   if constexpr (OnDevice)
      ok = Check(IsDeviceValid(result.values) && !IsHostValid(result.values),
         "Device filtering must leave numerical output device-authoritative.") && ok;
#endif
   const auto r = GetHostReadView(result);
   constexpr std::array<GlobalIndex, 6> er{0, 0, 2, 2, 1, 3};
   constexpr std::array<GlobalIndex, 6> ec{0, 0, 2, 0, 1, 3};
   constexpr std::array<Real, 6> ev{2, 3, 5, -2, 1, 1};
   for (GlobalIndex k = 0; k < 6; ++k)
      ok = Check(r.rows[k] == er[k] && r.cols[k] == ec[k] && r.values[k] == ev[k],
         "Filtering must be stable and append identities exactly once.") && ok;
   ok = Check(raw.nnz_raw == 10 && GetHostReadView(raw).values[1] == 4,
      "Global construction modified its source stream.") && ok;
   ok = CheckFinalizers<KernelPolicy>(result, constrained) && ok;

   auto repeated = details::ApplyRawCOOOutputPolicies<KernelPolicy>(MakeFixture(),
      Compose(DirichletElimination{essential}, Compose(DirichletElimination{essential})));
   ok = Check(repeated.nnz_raw == 6, "Repeated Dirichlet construction must be idempotent.") && ok;
   ok = CheckFinalizers<KernelPolicy>(repeated, constrained) && ok;

   auto dropped = details::ApplyRawCOOOutputPolicies<KernelPolicy>(MakeFixture(),
      Compose(DirichletElimination{essential}, DropDiagonal{1}));
   Dense after_drop = constrained; after_drop[5] = 0;
   ok = CheckFinalizers<KernelPolicy>(dropped, after_drop, 4) && ok;

   auto duplicates = details::ApplyRawCOOOutputPolicies<KernelPolicy>(MakeFixture(),
      Compose(DirichletElimination{essential}, InsertCancellingDuplicates{}));
   ok = Check(duplicates.nnz_raw == 8, "Inserted duplicate contributions were prematurely reduced.") && ok;
   ok = CheckFinalizers<KernelPolicy>(duplicates, constrained, 6) && ok;

   auto empty = MakeRawCOOTripletBuffer(4UL, 4UL, 0UL);
   auto identities = details::ApplyRawCOOOutputPolicy<KernelPolicy>(empty, DirichletElimination{essential});
   Dense only_id{}; only_id[5] = only_id[15] = 1;
   ok = Check(identities.nnz_raw == 2, "Empty streams still require constrained identities.") && ok;
   ok = CheckFinalizers<KernelPolicy>(identities, only_id, 2) && ok;

   const std::array<GlobalIndex, 4> every_index{0, 1, 2, 3};
   auto every = MakeEssentialDofs(4, every_index);
   auto all_constrained = details::ApplyRawCOOOutputPolicy<KernelPolicy>(raw, DirichletElimination{every});
   const Dense identity{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
   ok = Check(all_constrained.nnz_raw == 4, "All-constrained output is not exactly one identity per DoF.") && ok;
   ok = CheckFinalizers<KernelPolicy>(all_constrained, identity, 4) && ok;

   auto no_constraints = MakeEssentialDofs(4, {});
   auto unconstrained = details::ApplyRawCOOOutputPolicy<KernelPolicy>(raw,
      DirichletElimination{no_constraints});
   ok = Check(unconstrained.nnz_raw == raw.nnz_raw,
      "Empty essential sets must preserve every contribution.") && ok;

   auto unchanged = details::ApplyRawCOOOutputPolicies<KernelPolicy>(MakeFixture(), Compose());
   ok = Check(unchanged.nnz_raw == 10, "Empty policy composition is not identity.") && ok;

   auto labels = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{4});
   auto* label_data = WriteHost(labels);
   label_data[0] = 42; label_data[1] = 7; label_data[2] = 42; label_data[3] = 7;
   const auto local = details::BindOutputPolicies<OnDevice>(Compose(BlockDiagonalSelection{labels}));
   static_assert(details::HasLocalOutputPolicies<decltype(local)>);
   auto flags = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{16});
   auto* flag_data = details::WriteOutputConstructionArray<OnDevice>(flags);
   KernelLoop<OnDevice>(GlobalIndex{16}, [=] GENDIL_HOST_DEVICE (GlobalIndex k) {
      flag_data[k] = details::KeepLocalOutputEntry(local, k / 4, k % 4);
   });
   auto scan = details::ScanRawCOOSelection<KernelPolicy>(flags);
   ok = Check(scan.retained_count == 8, "Noncontiguous algebraic block labels were misinterpreted.") && ok;
   const auto* prefix = ReadHost(scan.offsets);
   constexpr std::array<GlobalIndex, 17> expected_prefix{0,1,1,2,2,2,3,3,4,5,5,6,6,6,7,7,8};
   for (GlobalIndex k = 0; k < 17; ++k)
      ok = Check(prefix[k] == expected_prefix[k], "Selection scan has incorrect exclusive offsets.") && ok;

   const auto diagonal = details::BindOutputPolicies<OnDevice>(
      Compose(DiagonalSelection{}, BlockDiagonalSelection{labels}));
   flag_data = details::WriteOutputConstructionArray<OnDevice>(flags);
   KernelLoop<OnDevice>(GlobalIndex{16}, [=] GENDIL_HOST_DEVICE (GlobalIndex k) {
      flag_data[k] = details::KeepLocalOutputEntry(diagonal, k / 4, k % 4);
   });
   scan = details::ScanRawCOOSelection<KernelPolicy>(flags);
   ok = Check(scan.retained_count == 4, "Local predicates were not combined by conjunction.") && ok;

   auto mask = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{4});
   auto* m = WriteHost(mask); m[0] = 1; m[1] = 0; m[2] = 1; m[3] = 0;
   auto custom = details::ApplyRawCOOOutputPolicy<KernelPolicy>(raw, custom_policy::BorrowedMask{&mask});
   Dense free_free = constrained; free_free[5] = free_free[15] = 0;
   ok = CheckFinalizers<KernelPolicy>(custom, free_free, 3) && ok;

   m = WriteHost(mask); m[0] = m[1] = m[2] = m[3] = 0;
   auto rejected = details::ApplyRawCOOOutputPolicy<KernelPolicy>(raw, custom_policy::BorrowedMask{&mask});
   ok = Check(rejected.nnz_raw == 0, "All-rejected output must have no uninitialized slots.") && ok;
   ok = CheckFinalizers<KernelPolicy>(rejected, Dense{}, 0) && ok;

   auto none = MakeEssentialDofs(0, {});
   auto zero = MakeRawCOOTripletBuffer(0UL, 0UL, 0UL);
   auto zero_result = details::ApplyRawCOOOutputPolicy<KernelPolicy>(zero, DirichletElimination{none});
   ok = Check(zero_result.nnz_raw == 0 && zero_result.num_rows == 0,
      "Zero-sized construction is incorrect.") && ok;
   return ok;
}

} // namespace

int main()
{
   bool ok = TestPreparedEntryMap<SerialKernelConfiguration>();
   ok = TestPolicies<SerialKernelConfiguration>() && ok;
#ifdef GENDIL_USE_DEVICE
   using DevicePolicy = DeviceKernelConfiguration<ThreadBlockLayout<>, 0, 1>;
   ok = TestPreparedEntryMap<DevicePolicy>() && ok;
   ok = TestPolicies<DevicePolicy>() && ok;
#endif
   return ok ? 0 : 1;
}
