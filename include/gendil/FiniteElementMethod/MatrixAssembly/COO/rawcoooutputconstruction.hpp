// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

/**
 * @file
 * @brief Apply global output policies to completed RawCOO contributions.
 *
 * These internal helpers implement the Global stages of AssembleSparseMatrix
 * output construction, after local selection and before format finalization.
 * Each stage keeps selected triplets and appends its prescribed entries. The
 * shared selection scan also supports compact local emission planning.
 *
 * For example, given a completed owning stream raw and compatible essential
 * indices, the internal Dirichlet construction step is:
 * @code
 * auto constrained = details::ApplyRawCOOOutputPolicies<KernelPolicy>(
 *    std::move(raw), DirichletElimination{essential});
 * @endcode
 * This removes contributions touching constrained rows or columns and appends
 * one unit diagonal per constrained DoF, including when raw has no entries.
 * Normal assembly callers pass the policy to AssembleSparseMatrix instead.
 *
 * RawCOO is a contribution stream: several triplets may share coordinates.
 * Surviving triplets retain their original order and individual values; no
 * sorting, summation, or zero pruning occurs here. Thus two retained entries
 * (i,j,2) and (i,j,3) remain separate until a canonical-format finalizer combines
 * them. Insertions can also duplicate retained or previously inserted entries.
 *
 * Global stages execute left to right. Each filters the complete current
 * stream, then appends its own entries without testing them against its Keep
 * predicate. Later global stages see those entries. Local predicates must
 * already have been applied during emission and are skipped by this header.
 *
 * @see Compose, DirichletElimination, ApplyRawCOOOutputPolicies
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/outputconstruction.hpp"
#include "gendil/Algebra/SparseMatrixTypes/COO/rawcooview.hpp"
#include "gendil/Utilities/KernelContext/kernelplacementtraits.hpp"
#include "gendil/Utilities/Loop/kernelloop.hpp"
#include "gendil/Utilities/MathHelperFunctions/atomicadd.hpp"
#include "gendil/Utilities/checkedarithmetic.hpp"

#if defined(GENDIL_HAS_DEVICE_SPARSE_FINALIZATION)
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/deviceprimitives.hpp"
#endif

#include <limits>
#include <type_traits>
#include <utility>

namespace gendil::details {

/**
 * @brief Own compact destinations for a zero/one selection of n source slots.
 *
 * offsets has n+1 entries: offsets[0] is zero and offsets[i] counts selected
 * slots before i. A retained slot i writes to offsets[i]; a rejected slot has
 * offsets[i] == offsets[i+1]. retained_count equals offsets[n] and is available
 * on the host. The owner must outlive every borrowed pointer into offsets.
 */
struct RawCOOSelectionScan
{
   SyncHostDeviceArray<GlobalIndex, GlobalIndex> offsets;
   GlobalIndex retained_count = 0;
};

/// Synchronize integer planning data for read access in the selected space.
template<bool OnDevice, class T, class Size>
auto ReadOutputConstructionArray(const SyncHostDeviceArray<T, Size>& array)
{
   if constexpr (OnDevice) return ReadDevice(array);
   else return ReadHost(array);
}

/// Acquire overwrite-only planning storage, invalidating its other memory copy.
template<bool OnDevice, class T, class Size>
auto WriteOutputConstructionArray(SyncHostDeviceArray<T, Size>& array)
{
   if constexpr (OnDevice) return WriteDevice(array);
   else return WriteHost(array);
}

/// Addition for the device scan; binary flags bound the total by their count.
struct RawCOOSelectionSum
{
   GENDIL_HOST_DEVICE GlobalIndex operator()(GlobalIndex a, GlobalIndex b) const
   {
      return a + b;
   }
};

/**
 * @brief Compute stable compact destinations from zero/one selection flags.
 *
 * For flags {1,0,1}, the returned offsets are {0,1,1,2} and retained_count is 2.
 * An empty input returns one zero offset and a zero retained count. The flags
 * are read-only, and their entries must all be zero or one.
 *
 * Device execution uses an inclusive scan into offsets[1..n] with a leading
 * zero when device primitives support the input count. Only the final integer
 * total is copied to the host. Otherwise, integer flags are read on the host,
 * scanned there, and the offsets are prepared in device memory. Host execution
 * uses the same host scan. No numerical triplet data enters this operation.
 *
 * The host scan checks flag values; the device primitive assumes the binary
 * input contract. Allocation-count and byte-size overflow are checked before
 * allocation. The returned owner has readable offsets in the selected space.
 * Callers must order any earlier device writes to flags before this scan.
 */
template<class KernelPolicy>
RawCOOSelectionScan ScanRawCOOSelection(
   const SyncHostDeviceArray<GlobalIndex, GlobalIndex>& flags)
{
   constexpr bool OnDevice = is_device_configuration_v<KernelPolicy>;
   const GlobalIndex n = GetSize(flags);
   const auto size = CheckedAdd(n, GlobalIndex{1}, "RawCOO selection offset count overflow.");
   (void) CheckedMultiply(size, static_cast<GlobalIndex>(sizeof(GlobalIndex)),
      "RawCOO selection offset allocation overflow.");
   RawCOOSelectionScan result{MakeSyncHostDeviceArray<GlobalIndex>(size), 0};

#if defined(GENDIL_HAS_DEVICE_SPARSE_FINALIZATION)
   if constexpr (OnDevice)
   {
      if (DevicePrimitiveCanProcess(n))
      {
         auto* offsets = WriteDevice(result.offsets);
         KernelLoop<true>(GlobalIndex{1}, [=] GENDIL_HOST_DEVICE (GlobalIndex) { offsets[0] = 0; });
         if (n != 0)
            DeviceInclusiveScan(ReadDevice(flags), offsets + 1, n, RawCOOSelectionSum{});
         DeviceCopyToHost(&result.retained_count, offsets + n, sizeof(GlobalIndex));
         return result;
      }
   }
#endif

   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
   const auto* input = ReadHost(flags);
   auto* offsets = WriteHost(result.offsets);
   offsets[0] = 0;
   for (GlobalIndex i = 0; i < n; ++i)
   {
      GENDIL_VERIFY(input[i] <= 1, "RawCOO selection flags must be zero or one.");
      offsets[i + 1] = offsets[i] + input[i]; // The sum is bounded by n.
   }
   result.retained_count = offsets[n];
   if constexpr (OnDevice) (void) ReadDevice(result.offsets);
   return result;
}

/// Convert a supported integral count to GlobalIndex, rejecting negative counts.
template<class T>
GlobalIndex CheckedOutputConstructionCount(T value)
{
   static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>,
      "Output construction counts must be integers.");
   static_assert(sizeof(T) <= sizeof(GlobalIndex),
      "Output construction count exceeds the supported index width.");
   if constexpr (std::is_signed_v<T>)
      GENDIL_VERIFY(value >= 0, "Output construction count must be nonnegative.");
   return static_cast<GlobalIndex>(value);
}

/// Test an integer coordinate against a nonnegative extent before narrowing it.
template<class Coordinate, class Extent>
GENDIL_HOST_DEVICE bool ValidOutputConstructionCoordinate(Coordinate coordinate, Extent extent)
{
   static_assert(std::is_integral_v<Coordinate> && sizeof(Coordinate) <= sizeof(GlobalIndex),
      "Inserted output coordinates must use supported integer indices.");
   if constexpr (std::is_signed_v<Coordinate>)
      if (coordinate < 0) return false;
   return static_cast<GlobalIndex>(coordinate) < static_cast<GlobalIndex>(extent);
}

/**
 * @brief Return fresh storage containing one global policy's selected output.
 *
 * Keep(row,col) is evaluated for each valid input triplet. Selected triplets
 * are copied in source order, preserving duplicates and values. If insertion
 * hooks are present, InsertedEntry(k) is appended in increasing k order after
 * those survivors. Insertions bypass this policy's Keep predicate and occur
 * once per call, even for an empty input stream. Matrix dimensions are retained.
 * The input's logical contents are preserved; its memory mirrors may synchronize.
 *
 * policy may be a descriptor or a bound view. Binding uses BindOutputPolicy
 * with ADL customization and must preserve FilterStage::Global. Its borrowed
 * data must remain alive and stable until return. InsertedEntryCount() runs on
 * the host and must not dereference device-only storage. Keep and InsertedEntry
 * run in the memory space selected by KernelPolicy. Predicates must not rely
 * on traversal order or mutable shared state.
 *
 * The implementation flags, scans, allocates, copies, and inserts. Each output
 * slot has one writer; atomics are used only for coordinate-error reporting.
 * Coordinate validity, built-in policy extents, count representability, and
 * allocation sizes are checked. Invalid input coordinates are rejected before
 * invoking Keep; invalid inserted coordinates are reported after the fill.
 * Device work completes before return and before temporary buffers are freed.
 *
 * @see ApplyRawCOOOutputPolicies, ScanRawCOOSelection
 */
template<class KernelPolicy, class Value, class Index, class Policy>
RawCOOTripletBuffer<Value, Index> ApplyRawCOOOutputPolicy(
   const RawCOOTripletBuffer<Value, Index>& raw,
   const Policy& policy)
{
   constexpr bool OnDevice = is_device_configuration_v<KernelPolicy>;
   ValidateOutputPolicyDeclaration<Policy>();
   auto bound = BindOutputPolicy<OnDevice>(policy); // Includes ADL customization.
   ValidateBoundOutputPolicy<decltype(bound)>();
   static_assert(decltype(bound)::stage == FilterStage::Global,
      "Completed RawCOO transformations require a Global output policy.");
   static_assert(decltype(bound)::stage == Policy::stage,
      "Binding an output policy must preserve its declared stage.");

   const GlobalIndex rows = CheckedOutputConstructionCount(raw.num_rows);
   const GlobalIndex cols = CheckedOutputConstructionCount(raw.num_cols);
   const GlobalIndex count = CheckedOutputConstructionCount(raw.nnz_raw);
   ValidateOutputPolicyExtents(policy, rows, cols);
   ValidateOutputPolicyExtents(bound, rows, cols);
   const GlobalIndex inserted = [&] {
      if constexpr (HasInsertedEntryCount<decltype(bound)>)
         return CheckedOutputConstructionCount(bound.InsertedEntryCount());
      else return GlobalIndex{0};
   }();

   (void) CheckedMultiply(count, static_cast<GlobalIndex>(sizeof(GlobalIndex)),
      "RawCOO selection flag allocation overflow.");
   auto flags = MakeSyncHostDeviceArray<GlobalIndex>(count);
   auto errors = MakeSyncHostDeviceArray<unsigned long long>(GlobalIndex{1});
   WriteHost(errors)[0] = 0;
   auto* error_count = [&] {
      if constexpr (OnDevice) return ReadWriteDevice(errors);
      else return ReadWriteHost(errors);
   }();
   auto* selected = WriteOutputConstructionArray<OnDevice>(flags);
   const auto input = GetKernelReadView<OnDevice>(raw);
   KernelLoop<OnDevice>(count, [=] GENDIL_HOST_DEVICE (GlobalIndex k)
   {
      const bool valid = ValidOutputConstructionCoordinate(input.rows[k], input.num_rows) &&
                         ValidOutputConstructionCoordinate(input.cols[k], input.num_cols);
      selected[k] = valid && bound.Keep(input.rows[k], input.cols[k]);
      if (!valid) AtomicAddInPlace(*error_count, 1ULL);
   });
   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
   GENDIL_VERIFY(ReadHost(errors)[0] == 0,
      "RawCOO output construction received an out-of-range coordinate.");

   auto scan = ScanRawCOOSelection<KernelPolicy>(flags);
   const GlobalIndex total = CheckedAdd(scan.retained_count, inserted,
      "RawCOO output construction entry count overflow.");
   GENDIL_VERIFY(total <= static_cast<GlobalIndex>(std::numeric_limits<Index>::max()),
      "RawCOO output construction exceeds the output index range.");
   (void) CheckedMultiply(total, static_cast<GlobalIndex>(sizeof(Index)),
      "RawCOO output coordinate allocation overflow.");
   (void) CheckedMultiply(total, static_cast<GlobalIndex>(sizeof(Value)),
      "RawCOO output value allocation overflow.");

   auto result = AllocateRawCOOTripletBuffer<Value, Index>(
      raw.num_rows, raw.num_cols, static_cast<Index>(total));
   const auto output = GetKernelWriteView<OnDevice>(result);
   const auto* offsets = ReadOutputConstructionArray<OnDevice>(scan.offsets);
   KernelLoop<OnDevice>(count, [=] GENDIL_HOST_DEVICE (GlobalIndex k)
   {
      if (offsets[k] != offsets[k + 1])
      {
         const auto destination = offsets[k];
         output.rows[destination] = input.rows[k];
         output.cols[destination] = input.cols[k];
         output.values[destination] = input.values[k];
      }
   });

   if constexpr (HasInsertedEntry<decltype(bound)>)
   {
      error_count = [&] {
         if constexpr (OnDevice) return ReadWriteDevice(errors);
         else return ReadWriteHost(errors);
      }();
      const GlobalIndex begin = scan.retained_count;
      KernelLoop<OnDevice>(inserted, [=] GENDIL_HOST_DEVICE (GlobalIndex k)
      {
         const auto entry = bound.InsertedEntry(k);
         const bool valid = ValidOutputConstructionCoordinate(entry.row, output.num_rows) &&
                            ValidOutputConstructionCoordinate(entry.col, output.num_cols);
         if (!valid) AtomicAddInPlace(*error_count, 1ULL);
         const auto destination = begin + k;
         output.rows[destination] = static_cast<Index>(entry.row);
         output.cols[destination] = static_cast<Index>(entry.col);
         output.values[destination] = static_cast<Value>(entry.value);
      });
   }
   // Every captured source, offset, and policy view must outlive its kernels.
   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
   GENDIL_VERIFY(ReadHost(errors)[0] == 0,
      "Output policy inserted an out-of-range coordinate.");
   return result;
}

/// End the sequence by transferring the current owning stream to the caller.
template<class KernelPolicy, class RawCOO>
auto ApplyRawCOOOutputPolicySequence(RawCOO raw, const OutputPolicySequence<>&)
{
   return raw;
}
/// Apply each bound Global stage in order; Local stages were handled at emission.
template<class KernelPolicy, class RawCOO, class Head, class... Tail>
auto ApplyRawCOOOutputPolicySequence(
   RawCOO raw, const OutputPolicySequence<Head, Tail...>& policies)
{
   if constexpr (Head::stage == FilterStage::Global)
      raw = ApplyRawCOOOutputPolicy<KernelPolicy>(raw, policies.head);
   return ApplyRawCOOOutputPolicySequence<KernelPolicy>(std::move(raw), policies.tail);
}

/**
 * @brief Consume a completed stream and apply a policy's ordered Global stages.
 *
 * Pass an owning stream with std::move(raw), and either one policy or a Compose
 * result. Binding validates the policy declarations and Local-before-Global
 * ordering. Local selection must already have been performed during emission;
 * this function validates those policies but does not apply their predicates.
 *
 * Each Global stage filters the preceding stage's complete result, including
 * its insertions, then appends its own entries. An empty composition or one
 * containing only Local stages returns the input storage without allocating
 * another triplet buffer. That path has no explicit final device synchronization,
 * though binding may synchronize policy storage. Dimensions remain fixed, and
 * surviving duplicate contributions are never combined; duplicate reduction
 * belongs to subsequent format finalization.
 */
template<class KernelPolicy, class RawCOO, class Policies>
auto ApplyRawCOOOutputPolicies(RawCOO raw, const Policies& policies)
{
   constexpr bool OnDevice = is_device_configuration_v<KernelPolicy>;
   ValidateOutputPolicyExtents(policies, raw.num_rows, raw.num_cols);
   const auto bound = BindOutputPolicies<OnDevice>(policies);
   return ApplyRawCOOOutputPolicySequence<KernelPolicy>(std::move(raw), bound);
}

} // namespace gendil::details
