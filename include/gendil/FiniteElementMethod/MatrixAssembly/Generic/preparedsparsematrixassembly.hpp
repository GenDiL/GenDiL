// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Prepare sparse storage once, then refill its values from assembly contributions.
 *
 * This internal layer consumes an AssemblyStructure and a selected coordinate
 * stream. It allocates one matrix, maps original source slots to numerical
 * destinations, and caches any duplicate-reduction work. It does not evaluate
 * a weak form or apply output policies: the supplied stream already describes
 * the retained contributions and fixed insertions.
 *
 * For example, one source slot can receive several terms at the same matrix
 * coordinate. A fixed insertion is restored on each numerical update:
 * @code
 * using namespace gendil;
 * using namespace gendil::details;
 * AssemblyStructure structure;
 * structure.num_rows = structure.num_cols = structure.source_count = 1;
 * structure.rows = {0};
 * structure.cols = {0};
 * structure.blocks = {{0, 1, 1, 0, 0, 0, 0, 0, true}};
 * std::vector<OutputContribution> stream{
 *    {0, 0, 0, 0},                         // Retain original source 0.
 *    {0, 0, InactiveAssemblyEntry, 7}};    // Insert a fixed value of 7.
 * auto leaf = PrepareSparseMatrixAssembly<MatrixAssemblyType::CSR, SerialKernelConfiguration>(
 *    structure,
 *    stream,
 *    HostCSRBackend<>{},
 *    true,                                // Direct CSR accumulation.
 *    false);                              // Ordinary writes in this serial example.
 * leaf.Reset();
 * const auto sink = leaf.execution;
 * const AssemblyEntry entry{};            // Source 0, block 0, coordinate (0, 0).
 * sink.Add(entry, 2);
 * sink.Add(entry, 3);
 * leaf.Finish();
 * const Real value = ReadHost(leaf.matrix.values)[0]; // 7 + 2 + 3 = 12.
 * @endcode
 *
 * Direct CSR accumulates into the final matrix. Contribution-stream routes
 * retain individual source values, then reduce duplicates into canonical COO,
 * CSR, CSC, or optional HypreCSR storage. RawCOO keeps stream order and duplicate
 * coordinates. Reset restores insertion values; it never adds them to values
 * left over from the preceding update.
 *
 * Owners remain on the host; execution maps and writers borrow their storage
 * through HostDevicePointer handles prepared for the selected memory space.
 * Unlike an enclosing assembly driver, these low-level routines do not promise
 * device completion on return. The caller must order reset, emission, and
 * finalization, and complete device work before observing results or releasing
 * storage. See PreparedSparseMatrixAssembly for the reuse and lifetime contracts.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/outputcontribution.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/matrixassemblytype.hpp"
#include "gendil/Algebra/SparseMatrixTypes/COO/rawcoo.hpp"
#include "gendil/Algebra/SparseMatrixTypes/COO/coomatrix.hpp"
#include "gendil/Algebra/SparseMatrixTypes/CSR/csrmatrix.hpp"
#include "gendil/Algebra/SparseMatrixTypes/CSC/cscmatrix.hpp"
#ifdef GENDIL_USE_HYPRE
#include "gendil/Algebra/SparseMatrixTypes/HypreCSR/hyprecsrmatrix.hpp"
#endif
#include "gendil/Utilities/KernelContext/kernelplacementtraits.hpp"
#include "gendil/Utilities/Loop/kernelloop.hpp"
#include "gendil/Utilities/MathHelperFunctions/atomicadd.hpp"
#include "gendil/Utilities/checkedarithmetic.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace gendil::details {

/**
 * Numerical addressing chosen during preparation, independently of the final
 * matrix format. RawCOO uses source identity; FilteredRawCOO uses stored stream
 * offsets. DGCSR computes final CSR offsets from column runs; PreparedCSR
 * stores those offsets explicitly. The latter two accumulate duplicates at
 * their final destination rather than reducing a numerical contribution stream.
 */
enum class PreparedEntryMapKind { RawCOO, FilteredRawCOO, DGCSR, PreparedCSR };

/** One consecutive range of native trial entries with consecutive CSR column ranks. */
struct DGColumnRun
{
   /// Half-open range [native_begin, native_end) within a source block's trial axis.
   GlobalIndex native_begin = 0;
   GlobalIndex native_end = 0;
   /// Zero-based position of native_begin within each participating CSR row.
   GlobalIndex column_rank = 0;
};

/**
 * @brief Resolve complete retained DG blocks without a per-source address array.
 *
 * block_run_ptr selects the runs for entry.block. For a matching trial entry,
 * the destination is row_ptr[entry.row] + run.column_rank + entry.trial_entry
 * - run.native_begin. Column ranks must be identical across the block's test
 * rows. Component-major numbering or inserted columns can require several
 * runs; Resolve searches only that block's runs. Removed blocks have none.
 *
 * These are borrowed, read-only handles. The caller supplies valid block,
 * native-entry, and row identities from the prepared structure; Resolve does
 * not check bounds or inspect restrictions. No matching run returns inactive.
 */
struct DGCSRAssemblyEntryMap
{
   /// Row offsets of the final CSR matrix, indexed by algebraic row.
   HostDevicePointer<const GlobalIndex> row_ptr;
   /// One run-range boundary per source block, followed by an end sentinel.
   HostDevicePointer<const GlobalIndex> block_run_ptr;
   /// Affine column-rank ranges shared by all test rows of their source block.
   HostDevicePointer<const DGColumnRun> runs;

   /// Return a leaf-local address (target=0), or an inactive address.
   GENDIL_HOST_DEVICE EntryAddress Resolve(const AssemblyEntry& entry) const
   {
      for (GlobalIndex k = block_run_ptr[entry.block];
           k < block_run_ptr[entry.block + 1]; ++k)
      {
         const auto run = runs[k];
         if (entry.trial_entry >= run.native_begin && entry.trial_entry < run.native_end)
            return {0, row_ptr[entry.row] + run.column_rank +
               entry.trial_entry - run.native_begin};
      }
      return {};
   }
};

/**
 * @brief Map an original source contribution to this leaf's numerical buffer.
 *
 * Identity addressing can still be used when insertions follow the unchanged
 * original source prefix. Stored addresses cover every original source slot;
 * excluded sources contain InactiveAssemblyEntry. For direct CSR the offsets
 * index final values; otherwise they index retained contribution-stream values.
 *
 * Resolve performs no policy evaluation, allocation, or synchronization. All
 * active addresses use target=0; routing among matrix pieces is external.
 */
struct PreparedAssemblyEntryMap
{
   PreparedEntryMapKind kind = PreparedEntryMapKind::RawCOO;
   /// Source-to-destination array for FilteredRawCOO and PreparedCSR only.
   HostDevicePointer<const GlobalIndex> source_offsets;
   /// Analytical map used only when kind is DGCSR.
   DGCSRAssemblyEntryMap dg;

   /// Resolve valid original-source metadata; synthetic insertions use reset values.
   GENDIL_HOST_DEVICE EntryAddress Resolve(const AssemblyEntry& entry) const
   {
      if (kind == PreparedEntryMapKind::RawCOO) return {0, entry.source};
      if (kind == PreparedEntryMapKind::DGCSR) return dg.Resolve(entry);
      return {0, source_offsets[entry.source]};
   }
};

/**
 * Accumulate an already weighted scalar into an active leaf-local address.
 * The caller checks activity and bounds; target and entry metadata are unused.
 * Ordinary writes require exclusive destinations among concurrent callers.
 * Atomic mode uses the execution backend's AtomicAddInPlace for shared
 * destinations; it does not order reset/finalization or make concurrent
 * non-atomic accesses safe.
 */
struct PreparedAssemblyWriter
{
   HostDevicePointer<Real> values;
   bool atomic_updates = false;

   GENDIL_HOST_DEVICE void Add(
      EntryAddress address, const AssemblyEntry&, Real value) const
   {
      if (atomic_updates) AtomicAddInPlace(values[address.offset], value);
      else values[address.offset] += value;
   }
};

/**
 * Kernel-copyable sink joining address resolution, inactive-entry suppression,
 * and accumulation. Copies borrow the same storage and do not extend its life
 * or update synchronized-array validity. PreparedSparseMatrixAssembly performs that
 * bookkeeping before numerical writes.
 */
struct PreparedOutputExecution
{
   PreparedAssemblyEntryMap map;
   PreparedAssemblyWriter writer;

   GENDIL_HOST_DEVICE void Add(const AssemblyEntry& entry, Real value) const
   {
      const auto address = map.Resolve(entry);
      if (address.IsActive()) writer.Add(address, entry, value);
   }
};

/**
 * Make the selected array copy readable, transferring contents if needed, and
 * borrow it. Only the selected host/device pointer in the result is populated.
 */
template<bool OnDevice, class T, class Size>
HostDevicePointer<const T> ReadPreparedArray(const SyncHostDeviceArray<T, Size>& array)
{
   HostDevicePointer<const T> result;
   if constexpr (OnDevice)
   {
#if defined(GENDIL_USE_DEVICE)
      result.device_pointer = ReadDevice(array);
#else
      static_assert(!OnDevice, "Device prepared assembly requires a device backend.");
#endif
   }
   else result.host_pointer = ReadHost(array);
   return result;
}

/**
 * Borrow storage for a complete overwrite in the selected space. Marks that
 * side valid and the other invalid without transferring prior contents from
 * the other side.
 */
template<bool OnDevice, class T, class Size>
HostDevicePointer<T> WritePreparedArray(SyncHostDeviceArray<T, Size>& array)
{
   HostDevicePointer<T> result;
   if constexpr (OnDevice)
   {
#if defined(GENDIL_USE_DEVICE)
      result.device_pointer = WriteDevice(array);
#else
      static_assert(!OnDevice, "Device prepared assembly requires a device backend.");
#endif
   }
   else result.host_pointer = WriteHost(array);
   return result;
}

/// Copy a host vector into scoped synchronized storage with a valid host copy.
template<class T>
SyncHostDeviceArray<T> MakePreparedArray(const std::vector<T>& values)
{
   const auto count = static_cast<GlobalIndex>(values.size());
   (void)CheckedMultiply(count, static_cast<GlobalIndex>(sizeof(T)),
      "Prepared assembly metadata allocation overflow.");
   auto result = MakeSyncHostDeviceArray<T>(count);
   auto* output = WriteHost(result);
   for (GlobalIndex i = 0; i < count; ++i) output[i] = values[i];
   return result;
}

/// Storage type for supported algebraic formats; RawCOO does not use a backend.
template<MatrixAssemblyType Format, class Backend> struct PreparedMatrixType;
template<class B> struct PreparedMatrixType<MatrixAssemblyType::RawCOO, B>
{ using type = RawCOOTripletBuffer<>; };
template<class B> struct PreparedMatrixType<MatrixAssemblyType::COO, B>
{ using type = COOMatrix<Real, GlobalIndex, B>; };
template<class B> struct PreparedMatrixType<MatrixAssemblyType::CSR, B>
{ using type = CSRMatrix<Real, GlobalIndex, B>; };
template<class B> struct PreparedMatrixType<MatrixAssemblyType::CSC, B>
{ using type = CSCMatrix<Real, GlobalIndex, B>; };
#ifdef GENDIL_USE_HYPRE
template<class B> struct PreparedMatrixType<MatrixAssemblyType::HypreCSR, B>
{ using type = HypreCSRMatrix<B>; };
#endif

/// Algebraic coordinate of one stored matrix entry, without source identity.
struct PreparedCoordinate
{
   GlobalIndex row;
   GlobalIndex col;
};

/**
 * Coordinate ordering for canonical output: row-major for COO/CSR, column-major
 * for CSC, and row-major with the diagonal first in each row for HypreCSR.
 * Preparation uses a stable sort so duplicate contributions keep stream order.
 */
template<MatrixAssemblyType Format>
bool PreparedCoordinateLess(const OutputContribution& a, const OutputContribution& b)
{
   if constexpr (Format == MatrixAssemblyType::CSC)
      return std::tie(a.col, a.row) < std::tie(b.col, b.row);
#ifdef GENDIL_USE_HYPRE
   else if constexpr (Format == MatrixAssemblyType::HypreCSR)
   {
      if (a.row != b.row) return a.row < b.row;
      const bool ad = a.row == a.col;
      const bool bd = b.row == b.col;
      if (ad != bd) return ad;
      return a.col < b.col;
   }
#endif
   else return std::tie(a.row, a.col) < std::tie(b.row, b.col);
}

/// Access the owned numerical array, including the CSR storage inside HypreCSR.
template<class Matrix>
auto& PreparedMatrixValues(Matrix& matrix)
{
   if constexpr (requires { matrix.csr; }) return matrix.csr.values;
   else return matrix.values;
}

/// Check representability before converting a prepared extent to a backend index.
template<class Index>
Index PreparedNarrow(GlobalIndex value)
{
   GENDIL_VERIFY(value <= static_cast<GlobalIndex>(std::numeric_limits<Index>::max()),
      "Prepared sparse output exceeds its index range.");
   return static_cast<Index>(value);
}

/**
 * Allocate matrix storage, fill its coordinates, and initialize values to zero.
 * Coordinates must already be in bounds and in the format's canonical order
 * without duplicates, except that RawCOO accepts literal stream order and
 * multiplicity. This helper does not sort, select, or reduce its input.
 *
 * The supplied backend is retained by canonical matrices. HypreCSR also records
 * explicit/missing diagonal metadata; it does not manufacture missing diagonals.
 */
template<MatrixAssemblyType Format, class Backend>
typename PreparedMatrixType<Format, Backend>::type MakePreparedMatrix(
   GlobalIndex num_rows, GlobalIndex num_cols,
   const std::vector<PreparedCoordinate>& coordinates, Backend backend)
{
   const auto nnz = static_cast<GlobalIndex>(coordinates.size());
   (void)CheckedMultiply(nnz, static_cast<GlobalIndex>(sizeof(Real)),
      "Prepared sparse value allocation overflow.");
   (void)CheckedMultiply(nnz, static_cast<GlobalIndex>(sizeof(GlobalIndex)),
      "Prepared sparse coordinate allocation overflow.");
   GlobalIndex row_count = 0, col_count = 0;
   if constexpr (Format == MatrixAssemblyType::CSR
#ifdef GENDIL_USE_HYPRE
      || Format == MatrixAssemblyType::HypreCSR
#endif
      )
   {
      row_count = CheckedAdd(num_rows, GlobalIndex{1},
         "Prepared CSR row pointer count overflow.");
      (void)CheckedMultiply(row_count, static_cast<GlobalIndex>(sizeof(GlobalIndex)),
         "Prepared CSR row pointer allocation overflow.");
   }
   if constexpr (Format == MatrixAssemblyType::CSC)
   {
      col_count = CheckedAdd(num_cols, GlobalIndex{1},
         "Prepared CSC column pointer count overflow.");
      (void)CheckedMultiply(col_count, static_cast<GlobalIndex>(sizeof(GlobalIndex)),
         "Prepared CSC column pointer allocation overflow.");
   }

   if constexpr (Format == MatrixAssemblyType::RawCOO || Format == MatrixAssemblyType::COO)
   {
      auto matrix = [&]
      {
         if constexpr (Format == MatrixAssemblyType::RawCOO)
            return MakeRawCOOTripletBuffer(num_rows, num_cols, nnz);
         else return MakeCOOMatrix<Real, GlobalIndex, Backend>(
            num_rows, num_cols, nnz, std::move(backend));
      }();
      auto* rows = WriteHost(matrix.rows);
      auto* cols = WriteHost(matrix.cols);
      auto* values = WriteHost(matrix.values);
      for (GlobalIndex i = 0; i < nnz; ++i)
      {
         rows[i] = coordinates[i].row;
         cols[i] = coordinates[i].col;
         values[i] = 0;
      }
      return matrix;
   }
   else if constexpr (Format == MatrixAssemblyType::CSR)
   {
      auto matrix = MakeCSRMatrix<Real, GlobalIndex, Backend>(
         num_rows, num_cols, nnz, std::move(backend));
      auto* ptr = WriteHost(matrix.row_ptr);
      auto* cols = WriteHost(matrix.col_ind);
      auto* values = WriteHost(matrix.values);
      std::fill_n(ptr, row_count, GlobalIndex{0});
      for (GlobalIndex i = 0; i < nnz; ++i)
      {
         ++ptr[coordinates[i].row + 1];
         cols[i] = coordinates[i].col;
         values[i] = 0;
      }
      for (GlobalIndex row = 0; row < num_rows; ++row) ptr[row + 1] += ptr[row];
      return matrix;
   }
   else if constexpr (Format == MatrixAssemblyType::CSC)
   {
      auto matrix = MakeCSCMatrix<Real, GlobalIndex, Backend>(
         num_rows, num_cols, nnz, std::move(backend));
      auto* ptr = WriteHost(matrix.col_ptr);
      auto* rows = WriteHost(matrix.row_ind);
      auto* values = WriteHost(matrix.values);
      std::fill_n(ptr, col_count, GlobalIndex{0});
      for (GlobalIndex i = 0; i < nnz; ++i)
      {
         ++ptr[coordinates[i].col + 1];
         rows[i] = coordinates[i].row;
         values[i] = 0;
      }
      for (GlobalIndex col = 0; col < num_cols; ++col) ptr[col + 1] += ptr[col];
      return matrix;
   }
#ifdef GENDIL_USE_HYPRE
   else if constexpr (Format == MatrixAssemblyType::HypreCSR)
   {
      const auto rows = PreparedNarrow<HYPRE_Int>(num_rows);
      const auto cols = PreparedNarrow<HYPRE_Int>(num_cols);
      const auto count = PreparedNarrow<HYPRE_Int>(nnz);
      (void)PreparedNarrow<HYPRE_Int>(row_count);
      auto csr = MakeCSRMatrix<HYPRE_Complex, HYPRE_Int, HostCSRBackend<>>(
         rows, cols, count);
      auto* ptr = WriteHost(csr.row_ptr);
      auto* columns = WriteHost(csr.col_ind);
      auto* values = WriteHost(csr.values);
      std::fill_n(ptr, row_count, HYPRE_Int{0});
      for (GlobalIndex i = 0; i < nnz; ++i)
      {
         ++ptr[coordinates[i].row + 1];
         columns[i] = PreparedNarrow<HYPRE_Int>(coordinates[i].col);
         values[i] = HYPRE_Complex{0};
      }
      for (GlobalIndex row = 0; row < num_rows; ++row) ptr[row + 1] += ptr[row];
      HypreCSRMetadata metadata;
      metadata.global_num_rows = rows;
      metadata.global_num_cols = cols;
      metadata.row_starts[1] = rows;
      metadata.col_starts[1] = cols;
      metadata.is_square = rows == cols;
      metadata.diagonal_rows = std::min(rows, cols);
      for (HYPRE_Int row = 0; row < metadata.diagonal_rows; ++row)
      {
         if (ptr[row] < ptr[row + 1] && columns[ptr[row]] == row)
            ++metadata.explicit_diagonal_count;
         else
         {
            ++metadata.missing_diagonal_count;
            if (metadata.first_missing_diagonal < 0) metadata.first_missing_diagonal = row;
         }
      }
      metadata.has_explicit_diagonal = metadata.missing_diagonal_count == 0;
      return HypreCSRMatrix<Backend>{std::move(csr), metadata, std::move(backend)};
   }
#endif
}

/**
 * @brief Own one output matrix and the metadata needed for repeated value updates.
 *
 * PrepareSparseMatrixAssembly builds this move-only owner. Each update runs Reset(),
 * emits original weighted contributions through execution, then calls Finish().
 * Coordinates, selection, insertion values, and source identities stay fixed;
 * numerical contributions may change. Reuse does not sort or reallocate the
 * matrix, so backend caches tied to unchanged allocations remain usable.
 *
 * RawCOO and direct CSR write matrix values immediately. Other routes write
 * raw_values and Finish reduces them into the matrix. The execution handles
 * borrow allocations owned here. Moving the owner preserves their addresses;
 * replacing or destroying its buffers invalidates borrowers. Do not reuse a
 * moved-from owner or capture the owning object itself in a numerical kernel.
 *
 * KernelPolicy selects the memory space. Reset/Finish may launch asynchronous
 * device work; the enclosing driver must order the phases and complete work
 * before reading results, destroying storage, or assigning over an owner.
 * Do not overlap separate update cycles or apply the matrix during an update.
 */
template<MatrixAssemblyType Format, class KernelPolicy, class Backend>
struct PreparedSparseMatrixAssembly
{
   static constexpr bool on_device = is_device_configuration_v<KernelPolicy>;
   using matrix_type = typename PreparedMatrixType<Format, Backend>::type;

   /// Fixed coordinates and reusable final numerical storage.
   matrix_type matrix;
   /// Borrowed map/writer captured by the numerical traversal.
   PreparedOutputExecution execution;
   /// True only for accumulation into final CSR values.
   bool direct = false;
   /// Original-source offsets for stored maps; unused by identity/analytical maps.
   SyncHostDeviceArray<GlobalIndex> source_offsets;
   /// Analytical DG map storage, indexed by source block and then by run.
   SyncHostDeviceArray<GlobalIndex> block_run_ptr;
   SyncHostDeviceArray<DGColumnRun> column_runs;
   /// For final slot i, group_entries[group_ptr[i]:group_ptr[i+1]] indexes raw_values.
   SyncHostDeviceArray<GlobalIndex> group_ptr;
   SyncHostDeviceArray<GlobalIndex> group_entries;
   /// Retained stream values for non-RawCOO, non-direct routes only.
   SyncHostDeviceArray<Real> raw_values;
   /// Reset template: zero source values plus fixed insertions, in writer order.
   SyncHostDeviceArray<Real> initial_values;

   PreparedSparseMatrixAssembly() = default;
   PreparedSparseMatrixAssembly(const PreparedSparseMatrixAssembly&) = delete;
   PreparedSparseMatrixAssembly& operator=(const PreparedSparseMatrixAssembly&) = delete;
   PreparedSparseMatrixAssembly(PreparedSparseMatrixAssembly&&) = default;
   PreparedSparseMatrixAssembly& operator=(PreparedSparseMatrixAssembly&&) = default;

   /**
    * Restore every writer slot from initial_values and mark the selected array
    * copy writable. This starts an overwrite update, including restoring fixed
    * insertions exactly once. For a non-direct canonical output, matrix values
    * retain their previous contents until Finish overwrites them.
    */
   void Reset()
   {
      if constexpr (Format == MatrixAssemblyType::RawCOO)
         execution.writer.values = WritePreparedArray<on_device>(matrix.values);
      else if constexpr (Format == MatrixAssemblyType::CSR)
      {
         if (direct) execution.writer.values = WritePreparedArray<on_device>(matrix.values);
         else execution.writer.values = WritePreparedArray<on_device>(raw_values);
      }
      else execution.writer.values = WritePreparedArray<on_device>(raw_values);
      const auto output = execution.writer.values;
      const auto input = ReadPreparedArray<on_device>(initial_values);
      const auto count = static_cast<GlobalIndex>(GetSize(initial_values));
      KernelLoop<on_device>(count,
         [=] GENDIL_HOST_DEVICE (GlobalIndex i) { output[i] = input[i]; });
   }

   /**
    * Overwrite canonical values by summing each cached group of stream entries.
    * RawCOO and direct CSR require no reduction here. Each reduction destination
    * has one writer; emission must be complete/ordered before it reads raw_values.
    * This method neither resets contributions nor waits for device completion.
    */
   void Finish()
   {
      if constexpr (Format != MatrixAssemblyType::RawCOO)
      {
         if (direct) return;
         const auto input = ReadPreparedArray<on_device>(raw_values);
         const auto ptr = ReadPreparedArray<on_device>(group_ptr);
         const auto entries = ReadPreparedArray<on_device>(group_entries);
         auto& values = PreparedMatrixValues(matrix);
         using Value = typename std::remove_reference_t<decltype(values)>::value_type;
         const auto output = WritePreparedArray<on_device>(values);
         const auto count = static_cast<GlobalIndex>(GetSize(values));
         KernelLoop<on_device>(count,
            [=] GENDIL_HOST_DEVICE (GlobalIndex i)
            {
               Real sum = 0;
               for (GlobalIndex k = ptr[i]; k < ptr[i + 1]; ++k)
                  sum += input[entries[k]];
               output[i] = static_cast<Value>(sum);
            });
      }
   }
};

/**
 * Reject direct numbering that maps different (part, element, native-entry)
 * identities to the same algebraic DoF. Repeated blocks may reuse an identity.
 * Blocks with no retained sources are skipped; participating blocks must be
 * marked direct_eligible. Source-block structure and restriction eligibility
 * come from the caller; this check does not inspect finite-element restrictions.
 */
inline void ValidatePreparedDGNumbering(
   const AssemblyStructure& structure, const std::vector<GlobalIndex>& destinations)
{
   using Identity = std::tuple<GlobalIndex, GlobalIndex, GlobalIndex>;
   std::map<GlobalIndex, Identity> rows, cols;
   for (const auto& block : structure.blocks)
   {
      const auto count = CheckedMultiply(block.test_count, block.trial_count,
         "Prepared assembly block size overflow.");
      GENDIL_VERIFY(block.begin <= structure.source_count &&
         count <= structure.source_count - block.begin,
         "Prepared DG source block is outside the source contribution extent.");
      bool used = false;
      for (GlobalIndex i = 0; i < count; ++i)
         used = used || destinations[block.begin + i] != InactiveAssemblyEntry;
      if (!used) continue;
      GENDIL_VERIFY(block.direct_eligible,
         "Direct CSR requires contiguous scalar or vector DG restrictions.");
      for (GlobalIndex test = 0; test < block.test_count; ++test)
      {
         const auto row = structure.rows[block.begin + test];
         const Identity identity{block.test_part, block.row_element, test};
         const auto [it, inserted] = rows.emplace(row, identity);
         GENDIL_VERIFY(inserted || it->second == identity,
            "Direct CSR test component intervals overlap or alias native entries.");
      }
      for (GlobalIndex trial = 0; trial < block.trial_count; ++trial)
      {
         const auto col = structure.cols[block.begin + trial * block.test_count];
         const Identity identity{block.trial_part, block.col_element, trial};
         const auto [it, inserted] = cols.emplace(col, identity);
         GENDIL_VERIFY(inserted || it->second == identity,
            "Direct CSR trial component intervals overlap or alias native entries.");
      }
   }
}

/**
 * Derive column runs using destinations in the final, insertion-inclusive CSR
 * pattern. A block must be wholly retained or wholly removed. In retained
 * blocks each native trial entry needs the same column rank in every test row.
 * Consecutive ranks coalesce into runs; removed blocks get empty run ranges.
 *
 * Return false on partial-block selection or row-dependent ranks, requesting
 * stored source addresses for the leaf. The caller discards any partial run
 * arrays on failure. An entirely removed source pattern is valid and returns
 * true, including when the matrix contains only synthetic insertions.
 */
inline bool MakePreparedDGColumnRuns(
   const AssemblyStructure& structure,
   const std::vector<GlobalIndex>& destinations,
   const GlobalIndex* row_ptr,
   std::vector<GlobalIndex>& run_ptr,
   std::vector<DGColumnRun>& runs)
{
   run_ptr.assign(structure.blocks.size() + 1, 0);
   for (size_t block_index = 0; block_index < structure.blocks.size(); ++block_index)
   {
      const auto& block = structure.blocks[block_index];
      const auto count = CheckedMultiply(block.test_count, block.trial_count,
         "Prepared assembly block size overflow.");
      GlobalIndex active = 0;
      for (GlobalIndex k = 0; k < count; ++k)
         active += destinations[block.begin + k] != InactiveAssemblyEntry;
      if (active == 0)
      {
         run_ptr[block_index + 1] = runs.size();
         continue;
      }
      if (active != count) return false;
      std::vector<GlobalIndex> ranks(block.trial_count);
      for (GlobalIndex trial = 0; trial < block.trial_count; ++trial)
      {
         const auto first = block.begin + trial * block.test_count;
         const auto rank = destinations[first] - row_ptr[structure.rows[first]];
         ranks[trial] = rank;
         for (GlobalIndex test = 0; test < block.test_count; ++test)
         {
            const auto source = first + test;
            if (destinations[source] != row_ptr[structure.rows[source]] + rank) return false;
         }
      }
      for (GlobalIndex begin = 0; begin < block.trial_count;)
      {
         GlobalIndex end = begin + 1;
         while (end < block.trial_count && ranks[end] == ranks[begin] + end - begin) ++end;
         runs.push_back({begin, end, ranks[begin]});
         begin = end;
      }
      run_ptr[block_index + 1] = runs.size();
   }
   return true;
}

/**
 * @brief Build fixed matrix storage and addressing from a completed output stream.
 *
 * structure describes all original source slots, including excluded ones.
 * stream lists retained originals and fixed synthetic insertions in output
 * order. Each original source may occur at most once and must keep its source
 * coordinate; repeated numerical additions to that source happen later through
 * execution.Add. Synthetic entries use InactiveAssemblyEntry as their source
 * and may share coordinates with originals or other insertions. All retained
 * coordinates must lie within the structure's algebraic extents.
 *
 * RawCOO allocates one slot per stream entry and preserves duplicates. Other
 * formats allocate one slot per distinct coordinate. With direct_requested,
 * only CSR is accepted: preparation tries analytical DG runs, then falls back
 * to stored final addresses if the selected pattern is irregular. Both direct
 * maps avoid raw_values and reduction buffers, while still storing reset values
 * and any required addressing metadata. Restriction/strategy admission belongs
 * to the caller; direct source metadata and native numbering are checked here.
 *
 * Without direct accumulation, retained source values use identity or compact
 * stream offsets. Canonical outputs cache a stable duplicate-reduction schedule
 * for Finish. Insertions seed the reset template, even for empty source streams.
 * Changing selection, coordinates, or inserted values requires preparation again.
 *
 * atomic_updates enables atomics only for direct destinations. The caller must
 * request them when concurrent contributions can share a destination; ordinary
 * accumulation requires exclusive writes or ordered phases. Non-direct source
 * slots also require exclusive ownership among concurrent emitters.
 *
 * The return value owns all retained storage and does not borrow structure or
 * stream. Its execution handles are ready for KernelPolicy's memory space and
 * Reset has initiated initialization of its writer buffer. Finish is still
 * needed for canonical stream outputs. No device-completion guarantee is
 * provided by this function.
 */
template<MatrixAssemblyType Format, class KernelPolicy, class Backend>
PreparedSparseMatrixAssembly<Format, KernelPolicy, Backend> PrepareSparseMatrixAssembly(
   const AssemblyStructure& structure,
   const std::vector<OutputContribution>& stream,
   Backend backend, bool direct_requested, bool atomic_updates)
{
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   GENDIL_VERIFY(!direct_requested || Format == MatrixAssemblyType::CSR,
      "Direct assembly requires CSR output.");
   GENDIL_VERIFY(structure.rows.size() == structure.source_count &&
      structure.cols.size() == structure.source_count,
      "Prepared assembly source coordinates have inconsistent extents.");
   (void)CheckedMultiply(structure.source_count, static_cast<GlobalIndex>(sizeof(GlobalIndex)),
      "Prepared assembly source-address allocation overflow.");
   const auto stream_count = static_cast<GlobalIndex>(stream.size());
   (void)CheckedMultiply(stream_count, static_cast<GlobalIndex>(sizeof(Real)),
      "Prepared assembly contribution-value allocation overflow.");
   std::vector<GlobalIndex> order(stream_count);
   std::iota(order.begin(), order.end(), GlobalIndex{0});
   for (const auto& entry : stream)
   {
      GENDIL_VERIFY(entry.row < structure.num_rows && entry.col < structure.num_cols,
         "Prepared output coordinate is outside the matrix extent.");
      GENDIL_VERIFY(entry.source == InactiveAssemblyEntry || entry.source < structure.source_count,
         "Prepared output references an invalid source contribution.");
   }
   if constexpr (Format != MatrixAssemblyType::RawCOO)
      std::stable_sort(order.begin(), order.end(), [&](GlobalIndex a, GlobalIndex b)
      { return PreparedCoordinateLess<Format>(stream[a], stream[b]); });

   std::vector<PreparedCoordinate> coordinates;
   std::vector<GlobalIndex> group_ptr{0}, stream_destination(stream_count);
   for (GlobalIndex position = 0; position < stream_count; ++position)
   {
      const auto index = order[position];
      const auto& entry = stream[index];
      bool new_coordinate = coordinates.empty() ||
         coordinates.back().row != entry.row || coordinates.back().col != entry.col;
      if constexpr (Format == MatrixAssemblyType::RawCOO) new_coordinate = true;
      if (new_coordinate)
      {
         if (!coordinates.empty()) group_ptr.push_back(position);
         coordinates.push_back({entry.row, entry.col});
      }
      stream_destination[index] = coordinates.size() - 1;
   }
   if (!coordinates.empty()) group_ptr.push_back(stream_count);

   PreparedSparseMatrixAssembly<Format, KernelPolicy, Backend> leaf;
   leaf.matrix = MakePreparedMatrix<Format>(
      structure.num_rows, structure.num_cols, coordinates, std::move(backend));
   leaf.direct = direct_requested;
   std::vector<GlobalIndex> destinations(structure.source_count, InactiveAssemblyEntry);
   const auto numerical_count = direct_requested
      ? static_cast<GlobalIndex>(coordinates.size()) : stream_count;
   std::vector<Real> initial(numerical_count, Real{0});
   for (GlobalIndex index = 0; index < stream_count; ++index)
   {
      const auto& entry = stream[index];
      const auto destination = direct_requested ? stream_destination[index] : index;
      if (entry.source == InactiveAssemblyEntry) initial[destination] += entry.value;
      else
      {
         GENDIL_VERIFY(destinations[entry.source] == InactiveAssemblyEntry,
            "Prepared output duplicates an original source identity.");
         GENDIL_VERIFY(structure.rows[entry.source] == entry.row &&
            structure.cols[entry.source] == entry.col,
            "Prepared output changes an original source coordinate.");
         destinations[entry.source] = destination;
      }
   }

   bool analytical = false;
   if constexpr (Format == MatrixAssemblyType::CSR)
   {
      if (direct_requested)
      {
         ValidatePreparedDGNumbering(structure, destinations);
         std::vector<GlobalIndex> runs_ptr;
         std::vector<DGColumnRun> runs;
         analytical = MakePreparedDGColumnRuns(structure, destinations,
            ReadHost(leaf.matrix.row_ptr), runs_ptr, runs);
         if (analytical)
         {
            leaf.block_run_ptr = MakePreparedArray(runs_ptr);
            leaf.column_runs = MakePreparedArray(runs);
            leaf.execution.map.kind = PreparedEntryMapKind::DGCSR;
            leaf.execution.map.dg = {ReadPreparedArray<device>(leaf.matrix.row_ptr),
               ReadPreparedArray<device>(leaf.block_run_ptr),
               ReadPreparedArray<device>(leaf.column_runs)};
         }
      }
   }
   if (!analytical)
   {
      bool identity = !direct_requested;
      for (GlobalIndex source = 0; source < structure.source_count; ++source)
         identity = identity && destinations[source] == source;
      if (identity) leaf.execution.map.kind = PreparedEntryMapKind::RawCOO;
      else
      {
         leaf.source_offsets = MakePreparedArray(destinations);
         leaf.execution.map.kind = direct_requested
            ? PreparedEntryMapKind::PreparedCSR : PreparedEntryMapKind::FilteredRawCOO;
         leaf.execution.map.source_offsets = ReadPreparedArray<device>(leaf.source_offsets);
      }
   }
   leaf.execution.writer.atomic_updates = direct_requested && atomic_updates;
   leaf.initial_values = MakePreparedArray(initial);
   if constexpr (Format != MatrixAssemblyType::RawCOO)
   {
      if (!direct_requested)
      {
         leaf.raw_values = MakeSyncHostDeviceArray<Real>(stream_count);
         leaf.group_ptr = MakePreparedArray(group_ptr);
         leaf.group_entries = MakePreparedArray(order);
         (void)ReadPreparedArray<device>(leaf.group_ptr);
         (void)ReadPreparedArray<device>(leaf.group_entries);
      }
   }
   leaf.Reset();
   return leaf;
}

} // namespace gendil::details
