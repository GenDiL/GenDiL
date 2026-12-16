// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/preparedsparsematrixassembly.hpp"
#include "gendil/Algebra/Vector/access.hpp"
#ifdef GENDIL_USE_HYPRE
#include "gendil/Interfaces/Hypre/hypresession.hpp"
#endif

#include <array>
#include <iostream>
#include <set>
#include <type_traits>
#include <vector>

using namespace gendil;

namespace {

using details::AssemblyStructure;
using details::PreparedEntryMapKind;
using details::OutputContribution;

static_assert(std::is_copy_constructible_v<details::PreparedOutputExecution>);
static_assert(std::is_trivially_destructible_v<details::PreparedOutputExecution>);
static_assert(!std::is_copy_constructible_v<details::PreparedSparseMatrixAssembly<
   MatrixAssemblyType::CSR, SerialKernelConfiguration, HostCSRBackend<>>>);

bool Check(bool condition, const char* message)
{
   if (!condition) std::cerr << message << '\n';
   return condition;
}

// Two scalar q2 test cells start at row 1. Trial cells have q2/q1 components
// starting at columns 5/0: native component order differs from algebraic order.
// Repeated neighbors and a repeated self block must share canonical entries.
AssemblyStructure MakeFixture()
{
   AssemblyStructure structure;
   structure.num_rows = 6;
   structure.num_cols = 9;
   constexpr GlobalIndex neighbors[][2] = {{0,0}, {0,1}, {1,0}, {1,1}, {0,1}, {0,0}};
   for (const auto& pair : neighbors)
   {
      const auto row_cell = pair[0], col_cell = pair[1];
      structure.blocks.push_back({structure.source_count, 2, 3,
         row_cell, col_cell, 0, 0, 0, true});
      for (GlobalIndex trial = 0; trial < 3; ++trial)
         for (GlobalIndex test = 0; test < 2; ++test)
         {
            structure.rows.push_back(1 + 2 * row_cell + test);
            structure.cols.push_back(trial < 2 ? 5 + 2 * col_cell + trial : col_cell);
            ++structure.source_count;
         }
   }
   return structure;
}

GENDIL_HOST_DEVICE Real ContributionValue(GlobalIndex source, int round)
{
   const Real sign = source % 2 == 0 ? Real{1} : Real{-1};
   return sign * static_cast<Real>((source + 1) * (round + 1));
}

std::vector<OutputContribution> MakeStream(
   const AssemblyStructure& structure, bool select, bool insert)
{
   std::vector<OutputContribution> stream;
   for (GlobalIndex source = 0; source < structure.source_count; ++source)
      if (!select || (structure.rows[source] + structure.cols[source]) % 3 != 0)
         stream.push_back({structure.rows[source], structure.cols[source], source, 0});
   if (insert)
   {
      // This shifts column ranks in one test row only, invalidating analytical
      // block ranks. Duplicate insertions also check canonical reduction.
      stream.push_back({1, 3, InactiveAssemblyEntry, 89});
      stream.push_back({1, 3, InactiveAssemblyEntry, -3});
      stream.push_back({5, 8, InactiveAssemblyEntry, 23});
   }
   return stream;
}

std::vector<Real> DenseReference(
   const AssemblyStructure& structure,
   const std::vector<OutputContribution>& stream, int round)
{
   std::vector<Real> dense(structure.num_rows * structure.num_cols, 0);
   for (const auto& entry : stream)
      dense[entry.row * structure.num_cols + entry.col] +=
         entry.source == InactiveAssemblyEntry ? entry.value :
         ContributionValue(entry.source, round);
   return dense;
}

template<class Matrix>
std::vector<Real> DenseActual(const Matrix& matrix)
{
   if constexpr (requires { matrix.csr; }) return DenseActual(matrix.csr);
   else
   {
      std::vector<Real> dense(matrix.num_rows * matrix.num_cols, 0);
      const auto* values = ReadHost(matrix.values);
      if constexpr (requires { matrix.row_ptr; })
      {
         const auto* ptr = ReadHost(matrix.row_ptr);
         const auto* cols = ReadHost(matrix.col_ind);
         for (GlobalIndex row = 0; row < matrix.num_rows; ++row)
            for (GlobalIndex k = ptr[row]; k < static_cast<GlobalIndex>(ptr[row + 1]); ++k)
               dense[row * matrix.num_cols + cols[k]] += static_cast<Real>(values[k]);
      }
      else if constexpr (requires { matrix.col_ptr; })
      {
         const auto* ptr = ReadHost(matrix.col_ptr);
         const auto* rows = ReadHost(matrix.row_ind);
         for (GlobalIndex col = 0; col < matrix.num_cols; ++col)
            for (GlobalIndex k = ptr[col]; k < ptr[col + 1]; ++k)
               dense[rows[k] * matrix.num_cols + col] += values[k];
      }
      else
      {
         const auto* rows = ReadHost(matrix.rows);
         const auto* cols = ReadHost(matrix.cols);
         for (GlobalIndex k = 0; k < GetSize(matrix.values); ++k)
            dense[rows[k] * matrix.num_cols + cols[k]] += values[k];
      }
      return dense;
   }
}

template<class Matrix>
std::vector<std::pair<GlobalIndex, GlobalIndex>> StoredCoordinates(const Matrix& matrix)
{
   if constexpr (requires { matrix.csr; }) return StoredCoordinates(matrix.csr);
   else
   {
      std::vector<std::pair<GlobalIndex, GlobalIndex>> coordinates;
      if constexpr (requires { matrix.row_ptr; })
      {
         const auto* ptr = ReadHost(matrix.row_ptr);
         const auto* cols = ReadHost(matrix.col_ind);
         for (GlobalIndex row = 0; row < matrix.num_rows; ++row)
            for (GlobalIndex k = ptr[row]; k < static_cast<GlobalIndex>(ptr[row + 1]); ++k)
               coordinates.emplace_back(row, cols[k]);
      }
      else if constexpr (requires { matrix.col_ptr; })
      {
         const auto* ptr = ReadHost(matrix.col_ptr);
         const auto* rows = ReadHost(matrix.row_ind);
         for (GlobalIndex col = 0; col < matrix.num_cols; ++col)
            for (GlobalIndex k = ptr[col]; k < ptr[col + 1]; ++k)
               coordinates.emplace_back(rows[k], col);
      }
      else
      {
         const auto* rows = ReadHost(matrix.rows);
         const auto* cols = ReadHost(matrix.cols);
         for (GlobalIndex k = 0; k < GetSize(matrix.values); ++k)
            coordinates.emplace_back(rows[k], cols[k]);
      }
      return coordinates;
   }
}

template<class Matrix>
bool CheckApplication(const Matrix& matrix, const AssemblyStructure& structure,
   const std::vector<Real>& reference)
{
   Vector x(structure.num_cols), y(structure.num_rows);
   auto input = WriteHostVector(x);
   auto output = WriteHostVector(y);
   for (GlobalIndex col = 0; col < structure.num_cols; ++col)
      input[col] = static_cast<Real>(2 * col) - 3;
   for (GlobalIndex row = 0; row < structure.num_rows; ++row) output[row] = 999;
   matrix(x, y);
   const auto actual = ReadHostVector(y);
   bool ok = true;
   for (GlobalIndex row = 0; row < structure.num_rows; ++row)
   {
      Real expected = 0;
      for (GlobalIndex col = 0; col < structure.num_cols; ++col)
         expected += reference[row * structure.num_cols + col] * input[col];
      ok = Check(actual[row] == expected,
         "Prepared output application used stale values or failed to overwrite.") && ok;
   }
   return ok;
}

template<bool OnDevice, class Leaf>
void Emit(const AssemblyStructure& structure, Leaf& leaf, int round)
{
   std::vector<AssemblyEntry> entries(structure.source_count);
   for (GlobalIndex b = 0; b < structure.blocks.size(); ++b)
   {
      const auto& block = structure.blocks[b];
      for (GlobalIndex trial = 0; trial < block.trial_count; ++trial)
         for (GlobalIndex test = 0; test < block.test_count; ++test)
         {
            const auto source = block.begin + trial * block.test_count + test;
            entries[source] = {source, b, test, trial, structure.rows[source],
               structure.cols[source], block.row_element, block.col_element};
         }
   }
   auto owner = details::MakePreparedArray(entries);
   const auto source_entries = details::ReadPreparedArray<OnDevice>(owner);
   const auto execution = leaf.execution;
   if (leaf.direct && !execution.writer.atomic_updates)
   {
      // A complete block contains distinct coordinates. Separate block phases
      // model proven row ownership for the ordinary accumulation writer.
      for (const auto& block : structure.blocks)
      {
         const auto begin = block.begin;
         KernelLoop<OnDevice>(block.test_count * block.trial_count,
            [=] GENDIL_HOST_DEVICE (GlobalIndex k)
            {
               const auto source = begin + k;
               execution.Add(source_entries[source], ContributionValue(source, round));
            });
      }
   }
   else
      KernelLoop<OnDevice>(structure.source_count,
         [=] GENDIL_HOST_DEVICE (GlobalIndex source)
         {
            execution.Add(source_entries[source], ContributionValue(source, round));
         });
   // The fixture's borrowed source-entry array must outlive its kernels.
   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
}

template<MatrixAssemblyType Format, class KernelPolicy, class Backend>
bool CheckLeaf(const AssemblyStructure& structure,
   const std::vector<OutputContribution>& stream, Backend backend,
   bool direct, bool atomic, PreparedEntryMapKind expected_kind)
{
   constexpr bool OnDevice = is_device_configuration_v<KernelPolicy>;
   auto leaf = details::PrepareSparseMatrixAssembly<Format, KernelPolicy>(
      structure, stream, backend, direct, atomic);
   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
   bool ok = Check(leaf.execution.map.kind == expected_kind,
      "Prepared output selected an incorrect addressing family.");
   ok = Check(leaf.execution.writer.atomic_updates == (direct && atomic),
      "Atomic accumulation must be limited to shared direct destinations.") && ok;
   auto& values = details::PreparedMatrixValues(leaf.matrix);
   const auto* old_values = ReadHost(values);
#ifdef GENDIL_USE_HYPRE
   const void* old_hypre_shell = nullptr;
   if constexpr (Format == MatrixAssemblyType::HypreCSR)
      old_hypre_shell = leaf.matrix.GetHostHypreParCSR();
#endif
#ifdef GENDIL_USE_DEVICE
   const auto* old_device_values = OnDevice ? ReadDevice(values) : nullptr;
#endif
   std::set<std::pair<GlobalIndex, GlobalIndex>> coordinates;
   for (const auto& entry : stream) coordinates.emplace(entry.row, entry.col);
   const auto expected_count = Format == MatrixAssemblyType::RawCOO
      ? stream.size() : coordinates.size();
   ok = Check(GetSize(values) == expected_count,
      "Selection did not compact storage or canonicalization retained duplicates.") && ok;
   if constexpr (Format != MatrixAssemblyType::RawCOO)
   {
      std::vector<std::pair<GlobalIndex, GlobalIndex>> expected(coordinates.begin(), coordinates.end());
      if constexpr (Format == MatrixAssemblyType::CSC)
         std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b)
         { return std::tie(a.second, a.first) < std::tie(b.second, b.first); });
#ifdef GENDIL_USE_HYPRE
      else if constexpr (Format == MatrixAssemblyType::HypreCSR)
         std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b)
         {
            if (a.first != b.first) return a.first < b.first;
            if ((a.first == a.second) != (b.first == b.second)) return a.first == a.second;
            return a.second < b.second;
         });
#endif
      ok = Check(StoredCoordinates(leaf.matrix) == expected,
         "Prepared canonical structure has an incorrect order or duplicate coordinate.") && ok;
   }

   for (int round = 0; round < 3; ++round)
   {
      leaf.Reset();
      Emit<OnDevice>(structure, leaf, round);
      leaf.Finish();
      if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
      // These small signed integer fixtures have exact sums in all Real types.
      ok = Check(DenseActual(leaf.matrix) == DenseReference(structure, stream, round),
         "Prepared assembly differs from the independent coordinate-sum oracle.") && ok;
      if constexpr (Format != MatrixAssemblyType::RawCOO)
         ok = CheckApplication(leaf.matrix, structure,
            DenseReference(structure, stream, round)) && ok;
#ifdef GENDIL_USE_HYPRE
      if constexpr (Format == MatrixAssemblyType::HypreCSR)
         ok = Check(leaf.matrix.GetHostHypreParCSR() == old_hypre_shell,
            "Reassembly invalidated an unchanged Hypre backend shell.") && ok;
#endif
      ok = Check(ReadHost(values) == old_values,
         "Repeated assembly changed the output value allocation.") && ok;
#ifdef GENDIL_USE_DEVICE
      if constexpr (OnDevice)
         ok = Check(ReadDevice(values) == old_device_values,
            "Repeated assembly changed the device value allocation.") && ok;
#endif
      if constexpr (Format == MatrixAssemblyType::RawCOO)
      {
         const auto* rows = ReadHost(leaf.matrix.rows);
         const auto* cols = ReadHost(leaf.matrix.cols);
         const auto* actual = ReadHost(values);
         for (GlobalIndex k = 0; k < stream.size(); ++k)
            ok = Check(rows[k] == stream[k].row && cols[k] == stream[k].col &&
               actual[k] == (stream[k].source == InactiveAssemblyEntry ? stream[k].value :
                  ContributionValue(stream[k].source, round)),
               "RawCOO changed contribution order, multiplicity, or values.") && ok;
      }
   }
   auto moved = std::move(leaf);
   moved.Reset();
   Emit<OnDevice>(structure, moved, 3);
   moved.Finish();
   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
   ok = Check(DenseActual(moved.matrix) == DenseReference(structure, stream, 3),
      "Moving the prepared owner invalidated its borrowed execution map.") && ok;
   return ok;
}

template<class KernelPolicy>
bool TestPreparedMaps()
{
   const auto structure = MakeFixture();
   const auto all = MakeStream(structure, false, false);
   const auto selected = MakeStream(structure, true, false);
   const auto inserted = MakeStream(structure, false, true);
   bool ok = true;
   using enum MatrixAssemblyType;
   constexpr auto DGCSR = PreparedEntryMapKind::DGCSR;
   constexpr auto PreparedCSR = PreparedEntryMapKind::PreparedCSR;
   constexpr auto FilteredRawCOO = PreparedEntryMapKind::FilteredRawCOO;
   ok = CheckLeaf<CSR, KernelPolicy>(structure, all, HostCSRBackend<>{}, true, false, DGCSR) && ok;
   ok = CheckLeaf<CSR, KernelPolicy>(structure, all, HostCSRBackend<>{}, true, true, DGCSR) && ok;
   ok = CheckLeaf<CSR, KernelPolicy>(structure, selected, HostCSRBackend<>{}, true, true, PreparedCSR) && ok;
   ok = CheckLeaf<CSR, KernelPolicy>(structure, inserted, HostCSRBackend<>{}, true, true, PreparedCSR) && ok;
   ok = CheckLeaf<CSR, KernelPolicy>(structure, selected, HostCSRBackend<>{}, false, true, FilteredRawCOO) && ok;
   ok = CheckLeaf<CSR, KernelPolicy>(structure, all, HostCSRBackend<>{}, false, false,
      PreparedEntryMapKind::RawCOO) && ok;
   ok = CheckLeaf<COO, KernelPolicy>(structure, inserted, HostCOOBackend<>{}, false, false,
      PreparedEntryMapKind::RawCOO) && ok;
   ok = CheckLeaf<CSC, KernelPolicy>(structure, selected, HostCSCBackend<>{}, false, false, FilteredRawCOO) && ok;
   ok = CheckLeaf<MatrixAssemblyType::RawCOO, KernelPolicy>(structure, selected,
      HostCOOBackend<>{}, false, false, FilteredRawCOO) && ok;
   ok = CheckLeaf<MatrixAssemblyType::RawCOO, KernelPolicy>(structure, inserted,
      HostCOOBackend<>{}, false, false, PreparedEntryMapKind::RawCOO) && ok;
   const std::vector<OutputContribution> empty;
   const std::vector<OutputContribution> synthetic{
      {3, 1, InactiveAssemblyEntry, 7}, {3, 1, InactiveAssemblyEntry, -9}};
   ok = CheckLeaf<CSR, KernelPolicy>(structure, empty, HostCSRBackend<>{}, true, true, DGCSR) && ok;
   ok = CheckLeaf<CSR, KernelPolicy>(structure, synthetic, HostCSRBackend<>{}, true, true, DGCSR) && ok;
   ok = CheckLeaf<CSR, KernelPolicy>(structure, synthetic, HostCSRBackend<>{}, false, false, FilteredRawCOO) && ok;
   ok = CheckLeaf<COO, KernelPolicy>(structure, empty, HostCOOBackend<>{}, false, false, FilteredRawCOO) && ok;
   ok = CheckLeaf<MatrixAssemblyType::RawCOO, KernelPolicy>(structure, empty,
      HostCOOBackend<>{}, false, false, FilteredRawCOO) && ok;
#ifdef GENDIL_USE_HYPRE
   ok = CheckLeaf<HypreCSR, KernelPolicy>(structure, inserted, HypreCSRHostBackend{},
      false, false, PreparedEntryMapKind::RawCOO) && ok;
#endif
   return ok;
}

} // namespace

int main(int argc, char** argv)
{
#ifdef GENDIL_USE_HYPRE
   hypre_MPI_Init(&argc, &argv);
#else
   (void)argc;
   (void)argv;
#endif
   bool ok = true;
   {
#ifdef GENDIL_USE_HYPRE
      HypreSession hypre;
#endif
      ok = TestPreparedMaps<SerialKernelConfiguration>() && ok;
#ifdef GENDIL_USE_DEVICE
      using DevicePolicy = DeviceKernelConfiguration<ThreadBlockLayout<>, 0, 1>;
      ok = TestPreparedMaps<DevicePolicy>() && ok;
#endif
   }
#ifdef GENDIL_USE_HYPRE
   hypre_MPI_Finalize();
#endif
   return ok ? 0 : 1;
}
