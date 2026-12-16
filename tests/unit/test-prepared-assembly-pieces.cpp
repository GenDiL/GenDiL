// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file
 * @brief Check that heterogeneous mesh pieces represent the expected additive matrix.
 *
 * This executable takes no arguments. It builds a Cartesian cell, an unstructured
 * cell, their attached boundaries, and a connecting interface, then requests CSR,
 * CSC, and COO pieces through @ref gendil::PiecewiseOutput. Independently integrated
 * constants supply the expected entries of each piece and their sum. It returns
 * zero when all checks pass and reports failed comparisons on standard error.
 *
 * Checks cover all four interface quadrants, replacement and additive application,
 * policy composition, insertions once per output, empty streams, repeated updates
 * with stable allocations, and ownership transfer through @ref gendil::ReleaseOutputs.
 * This fixture uses @ref gendil::SerialKernelConfiguration and host apply backends.
 */

#include <gendil/gendil.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

// External linkage avoids costly OpenMP liveness analysis of internal fixtures.
namespace prepared_assembly_pieces_test {

using namespace gendil;
using Policy = SerialKernelConfiguration;
using Dense = std::array<Real, 4>;

bool Check(bool value, const char* message)
{
   if (!value) std::cerr << message << '\n';
   return value;
}

bool Near(Real actual, Real expected)
{
   // P0 integrates constants exactly. Only a short sum of cell, endpoint,
   // interface and insertion values is accumulated; no ill-conditioning is
   // involved. The absolute floor checks expected zeros without division.
   return std::isfinite(actual) && std::isfinite(expected) &&
      std::abs(actual - expected) <= Real{128} * std::numeric_limits<Real>::epsilon() *
         std::max(Real{1}, std::abs(expected));
}

/**
 * @brief Compare every entry and the additive action with a two-by-two dense oracle.
 * @param[in] matrix Sized operator to apply; its stored values remain unchanged.
 * @param[in] expected Row-major entries obtained independently of assembly.
 * @param[in] message Label printed when a comparison fails.
 * @return Whether dimensions, replacement action, and additive action agree.
 */
template<class Matrix>
bool CheckMatrix(const Matrix& matrix, const Dense& expected, const char* message)
{
   if (!Check(GetInputSize(matrix) == 2 && GetOutputSize(matrix) == 2,
         "A piece lost the common algebraic dimensions.")) return false;
   Vector x(2), y(2);
   bool ok = true;
   // Impulses independently check every entry and replacement semantics.
   for (GlobalIndex col = 0; col < 2; ++col)
   {
      auto* input = x.WriteHostData();
      input[0] = col == 0 ? 1 : 0;
      input[1] = col == 1 ? 1 : 0;
      y = 37;
      Apply(matrix, x, y);
      const auto* actual = y.ReadHostData();
      for (GlobalIndex row = 0; row < 2; ++row)
      {
         if (!Near(actual[row], expected[2 * row + col]))
         {
            std::cerr << message << " (" << row << ',' << col << "): "
                      << actual[row] << " != " << expected[2 * row + col] << '\n';
            ok = false;
         }
      }
   }
   // A nonzero output and nonsymmetric input distinguish add from replace.
   auto* input = x.WriteHostData();
   input[0] = 2;
   input[1] = -3;
   auto* initial = y.WriteHostData();
   initial[0] = -19;
   initial[1] = 23;
   ApplyAdd(matrix, x, y);
   const auto* actual = y.ReadHostData();
   ok = Check(Near(actual[0], -19 + 2 * expected[0] - 3 * expected[1]) &&
      Near(actual[1], 23 + 2 * expected[2] - 3 * expected[3]), message) && ok;
   return ok;
}

struct UnstructuredRightCell
{
   std::array<Real, 2> nodes{2, 5};
   std::array<int, 2> indices{0, 1};
   UnstructuredConformingConnectivity<HyperCube<1>> connectivity{1};

   UnstructuredRightCell()
   {
      for (Integer face = 0; face < 2; ++face)
         connectivity[0].faces[face] =
            {0, {}, MakeReferencePermutation<1>(), {}, {}, true};
   }

   auto Mesh() const
   {
      HostDevicePointer<const int> map{};
      map.host_pointer = indices.data();
      return LineMesh<1>{MakeFIFOView(nodes.data(), GlobalIndex{2}),
         MakeFIFOView(map, GlobalIndex{2}, GlobalIndex{1}), connectivity, 1};
   }
};

struct VolumeCoefficient
{
   Real scale;
   GENDIL_HOST_DEVICE Real operator()(const std::array<Real, 1>& x) const
   { return scale * (x[0] < 2 ? Real{2} : Real{3}); }
};
struct BoundaryCoefficient
{
   Real scale;
   GENDIL_HOST_DEVICE Real operator()(const std::array<Real, 1>& x) const
   { return scale * (Real{7} + Real{4} * x[0] / Real{5}); }
};

auto MakeForm(Real scale)
{
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto volume = MakeCoefficient<"volume", PhysicalCoordinates>(
      VolumeCoefficient{scale});
   const auto boundary = MakeCoefficient<"boundary", PhysicalCoordinates>(
      BoundaryCoefficient{scale});
   return integrate(Cells<"mesh">{}, volume * u * v) +
      integrate(BoundaryFacets<"mesh">{}, boundary * u * v) +
      integrate(InteriorFacets<"mesh">{},
         (Real{5} * scale) * minus(u) * minus(v) -
         (Real{7} * scale) * plus(u) * minus(v) +
         (Real{11} * scale) * minus(u) * plus(v) +
         (Real{13} * scale) * plus(u) * plus(v));
}

struct InsertEntry
{
   static constexpr auto stage = FilterStage::Global;
   GlobalIndex row, col;
   Real value;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex, GlobalIndex) const { return true; }
   GENDIL_HOST_DEVICE GlobalIndex InsertedEntryCount() const { return 1; }
   GENDIL_HOST_DEVICE auto InsertedEntry(GlobalIndex) const
   {
      struct Entry { GlobalIndex row, col; Real value; };
      return Entry{row, col, value};
   }
};

struct KeepNothing
{
   static constexpr auto stage = FilterStage::Local;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex, GlobalIndex) const { return false; }
};

template<class Construction, class Strategy = AutoAssembly>
auto Pieces(Construction construction, Strategy strategy = {})
{
   return PiecewiseOutput(
      std::tuple{Target<MatrixAssemblyType::CSR>(strategy, HostCSRBackend<>{}),
         Target<MatrixAssemblyType::CSC>(ViaRawCOO{}, HostCSCBackend<>{})},
      std::tuple{Target<MatrixAssemblyType::COO>(ViaRawCOO{}, HostCOOBackend<>{})},
      std::move(construction));
}

/**
 * @brief Check the one-per-output insertion matrix and its canonical coordinates.
 * @param[in] matrix Piecewise result whose @c insertions member is inspected.
 * @param[in] count Expected number of unique inserted coordinates.
 * @param[in] expected Row-major dense values after filtering and duplicate reduction.
 * @param[in] message Label for failed comparisons.
 * @return Whether insertion count, values, application, and ordering agree.
 */
template<class Matrix>
bool CheckInsertions(const Matrix& matrix, GlobalIndex count,
   const Dense& expected, const char* message)
{
   bool ok = Check(matrix.insertions.nnz == count, message);
   ok = CheckMatrix(matrix.insertions, expected, message) && ok;
   const auto data = GetHostReadView(matrix.insertions);
   for (GlobalIndex k = 1; k < matrix.insertions.nnz; ++k)
      ok = Check(data.rows[k - 1] < data.rows[k] ||
         (data.rows[k - 1] == data.rows[k] && data.cols[k - 1] < data.cols[k]),
         "Global insertion piece is not sorted and unique.") && ok;
   return ok;
}

template<FormExpr Form, DomainExpr Domain>
auto ZeroWithContract(const Form&, const Domain& domain)
{
   using Signature = form_signature_t<Form>;
   using Original = typename form_symbols_t<Form>::plain_declarations;
   using Declarations = weak_form_traits::symbol_summary<Original::supported,
      typename Original::active, typename Original::tests, typename Original::bound,
      typename Signature::callable_input_relations>;
   using Zero = ZeroExpr<Original, typename Signature::logical_output_sides>;
   auto term = integrate(domain, Zero{});
   return SumFormExpr<std::tuple<decltype(term)>, Declarations>{std::tuple{term}};
}

bool TestHeterogeneousPieces()
{
   const Cartesian1DMesh left(2, 1);
   UnstructuredRightCell right_data;
   const auto right = right_data.Mesh();
   const CartesianBoundaryFaceConnectivity<1, 0> left_end({1});
   const CartesianBoundaryFaceConnectivity<1, 1> right_end({1});
   const CartesianIntermeshFaceConnectivity<1, 1> interface({1}, {1});
   const auto partition = MakePartition(MakeCellPart(left), MakeCellPart(right),
      MakeBoundaryFacePart<0>(left_end), MakeBoundaryFacePart<1>(right_end),
      MakeInteriorFacePart<0, 1>(interface));
   const auto p0 = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   const auto space = MakeMixedFiniteElementSpace(partition, std::tuple{p0, p0},
      DGDirectSumNumbering{});
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(partition));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   const auto form = MakeForm(1);
   const std::array<GlobalIndex, 2> constrained_indices{1, 1};
   const auto essential = MakeEssentialDofs(2, constrained_indices);
   const auto composition = Compose(InsertEntry{1, 1, 4},
      DirichletElimination{essential}, InsertEntry{0, 0, 3}, InsertEntry{0, 0, 5});
   auto prepared = PrepareAssembly<Policy>(form, context, rule, Outputs(
      Pieces(Compose(), DirectDG{}),
      Output<MatrixAssemblyType::CSR>(Compose(), ViaRawCOO{}, HostCSRBackend<>{}),
      Pieces(DiagonalSelection{}),
      Output<MatrixAssemblyType::CSC>(DiagonalSelection{}, ViaRawCOO{}, HostCSCBackend<>{}),
      Pieces(DirichletElimination{essential}),
      Pieces(composition),
      Pieces(Compose(KeepNothing{}, DirichletElimination{essential}))));
   AssembleInto(prepared, form, context, rule);
   const auto outputs = GetOutputs(prepared);
   const auto& [full, flat_full, diagonal, flat_diagonal, constrained, composed, empty] = outputs;
   static_assert(VectorMap<std::remove_cvref_t<decltype(full)>, Vector, Vector>);

   // Independently integrated constants: cell volumes are 2*2=4 and 3*3=9.
   // Attached endpoint terms are 7 and 11. They stay in the respective cells.
   // Four distinct interface quadrants are [[5,-7],[11,13]], row=test.
   // No production assembly, quadrature, restriction or orientation helper
   // supplies these expectations.
   const Dense cell0{11, 0, 0, 0}, cell1{0, 0, 0, 20};
   const Dense coupling{5, -7, 11, 13};
   const Dense expected{16, -7, 11, 33};
   const Dense expected_diagonal{16, 0, 0, 33};
   const Dense expected_constrained{16, 0, 0, 1};
   const Dense expected_composed{24, 0, 0, 1};
   const Dense identity{0, 0, 0, 1};
   const Dense zero{};
   bool ok = CheckMatrix(full, expected, "Heterogeneous full output");
   ok = CheckMatrix(flat_full, expected, "Fused flat CSR output") && ok;
   ok = CheckMatrix(std::get<0>(full.pieces), cell0, "Cartesian cell piece") && ok;
   ok = CheckMatrix(std::get<1>(full.pieces), cell1, "Unstructured cell piece") && ok;
   ok = CheckMatrix(std::get<2>(full.pieces), coupling, "All four interface quadrants") && ok;
   ok = CheckInsertions(full, 0, zero, "Unconstrained insertion piece") && ok;
   ok = CheckMatrix(diagonal, expected_diagonal, "Piecewise diagonal") && ok;
   ok = CheckMatrix(flat_diagonal, expected_diagonal, "Fused flat diagonal CSC") && ok;
   ok = CheckMatrix(constrained, expected_constrained, "Piecewise Dirichlet") && ok;
   ok = CheckInsertions(constrained, 1, identity, "Exactly one global Dirichlet insertion") && ok;
   ok = CheckMatrix(composed, expected_composed, "Sequential global composition") && ok;
   ok = CheckInsertions(composed, 2, Dense{8, 0, 0, 1},
      "Filtered earlier insertion and canonical duplicate later insertions") && ok;
   ok = CheckMatrix(empty, identity, "Insertion after all source entries are rejected") && ok;
   ok = CheckInsertions(empty, 1, identity, "All-filtered insertion count") && ok;
   std::apply([&](const auto&... piece)
      { ((ok = Check(piece.nnz == 0, "Rejected piece allocated selected coordinates.") && ok), ...); },
      empty.pieces);

   const Real* cell_values = ReadHost(std::get<0>(full.pieces).values);
   const GlobalIndex* cell_rows = ReadHost(std::get<0>(full.pieces).row_ptr);
   const Real* facet_values = ReadHost(std::get<2>(full.pieces).values);
   const auto changed_form = MakeForm(-2);
   AssembleInto(prepared, changed_form, context, rule);
   ok = Check(ReadHost(std::get<0>(full.pieces).values) == cell_values &&
      ReadHost(std::get<0>(full.pieces).row_ptr) == cell_rows &&
      ReadHost(std::get<2>(full.pieces).values) == facet_values,
      "Reassembly replaced stable value or sparsity allocations.") && ok;
   ok = CheckMatrix(full, Dense{-32, 14, -22, -66}, "Reassembled heterogeneous output") && ok;
   ok = CheckMatrix(flat_full, Dense{-32, 14, -22, -66}, "Reassembled fused full CSR") && ok;
   ok = CheckMatrix(diagonal, Dense{-32, 0, 0, -66}, "Reassembled diagonal") && ok;
   ok = CheckMatrix(constrained, Dense{-32, 0, 0, 1}, "Reassembled unit Dirichlet diagonal") && ok;
   ok = CheckMatrix(composed, Dense{-24, 0, 0, 1}, "Reassembled unscaled insertions") && ok;
   auto released = ReleaseOutputs(std::move(prepared));
   ok = CheckMatrix(std::get<0>(released), Dense{-32, 14, -22, -66},
      "Released heterogeneous output ownership") && ok;

   // Unlike KeepNothing above, this has no original contribution stream.
   const auto zero_form = ZeroWithContract(form, Cells<"mesh">{});
   auto [zero_output] = AssembleSparseMatrices<Policy>(zero_form, context, rule,
      Outputs(Pieces(DirichletElimination{essential})));
   ok = CheckMatrix(zero_output, identity, "Insertion with an empty source stream") && ok;
   ok = CheckInsertions(zero_output, 1, identity, "Empty-source insertion count") && ok;
   return ok;
}

} // namespace prepared_assembly_pieces_test

int main()
{
   return prepared_assembly_pieces_test::TestHeterogeneousPieces() ? 0 : 1;
}
