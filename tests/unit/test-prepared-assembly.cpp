// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
/**
 * @file
 * @brief Check that fused and repeated assembly produce the expected sparse matrices.
 *
 * The executable takes no input files: it constructs small meshes, weak forms,
 * restrictions, and output requests, then checks matrix entries against dense
 * references and counts shared numerical evaluations. It returns zero when all
 * checks pass and reports failed comparisons on standard error. A rectangular
 * partition fixture checks @ref gendil::PiecewiseOutput against the same independent
 * reference as a single CSR output. Device-enabled
 * builds also exercise the fused direct-reuse fixture with a device policy.
 */
#include <gendil/gendil.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <tuple>
#include <vector>

namespace prepared_assembly_test {
using namespace gendil;
using Policy = SerialKernelConfiguration;

bool Check(bool condition, const char* message)
{
   if (!condition) { std::cerr << message << '\n'; }
   return condition;
}

bool Near(Real actual, Real expected)
{
   return std::isfinite(actual) && std::isfinite(expected) &&
      std::abs(actual - expected) <= Real{128} * std::numeric_limits<Real>::epsilon() *
         std::max(Real{1}, std::abs(expected));
}

template<class Matrix, std::size_t N>
bool CheckMatrix(const Matrix& matrix, GlobalIndex rows, GlobalIndex cols,
   const std::array<Real, N>& expected, const char* message)
{
   if (!Check(GetOutputSize(matrix) == rows && GetInputSize(matrix) == cols && N == rows * cols,
         "Constructed matrix dimensions changed.")) { return false; }
   Vector x(cols), y(rows);
   bool ok = true;
   // Basis actions read every matrix entry and also check replacement semantics.
   for (GlobalIndex col = 0; col < cols; ++col)
   {
      auto* values = x.WriteHostData();
      std::fill(values, values + cols, Real{0});
      values[col] = 1;
      y = 17;
      Apply(matrix, x, y);
      const auto* actual = y.ReadHostData();
      for (GlobalIndex row = 0; row < rows; ++row)
      {
         if (!Near(actual[row], expected[row * cols + col]))
         {
            std::cerr << message << ": (" << row << ',' << col << ") is "
                      << actual[row] << ", expected " << expected[row * cols + col] << '\n';
            ok = false;
         }
      }
   }
   return ok;
}

struct CountingCoefficient
{
   HostDevicePointer<Real> state;
   GENDIL_HOST_DEVICE Real operator()(const std::array<Real, 1>&) const
   {
      AtomicAddInPlace(state[0], Real{1});
      return state[1];
   }
};

template<class SelectedPolicy = Policy>
bool TestFusedDirectReuse()
{
   const Cartesian1DMesh mesh(0.5, 2);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   constexpr bool device = is_device_configuration_v<SelectedPolicy>;
   auto state = MakeSyncHostDeviceArray<Real>(GlobalIndex{2});
   auto reset_counter = [&](Real scale)
   {
      auto* host = WriteHost(state);
      host[0] = 0; host[1] = scale;
      if constexpr (device) (void)ReadWriteDevice(state);
   };
   reset_counter(1);
   HostDevicePointer<Real> state_pointer;
   state_pointer.host_pointer = ReadWriteHost(state);
#ifdef GENDIL_USE_DEVICE
   if constexpr (device) state_pointer.device_pointer = ReadWriteDevice(state);
#endif
   const auto coefficient = MakeCoefficient<"count", PhysicalCoordinates>(
      CountingCoefficient{state_pointer});
   const auto form = integrate(Cells<"mesh">{}, coefficient * u * v) +
      integrate(InteriorFacets<"mesh">{}, coefficient * jump(u) * jump(v));
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<3>{});
   auto labels = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{4});
   auto* ids = WriteHost(labels);
   ids[0] = ids[1] = 9; ids[2] = ids[3] = 4;
   auto single = PrepareAssembly<SelectedPolicy>(form, context, rule,
      Outputs(Output<MatrixAssemblyType::CSR>(Compose(), DirectDG{})));
   bool ok = Check(ReadHost(state)[0] == 0, "Preparation evaluated a numerical coefficient.");
   reset_counter(1);
   AssembleInto(single, form, context, rule);
   const auto single_count = ReadHost(state)[0];
   reset_counter(1);
   auto prepared = PrepareAssembly<SelectedPolicy>(form, context, rule, Outputs(
      Output<MatrixAssemblyType::CSR>(Compose(), DirectDG{}),
      Output<MatrixAssemblyType::CSR>(DiagonalSelection{}, DirectDG{}),
      Output<MatrixAssemblyType::CSR>(BlockDiagonalSelection{labels}, DirectDG{})));
   ok = Check(ReadHost(state)[0] == 0, "Fused preparation evaluated a coefficient.") && ok;
   reset_counter(1);
   AssembleInto(prepared, form, context, rule);
   ok = Check(single_count > 0 && ReadHost(state)[0] == single_count,
      "Three outputs repeated finite-element evaluation.") && ok;
   const auto& [full, diagonal, blocks] = GetOutputs(prepared);
   // Two P1 element mass blocks plus [1,-1;-1,1] at interface DoFs 1,2.
   const Real d = Real{1}/6, o = Real{1}/12;
   std::array<Real, 16> expected{d,o,0,0, o,d+1,-1,0, 0,-1,d+1,o, 0,0,o,d};
   std::array<Real, 16> diag{}, block{};
   for (size_t row = 0; row < 4; ++row)
      for (size_t col = 0; col < 4; ++col)
      {
         if (row == col) diag[4*row+col] = expected[4*row+col];
         if (row/2 == col/2) block[4*row+col] = expected[4*row+col];
      }
   ok = CheckMatrix(full, 4, 4, expected, "Direct full matrix") && ok;
   ok = CheckMatrix(diagonal, 4, 4, diag, "Direct diagonal") && ok;
   ok = CheckMatrix(blocks, 4, 4, block, "Direct block Jacobi") && ok;
   ok = Check(diagonal.nnz == 4 && blocks.nnz == 8,
      "Local direct selection retained discarded structural entries.") && ok;
   const auto* full_values = ReadHost(full.values);
   const auto* full_rows = ReadHost(full.row_ptr);
   const auto* full_columns = ReadHost(full.col_ind);
   const auto* diagonal_values = ReadHost(diagonal.values);
   const auto* block_values = ReadHost(blocks.values);
   reset_counter(-2);
   AssembleInto(prepared, form, context, rule);
   for (auto& value : expected) value *= -2;
   for (auto& value : diag) value *= -2;
   for (auto& value : block) value *= -2;
   ok = Check(ReadHost(state)[0] == single_count, "Repeated assembly changed evaluation coverage.") && ok;
   ok = Check(ReadHost(full.values) == full_values && ReadHost(full.row_ptr) == full_rows &&
      ReadHost(full.col_ind) == full_columns && ReadHost(diagonal.values) == diagonal_values &&
      ReadHost(blocks.values) == block_values, "Repeated assembly reallocated output storage.") && ok;
   ok = CheckMatrix(full, 4, 4, expected, "Overwritten full matrix") && ok;
   ok = CheckMatrix(diagonal, 4, 4, diag, "Overwritten diagonal") && ok;
   ok = CheckMatrix(blocks, 4, 4, block, "Overwritten block Jacobi") && ok;
   auto moved = std::move(prepared);
   AssembleInto(moved, form, context, rule);
   const auto& [moved_full, moved_diagonal, moved_blocks] = GetOutputs(moved);
   ok = Check(ReadHost(moved_full.values) == full_values &&
      ReadHost(moved_diagonal.values) == diagonal_values &&
      ReadHost(moved_blocks.values) == block_values,
      "Moving a preparation changed numerical allocations.") && ok;
   ok = CheckMatrix(moved_full, 4, 4, expected, "Moved owner full matrix") && ok;
   ok = CheckMatrix(moved_diagonal, 4, 4, diag, "Moved owner diagonal") && ok;
   ok = CheckMatrix(moved_blocks, 4, 4, block, "Moved owner block Jacobi") && ok;
   auto released = ReleaseOutputs(std::move(moved));
   ok = Check(ReadHost(std::get<0>(released).values) == full_values,
      "ReleaseOutputs copied matrix storage.") && ok;
   return ok;
}

struct CountedWeight { Real value; Real* applications; };
GENDIL_HOST_DEVICE Real ApplyRestrictionWeight(CountedWeight weight, Real value)
{
   AtomicAddInPlace(weight.applications[0], Real{1});
   return weight.value * value;
}
GENDIL_HOST_DEVICE Real ApplyAdjointRestrictionWeight(CountedWeight weight, Real value)
{
   AtomicAddInPlace(weight.applications[1], Real{1});
   return weight.value * value;
}
struct CountedRestriction
{
   using dof_shape_type = std::index_sequence<1>;
   static constexpr Integer tensor_dim = 1;
   Real* counts;
   const Real* weights;
};
inline GlobalIndex GetNumberOfLocalDofs(const CountedRestriction&) { return 1; }
inline GlobalIndex GetNumberOfGlobalDofs(const CountedRestriction&) { return 3; }
inline GlobalIndex GetAlgebraicDofExtent(const CountedRestriction&) { return 3; }
template<bool OnDevice>
void ValidateRestrictionMemoryAccess(const CountedRestriction&, GlobalIndex) { }
template<class Visitor>
GENDIL_HOST_DEVICE void ForEachRestrictionEntry(const CountedRestriction& restriction,
   GlobalIndex, const std::array<GlobalIndex, 1>&, Visitor&& visit)
{
   AtomicAddInPlace(restriction.counts[0], Real{1});
   visit(0, CountedWeight{restriction.weights[0], restriction.counts+1});
   visit(0, CountedWeight{restriction.weights[1], restriction.counts+1});
   visit(2, CountedWeight{restriction.weights[2], restriction.counts+1});
}

} // namespace prepared_assembly_test
namespace gendil {
template<> inline constexpr size_t static_restriction_entry_count_v<
   prepared_assembly_test::CountedRestriction> = 3;
}
namespace prepared_assembly_test {

bool TestWeightedFusionAndReuse()
{
   const Cartesian1DMesh mesh(2, 1);
   const auto fe = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   std::array<Real, 3> counts{}, weights{Real{0.25}, Real{0.75}, Real{-1}};
   const FiniteElementSpace space(mesh, fe, CountedRestriction{counts.data(), weights.data()});
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto form = integrate(Cells<"mesh">{}, u * v);
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   auto labels = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{3});
   auto* id = WriteHost(labels); id[0] = id[2] = 7; id[1] = 4;
   auto single = PrepareAssembly<Policy>(form, context, rule,
      Outputs(Output<MatrixAssemblyType::CSR>()));
   counts.fill(0);
   AssembleInto(single, form, context, rule);
   const auto reference_count = counts;
   auto prepared = PrepareAssembly<Policy>(form, context, rule, Outputs(
      Output<MatrixAssemblyType::CSR>(),
      Output<MatrixAssemblyType::RawCOO>(DiagonalSelection{}),
      Output<MatrixAssemblyType::CSC>(BlockDiagonalSelection{labels})));
   counts.fill(0);
   AssembleInto(prepared, form, context, rule);
   bool ok = Check(counts == reference_count && counts[0] > 0 && counts[1] == 9 && counts[2] == 9,
      "Fused outputs repeated restriction expansion or weighting.");
   const auto& [full, raw_diagonal, block] = GetOutputs(prepared);
   // E=[.25+.75,0,-1], so the length-two constant mass is 2 E^T E.
   std::array<Real, 9> expected{2,0,-2, 0,0,0, -2,0,2};
   ok = CheckMatrix(full, 3, 3, expected, "Weighted fused CSR") && ok;
   ok = CheckMatrix(block, 3, 3, expected, "Weighted fused CSC") && ok;
   ok = Check(raw_diagonal.nnz_raw == 5, "Local selection lost duplicate diagonal contributions.") && ok;
   const auto raw = GetHostReadView(raw_diagonal);
   std::array<Real, 3> summed_diagonal{};
   for (GlobalIndex k = 0; k < raw.nnz_raw; ++k)
   {
      ok = Check(raw.rows[k] == raw.cols[k] && raw.rows[k] < 3,
         "Local selection emitted an off-diagonal coordinate.") && ok;
      if (raw.rows[k] < 3) summed_diagonal[raw.rows[k]] += raw.values[k];
   }
   ok = Check(Near(summed_diagonal[0], 2) && Near(summed_diagonal[1], 0) &&
      Near(summed_diagonal[2], 2), "Weighted duplicate diagonal values are incorrect.") && ok;
   const auto* allocation = ReadHost(full.values);
   weights[2] = 1;
   counts.fill(0);
   AssembleInto(prepared, form, context, rule);
   expected[2] = expected[6] = 2;
   ok = Check(counts == reference_count, "Updated weights changed traversal coverage.") && ok;
   ok = Check(ReadHost(full.values) == allocation, "Weight update reallocated canonical storage.") && ok;
   ok = CheckMatrix(full, 3, 3, expected, "Updated restriction signs") && ok;
   return ok;
}

bool TestShiftedRectangularVectorDG()
{
   const Cartesian1DMesh mesh(0.5, 2);
   const auto p0 = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   const auto p1 = MakeLegendreFiniteElement(FiniteElementOrders<1>{});
   const auto trial = MakeFiniteElementSpace(mesh, MakeVectorFiniteElement(p0, p1),
      ContiguousL2RestrictionSpecification{3, 9});
   const auto test = MakeFiniteElementSpace(mesh, MakeVectorFiniteElement(p1, p0),
      ContiguousL2RestrictionSpecification{2, 8});
   const VectorTrialSpace<"u"> u;
   const VectorTestSpace<"v"> v;
   const auto form = integrate(Cells<"mesh">{}, dot(u, v));
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(trial),
      MakeTestField<"v">(test), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   auto [full, diagonal] = AssembleSparseMatrices<Policy>(form, context, rule, Outputs(
      Output<MatrixAssemblyType::CSR>(Compose(), DirectDG{}),
      Output<MatrixAssemblyType::CSR>(DiagonalSelection{}, DirectDG{})));
   std::array<Real, 72> expected{}, diag{};
   // Each linear nodal basis integrates to h/2. Components use separate
   // intervals, and the two spaces exchange their component polynomial orders.
   for (GlobalIndex e = 0; e < 2; ++e)
      for (GlobalIndex j = 0; j < 2; ++j)
      {
         expected[(2 + 2*e + j)*9 + 3 + e] = Real{0.25};
         expected[(6 + e)*9 + 5 + 2*e + j] = Real{0.25};
      }
   for (GlobalIndex row = 0; row < 8; ++row) diag[10*row] = expected[10*row];
   bool ok = CheckMatrix(full, 8, 9, expected, "Shifted component-major rectangular DG");
   ok = CheckMatrix(diagonal, 8, 9, diag, "Shifted rectangular DG diagonal") && ok;
   return ok;
}

bool TestPeriodicRepeatedNeighbors()
{
   bool ok = true;
   for (GlobalIndex cells : {GlobalIndex{1}, GlobalIndex{2}})
   {
      const PeriodicCartesian1DMesh mesh(0.5, cells);
      const auto space = MakeFiniteElementSpace(mesh,
         MakeLegendreFiniteElement(FiniteElementOrders<0>{}));
      const TrialSpace<"u"> u;
      const TestSpace<"v"> v;
      const auto form = integrate(Cells<"mesh">{}, u * v) +
         integrate(InteriorFacets<"mesh">{}, jump(u) * jump(v));
      const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
         MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
      const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
      auto [direct, streamed] = AssembleSparseMatrices<Policy>(form, context, rule, Outputs(
         Output<MatrixAssemblyType::CSR>(Compose(), DirectDG{}),
         Output<MatrixAssemblyType::COO>(Compose(), ViaRawCOO{})));
      if (cells == 1)
      {
         // Both periodic faces return to the same constant DoF: its jump is zero.
         const std::array<Real, 1> expected{Real{0.5}};
         ok = CheckMatrix(direct, 1, 1, expected, "Periodic self-neighbor direct CSR") && ok;
         ok = CheckMatrix(streamed, 1, 1, expected, "Periodic self-neighbor COO") && ok;
         ok = Check(direct.nnz == 1, "Periodic self-neighbor CSR contains duplicates.") && ok;
      }
      else
      {
         // Two distinct periodic interfaces each contribute [1,-1;-1,1].
         const std::array<Real, 4> expected{Real{2.5},-2,-2,Real{2.5}};
         ok = CheckMatrix(direct, 2, 2, expected, "Repeated-neighbor direct CSR") && ok;
         ok = CheckMatrix(streamed, 2, 2, expected, "Repeated-neighbor COO") && ok;
         ok = Check(direct.nnz == 4, "Repeated-neighbor CSR contains duplicates.") && ok;
      }
   }
   return ok;
}

struct EmptyRestrictionStencil
{
   inline static constexpr std::array<size_t, 1> row_entry_counts{0};
   inline static constexpr std::array<Real, 0> entry_weights{};
};

bool TestEmptyRestrictionInsertions()
{
   const Cartesian1DMesh mesh(1, 1);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeLegendreFiniteElement(FiniteElementOrders<0>{}),
      FixedStencilRestrictionSpecification<EmptyRestrictionStencil>{{}, 0, 2, 2});
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto form = integrate(Cells<"mesh">{}, u * v);
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<1>{});
   const auto essential = MakeEssentialDofs(2, std::array<GlobalIndex, 2>{1,1});
   auto prepared = PrepareAssembly<Policy>(form, context, rule, Outputs(
      Output<MatrixAssemblyType::CSR>(DirichletElimination{essential}),
      Output<MatrixAssemblyType::RawCOO>(Compose(
         DirichletElimination{essential}, DirichletElimination{essential}))));
   bool ok = Check(!std::get<0>(prepared.output_plans).direct,
      "AutoAssembly chose direct DG for an empty unsupported restriction.");
   AssembleInto(prepared, form, context, rule);
   const auto& [matrix, raw] = GetOutputs(prepared);
   const std::array<Real, 4> expected{0,0,0,1};
   ok = CheckMatrix(matrix, 2, 2, expected, "Insertion for an empty restriction stream") && ok;
   const auto view = GetHostReadView(raw);
   ok = Check(raw.nnz_raw == 1 && view.rows[0] == 1 && view.cols[0] == 1 &&
      Near(view.values[0], 1), "Global insertion repeated for an empty output stream.") && ok;
   return ok;
}


bool TestHeterogeneousRectangularPartition()
{
   const Cartesian1DMesh left(0.75, 1);
   const Cartesian1DMesh right(1.25, 1, 0.75);
   const CartesianBoundaryFaceConnectivity<1, 0> left_end({1});
   const CartesianBoundaryFaceConnectivity<1, 1> right_end({1});
   const CartesianIntermeshFaceConnectivity<1, 1> interface({1}, {1});
   const auto partition = MakePartition(MakeCellPart(left), MakeCellPart(right),
      MakeBoundaryFacePart<0>(left_end), MakeBoundaryFacePart<1>(right_end),
      MakeInteriorFacePart<0, 1>(interface));
   const auto p0 = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   const auto p1 = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const auto p2 = MakeLobattoFiniteElement(FiniteElementOrders<2>{});
   const auto trial = MakeMixedFiniteElementSpace(partition,
      std::tuple{p0, p2}, DGDirectSumNumbering{});
   const auto test = MakeMixedFiniteElementSpace(partition,
      std::tuple{p1, p0}, DGDirectSumNumbering{});
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto beta = MakeCoefficient<"beta", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x) { return Real{1} + x[0]; });
   const auto form = integrate(Cells<"mesh">{}, u * v) +
      integrate(BoundaryFacets<"mesh">{}, beta * u * v) +
      integrate(InteriorFacets<"mesh">{}, Real{2.5} * jump(u) * jump(v));
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(trial),
      MakeTestField<"v">(test), MakeIntegrationDomain<"mesh">(partition));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<3>{});

   // Literal polynomial integrals: the left test bases each integrate to hL/2;
   // the right trial bases integrate to hR*[1,4,1]/6. Only endpoint bases have
   // nonzero traces. The four interface quadrants have 2,6,1,3 logical slots,
   // and cell/boundary blocks have unequal 2x1 and 1x3 shapes.
   const Real left_mass = Real{0.75} / 2;
   const Real right_mass = Real{1.25} / 6;
   const std::array<Real, 12> full{
      left_mass + 1, 0, 0, 0,
      left_mass + 2.5, -2.5, 0, 0,
      -2.5, right_mass + 2.5, 4 * right_mass, right_mass + 3};
   auto [full_matrix, pieces, diagonal] = AssembleSparseMatrices<Policy>(form, context, rule, Outputs(
      Output<MatrixAssemblyType::CSR>(),
      PiecewiseOutput(std::tuple{Target<MatrixAssemblyType::CSR>(DirectDG{}),
         Target<MatrixAssemblyType::CSC>(ViaRawCOO{})},
         std::tuple{Target<MatrixAssemblyType::COO>()}),
      Output<MatrixAssemblyType::CSR>(DiagonalSelection{})));
   std::array<Real,12> expected_diagonal{};
   for (size_t row=0; row<3; ++row) expected_diagonal[4*row+row]=full[4*row+row];
   bool ok=CheckMatrix(full_matrix,3,4,full,"Rectangular partition full CSR");
   ok=CheckMatrix(pieces,3,4,full,"Heterogeneous additive pieces") && ok;
   ok=CheckMatrix(diagonal,3,4,expected_diagonal,"Rectangular partition diagonal") && ok;
   return ok;
}

struct OrientedTwoQuadFixture
{
   std::array<Real, 12> nodes{0,0, 1,0, 0,1, 1,1, 2,0, 2,1};
   std::array<int, 8> restriction{0,1,2,3, 5,3,4,1};
   HostDevicePointer<const int> indices{};
   UnstructuredConformingConnectivity<HyperCube<2>> connectivity{2};

   OrientedTwoQuadFixture()
   {
      indices.host_pointer = restriction.data();
      for (GlobalIndex element = 0; element < 2; ++element)
         for (Integer face = 0; face < HyperCube<2>::num_faces; ++face)
            connectivity[element].faces[face] =
               {0, {}, MakeReferencePermutation<2>(), {}, {}, true};
      const Permutation<2> rotation{{-1, -2}};
      connectivity[0].faces[2] = {1, {}, rotation, {}, {}, false};
      connectivity[1].faces[2] = {0, {}, rotation, {}, {}, false};
   }

   auto MakeMesh() const
   {
      return QuadMesh<1>{MakeFIFOView(nodes.data(), GlobalIndex{2}, GlobalIndex{6}),
         MakeFIFOView(indices, GlobalIndex{2}, GlobalIndex{2}, GlobalIndex{2}), connectivity, 2};
   }
};

template<std::size_t N>
Real Lagrange(const std::array<Real, N>& nodes, std::size_t basis, Real point)
{
   Real value = 1;
   for (std::size_t other = 0; other < N; ++other)
      if (other != basis) { value *= (point - nodes[other]) / (nodes[basis] - nodes[other]); }
   return value;
}

struct SelectOrientedCrossEntry
{
   static constexpr auto stage = FilterStage::Local;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex row, GlobalIndex col) const
   { return row == 0 && col == 9; }
};

bool TestRectangularOrientedSelection()
{
   OrientedTwoQuadFixture fixture;
   const auto mesh = fixture.MakeMesh();
   const auto trial = MakeFiniteElementSpace(mesh, MakeLegendreFiniteElement(FiniteElementOrders<2, 2>{}));
   const auto test = MakeFiniteElementSpace(mesh, MakeLegendreFiniteElement(FiniteElementOrders<1, 1>{}));
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto form = integrate(InteriorFacets<"mesh">{}, jump(u) * jump(v));
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(trial),
      MakeTestField<"v">(test), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<4, 4>{});

   // Native plus trial index (0,0) is reference (2,2) after the 180-degree
   // rotation. Evaluate the face integral from independent interpolation nodes
   // and a three-point Gauss rule exact for the cubic tangential product.
   const std::array<Real, 2> p1{0.21132486540518711775, 0.78867513459481288225};
   const std::array<Real, 3> p2{0.11270166537925831148, 0.5, 0.88729833462074168852};
   const std::array<Real, 3> weights{Real{5}/18, Real{4}/9, Real{5}/18};
   Real tangential = 0;
   for (std::size_t q = 0; q < 3; ++q)
      tangential += weights[q] * Lagrange(p1, 0, p2[q]) * Lagrange(p2, 2, p2[q]);
   std::array<Real, 144> expected{};
   expected[9] = -Lagrange(p1, 0, 1) * Lagrange(p2, 2, 0) * tangential;
   bool ok = Check(std::abs(expected[9]) > Real{1.e-4}, "Oriented selection oracle must be nonzero.");
   auto [direct, streamed] = AssembleSparseMatrices<Policy>(form, context, rule, Outputs(
      Output<MatrixAssemblyType::CSR>(SelectOrientedCrossEntry{}, DirectDG{}),
      Output<MatrixAssemblyType::CSC>(SelectOrientedCrossEntry{}, ViaRawCOO{})));
   ok = CheckMatrix(direct, 8, 18, expected, "Direct oriented rectangular selection") && ok;
   ok = CheckMatrix(streamed, 8, 18, expected, "Streamed oriented rectangular selection") && ok;
   return ok;
}

} // namespace prepared_assembly_test
int main()
{
   using namespace prepared_assembly_test;
   bool ok = TestFusedDirectReuse();
#ifdef GENDIL_USE_DEVICE
   using DevicePolicy = DeviceKernelConfiguration<ThreadBlockLayout<>, 0, 1>;
   ok = TestFusedDirectReuse<DevicePolicy>() && ok;
#endif
   ok = TestWeightedFusionAndReuse() && ok;
   ok = TestShiftedRectangularVectorDG() && ok;
   ok = TestPeriodicRepeatedNeighbors() && ok;
   ok = TestEmptyRestrictionInsertions() && ok;
   ok = TestHeterogeneousRectangularPartition() && ok;
   ok = TestRectangularOrientedSelection() && ok;
   return ok ? 0 : 1;
}
