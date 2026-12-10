// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#include <gendil/gendil.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <tuple>
#include <vector>

// External linkage avoids AppleClang's costly OpenMP liveness analysis for
// internal fixture-dependent template instantiations.
namespace output_construction_assembly_test {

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

template<std::size_t N>
bool CheckRaw(const RawCOOTripletBuffer<Real, GlobalIndex>& raw,
   GlobalIndex rows, GlobalIndex cols, const std::array<Real, N>& expected,
   GlobalIndex count, const char* message)
{
   bool ok = Check(raw.num_rows == rows && raw.num_cols == cols && N == rows * cols,
      "Filtered RawCOO dimensions changed.");
   ok = Check(raw.nnz_raw == count, "Filtered RawCOO retained the wrong number of source slots.") && ok;
   if (!ok) { return false; }
   const auto view = GetHostReadView(raw);
   std::array<Real, N> actual{};
   for (GlobalIndex k = 0; k < raw.nnz_raw; ++k)
   {
      if (!Check(view.rows[k] < rows && view.cols[k] < cols && std::isfinite(view.values[k]),
            "Filtered RawCOO contains an invalid or uninitialized entry."))
      { return false; }
      actual[view.rows[k] * cols + view.cols[k]] += view.values[k];
   }
   for (std::size_t k = 0; k < N; ++k)
   {
      if (!Near(actual[k], expected[k]))
      {
         std::cerr << message << ": entry " << k << " is " << actual[k]
                   << ", expected " << expected[k] << '\n';
         ok = false;
      }
   }
   return ok;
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

template<class Form, class Context, class Rule, class Construction, std::size_t N>
bool CheckDerivedFormats(const Form& form, const Context& context, const Rule& rule,
   const Construction& construction, GlobalIndex rows, GlobalIndex cols,
   const std::array<Real, N>& expected)
{
   const auto coo = AssembleSparseMatrix<MatrixAssemblyType::COO, Policy>(
      form, context, rule, construction);
   const auto csr = AssembleSparseMatrix<MatrixAssemblyType::CSR, Policy>(
      form, context, rule, HostCSRBackend<>{}, construction);
   const auto csc = AssembleSparseMatrix<MatrixAssemblyType::CSC, Policy>(
      form, context, rule, construction);
   bool ok = CheckMatrix(coo, rows, cols, expected, "Filtered COO");
   ok = CheckMatrix(csr, rows, cols, expected, "Filtered CSR") && ok;
   ok = CheckMatrix(csc, rows, cols, expected, "Filtered CSC") && ok;
#ifdef GENDIL_USE_HYPRE
   const auto hypre = AssembleSparseMatrix<MatrixAssemblyType::HypreCSR, Policy>(
      form, context, rule, HypreCSRHostBackend{}, construction);
   ok = CheckMatrix(hypre, rows, cols, expected, "Filtered HypreCSR") && ok;
#endif
   return ok;
}

struct KeepEverything
{
   static constexpr auto stage = FilterStage::Local;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex, GlobalIndex) const { return true; }
};

struct KeepNothing
{
   static constexpr auto stage = FilterStage::Local;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex, GlobalIndex) const { return false; }
};

struct GlobalDiagonal
{
   static constexpr auto stage = FilterStage::Global;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex row, GlobalIndex col) const { return row == col; }
};

template<class T, std::size_t N>
auto BorrowHost(const std::array<T, N>& values)
{
   HostDevicePointer<const T> pointer{};
   pointer.host_pointer = values.data();
   return pointer;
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

struct P0AliasedStencil
{
   inline static constexpr std::array<std::size_t, 1> row_entry_counts{3};
   inline static constexpr std::array<Real, 3> entry_weights{0.25, 0.75, -1};
};

bool TestWeightedAliases()
{
   const Cartesian1DMesh mesh(2, 1);
   const auto fe = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   const std::array<GlobalIndex, 3> ids{0, 0, 2};
   const auto space = MakeFiniteElementSpace(mesh, fe,
      FixedStencilRestrictionSpecification<P0AliasedStencil>{BorrowHost(ids), 3, 3, 3});
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto form = integrate(Cells<"mesh">{}, u * v);
   const auto split = integrate(Cells<"mesh">{}, Real{0.25} * u * v) +
      integrate(Cells<"mesh">{}, Real{0.75} * u * v);
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   // One constant basis on length 2 has mass 2. Its expanded restriction is
   // E = [.25+.75, 0, -1], so the independent matrix is 2 E^T E.
   const std::array<Real, 9> full{2, 0, -2, 0, 0, 0, -2, 0, 2};
   const std::array<Real, 9> diagonal{2, 0, 0, 0, 0, 0, 0, 0, 2};
   const auto original = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(form, context, rule);
   bool ok = CheckRaw(original, 3, 3, full, 9, "Weighted unfiltered mass");
   const auto local = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, DiagonalSelection{});
   ok = CheckRaw(local, 3, 3, diagonal, 5, "Weighted local diagonal") && ok;
   const auto global = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, GlobalDiagonal{});
   ok = CheckRaw(global, 3, 3, diagonal, 5, "Weighted global diagonal") && ok;
   const auto accumulated = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      split, context, rule, DiagonalSelection{});
   ok = CheckRaw(accumulated, 3, 3, diagonal, 5, "Split-form weighted accumulation") && ok;

   auto labels = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{3});
   auto* label = WriteHost(labels);
   label[0] = 1; label[1] = 0; label[2] = 1;
   const auto block = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, BlockDiagonalSelection{labels});
   ok = CheckRaw(block, 3, 3, full, 9, "Noncontiguous block labels") && ok;

   const std::array<GlobalIndex, 3> constrained{0, 1, 1};
   const auto essential = MakeEssentialDofs(3, constrained);
   const std::array<Real, 9> constrained_matrix{1, 0, 0, 0, 1, 0, 0, 0, 2};
   const auto construction = Compose(DiagonalSelection{}, DirichletElimination{essential});
   const auto constrained_raw = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, construction);
   ok = CheckRaw(constrained_raw, 3, 3, constrained_matrix, 3, "Weighted constrained diagonal") && ok;
   ok = CheckDerivedFormats(form, context, rule, construction, 3, 3, constrained_matrix) && ok;

   const std::array<Real, 9> identities{1, 0, 0, 0, 1, 0, 0, 0, 0};
   const auto rejected = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, Compose(KeepNothing{}, DirichletElimination{essential}));
   ok = CheckRaw(rejected, 3, 3, identities, 2, "Identity insertion after all-local rejection") && ok;
   const std::array<Real, 9> empty{};
   const auto empty_raw = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, KeepNothing{});
   ok = CheckRaw(empty_raw, 3, 3, empty, 0, "All-local rejection without insertion") && ok;
   const auto zero = ZeroWithContract(form, Cells<"mesh">{});
   const auto zero_raw = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      zero, context, rule, DirichletElimination{essential});
   ok = CheckRaw(zero_raw, 3, 3, identities, 2, "Identity insertion for a typed zero form") && ok;
   return ok;
}

bool TestContinuousP1Mass()
{
   const Cartesian1DMesh mesh(0.5, 2);
   const auto fe = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const std::array<int, 4> map{0, 1, 1, 2};
   const auto space = MakeFiniteElementSpace(mesh, fe,
      IndirectH1RestrictionSpecification{BorrowHost(map), 3});
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto form = integrate(Cells<"mesh">{}, u * v);
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<3>{});
   const Real scale = Real{1} / 12;
   const std::array<Real, 9> full{2*scale, scale, 0, scale, 4*scale, scale, 0, scale, 2*scale};
   const std::array<Real, 9> diagonal{2*scale, 0, 0, 0, 4*scale, 0, 0, 0, 2*scale};
   const auto raw = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(form, context, rule);
   bool ok = CheckRaw(raw, 3, 3, full, 8, "Two-cell H1 mass");
   const auto identity_policy = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, Compose());
   ok = CheckRaw(identity_policy, 3, 3, full, 8, "Empty policy composition") && ok;
   const auto local = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, Compose(KeepEverything{}, Compose(DiagonalSelection{})));
   ok = CheckRaw(local, 3, 3, diagonal, 4, "Shared H1 diagonal contributions") && ok;
   auto labels = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{3});
   auto* label = WriteHost(labels);
   label[0] = 11; label[1] = 11; label[2] = 23;
   const std::array<Real, 9> expected_block{2*scale, scale, 0, scale, 4*scale, 0, 0, 0, 2*scale};
   const auto block = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, BlockDiagonalSelection{labels});
   ok = CheckRaw(block, 3, 3, expected_block, 6, "Shared H1 block contributions") && ok;
   return ok;
}

bool TestRectangularCellDiagonal()
{
   const Cartesian1DMesh mesh(2, 1);
   const auto trial = MakeFiniteElementSpace(mesh,
      MakeLegendreFiniteElement(FiniteElementOrders<0>{}));
   const auto test = MakeFiniteElementSpace(mesh,
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto form = integrate(Cells<"mesh">{}, u * v);
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(trial),
      MakeTestField<"v">(test), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   // The integrals of both endpoint-linear test functions on [0,2] are 1.
   const std::array<Real, 2> expected{1, 0};
   const auto raw = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, DiagonalSelection{});
   bool ok = CheckRaw(raw, 2, 1, expected, 1, "Rectangular cell diagonal selection");
   const auto csr = AssembleSparseMatrix<MatrixAssemblyType::CSR, Policy>(
      form, context, rule, DiagonalSelection{});
   ok = CheckMatrix(csr, 2, 1, expected, "Rectangular cell diagonal CSR") && ok;
   return ok;
}

bool TestHomogeneousCellAndFacets()
{
   const Cartesian1DMesh mesh(0.5, 2);
   const auto fe = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   const auto space = MakeFiniteElementSpace(mesh, fe);
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto beta = MakeCoefficient<"beta", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x) { return Real{1} + x[0]; });
   const auto form = integrate(Cells<"mesh">{}, u * v) +
      integrate(BoundaryFacets<"mesh">{}, beta * u * v) +
      integrate(InteriorFacets<"mesh">{}, Real{2.5} * jump(u) * jump(v));
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   // Cell mass .5; endpoint terms 1 and 2; jump matrix 2.5*[1,-1;-1,1].
   const std::array<Real, 4> full{4, -2.5, -2.5, 5};
   const std::array<Real, 4> diagonal{4, 0, 0, 5};
   const auto all = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, KeepEverything{});
   bool ok = CheckRaw(all, 2, 2, full, 4, "Shared homogeneous cell/facet blocks");
   const auto local = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, DiagonalSelection{});
   ok = CheckRaw(local, 2, 2, diagonal, 2, "Homogeneous diagonal cell/facet blocks") && ok;
   const std::array<GlobalIndex, 1> indices{0};
   const auto essential = MakeEssentialDofs(2, indices);
   const std::array<Real, 4> constrained{1, 0, 0, 5};
   const auto result = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, DirichletElimination{essential});
   ok = CheckRaw(result, 2, 2, constrained, 2, "Homogeneous Dirichlet cell/facet blocks") && ok;
   return ok;
}

bool TestPartitionCellAndFacets()
{
   const Cartesian1DMesh left(0.75, 1);
   const Cartesian1DMesh right(1.25, 1, 0.75);
   const CartesianBoundaryFaceConnectivity<1, 0> left_end({1});
   const CartesianBoundaryFaceConnectivity<1, 1> right_end({1});
   const CartesianIntermeshFaceConnectivity<1, 1> interface({1}, {1});
   const auto partition = MakePartition(MakeCellPart(left), MakeCellPart(right),
      MakeBoundaryFacePart<0>(left_end), MakeBoundaryFacePart<1>(right_end),
      MakeInteriorFacePart<0, 1>(interface));
   const auto fe = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   const auto space = MakeMixedFiniteElementSpace(partition, std::tuple{fe, fe}, DGDirectSumNumbering{});
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto beta = MakeCoefficient<"beta", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x) { return Real{1} + x[0]; });
   const auto form = integrate(Cells<"mesh">{}, u * v) +
      integrate(BoundaryFacets<"mesh">{}, beta * u * v) +
      integrate(InteriorFacets<"mesh">{}, Real{2.5} * jump(u) * jump(v));
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(partition));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   // Independent P0 integrals: widths .75/1.25, endpoint weights 1/3,
   // and interface penalty 2.5. Each partition entity keeps separate slots.
   const std::array<Real, 4> full{4.25, -2.5, -2.5, 6.75};
   const std::array<Real, 4> diagonal{4.25, 0, 0, 6.75};
   const auto all = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, KeepEverything{});
   bool ok = CheckRaw(all, 2, 2, full, 8, "Partition cell/boundary/four-sided interface");
   const auto local = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, DiagonalSelection{});
   ok = CheckRaw(local, 2, 2, diagonal, 6, "Partition compact diagonal segments") && ok;
   const std::array<GlobalIndex, 1> indices{0};
   const auto essential = MakeEssentialDofs(2, indices);
   const std::array<Real, 4> constrained{1, 0, 0, 6.75};
   const auto construction = Compose(KeepEverything{}, DirichletElimination{essential});
   const auto result = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, construction);
   ok = CheckRaw(result, 2, 2, constrained, 4, "Partition Dirichlet identities") && ok;
   ok = CheckDerivedFormats(form, context, rule, construction, 2, 2, constrained) && ok;
   const auto zero = ZeroWithContract(form, Cells<"mesh">{});
   const std::array<Real, 4> identity{1, 0, 0, 0};
   const auto zero_raw = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      zero, context, rule, construction);
   ok = CheckRaw(zero_raw, 2, 2, identity, 1, "Partition zero form identity insertion") && ok;
   return ok;
}

struct SelectHeterogeneousPartitionEntries
{
   static constexpr auto stage = FilterStage::Local;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex row, GlobalIndex col) const
   {
      return (row == 1 && col <= 2) || (row == 2 && col != 2);
   }
};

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
   const auto original = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule);
   bool ok = CheckRaw(original, 3, 4, full, 22, "Heterogeneous rectangular partition oracle");
   const std::array<Real, 12> selected{
      0, 0, 0, 0,
      left_mass + 2.5, -2.5, 0, 0,
      -2.5, right_mass + 2.5, 0, right_mass + 3};
   const auto local = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, SelectHeterogeneousPartitionEntries{});
   // Retained slots: cells 1+2, boundaries 1+2, interface 1+2+1+2.
   ok = CheckRaw(local, 3, 4, selected, 12, "Heterogeneous compact partition slices") && ok;
   ok = CheckDerivedFormats(form, context, rule,
      SelectHeterogeneousPartitionEntries{}, 3, 4, selected) && ok;

   const auto construction = Compose(SelectHeterogeneousPartitionEntries{}, GlobalDiagonal{});
   std::array<Real, 12> diagonal{};
   diagonal[5] = -2.5;
   const auto global = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, construction);
   ok = CheckRaw(global, 3, 4, diagonal, 1, "Rectangular partition local/global composition") && ok;
   const auto csr = AssembleSparseMatrix<MatrixAssemblyType::CSR, Policy>(
      form, context, rule, construction);
   ok = CheckMatrix(csr, 3, 4, diagonal, "Rectangular partition composed CSR") && ok;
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
   const auto raw = AssembleSparseMatrix<MatrixAssemblyType::RawCOO, Policy>(
      form, context, rule, SelectOrientedCrossEntry{});
   ok = CheckRaw(raw, 8, 18, expected, 1, "Rectangular oriented native-coordinate selection") && ok;
   ok = CheckDerivedFormats(form, context, rule, SelectOrientedCrossEntry{}, 8, 18, expected) && ok;
   return ok;
}

} // namespace output_construction_assembly_test

int main()
{
#ifdef GENDIL_USE_HYPRE
   gendil::HypreSession hypre;
#endif
   using namespace output_construction_assembly_test;
   bool ok = TestWeightedAliases();
   ok = TestContinuousP1Mass() && ok;
   ok = TestRectangularCellDiagonal() && ok;
   ok = TestHomogeneousCellAndFacets() && ok;
   ok = TestPartitionCellAndFacets() && ok;
   ok = TestHeterogeneousRectangularPartition() && ok;
   ok = TestRectangularOrientedSelection() && ok;
   return ok ? 0 : 1;
}
