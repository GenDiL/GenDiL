// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file
 * @brief Verify strong Dirichlet actions against independently specified matrices.
 *
 * The executable checks @ref gendil::MakeDirichletOperator with literal dense
 * entries, both BSR block layouts, and weighted/shared SGBSR restrictions.
 * Optional command-line modes deliberately violate extent contracts.
 */

#include <gendil/gendil.hpp>
#include <gendil/Algebra/Constraints/dirichletoperator.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string_view>
#include <type_traits>

namespace dirichlet_operator_test {
using namespace gendil;

bool Check(bool ok, const char* message)
{
   if (!ok) std::cerr << message << '\n';
   return ok;
}

template<class V, size_t N>
bool Expect(const V& vector, const std::array<Real, N>& expected, const char* message)
{
   if (!Check(GetVectorSize(vector) == N, "Dirichlet output extent changed.")) return false;
   const auto* actual = ReadHostVector(vector);
   bool ok = true;
   for (size_t i = 0; i < N; ++i)
   {
      const bool equal = std::isfinite(actual[i]) && std::isfinite(expected[i]) &&
         std::abs(actual[i] - expected[i]) <= Real{256} * std::numeric_limits<Real>::epsilon() *
            std::max(Real{1}, std::abs(expected[i]));
      if (!equal) std::cerr << message << " [" << i << "]: " << actual[i] << " != " << expected[i] << '\n';
      ok = equal && ok;
   }
   return ok;
}

template<class V, size_t N>
void Set(V& vector, const std::array<Real, N>& values)
{
   auto* output = WriteHostVector(vector);
   std::copy(values.begin(), values.end(), output);
}

// Deliberately nonsymmetric: constrained columns and rows are distinguishable.
template<class Policy>
struct DenseMap
{
   size_t extent = 4;
   Real scale = 1;
   int* calls = nullptr;
   size_t InputSize() const { return extent; }
   size_t OutputSize() const { return extent; }
   template<class X, class Y>
   void operator()(const X& x, Y& y) const
   {
      if (calls) ++*calls;
      constexpr bool device = is_device_configuration_v<Policy>;
      const auto input = ReadKernelVector<device>(x);
      auto output = WriteKernelVector<device>(y);
      const auto multiplier = scale;
      KernelLoop<device>(extent, [=] GENDIL_HOST_DEVICE (size_t i) mutable
      {
         const Real matrix[16] = {4,2,-1,3, 5,5,7,-2, -1,7,6,4, 3,-2,-6,8};
         Real value = 0;
         for (size_t j = 0; j < 4; ++j) value += matrix[4*i+j] * input[j];
         output[i] = multiplier * value;
      });
   }
   template<class X, class Y>
   void ApplyAdd(const X& x, Y& y) const
   {
      Vector result(extent);
      (*this)(x, result);
      Axpy<is_device_configuration_v<Policy>>(Real{1}, result, y);
      if constexpr (is_device_configuration_v<Policy>) { GENDIL_DEVICE_SYNC; }
   }
};
} // namespace dirichlet_operator_test

namespace gendil {
template<class Policy>
struct linear_map_traits<dirichlet_operator_test::DenseMap<Policy>> : std::true_type {};
} // namespace gendil

namespace dirichlet_operator_test {

template<class Policy>
bool TestDense(const std::string_view mode = {})
{
   int calls = 0;
   DenseMap<Policy> original{4, 1, &calls};
   const auto essential = MakeEssentialDofs(4, std::array<GlobalIndex, 3>{3,1,3});
   if (mode == "operator-extent") original.extent = 3;
   auto constrained = MakeDirichletOperator<Policy>(essential, original);
   static_assert(LinearVectorMap<decltype(constrained), Vector, Vector>);
   static_assert(!std::is_copy_constructible_v<decltype(constrained)>);
   static_assert(std::is_move_constructible_v<decltype(constrained)>);
   if (mode == "changed-operator") original.extent = 3;
   Vector x_owner(6), y_owner(6);
   x_owner = 71;
   y_owner = 73;
   auto x = MakeVectorView(x_owner, size_t{1}, size_t{4});
   auto y = MakeVectorView(y_owner, size_t{1}, size_t{4});
   Set(x, std::array<Real, 4>{2, -3, 5, 7});
   if (mode == "input-extent")
   {
      Vector bad(3); bad = 0;
      Apply(constrained, bad, y);
      return false;
   }
   if (mode == "output-extent")
   {
      Vector bad(3);
      Apply(constrained, x, bad);
      return false;
   }
   Apply(constrained, x, y);
   bool ok = Expect(y_owner, std::array<Real, 6>{73,3,-3,28,7,73}, "Dense constrained action");
   Set(y, std::array<Real, 4>{-11,13,17,-19});
   ApplyAdd(constrained, x, y);
   ok = Expect(y, std::array<Real, 4>{-8,10,45,-12}, "Dense constrained addition") && ok;
   original.scale = 2;
   Apply(constrained, x, y);
   ok = Expect(y, std::array<Real, 4>{6,-3,56,7}, "Borrowed matrix update") && ok;
   auto moved = std::move(constrained);
   Apply(moved, x, y);
   ok = Expect(y, std::array<Real, 4>{6,-3,56,7}, "Moved borrowed wrapper") && ok;
   auto owning = MakeDirichletOperator<Policy>(essential, DenseMap<Policy>{4,1,&calls});
   auto owning_moved = std::move(owning);
   Apply(owning_moved, x, y);
   ok = Expect(y, std::array<Real, 4>{3,-3,28,7}, "Moved owning wrapper") && ok;
   Vector b(4), g(4), bc(4);
   Set(b, std::array<Real, 4>{10,11,12,13});
   Set(g, std::array<Real, 4>{std::numeric_limits<Real>::quiet_NaN(),2,
      std::numeric_limits<Real>::quiet_NaN(),-1});
   UpdateDirichletRhs<Policy>(essential, owning_moved.OriginalOperator(), b, g, bc);
   ok = Expect(bc, std::array<Real, 4>{9,2,2,-1}, "Owned original operator RHS") && ok;

   const auto none = MakeEssentialDofs(4, {});
   auto unconstrained = MakeDirichletOperator<Policy>(none, original);
   Apply(unconstrained, x, y);
   ok = Expect(y, std::array<Real, 4>{36,32,70,76}, "Empty constrained set") && ok;
   const auto all = MakeEssentialDofs(4, std::array<GlobalIndex,4>{0,1,2,3});
   auto identity = MakeDirichletOperator<Policy>(all, original);
   const int previous_calls = calls;
   Apply(identity, x, y);
   ok = Expect(y, std::array<Real, 4>{2,-3,5,7}, "Fully constrained identity") && ok;
   ApplyAdd(identity, x, y);
   ok = Expect(y, std::array<Real, 4>{4,-6,10,14}, "Fully constrained addition") && ok;
   const auto zero = MakeEssentialDofs(0, {});
   DenseMap<Policy> zero_map{0,1,&calls};
   auto zero_constrained = MakeDirichletOperator<Policy>(zero, zero_map);
   Vector empty_x, empty_y;
   Apply(zero_constrained, empty_x, empty_y);
   ApplyAdd(zero_constrained, empty_x, empty_y);
   ok = Check(calls == previous_calls, "Empty/all-constrained action evaluated the original map.") && ok;
   ok = Expect(x_owner, std::array<Real,6>{71,2,-3,5,7,71}, "Constrained action changed input") && ok;
   return ok;
}

template<BlockLayout Layout, class Backend>
auto MakeOffDiagonalBSR(Backend backend)
{
   BSRMatrix<Real, GlobalIndex, Layout, Backend> matrix;
   matrix.block_rows = matrix.block_cols = 2;
   matrix.num_row_blocks = matrix.num_col_blocks = 2;
   matrix.num_blocks = 2;
   matrix.row_offsets = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{3});
   matrix.col_indices = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{2});
   matrix.values = MakeSyncHostDeviceArray<Real>(GlobalIndex{8});
   matrix.backend = std::move(backend);
   auto* offsets = WriteHost(matrix.row_offsets);
   offsets[0] = 0; offsets[1] = 1; offsets[2] = 2;
   auto* columns = WriteHost(matrix.col_indices);
   columns[0] = 1; columns[1] = 0;
   auto view = GetHostValuesWriteView(matrix);
   const Real blocks[2][4] = {{2,3,5,7}, {11,13,17,19}};
   for (GlobalIndex k = 0; k < 2; ++k)
      for (GlobalIndex i = 0; i < 2; ++i)
         for (GlobalIndex j = 0; j < 2; ++j)
            view.GetBlockEntry(k,i,j) = blocks[k][2*i+j];
   return matrix;
}

template<class Policy, BlockLayout Layout>
bool TestBSR()
{
   auto backend = [] {
      if constexpr (is_device_configuration_v<Policy>) return NativeDeviceBSRBackend<>{};
      else return HostBSRBackend<>{};
   }();
   auto original = MakeOffDiagonalBSR<Layout>(std::move(backend));
   const auto essential = MakeEssentialDofs(4, std::array<GlobalIndex,2>{1,2});
   auto constrained = MakeDirichletOperator<Policy>(essential, original);
   Vector x(4), y(4), b(4), g(4), bc(4);
   Set(x, std::array<Real,4>{2,-3,5,7});
   Apply(constrained, x, y);
   bool ok = Expect(y, std::array<Real,4>{21,-3,5,34}, "BSR missing-diagonal action");
   Set(y, std::array<Real,4>{1,2,3,4});
   ApplyAdd(constrained, x, y);
   ok = Expect(y, std::array<Real,4>{22,-1,8,38}, "BSR additive action") && ok;
   Set(b, std::array<Real,4>{10,20,30,40});
   Set(g, std::array<Real,4>{std::numeric_limits<Real>::quiet_NaN(),4,-2,
      std::numeric_limits<Real>::quiet_NaN()});
   UpdateDirichletRhs<Policy>(essential, original, b, g, bc);
   ok = Expect(bc, std::array<Real,4>{14,4,-2,-36}, "BSR nonzero boundary RHS") && ok;
   Apply(original, x, y);
   ok = Expect(y, std::array<Real,4>{31,74,-17,-23}, "BSR source entries were modified") && ok;
   return ok;
}

struct WeightedSharedStencil
{
   inline static constexpr std::array<size_t,1> row_entry_counts{4};
   inline static constexpr std::array<Real,4> entry_weights{Real{0.25},Real{0.75},2,-1};
};

template<class Policy>
bool TestSGBSRAndGeneric()
{
   constexpr bool device = is_device_configuration_v<Policy>;
   const Cartesian1DMesh mesh(1, 2);
   auto indices = MakeSyncHostDeviceArray<GlobalIndex>(GlobalIndex{8});
   auto* ids = WriteHost(indices);
   for (size_t e = 0; e < 2; ++e)
   { ids[4*e] = ids[4*e+1] = 0; ids[4*e+2] = 1; ids[4*e+3] = 2; }
   HostDevicePointer<const GlobalIndex> pointer{};
   pointer.host_pointer = ReadHost(indices);
#ifdef GENDIL_USE_DEVICE
   if constexpr (device) pointer.device_pointer = ReadDevice(indices);
#endif
   const auto space = MakeFiniteElementSpace(mesh,
      MakeLegendreFiniteElement(FiniteElementOrders<0>{}),
      FixedStencilRestrictionSpecification<WeightedSharedStencil>{pointer,8,4,4});
   const auto form = integrate(Cells<"mesh">{}, TrialSpace<"u">{} * TestSpace<"v">{});
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   auto backend = [] {
      if constexpr (device) return NativeDeviceBSRBackend<>{};
      else return HostBSRBackend<>{};
   }();
   auto original = AssembleSparseMatrix<MatrixAssemblyType::SGBSR, Policy>(
      form, context, rule, std::move(backend));
   const auto essential = MakeEssentialDofs(4, std::array<GlobalIndex,3>{3,0,0});
   auto constrained = MakeDirichletOperator<Policy>(essential, original);
   auto matrix_free = MakeDirichletOperator<Policy>(essential,
      MakeWeakFormResidualOperator<Policy>(form, context, rule));
   Vector x(4), y(4), b(4), g(4), bc(4);
   Set(x, std::array<Real,4>{2,4,-3,5});
   // Each length-one P0 cell restricts by E=[1,2,-1,0]. The complete matrix
   // is 2 E^T E; constraining the aliased first entry and the algebraic gap
   // must insert two identities, independently of local visit counts.
   Apply(constrained, x, y);
   bool ok = Expect(y, std::array<Real,4>{2,44,-22,5}, "Weighted/shared SGBSR action");
   Apply(matrix_free, x, y);
   ok = Expect(y, std::array<Real,4>{2,44,-22,5}, "Weighted/shared GenericOperator action") && ok;
   Set(b, std::array<Real,4>{10,20,30,40});
   Set(g, std::array<Real,4>{-2,std::numeric_limits<Real>::quiet_NaN(),
      std::numeric_limits<Real>::quiet_NaN(),7});
   UpdateDirichletRhs<Policy>(essential, original, b, g, bc);
   ok = Expect(bc, std::array<Real,4>{-2,28,26,7}, "Weighted/shared SGBSR RHS") && ok;
   return ok;
}
} // namespace dirichlet_operator_test

int main(int argc, char** argv)
{
   using namespace dirichlet_operator_test;
   const std::string_view mode = argc > 1 ? argv[1] : "";
   bool ok = TestDense<HostKernelConfiguration>(mode);
   ok = TestBSR<HostKernelConfiguration, BlockLayout::RowMajor>() && ok;
   ok = TestBSR<HostKernelConfiguration, BlockLayout::ColumnMajor>() && ok;
   ok = TestSGBSRAndGeneric<HostKernelConfiguration>() && ok;
#ifdef GENDIL_USE_DEVICE
   using DevicePolicy = DeviceKernelConfiguration<ThreadBlockLayout<32>,1>;
   ok = TestDense<DevicePolicy>() && ok;
   ok = TestBSR<DevicePolicy, BlockLayout::RowMajor>() && ok;
   ok = TestBSR<DevicePolicy, BlockLayout::ColumnMajor>() && ok;
   ok = TestSGBSRAndGeneric<DevicePolicy>() && ok;
#endif
   return ok ? 0 : 1;
}
