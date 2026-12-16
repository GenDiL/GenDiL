// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file
 * @brief Verify prescribed-value residuals with independent P1 integrals.
 *
 * @ref gendil::MakeDirichletResidualOperator must substitute prescribed values
 * before nonlinear evaluation, then write one constraint equation per global
 * DoF. The executable checks shared nodes, linear/affine residuals, nodal data,
 * borrowing, ownership, replacement/addition, and vector extent diagnostics.
 */

#include <gendil/gendil.hpp>
#include <gendil/FiniteElementMethod/MatrixFreeOperators/dirichletresidualoperator.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string_view>
#include <type_traits>

namespace dirichlet_residual_test {
using namespace gendil;

bool Check(bool ok, const char* message)
{
   if (!ok) std::cerr << message << '\n';
   return ok;
}

template<class V, size_t N>
bool Expect(const V& vector, const std::array<Real,N>& expected, const char* message)
{
   if (!Check(GetVectorSize(vector) == N, "Dirichlet residual extent changed.")) return false;
   const auto* actual = ReadHostVector(vector);
   bool ok = true;
   for (size_t i = 0; i < N; ++i)
   {
      const bool equal = std::isfinite(actual[i]) && std::isfinite(expected[i]) &&
         std::abs(actual[i] - expected[i]) <= Real{256} * std::numeric_limits<Real>::epsilon() *
            std::max(Real{1},std::abs(expected[i]));
      if (!equal) std::cerr << message << " [" << i << "]: " << actual[i] << " != " << expected[i] << '\n';
      ok = equal && ok;
   }
   return ok;
}

template<class V, size_t N>
void Set(V& vector, const std::array<Real,N>& values)
{
   auto* output = WriteHostVector(vector);
   std::copy(values.begin(),values.end(),output);
}

template<class Policy>
bool TestSharedNonlinear(const std::string_view mode = {})
{
   [[maybe_unused]] constexpr bool device = is_device_configuration_v<Policy>;
   // Two length-two cells share their middle endpoint. The residual integrates
   // (u^2-1)*v exactly with two Gauss points. For local endpoints (a,b), the
   // left entry is L*(a^2/4+a*b/6+b^2/12-1/2), with a and b swapped on the right.
   const Cartesian1DMesh mesh(2,2);
   auto metadata = MakeSyncHostDeviceArray<int>(GlobalIndex{4});
   auto* ids = WriteHost(metadata);
   ids[0]=0; ids[1]=1; ids[2]=1; ids[3]=2;
   HostDevicePointer<const int> pointer{};
   pointer.host_pointer = ReadHost(metadata);
#ifdef GENDIL_USE_DEVICE
   if constexpr (device) pointer.device_pointer = ReadDevice(metadata);
#endif
   const auto space = MakeFiniteElementSpace(mesh,
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}),
      IndirectH1RestrictionSpecification{pointer,3});
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto form = integrate(Cells<"mesh">{}, (u*u-ScaleExpr{Real{1}})*v);
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   auto original = MakeWeakFormResidualOperator<Policy>(form,context,rule);
   const auto essential = MakeEssentialDofs(3,std::array<GlobalIndex,2>{1,1});
   Vector prescribed(mode == "prescribed-extent" ? 2 : 3);
   if (mode != "prescribed-extent")
      Set(prescribed,std::array<Real,3>{std::numeric_limits<Real>::quiet_NaN(),2,
         std::numeric_limits<Real>::quiet_NaN()});
   auto constrained = MakeDirichletResidualOperator<Policy>(essential,original,prescribed);
   static_assert(VectorMap<decltype(constrained),Vector,Vector>);
   static_assert(!is_linear_map_v<decltype(constrained)>);
   static_assert(!std::is_copy_constructible_v<decltype(constrained)>);
   static_assert(std::is_move_constructible_v<decltype(constrained)>);
   Vector x_owner(5), y_owner(5);
   x_owner=31; y_owner=37;
   auto x = MakeVectorView(x_owner,size_t{1},size_t{3});
   auto y = MakeVectorView(y_owner,size_t{1},size_t{3});
   Set(x,std::array<Real,3>{3,99,-1});
   if (mode == "input-extent")
   {
      Vector bad(2); bad=0;
      Apply(constrained,bad,y);
      return false;
   }
   if (mode == "output-extent")
   {
      Vector bad(2);
      Apply(constrained,x,bad);
      return false;
   }
   if (mode == "changed-prescribed") prescribed = Vector(2);
   Apply(constrained,x,y);
   bool ok = Expect(y_owner,std::array<Real,5>{37,Real{37}/6,97,Real{-1}/2,37},
      "Shared nonlinear prescribed-value residual");
   Set(y,std::array<Real,3>{-7,11,13});
   ApplyAdd(constrained,x,y);
   ok = Expect(y,std::array<Real,3>{Real{-5}/6,108,Real{25}/2},
      "Nonlinear additive residual") && ok;
   auto moved = std::move(constrained);
   ReadWriteHostVector(prescribed)[1] = -2;
   Apply(moved,x,y);
   ok = Expect(y,std::array<Real,3>{Real{13}/6,101,Real{5}/6},
      "Borrowed prescribed-value update") && ok;
   auto nodal = MakeCoefficient<"boundary",PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real,1>& coordinate)
      { return coordinate[0]; });
   InterpolateEssentialValues<Policy>(essential,space,nodal,prescribed);
   Apply(moved,x,y);
   ok = Expect(y,std::array<Real,3>{Real{37}/6,97,Real{-1}/2},
      "Interpolated nodal values in residual") && ok;

   Vector owned_values(3);
   Set(owned_values,std::array<Real,3>{19,2,23});
   auto owning = MakeDirichletResidualOperator<Policy>(essential,
      MakeWeakFormResidualOperator<Policy>(form,context,rule),std::move(owned_values));
   auto owning_moved = std::move(owning);
   Apply(owning_moved,x,y);
   ok = Expect(y,std::array<Real,3>{Real{37}/6,97,Real{-1}/2},
      "Moved owning residual") && ok;

   const auto all = MakeEssentialDofs(3,std::array<GlobalIndex,3>{0,1,2});
   Set(prescribed,std::array<Real,3>{1,2,3});
   auto full = MakeDirichletResidualOperator<Policy>(all,original,prescribed);
   Apply(full,x,y);
   ok = Expect(y,std::array<Real,3>{2,97,-4},"All-constrained residual") && ok;
   ApplyAdd(full,x,y);
   ok = Expect(y,std::array<Real,3>{4,194,-8},"All-constrained residual addition") && ok;

   // Empty constraints must neither inspect uninitialized g nor substitute it.
   const auto none = MakeEssentialDofs(3,{});
   Vector unused_prescribed(3);
   auto unmodified = MakeDirichletResidualOperator<Policy>(none,original,unused_prescribed);
   Set(x,std::array<Real,3>{3,2,-1});
   Apply(unmodified,x,y);
   ok = Expect(y,std::array<Real,3>{Real{37}/6,5,Real{-1}/2},
      "Empty-set nonlinear residual") && ok;
   ok = Expect(x_owner,std::array<Real,5>{31,3,2,-1,31},"Residual changed guarded input") && ok;
   return ok;
}

template<class Policy>
bool TestLinearAndAffine()
{
   // One length-three P1 cell has M=[[1,1/2],[1/2,1]]. A constant source 2
   // contributes load [3,3], independently of the operator's quadrature path.
   const Cartesian1DMesh mesh(3,1,2);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto form = integrate(Cells<"mesh">{},u*v);
   const auto affine = integrate(Cells<"mesh">{},(u-ScaleExpr{Real{2}})*v);
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space),MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   const auto essential = MakeEssentialDofs(2,std::array<GlobalIndex,1>{0});
   Vector prescribed(2), x(2), y(2), bc(2), b(2);
   Set(prescribed,std::array<Real,2>{5,std::numeric_limits<Real>::quiet_NaN()});
   Set(x,std::array<Real,2>{7,-4});
   auto linear_original = MakeWeakFormResidualOperator<Policy>(form,context,rule);
   auto affine_original = MakeWeakFormResidualOperator<Policy>(affine,context,rule);
   auto linear = MakeDirichletResidualOperator<Policy>(essential,linear_original,prescribed);
   auto residual = MakeDirichletResidualOperator<Policy>(essential,affine_original,prescribed);
   static_assert(!is_linear_map_v<decltype(linear)>);
   Apply(linear,x,y);
   bool ok = Expect(y,std::array<Real,2>{2,Real{-3}/2},"Linear prescribed-value residual");
   Apply(residual,x,y);
   ok = Expect(y,std::array<Real,2>{2,Real{-9}/2},"Affine prescribed-value residual") && ok;
   auto constrained = MakeDirichletOperator<Policy>(essential,linear_original);
   Set(b,std::array<Real,2>{3,3});
   UpdateDirichletRhs<Policy>(essential,linear_original,b,prescribed,bc);
   ok = Expect(bc,std::array<Real,2>{5,Real{1}/2},"Affine equation lifted RHS") && ok;
   Apply(constrained,x,y);
   Axpy<is_device_configuration_v<Policy>>(Real{-1},bc,y);
   if constexpr (is_device_configuration_v<Policy>) { GENDIL_DEVICE_SYNC; }
   ok = Expect(y,std::array<Real,2>{2,Real{-9}/2},"Linear system and affine residual parity") && ok;
   return ok;
}
} // namespace dirichlet_residual_test

int main(int argc,char** argv)
{
   using namespace dirichlet_residual_test;
   const std::string_view mode = argc > 1 ? argv[1] : "";
   bool ok = TestSharedNonlinear<HostKernelConfiguration>(mode);
   ok = TestLinearAndAffine<HostKernelConfiguration>() && ok;
#ifdef GENDIL_USE_DEVICE
   using DevicePolicy = DeviceKernelConfiguration<ThreadBlockLayout<32>,1>;
   ok = TestSharedNonlinear<DevicePolicy>() && ok;
   ok = TestLinearAndAffine<DevicePolicy>() && ok;
#endif
   return ok ? 0 : 1;
}
