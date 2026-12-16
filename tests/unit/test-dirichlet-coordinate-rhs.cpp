// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#include <gendil/gendil.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string_view>

#ifndef GENDIL_COORDINATE_RHS_REJECT_CASE
#define GENDIL_COORDINATE_RHS_REJECT_CASE 0
#endif

namespace coordinate_rhs_test {
using namespace gendil;

bool Check(bool condition, const char* message)
{
   if (!condition) std::cerr << message << '\n';
   return condition;
}
template<class V, size_t N>
bool Expect(const V& vector, const std::array<Real, N>& expected, const char* message)
{
   bool ok = Check(GetVectorSize(vector) == N, "Coordinate RHS extent changed.");
   if (!ok) return false;
   const auto* values = ReadHostVector(vector);
   for (size_t i = 0; i < N; ++i)
      ok = Check(std::isfinite(values[i]) && std::abs(values[i] - expected[i]) <=
         Real{128} * std::numeric_limits<Real>::epsilon() *
         std::max(Real{1}, std::abs(expected[i])), message) && ok;
   return ok;
}

template<class Policy>
HostDevicePointer<Real> CounterPointer(SyncHostDeviceArray<Real>& counter)
{
   HostDevicePointer<Real> pointer{};
#ifdef GENDIL_USE_DEVICE
   if constexpr (is_device_configuration_v<Policy>) pointer.device_pointer = ReadWriteDevice(counter);
   else
#endif
      pointer.host_pointer = ReadWriteHost(counter);
   return pointer;
}

struct BoundaryData
{
   HostDevicePointer<Real> calls;
   Real scale = 1;
   bool boundary_only = true;
   GENDIL_HOST_DEVICE Real operator()(const std::array<Real, 1>& x) const
   {
      AtomicAddInPlace(calls[0], Real{1});
      if (boundary_only && x[0] != Real{2})
         return std::numeric_limits<Real>::quiet_NaN();
      return scale * (x[0] * x[0] + 1);
   }
};
struct Direction
{
   GENDIL_HOST_DEVICE std::array<Real, 1> operator()() const { return {3}; }
};
struct VectorData
{
   GENDIL_HOST_DEVICE std::array<Real, 2> operator()(const std::array<Real, 1>& x) const
   { return {x[0] * x[0] + 1, 2 * x[0] - 1}; }
};

template<class Policy>
bool TestScalar(const std::string_view mode)
{
   // One physical element [2,5], with endpoint nodes and interior Gauss points.
   const CartesianMesh<1> mesh({1}, {3.}, {2.}, false);
   const auto space = MakeFiniteElementSpace(mesh, MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const auto velocity = MakeVectorCoefficient<"velocity">(Direction{});
   const auto form = integrate(Cells<"mesh">{}, (Real{2} * u + dot(velocity, grad(u))) * v);
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<3>{});
   const std::array<GlobalIndex, 1> ids{0};
   auto essential = MakeEssentialDofs(2, ids);
   auto calls = MakeSyncHostDeviceArray<Real>(GlobalIndex{1});
   WriteHost(calls)[0] = 0;
   const auto g = MakeCoefficient<"boundary", PhysicalCoordinates>(
      BoundaryData{CounterPointer<Policy>(calls), 1, true});
   Vector b(2), output_owner(4);
   WriteHostVector(b)[0] = 7; WriteHostVector(b)[1] = 11;
   auto output_data = WriteKernelVector<is_device_configuration_v<Policy>>(output_owner);
   KernelLoop<is_device_configuration_v<Policy>>(GlobalIndex{4},
      [=] GENDIL_HOST_DEVICE (GlobalIndex i) mutable { output_data[i] = Real{90} + i; });
   auto output = MakeVectorView(output_owner, size_t{1}, size_t{2});
   if (mode == "rhs-extent")
   {
      Vector wrong_b(1);
      UpdateDirichletRhs<Policy>(essential, form, context, rule, wrong_b, g, output);
      return false;
   }
   if (mode == "operator-extent")
   {
      const auto wrong_essential = MakeEssentialDofs(3, ids);
      Vector wrong_b(3), wrong_output(3);
      UpdateDirichletRhs<Policy>(wrong_essential, form, context, rule, wrong_b, g, wrong_output);
      return false;
   }
   UpdateDirichletRhs<Policy>(essential, form, context, rule, b, g, output);
   // Exact integration: A=[[1/2,5/2],[-1/2,7/2]], g_bar=[5,0].
   bool ok = Expect(output_owner, std::array<Real, 4>{90, 5, Real{27}/2, 93},
      "Coordinate lifting differs from the independent nonsymmetric P1 reference.");
   ok = Check(ReadHost(calls)[0] == 1, "Coordinate lifting evaluated a free node.") && ok;
   ok = Expect(b, std::array<Real, 2>{7, 11}, "Coordinate lifting changed its source RHS.") && ok;

   Vector explicit_g(2), explicit_output(2);
   WriteHostVector(explicit_g)[0] = 5;
   WriteHostVector(explicit_g)[1] = std::numeric_limits<Real>::quiet_NaN();
   UpdateDirichletRhs<Policy>(essential, form, context, rule, b, explicit_g, explicit_output);
   ok = Expect(explicit_output, std::array<Real, 2>{5, Real{27}/2},
      "Vector and coordinate lifting disagree.") && ok;

   const auto nodal_g = MakeCoefficient<"nodal", ElementIndex,
      ReferenceCoordinates, JacobianDeterminant, PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (GlobalIndex e, const Point<1>& reference,
         Real det, const std::array<Real, 1>& x)
      { return x[0] + det + 5 * reference[0] + Real(e); });
   UpdateDirichletRhs<Policy>(essential, form, context, rule, b, nodal_g, output);
   // At constrained x=2: element=0, reference=0, det(J)=3, so g_0=5.
   ok = Expect(output, std::array<Real, 2>{5, Real{27}/2},
      "Nodal-input coefficient lifting differs from the independent P1 reference.") && ok;

   const Real time = Real{7}/2;
   const auto constant_g = MakeCoefficient<"constant">(
      [time] GENDIL_HOST_DEVICE () { return -time + 1; });
   UpdateDirichletRhs<Policy>(essential, form, context, rule, b, constant_g, output);
   ok = Expect(output, std::array<Real, 2>{Real{-5}/2, Real{39}/4},
      "An input-free coefficient did not produce the prescribed constant lifting.") && ok;

   WriteHost(calls)[0] = 0;
   const auto changed_g = MakeCoefficient<"boundary", PhysicalCoordinates>(
      BoundaryData{CounterPointer<Policy>(calls), -2, true});
   UpdateDirichletRhs<Policy>(essential, form, context, rule, b, changed_g, output);
   ok = Expect(output_owner, std::array<Real, 4>{90, -10, 6, 93},
      "Repeated coordinate lifting failed to overwrite its output.") && ok;
   ok = Check(ReadHost(calls)[0] == 1, "Repeated coordinate lifting changed callback coverage.") && ok;

   WriteHost(calls)[0] = 0;
   const auto unused_g = MakeCoefficient<"boundary", PhysicalCoordinates>(
      BoundaryData{CounterPointer<Policy>(calls), 1, true});
   const auto none = MakeEssentialDofs(2, {});
   UpdateDirichletRhs<Policy>(none, form, context, rule, b, unused_g, output);
   ok = Expect(output, std::array<Real, 2>{7, 11}, "Empty essential set did not copy b.") && ok;
   ok = Check(ReadHost(calls)[0] == 0, "Empty essential set invoked the coordinate callback.") && ok;

   const std::array<GlobalIndex, 2> all_ids{0, 1};
   const auto all = MakeEssentialDofs(2, all_ids);
   WriteHost(calls)[0] = 0;
   const auto all_g = MakeCoefficient<"boundary", PhysicalCoordinates>(
      BoundaryData{CounterPointer<Policy>(calls), 1, false});
   Vector uninitialized_b(2);
   UpdateDirichletRhs<Policy>(all, form, context, rule, uninitialized_b, all_g, output);
   ok = Expect(output, std::array<Real, 2>{5, 26}, "Full constraints did not copy nodal data.") && ok;

   const auto affine = form + integrate(Cells<"mesh">{}, ScaleExpr{Real{2}} * v);
   UpdateDirichletRhs<Policy>(essential, lhs(affine), context, rule, b, all_g, output);
   ok = Expect(output, std::array<Real, 2>{5, Real{27}/2}, "Explicit lhs extraction changed lifting.") && ok;

   // Several named inputs still work with explicit algebraic prescribed values.
   const TrialSpace<"w"> w;
   const auto coupled = integrate(Cells<"mesh">{}, (u + w) * v);
   const auto coupled_context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTrialField<"w">(space), MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   UpdateDirichletRhs<Policy>(essential, coupled, coupled_context, rule, b, explicit_g, output);
   ok = Expect(output, std::array<Real, 2>{5, 6}, "Vector lifting rejected or changed coupled inputs.") && ok;
   return ok;
}

template<class Policy>
bool TestVector()
{
   const CartesianMesh<1> mesh({1}, {3.}, {2.}, false);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeHomogeneousVectorFiniteElement<2>(MakeLobattoFiniteElement(FiniteElementOrders<1>{})));
   const TrialSpace<"u", FieldShape::Vector> u;
   const TestSpace<"v", FieldShape::Vector> v;
   const auto form = integrate(Cells<"mesh">{}, dot(u, v));
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<3>{});
   const auto g = MakeVectorCoefficient<"boundary", PhysicalCoordinates>(VectorData{});
   const std::array<GlobalIndex, 2> ids{0, 3};
   const auto essential = MakeEssentialDofs(4, ids);
   Vector b(4), output(4);
   auto* values = WriteHostVector(b);
   values[0] = 7; values[1] = 11; values[2] = 13; values[3] = 17;
   UpdateDirichletRhs<Policy>(essential, form, context, rule, b, g, output);
   // Two component-major blocks [[1,1/2],[1/2,1]], g_C=[5,9].
   bool ok = Expect(output, std::array<Real, 4>{5, Real{17}/2, Real{17}/2, 9},
      "Vector coordinate lifting used the wrong component or node.");
   const auto nodal_g = MakeVectorCoefficient<"nodal-vector",
      JacobianDeterminant, ReferenceCoordinates>(
      [] GENDIL_HOST_DEVICE (Real det, const Point<1>& reference)
      { return std::array<Real, 2>{det + 2, 2 * det + 3 * reference[0]}; });
   UpdateDirichletRhs<Policy>(essential, form, context, rule, b, nodal_g, output);
   return Expect(output, std::array<Real, 4>{5, Real{17}/2, Real{17}/2, 9},
      "Vector nodal-input lifting used the wrong component or reference node.") && ok;
}
} // namespace coordinate_rhs_test

int main(int argc, char** argv)
{
   using namespace coordinate_rhs_test;
#if GENDIL_COORDINATE_RHS_REJECT_CASE == 0
   const std::string_view mode = argc > 1 ? argv[1] : "";
   bool ok = TestScalar<SerialKernelConfiguration>(mode);
   ok = TestVector<SerialKernelConfiguration>() && ok;
#ifdef GENDIL_USE_DEVICE
   using DevicePolicy = DeviceKernelConfiguration<ThreadBlockLayout<32>, 1>;
   ok = TestScalar<DevicePolicy>("") && ok;
   ok = TestVector<DevicePolicy>() && ok;
#endif
   return ok ? 0 : 1;
#else
   const CartesianMesh<1> mesh({1}, {3.}, {2.}, false);
   const auto space = MakeFiniteElementSpace(mesh, MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const TrialSpace<"w"> w;
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space), MakeTrialField<"w">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<3>{});
   const std::array<GlobalIndex, 1> ids{0};
   const auto essential = MakeEssentialDofs(2, ids);
   Vector b(2), output(2);
   struct Data { GENDIL_HOST_DEVICE Real operator()(const std::array<Real, 1>& x) const { return x[0]; } };
#if GENDIL_COORDINATE_RHS_REJECT_CASE == 6
   const auto g = MakeCoefficient<"g", FieldValue<"u">>(
      [] GENDIL_HOST_DEVICE (Real value) { return value; });
#else
   const auto g = MakeCoefficient<"g", PhysicalCoordinates>(Data{});
#endif
#if GENDIL_COORDINATE_RHS_REJECT_CASE == 1
   const auto form = integrate(Cells<"mesh">{}, (u + ScaleExpr{Real{1}}) * v);
#elif GENDIL_COORDINATE_RHS_REJECT_CASE == 2
   const auto form = integrate(Cells<"mesh">{}, u * u * v);
#elif GENDIL_COORDINATE_RHS_REJECT_CASE == 3
   const auto form = integrate(Cells<"mesh">{}, (u + w) * v);
#elif GENDIL_COORDINATE_RHS_REJECT_CASE == 4
   const auto active = MakeCoefficient<"active", FieldValue<"u">>(
      [] GENDIL_HOST_DEVICE (Real x) { return x; });
   const auto form = integrate(Cells<"mesh">{}, active * v + u * v);
#elif GENDIL_COORDINATE_RHS_REJECT_CASE == 5
   const auto form = integrate(Cells<"mesh">{}, ScaleExpr{Real{1}} * v);
#elif GENDIL_COORDINATE_RHS_REJECT_CASE == 6
   const auto form = integrate(Cells<"mesh">{}, u * v);
#else
#error Unknown coordinate RHS rejection case
#endif
   UpdateDirichletRhs<SerialKernelConfiguration>(essential, form, context, rule, b, g, output);
#endif
}
