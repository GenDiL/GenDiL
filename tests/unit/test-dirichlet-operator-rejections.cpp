// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file
 * @brief Check semantic admission of the linear and residual Dirichlet APIs.
 * @c GENDIL_DIRICHLET_OPERATOR_REJECT_CASE selects an expected compiler error.
 * The default executable is a positive control using a linear weak-form map.
 */
#include <gendil/gendil.hpp>
#include <array>

#ifndef GENDIL_DIRICHLET_OPERATOR_REJECT_CASE
#define GENDIL_DIRICHLET_OPERATOR_REJECT_CASE 0
#endif

struct UnclassifiedMap
{
   size_t InputSize() const { return 1; }
   size_t OutputSize() const { return 1; }
   void operator()(const gendil::Vector&, gendil::Vector& y) const { y = 0; }
   void ApplyAdd(const gendil::Vector&, gendil::Vector&) const {}
};

int main()
{
   using namespace gendil;
   using Policy = SerialKernelConfiguration;
   const std::array<GlobalIndex, 1> indices{0};
   const auto essential = MakeEssentialDofs(1, indices);
   Vector g(1), x(1), y(1);
   g = 2; x = 3; y = 17;
#if GENDIL_DIRICHLET_OPERATOR_REJECT_CASE == 1
   (void)MakeDirichletOperator<Policy>(essential, UnclassifiedMap{});
#elif GENDIL_DIRICHLET_OPERATOR_REJECT_CASE == 4
   auto matrix = MakeCSRMatrix<Real, GlobalIndex, HostCSRBackend<>>(1, 1, 0);
   (void)MakeDirichletResidualOperator<Policy>(essential, matrix, g);
#else
   const Cartesian1DMesh mesh(1, 1);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeLegendreFiniteElement(FiniteElementOrders<0>{}));
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const Cells<"mesh"> cells;
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<1>{});
#if GENDIL_DIRICHLET_OPERATOR_REJECT_CASE == 2
   const auto form = integrate(cells, (u + ScaleExpr{Real{1}}) * v);
#elif GENDIL_DIRICHLET_OPERATOR_REJECT_CASE == 3
   const auto form = integrate(cells, u * u * v);
#elif GENDIL_DIRICHLET_OPERATOR_REJECT_CASE == 6
   const auto form = integrate(cells, v);
#else
   const auto form = integrate(cells, u * v);
#endif
   auto original = MakeWeakFormResidualOperator<Policy>(form, context, rule);
#if GENDIL_DIRICHLET_OPERATOR_REJECT_CASE == 5
   const auto coefficient = MakeCoefficient<"g">([] GENDIL_HOST_DEVICE () { return Real{2}; });
   (void)MakeDirichletResidualOperator<Policy>(essential, original, coefficient);
#elif GENDIL_DIRICHLET_OPERATOR_REJECT_CASE == 6
   (void)MakeDirichletResidualOperator<Policy>(essential, original, g);
#elif GENDIL_DIRICHLET_OPERATOR_REJECT_CASE == 7
   (void)MakeDirichletOperator<Policy>(MakeEssentialDofs(1, indices), original);
#elif GENDIL_DIRICHLET_OPERATOR_REJECT_CASE == 8
   (void)MakeDirichletResidualOperator<Policy>(MakeEssentialDofs(1, indices), original, g);
#else
   auto constrained = MakeDirichletOperator<Policy>(essential, original);
   Apply(constrained, x, y);
   if (ReadHostVector(y)[0] != 3) return 1;
#endif
#endif
   return 0;
}
