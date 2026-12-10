// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#include <gendil/FiniteElementMethod/MatrixFreeOperators/dirichletrhs.hpp>
#include <gendil/FiniteElementMethod/FiniteElements/lagrangefiniteelement.hpp>
#include <gendil/FiniteElementMethod/WeakForm/weakform.hpp>
#include <gendil/Meshes/MeshDataStructures/CartesianMesh/cartesianndmesh.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>

#ifndef GENDIL_DIRICHLET_RHS_REJECT_CASE
#define GENDIL_DIRICHLET_RHS_REJECT_CASE 0
#endif

using namespace gendil;

int main()
{
   CartesianMesh<1> mesh({2}, {2.}, {0.}, false);
   const auto fe = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   const auto space = MakeFiniteElementSpace(mesh, fe);
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const Cells<"mesh"> cells;
   const auto linear = integrate(cells, u*v) +
      integrate(InteriorFacets<"mesh">{}, jump(u)*jump(v));
   const std::array<GlobalIndex, 1> ids{1};
   const auto essential = MakeEssentialDofs(2, ids);
   Vector b(2), g(2), bc(2);
   b.WriteHostData()[0] = 5;
   b.WriteHostData()[1] = 7;
   g.WriteHostData()[0] = std::numeric_limits<Real>::quiet_NaN();
   g.WriteHostData()[1] = 3;

#if GENDIL_DIRICHLET_RHS_REJECT_CASE == 0
   // P0 cell mass contributes I; the one interior jump term contributes
   // [[1,-1],[-1,1]]. Thus A=[[2,-1],[-1,2]] and b_c=[8,3].
   UpdateDirichletRhs<SerialKernelConfiguration>(essential, linear, context, rule, b, g, bc);
   const auto* values = bc.ReadHostData();
   if (!std::isfinite(values[0]) || std::abs(values[0]-8) > 1.e-12 || values[1] != 3)
   {
      std::cerr << "Linear weak-form RHS lifting differs from the P0 oracle.\n";
      return 1;
   }
   const auto affine = linear + integrate(cells, ScaleExpr{Real{2}}*v);
   UpdateDirichletRhs<SerialKernelConfiguration>(essential, lhs(affine), context, rule, b, g, bc);
   values = bc.ReadHostData();
   if (!std::isfinite(values[0]) || std::abs(values[0]-8) > 1.e-12 || values[1] != 3)
   {
      std::cerr << "Explicit lhs extraction changed the Dirichlet lifting.\n";
      return 1;
   }
   return 0;
#elif GENDIL_DIRICHLET_RHS_REJECT_CASE == 1
   const auto form = integrate(cells, (u+ScaleExpr{Real{2}})*v);
#elif GENDIL_DIRICHLET_RHS_REJECT_CASE == 2
   const auto form = integrate(cells, u*u*v);
#elif GENDIL_DIRICHLET_RHS_REJECT_CASE == 3
   const auto form = integrate(BoundaryFacets<"mesh">{}, (u+ScaleExpr{Real{2}})*v);
#elif GENDIL_DIRICHLET_RHS_REJECT_CASE == 4
   const auto coefficient = MakeCoefficient<"active", FieldValue<"u">>(
      [] GENDIL_HOST_DEVICE (Real x) { return x; });
   const auto form = integrate(cells, coefficient*v) + integrate(cells, u*v);
#elif GENDIL_DIRICHLET_RHS_REJECT_CASE == 5
   const auto form = linear + integrate(cells, ScaleExpr{Real{2}}*v);
#endif

#if GENDIL_DIRICHLET_RHS_REJECT_CASE != 0
   UpdateDirichletRhs<SerialKernelConfiguration>(essential, form, context, rule, b, g, bc);
   return 0;
#endif
}
