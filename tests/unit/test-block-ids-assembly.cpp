// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#include <gendil/gendil.hpp>
#include <gendil/FiniteElementMethod/MatrixAssembly/blockids.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>

namespace block_ids_assembly_test {
using namespace gendil;

template<class Matrix>
bool CheckMatrix(const Matrix& matrix, const std::array<Real, 16>& expected)
{
   if (GetInputSize(matrix) != 4 || GetOutputSize(matrix) != 4) return false;
   Vector x(4), y(4);
   for (GlobalIndex col = 0; col < 4; ++col)
   {
      auto* input = x.WriteHostData();
      std::fill(input, input + 4, Real{0});
      input[col] = 1;
      y = 37;
      Apply(matrix, x, y);
      const auto* output = y.ReadHostData();
      for (GlobalIndex row = 0; row < 4; ++row)
      {
         const Real value = expected[4 * row + col];
         if (!std::isfinite(output[row]) ||
             std::abs(output[row] - value) > Real{128} *
                std::numeric_limits<Real>::epsilon() * std::max(Real{1}, std::abs(value)))
         {
            std::cerr << "Block-selected matrix entry (" << row << ',' << col
                      << ") is " << output[row] << ", expected " << value << '\n';
            return false;
         }
      }
   }
   return true;
}

template<class Policy>
bool Run()
{
   const Cartesian1DMesh mesh(3, 1);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeHomogeneousVectorFiniteElement<2>(
         MakeLobattoFiniteElement(FiniteElementOrders<1>{})));
   const VectorTrialSpace<"u"> u;
   const VectorTestSpace<"v"> v;
   const auto coupling = MakeMatrixCoefficient<"coupling">(
      [] GENDIL_HOST_DEVICE ()
      { return std::array<std::array<Real, 2>, 2>{{{2, 3}, {5, 7}}}; });
   const auto form = integrate(Cells<"mesh">{}, dot(coupling * u, v));
   const auto context = MakeWeakFormContext(
      MakeTrialField<"u">(space),
      MakeTestField<"v">(space),
      MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<3>{});
   auto nodes = MakeNodalBlockIds<Policy>(space);
   auto elements = MakeElementBlockIds<Policy>(space);
   using enum MatrixAssemblyType;
   auto [full, nodal, element, streamed] = AssembleSparseMatrices<Policy>(
      form,
      context,
      rule,
      Outputs(
         Output<CSR>(),
         Output<CSR>(BlockDiagonalSelection{nodes}),
         Output<CSR>(BlockDiagonalSelection{elements}),
         Output<CSC>(BlockDiagonalSelection{nodes}, ViaRawCOO{})));
   // On a length-three P1 cell, the scalar mass is [[1,1/2],[1/2,1]].
   // Tensoring with the nonsymmetric coupling distinguishes both component
   // directions; the expected entries do not use returned labels or FE code.
   const std::array<Real, 16> mass{
      2, 1, 3, Real{1.5},
      1, 2, Real{1.5}, 3,
      5, Real{2.5}, 7, Real{3.5},
      Real{2.5}, 5, Real{3.5}, 7};
   const std::array<Real, 16> node_blocks{
      2, 0, 3, 0,
      0, 2, 0, 3,
      5, 0, 7, 0,
      0, 5, 0, 7};
   return CheckMatrix(full, mass) && CheckMatrix(nodal, node_blocks) &&
      CheckMatrix(element, mass) && CheckMatrix(streamed, node_blocks);
}
} // namespace block_ids_assembly_test

int main()
{
   bool ok = block_ids_assembly_test::Run<gendil::SerialKernelConfiguration>();
#ifdef GENDIL_USE_DEVICE
   using DevicePolicy = gendil::DeviceKernelConfiguration<gendil::ThreadBlockLayout<32>, 1>;
   ok = block_ids_assembly_test::Run<DevicePolicy>() && ok;
#endif
   return ok ? 0 : 1;
}
