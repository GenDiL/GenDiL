// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file
 * @brief Exercise admission and dimension diagnostics for piecewise maps.
 *
 * @c GENDIL_PIECEWISE_REJECT_CASE selects a compile-time rejection. Without it,
 * a command-line mode selects a runtime extent mismatch; CTest checks failure
 * and the intended diagnostic. The no-mode control constructs and applies a
 * valid map and returns zero on the expected result.
 */

#include <gendil/gendil.hpp>
#include <string_view>
#include <tuple>

#ifndef GENDIL_PIECEWISE_REJECT_CASE
#define GENDIL_PIECEWISE_REJECT_CASE 0
#endif

namespace piecewise_rejection_test {
using namespace gendil;

struct SizedMap
{
   size_t rows = 2, cols = 3;
   size_t InputSize() const { return cols; }
   size_t OutputSize() const { return rows; }
   void operator()(const Vector&, Vector& y) const { y = 0; }
   void ApplyAdd(const Vector&, Vector&) const {}
};
struct KnownLinear : SizedMap {};
} // namespace piecewise_rejection_test

namespace gendil {
template<>
struct linear_map_traits<piecewise_rejection_test::KnownLinear> : std::true_type {};
} // namespace gendil

int main(int argc, char** argv)
{
   using namespace gendil;
   using namespace piecewise_rejection_test;
#if GENDIL_PIECEWISE_REJECT_CASE == 1
   (void)MakePiecewiseMatrix(std::tuple{SizedMap{}});
#elif GENDIL_PIECEWISE_REJECT_CASE == 5
   (void)MakePiecewiseVectorMap(std::tuple{});
#elif GENDIL_PIECEWISE_REJECT_CASE == 6
   (void)MakePiecewiseMatrix(std::tuple{MakePiecewiseVectorMap(std::tuple{SizedMap{}})});
#elif GENDIL_PIECEWISE_REJECT_CASE != 0
   const Cartesian1DMesh mesh(1, 1);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeLegendreFiniteElement(FiniteElementOrders<0>{}));
   const TrialSpace<"u"> u;
   const TestSpace<"v"> v;
   const Cells<"mesh"> cells;
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<1>{});
#if GENDIL_PIECEWISE_REJECT_CASE == 2
   const auto form = integrate(cells, u * u * v);
#elif GENDIL_PIECEWISE_REJECT_CASE == 3
   const auto form = integrate(cells, (u + ScaleExpr{Real{1}}) * v);
#elif GENDIL_PIECEWISE_REJECT_CASE == 4
   const auto callback = MakeCoefficient<"opaque", FieldValue<"u">>(
      [] GENDIL_HOST_DEVICE (Real value) { return value; });
   const auto form = integrate(cells, callback * v) + integrate(cells, u * v);
#else
#error Unknown piecewise rejection case
#endif
   (void)MakePiecewiseMatrix(std::tuple{
      MakeWeakFormResidualOperator<SerialKernelConfiguration>(form, context, rule)});
#else
   const std::string_view mode = argc > 1 ? argv[1] : "";
   SizedMap first, second;
   if (mode == "pieces")
   {
      second.rows = 3;
      (void)MakePiecewiseVectorMap(std::tie(first, second));
   }
   else if (mode == "matrix-pieces")
   {
      KnownLinear a, b;
      b.cols = 4;
      (void)MakePiecewiseMatrix(std::tie(a, b));
   }
   else
   {
      auto map = MakePiecewiseVectorMap(std::tie(first, second));
      Vector x(mode == "input" ? 4 : 3), y(mode == "output" ? 3 : 2);
      x = 1;
      y = 23;
      if (mode == "changed-piece") second.rows = 3;
      Apply(map, x, y);
      if (mode.empty())
      {
         const auto* data = y.ReadHostData();
         return data[0] == 0 && data[1] == 0 ? 0 : 1;
      }
   }
#endif
   return 0;
}
