// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file
 * @brief Check sums of vector maps and the linear-only matrix interface.
 *
 * The executable takes no arguments. Small polynomial maps and independently
 * integrated P1 mass entries supply expected results for @ref gendil::PiecewiseVectorMap
 * and @ref gendil::PiecewiseMatrix. Checks include nonlinear and affine values,
 * rectangular numbering with gaps, replacement/addition, borrowed and moved
 * storage, nested sums, and conservative weak-form linearity. Failures are
 * reported on standard error; success returns zero.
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

namespace piecewise_vector_map_test {
using namespace gendil;

struct LinearTerm
{
   Real scale = 1;
   LinearTerm() = default;
   LinearTerm(const LinearTerm&) = delete;
   LinearTerm(LinearTerm&&) = default;
   size_t InputSize() const { return 3; }
   size_t OutputSize() const { return 2; }

   template<class X, class Y>
   void operator()(const X& x, Y& y) const
   {
      const auto* input = ReadHostVector(x);
      auto* output = WriteHostVector(y);
      output[0] = scale * (2 * input[0] - input[1] + 3 * input[2]);
      output[1] = scale * (-input[0] + 4 * input[1] + 2 * input[2]);
   }
   template<class X, class Y>
   void ApplyAdd(const X& x, Y& y) const
   {
      const auto* input = ReadHostVector(x);
      auto* output = ReadWriteHostVector(y);
      output[0] += scale * (2 * input[0] - input[1] + 3 * input[2]);
      output[1] += scale * (-input[0] + 4 * input[1] + 2 * input[2]);
   }
};

struct NonlinearTerm
{
   size_t InputSize() const { return 3; }
   size_t OutputSize() const { return 2; }
   template<class X, class Y>
   void operator()(const X& x, Y& y) const
   {
      const auto* input = ReadHostVector(x);
      auto* output = WriteHostVector(y);
      output[0] = input[0] * input[1] + 5;
      output[1] = input[2] * input[2] - 7;
   }
   template<class X, class Y>
   void ApplyAdd(const X& x, Y& y) const
   {
      const auto* input = ReadHostVector(x);
      auto* output = ReadWriteHostVector(y);
      output[0] += input[0] * input[1] + 5;
      output[1] += input[2] * input[2] - 7;
   }
};

// Syntactic gather/scatter admission alone does not establish linearity.
struct UncertifiedTransfer
{
   GlobalIndex ExternalSize() const { return 1; }
   GlobalIndex InternalSize() const { return 1; }
   template<class Backend>
   void operator()(const Backend&, const Vector&, Vector& y) const { y = 1; }
   template<class Backend>
   void ApplyAdd(const Backend&, const Vector&, Vector& y) const
   { y.ReadWriteHostData()[0] += 1; }
};
} // namespace piecewise_vector_map_test

namespace gendil {
template<>
struct linear_map_traits<piecewise_vector_map_test::LinearTerm> : std::true_type {};
} // namespace gendil

namespace piecewise_vector_map_test {

static_assert(is_linear_map_v<COOMatrix<>> && is_linear_map_v<CSRMatrix<>> &&
   is_linear_map_v<CSCMatrix<>> && is_linear_map_v<BSRMatrix<>>);
static_assert(is_linear_map_v<COOMatrixView<const Real, const GlobalIndex>> &&
   is_linear_map_v<CSRMatrixView<const Real, const GlobalIndex>> &&
   is_linear_map_v<CSCMatrixView<const Real, const GlobalIndex>> &&
   is_linear_map_v<BSRMatrixView<const Real, const GlobalIndex>>);
static_assert(is_linear_map_v<ZeroVectorMap>);
static_assert(is_linear_map_v<BlockVectorMap<std::tuple<std::tuple<LinearTerm, ZeroVectorMap>>>>);
static_assert(!is_linear_map_v<BlockVectorMap<std::tuple<std::tuple<LinearTerm, NonlinearTerm>>>>);
#ifdef GENDIL_USE_HYPRE
static_assert(is_linear_map_v<HypreCSRMatrix<>>);
#endif

bool Check(bool ok, const char* message)
{
   if (!ok) std::cerr << message << '\n';
   return ok;
}

template<class Y, size_t N>
bool CheckValues(const Y& y, const std::array<Real, N>& expected, const char* message)
{
   const auto* actual = ReadHostVector(y);
   bool ok = GetVectorSize(y) == N;
   if (!ok) return Check(false, "Piecewise output extent changed.");
   for (size_t i = 0; i < N; ++i)
   {
      // Small polynomial values and exact-degree quadrature require only a
      // short floating-point sum; this allowance covers roundoff, not FE error.
      const Real scale = std::max(Real{1}, std::abs(expected[i]));
      const bool equal = std::isfinite(actual[i]) && std::isfinite(expected[i]) &&
         std::abs(actual[i] - expected[i]) <= Real{128} * std::numeric_limits<Real>::epsilon() * scale;
      if (!equal)
         std::cerr << message << " [" << i << "]: " << actual[i] << " != " << expected[i] << '\n';
      ok = equal && ok;
   }
   return ok;
}

bool TestPolynomialSum()
{
   LinearTerm linear;
   NonlinearTerm nonlinear;
   auto sum = MakePiecewiseVectorMap(std::tie(linear, nonlinear));
   static_assert(VectorMap<decltype(sum), Vector, Vector>);
   static_assert(!is_linear_map_v<decltype(sum)>);
   static_assert(is_linear_map_v<const LinearTerm&>);
   static_assert(!is_linear_map_v<NonlinearTerm>);

   Vector x_owner(5), y_owner(4);
   x_owner = 41;
   y_owner = 43;
   auto x = MakeVectorView(x_owner, size_t{1}, size_t{3});
   auto y = MakeVectorView(y_owner, size_t{1}, size_t{2});
   auto* input = WriteHostVector(x);
   input[0] = 2; input[1] = -3; input[2] = 4;
   Apply(sum, x, y);
   bool ok = CheckValues(y, std::array<Real, 2>{18, 3}, "Nonlinear sum replacement");
   auto* initial = WriteHostVector(y);
   initial[0] = -11; initial[1] = 13;
   ApplyAdd(sum, x, y);
   ok = CheckValues(y, std::array<Real, 2>{7, 16}, "Nonlinear sum addition") && ok;
   auto nested = MakePiecewiseVectorMap(std::tuple{
      MakePiecewiseVectorMap(std::tie(linear)),
      MakePiecewiseVectorMap(std::tie(nonlinear))});
   Apply(nested, x, y);
   ok = CheckValues(y, std::array<Real, 2>{18, 3}, "Nested nonlinear sum") && ok;
   auto owned = MakePiecewiseVectorMap(std::tuple{LinearTerm{}, NonlinearTerm{}});
   auto moved = std::move(owned);
   Apply(moved, x, y);
   ok = CheckValues(y, std::array<Real, 2>{18, 3}, "Moved owning sum") && ok;
   linear.scale = 2;
   Apply(sum, x, y);
   ok = CheckValues(y, std::array<Real, 2>{37, -3}, "Borrowed coefficient update") && ok;
   auto matrix = MakePiecewiseMatrix(std::tie(linear));
   static_assert(LinearVectorMap<decltype(matrix), decltype(x), decltype(y)>);
   Apply(matrix, x, y);
   ok = CheckValues(y, std::array<Real, 2>{38, -12}, "Custom linear opt-in") && ok;
   auto linear_nested = MakePiecewiseVectorMap(std::tie(matrix));
   static_assert(is_linear_map_v<decltype(linear_nested)>);
   auto nested_matrix = MakePiecewiseMatrix(std::tie(linear_nested));
   Apply(nested_matrix, x, y);
   ok = CheckValues(y, std::array<Real, 2>{38, -12}, "Nested linear trait propagation") && ok;
   input = WriteHostVector(x);
   std::fill(input, input + 3, Real{0});
   Apply(sum, x, y);
   ok = CheckValues(y, std::array<Real, 2>{5, -7}, "Affine terms survive zero input") && ok;
   ok = Check(x_owner.ReadHostData()[0] == 41 && x_owner.ReadHostData()[4] == 41 &&
      y_owner.ReadHostData()[0] == 43 && y_owner.ReadHostData()[3] == 43,
      "Composition changed guarded subview entries.") && ok;
   return ok;
}

bool TestHybridRectangularMass()
{
   using Policy = SerialKernelConfiguration;
   const Cartesian1DMesh mesh(3, 1, 2);
   const auto fe = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const auto trial = MakeFiniteElementSpace(mesh, fe,
      ContiguousL2RestrictionSpecification{1, 4});
   const auto test = MakeFiniteElementSpace(mesh, fe,
      ContiguousL2RestrictionSpecification{3, 6});
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(trial),
      MakeTestField<"v">(test), MakeIntegrationDomain<"mesh">(mesh));
   const auto form = integrate(Cells<"mesh">{}, TrialSpace<"u">{} * TestSpace<"v">{});
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
   const auto matrix_free = MakeWeakFormResidualOperator<Policy>(form, context, rule);
   static_assert(is_linear_map_v<decltype(matrix_free)>);
   auto sparse = MakeCSRMatrix<Real, GlobalIndex, HostCSRBackend<>>(6, 4, 4);
   auto data = GetHostWriteView(sparse);
   const std::array<GlobalIndex, 7> row_ptr{0, 1, 1, 2, 3, 3, 4};
   const std::array<GlobalIndex, 4> columns{3, 0, 2, 2};
   const std::array<Real, 4> entries{2, -3, -3, 7};
   std::copy(row_ptr.begin(), row_ptr.end(), data.row_ptr);
   std::copy(columns.begin(), columns.end(), data.col_ind);
   std::copy(entries.begin(), entries.end(), data.values);
   auto matrix = MakePiecewiseMatrix(std::tuple{matrix_free, std::move(sparse)});
   static_assert(LinearVectorMap<decltype(matrix), Vector, Vector>);
   static_assert(!std::is_copy_constructible_v<decltype(matrix)>);
   bool ok = Check(GetInputSize(matrix) == 4 && GetOutputSize(matrix) == 6,
      "Hybrid composition lost shifted algebraic extents.");
   // Independently integrate P1 mass on a length-three cell: [[1,1/2],[1/2,1]].
   // Place it at rows 3,4 and columns 1,2, then add the explicitly listed CSR.
   const std::array<Real, 24> dense{
      0, 0, 0, 2,
      0, 0, 0, 0,
      -3, 0, 0, 0,
      0, 1, -Real{2.5}, 0,
      0, Real{0.5}, 1, 0,
      0, 0, 7, 0};
   Vector x(4), y(6);
   for (size_t col = 0; col < 4; ++col)
   {
      x = 0;
      x.ReadWriteHostData()[col] = 1;
      y = 97;
      Apply(matrix, x, y);
      std::array<Real, 6> expected{};
      for (size_t row = 0; row < 6; ++row) expected[row] = dense[4 * row + col];
      ok = CheckValues(y, expected, "Hybrid matrix impulse") && ok;
   }
   auto* input = x.WriteHostData();
   input[0] = 2; input[1] = -3; input[2] = 4; input[3] = 5;
   y = 101;
   Apply(matrix, x, y);
   ok = CheckValues(y, std::array<Real, 6>{10, 0, -6, -13, Real{2.5}, 28},
      "Hybrid signed input") && ok;
   const std::array<Real, 6> initial{-3, 5, -7, 11, -13, 17};
   std::copy(initial.begin(), initial.end(), y.WriteHostData());
   ApplyAdd(matrix, x, y);
   ok = CheckValues(y, std::array<Real, 6>{7, 5, -13, -2, -Real{10.5}, 45},
      "Hybrid additive action") && ok;
   auto moved = std::move(matrix);
   Apply(moved, x, y);
   ok = CheckValues(y, std::array<Real, 6>{10, 0, -6, -13, Real{2.5}, 28},
      "Moved hybrid owner") && ok;
   return ok;
}

template<FormExpr Form>
auto ZeroWithContract(const Form&)
{
   using Signature = form_signature_t<Form>;
   using Original = typename form_symbols_t<Form>::plain_declarations;
   using Declarations = weak_form_traits::symbol_summary<Original::supported,
      typename Original::active, typename Original::tests, typename Original::bound,
      typename Signature::callable_input_relations>;
   using Zero = ZeroExpr<Original, typename Signature::logical_output_sides>;
   auto term = integrate(Cells<"mesh">{}, Zero{});
   return SumFormExpr<std::tuple<decltype(term)>, Declarations>{std::tuple{term}};
}

bool TestWeakFormLinearity()
{
   using Policy = SerialKernelConfiguration;
   const Cartesian1DMesh mesh(3, 1);
   const auto fe = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   const auto u_space = MakeFiniteElementSpace(mesh, fe,
      ContiguousL2RestrictionSpecification{0, 2});
   const auto p_space = MakeFiniteElementSpace(mesh, fe,
      ContiguousL2RestrictionSpecification{1, 2});
   const auto test_space = MakeFiniteElementSpace(mesh, fe);
   using Space = std::remove_cvref_t<decltype(test_space)>;
   using Gather = RestrictionGatherToBsr<Space>;
   using Scatter = RestrictionScatterFromBsr<Space>;
   using BSR = BSRMatrix<Real, GlobalIndex, BlockLayout::ColumnMajor, HostBSRBackend<>>;
   static_assert(is_linear_map_v<Gather> && is_linear_map_v<Scatter>);
   static_assert(is_linear_map_v<SGBSRMatrix<BSR, Gather, Scatter>>);
   static_assert(!is_linear_map_v<SGBSRMatrix<BSR, UncertifiedTransfer, Scatter>>);
   static_assert(!is_linear_map_v<SGBSRMatrix<BSR, Gather, UncertifiedTransfer>>);
   const TrialSpace<"u"> u;
   const TrialSpace<"p"> p;
   const TestSpace<"v"> v;
   const FiniteElementField<"f"> f;
   const Cells<"mesh"> cells;
   Vector bound(1);
   bound.WriteHostData()[0] = 3;
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(u_space),
      MakeTrialField<"p">(p_space), MakeTestField<"v">(test_space),
      MakeFiniteElementField<"f">(test_space, bound), MakeIntegrationDomain<"mesh">(mesh));
   const auto rule = MakeIntegrationRule(IntegrationRuleNumPoints<1>{});
   const auto linear = integrate(cells, (u + 2 * p) * v);
   const auto load = integrate(cells, ScaleExpr{Real{5}} * v);
   const auto scalar = integrate(cells, u);
   const auto invalid = integrate(cells, u * v * v);
   static_assert(!is_strictly_linear_form_v<decltype(load)>);
   static_assert(!is_strictly_linear_form_v<decltype(scalar)>);
   static_assert(!is_strictly_linear_form_v<decltype(invalid)>);
   const auto affine = linear + integrate(cells, ScaleExpr{Real{5}} * v);
   const auto nonlinear = integrate(cells, u * u * v);
   const auto active = MakeCoefficient<"opaque", FieldValue<"u">>(
      [] GENDIL_HOST_DEVICE (Real value) { return value; });
   const auto opaque = integrate(cells, active * v) + integrate(cells, u * v);
   const auto frozen = integrate(cells, f * f * u * v);
   const auto coupled = MakeWeakFormResidualOperator<Policy>(linear, context, rule);
   const auto affine_op = MakeWeakFormResidualOperator<Policy>(affine, context, rule);
   const auto nonlinear_op = MakeWeakFormResidualOperator<Policy>(nonlinear, context, rule);
   const auto opaque_op = MakeWeakFormResidualOperator<Policy>(opaque, context, rule);
   const auto frozen_op = MakeWeakFormResidualOperator<Policy>(frozen, context, rule);
   const auto lhs_op = MakeWeakFormResidualOperator<Policy>(lhs(affine), context, rule);
   const auto zero_op = MakeWeakFormResidualOperator<Policy>(ZeroWithContract(linear), context, rule);
   static_assert(is_linear_map_v<decltype(coupled)>);
   static_assert(!is_linear_map_v<decltype(affine_op)>);
   static_assert(!is_linear_map_v<decltype(nonlinear_op)>);
   static_assert(!is_linear_map_v<decltype(opaque_op)>);
   static_assert(is_linear_map_v<decltype(frozen_op)>);
   static_assert(is_linear_map_v<decltype(lhs_op)>);
   static_assert(is_linear_map_v<decltype(zero_op)>);
   auto matrix = MakePiecewiseMatrix(std::tie(coupled, zero_op));
   Vector x(2), y(1);
   x.WriteHostData()[0] = 2;
   x.WriteHostData()[1] = -3;
   Apply(matrix, x, y);
   bool ok = CheckValues(y, std::array<Real, 1>{-12}, "Coupled linear and typed-zero maps");
   auto frozen_matrix = MakePiecewiseMatrix(std::tie(frozen_op));
   Apply(frozen_matrix, x, y);
   ok = CheckValues(y, std::array<Real, 1>{54}, "Frozen nonlinear coefficient is linear in input") && ok;
   auto residual = MakePiecewiseVectorMap(std::tie(affine_op, nonlinear_op));
   Apply(residual, x, y);
   // 3*(2+2*(-3)+5) + 3*(2*2) = 15.
   ok = CheckValues(y, std::array<Real, 1>{15}, "Affine and nonlinear weak-form pieces") && ok;
   return ok;
}

bool TestConstructionOnlyRawCOO()
{
   auto raw = MakeRawCOOTripletBuffer<Real, GlobalIndex>(2, 3, 1);
   auto view = GetHostWriteView(raw);
   view.rows[0] = 1; view.cols[0] = 2; view.values[0] = 4;
   static_assert(is_linear_map_v<decltype(raw)>);
   static_assert(is_linear_map_v<decltype(GetHostReadView(raw))>);
   auto matrix = MakePiecewiseMatrix(std::tuple{std::move(raw)});
   static_assert(is_linear_map_v<decltype(matrix)>);
   static_assert(!VectorMap<decltype(matrix), Vector, Vector>);
   return Check(GetInputSize(matrix) == 3 && GetOutputSize(matrix) == 2,
      "Construction-only RawCOO piece lost its dimensions.");
}

} // namespace piecewise_vector_map_test

int main()
{
   using namespace piecewise_vector_map_test;
   bool ok = TestPolynomialSum();
   ok = TestHybridRectangularMass() && ok;
   ok = TestWeakFormLinearity() && ok;
   ok = TestConstructionOnlyRawCOO() && ok;
   return ok ? 0 : 1;
}
