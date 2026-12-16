// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Enforce prescribed values in a weak-form residual's input and equations.
 *
 * Supply an existing generic residual operator, essential algebraic DoFs, and a
 * prescribed-value vector to @ref gendil::MakeDirichletResidualOperator. The result
 * substitutes those values before evaluating free equations and returns @c x-g
 * on constrained equations. Linear, affine, and nonlinear residuals are supported.
 */

#include "gendil/Algebra/Constraints/dirichletoperatorworkspace.hpp"
#include "gendil/FiniteElementMethod/MatrixFreeOperators/GenericOperator/genericoperator.hpp"
#include "gendil/Utilities/KernelContext/kernelplacementtraits.hpp"
#include <type_traits>
#include <utility>

namespace gendil {
namespace dirichlet_residual_detail {

template<class Operator> struct IsGenericOperator : std::false_type {};
template<class Policy, class Rule, class Form, class Context>
struct IsGenericOperator<PullbackGenericOperator<Policy, Rule, Form, Context>>
   : std::true_type {};

} // namespace dirichlet_residual_detail

/**
 * @brief Represent a residual with prescribed values substituted on essential DoFs.
 * @tparam KernelPolicy Execution policy for projection and constraint equations.
 * @tparam Operator Generic weak-form operator type; references borrow.
 * @tparam Prescribed Vector-access storage type; references borrow.
 *
 * Construct through @ref MakeDirichletResidualOperator with a square residual
 * @c R, its essential set, and prescribed values @c g. The returned map accepts
 * the full unknown vector and produces
 * @f$R_c(x)=P R(Px+Qg)+Q(x-g)@f$, with free projector @f$P@f$ and essential
 * projector @f$Q=I-P@f$. Free entries of @c g are never consumed. For example:
 * @code
 * auto R = MakeWeakFormResidualOperator<Policy>(residual, context, rules);
 * auto constrained = MakeDirichletResidualOperator<Policy>(essential, R, g);
 * Apply(constrained, x, residual_values);
 * @endcode
 *
 * @c R must already contain the equation's loads with their residual signs.
 * Do not also apply @ref UpdateDirichletRhs to this residual. For @f$R(x)=Ax-b@f$,
 * the result equals @f$A_c x-b_c@f$ from the separate linear-system APIs.
 * With fixed prescribed data, its derivative is
 * @f$P R'(Px+Qg)P+Q@f$; this wrapper does not construct that derivative.
 * Its type is deliberately not declared linear, even when @c R is linear.
 *
 * Use @ref InterpolateEssentialValues beforehand for supported nodal coefficient
 * data. Prescribed storage may change between calls, but represents fixed data
 * during each call. Extents and common trial/test numbering stay fixed.
 * The essential owner and borrowed arguments must remain alive and unmoved.
 * Output must not overlap input or prescribed storage. Two private reusable
 * vectors make one instance nonconcurrent. Device work completes before return.
 */
template<class KernelPolicy, class Operator, class Prescribed>
class DirichletResidualOperator
{
   static_assert(dirichlet_residual_detail::IsGenericOperator<
      std::remove_cvref_t<Operator>>::value,
      "DirichletResidualOperator requires a GenericOperator residual.");
   static_assert(VectorMap<std::remove_cvref_t<Operator>, Vector, Vector>,
      "DirichletResidualOperator requires a residual with callable input fields.");
   static constexpr bool on_device = is_device_configuration_v<KernelPolicy>;
   static_assert(KernelReadableVector<on_device, std::remove_cvref_t<Prescribed>>,
      "DirichletResidualOperator requires prescribed vector storage.");

   const EssentialDofs& essential_;
   Operator original_;
   Prescribed prescribed_;
   mutable dirichlet_operator_detail::Workspace workspace_;

public:
   /// Construct through @ref MakeDirichletResidualOperator to deduce ownership.
   DirichletResidualOperator(
      const EssentialDofs& essential,
      Operator&& original,
      Prescribed&& prescribed)
      : essential_(essential), original_(std::forward<Operator>(original)),
        prescribed_(std::forward<Prescribed>(prescribed)),
        workspace_(dirichlet_operator_detail::ValidateExtent(essential_, original_))
   {
      GENDIL_VERIFY(GetVectorSize(prescribed_) == essential_.NumDofs(),
         "Dirichlet prescribed values must match the essential DoF extent.");
   }

   DirichletResidualOperator(const DirichletResidualOperator&) = delete;
   DirichletResidualOperator& operator=(const DirichletResidualOperator&) = delete;
   DirichletResidualOperator(DirichletResidualOperator&&) = default;

   /// Full extent of the unknown vector, including prescribed coordinates.
   size_t InputSize() const { return essential_.NumDofs(); }
   /// Full extent of free residual and prescribed-value equations.
   size_t OutputSize() const { return essential_.NumDofs(); }
   /// Borrow the original residual before prescribed-value substitution.
   const auto& OriginalOperator() const { return original_; }

   /**
    * @brief Overwrite a vector with the constrained residual.
    * @param[in] input Full current unknown vector.
    * @param[out] output Pre-sized residual; must not overlap input or prescribed data.
    */
   template<class Input, class Output>
      requires KernelReadableVector<on_device, Input> && KernelWritableVector<on_device, Output>
   void operator()(const Input& input, Output& output) const
   {
      workspace_.template Run<on_device, false>(essential_, original_, input, prescribed_, output);
   }

   /**
    * @brief Add the constrained residual to an existing vector.
    * @param[in] input Full current unknown vector.
    * @param[in,out] output Pre-sized accumulator; must not overlap input or prescribed data.
    */
   template<class Input, class Output>
      requires KernelReadableVector<on_device, Input> && KernelWritableVector<on_device, Output>
   void ApplyAdd(const Input& input, Output& output) const
   {
      workspace_.template Run<on_device, true>(essential_, original_, input, prescribed_, output);
   }
};

/**
 * @brief Wrap a generic residual with essential-value substitution and equations.
 * @tparam KernelPolicy Execution policy for the wrapper's vector kernels.
 * @param[in] essential Immutable constrained set, borrowed by the result.
 * @param[in] original Square @ref PullbackGenericOperator with callable inputs,
 * including the complete residual's loads. Lvalues are borrowed; rvalues are owned.
 * @param[in] prescribed Full-sized prescribed-value vector, read only at essential
 * indices. Lvalues are borrowed; rvalues are moved into the result.
 * @return Move-only @ref DirichletResidualOperator supporting replacement and addition.
 */
template<class KernelPolicy, class Operator, class Prescribed>
auto MakeDirichletResidualOperator(
   const EssentialDofs& essential,
   Operator&& original,
   Prescribed&& prescribed)
{
   return DirichletResidualOperator<KernelPolicy, Operator, Prescribed>(essential,
      std::forward<Operator>(original), std::forward<Prescribed>(prescribed));
}

template<class KernelPolicy, class Operator, class Prescribed>
auto MakeDirichletResidualOperator(const EssentialDofs&&, Operator&&, Prescribed&&) = delete;

} // namespace gendil
