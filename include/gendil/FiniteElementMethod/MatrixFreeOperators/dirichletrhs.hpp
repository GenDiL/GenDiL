// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/** @file @brief Construct Dirichlet right-hand sides from linear weak forms. */

#include "gendil/Algebra/Constraints/dirichletrhs.hpp"
#include "gendil/Algebra/Vector/access.hpp"
#include "gendil/FiniteElementMethod/MatrixFreeOperators/GenericOperator/genericoperator.hpp"
#include "gendil/FiniteElementMethod/MatrixFreeOperators/essentialvalues.hpp"
#include "gendil/FiniteElementMethod/WeakForm/WeakFormTraits/weakformtraits.hpp"
#include "gendil/FiniteElementMethod/WeakForm/coefficient.hpp"
#include "gendil/Utilities/KernelContext/kernelplacementtraits.hpp"

namespace gendil {

namespace dirichlet_rhs_detail {

template<class WeakForm>
consteval bool ValidateDirichletRhsForm()
{
   using Signature = form_signature_t<WeakForm>;
   constexpr bool linear_terms = []<class... Terms>(type_list<Terms...>)
   {
      return ((Terms::is_zero || Terms::active_affinity == ActiveAffinity::Linear) && ...);
   }(typename Signature::integrands{});
   constexpr bool active_callback = []<class... Reads>(type_list<Reads...>)
   {
      return (has_provenance(Reads::provenance, NamedFieldProvenance::CoefficientInput) || ...);
   }(typename Signature::active_inputs{});
   constexpr bool admissible = Signature::valid && linear_terms &&
      !active_callback && !is_empty_type_list_v<typename Signature::callable_inputs>;
   static_assert(admissible,
      "Dirichlet RHS weak-form lifting requires a strictly linear left-hand-side form. "
      "Pass lhs(residual) for affine forms or an explicitly frozen linearization.");
   return admissible;
}

} // namespace dirichlet_rhs_detail

/**
 * @brief Lift prescribed values using a linear weak form's matrix-free action.
 *
 * Pass the same original left-hand-side form, context, and quadrature used for
 * sparse assembly. For an affine residual R, pass lhs(R), not R: applying R to
 * prescribed values would include its load. Nonlinear residuals require their
 * actual frozen linearization. Vector extents, ownership, and nonoverlap follow
 * the operator-taking UpdateDirichletRhs overload.
 */
template<class KernelPolicy, class WeakForm, class Context, class Rule,
         class B, class G, class BC>
requires KernelReadableVector<is_device_configuration_v<KernelPolicy>, B> &&
         KernelReadableVector<is_device_configuration_v<KernelPolicy>, G> &&
         KernelWritableVector<is_device_configuration_v<KernelPolicy>, BC>
void UpdateDirichletRhs(
   const EssentialDofs& essential,
   const WeakForm& form,
   const Context& context,
   const Rule& rule,
   const B& b,
   const G& g,
   BC& b_c)
{
   if constexpr (dirichlet_rhs_detail::ValidateDirichletRhsForm<WeakForm>())
   {
      const auto A = MakeWeakFormResidualOperator<KernelPolicy>(form, context, rule);
      UpdateDirichletRhs<KernelPolicy>(essential, A, b, g, b_c);
   }
}

/**
 * @brief Evaluate prescribed nodal data and lift it using a linear weak form.
 *
 * The coefficient may read the nodal inputs supported by InterpolateEssentialValues,
 * including no inputs for constant or captured data. Its values are sampled at
 * essential nodes of the form's sole callable input space, then the original
 * operator acts on the discrete lifting using rule. See InterpolateEssentialValues
 * for supported inputs, spaces, and selected-memory requirements. b_c is pre-sized and
 * must not overlap b. Captured coefficient data must outlive this synchronous call.
 */
template<class KernelPolicy, class WeakForm, class Context, class Rule, class B,
         StaticString Name, FieldShape Shape, class Fn, CoefficientInput... Inputs,
         class BC>
requires KernelReadableVector<is_device_configuration_v<KernelPolicy>, B> &&
         KernelWritableVector<is_device_configuration_v<KernelPolicy>, BC>
void UpdateDirichletRhs(
   const EssentialDofs& essential,
   const WeakForm& form,
   const Context& context,
   const Rule& rule,
   const B& b,
   const Coefficient<Name, Shape, Fn, Inputs...>& g,
   BC& b_c)
{
   if constexpr (dirichlet_rhs_detail::ValidateDirichletRhsForm<WeakForm>())
   {
      using InputFields = typename form_signature_t<WeakForm>::callable_inputs;
      constexpr bool single_input = weak_form_traits::list_size<InputFields>::value == 1;
      static_assert(single_input,
         "Nodal Dirichlet RHS lifting requires exactly one callable input field; "
         "supply prescribed DoF values for coupled inputs.");
      if constexpr (single_input)
      {
         using Input = weak_form_traits::only_field_t<InputFields>;
         const auto A = MakeWeakFormResidualOperator<KernelPolicy>(form, context, rule);
         const auto n = essential.NumDofs();
         GENDIL_VERIFY(A.InputSize() == n && A.OutputSize() == n,
            "Dirichlet RHS lifting requires a square operator matching the essential DoF extent.");
         GENDIL_VERIFY(GetVectorSize(b) == n && GetVectorSize(b_c) == n,
            "Dirichlet RHS lifting requires matching vector extents.");
         Vector prescribed(n);
         InterpolateEssentialValues<KernelPolicy>(essential,
            context.template GetSpace<Input::name>(), g, prescribed);
         UpdateDirichletRhs<KernelPolicy>(essential, A, b, prescribed, b_c);
      }
   }
}

} // namespace gendil
