// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Recognize residual forms linear in their complete callable input vector.
 *
 * @ref gendil::is_strictly_linear_form_v takes a weak-form type and reports a
 * conservative semantic classification. It supports coupled inputs and typed
 * zero forms with retained input contracts. It neither validates runtime context
 * bindings nor constructs or applies an operator.
 */

#include "gendil/FiniteElementMethod/WeakForm/WeakFormTraits/signatures.hpp"

namespace gendil {

/**
 * @brief Check strict input linearity, excluding affine loads and opaque callbacks.
 * @tparam Form Weak-form type whose complete semantic signature is inspected.
 * A true result requires a valid residual, retained callable inputs, and only
 * zero or input-linear terms. Callbacks reading active inputs remain unknown.
 * Dependence on frozen coefficient fields may be nonlinear: they are held fixed
 * during one application. Test-function linearity alone is insufficient.
 */
template<class Form>
inline constexpr bool is_strictly_linear_form_v = []
{
   using Signature = form_signature_t<Form>;
   if constexpr (!Signature::valid || Signature::result_kind != FormResultKind::Residual)
      return false;
   else
   {
      constexpr bool linear_terms = []<class... Terms>(type_list<Terms...>)
      {
         return ((Terms::is_zero || Terms::active_affinity == ActiveAffinity::Linear) && ...);
      }(typename Signature::integrands{});
      constexpr bool active_callback = []<class... Reads>(type_list<Reads...>)
      {
         return (has_provenance(Reads::provenance, NamedFieldProvenance::CoefficientInput) || ...);
      }(typename Signature::active_inputs{});
      return linear_terms && !active_callback &&
         !is_empty_type_list_v<typename Signature::callable_inputs>;
   }
}();

} // namespace gendil
