// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Apply strong Dirichlet constraints to a linear operator or matrix.
 *
 * @ref gendil::MakeDirichletOperator wraps an existing square linear map and an
 * essential DoF set. The result applies the eliminated system without modifying
 * matrix entries, including for BSR, SGBSR, and linear matrix-free operators.
 */

#include "gendil/Algebra/Constraints/dirichletoperatorworkspace.hpp"
#include "gendil/Algebra/linearmaptraits.hpp"
#include "gendil/Utilities/KernelContext/kernelplacementtraits.hpp"
#include <type_traits>
#include <utility>

namespace gendil {

/**
 * @brief Represent the linear action with unit equations on essential DoFs.
 * @tparam KernelPolicy Execution policy for vector projection and delivery.
 * @tparam Operator Original map type; a reference borrows, a value owns.
 *
 * Supply the original square operator and constrained algebraic indices through
 * @ref MakeDirichletOperator. The resulting map computes @f$PAPx+Qx@f$, where
 * @f$P@f$ selects free DoFs and @f$Q=I-P@f$ selects essential DoFs. Its input and
 * output keep the full algebraic extent. Prescribed values belong in the RHS:
 * @code
 * auto constrained = MakeDirichletOperator<Policy>(essential, A);
 * UpdateDirichletRhs<Policy>(essential, A, b, g, b_c);
 * Apply(constrained, x, y);
 * @endcode
 *
 * BSR indices refer to its native scalar matrix numbering; SGBSR indices refer
 * to its external finite-element numbering. Trial and test coordinates must
 * describe the same unknowns: equal extents alone cannot establish this.
 * The original storage and backend caches remain unchanged; the wrapper does
 * not materialize an eliminated sparse matrix.
 *
 * The essential owner and borrowed operator must remain alive and unmoved.
 * Extents stay fixed; numerical data may change between calls. Two reusable
 * vectors make one instance nonconcurrent. Inputs and outputs must not overlap.
 * This is host orchestration; selected-space kernels use borrowed views, and
 * device work completes before application returns. The original map must
 * support replacement application to @ref Vector on its normal execution stream.
 */
template<class KernelPolicy, class Operator>
class DirichletOperator
{
   static_assert(is_linear_map_v<Operator>,
      "DirichletOperator requires a known-linear original operator.");
   static_assert(VectorMap<std::remove_cvref_t<Operator>, Vector, Vector>,
      "DirichletOperator requires an original vector map applicable to Vector.");

   static constexpr bool on_device = is_device_configuration_v<KernelPolicy>;
   const EssentialDofs& essential_;
   Operator original_;
   mutable dirichlet_operator_detail::Workspace workspace_;

public:
   /// Construct through @ref MakeDirichletOperator to deduce ownership correctly.
   DirichletOperator(const EssentialDofs& essential, Operator&& original)
      : essential_(essential), original_(std::forward<Operator>(original)),
        workspace_(dirichlet_operator_detail::ValidateExtent(essential_, original_)) {}

   DirichletOperator(const DirichletOperator&) = delete;
   DirichletOperator& operator=(const DirichletOperator&) = delete;
   DirichletOperator(DirichletOperator&&) = default;

   /// Full algebraic input extent, including essential coordinates.
   size_t InputSize() const { return essential_.NumDofs(); }
   /// Full algebraic output extent, including unit constraint equations.
   size_t OutputSize() const { return essential_.NumDofs(); }
   /// Borrow the unmodified map, for example for @ref UpdateDirichletRhs.
   const auto& OriginalOperator() const { return original_; }

   /**
    * @brief Overwrite the output with the eliminated linear action.
    * @param[in] input Full vector of free and essential unknowns.
    * @param[out] output Pre-sized result; must not overlap @p input.
    */
   template<class Input, class Output>
      requires KernelReadableVector<on_device, Input> && KernelWritableVector<on_device, Output>
   void operator()(const Input& input, Output& output) const
   {
      workspace_.template Run<on_device, false>(essential_, original_, input,
         dirichlet_operator_detail::HomogeneousValues{}, output);
   }

   /**
    * @brief Add the eliminated linear action to an existing output vector.
    * @param[in] input Full vector of unknowns.
    * @param[in,out] output Pre-sized accumulator; must not overlap @p input.
    */
   template<class Input, class Output>
      requires KernelReadableVector<on_device, Input> && KernelWritableVector<on_device, Output>
   void ApplyAdd(const Input& input, Output& output) const
   {
      workspace_.template Run<on_device, true>(essential_, original_, input,
         dirichlet_operator_detail::HomogeneousValues{}, output);
   }
};

template<class KernelPolicy, class Operator>
struct linear_map_traits<DirichletOperator<KernelPolicy, Operator>> : std::true_type {};

/**
 * @brief Build a reusable constrained action around a square linear map.
 * @tparam KernelPolicy Execution policy for the wrapper's vector kernels.
 * @param[in] essential Immutable constrained set in @p original's numbering;
 * borrowed for the lifetime of the result.
 * @param[in] original Original known-linear map. Lvalues are borrowed; rvalues
 * are moved into the result. Its square extent must match @p essential.
 * @return Move-only @ref DirichletOperator with reusable numerical workspace.
 * Use the original map when constructing the RHS with @ref UpdateDirichletRhs.
 */
template<class KernelPolicy, class Operator>
auto MakeDirichletOperator(const EssentialDofs& essential, Operator&& original)
{
   return DirichletOperator<KernelPolicy, Operator>(essential,
      std::forward<Operator>(original));
}

template<class KernelPolicy, class Operator>
auto MakeDirichletOperator(const EssentialDofs&&, Operator&&) = delete;

} // namespace gendil
