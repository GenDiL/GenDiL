// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Assemble several sparse matrices together and reuse their fixed structure.
 *
 * Supply a weak form, a context binding its fields and integration domains to
 * spaces and meshes, a quadrature rule, and @ref gendil::Outputs describing the
 * desired matrices. @ref gendil::PrepareAssembly returns an owner of their
 * structure and storage; @ref gendil::AssembleInto fills or refills their values.
 * Rows use test-space DoFs and
 * columns use trial-space DoFs, in the original algebraic numbering.
 * A @ref gendil::PiecewiseOutput request keeps one result as an additive
 * @ref gendil::PiecewiseMatrix; its pieces follow the same preparation/update lifecycle.
 *
 * @code
 * using namespace gendil;
 * using enum MatrixAssemblyType;
 * auto prepared = PrepareAssembly<SerialKernelConfiguration>(
 *    form,
 *    context,
 *    rule,
 *    Outputs(Output<CSR>(), Output<CSR>(DiagonalSelection{})));
 * AssembleInto(prepared, form, context, rule);
 * const auto& [A, diagonal] = GetOutputs(prepared);
 * // A is the full matrix; diagonal contains only its diagonal entries.
 * AssembleInto(prepared, updated_form, context, rule); // Same structure, new values.
 * auto matrices = ReleaseOutputs(std::move(prepared));
 * // matrices owns both results; stop using A and diagonal.
 * @endcode
 * @ref gendil::AssembleSparseMatrices performs this sequence for one-shot construction.
 * See MatrixAssembly/README.md for the contribution model and output choices.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/assemblyoutputs.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/assemblysource.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/preparedassemblyoutput.hpp"
#include <tuple>
#include <type_traits>
#include <utility>

namespace gendil {

/**
 * @brief Own reusable assembly structure and the requested matrices.
 *
 * @ref PrepareAssembly builds this owner from a weak form, its field/domain
 * context, quadrature-rule type, and output requests. It stores contribution
 * coordinates,
 * sparse patterns, fixed insertions, matrix storage, and numerical update maps.
 * Use @ref AssembleInto to compute values, @ref GetOutputs to borrow matrices,
 * and @ref ReleaseOutputs to take ownership of them.
 *
 * @p Form, @p Context, and @p Rule record types, not retained objects: supply
 * those inputs again for each update. Policy descriptors are not retained
 * either; their
 * selection and insertion results are snapshotted during preparation.
 *
 * The owner is move-constructible, noncopyable, and not move-assignable. Moving
 * preserves allocations and internal execution addresses, marks the source
 * inactive, and requires reacquiring borrowed matrix-object references. Use the
 * owner on the host; kernels capture its lightweight execution targets.
 *
 * @tparam KernelPolicy Execution policy retained for numerical updates.
 * @tparam Form Weak-form type required by subsequent updates.
 * @tparam Context Field/domain context type required by subsequent updates.
 * @tparam Rule Quadrature-rule type required by subsequent updates.
 * @tparam Source Owner of shared contribution coordinates and layouts.
 * @tparam OutputPlans Collection of per-output matrix/storage owners.
 * @tparam Execution Borrowed targets that dispatch contributions to those owners.
 */
template<class KernelPolicy, class Form, class Context, class Rule,
   class Source, class OutputPlans, class Execution>
struct PreparedAssembly
{
   using kernel_policy = KernelPolicy;
   using form_type = Form;
   using context_type = Context;
   using rule_type = Rule;
   /// Original coordinates and layouts shared by every requested output.
   Source source;
   /// Per-output owners of matrices, insertion values, and cached assembly maps.
   OutputPlans output_plans;
   /// Borrowed targets sending each contribution to every requested output.
   Execution execution;
   /// @c false after moving from or releasing this preparation.
   bool active = true;

   /**
    * Own prepared source/output plans and the execution handles borrowing them.
    *
    * @param[in] source_ Shared contribution coordinates and layouts to own.
    * @param[in] plans_ Per-output matrix/storage plans to own.
    * @param[in] execution_ Targets borrowing the supplied storage.
    * Use @ref PrepareAssembly to construct a matching set of these inputs.
    */
   PreparedAssembly(Source source_, OutputPlans plans_, Execution execution_)
      : source(std::move(source_)), output_plans(std::move(plans_)), execution(std::move(execution_)) {}
   PreparedAssembly(const PreparedAssembly&) = delete;
   PreparedAssembly& operator=(const PreparedAssembly&) = delete;
   PreparedAssembly(PreparedAssembly&& other)
      : source(std::move(other.source)), output_plans(std::move(other.output_plans)),
        execution(std::move(other.execution)), active(std::exchange(other.active, false)) {}
   PreparedAssembly& operator=(PreparedAssembly&&) = delete;
};

/**
 * @brief Cache matrix structure and storage for repeated weak-form assembly.
 *
 * @param[in] form Integrals and named trial/test fields defining the operator.
 * @param[in] context Spaces and integration domains for the fields in @p form.
 * @param[in] requests Collection built with @ref Outputs, choosing each matrix's
 * format, policies, strategy, and application backend. A @ref PiecewiseOutput
 * request chooses storage per partition piece while remaining one result.
 * @return A @ref PreparedAssembly owning initialized matrix storage in request order.
 * Weak-form values are computed only by @ref AssembleInto.
 * @tparam KernelPolicy Host or device execution for preparation and updates.
 * @tparam Rule Quadrature-rule type recorded for later updates. The unnamed
 * argument of this type supplies no values used during preparation.
 *
 * Preparation reads restriction/connectivity metadata and runs policy callbacks,
 * without evaluating coefficients or quadrature integrands.
 *
 * Inputs must satisfy the sparse execution contract: one compatible named
 * trial/test field pair and supported mesh/partition integration. Borrowed data
 * must remain valid in the selected execution space through this call. Policy
 * selection and insertions are copied; later changes to policy inputs have no
 * effect. Device work completes before return.
 */
template<class KernelPolicy, class Form, class Context, class Rule, class... Requests>
auto PrepareAssembly(const Form& form, const Context& context, const Rule&,
   SparseAssemblyOutputs<Requests...> requests)
{
   details::ValidateSparseAssemblyExecutionInputs<KernelPolicy>(form, context);
   auto source = details::MakeAssemblySource<KernelPolicy>(form, context);
   auto outputs = std::apply([&](auto&... request)
      { return std::tuple{details::PrepareAssemblyOutput<KernelPolicy>(source.structure,
            std::move(request))...}; }, requests.requests);
   auto sinks = std::apply([](const auto&... output)
      { return details::MakeAssemblyOutputSinks(details::OutputExecution(output)...); }, outputs);
   auto execution = source.template MakeTargets<is_device_configuration_v<KernelPolicy>>(sinks);
   if constexpr (is_device_configuration_v<KernelPolicy>) { GENDIL_DEVICE_SYNC; }
   return PreparedAssembly<KernelPolicy, Form, Context, Rule, decltype(source),
      decltype(outputs), decltype(execution)>{std::move(source), std::move(outputs), std::move(execution)};
}

/**
 * @brief Recompute all requested matrices in one shared numerical traversal.
 *
 * @param[in,out] prepared Active preparation whose matrix values are overwritten
 * while its structure and allocations are reused. @ref GetOutputs borrows the results.
 * @param[in] form Weak form with the current numerical coefficients.
 * @param[in] context Field/domain context supplying current numerical inputs.
 * @param[in] rule Quadrature rule or rule collection for this numerical evaluation.
 *
 * Each update restores fixed insertions once, evaluates contributions, and finishes
 * duplicate reduction, including restoration for a zero form. Device work
 * completes before return.
 *
 * @p Form, @p Context, and @p Rule must have the preparation's C++ types.
 * Connectivity, restriction indices, source-block layout, piece routing, policies, formats,
 * and backends must
 * remain fixed. Coefficients, frozen field values, geometry values, and restriction
 * weights may change. New algebraic coordinates or insertions require preparation
 * again.
 *
 * The function rejects inactive owners and changed algebraic extents and rechecks
 * sparse execution inputs. It does not rescan topology or compare restriction
 * indices: preserving them is the caller's responsibility. Input storage must
 * remain valid and accessible for @c Prepared::kernel_policy through the call.
 * No other update or application of these outputs may overlap it.
 */
template<class Prepared, class Form, class Context, class Rule>
void AssembleInto(Prepared& prepared, const Form& form, const Context& context, const Rule& rule)
{
   static_assert(std::is_same_v<Form, typename Prepared::form_type> &&
      std::is_same_v<Context, typename Prepared::context_type> &&
      std::is_same_v<Rule, typename Prepared::rule_type>,
      "Reusable assembly requires unchanged form, context, and rule types; prepare again for structural changes.");
   GENDIL_VERIFY(prepared.active, "Cannot assemble into a moved-from or released preparation.");
   using KernelPolicy = typename Prepared::kernel_policy;
   details::ValidateSparseAssemblyExecutionInputs<KernelPolicy>(form, context);
   constexpr auto TrialName = weak_form_traits::only_trial_field_name_v<Form>;
   constexpr auto TestName = weak_form_traits::only_test_field_name_v<Form>;
   GENDIL_VERIFY(prepared.source.structure.num_rows ==
      GetAlgebraicDofExtent(context.template GetFiniteElementField<TestName>().space) &&
      prepared.source.structure.num_cols ==
      GetAlgebraicDofExtent(context.template GetFiniteElementField<TrialName>().space),
      "Reusable assembly algebraic extents changed; prepare again.");
   std::apply([](auto&... output) { (output.Reset(), ...); }, prepared.output_plans);
   if constexpr (!is_zero<Form>)
      AssembleSparseTarget<KernelPolicy>(form, context, rule, prepared.execution);
   if constexpr (is_device_configuration_v<KernelPolicy>) { GENDIL_DEVICE_SYNC; }
   std::apply([](auto&... output) { (output.Finish(), ...); }, prepared.output_plans);
   if constexpr (is_device_configuration_v<KernelPolicy>) { GENDIL_DEVICE_SYNC; }
}

/**
 * @brief Borrow the current matrices from an active preparation.
 *
 * @param[in] prepared Active preparation owning the current matrices.
 * @return A tuple in request order: const matrix references for @ref Output
 * requests, and @ref PiecewiseMatrix values borrowing const piece matrices for
 * @ref PiecewiseOutput requests. Neither result form copies numerical storage.
 *
 * This neither assembles nor changes values. Call @ref AssembleInto first for
 * assembled operators; later updates overwrite the same matrices and borrowed
 * results observe the new values.
 *
 * Borrowing does not extend the owner's lifetime. Reacquire results after moving
 * the owner, and stop using them after release or destruction. Moving preserves
 * allocations but does not retarget matrix-object references. This call checks
 * that the preparation is active and performs no device synchronization.
 */
template<class Prepared>
auto GetOutputs(const Prepared& prepared)
{
   GENDIL_VERIFY(prepared.active, "Cannot borrow outputs from a released preparation.");
   return std::apply([](const auto&... output)
   { return std::tuple<decltype(details::BorrowOutput(output))...>{details::BorrowOutput(output)...}; },
      prepared.output_plans);
}

/**
 * @brief Transfer the matrices to the caller and consume the preparation.
 *
 * @param[in,out] prepared Active owner passed as an rvalue, normally
 * @c std::move(prepared). It becomes inactive and rejects further assembly,
 * borrowing, or release; stop using earlier borrowed results.
 * @return A tuple owning the matrices and their current values in request order.
 * Each @ref PiecewiseOutput result owns all its piece matrices and its insertion
 * matrix through a @ref PiecewiseMatrix; their storage formats remain separate.
 * Cached assembly metadata remains until @p prepared is destroyed.
 *
 * This does not assemble or finalize values. Call @ref AssembleInto first when
 * assembled results are required.
 */
template<class Prepared>
requires (!std::is_lvalue_reference_v<Prepared>)
auto ReleaseOutputs(Prepared&& prepared)
{
   GENDIL_VERIFY(prepared.active, "Cannot release assembly outputs twice.");
   prepared.active = false;
   return std::apply([](auto&... output)
   { return std::tuple{details::TakeOutput(output)...}; }, prepared.output_plans);
}

/**
 * @brief Return owning matrices from one shared weak-form evaluation.
 *
 * @param[in] form Weak form defining the matrix entries.
 * @param[in] context Field/domain context accepted by @ref PrepareAssembly.
 * @param[in] rule Quadrature rule or collection for numerical evaluation.
 * @param[in] requests Collection built with @ref Outputs, in the desired result order.
 * @return A tuple owning assembled matrices in request order, with device work complete.
 * @tparam KernelPolicy Host or device execution for preparation and evaluation.
 *
 * This calls @ref PrepareAssembly, @ref AssembleInto, and @ref ReleaseOutputs with
 * their input and policy contracts; keep a @ref PreparedAssembly instead when
 * later updates should reuse structure.
 */
template<class KernelPolicy, class Form, class Context, class Rule, class... Requests>
auto AssembleSparseMatrices(const Form& form, const Context& context, const Rule& rule,
   SparseAssemblyOutputs<Requests...> requests)
{
   auto prepared = PrepareAssembly<KernelPolicy>(form, context, rule, std::move(requests));
   AssembleInto(prepared, form, context, rule);
   return ReleaseOutputs(std::move(prepared));
}

} // namespace gendil
