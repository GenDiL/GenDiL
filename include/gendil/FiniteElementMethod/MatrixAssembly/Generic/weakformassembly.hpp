// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

/**
 * @file
 * @brief Construct one sparse matrix from a weak form and its field/domain bindings.
 *
 * @ref gendil::AssembleSparseMatrix returns an owning matrix in the requested format.
 * Callers supply the form, context, quadrature, and optional construction policy
 * or application backend. See @ref AssembleSparseMatrices for multiple outputs.
 */

#include "gendil/prelude.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/outputconstruction.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoooutputconstruction.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/BSR/bsrassembly.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/cooassembly.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/CSC/cscassembly.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/CSR/csrassembly.hpp"
#ifdef GENDIL_USE_HYPRE
#include "gendil/FiniteElementMethod/MatrixAssembly/HypreCSR/hyprecsrassembly.hpp"
#endif
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/assemblydispatch.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/defaultbackend.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/preparedassembly.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/SGBSR/sgbsrassembly.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/matrixassemblytype.hpp"
#include "gendil/Utilities/dependentfalse.hpp"

namespace gendil {

/**
 * @brief Choose the default application backend for a matrix format.
 *
 * @param[in] weak_form Form identifying the trial and test fields.
 * @param[in] wf_ctx Field/domain bindings used to determine block dimensions.
 * @tparam Type Requested @ref MatrixAssemblyType.
 * @return The default backend object; block formats use @ref MakeDefaultBSRBackend.
 */
template<
   MatrixAssemblyType Type,
   class WeakForm,
   class WeakFormContext >
auto MakeDefaultBackendFor(
   const WeakForm & weak_form,
   const WeakFormContext & wf_ctx )
{
   if constexpr (
      Type == MatrixAssemblyType::BSR ||
      Type == MatrixAssemblyType::SGBSR )
   {
      return MakeDefaultBSRBackend( weak_form, wf_ctx );
   }
   else
   {
      (void) weak_form;
      (void) wf_ctx;
      return DefaultBackendFor_t< Type >{};
   }
}

/**
 * @brief Assemble a sparse matrix with a supplied application backend.
 *
 * @param[in] weak_form Weak form whose contributions are assembled.
 * @param[in] wf_ctx Bindings for the form's fields, spaces, and integration domains.
 * @param[in] integration_rule Quadrature used to evaluate the form.
 * @param[in] backend Backend stored in the result when supported; ignored for
 * @c MatrixAssemblyType::RawCOO.
 * @tparam Type Requested @ref MatrixAssemblyType.
 * @tparam KernelPolicy Host or device assembly execution policy.
 * @return An owning sparse matrix containing the assembled contributions.
 */
template<
   MatrixAssemblyType Type,
   class KernelPolicy,
   class WeakForm,
   class WeakFormContext,
   class IntegrationRule,
   typename Backend >
requires (!details::IsOutputPolicy<Backend>)
auto AssembleSparseMatrix(
   const WeakForm& weak_form,
   const WeakFormContext& wf_ctx,
   const IntegrationRule& integration_rule,
   Backend backend)
{
   if constexpr ( Type == MatrixAssemblyType::BSR )
   {
      return GenericBSRAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule,
         std::move( backend ) );
   }
   else if constexpr ( Type == MatrixAssemblyType::SGBSR )
   {
      return GenericSGBSRAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule,
         std::move( backend ) );
   }
   else if constexpr ( Type == MatrixAssemblyType::RawCOO )
   {
      (void) backend;
      return GenericRawCOOAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule );
   }
   else if constexpr ( Type == MatrixAssemblyType::COO )
   {
      return GenericCOOAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule,
         std::move( backend ) );
   }
   else if constexpr ( Type == MatrixAssemblyType::CSR )
   {
      return GenericCSRAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule,
         std::move( backend ) );
   }
#ifdef GENDIL_USE_HYPRE
   else if constexpr ( Type == MatrixAssemblyType::HypreCSR )
   {
      return GenericHypreCSRAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule,
         std::move( backend ) );
   }
#endif
   else if constexpr ( Type == MatrixAssemblyType::CSC )
   {
      return GenericCSCAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule,
         std::move( backend ) );
   }
   else
   {
      static_assert(
         dependent_false_value_v< Type >,
         "AssembleSparseMatrix: requested matrix assembly type is not implemented yet." );
   }
}

/**
 * @brief Assemble a sparse matrix with the format's default application backend.
 *
 * @param[in] weak_form Weak form to assemble.
 * @param[in] wf_ctx Field, space, and integration-domain bindings.
 * @param[in] integration_rule Quadrature used to evaluate the form.
 * @tparam Type Requested @ref MatrixAssemblyType.
 * @tparam KernelPolicy Host or device assembly execution policy.
 * @return An owning sparse matrix using the backend from @ref MakeDefaultBackendFor.
 */
template<
   MatrixAssemblyType Type,
   class KernelPolicy,
   class WeakForm,
   class WeakFormContext,
   class IntegrationRule >
auto AssembleSparseMatrix(
   const WeakForm& weak_form,
   const WeakFormContext& wf_ctx,
   const IntegrationRule& integration_rule)
{
   return AssembleSparseMatrix<Type, KernelPolicy>(
      weak_form,
      wf_ctx,
      integration_rule,
      MakeDefaultBackendFor< Type >( weak_form, wf_ctx ) );
}

/**
 * @brief Construct a sparse matrix using coordinate selection and global insertions.
 *
 * @param[in] weak_form Weak form whose contributions are assembled.
 * @param[in] wf_ctx Field, space, and integration-domain bindings.
 * @param[in] integration_rule Quadrature used to evaluate the form.
 * @param[in] backend Application backend stored in the canonical result;
 * ignored for @c MatrixAssemblyType::RawCOO.
 * @param[in] policy Coordinate-selection and insertion policy, or a @ref Compose result.
 * @tparam Type Requested RawCOO-derived @ref MatrixAssemblyType.
 * @tparam KernelPolicy Host or device assembly execution policy.
 * @return An owning sparse matrix after applying @p policy to its contributions.
 *
 * Policies choose @c FilterStage::Local or @c FilterStage::Global stages.
 * @c MatrixAssemblyType::RawCOO retains duplicates;
 * canonical formats reduce only after every policy has completed.
 */
template<
   MatrixAssemblyType Type,
   class KernelPolicy,
   class WeakForm,
   class WeakFormContext,
   class IntegrationRule,
   class Backend,
   class Policy>
requires details::IsOutputPolicy<Policy>
auto AssembleSparseMatrix(
   const WeakForm& weak_form,
   const WeakFormContext& wf_ctx,
   const IntegrationRule& integration_rule,
   Backend backend,
   const Policy& policy)
{
   constexpr bool supported = Type == MatrixAssemblyType::RawCOO ||
      Type == MatrixAssemblyType::COO || Type == MatrixAssemblyType::CSR ||
      Type == MatrixAssemblyType::CSC
#ifdef GENDIL_USE_HYPRE
      || Type == MatrixAssemblyType::HypreCSR
#endif
      ;
   static_assert(supported,
      "Output construction policies support only RawCOO-derived formats.");
   if constexpr (supported)
   {
      constexpr bool device = is_device_configuration_v<KernelPolicy>;
      auto bound = details::BindOutputPolicies<device>(policy);
      auto raw = GenericRawCOOAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule,
         bound);
      raw = details::ApplyRawCOOOutputPolicies<KernelPolicy>(std::move(raw), bound);
      if constexpr (Type == MatrixAssemblyType::RawCOO)
      {
         (void)backend;
         return raw;
      }
      else if constexpr (Type == MatrixAssemblyType::COO)
         return FinalizeRawCOOToCOO<KernelPolicy>(raw, std::move(backend));
      else if constexpr (Type == MatrixAssemblyType::CSR)
         return FinalizeRawCOOToCSR<KernelPolicy>(raw, std::move(backend));
      else if constexpr (Type == MatrixAssemblyType::CSC)
         return FinalizeRawCOOToCSC<KernelPolicy>(raw, std::move(backend));
#ifdef GENDIL_USE_HYPRE
      else if constexpr (Type == MatrixAssemblyType::HypreCSR)
         return FinalizeRawCOOToHypreCSR<KernelPolicy>(raw, std::move(backend));
#endif
   }
}

/**
 * @brief Use the format's default backend with an output-construction policy.
 *
 * @param[in] weak_form Weak form to assemble.
 * @param[in] wf_ctx Field, space, and integration-domain bindings.
 * @param[in] integration_rule Quadrature used to evaluate the form.
 * @param[in] policy Coordinate-selection and insertion policy, or a @ref Compose result.
 * @tparam Type Requested RawCOO-derived @ref MatrixAssemblyType.
 * @tparam KernelPolicy Host or device assembly execution policy.
 * @return An owning selected matrix using the backend from @ref MakeDefaultBackendFor.
 */
template<
   MatrixAssemblyType Type,
   class KernelPolicy,
   class WeakForm,
   class WeakFormContext,
   class IntegrationRule,
   class Policy>
requires details::IsOutputPolicy<Policy>
auto AssembleSparseMatrix(
   const WeakForm& weak_form,
   const WeakFormContext& wf_ctx,
   const IntegrationRule& integration_rule,
   const Policy& policy)
{
   return AssembleSparseMatrix<Type, KernelPolicy>(
      weak_form,
      wf_ctx,
      integration_rule,
      MakeDefaultBackendFor<Type>(weak_form, wf_ctx),
      policy);
}

/**
 * @brief Assemble element-self contributions with a supplied application backend.
 *
 * @param[in] weak_form Weak form supplying the element and facet contributions.
 * @param[in] wf_ctx Field, space, and integration-domain bindings.
 * @param[in] integration_rule Quadrature used to evaluate the form.
 * @param[in] backend Application backend; ignored for @c MatrixAssemblyType::RawCOO.
 * @tparam Type Requested @ref MatrixAssemblyType.
 * @tparam KernelPolicy Host or device assembly execution policy.
 * @return An owning sparse matrix containing the element-self blocks.
 */
template<
   MatrixAssemblyType Type,
   class KernelPolicy,
   class WeakForm,
   class WeakFormContext,
   class IntegrationRule,
   typename Backend >
auto GenericElementBlockDiagonalAssembly(
   const WeakForm& weak_form,
   const WeakFormContext& wf_ctx,
   const IntegrationRule& integration_rule,
   Backend backend)
{
   if constexpr (Type == MatrixAssemblyType::BSR)
   {
      return GenericBSRElementBlockDiagonalAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule,
         std::move( backend ));
   }
   else if constexpr (Type == MatrixAssemblyType::SGBSR)
   {
      return GenericSGBSRElementBlockDiagonalAssembly<KernelPolicy>(
         weak_form,
         wf_ctx,
         integration_rule,
         std::move( backend ));
   }
   else
   {
      auto raw_coo =
         GenericRawCOOElementBlockDiagonalAssembly<KernelPolicy>(
            weak_form,
            wf_ctx,
            integration_rule);

      if constexpr (Type == MatrixAssemblyType::RawCOO)
      {
         (void)backend;
         return raw_coo;
      }
      else if constexpr (Type == MatrixAssemblyType::COO)
      {
         auto matrix =
            FinalizeRawCOOToCOO< KernelPolicy >(
               raw_coo,
               std::move( backend ));
         return matrix;
      }
      else if constexpr (Type == MatrixAssemblyType::CSR)
      {
         auto matrix =
            FinalizeRawCOOToCSR< KernelPolicy >(
               raw_coo,
               std::move( backend ));
         return matrix;
      }
#ifdef GENDIL_USE_HYPRE
      else if constexpr (Type == MatrixAssemblyType::HypreCSR)
      {
         auto matrix =
            FinalizeRawCOOToHypreCSR< KernelPolicy >(
               raw_coo,
               std::move( backend ));
         return matrix;
      }
#endif
      else if constexpr (Type == MatrixAssemblyType::CSC)
      {
         auto matrix =
            FinalizeRawCOOToCSC< KernelPolicy >(
               raw_coo,
               std::move( backend ));
         return matrix;
      }
      else
      {
         static_assert(
            dependent_false_value_v<Type>,
            "GenericElementBlockDiagonalAssembly: requested matrix "
            "assembly type is not implemented yet.");
      }
   }
}

/**
 * @brief Assemble element-self contributions with the format's default backend.
 *
 * @param[in] weak_form Weak form supplying the element and facet contributions.
 * @param[in] wf_ctx Field, space, and integration-domain bindings.
 * @param[in] integration_rule Quadrature used to evaluate the form.
 * @tparam Type Requested @ref MatrixAssemblyType.
 * @tparam KernelPolicy Host or device assembly execution policy.
 * @return An owning matrix of element-self blocks, using @ref MakeDefaultBackendFor.
 */
template<
   MatrixAssemblyType Type,
   class KernelPolicy,
   class WeakForm,
   class WeakFormContext,
   class IntegrationRule >
auto GenericElementBlockDiagonalAssembly(
   const WeakForm& weak_form,
   const WeakFormContext& wf_ctx,
   const IntegrationRule& integration_rule)
{
   return GenericElementBlockDiagonalAssembly<Type, KernelPolicy>(
      weak_form,
      wf_ctx,
      integration_rule,
      MakeDefaultBackendFor< Type >( weak_form, wf_ctx ) );
}

} // namespace gendil
