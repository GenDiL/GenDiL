// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

/**
 * @file
 * @brief Choose nodal or element blocks for block-diagonal matrix construction.
 *
 * Supply a finite-element space to @ref MakeNodalBlockIds or
 * @ref MakeElementBlockIds to obtain an owning @ref SyncHostDeviceArray with
 * one label per algebraic DoF. Equal labels identify DoFs in the same block.
 * Pass the array to @ref BlockDiagonalSelection to retain their matrix couplings:
 *
 * @code
 * auto block_ids = MakeElementBlockIds<KernelPolicy>(space);
 * auto requests = Outputs(
 *    Output<CSR>(),
 *    Output<CSR>(BlockDiagonalSelection{block_ids}));
 * @endcode
 *
 * Keep @c block_ids alive and unchanged during assembly or preparation. The
 * helpers choose groups; they do not assemble matrices or apply inverses.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/blockidconstruction.hpp"

namespace gendil {

/**
 * @brief Group vector components at each finite-element node.
 *
 * @param[in] space Scalar or componentwise vector space, including mixed cell
 * parts, whose node membership is obtained from its restriction indices.
 * @return An owning @ref SyncHostDeviceArray with one block label per algebraic
 * DoF, using the full algebraic extent and numbering of @p space.
 * Each node joins its component DoFs; a scalar node forms a singleton block.
 * Unrepresented indices are also distinct singletons. Label numbers themselves
 * have no meaning beyond equality and need not be consecutive.
 *
 * @tparam KernelPolicy Host or device execution policy for reading restrictions.
 * @tparam Space A @ref FiniteElementSpace or @ref MixedFiniteElementSpace type.
 *
 * @code
 * auto block_ids = MakeNodalBlockIds<KernelPolicy>(vector_space);
 * // Component-major DoFs [u0,u1,v0,v1] form groups {0,2} and {1,3}.
 * auto policy = BlockDiagonalSelection{block_ids};
 * @endcode
 *
 * Each cell part must use tensor-product nodal bases with identical per-axis
 * point types and DoF shapes across components. Shared H1 nodes are supported
 * when every occurrence has the same complete tuple of component DoFs. Aliases
 * between components or inconsistent sharing are rejected. Nodes are matched
 * through restrictions, not physical-coordinate comparisons: coincident DG
 * nodes remain distinct. Different cell parts may use different nodal grids.
 *
 * Restrictions must have one entry with @ref RestrictionUnitWeight per
 * local row. Signed, weighted, and multi-entry restrictions are unsupported.
 * @p KernelPolicy selects where restriction indices are read; borrowed tables
 * must be accessible there. Only integer metadata passes through the host for
 * grouping. The returned owner is ready in the selected execution space, and
 * device work completes before return. @p space and its borrowed tables are
 * unchanged.
 *
 * @see MakeElementBlockIds, BlockDiagonalSelection
 */
template<class KernelPolicy, class Space>
auto MakeNodalBlockIds(const Space& space)
{
   return block_ids_detail::Make<true, KernelPolicy>(space);
}

/**
 * @brief Group all component DoFs of each element into one block.
 *
 * @param[in] space Scalar or componentwise vector space whose algebraic DoFs
 * are not shared between elements. Mixed cell parts are supported.
 * @return An owning @ref SyncHostDeviceArray with one block label per algebraic
 * DoF, grouping all components of each element together.
 * Mixed cell parts have distinct element identities;
 * component orders may differ. Extents, gaps, ownership, and memory placement
 * follow @ref MakeNodalBlockIds. Nodal bases are not required for element grouping.
 *
 * @tparam KernelPolicy Host or device execution policy for reading restrictions.
 * @tparam Space A @ref FiniteElementSpace or @ref MixedFiniteElementSpace type.
 *
 * @code
 * auto block_ids = MakeElementBlockIds<KernelPolicy>(dg_space);
 * auto policy = BlockDiagonalSelection{block_ids};
 * @endcode
 *
 * Requires one-entry restrictions with @ref RestrictionUnitWeight.
 * Membership is validated using the actual restriction indices, including
 * across mixed parts. Shared H1 DoFs and aliases between vector components are
 * rejected. Disjoint indirect restrictions are supported. Local element
 * grouping is independent of geometry and includes all component DoFs even
 * when their global indices are not contiguous.
 *
 * @see MakeNodalBlockIds, BlockDiagonalSelection
 */
template<class KernelPolicy, class Space>
auto MakeElementBlockIds(const Space& space)
{
   return block_ids_detail::Make<false, KernelPolicy>(space);
}

} // namespace gendil
