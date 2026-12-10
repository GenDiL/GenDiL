// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

#include "gendil/prelude.hpp"
#include "gendil/FiniteElementMethod/Restrictions/globaldofindex.hpp"
#include "gendil/FiniteElementMethod/Restrictions/restrictionoperations.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/localrestrictionentrylayout.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcoolayout.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/localdoforientation.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/assemblyentryvisitor.hpp"
#include "gendil/FiniteElementMethod/MatrixFreeOperators/KernelOperators/LoopHelpers/localdofloop.hpp"

#include <limits>

namespace gendil {

namespace details {

template < typename COOBuffer >
GENDIL_HOST_DEVICE
void AssertRawCOOCoordinateWriteIsConsistent(
   const COOBuffer & buffer,
   const GlobalIndex raw_index,
   const GlobalIndex algebraic_row,
   const GlobalIndex algebraic_col )
{
#ifndef NDEBUG
   using Buffer = std::remove_cvref_t< COOBuffer >;
   using IndexType = typename Buffer::index_type;
   const IndexType row = static_cast< IndexType >( algebraic_row );
   const IndexType col = static_cast< IndexType >( algebraic_col );
   constexpr IndexType unset = std::numeric_limits< IndexType >::max();
   const bool initialized =
      buffer.rows[raw_index] != unset || buffer.cols[raw_index] != unset;
   GENDIL_ASSERT(
      !initialized ||
         ( buffer.rows[raw_index] == row &&
           buffer.cols[raw_index] == col ),
      "Every RawCOO slot must retain one stable algebraic coordinate pair." );
#else
   (void)buffer;
   (void)raw_index;
   (void)algebraic_row;
   (void)algebraic_col;
#endif
}

template<class Target, class Value>
GENDIL_HOST_DEVICE void WriteRawCOOContribution(Target& target,
   GlobalIndex logical, GlobalIndex row, GlobalIndex col, const Value& value)
{
   using Index = typename Target::index_type;
   using Scalar = typename Target::value_type;
   GENDIL_VERIFY(logical < target.slot_map.SourceCapacity(target.nnz_raw),
      "RawCOO logical slot exceeds its source capacity.");
   const auto destination = target.slot_map(logical);
   if (destination == RawCOOInactiveOffset) { return; }
   GENDIL_VERIFY(destination < static_cast<GlobalIndex>(target.nnz_raw),
      "RawCOO emission exceeds its allocated storage.");
   GENDIL_ASSERT(row < static_cast<GlobalIndex>(target.num_rows) &&
      col < static_cast<GlobalIndex>(target.num_cols),
      "RawCOO coordinate exceeds the algebraic extent.");
   AssertRawCOOCoordinateWriteIsConsistent(target, destination, row, col);
   target.rows[destination] = static_cast<Index>(row);
   target.cols[destination] = static_cast<Index>(col);
   target.values[destination] += static_cast<Scalar>(value);
}

} // namespace details

template <
   typename KernelContext,
   typename TrialFESpace,
   typename TestFESpace,
   typename TrialDofDescriptor,
   typename ElementVector,
   typename COOBuffer >
requires is_local_dof_descriptor_v< TrialDofDescriptor >
GENDIL_HOST_DEVICE
void AddRawCOOBlockEntries(
   const KernelContext & kernel_context,
   const TrialFESpace & trial_fe_space,
   const TestFESpace & test_fe_space,
   const GlobalIndex & row_element_index,
   const GlobalIndex & col_element_index,
   const TrialDofDescriptor & trial_dof,
   const ElementVector & y,
   const GlobalIndex raw_entry_base,
   COOBuffer & coo_buffer )
{
   constexpr GlobalIndex ntest = CountElementRestrictionEntries<TestFESpace>();
   GENDIL_VERIFY(IsActiveRawCOOOffset(raw_entry_base, coo_buffer.block_entry_count,
      coo_buffer.slot_map.SourceCapacity(coo_buffer.nnz_raw)),
      "RawCOO emission received an inactive source block.");
   details::VisitAssemblyBlockEntries(kernel_context, trial_fe_space, test_fe_space,
      row_element_index, col_element_index, trial_dof, y,
      [](const auto& dof) { return dof; },
      [&](GlobalIndex r, GlobalIndex t, GlobalIndex row, GlobalIndex col, const auto& value)
      {
         details::WriteRawCOOContribution(coo_buffer,
            raw_entry_base + t * ntest + r, row, col, value);
      });
}

/**
 * @brief Emit one reference-local face block through native oriented DoFs.
 *
 * Orientation is applied before restriction visitation. Local restriction
 * entries are then flattened in deterministic native-row order, so cardinality
 * lookup, visitation, global coordinates, and slot placement use one convention.
 */
template <
   typename KernelContext,
   typename TrialFESpace,
   typename TestFESpace,
   typename TrialOrientation,
   typename TestOrientation,
   typename TrialDofDescriptor,
   typename ElementVector,
   typename ValueType,
   typename IndexType,
   typename SlotMap >
requires is_local_dof_descriptor_v<TrialDofDescriptor>
GENDIL_HOST_DEVICE
void AddOrientedRawCOOEntityBlockEntries(
   const KernelContext& kernel_context,
   const TrialFESpace& trial_fe_space,
   const TestFESpace& test_fe_space,
   const GlobalIndex row_element_index,
   const GlobalIndex col_element_index,
   const TrialOrientation& trial_orientation,
   const TestOrientation& test_orientation,
   const TrialDofDescriptor& reference_trial_dof,
   const ElementVector& reference_residual,
   const GlobalIndex entity_index,
   RawCOOEntityBlockTarget<ValueType, IndexType, SlotMap>& target )
{
   constexpr GlobalIndex ntest = CountElementRestrictionEntries<TestFESpace>();
   const auto base = RawCOOEntityBlockOffset(target, entity_index);
   const auto native_trial = OrientReferenceDofToNative(
      trial_fe_space, reference_trial_dof, trial_orientation);
   details::VisitAssemblyBlockEntries(kernel_context, trial_fe_space, test_fe_space,
      row_element_index, col_element_index, native_trial, reference_residual,
      [&](const auto& dof) { return OrientReferenceDofToNative(test_fe_space, dof, test_orientation); },
      [&](GlobalIndex r, GlobalIndex t, GlobalIndex row, GlobalIndex col, const auto& value)
      {
         details::WriteRawCOOContribution(target, base + t * ntest + r, row, col, value);
      });
}

template<class Kernel, class Trial, class Test, class TrialOrientation,
   class TestOrientation, class TrialDof, class Residual, class Value, class Index, class Map>
GENDIL_HOST_DEVICE void AddOrientedAssemblyEntityBlockEntries(
   const Kernel& kernel, const Trial& trial, const Test& test,
   GlobalIndex row_element, GlobalIndex col_element,
   const TrialOrientation& trial_orientation, const TestOrientation& test_orientation,
   const TrialDof& trial_dof, const Residual& residual, GlobalIndex entity,
   RawCOOEntityBlockTarget<Value, Index, Map>& target)
{
   AddOrientedRawCOOEntityBlockEntries(kernel, trial, test, row_element, col_element,
      trial_orientation, test_orientation, trial_dof, residual, entity, target);
}

template <
   typename KernelContext,
   typename TrialFESpace,
   typename TestFESpace,
   typename TrialDofDescriptor,
   typename ElementVector,
   typename ValueType,
   typename IndexType,
   typename SlotMap >
requires is_local_dof_descriptor_v< TrialDofDescriptor >
GENDIL_HOST_DEVICE
void AddSparseMatrixEntry(
   const KernelContext & kernel_context,
   const TrialFESpace & trial_fe_space,
   const TestFESpace & test_fe_space,
   const GlobalIndex & element_index,
   const TrialDofDescriptor & trial_dof,
   const ElementVector & y,
   RawCOOAssemblyTarget< ValueType, IndexType, SlotMap > & coo_target )
{
   const GlobalIndex raw_entry_base =
      RawCOODiagonalBlockOffset( coo_target, element_index );

   AddRawCOOBlockEntries(
      kernel_context,
      trial_fe_space,
      test_fe_space,
      element_index,
      element_index,
      trial_dof,
      y,
      raw_entry_base,
      coo_target );
}

template <
   typename KernelContext,
   typename TrialFESpace,
   typename TestFESpace,
   typename FaceInfo,
   typename TrialDofDescriptor,
   typename ElementVector,
   typename ValueType,
   typename IndexType,
   typename SlotMap >
requires is_local_dof_descriptor_v< TrialDofDescriptor >
GENDIL_HOST_DEVICE
void AddSparseMatrixEntry(
   const KernelContext & kernel_context,
   const TrialFESpace & trial_fe_space,
   const TestFESpace & test_fe_space,
   const GlobalIndex & element_index,
   const FaceInfo & face_info,
   const TrialDofDescriptor & trial_dof,
   const ElementVector & y,
   RawCOOAssemblyTarget< ValueType, IndexType, SlotMap > & coo_target )
{
   const GlobalIndex raw_entry_base =
      RawCOOOffdiagBlockOffset(
         coo_target,
         element_index,
         face_info );
   const GlobalIndex neighbor_element_index =
      face_info.NeighborSide().GetCellIndex();

   AddRawCOOBlockEntries(
      kernel_context,
      trial_fe_space,
      test_fe_space,
      element_index,
      neighbor_element_index,
      trial_dof,
      y,
      raw_entry_base,
      coo_target );
}

} // namespace gendil
