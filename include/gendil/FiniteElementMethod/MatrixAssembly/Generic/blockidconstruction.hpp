// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

/**
 * @file
 * @brief Construct disjoint DoF groups from finite-element restrictions.
 *
 * Cell/component restrictions supply algebraic indices for native local rows.
 * Enumeration reads them in the requested execution space; integer metadata is
 * then grouped on the host. The returned @ref gendil::SyncHostDeviceArray owns
 * one block label per algebraic DoF. No geometry or matrix values are read.
 * See @ref gendil::MakeNodalBlockIds and @ref gendil::MakeElementBlockIds for the
 * public helpers.
 */

#include "gendil/FiniteElementMethod/componentfiniteelementspace.hpp"
#include "gendil/FiniteElementMethod/Restrictions/restrictionvalidation.hpp"
#include "gendil/FiniteElementMethod/Restrictions/restrictiontraits.hpp"
#include "gendil/FiniteElementMethod/Restrictions/RestrictionTypes/restrictionunitweight.hpp"
#include "gendil/FiniteElementMethod/ShapeFunctions/tensorshapefunctions.hpp"
#include "gendil/Utilities/KernelContext/kernelplacementtraits.hpp"
#include "gendil/Utilities/Loop/kernelloop.hpp"
#include "gendil/Utilities/MemoryManagement/synchostdevicearray.hpp"
#include "gendil/Utilities/checkedarithmetic.hpp"
#include "gendil/Utilities/tensorindex.hpp"

#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace gendil::block_ids_detail {

inline constexpr GlobalIndex inactive = std::numeric_limits<GlobalIndex>::max();

template<class Shapes, class = void>
struct NodalGrid
{
   static constexpr bool valid = false;
   using points = void;
   using shape = void;
};

template<class... Axis>
struct NodalGrid<TensorShapeFunctions<Axis...>, std::void_t<typename Axis::points...>>
{
   static constexpr bool valid = (requires(Integer i) {
      Axis::points::GetNumPoints();
      Axis::points::GetCoord(i);
   } && ...);
   using points = std::tuple<typename Axis::points...>;
   using shape = typename TensorShapeFunctions<Axis...>::dof_shape;
};

template<class CellSpace, class Visitor>
void ForEachComponent(const CellSpace& space, Visitor&& visit)
{
   if constexpr (is_vector_finite_element_space_v<CellSpace>)
      ForEachComponentFiniteElementSpace(space, visit);
   else
      visit(std::integral_constant<size_t, 0>{}, space);
}

/**
 * @brief Locate one cell part's component-major rows in the enumeration buffer.
 *
 * @c elements is the element count; @c begins and @c local_dofs give each
 * component's buffer offset and number of local DoFs per element. Components
 * may have different local sizes for element grouping; @c ValidateNodalGrid
 * requires matching grids for nodal grouping.
 */
struct PartRows
{
   GlobalIndex elements;
   std::vector<GlobalIndex> begins;
   std::vector<GlobalIndex> local_dofs;
};

template<class CellSpace, size_t Component,
         bool Vector = is_vector_finite_element_space_v<CellSpace>>
struct ScalarComponent
{
   using type = CellSpace;
};

template<class CellSpace, size_t Component>
struct ScalarComponent<CellSpace, Component, true>
{
   using type = std::remove_cvref_t<decltype(
      GetComponentFiniteElementSpace<Component>(std::declval<const CellSpace&>()))>;
};

template<class CellSpace, size_t Component>
using ComponentGrid = NodalGrid<finite_element_space_shape_functions_t<
   typename ScalarComponent<CellSpace, Component>::type>>;

template<class CellSpace, size_t... Component>
consteval bool MatchingComponentGrids(std::index_sequence<Component...>)
{
   using Reference = ComponentGrid<CellSpace, 0>;
   return ((ComponentGrid<CellSpace, Component>::valid &&
      std::is_same_v<typename Reference::points, typename ComponentGrid<CellSpace, Component>::points> &&
      std::is_same_v<typename Reference::shape, typename ComponentGrid<CellSpace, Component>::shape>) && ...);
}

template<bool Nodal, class CellSpace>
void ValidateNodalGrid()
{
   if constexpr (Nodal)
   {
      using Reference = ComponentGrid<CellSpace, 0>;
      static_assert(Reference::valid,
         "Nodal block IDs require tensor-product nodal elements.");
      // This is a type check: no mesh, geometry, or restriction storage is read.
      if constexpr (is_vector_finite_element_space_v<CellSpace>)
      {
         static_assert(MatchingComponentGrids<CellSpace>(
            std::make_index_sequence<finite_element_space_shape_functions_t<CellSpace>::vector_dim>{}),
            "Nodal block IDs require matching component nodal grids.");
      }
   }
}

/**
 * @brief Write algebraic DoF indices for one component's native local rows.
 *
 * @param[in] space Scalar component space supplying the restriction.
 * @param[in] count Number of element-local rows to enumerate.
 * @param[out] indices Preallocated buffer for @p count indices in the selected
 * memory space. A row that does not visit exactly one entry receives @c inactive.
 * @tparam OnDevice Select device execution when @c true, host execution otherwise.
 * @tparam ScalarSpace Scalar finite-element component space with a restriction.
 *
 * Device enumeration is asynchronous; the caller must wait before reading or
 * releasing @p indices and the tables borrowed by @p space.
 */
template<bool OnDevice, class ScalarSpace>
void Enumerate(const ScalarSpace& space, GlobalIndex count, GlobalIndex* indices)
{
   using Shape = typename finite_element_space_shape_functions_t<ScalarSpace>::dof_shape;
   constexpr GlobalIndex local_dofs = Product(Shape{});
   const auto restriction = GetRestriction(space);
   KernelLoop<OnDevice>(count, [=] GENDIL_HOST_DEVICE (GlobalIndex row) {
      GlobalIndex global = inactive;
      GlobalIndex visits = 0;
      ForEachRestrictionEntry(restriction,
         row / local_dofs,
         UnflattenMultiIndex<Shape>(row % local_dofs),
         [&](GlobalIndex index, const auto& weight) {
            static_assert(std::is_same_v<std::remove_cvref_t<decltype(weight)>, RestrictionUnitWeight>,
               "Block IDs require one-entry unit-weight restrictions.");
            global = index;
            ++visits;
         });
      indices[row] = visits == 1 ? global : inactive;
   });
}

/**
 * @brief Remember a shared node's first complete tuple of component DoFs.
 *
 * @c begin locates its first component in the enumeration buffer, @c stride
 * advances to the next component, and @c components records the tuple size.
 * @ref Group compares later occurrences with this tuple to detect inconsistent
 * sharing between components. An unused record has @c begin equal to @c inactive.
 */
struct NodeRepresentative
{
   GlobalIndex begin = inactive;
   GlobalIndex stride = 0;
   size_t components = 0;
};

/**
 * @brief Validate memberships and assign one label to every algebraic DoF.
 *
 * @param[in] parts @ref PartRows layouts for all cell parts.
 * @param[in] indices Host enumeration buffer described by @p parts.
 * @param[in] extent Full algebraic DoF extent, including gaps.
 * @param[out] labels Host buffer of @p extent entries, fully overwritten with
 * group labels; unrepresented indices receive distinct singleton labels.
 * @tparam Nodal Group components by node when @c true, by element otherwise.
 */
template<bool Nodal>
void Group(const std::vector<PartRows>& parts,
           const GlobalIndex* indices,
           GlobalIndex extent,
           GlobalIndex* labels)
{
   KernelLoop<false>(extent, [=](GlobalIndex i) { labels[i] = i; });
   std::vector<GlobalIndex> owner(extent, inactive), component_owner(extent, inactive);
   std::vector<NodeRepresentative> nodes;
   if constexpr (Nodal)
   {
      (void)CheckedMultiply(extent, GlobalIndex{sizeof(NodeRepresentative)},
         "Block-ID metadata allocation overflow.");
      nodes.resize(extent);
   }
   GlobalIndex element_begin = 0;
   for (const auto& part : parts)
   {
      const auto components = part.begins.size();
      for (GlobalIndex element = 0; element < part.elements; ++element)
      {
         const auto groups = Nodal ? part.local_dofs[0] : GlobalIndex{1};
         for (GlobalIndex node = 0; node < groups; ++node)
         {
            const auto first = part.begins[0] + element * part.local_dofs[0] + node;
            const auto anchor = indices[first];
            GENDIL_VERIFY(anchor < extent,
               "Block-ID construction produced an out-of-range global DoF.");
            const auto group = Nodal ? anchor : element_begin + element;
            if constexpr (Nodal)
            {
               auto& representative = nodes[anchor];
               if (representative.begin == inactive)
                  representative = {first, part.elements * part.local_dofs[0], components};
               GENDIL_VERIFY(representative.components == components,
                  "Nodal block IDs require consistent shared-node component membership.");
            }
            for (size_t component = 0; component < components; ++component)
            {
               const auto count = Nodal ? GlobalIndex{1} : part.local_dofs[component];
               for (GlobalIndex local = 0; local < count; ++local)
               {
                  const auto global = indices[part.begins[component] +
                     element * part.local_dofs[component] + (Nodal ? node : local)];
                  GENDIL_VERIFY(global < extent,
                     "Block-ID construction produced an out-of-range global DoF.");
                  GENDIL_VERIFY(component_owner[global] == inactive || component_owner[global] == component,
                     "Block IDs reject aliases between vector components.");
                  component_owner[global] = component;
                  if constexpr (Nodal)
                  {
                     const auto& representative = nodes[anchor];
                     GENDIL_VERIFY((owner[global] == inactive || owner[global] == group) &&
                        indices[representative.begin + component * representative.stride] == global,
                        "Nodal block IDs require consistent shared-node component membership.");
                  }
                  else
                  {
                     GENDIL_VERIFY(owner[global] == inactive || owner[global] == group,
                        "Element block IDs require DoFs that are not shared between elements.");
                  }
                  owner[global] = group;
                  labels[global] = anchor;
               }
            }
         }
      }
      element_begin = CheckedAdd(element_begin, part.elements, "Block-ID element count overflow.");
   }
}

template<bool Nodal, class KernelPolicy, class Space>
auto Make(const Space& space)
{
   static_assert(is_host_configuration_v<KernelPolicy> != is_device_configuration_v<KernelPolicy>,
      "Block IDs require a host or device kernel policy.");
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   const auto extent = GetAlgebraicDofExtent(space);
   std::vector<PartRows> parts;
   GlobalIndex rows = 0, elements = 0;
   ForEachHomogeneousSpace(space, [&](const auto& cell_space) {
      using CellSpace = std::remove_cvref_t<decltype(cell_space)>;
      ValidateNodalGrid<Nodal, CellSpace>();
      const auto count = static_cast<GlobalIndex>(cell_space.GetNumberOfFiniteElements());
      elements = CheckedAdd(elements, count, "Block-ID element count overflow.");
      PartRows part{count, {}, {}};
      ForEachComponent(cell_space, [&](auto, const auto& component_space) {
         using ScalarSpace = std::remove_cvref_t<decltype(component_space)>;
         using Restriction = typename ScalarSpace::restriction_type;
         using Shape = typename finite_element_space_shape_functions_t<ScalarSpace>::dof_shape;
         static_assert(static_restriction_entry_count_v<Restriction> == 1,
            "Block IDs require one-entry unit-weight restrictions.");
         constexpr GlobalIndex local_dofs = Product(Shape{});
         static_assert(local_dofs > 0, "Block IDs require nonempty local DoF shapes.");
         GENDIL_VERIFY(GetAlgebraicDofExtent(component_space) == extent,
            "Block-ID construction requires matching algebraic extents.");
         ValidateRestrictionMemoryAccess<device>(GetRestriction(component_space), count);
         part.begins.push_back(rows);
         part.local_dofs.push_back(local_dofs);
         rows = CheckedAdd(rows, CheckedMultiply(count, local_dofs, "Block-ID row count overflow."),
            "Block-ID row count overflow.");
      });
      parts.push_back(std::move(part));
   });
   (void)CheckedMultiply(rows, GlobalIndex{sizeof(GlobalIndex)}, "Block-ID metadata allocation overflow.");
   (void)CheckedMultiply(extent, GlobalIndex{sizeof(GlobalIndex)}, "Block-ID metadata allocation overflow.");
   auto enumeration = MakeSyncHostDeviceArray<GlobalIndex>(rows);
   auto* destination = [&] {
      if constexpr (device) return WriteDevice(enumeration);
      else return WriteHost(enumeration);
   }();
   size_t part_index = 0;
   ForEachHomogeneousSpace(space, [&](const auto& cell_space) {
      const auto& part = parts[part_index++];
      ForEachComponent(cell_space, [&](auto component, const auto& component_space) {
         const auto count = part.elements * part.local_dofs[component];
         if (count) Enumerate<device>(component_space, count, destination + part.begins[component]);
      });
   });
   if constexpr (device) { GENDIL_DEVICE_SYNC; }
   auto labels = MakeSyncHostDeviceArray<GlobalIndex>(extent);
   Group<Nodal>(parts, ReadHost(enumeration), extent, WriteHost(labels));
   if constexpr (device)
   {
      (void)ReadDevice(labels);
      GENDIL_DEVICE_SYNC;
   }
   return labels;
}

} // namespace gendil::block_ids_detail
