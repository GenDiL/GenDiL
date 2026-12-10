// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Build prescribed nodal values for Dirichlet lifting.
 *
 * InterpolateEssentialValues samples a scalar or vector function only at the
 * finite-element nodes selected by an EssentialDofs set. It produces an
 * algebraic vector that can be reused by UpdateDirichletRhs:
 *
 * @code
 * // A one-dimensional space; essential uses its algebraic numbering and extent.
 * auto g = MakeCoefficient<"boundary", PhysicalCoordinates>(
 *    [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x) { return x[0] * x[0]; });
 * Vector prescribed(essential.NumDofs());
 * InterpolateEssentialValues<SerialKernelConfiguration>(
 *    essential, space, g, prescribed);
 * @endcode
 *
 * Free entries, including gaps in the space's numbering, are set to zero.
 * Sampling uses the element's interpolation nodes. Coefficient inputs may
 * describe their physical/reference coordinates, cell index, or Jacobian.
 * Applying an operator later evaluates the resulting discrete lifting at that
 * operator's quadrature points. This helper uses no operator quadrature rule.
 * The weak-form RHS convenience overload is in the neighboring dirichletrhs.hpp.
 * Boundary discovery and selection of the essential indices remain with the
 * caller. See InterpolateNodalField for interpolation of a complete field.
 */

#include "gendil/Algebra/Constraints/essentialdofs.hpp"
#include "gendil/Algebra/staticalgebraconcepts.hpp"
#include "gendil/Utilities/KernelContext/kernelplacementtraits.hpp"
#include "gendil/Utilities/tensorproductdata.hpp"
#include "gendil/Meshes/Geometries/point.hpp"
#include "gendil/FiniteElementMethod/ShapeFunctions/tensorshapefunctions.hpp"
#include "gendil/FiniteElementMethod/MatrixFreeOperators/nodalinterpolation.hpp"
#include "gendil/FiniteElementMethod/WeakForm/coefficient.hpp"
#include "gendil/Utilities/Loop/kernelloop.hpp"
#include "gendil/Utilities/MathHelperFunctions/computeinverse.hpp"

#include <array>
#include <concepts>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace gendil {
namespace essential_values_detail {

inline constexpr GlobalIndex inactive = std::numeric_limits<GlobalIndex>::max();

// Reconstruct exact descriptors through their public metadata. This avoids
// name-bearing partial-specialization matching in CUDA and excludes raw callables.
template<class Input>
inline constexpr bool supported_input_v =
   std::is_same_v<std::remove_cvref_t<Input>, PhysicalCoordinates> ||
   std::is_same_v<std::remove_cvref_t<Input>, ReferenceCoordinates> ||
   std::is_same_v<std::remove_cvref_t<Input>, ElementIndex> ||
   std::is_same_v<std::remove_cvref_t<Input>, Jacobian> ||
   std::is_same_v<std::remove_cvref_t<Input>, JacobianDeterminant> ||
   std::is_same_v<std::remove_cvref_t<Input>, JacobianInverse>;

template<class G, class Inputs> struct DescriptorInputs
{
   static constexpr bool admitted = false;
};
template<class G, class... Inputs>
struct DescriptorInputs<G, std::tuple<Inputs...>>
{
   static constexpr bool admitted = std::is_same_v<G,
      Coefficient<G::name, G::field_shape, typename G::fn_type, Inputs...>> &&
      (supported_input_v<Inputs> && ...);
};
template<class G, class = void> struct CoefficientTraits
{
   static constexpr bool admitted = false;
};
template<class G>
struct CoefficientTraits<G, std::void_t<decltype(G::name), decltype(G::field_shape),
   typename G::fn_type, typename G::input_types>>
{
   static constexpr bool admitted = DescriptorInputs<G, typename G::input_types>::admitted &&
      (G::field_shape == FieldShape::Scalar || G::field_shape == FieldShape::Vector);
   static constexpr FieldShape shape = G::field_shape;
   using function_type = typename G::fn_type;
   using input_types = typename G::input_types;
};

// Math helper templates are not all constrained: a requires-expression alone
// would accept, for example, an unsupported 4-by-4 inverse. Admit representations
// whose complete determinant and inverse implementations are available.
template<class J> struct SupportedJacobian : std::false_type {};
template<> struct SupportedJacobian<Real> : std::true_type {};
template<size_t Dim>
struct SupportedJacobian<std::array<Real, Dim>> : std::bool_constant<(Dim > 0)> {};
template<size_t Dim>
struct SupportedJacobian<std::array<std::array<Real, Dim>, Dim>>
   : std::bool_constant<(Dim >= 1 && Dim <= 3)> {};
template<size_t Dim>
struct SupportedJacobian<Real[Dim][Dim]>
   : std::bool_constant<(Dim >= 1 && Dim <= 3)> {};
template<class... J>
struct SupportedJacobian<std::tuple<J...>>
   : std::bool_constant<(sizeof...(J) > 0) && (SupportedJacobian<J>::value && ...)> {};

struct EmptyContext {};
struct NodalElementContext { GlobalIndex element_index; };

template<class ScalarSpace>
struct NodalPointContext
{
   using Cell = typename ScalarSpace::mesh_type::cell_type;
   using Shapes = finite_element_space_shape_functions_t<ScalarSpace>;
   typename Cell::physical_coordinates X{};
   Point<Shapes::dim> reference_coordinates{};
   typename Cell::jacobian J_mesh{};
   typename Cell::jacobian inv_J_mesh{};
   Real det_J{};
};

template<class Input, class Point>
using NodalInput = decltype(GetCoefficientInput<Input>(
   std::declval<const EmptyContext&>(), std::declval<const EmptyContext&>(),
   std::declval<const EmptyContext&>(), std::declval<const NodalElementContext&>(),
   std::declval<const Point&>(), std::declval<const EmptyContext&>()));

template<class Inputs> struct InputRequirements;
template<class... Inputs>
struct InputRequirements<std::tuple<Inputs...>>
{
   template<class Input>
   static constexpr bool needs = (std::is_same_v<std::remove_cvref_t<Inputs>, Input> || ...);
   static constexpr bool geometry = needs<PhysicalCoordinates> || needs<Jacobian> ||
      needs<JacobianDeterminant> || needs<JacobianInverse>;
   static constexpr bool derivative = needs<JacobianDeterminant> || needs<JacobianInverse>;

   template<class Fn, class Point, bool Vector, size_t Components>
   static consteval bool ValidResult()
   {
      if constexpr (!std::is_invocable_v<const Fn&, NodalInput<Inputs, Point>...>) return false;
      else
      {
         using Result = std::invoke_result_t<const Fn&, NodalInput<Inputs, Point>...>;
         if constexpr (Vector)
            return StaticVector<Result, Real> && static_extent_v<Result> == Components;
         else return std::convertible_to<Result, Real>;
      }
   }
};

template<class Axis>
consteval bool HasNodalPoints()
{
   return requires(Integer i) {
      typename Axis::points;
      Axis::points::GetNumPoints();
      Axis::points::GetCoord(i);
   };
}

template<class ScalarSpace>
consteval bool ValidateScalarSpace()
{
   using Shapes = finite_element_space_shape_functions_t<ScalarSpace>;
   using Restriction = typename ScalarSpace::restriction_type;
   constexpr bool nodal = [] {
      if constexpr (!is_tensor_shape_functions_v<Shapes>) return false;
      else return []<size_t... Axis>(std::index_sequence<Axis...>) {
         return (HasNodalPoints<std::tuple_element_t<Axis,
            typename Shapes::shape_functions_1d_tuple>>() && ...);
      }(std::make_index_sequence<Shapes::dim>{});
   }();
   static_assert(nodal,
      "Essential-value interpolation requires tensor-product nodal elements.");
   constexpr bool restriction = static_restriction_entry_count_v<Restriction> == 1 &&
      restriction_supports_element_reference_view_v<Restriction>;
   static_assert(restriction,
      "Essential-value interpolation requires one-entry unit-weight nodal restrictions.");
   return nodal && restriction;
}

template<class CellSpace>
consteval size_t ComponentCount()
{
   using Shapes = finite_element_space_shape_functions_t<CellSpace>;
   if constexpr (is_vector_shape_functions_v<Shapes>) return Shapes::vector_dim;
   else return 1;
}

template<class ScalarSpace, class Traits, bool Vector, size_t Components>
consteval bool ValidateComponent()
{
   if constexpr (!ValidateScalarSpace<ScalarSpace>()) return false;
   else
   {
      using Requirements = InputRequirements<typename Traits::input_types>;
      using J = typename ScalarSpace::mesh_type::cell_type::jacobian;
      constexpr bool geometry = !Requirements::derivative || SupportedJacobian<J>::value;
      static_assert(geometry,
         "Essential-value interpolation requires a supported Jacobian representation for determinant or inverse inputs.");
      constexpr bool result = Requirements::template ValidResult<typename Traits::function_type,
         NodalPointContext<ScalarSpace>, Vector, Components>();
      static_assert(result,
         "Essential-value coefficient result does not match the finite-element space.");
      return geometry && result;
   }
}

template<class CellSpace, class G>
consteval bool ValidateCellSpace()
{
   using Traits = CoefficientTraits<G>;
   constexpr bool vector = is_vector_finite_element_space_v<CellSpace>;
   constexpr bool shape = vector ? Traits::shape == FieldShape::Vector :
                                  Traits::shape == FieldShape::Scalar;
   static_assert(shape,
      "Essential-value coefficient shape does not match the finite-element space.");
   if constexpr (!shape) return false;
   else if constexpr (vector)
      return []<size_t... C>(std::index_sequence<C...>) {
         return (ValidateComponent<std::remove_cvref_t<decltype(
            GetComponentFiniteElementSpace<C>(std::declval<const CellSpace&>()))>,
            Traits, true, ComponentCount<CellSpace>()>() && ...);
      }(std::make_index_sequence<ComponentCount<CellSpace>()>{});
   else return ValidateComponent<CellSpace, Traits, false, 1>();
}

template<class Space, class G>
consteval bool ValidateSpace()
{
   if constexpr (is_mixed_finite_element_space_v<Space>)
   {
      static_assert(Space::num_cell_spaces != 0,
         "Essential-value interpolation requires a nonempty mixed space.");
      if constexpr (Space::num_cell_spaces == 0) return false;
      else
      {
         using Cells = typename Space::cell_spaces_type;
         constexpr auto count = ComponentCount<std::tuple_element_t<0, Cells>>();
         return []<size_t... Part>(std::index_sequence<Part...>) {
            constexpr bool compatible = ((ComponentCount<std::tuple_element_t<Part, Cells>>() == count) && ...);
            static_assert(compatible,
               "Essential-value interpolation requires compatible mixed-space component counts.");
            return compatible && (ValidateCellSpace<std::tuple_element_t<Part, Cells>, G>() && ...);
         }(std::make_index_sequence<Space::num_cell_spaces>{});
      }
   }
   else return ValidateCellSpace<Space, G>();
}

// The same component/part traversal is used for counting, enumeration, election,
// and evaluation. Combined with element/local-node order inside each part, this
// defines the first representative of a shared algebraic DoF. A scalar space
// participates as component zero; vector components retain their own bases.
template<class Space, class Visitor>
void ForEachScalarSpace(const Space& space, Visitor&& visit)
{
   if constexpr (nodal_interpolation_detail::IsVectorSpace<Space>())
      ForEachComponentFiniteElementSpace(space, [&](auto component, const auto& component_space) {
         ForEachHomogeneousSpace(component_space, [&](const auto& cell_space) {
            visit(component, cell_space);
         });
      });
   else
      ForEachHomogeneousSpace(space, [&](const auto& cell_space) {
         visit(std::integral_constant<size_t, 0>{}, cell_space);
      });
}

template<class ScalarSpace>
GlobalIndex RowCount(const ScalarSpace& space)
{
   using Shape = typename finite_element_space_shape_functions_t<ScalarSpace>::dof_shape;
   return CheckedMultiply(static_cast<GlobalIndex>(space.GetNumberOfFiniteElements()),
      static_cast<GlobalIndex>(Product(Shape{})), "Essential-value local row count overflow.");
}

template<bool OnDevice, class T>
T* WriteArray(SyncHostDeviceArray<T>& array)
{
   if constexpr (OnDevice) return WriteDevice(array);
   else return WriteHost(array);
}
template<bool OnDevice, class T>
const T* ReadArray(const SyncHostDeviceArray<T>& array)
{
   if constexpr (OnDevice) return ReadDevice(array);
   else return ReadHost(array);
}

template<bool OnDevice, class Output>
void ClearValues(GlobalIndex extent, Output output)
{
   KernelLoop<OnDevice>(extent,
      [=] GENDIL_HOST_DEVICE (GlobalIndex i) mutable { output[i] = 0; });
}

// Read restriction indices where the restriction storage is accessible. This
// phase neither evaluates geometry nor calls g, even for rows later retained.
template<bool OnDevice, class ScalarSpace>
void EnumerateRows(const ScalarSpace& space, GlobalIndex count, GlobalIndex* indices)
{
   using Shape = typename finite_element_space_shape_functions_t<ScalarSpace>::dof_shape;
   constexpr GlobalIndex local_dofs = Product(Shape{});
   const auto cells = space;
   KernelLoop<OnDevice>(count, [=] GENDIL_HOST_DEVICE (GlobalIndex row) {
      GlobalIndex visited = 0;
      GlobalIndex global = inactive;
      ForEachRestrictionEntry(GetRestriction(cells), row / local_dofs,
         UnflattenMultiIndex<Shape>(row % local_dofs),
         [&](GlobalIndex index, const auto& weight) {
            static_assert(std::is_same_v<std::remove_cvref_t<decltype(weight)>, RestrictionUnitWeight>,
               "Essential-value interpolation requires one-entry unit-weight nodal restrictions.");
            global = index;
            ++visited;
         });
      indices[row] = visited == 1 ? global : inactive;
   });
}

// This evaluator contains no name-bearing coefficient descriptor, which keeps
// CUDA kernel closure types independent of the coefficient's structural NTTP.
// Each component evaluates its own nodal points before selecting its result.
template<size_t Component, FieldShape Shape, class Fn, class Inputs>
struct NodalFunction;
template<size_t Component, FieldShape Shape, class Fn, class... Inputs>
struct NodalFunction<Component, Shape, Fn, std::tuple<Inputs...>>
{
   Fn function;
   template<class ScalarSpace, class LocalDof>
   GENDIL_HOST_DEVICE Real operator()(const ScalarSpace& space,
      GlobalIndex element, const LocalDof& local_dof) const
   {
      using Shapes = finite_element_space_shape_functions_t<ScalarSpace>;
      using Rule = typename nodal_interpolation_detail::NodalIntegrationRule<
         typename ScalarSpace::finite_element_type, std::make_index_sequence<Shapes::dim>>::type;
      using Cell = typename ScalarSpace::mesh_type::cell_type;
      using Requirements = InputRequirements<std::tuple<Inputs...>>;
      NodalPointContext<ScalarSpace> point{};
      const NodalElementContext element_context{element};
      const EmptyContext unused{};
      TensorIndex<Shapes::dim> node;
      for (Integer axis = 0; axis < Shapes::dim; ++axis) node[axis] = local_dof[axis];
      if constexpr (Requirements::template needs<ReferenceCoordinates>)
         point.reference_coordinates = Rule::GetPoint(node);
      if constexpr (Requirements::geometry)
         space.GetCell(element).GetValuesAndJacobian(node,
            typename Cell::template QuadData<Rule>{}, point.X, point.J_mesh);
      if constexpr (Requirements::template needs<JacobianDeterminant>)
         point.det_J = Determinant(point.J_mesh);
      if constexpr (Requirements::template needs<JacobianInverse>)
         ComputeInverse(point.J_mesh, point.inv_J_mesh);
      decltype(auto) value = function(GetCoefficientInput<Inputs>(unused, unused, unused,
         element_context, point, unused)...);
      if constexpr (Shape == FieldShape::Scalar) return static_cast<Real>(value);
      else return static_cast<Real>(GetValue(value, Component));
   }
};

// destinations contains at most one row for each essential global DoF. Every
// other row is inactive, so selected nodes have one writer without atomics.
template<bool OnDevice, class ScalarSpace, class Function, class Output>
void EvaluateRows(const ScalarSpace& space, Function function, GlobalIndex count,
   const GlobalIndex* destinations, Output output)
{
   using Shape = typename finite_element_space_shape_functions_t<ScalarSpace>::dof_shape;
   constexpr GlobalIndex local_dofs = Product(Shape{});
   const auto cells = space;
   KernelLoop<OnDevice>(count, [=] GENDIL_HOST_DEVICE (GlobalIndex row) mutable {
      const auto global = destinations[row];
      if (global != inactive)
         output[global] = function(cells,
            row / local_dofs, UnflattenMultiIndex<Shape>(row % local_dofs));
   });
}

#ifndef NDEBUG
// Reevaluate only nonrepresentative essential aliases after all winners are
// stored. Compare in the output's precision; transfer only error bytes to host.
template<bool OnDevice, class ScalarSpace, class Function, class Output>
void CheckAliases(const ScalarSpace& space, Function function, GlobalIndex count,
   const GlobalIndex* original, const GlobalIndex* destinations,
   EssentialDofsView essential, Output output, unsigned char* errors)
{
   using Shape = typename finite_element_space_shape_functions_t<ScalarSpace>::dof_shape;
   constexpr GlobalIndex local_dofs = Product(Shape{});
   const auto cells = space;
   KernelLoop<OnDevice>(count, [=] GENDIL_HOST_DEVICE (GlobalIndex row) mutable {
      errors[row] = 0;
      const auto global = original[row]; // Already range checked on the host.
      if (destinations[row] != inactive || !essential.Contains(global)) return;
      using Value = std::remove_cvref_t<decltype(output[global])>;
      const Real proposal = static_cast<Real>(static_cast<Value>(
         function(cells,
            row / local_dofs, UnflattenMultiIndex<Shape>(row % local_dofs))));
      const Real value = static_cast<Real>(output[global]);
      const Real magnitude = value < 0 ? -value : value;
      const Real other_magnitude = proposal < 0 ? -proposal : proposal;
      Real scale = magnitude > other_magnitude ? magnitude : other_magnitude;
      if (scale < 1) scale = 1;
      constexpr Real epsilon = std::numeric_limits<Value>::epsilon() > std::numeric_limits<Real>::epsilon()
         ? std::numeric_limits<Value>::epsilon() : std::numeric_limits<Real>::epsilon();
      const Real difference = value > proposal ? value - proposal : proposal - value;
      errors[row] = !(magnitude <= std::numeric_limits<Real>::max() &&
         other_magnitude <= std::numeric_limits<Real>::max() &&
         difference <= Real{128} * epsilon * scale);
   });
}
#endif

} // namespace essential_values_detail

/**
 * @brief Overwrite a vector with prescribed essential nodal values and free zeros.
 *
 * For a scalar space, values[i] is the coefficient evaluated at a nodal
 * representative of essential algebraic DoF i, and zero elsewhere. A coordinate
 * coefficient gives values[i] = g(x_i). For a componentwise vector space, the
 * owning component c selects entry c of the coefficient result. Each uses its own
 * finite-element nodes, so component orders and node locations may differ.
 *
 * @par Coefficient and space
 * Use MakeCoefficient for a scalar space or MakeVectorCoefficient for a vector
 * space. Input tags may be PhysicalCoordinates, ReferenceCoordinates,
 * ElementIndex, Jacobian, JacobianDeterminant, or JacobianInverse, in any order
 * and with repetitions. MakeCoefficient<"constant">([] { return 2.; }) supplies
 * a constant without arguments. ReferenceCoordinates use the element's native
 * reference cell. ElementIndex is local to each homogeneous part, not a global
 * partition index. Jacobian and its inverse retain the cell's native storage
 * convention; the determinant is signed. Diagonal arrays, full square arrays of
 * order one through three, and tensor tuples of supported Jacobians provide
 * determinant/inverse inputs. Singular inverses remain outside the contract.
 * Geometry, determinant, and inverse are evaluated only when requested.
 *
 * Scalar results must convert to Real; vector results must have a static extent
 * matching the component count of every participating part. Callback arguments
 * are the existing coefficient getter types, validated for each component's
 * nodal context. The function is copied and invoked through const access. Time
 * and parameter data can be captured. Raw callables, field-dependent inputs,
 * facet inputs, and QuadraturePointIndex are not accepted: interpolation nodes
 * are independent of any operator quadrature rule.
 *
 * Spaces must use tensor-product nodal bases and one-entry, unit-weight
 * restrictions. Compatible mixed parts and shared H1 nodes are supported.
 * Signed, weighted, multi-entry, and nonnodal representations are rejected.
 * Every essential index must have a nodal representative. For a nonempty
 * essential set, ownership checks reject aliases between different vector
 * components, including at free DoFs.
 *
 * @par Output and shared nodes
 * values must be pre-sized to essential.NumDofs(), which must equal the space's
 * algebraic extent. The helper fully overwrites it, including free gaps. Only
 * essential local rows trigger coefficient evaluation; a vector callback still
 * computes its full result before the owning component is selected. An empty
 * essential set only zeros values.
 * Shared nodes use the first representative in component, part, element, then
 * native local-node order. All representations of a shared essential DoF must
 * prescribe compatible values; representative selection determines the writer,
 * not a precedence rule for conflicting boundary data.
 *
 * In debug builds (NDEBUG undefined), other essential representations
 * are reevaluated in the selected execution space. Alias checks require finite
 * values and agreement within 128 * epsilon * max(1, abs(value), abs(proposal)),
 * after conversion to the output's value type. epsilon is the larger of the
 * Real and output-type machine epsilons. Do not rely on callback order or an
 * exact invocation count: vector components and debug alias checks can evaluate
 * the same physical point separately.
 *
 * @par Execution and lifetime
 * KernelPolicy selects host or device execution. Restriction storage, geometry,
 * output, and captured data must be accessible in that space; GPU callbacks must
 * be device-callable. Captured input data must remain valid during this call and
 * must not overlap the output being overwritten. Ownership planning enumerates
 * all local restriction rows and may transfer integer metadata to the host;
 * numerical geometry and coefficient evaluation stays in the selected space.
 * Each retained DoF has one writer, with no numerical atomic accumulation.
 * Device work completes before return and before temporary metadata is released.
 *
 * Each call rebuilds ownership metadata, so values can be updated after changing
 * coefficient data or geometry. Unsupported coefficient/space types are rejected
 * at compile time. Extents are checked at runtime; nonempty essential sets also
 * validate restriction indices and ownership. Debug alias checks diagnose
 * incompatible prescriptions.
 *
 * @see UpdateDirichletRhs, InterpolateNodalField
 */
template<class KernelPolicy, class Space, class G, class Values>
requires KernelWritableVector<is_device_configuration_v<KernelPolicy>, Values>
void InterpolateEssentialValues(const EssentialDofs& essential, const Space& space,
   const G& g, Values& values)
{
   using namespace essential_values_detail;
   using Coefficient = std::remove_cvref_t<G>;
   using Traits = CoefficientTraits<Coefficient>;
   static_assert(Traits::admitted,
      "Essential-value interpolation requires a scalar or vector coefficient with supported nodal inputs.");
   static_assert(is_host_configuration_v<KernelPolicy> != is_device_configuration_v<KernelPolicy>,
      "Essential-value interpolation requires a host or device kernel policy.");
   if constexpr (Traits::admitted)
   {
      if constexpr (ValidateSpace<std::remove_cvref_t<Space>, Coefficient>())
      {
         constexpr bool device = is_device_configuration_v<KernelPolicy>;
         const auto extent = essential.NumDofs();
         GENDIL_VERIFY(GetAlgebraicDofExtent(space) == extent && GetVectorSize(values) == extent,
            "Essential-value interpolation requires matching algebraic extents.");
         if (essential.Size() == 0)
         {
            auto output = WriteKernelVector<device>(values);
            ClearValues<device>(extent, output);
            if constexpr (device) { GENDIL_DEVICE_SYNC; }
            return;
         }

         GlobalIndex rows = 0;
         ForEachScalarSpace(space, [&](auto, const auto& cell_space) {
            GENDIL_VERIFY(GetAlgebraicDofExtent(cell_space) == extent,
               "Essential-value interpolation requires matching algebraic extents.");
            ValidateRestrictionMemoryAccess<device>(GetRestriction(cell_space),
               static_cast<GlobalIndex>(cell_space.GetNumberOfFiniteElements()));
            rows = CheckedAdd(rows, RowCount(cell_space), "Essential-value local row count overflow.");
         });
         (void)CheckedMultiply(rows, GlobalIndex{sizeof(GlobalIndex)}, "Essential-value metadata allocation overflow.");
         (void)CheckedMultiply(extent, GlobalIndex{sizeof(GlobalIndex)}, "Essential-value metadata allocation overflow.");
         auto destinations = MakeSyncHostDeviceArray<GlobalIndex>(rows);
         // Initially this buffer holds original global indices for every local
         // row. Only those integer indices are needed for host-side election.
         auto* enumeration = WriteArray<device>(destinations);
         GlobalIndex offset = 0;
         ForEachScalarSpace(space, [&](auto, const auto& cell_space) {
            const auto count = RowCount(cell_space);
            if (count) EnumerateRows<device>(cell_space, count, enumeration + offset);
            offset += count;
         });
         if constexpr (device) { GENDIL_DEVICE_SYNC; }
         const auto* indices = ReadHost(destinations);
         const auto selected = GetHostReadView(essential);
         // Elect owners across all parts, including individually nonsharing L2
         // restrictions whose algebraic ranges may overlap at a common node.
         std::vector<GlobalIndex> representative(extent, inactive), component_owner(extent, inactive);
         offset = 0;
         ForEachScalarSpace(space, [&](auto component, const auto& cell_space) {
            const auto count = RowCount(cell_space);
            for (GlobalIndex local = 0; local < count; ++local)
            {
               const auto ordinal = offset + local;
               const auto global = indices[ordinal];
               GENDIL_VERIFY(global < extent,
                  "Essential-value interpolation produced an out-of-range global DoF.");
               GENDIL_VERIFY(component_owner[global] == inactive || component_owner[global] == component,
                  "Essential-value interpolation rejects aliases between vector components.");
               component_owner[global] = component;
               if (selected.Contains(global) && representative[global] == inactive)
                  representative[global] = ordinal;
            }
            offset += count;
         });
         for (GlobalIndex i = 0; i < selected.Size(); ++i)
            GENDIL_VERIFY(representative[selected[i]] != inactive,
               "An essential DoF has no nodal representative.");

#ifndef NDEBUG
         // Keep the original aliases only for consistency checking. The main
         // buffer will now describe the unique output destination of each row.
         auto original = MakeSyncHostDeviceArray<GlobalIndex>(rows);
         auto* original_host = WriteHost(original);
#endif
         auto* destination_host = ReadWriteHost(destinations);
         const auto* representative_host = representative.data();
         // Ownership is fixed. Each host iteration reads and rewrites only its
         // own row, saving the original index before marking aliases inactive.
         KernelLoop<false>(rows, [=](GlobalIndex row) {
            const auto global = destination_host[row];
#ifndef NDEBUG
            original_host[row] = global;
#endif
            destination_host[row] = representative_host[global] == row ? global : inactive;
         });
         const auto* winners = ReadArray<device>(destinations);
         auto output = WriteKernelVector<device>(values);
         ClearValues<device>(extent, output);
         offset = 0;
         ForEachScalarSpace(space, [&](auto component, const auto& cell_space) {
            const auto count = RowCount(cell_space);
            auto function = NodalFunction<decltype(component)::value, Traits::shape,
               typename Traits::function_type, typename Traits::input_types>{g.fn};
            if (count) EvaluateRows<device>(cell_space, function, count, winners + offset, output);
            offset += count;
         });
#ifndef NDEBUG
         auto errors = MakeSyncHostDeviceArray<unsigned char>(rows);
         auto* error_data = WriteArray<device>(errors);
         const auto* original_data = ReadArray<device>(original);
         const auto dofs = GetKernelReadView<device>(essential);
         offset = 0;
         ForEachScalarSpace(space, [&](auto component, const auto& cell_space) {
            const auto count = RowCount(cell_space);
            auto function = NodalFunction<decltype(component)::value, Traits::shape,
               typename Traits::function_type, typename Traits::input_types>{g.fn};
            if (count) CheckAliases<device>(cell_space, function, count, original_data + offset,
               winners + offset, dofs, output, error_data + offset);
            offset += count;
         });
         if constexpr (device) { GENDIL_DEVICE_SYNC; }
         const auto* host_errors = ReadHost(errors);
         for (GlobalIndex row = 0; row < rows; ++row)
            GENDIL_VERIFY(!host_errors[row], "Essential-value interpolation proposals disagree.");
#else
         if constexpr (device) { GENDIL_DEVICE_SYNC; }
#endif
      }
   }
}

} // namespace gendil
