// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#include <gendil/FiniteElementMethod/MatrixFreeOperators/essentialvalues.hpp>
#include <gendil/FiniteElementMethod/FiniteElements/lagrangefiniteelement.hpp>
#include <gendil/FiniteElementMethod/FiniteElements/vectorfiniteelement.hpp>
#include <gendil/FiniteElementMethod/Restrictions/RestrictionTypes/indirecth1restriction.hpp>
#include <gendil/FiniteElementMethod/Restrictions/RestrictionTypes/signedrestriction.hpp>
#include <gendil/FiniteElementMethod/Restrictions/RestrictionTypes/fixedstencilrestriction.hpp>
#include <gendil/Meshes/MeshDataStructures/CartesianMesh/cartesianndmesh.hpp>
#include <gendil/Meshes/partition.hpp>
#include <gendil/Utilities/MathHelperFunctions/atomicadd.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string_view>
#include <tuple>

// External linkage also permits AppleClang's OpenMP offload/liveness analysis
// to compile the host/device callback instantiations without recursive growth.
namespace essential_values_test {
using namespace gendil;

bool Check(const bool condition, const char* message)
{
   if (!condition) { std::cerr << message << '\n'; }
   return condition;
}

template<class V, size_t N>
bool Expect(const V& vector, const std::array<Real, N>& expected,
            const char* message)
{
   const auto* values = ReadHostVector(vector);
   bool equal = GetVectorSize(vector) == N;
   for (size_t i = 0; equal && i < N; ++i)
   {
      const auto scale = std::max(Real{1}, std::abs(expected[i]));
      equal = std::isfinite(values[i]) &&
         std::abs(values[i] - expected[i]) <=
            128 * std::numeric_limits<Real>::epsilon() * scale;
      if (!equal)
      {
         std::cerr << "entry " << i << ": got " << values[i]
                   << ", expected " << expected[i] << '\n';
      }
   }
   return Check(equal, message);
}

template<bool OnDevice, class T, class Size>
HostDevicePointer<const T> SelectedReadPointer(
   const SyncHostDeviceArray<T, Size>& array)
{
   HostDevicePointer<const T> pointer;
#ifdef GENDIL_USE_DEVICE
   if constexpr (OnDevice) { pointer.device_pointer = ReadDevice(array); }
   else
#endif
   { pointer.host_pointer = ReadHost(array); }
   return pointer;
}

template<bool OnDevice, class Size>
HostDevicePointer<Real> ResetCounters(SyncHostDeviceArray<Real, Size>& counters)
{
   HostDevicePointer<Real> pointer;
#ifdef GENDIL_USE_DEVICE
   if constexpr (OnDevice) { pointer.device_pointer = WriteDevice(counters); }
   else
#endif
   { pointer.host_pointer = WriteHost(counters); }
   KernelLoop<OnDevice>(GlobalIndex{2},
      [=] GENDIL_HOST_DEVICE (const GlobalIndex i) { pointer[i] = 0; });
   return pointer;
}

struct BoundaryPolynomial
{
   Real factor;
   HostDevicePointer<Real> counters;

   GENDIL_HOST_DEVICE
   Real operator()(const std::array<Real, 1>& x) const
   {
      AtomicAddInPlace(counters[0], Real{1});
      // The interior nodes are free. Evaluating here is an observable failure,
      // even if their returned values would later be discarded.
      if (x[0] != Real{-1} && x[0] != Real{3})
      {
         AtomicAddInPlace(counters[1], Real{1});
      }
      return factor * (x[0] * x[0] + 2);
   }
};

template<class Policy>
bool TestSelectionAndOverwrite()
{
   constexpr bool OnDevice = is_device_configuration_v<Policy>;
   const CartesianMesh<1> mesh({2}, {2}, {-1}, false);
   const auto fe = MakeLobattoFiniteElement(FiniteElementOrders<2>{});
   const auto space = MakeFiniteElementSpace(mesh, fe,
      ContiguousL2RestrictionSpecification{2, 10});
   const auto essential = MakeEssentialDofs(10,
      std::array<GlobalIndex, 3>{7, 2, 7});
   auto counters = MakeSyncHostDeviceArray<Real>(GlobalIndex{2});
   Vector owner(12);
   auto* initial = WriteHostVector(owner);
   for (size_t i = 0; i < 12; ++i) { initial[i] = 100 + Real(i); }
   auto values = MakeVectorView(owner, size_t{1}, size_t{10});

   const auto g = MakeCoefficient<"boundary", PhysicalCoordinates>(
      BoundaryPolynomial{1, ResetCounters<OnDevice>(counters)});
   InterpolateEssentialValues<Policy>(essential, space, g, values);
   // P2 nodes are {-1,0,1} and {1,2,3}. Global indices are shifted by two.
   bool ok = Expect(owner,
      std::array<Real, 12>{100, 0, 0, 3, 0, 0, 0, 0, 11, 0, 0, 111},
      "Essential interpolation wrote free entries or subview guards.");
   const auto* first_counts = ReadHost(counters);
   ok = Check(first_counts[0] == 2 && first_counts[1] == 0,
      "Essential interpolation evaluated a free node.") && ok;

   const auto updated = MakeCoefficient<"boundary", PhysicalCoordinates>(
      BoundaryPolynomial{-2, ResetCounters<OnDevice>(counters)});
   InterpolateEssentialValues<Policy>(essential, space, updated, values);
   ok = Expect(owner,
      std::array<Real, 12>{100, 0, 0, -6, 0, 0, 0, 0, -22, 0, 0, 111},
      "Repeated essential interpolation did not overwrite prior values.") && ok;
   const auto* repeat_counts = ReadHost(counters);
   ok = Check(repeat_counts[0] == 2 && repeat_counts[1] == 0,
      "Repeated interpolation evaluated a free node.") && ok;

   const auto none = MakeEssentialDofs(10, {});
   const auto never = MakeCoefficient<"boundary", PhysicalCoordinates>(
      BoundaryPolynomial{3, ResetCounters<OnDevice>(counters)});
   InterpolateEssentialValues<Policy>(none, space, never, values);
   ok = Expect(owner,
      std::array<Real, 12>{100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 111},
      "Empty essential interpolation did not zero the output.") && ok;
   ok = Check(ReadHost(counters)[0] == 0,
      "An empty essential set invoked the coefficient.") && ok;

   const auto p1 = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const auto unshifted = MakeFiniteElementSpace(mesh, p1);
   const auto all = MakeEssentialDofs(4, std::array<GlobalIndex, 4>{0, 1, 2, 3});
   const auto polynomial = MakeCoefficient<"all", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x)
      { return x[0] * x[0] + 2; });
   Vector full(4);
   InterpolateEssentialValues<Policy>(all, unshifted, polynomial, full);
   return Expect(full, std::array<Real, 4>{3, 3, 3, 11},
      "Fully constrained interpolation used incorrect physical nodes.") && ok;
}

template<class Policy>
bool TestSharedNodes()
{
   constexpr bool OnDevice = is_device_configuration_v<Policy>;
   const CartesianMesh<1> mesh({2}, {3}, {-2}, false);
   const auto fe = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   auto indices = MakeSyncHostDeviceArray<int>(GlobalIndex{4});
   auto* ids = WriteHost(indices);
   ids[0] = 0; ids[1] = 1; ids[2] = 1; ids[3] = 2;
   // For the device branch the restriction intentionally has no host pointer.
   const auto space = MakeFiniteElementSpace(mesh, fe,
      IndirectH1RestrictionSpecification{SelectedReadPointer<OnDevice>(indices), 3, 4});
   const auto all = MakeEssentialDofs(3, std::array<GlobalIndex, 3>{2, 0, 1});
   const auto g = MakeCoefficient<"shared", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x)
      { return 3 * x[0] + 2; });
   Vector values(3);
   InterpolateEssentialValues<Policy>(all, space, g, values);
   bool ok = Expect(values, std::array<Real, 3>{-4, 5, 14},
      "Shared H1 nodes were omitted or accumulated more than once.");

   // Shared nodes have distinct (element,reference) pairs on their cells.
   const auto reconstructed = MakeCoefficient<"reconstructed", ElementIndex,
      ReferenceCoordinates, PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (GlobalIndex element, const Point<1>& reference,
         const std::array<Real, 1>& x)
      { return 3 * x[0] + 2 + 5 * (-2 + 3 * (Real(element) + reference[0]) - x[0]); });
   InterpolateEssentialValues<Policy>(all, space, reconstructed, values);
   ok = Expect(values, std::array<Real, 3>{-4, 5, 14},
      "Shared H1 nodes received inconsistent element/reference inputs.") && ok;

   const auto boundary = MakeEssentialDofs(3, std::array<GlobalIndex, 2>{0, 2});
   auto counters = MakeSyncHostDeviceArray<Real>(GlobalIndex{2});
   const auto state = ResetCounters<OnDevice>(counters);
   const auto endpoints = MakeCoefficient<"shared", PhysicalCoordinates>(
      [=] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x)
      {
         AtomicAddInPlace(state[0], Real{1});
         if (x[0] == 1) { AtomicAddInPlace(state[1], Real{1}); }
         return x[0] * x[0] + 1;
      });
   InterpolateEssentialValues<Policy>(boundary, space, endpoints, values);
   ok = Expect(values, std::array<Real, 3>{5, 0, 17},
      "Shared-node interpolation did not clear a newly free entry.") && ok;
   const auto* counts = ReadHost(counters);
   return Check(counts[0] == 2 && counts[1] == 0,
      "Shared-node interpolation evaluated an unconstrained alias.") && ok;
}

template<class Policy>
bool TestVectorComponents()
{
   const CartesianMesh<1> mesh({1}, {3}, {2}, false);
   const auto p1 = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const auto p2 = MakeLobattoFiniteElement(FiniteElementOrders<2>{});
   const auto fe = MakeVectorFiniteElement(p1, p2);
   const ContiguousL2Restriction<std::index_sequence<2>> first{4, 2, 7};
   const ContiguousL2Restriction<std::index_sequence<3>> second{0, 3, 7};
   const VectorRestriction restriction{std::tuple{first, second}, 5, 5, 7};
   const auto space = MakeFiniteElementSpace(mesh, fe, restriction);
   const auto essential = MakeEssentialDofs(7, std::array<GlobalIndex, 3>{0, 1, 5});
   const auto g = MakeVectorCoefficient<"vector", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x)
      { return std::array<Real, 2>{2 * x[0] - 3, x[0] * x[0] + 1}; });
   Vector values(7);
   InterpolateEssentialValues<Policy>(essential, space, g, values);
   // Component zero has nodes {2,5}; component one has {2,7/2,5}.
   bool ok = Expect(values, std::array<Real, 7>{5, Real{53}/4, 0, 0, 0, 7, 0},
      "Vector interpolation confused component orders, numbering, or gaps.");
   const auto with_reference = MakeVectorCoefficient<"vector", PhysicalCoordinates,
      ReferenceCoordinates, Jacobian>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x, const Point<1>& reference,
         const std::array<Real, 1>& jacobian)
      { return std::array<Real, 2>{2 * x[0] - 3 + reference[0] * jacobian[0],
                                  x[0] * x[0] + 1 + 2 * reference[0] * jacobian[0]}; });
   InterpolateEssentialValues<Policy>(essential, space, with_reference, values);
   ok = Expect(values, std::array<Real, 7>{5, Real{65}/4, 0, 0, 0, 10, 0},
      "Vector nodal inputs did not use each component's interpolation nodes.") && ok;
   const auto constant = MakeVectorCoefficient<"constant-vector">(
      [] GENDIL_HOST_DEVICE () { return std::array<Real, 2>{2, -3}; });
   InterpolateEssentialValues<Policy>(essential, space, constant, values);
   return Expect(values, std::array<Real, 7>{-3, -3, 0, 0, 0, 2, 0},
      "A zero-input vector coefficient lost selected component values.") && ok;
}

template<class Policy>
bool TestMixedParts()
{
   const CartesianMesh<1> left({1}, {2}, {-1}, false);
   const CartesianMesh<1> right({1}, {3}, {1}, false);
   const auto p1 = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const auto p2 = MakeLobattoFiniteElement(FiniteElementOrders<2>{});
   const auto space = MakeMixedFiniteElementSpace(
      MakeFiniteElementSpace(left, p1, ContiguousL2RestrictionSpecification{0, 4}),
      MakeFiniteElementSpace(right, p2, ContiguousL2RestrictionSpecification{1, 4}));
   const auto essential = MakeEssentialDofs(4, std::array<GlobalIndex, 3>{3, 1, 2});
   const auto g = MakeCoefficient<"mixed", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x) { return 2 * x[0] - 1; });
   Vector values(4);
   InterpolateEssentialValues<Policy>(essential, space, g, values);
   // Physical x=1 is shared across parts, despite both restrictions being L2.
   return Expect(values, std::array<Real, 4>{0, 1, 4, 7},
      "Mixed interpolation lost an alias or a part's physical node.");
}

template<class Policy>
bool TestAnisotropicNodes()
{
   const CartesianMesh<2> mesh({1, 1}, {3., 4.}, {2., -1.}, false);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeLobattoFiniteElement(FiniteElementOrders<1, 2>{}));
   const auto essential = MakeEssentialDofs(6, std::array<GlobalIndex, 3>{1, 2, 5});
   const auto g = MakeCoefficient<"anisotropic", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 2>& x)
      { return x[0] + 2 * x[1] + x[1] * x[1]; });
   Vector values(6);
   InterpolateEssentialValues<Policy>(essential, space, g, values);
   // x nodes {2,5}, y nodes {-1,1,3}, with x varying fastest.
   return Expect(values, std::array<Real, 6>{0, 4, 5, 0, 0, 20},
      "Anisotropic interpolation confused physical axes or nodal ordering.");
}

template<class Policy>
bool TestMixedVectorParts()
{
   const CartesianMesh<1> left({1}, {1}, {0}, false);
   const CartesianMesh<1> right({1}, {2}, {1}, false);
   const auto fe = MakeHomogeneousVectorFiniteElement<2>(
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   using Restriction = ContiguousL2Restriction<std::index_sequence<2>>;
   const VectorRestriction left_restriction{
      std::tuple{Restriction{0, 2, 6}, Restriction{3, 2, 6}}, 4, 4, 6};
   const VectorRestriction right_restriction{
      std::tuple{Restriction{1, 2, 6}, Restriction{4, 2, 6}}, 4, 4, 6};
   const auto space = MakeMixedFiniteElementSpace(
      MakeFiniteElementSpace(left, fe, left_restriction),
      MakeFiniteElementSpace(right, fe, right_restriction));
   const auto essential = MakeEssentialDofs(6, std::array<GlobalIndex, 6>{0, 1, 2, 3, 4, 5});
   const auto g = MakeVectorCoefficient<"mixed-vector", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x)
      { return std::array<Real, 2>{x[0], 2 * x[0]}; });
   Vector values(6);
   InterpolateEssentialValues<Policy>(essential, space, g, values);
   // Each component shares the x=1 node across the two geometric parts.
   return Expect(values, std::array<Real, 6>{0, 1, 3, 0, 2, 6},
      "Mixed vector interpolation lost component or part ownership.");
}

template<class Policy>
bool TestConstantInputs()
{
   constexpr bool OnDevice = is_device_configuration_v<Policy>;
   const CartesianMesh<1> mesh({2}, {3}, {-2}, false);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeLobattoFiniteElement(FiniteElementOrders<2>{}),
      ContiguousL2RestrictionSpecification{1, 8});
   auto essential = MakeEssentialDofs(8, std::array<GlobalIndex, 2>{1, 6});
   auto counters = MakeSyncHostDeviceArray<Real>(GlobalIndex{2});
   Vector values(8);
   bool ok = true;
   for (const Real time : {Real{4}, Real{-2}})
   {
      const auto state = ResetCounters<OnDevice>(counters);
      const auto coefficient = MakeCoefficient<"constant">(
         [=] GENDIL_HOST_DEVICE ()
         {
            AtomicAddInPlace(state[0], Real{1});
            return 2 * time + 1;
         });
      InterpolateEssentialValues<Policy>(essential, space, coefficient, values);
      const Real expected = time == 4 ? Real{9} : Real{-3};
      ok = Expect(values, std::array<Real, 8>{0, expected, 0, 0, 0, 0, expected, 0},
         "A zero-input captured coefficient failed to overwrite essential values.") && ok;
      ok = Check(ReadHost(counters)[0] == 2,
         "A zero-input coefficient was called for an unconstrained node.") && ok;
   }
   const auto none = MakeEssentialDofs(8, {});
   const auto state = ResetCounters<OnDevice>(counters);
   const auto never = MakeCoefficient<"constant">([=] GENDIL_HOST_DEVICE ()
      { AtomicAddInPlace(state[0], Real{1}); return Real{17}; });
   InterpolateEssentialValues<Policy>(none, space, never, values);
   ok = Expect(values, std::array<Real, 8>{},
      "Empty zero-input interpolation did not clear the output.") && ok;
   return Check(ReadHost(counters)[0] == 0,
      "An empty essential set evaluated a zero-input coefficient.") && ok;
}

template<class Policy>
bool TestCombinedGeometryInputs()
{
   const CartesianMesh<2> mesh({2, 1}, {2, 3}, {2., -1.}, false);
   const auto fe = MakeLobattoFiniteElement(FiniteElementOrders<1, 1>{});
   const auto space = MakeFiniteElementSpace(mesh, fe);
   const auto all = MakeEssentialDofs(8, std::array<GlobalIndex, 8>{0,1,2,3,4,5,6,7});
   Vector values(8);
   const auto reference_only = MakeCoefficient<"reference", ReferenceCoordinates>(
      [] GENDIL_HOST_DEVICE (const Point<2>& reference)
      { return reference[0] + 10 * reference[1]; });
   InterpolateEssentialValues<Policy>(all, space, reference_only, values);
   bool ok = Expect(values, std::array<Real, 8>{0,1,10,11,0,1,10,11},
      "ReferenceCoordinates were not the element's [0,1] nodal coordinates.");

   // Tag order differs from geometric dependency order; repeated tags must
   // preserve their values without shifting following arguments.
   const auto combined = MakeCoefficient<"combined", JacobianInverse,
      ReferenceCoordinates, ElementIndex, Jacobian, PhysicalCoordinates,
      JacobianDeterminant, ReferenceCoordinates, PhysicalCoordinates, JacobianInverse>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 2>& inverse, const Point<2>& reference,
         GlobalIndex element, const std::array<Real, 2>& jacobian,
         const std::array<Real, 2>& x, Real determinant,
         const Point<2>& reference_again, const std::array<Real, 2>& x_again,
         const std::array<Real, 2>& inverse_again)
      {
         return 100 * Real(element) + 10 * reference[0] + reference[1] +
            x[0] + 2 * x[1] + jacobian[0] + 2 * jacobian[1] + 3 * determinant +
            4 * inverse[0] + 5 * inverse[1] + 6 * reference_again[0] +
            7 * x_again[1] + 8 * inverse_again[0];
      });
   InterpolateEssentialValues<Policy>(all, space, combined, values);
   // J=diag(2,3), det J=6, J^-1=diag(1/2,1/3). The first cell's
   // callback is 80/3 + 18*r + 28*s. The second adds 100+2.
   ok = Expect(values, std::array<Real, 8>{Real{80}/3, Real{134}/3,
      Real{164}/3, Real{218}/3, Real{386}/3, Real{440}/3, Real{470}/3, Real{524}/3},
      "Combined or repeated nodal inputs have incorrect order or geometry.") && ok;
   const CartesianMesh<2> reversed({2, 1}, {2, -3}, {2., -1.}, false);
   const auto reversed_space = MakeFiniteElementSpace(reversed, fe);
   const auto signed_determinant = MakeCoefficient<"signed", JacobianDeterminant>(
      [] GENDIL_HOST_DEVICE (Real determinant) { return determinant; });
   InterpolateEssentialValues<Policy>(all, reversed_space, signed_determinant, values);
   return Expect(values, std::array<Real, 8>{-6,-6,-6,-6,-6,-6,-6,-6},
      "JacobianDeterminant lost the mapping's orientation sign.") && ok;
}

// A nonaffine map with a full, nonsymmetric Jacobian. Geometry is specified
// analytically so the oracle does not depend on FE geometry interpolation.
struct NonaffineCell
{
   static constexpr Integer Dim = 2;
   using geometry = HyperCube<2>;
   using physical_coordinates = std::array<Real, 2>;
   using jacobian = std::array<std::array<Real, 2>, 2>;
   template<class Rule>
   using QuadData = tensor_product_data_from_tuple_t<typename Rule::points::points_1d_tuple>;

   template<class Data>
   GENDIL_HOST_DEVICE void GetValuesAndJacobian(const TensorIndex<2>& node,
      const Data& data, physical_coordinates& x, jacobian& j) const
   {
      const Real r = GetCoord<0>(data, node[0]);
      const Real s = GetCoord<1>(data, node[1]);
      x = {2 + 2 * r + s + r * s / 2, -1 - r + 3 * s + r * s / 4};
      // GenDiL stores reference axes in rows, physical components in columns.
      j = {{{2 + s / 2, -1 + s / 4}, {1 + r / 2, 3 + r / 4}}};
   }
};

template<class Cell>
struct OneCellMesh
{
   using cell_type = Cell;
   GENDIL_HOST_DEVICE GlobalIndex GetNumberOfCells() const { return 1; }
   GENDIL_HOST_DEVICE cell_type GetCell(GlobalIndex) const { return {}; }
};

struct OpaqueJacobianCell
{
   using geometry = HyperCube<1>;
   using physical_coordinates = std::array<Real, 1>;
   struct jacobian { Real diagonal; };
   template<class Rule>
   using QuadData = tensor_product_data_from_tuple_t<typename Rule::points::points_1d_tuple>;

   template<class Data>
   GENDIL_HOST_DEVICE void GetValuesAndJacobian(const TensorIndex<1>& node,
      const Data& data, physical_coordinates& x, jacobian& j) const
   { x[0] = 2 * GetCoord<0>(data, node[0]); j.diagonal = 2; }
};

struct CountedGeometryCell : OpaqueJacobianCell
{
   HostDevicePointer<Real> counters;
   GENDIL_HOST_DEVICE explicit CountedGeometryCell(HostDevicePointer<Real> state)
      : counters(state) {}
   template<class Data>
   GENDIL_HOST_DEVICE void GetValuesAndJacobian(const TensorIndex<1>& node,
      const Data& data, physical_coordinates& x, jacobian& j) const
   {
      AtomicAddInPlace(counters[0], Real{1});
      OpaqueJacobianCell::GetValuesAndJacobian(node, data, x, j);
   }
};

struct CountedGeometryMesh
{
   using cell_type = CountedGeometryCell;
   HostDevicePointer<Real> counters;
   GENDIL_HOST_DEVICE GlobalIndex GetNumberOfCells() const { return 1; }
   GENDIL_HOST_DEVICE cell_type GetCell(GlobalIndex) const { return cell_type{counters}; }
};

template<class Policy>
bool TestLazyGeometryInputs()
{
   constexpr bool OnDevice = is_device_configuration_v<Policy>;
   auto counters = MakeSyncHostDeviceArray<Real>(GlobalIndex{2});
   const auto state = ResetCounters<OnDevice>(counters);
   const auto space = MakeFiniteElementSpace(CountedGeometryMesh{state},
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   const auto all = MakeEssentialDofs(2, std::array<GlobalIndex, 2>{0,1});
   Vector values(2);
   const auto constant = MakeCoefficient<"no-geometry">(
      [] GENDIL_HOST_DEVICE () { return Real{-2.5}; });
   InterpolateEssentialValues<Policy>(all, space, constant, values);
   bool ok = Expect(values, std::array<Real, 2>{-2.5,-2.5},
      "A geometry-independent constant coefficient produced wrong values.");
   const auto local = MakeCoefficient<"local", ElementIndex, ReferenceCoordinates>(
      [] GENDIL_HOST_DEVICE (GlobalIndex element, const Point<1>& reference)
      { return 10 * Real(element) + reference[0]; });
   InterpolateEssentialValues<Policy>(all, space, local, values);
   ok = Expect(values, std::array<Real, 2>{0,1},
      "Geometry-independent element/reference inputs produced wrong values.") && ok;
   return Check(ReadHost(counters)[0] == 0,
      "Constant, element, or reference inputs evaluated physical geometry.") && ok;
}

template<class Policy>
bool TestOpaqueJacobianInputs()
{
   const auto space = MakeFiniteElementSpace(OneCellMesh<OpaqueJacobianCell>{},
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   const auto all = MakeEssentialDofs(2, std::array<GlobalIndex, 2>{0,1});
   const auto raw_jacobian = MakeCoefficient<"opaque", Jacobian, ReferenceCoordinates>(
      [] GENDIL_HOST_DEVICE (const OpaqueJacobianCell::jacobian& jacobian,
         const Point<1>& reference)
      { return jacobian.diagonal + reference[0]; });
   Vector values(2);
   InterpolateEssentialValues<Policy>(all, space, raw_jacobian, values);
   return Expect(values, std::array<Real, 2>{2,3},
      "Jacobian-only interpolation incorrectly required determinant/inverse support.");
}

template<class Policy>
bool TestNonaffineGeometryInputs()
{
   const auto space = MakeFiniteElementSpace(OneCellMesh<NonaffineCell>{},
      MakeLobattoFiniteElement(FiniteElementOrders<1, 1>{}));
   const auto all = MakeEssentialDofs(4, std::array<GlobalIndex, 4>{0,1,2,3});
   const auto coefficient = MakeCoefficient<"nonaffine", ReferenceCoordinates,
      JacobianInverse, PhysicalCoordinates, Jacobian, ElementIndex,
      JacobianDeterminant, ReferenceCoordinates>(
      [] GENDIL_HOST_DEVICE (const Point<2>& first_reference,
         const NonaffineCell::jacobian& inverse, const NonaffineCell::physical_coordinates& x,
         const NonaffineCell::jacobian& j, GlobalIndex element, Real determinant,
         const Point<2>& last_reference)
      {
         return 2 * first_reference[0] + 3 * last_reference[1] +
            5 * x[0] + 7 * x[1] + 11 * j[0][1] + 13 * j[1][0] +
            17 * inverse[0][1] + 19 * inverse[1][0] +
            23 * determinant + 29 * Real(element);
      });
   Vector values(4);
   InterpolateEssentialValues<Policy>(all, space, coefficient, values);
   // Independent rational substitution at (0,0),(1,0),(0,1),(1,1).
   // det J=7+r+5*s/4 varies across the cell; off-diagonal J differs from J^T.
   return Expect(values, std::array<Real, 4>{Real{1160}/7, Real{3185}/16,
      Real{14899}/66, Real{39005}/148},
      "Nonaffine geometry inputs used the wrong node or transposed Jacobian.");
}

template<class Policy>
bool TestMixedElementIndices()
{
   const CartesianMesh<1> left({2}, {1}, {0}, false);
   const CartesianMesh<1> right({2}, {2}, {10}, false);
   const auto space = MakeMixedFiniteElementSpace(
      MakeFiniteElementSpace(left, MakeLobattoFiniteElement(FiniteElementOrders<1>{}),
         ContiguousL2RestrictionSpecification{0, 10}),
      MakeFiniteElementSpace(right, MakeLobattoFiniteElement(FiniteElementOrders<2>{}),
         ContiguousL2RestrictionSpecification{4, 10}));
   const auto all = MakeEssentialDofs(10,
      std::array<GlobalIndex, 10>{0,1,2,3,4,5,6,7,8,9});
   const auto coefficient = MakeCoefficient<"local_index", ElementIndex, ReferenceCoordinates>(
      [] GENDIL_HOST_DEVICE (GlobalIndex element, const Point<1>& reference)
      { return 10 * Real(element) + reference[0]; });
   Vector values(10);
   InterpolateEssentialValues<Policy>(all, space, coefficient, values);
   return Expect(values, std::array<Real, 10>{0,1,10,11,0,Real{1}/2,1,10,Real{21}/2,11},
      "ElementIndex did not restart in each homogeneous mixed-space part.");
}

template<class Policy>
bool Run()
{
   bool ok = TestSelectionAndOverwrite<Policy>();
   ok = TestSharedNodes<Policy>() && ok;
   ok = TestVectorComponents<Policy>() && ok;
   ok = TestAnisotropicNodes<Policy>() && ok;
   ok = TestMixedVectorParts<Policy>() && ok;
   ok = TestConstantInputs<Policy>() && ok;
   ok = TestCombinedGeometryInputs<Policy>() && ok;
   ok = TestNonaffineGeometryInputs<Policy>() && ok;
   ok = TestOpaqueJacobianInputs<Policy>() && ok;
   ok = TestLazyGeometryInputs<Policy>() && ok;
   ok = TestMixedElementIndices<Policy>() && ok;
   return TestMixedParts<Policy>() && ok;
}

template<class Policy>
void Reject(const std::string_view mode)
{
   const CartesianMesh<1> mesh({1}, {2}, {-1}, false);
   const auto fe = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const auto g = MakeCoefficient<"g", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x) { return x[0]; });
   if (mode == "extent" || mode == "essential-extent")
   {
      const auto space = MakeFiniteElementSpace(mesh, fe);
      auto essential = MakeEssentialDofs(mode == "extent" ? 2 : 3,
         std::array<GlobalIndex, 1>{0});
      Vector values(mode == "extent" ? 3 : 2);
      InterpolateEssentialValues<Policy>(essential, space, g, values);
   }
   else if (mode == "gap")
   {
      const auto space = MakeFiniteElementSpace(mesh, fe,
         ContiguousL2RestrictionSpecification{1, 4});
      auto essential = MakeEssentialDofs(4, std::array<GlobalIndex, 1>{0});
      Vector values(4);
      InterpolateEssentialValues<Policy>(essential, space, g, values);
   }
   else if (mode == "cross-component")
   {
      const auto vector_fe = MakeHomogeneousVectorFiniteElement<2>(fe);
      const ContiguousL2Restriction<std::index_sequence<2>> child{0, 2, 4};
      const VectorRestriction restriction{std::tuple{child, child}, 4, 4, 4};
      const auto space = MakeFiniteElementSpace(mesh, vector_fe, restriction);
      const auto vector_g = MakeVectorCoefficient<"g", PhysicalCoordinates>(
         [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x)
         { return std::array<Real, 2>{x[0], x[0]}; });
      auto essential = MakeEssentialDofs(4, std::array<GlobalIndex, 1>{0});
      Vector values(4);
      InterpolateEssentialValues<Policy>(essential, space, vector_g, values);
   }
   else if (mode == "aliases" || mode == "aliases-nonfinite")
   {
      constexpr bool OnDevice = is_device_configuration_v<Policy>;
      auto indices = MakeSyncHostDeviceArray<int>(GlobalIndex{2});
      auto* ids = WriteHost(indices);
      ids[0] = ids[1] = 0;
      const auto space = MakeFiniteElementSpace(mesh, fe,
         IndirectH1RestrictionSpecification{SelectedReadPointer<OnDevice>(indices), 1, 2});
      auto essential = MakeEssentialDofs(1, std::array<GlobalIndex, 1>{0});
      Vector values(1);
      if (mode == "aliases-nonfinite")
      {
         const auto nonfinite = MakeCoefficient<"g", PhysicalCoordinates>(
            [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x)
            { return x[0] < 0 ? std::numeric_limits<Real>::infinity() : Real{1}; });
         InterpolateEssentialValues<Policy>(essential, space, nonfinite, values);
      }
      else InterpolateEssentialValues<Policy>(essential, space, g, values);
   }
   else if (mode == "element-aliases")
   {
      constexpr bool OnDevice = is_device_configuration_v<Policy>;
      const CartesianMesh<1> shared_mesh({2}, {1}, {0}, false);
      auto indices = MakeSyncHostDeviceArray<int>(GlobalIndex{4});
      auto* ids = WriteHost(indices);
      ids[0] = 0; ids[1] = 1; ids[2] = 1; ids[3] = 2;
      const auto space = MakeFiniteElementSpace(shared_mesh, fe,
         IndirectH1RestrictionSpecification{SelectedReadPointer<OnDevice>(indices), 3, 4});
      const auto essential = MakeEssentialDofs(3, std::array<GlobalIndex, 1>{1});
      const auto local_index = MakeCoefficient<"index", ElementIndex>(
         [] GENDIL_HOST_DEVICE (GlobalIndex element) { return Real(element); });
      Vector values(3);
      InterpolateEssentialValues<Policy>(essential, space, local_index, values);
   }
}

struct WeightedStencil
{
   inline static constexpr std::array<size_t, 2> row_entry_counts{1, 1};
   inline static constexpr std::array<Real, 2> entry_weights{2, 3};
};
struct MultiEntryStencil
{
   inline static constexpr std::array<size_t, 2> row_entry_counts{2, 2};
   inline static constexpr std::array<Real, 4> entry_weights{1, 1, 1, 1};
};
struct UnsupportedShapeFunctions
   : TensorShapeFunctions<GaussLobattoLegendreShapeFunctions<1>>
{ };

#if defined(GENDIL_ESSENTIAL_VALUES_REJECT_CASE)
void CompileRejection()
{
   using Policy = HostKernelConfiguration;
   const CartesianMesh<1> mesh({1}, {2}, {-1}, false);
   const auto fe = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const auto scalar_space = MakeFiniteElementSpace(mesh, fe);
   const auto vector_space = MakeFiniteElementSpace(mesh,
      MakeHomogeneousVectorFiniteElement<2>(fe));
   auto essential = MakeEssentialDofs(2, std::array<GlobalIndex, 1>{0});
   Vector values(2);
   const auto scalar_function = [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x) { return x[0]; };
   const auto vector_function = [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x)
      { return std::array<Real, 2>{x[0], x[0]}; };
   const auto g = MakeCoefficient<"g", PhysicalCoordinates>(scalar_function);
#if GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 1
   const auto bad = MakeCoefficient<"g", QuadraturePointIndex>(scalar_function);
   InterpolateEssentialValues<Policy>(essential, scalar_space, bad, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 2
   const auto bad = MakeCoefficient<"g", InverseNormalCellSize>(scalar_function);
   InterpolateEssentialValues<Policy>(essential, scalar_space, bad, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 3
   const auto bad = MakeCoefficient<"g", PhysicalCoordinates>(vector_function);
   InterpolateEssentialValues<Policy>(essential, scalar_space, bad, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 4
   const auto bad = MakeVectorCoefficient<"g", PhysicalCoordinates>(vector_function);
   InterpolateEssentialValues<Policy>(essential, scalar_space, bad, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 5
   InterpolateEssentialValues<Policy>(essential, vector_space, g, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 6
   const auto bad = MakeVectorCoefficient<"g", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x)
      { return std::array<Real, 3>{x[0], x[0], x[0]}; });
   InterpolateEssentialValues<Policy>(essential, vector_space, bad, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 7
   const bool signs[2]{false, true};
   HostDevicePointer<const bool> sign_pointer;
   sign_pointer.host_pointer = signs;
   const SignedRestriction restriction{GetRestriction(scalar_space), sign_pointer, 2};
   const auto space = MakeFiniteElementSpace(mesh, fe, restriction);
   InterpolateEssentialValues<Policy>(essential, space, g, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 8 || GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 9
   const GlobalIndex ids[4]{0, 1, 0, 1};
   HostDevicePointer<const GlobalIndex> index_pointer;
   index_pointer.host_pointer = ids;
#if GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 8
   const auto spec = FixedStencilRestrictionSpecification<WeightedStencil>{index_pointer, 2, 2};
#else
   const auto spec = FixedStencilRestrictionSpecification<MultiEntryStencil>{index_pointer, 4, 2};
#endif
   const auto space = MakeFiniteElementSpace(mesh, fe, spec);
   InterpolateEssentialValues<Policy>(essential, space, g, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 10
   const FiniteElement<HyperCube<1>, UnsupportedShapeFunctions> unsupported;
   const auto space = MakeFiniteElementSpace(mesh, unsupported);
   InterpolateEssentialValues<Policy>(essential, space, g, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 11
   InterpolateEssentialValues<Policy>(essential, scalar_space, scalar_function, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 12
   const auto bad = MakeCoefficient<"g", FieldValue<"u">>(scalar_function);
   InterpolateEssentialValues<Policy>(essential, scalar_space, bad, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 13
   const auto bad = MakeCoefficient<"g", FieldGradient<"u">>(scalar_function);
   InterpolateEssentialValues<Policy>(essential, scalar_space, bad, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 14
   const auto bad = MakeCoefficient<"g", PhysicalCoordinates, JacobianDeterminant>(scalar_function);
   InterpolateEssentialValues<Policy>(essential, scalar_space, bad, values);
#elif GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 15 || GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 16
   const auto space = MakeFiniteElementSpace(OneCellMesh<OpaqueJacobianCell>{}, fe);
#if GENDIL_ESSENTIAL_VALUES_REJECT_CASE == 15
   const auto bad = MakeCoefficient<"g", JacobianDeterminant>(
      [] GENDIL_HOST_DEVICE (Real determinant) { return determinant; });
#else
   const auto bad = MakeCoefficient<"g", JacobianInverse>(
      [] GENDIL_HOST_DEVICE (const OpaqueJacobianCell::jacobian& inverse)
      { return inverse.diagonal; });
#endif
   InterpolateEssentialValues<Policy>(essential, space, bad, values);
#endif
}
#endif
} // namespace essential_values_test

int main(const int argc, const char* const* argv)
{
#if defined(GENDIL_ESSENTIAL_VALUES_REJECT_CASE)
   essential_values_test::CompileRejection();
   return 1;
#else
   if (argc > 1)
   {
#ifdef GENDIL_USE_DEVICE
      if (argc > 2 && std::string_view(argv[2]) == "device")
      {
         using DevicePolicy = gendil::DeviceKernelConfiguration<gendil::ThreadBlockLayout<32>, 1>;
         essential_values_test::Reject<DevicePolicy>(argv[1]);
      }
      else
#endif
      { essential_values_test::Reject<gendil::HostKernelConfiguration>(argv[1]); }
      return 1;
   }
   bool success = essential_values_test::Run<gendil::HostKernelConfiguration>();
#ifdef GENDIL_USE_DEVICE
   using DevicePolicy = gendil::DeviceKernelConfiguration<gendil::ThreadBlockLayout<32>, 1>;
   success = essential_values_test::Run<DevicePolicy>() && success;
#endif
   return success ? 0 : 1;
#endif
}
