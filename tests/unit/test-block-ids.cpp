// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#include <gendil/FiniteElementMethod/MatrixAssembly/blockids.hpp>
#include <gendil/FiniteElementMethod/FiniteElements/lagrangefiniteelement.hpp>
#include <gendil/FiniteElementMethod/FiniteElements/vectorfiniteelement.hpp>
#include <gendil/FiniteElementMethod/Restrictions/RestrictionTypes/indirecth1restriction.hpp>
#include <gendil/FiniteElementMethod/Restrictions/RestrictionTypes/signedrestriction.hpp>
#include <gendil/FiniteElementMethod/Restrictions/RestrictionTypes/fixedstencilrestriction.hpp>
#include <gendil/Meshes/MeshDataStructures/CartesianMesh/cartesianndmesh.hpp>

#include <array>
#include <iostream>
#include <string_view>
#include <tuple>

namespace block_ids_test {
using namespace gendil;

template<size_t N>
bool ExpectPartition(
   const SyncHostDeviceArray<GlobalIndex, GlobalIndex>& ids,
   const std::array<int, N>& expected,
   const char* message)
{
   if (GetSize(ids) != N)
   {
      std::cerr << message << ": incorrect algebraic extent\n";
      return false;
   }
   const auto* labels = ReadHost(ids);
   // Only equality is meaningful: labels need not be consecutive or ordered.
   for (size_t row = 0; row < N; ++row)
      for (size_t col = 0; col < N; ++col)
         if ((labels[row] == labels[col]) != (expected[row] == expected[col]))
         {
            std::cerr << message << ": incorrect membership for DoFs "
                      << row << ',' << col << '\n';
            return false;
         }
   return true;
}

template<bool OnDevice, class T, size_t N>
auto MakeIndexStorage(const std::array<T, N>& indices)
{
   auto storage = MakeSyncHostDeviceArray<T>(GlobalIndex{N});
   auto* host = WriteHost(storage);
   for (size_t i = 0; i < N; ++i) host[i] = indices[i];
   if constexpr (OnDevice) (void)ReadDevice(storage);
   return storage;
}

template<bool OnDevice, class T>
HostDevicePointer<const T> SelectedReadPointer(
   const SyncHostDeviceArray<T, GlobalIndex>& storage)
{
   HostDevicePointer<const T> pointer;
#ifdef GENDIL_USE_DEVICE
   if constexpr (OnDevice) pointer.device_pointer = ReadDevice(storage);
   else
#endif
      pointer.host_pointer = ReadHost(storage);
   return pointer;
}

template<class Policy>
bool TestShiftedVectorDG()
{
   const CartesianMesh<1> mesh({2}, {3}, {-1}, false);
   const auto fe = MakeHomogeneousVectorFiniteElement<2>(
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   using Restriction = ContiguousL2Restriction<std::index_sequence<2>>;
   const VectorRestriction restriction{
      std::tuple{Restriction{6, 4, 11}, Restriction{1, 4, 11}}, 8, 8, 11};
   const auto space = MakeFiniteElementSpace(mesh, fe, restriction);
   // Component zero precedes component one in traversal but follows it globally.
   bool ok = ExpectPartition(MakeNodalBlockIds<Policy>(space),
      std::array<int, 11>{0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 10},
      "Shifted vector nodal blocks");
   ok = ExpectPartition(MakeElementBlockIds<Policy>(space),
      std::array<int, 11>{0, 1, 1, 2, 2, 5, 1, 1, 2, 2, 10},
      "Shifted vector element blocks") && ok;
   // Rebuilding must give the same equivalence relation without mutable state.
   return ExpectPartition(MakeNodalBlockIds<Policy>(space),
      std::array<int, 11>{0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 10},
      "Repeated nodal block construction") && ok;
}

template<class Policy>
bool TestSharedNodes()
{
   constexpr bool device = is_device_configuration_v<Policy>;
   const CartesianMesh<1> mesh({2}, {3}, {-1}, false);
   const auto fe = MakeHomogeneousVectorFiniteElement<2>(
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}));
   auto first = MakeIndexStorage<device>(std::array<int, 4>{0, 1, 1, 2});
   auto second = MakeIndexStorage<device>(std::array<int, 4>{1, 2, 2, 0});
   using Restriction = IndirectH1Restriction<std::index_sequence<2>>;
   const VectorRestriction restriction{
      std::tuple{
         Restriction{SelectedReadPointer<device>(first), 5, 4, 3, 8},
         Restriction{SelectedReadPointer<device>(second), 1, 4, 3, 8}}, 8, 6, 8};
   const auto space = MakeFiniteElementSpace(mesh, fe, restriction);
   return ExpectPartition(MakeNodalBlockIds<Policy>(space),
      std::array<int, 8>{0, 1, 2, 3, 4, 2, 3, 1},
      "Shared H1 vector nodal blocks");
}

template<class Policy>
bool TestScalarAndEmpty()
{
   const auto fe = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const CartesianMesh<1> mesh({2}, {1}, {0}, false);
   const auto space = MakeFiniteElementSpace(mesh, fe);
   // The two element endpoints at x=1 are distinct DG algebraic nodes.
   bool ok = ExpectPartition(MakeNodalBlockIds<Policy>(space),
      std::array<int, 4>{0, 1, 2, 3}, "Coincident scalar DG nodes");
   ok = ExpectPartition(MakeElementBlockIds<Policy>(space),
      std::array<int, 4>{0, 0, 1, 1}, "Scalar element blocks") && ok;
   const CartesianMesh<1> empty_mesh({0}, {1}, {0}, false);
   const auto empty = MakeFiniteElementSpace(empty_mesh, fe);
   ok = ExpectPartition(MakeNodalBlockIds<Policy>(empty),
      std::array<int, 0>{}, "Empty nodal blocks") && ok;
   ok = ExpectPartition(MakeElementBlockIds<Policy>(empty),
      std::array<int, 0>{}, "Empty element blocks") && ok;
   const auto gaps = MakeFiniteElementSpace(empty_mesh, fe,
      ContiguousL2RestrictionSpecification{0, 3});
   ok = ExpectPartition(MakeNodalBlockIds<Policy>(gaps),
      std::array<int, 3>{0, 1, 2}, "Unused nodal gaps") && ok;
   return ExpectPartition(MakeElementBlockIds<Policy>(gaps),
      std::array<int, 3>{0, 1, 2}, "Unused element gaps") && ok;
}

template<class Policy>
bool TestMixedParts()
{
   const CartesianMesh<1> left({1}, {1}, {0}, false);
   const CartesianMesh<1> right({1}, {2}, {1}, false);
   const auto p1 = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const auto p2 = MakeLobattoFiniteElement(FiniteElementOrders<2>{});
   const auto mixed = MakeMixedFiniteElementSpace(
      MakeFiniteElementSpace(left, p1, ContiguousL2RestrictionSpecification{4, 7}),
      MakeFiniteElementSpace(right, p2, ContiguousL2RestrictionSpecification{0, 7}));
   // Both parts have local element zero, but they must remain different blocks.
   bool ok = ExpectPartition(MakeElementBlockIds<Policy>(mixed),
      std::array<int, 7>{0, 0, 0, 3, 4, 4, 6}, "Mixed element identity");
   ok = ExpectPartition(MakeNodalBlockIds<Policy>(mixed),
      std::array<int, 7>{0, 1, 2, 3, 4, 5, 6}, "Mixed scalar nodes") && ok;
   using P1Restriction = ContiguousL2Restriction<std::index_sequence<2>>;
   using P2Restriction = ContiguousL2Restriction<std::index_sequence<3>>;
   const VectorRestriction left_restriction{
      std::tuple{P1Restriction{0, 2, 8}, P1Restriction{4, 2, 8}}, 4, 4, 8};
   const VectorRestriction right_restriction{
      std::tuple{P2Restriction{1, 3, 8}, P2Restriction{5, 3, 8}}, 6, 6, 8};
   const auto shared = MakeMixedFiniteElementSpace(
      MakeFiniteElementSpace(left, MakeHomogeneousVectorFiniteElement<2>(p1),
         left_restriction),
      MakeFiniteElementSpace(right, MakeHomogeneousVectorFiniteElement<2>(p2),
         right_restriction));
   // The shared endpoint repeats across parts with different component strides.
   return ExpectPartition(MakeNodalBlockIds<Policy>(shared),
      std::array<int, 8>{0, 1, 2, 3, 0, 1, 2, 3}, "Mixed shared vector nodes") && ok;
}

template<class Policy>
bool TestUnequalElementOrders()
{
   const CartesianMesh<1> mesh({2}, {1}, {0}, false);
   const auto fe = MakeVectorFiniteElement(
      MakeLobattoFiniteElement(FiniteElementOrders<1>{}),
      MakeLegendreFiniteElement(FiniteElementOrders<2>{}));
   const VectorRestriction restriction{
      std::tuple{
         ContiguousL2Restriction<std::index_sequence<2>>{6, 4, 10},
         ContiguousL2Restriction<std::index_sequence<3>>{0, 6, 10}}, 10, 10, 10};
   const auto space = MakeFiniteElementSpace(mesh, fe, restriction);
   return ExpectPartition(MakeElementBlockIds<Policy>(space),
      std::array<int, 10>{0, 0, 0, 1, 1, 1, 0, 0, 1, 1},
      "Element blocks with different component orders");
}

template<class Policy>
bool TestAnisotropicLaunch()
{
   // Each component has 51 * (2 * 3) = 306 local rows, spanning more than one
   // ordinary device launch block. Unequal axis lengths expose transposition.
   const CartesianMesh<2> mesh({17, 3}, {2., 3.}, {-1., 4.}, false);
   const auto space = MakeFiniteElementSpace(mesh,
      MakeHomogeneousVectorFiniteElement<2>(
         MakeLobattoFiniteElement(FiniteElementOrders<1, 2>{})));
   std::array<int, 612> nodal{}, element{};
   for (size_t i = 0; i < nodal.size(); ++i)
   {
      // Component-major numbering: the matching component member is 306 away.
      const auto local_row = static_cast<int>(i % 306);
      nodal[i] = local_row;
      element[i] = local_row / 6;
   }
   return ExpectPartition(MakeNodalBlockIds<Policy>(space), nodal,
             "Anisotropic multiblock nodal enumeration") &&
      ExpectPartition(MakeElementBlockIds<Policy>(space), element,
             "Anisotropic multiblock element enumeration");
}

template<class Policy>
bool Run()
{
   bool ok = TestShiftedVectorDG<Policy>();
   ok = TestSharedNodes<Policy>() && ok;
   ok = TestScalarAndEmpty<Policy>() && ok;
   ok = TestMixedParts<Policy>() && ok;
   ok = TestAnisotropicLaunch<Policy>() && ok;
   return TestUnequalElementOrders<Policy>() && ok;
}

// Deliberately invalid restriction without its own bounds assertion: the helper
// must diagnose its output in both debug and release builds.
struct OutOfRangeRestriction
{
   using dof_shape_type = std::index_sequence<2>;
   static constexpr Integer tensor_dim = 1;
};
GENDIL_HOST_DEVICE
inline GlobalIndex GetNumberOfLocalDofs(const OutOfRangeRestriction&) { return 2; }
GENDIL_HOST_DEVICE
inline GlobalIndex GetNumberOfGlobalDofs(const OutOfRangeRestriction&) { return 2; }
GENDIL_HOST_DEVICE
inline GlobalIndex GetAlgebraicDofExtent(const OutOfRangeRestriction&) { return 2; }
template<bool OnDevice>
void ValidateRestrictionMemoryAccess(const OutOfRangeRestriction&, GlobalIndex) {}
template<class Visitor>
GENDIL_HOST_DEVICE void ForEachRestrictionEntry(
   const OutOfRangeRestriction&, GlobalIndex,
   const std::array<GlobalIndex, 1>& node, Visitor&& visit)
{
   visit(node[0] == 0 ? GlobalIndex{0} : GlobalIndex{2}, RestrictionUnitWeight{});
}
} // namespace block_ids_test

namespace gendil {
template<> inline constexpr size_t static_restriction_entry_count_v<
   block_ids_test::OutOfRangeRestriction> = 1;
template<> inline constexpr bool restriction_supports_element_reference_view_v<
   block_ids_test::OutOfRangeRestriction> = true;
} // namespace gendil

namespace block_ids_test {
template<class Policy>
void Reject(std::string_view mode)
{
   constexpr bool device = is_device_configuration_v<Policy>;
   const auto p1 = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const CartesianMesh<1> mesh({1}, {1}, {0}, false);
   if (mode == "index")
   {
      const auto space = MakeFiniteElementSpace(mesh, p1, OutOfRangeRestriction{});
      (void)MakeNodalBlockIds<Policy>(space);
   }
   else if (mode == "shared-elements")
   {
      const CartesianMesh<1> two_cells({2}, {1}, {0}, false);
      auto ids = MakeIndexStorage<device>(std::array<int, 4>{0, 1, 1, 2});
      const auto space = MakeFiniteElementSpace(two_cells, p1,
         IndirectH1RestrictionSpecification{SelectedReadPointer<device>(ids), 3, 4});
      (void)MakeElementBlockIds<Policy>(space);
   }
   else if (mode == "shared-parts")
   {
      const CartesianMesh<1> other({1}, {1}, {1}, false);
      const auto space = MakeMixedFiniteElementSpace(
         MakeFiniteElementSpace(mesh, p1, ContiguousL2RestrictionSpecification{0, 3}),
         MakeFiniteElementSpace(other, p1, ContiguousL2RestrictionSpecification{1, 3}));
      (void)MakeElementBlockIds<Policy>(space);
   }
   else
   {
      auto first = MakeIndexStorage<device>(mode == "anchor-alias"
         ? std::array<int, 2>{0, 0} : std::array<int, 2>{0, 1});
      auto second = MakeIndexStorage<device>(
         mode == "cross-component" || mode == "element-cross-component"
         ? std::array<int, 2>{2, 0} : mode == "anchor-alias"
         ? std::array<int, 2>{2, 3} : std::array<int, 2>{2, 2});
      using Restriction = IndirectH1Restriction<std::index_sequence<2>>;
      const VectorRestriction restriction{
         std::tuple{
            Restriction{SelectedReadPointer<device>(first), 0, 2, 2, 6},
            Restriction{SelectedReadPointer<device>(second), 0, 2, 4, 6}}, 4, 6, 6};
      const auto space = MakeFiniteElementSpace(mesh,
         MakeHomogeneousVectorFiniteElement<2>(p1), restriction);
      if (mode == "element-cross-component") (void)MakeElementBlockIds<Policy>(space);
      else (void)MakeNodalBlockIds<Policy>(space);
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
   : TensorShapeFunctions<GaussLobattoLegendreShapeFunctions<1>> {};

#if defined(GENDIL_BLOCK_IDS_REJECT_CASE)
void CompileRejection()
{
   using Policy = HostKernelConfiguration;
   const CartesianMesh<1> mesh({1}, {1}, {0}, false);
   const auto p1 = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
#if GENDIL_BLOCK_IDS_REJECT_CASE == 1
   const auto space = MakeFiniteElementSpace(mesh, MakeVectorFiniteElement(
      p1, MakeLobattoFiniteElement(FiniteElementOrders<2>{})));
   (void)MakeNodalBlockIds<Policy>(space);
#elif GENDIL_BLOCK_IDS_REJECT_CASE == 2
   const auto space = MakeFiniteElementSpace(mesh, MakeVectorFiniteElement(
      p1, MakeLegendreFiniteElement(FiniteElementOrders<1>{})));
   (void)MakeNodalBlockIds<Policy>(space);
#elif GENDIL_BLOCK_IDS_REJECT_CASE == 3
   const auto scalar = MakeFiniteElementSpace(mesh, p1);
   const bool signs[2]{false, true};
   HostDevicePointer<const bool> pointer;
   pointer.host_pointer = signs;
   const auto space = MakeFiniteElementSpace(mesh, p1,
      SignedRestriction{GetRestriction(scalar), pointer, 2});
   (void)MakeElementBlockIds<Policy>(space);
#elif GENDIL_BLOCK_IDS_REJECT_CASE == 4 || GENDIL_BLOCK_IDS_REJECT_CASE == 5
   const GlobalIndex indices[4]{0, 1, 0, 1};
   HostDevicePointer<const GlobalIndex> pointer;
   pointer.host_pointer = indices;
#if GENDIL_BLOCK_IDS_REJECT_CASE == 4
   const auto spec = FixedStencilRestrictionSpecification<WeightedStencil>{pointer, 2, 2};
#else
   const auto spec = FixedStencilRestrictionSpecification<MultiEntryStencil>{pointer, 4, 2};
#endif
   const auto space = MakeFiniteElementSpace(mesh, p1, spec);
   (void)MakeElementBlockIds<Policy>(space);
#elif GENDIL_BLOCK_IDS_REJECT_CASE == 6
   const FiniteElement<HyperCube<1>, UnsupportedShapeFunctions> unsupported;
   const auto space = MakeFiniteElementSpace(mesh, unsupported);
   (void)MakeNodalBlockIds<Policy>(space);
#endif
}
#endif
} // namespace block_ids_test

int main(int argc, const char* const* argv)
{
#if defined(GENDIL_BLOCK_IDS_REJECT_CASE)
   block_ids_test::CompileRejection();
   return 1;
#else
   if (argc > 1)
   {
#ifdef GENDIL_USE_DEVICE
      if (argc > 2 && std::string_view(argv[2]) == "device")
      {
         using DevicePolicy = gendil::DeviceKernelConfiguration<gendil::ThreadBlockLayout<32>, 1>;
         block_ids_test::Reject<DevicePolicy>(argv[1]);
      }
      else
#endif
      { block_ids_test::Reject<gendil::HostKernelConfiguration>(argv[1]); }
      return 1;
   }
   bool ok = block_ids_test::Run<gendil::HostKernelConfiguration>();
#ifdef GENDIL_USE_DEVICE
   using DevicePolicy = gendil::DeviceKernelConfiguration<gendil::ThreadBlockLayout<32>, 1>;
   ok = block_ids_test::Run<DevicePolicy>() && ok;
#endif
   return ok ? 0 : 1;
#endif
}
