// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#include <gendil/Algebra/Constraints/dirichletrhs.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <type_traits>

namespace dirichlet_rhs_test {
using namespace gendil;

bool Check(const bool condition, const char* message)
{
   if (!condition) { std::cerr << message << '\n'; }
   return condition;
}

struct MatrixValues
{
   Real entries[16] = {
       4,  2, -1,  3,
       5,  5,  7, -2,
      -1,  7,  6,  4,
       3, -2, -6,  8};
};

// Independently specified nonsymmetric map: using rows instead of constrained
// columns must change the oracle. No sparse assembly or FE evaluation is used.
template<class Policy>
struct DenseMap
{
   GlobalIndex extent;
   int* calls;
   size_t InputSize() const { return extent; }
   size_t OutputSize() const { return extent; }

   template<class Input, class Output>
   void operator()(const Input& input, Output& output) const
   {
      ++*calls;
      constexpr bool OnDevice = is_device_configuration_v<Policy>;
      const auto x = ReadKernelVector<OnDevice>(input);
      auto y = WriteKernelVector<OnDevice>(output);
      const auto n = extent;
      const MatrixValues matrix;
      KernelLoop<OnDevice>(n, [=] GENDIL_HOST_DEVICE (GlobalIndex i) mutable
      {
         Real value = 0;
         for (GlobalIndex j = 0; j < n; ++j)
         {
            value += matrix.entries[4*i+j] * x[j];
         }
         y[i] = value;
      });
   }
};

template<class V, size_t N>
bool Expect(const V& vector, const std::array<Real, N>& expected, const char* message)
{
   const auto* values = ReadHostVector(vector);
   bool equal = GetVectorSize(vector) == N;
   for (size_t i = 0; i < N && equal; ++i)
   {
      equal = std::isfinite(values[i]) && std::abs(values[i] - expected[i]) < 1.e-13;
   }
   return Check(equal, message);
}

template<class Policy>
bool Run()
{
   constexpr bool OnDevice = is_device_configuration_v<Policy>;
   const std::array<GlobalIndex, 3> ids{3, 1, 3};
   auto original = MakeEssentialDofs(4, ids);
   auto essential = std::move(original);
   bool success = Check(original.NumDofs() == 0 && original.Size() == 0,
      "Moved-from essential metadata retained an extent.");
   const auto host = GetHostReadView(essential);
   success = Check(host.NumDofs() == 4 && host.Size() == 2 &&
      host[0] == 1 && host[1] == 3 && !host.Contains(0) &&
      host.Contains(1) && !host.Contains(2) && host.Contains(3),
      "Essential DoFs did not canonicalize duplicate unsorted indices.") && success;
#ifdef GENDIL_USE_DEVICE
   success = Check(host.mask.device_pointer == nullptr && host.indices.device_pointer == nullptr,
      "Host essential view unexpectedly exposed device storage.") && success;
#else
   const auto device_fallback = GetDeviceReadView(essential);
   success = Check(device_fallback[0] == 1 && device_fallback.Contains(3),
      "Device essential view did not fall back to host storage in a CPU build.") && success;
#endif

   Vector enumeration(2);
   auto borrowed = GetKernelReadView<OnDevice>(essential);
   auto copied = borrowed;
   const auto dofs = std::move(copied);
#ifdef GENDIL_USE_DEVICE
   if constexpr (OnDevice)
   {
      success = Check(dofs.mask.host_pointer == nullptr && dofs.indices.host_pointer == nullptr &&
         dofs.mask.device_pointer != nullptr && dofs.indices.device_pointer != nullptr,
         "Device essential view did not bind only device storage.") && success;
   }
#endif
   auto enum_values = WriteKernelVector<OnDevice>(enumeration);
   KernelLoop<OnDevice>(GlobalIndex{2}, [=] GENDIL_HOST_DEVICE (GlobalIndex i) mutable
   {
      enum_values[i] = Real(dofs[i]);
   });
   success = Expect(enumeration, std::array<Real, 2>{1, 3},
      "Essential kernel view enumerated the wrong indices.") && success;
   success = Check(host[0] == 1 && host.Contains(3),
      "Copying or moving an essential view invalidated another borrowed view.") && success;

   Vector b(4), g(4), bc(4);
   const std::array<Real, 4> source{10, 11, 12, 13};
   auto* b_values = WriteHostVector(b);
   auto* g_values = WriteHostVector(g);
   auto* output = WriteHostVector(bc);
   for (size_t i = 0; i < 4; ++i)
   {
      b_values[i] = source[i];
      g_values[i] = std::numeric_limits<Real>::quiet_NaN();
      output[i] = -777;
   }
   g_values[1] = 2;
   g_values[3] = -1;
   int calls = 0;
   DenseMap<Policy> A{4, &calls};
   UpdateDirichletRhs<Policy>(essential, A, b, g, bc);
#ifdef GENDIL_USE_DEVICE
   if constexpr (OnDevice)
   {
      success = Check(bc.IsDeviceValid() && !bc.IsHostValid(),
         "Device RHS lifting did not leave device-authoritative output.") && success;
   }
#endif
   success = Expect(bc, std::array<Real, 4>{9, 2, 2, -1},
      "Nonzero Dirichlet lifting differs from the literal dense oracle.") && success;
   success = Expect(b, source, "Dirichlet lifting changed its source RHS.") && success;
   const auto* unchanged_g = ReadHostVector(g);
   success = Check(std::isnan(unchanged_g[0]) && std::isnan(unchanged_g[2]) &&
      unchanged_g[1] == 2 && unchanged_g[3] == -1,
      "Dirichlet lifting changed the prescribed input.") && success;

   g_values = ReadWriteHostVector(g);
   g_values[1] = -3;
   g_values[3] = 0.5;
   UpdateDirichletRhs<Policy>(essential, A, b, g, bc);
   success = Expect(bc, std::array<Real, 4>{14.5, -3, 31, 0.5},
      "Repeated lifting accumulated into output or reused stale prescribed values.") && success;
   success = Check(calls == 2, "RHS lifting did not apply the original map once per update.") && success;

   // The shortcuts must not acquire unused, uninitialized input storage.
   Vector uninitialized(4);
   auto none = MakeEssentialDofs(4, {});
   UpdateDirichletRhs<Policy>(none, A, b, uninitialized, bc);
   success = Expect(bc, source, "Empty essential set did not copy the source RHS.") && success;
   const std::array<GlobalIndex, 4> all_ids{0, 1, 2, 3};
   auto all = MakeEssentialDofs(4, all_ids);
   g_values = WriteHostVector(g);
   for (size_t i = 0; i < 4; ++i) { g_values[i] = Real(i+1); }
   UpdateDirichletRhs<Policy>(all, A, uninitialized, g, bc);
   success = Expect(bc, std::array<Real, 4>{1, 2, 3, 4},
      "Fully constrained RHS did not copy the prescribed values.") && success;
   success = Check(calls == 2, "Trivial essential sets unnecessarily applied the map.") && success;

   Vector empty_b, empty_g, empty_bc;
   auto empty = MakeEssentialDofs(0, {});
   DenseMap<Policy> empty_A{0, &calls};
   UpdateDirichletRhs<Policy>(empty, empty_A, empty_b, empty_g, empty_bc);
   (void)ReadHostVector(empty_bc);
   success = Check(calls == 2 && empty_bc.Size() == 0,
      "Zero-size RHS lifting applied the map or changed the output extent.") && success;

   Vector b_owner(6), g_owner(8), bc_owner(6);
   auto* bp = WriteHostVector(b_owner);
   auto* gp = WriteHostVector(g_owner);
   for (size_t i = 0; i < 6; ++i) { bp[i] = -9; }
   for (size_t i = 0; i < 8; ++i) { gp[i] = -8; }
   for (size_t i = 0; i < 4; ++i) { bp[i+1] = source[i]; }
   gp[2] = gp[4] = std::numeric_limits<Real>::quiet_NaN();
   gp[3] = 2;
   gp[5] = -1;
   auto guarded = WriteKernelVector<OnDevice>(bc_owner);
   KernelLoop<OnDevice>(GlobalIndex{6}, [=] GENDIL_HOST_DEVICE (GlobalIndex i) mutable
   {
      guarded[i] = 100 + Real(i);
   });
   auto b_sub = MakeVectorView(b_owner, size_t{1}, size_t{4});
   auto g_sub = MakeVectorView(g_owner, size_t{2}, size_t{4});
   auto bc_sub = MakeVectorView(bc_owner, size_t{1}, size_t{4});
   UpdateDirichletRhs<Policy>(essential, A, b_sub, g_sub, bc_sub);
   success = Expect(bc_owner, std::array<Real, 6>{100, 9, 2, 2, -1, 105},
      "Subview RHS lifting lost guards or ignored the view origins.") && success;
   return success;
}

static_assert(!std::is_copy_constructible_v<EssentialDofs>);
static_assert(std::is_nothrow_move_constructible_v<EssentialDofs>);
static_assert(std::is_copy_constructible_v<EssentialDofsView>);
static_assert(std::is_copy_assignable_v<EssentialDofsView>);
static_assert(std::is_nothrow_move_constructible_v<EssentialDofsView>);
} // namespace dirichlet_rhs_test

int main()
{
   bool success = dirichlet_rhs_test::Run<gendil::HostKernelConfiguration>();
#ifdef GENDIL_USE_DEVICE
   using DevicePolicy = gendil::DeviceKernelConfiguration<gendil::ThreadBlockLayout<32>, 1>;
   success = dirichlet_rhs_test::Run<DevicePolicy>() && success;
#endif
   return success ? 0 : 1;
}
