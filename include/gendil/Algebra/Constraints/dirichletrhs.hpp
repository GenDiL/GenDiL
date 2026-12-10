// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

#include "gendil/Algebra/Constraints/essentialdofs.hpp"
#include "gendil/Algebra/Vector/operations.hpp"
#include "gendil/Algebra/vectormapconcept.hpp"
#include "gendil/Utilities/KernelContext/kernelplacementtraits.hpp"

namespace gendil {

/**
 * @brief Lift prescribed DoF values into the RHS of a unit-diagonal system.
 *
 * UpdateDirichletRhs<Policy>(essential, A, b, g, b_c) overwrites b_c with
 * g on constrained DoFs and b - A*g_bar on free DoFs, where g_bar equals g
 * only on constrained DoFs and is zero elsewhere. Free entries of g are never
 * consumed. A must be the original square linear operator, before elimination
 * or preconditioner selection; the callable protocol cannot prove linearity.
 *
 * All vectors must have exactly essential.NumDofs() entries. Inputs remain
 * unchanged; b_c must not overlap b or g. The operator must support replacement
 * application to GenDiL Vector temporaries and complete its work on the normal
 * execution stream. Two temporary vectors are private to this call. Device
 * work completes before the temporary storage is released.
 */
template<class KernelPolicy, class Operator, class B, class G, class BC>
   requires KernelReadableVector<is_device_configuration_v<KernelPolicy>, B> &&
            KernelReadableVector<is_device_configuration_v<KernelPolicy>, G> &&
            KernelWritableVector<is_device_configuration_v<KernelPolicy>, BC>
void UpdateDirichletRhs(
   const EssentialDofs& essential,
   const Operator& A,
   const B& b,
   const G& g,
   BC& b_c)
{
   constexpr bool OnDevice = is_device_configuration_v<KernelPolicy>;
   const GlobalIndex n = essential.NumDofs();
   GENDIL_VERIFY(GetInputSize(A) == n && GetOutputSize(A) == n,
      "Dirichlet RHS lifting requires a square operator matching the essential DoF extent.");
   GENDIL_VERIFY(GetVectorSize(b) == n && GetVectorSize(g) == n && GetVectorSize(b_c) == n,
      "Dirichlet RHS lifting requires matching vector extents.");

   if (n == 0)
   {
      // A default empty Vector has no valid source storage. Establish the
      // output's write state without acquiring either empty input for reading.
      (void)WriteKernelVector<OnDevice>(b_c);
      return;
   }

   if (essential.Size() == 0)
   {
      CopyVector<OnDevice>(b, b_c);
      if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
      return;
   }
   else if (essential.Size() == n)
   {
      CopyVector<OnDevice>(g, b_c);
      if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
      return;
   }
   const auto dofs = GetKernelReadView<OnDevice>(essential);
   const auto prescribed = ReadKernelVector<OnDevice>(g);
   Vector lift(n), applied(n);
   auto lift_data = WriteKernelVector<OnDevice>(lift);
   KernelLoop<OnDevice>(n, [=] GENDIL_HOST_DEVICE (const GlobalIndex i) mutable
   {
      lift_data[i] = dofs.Contains(i) ? prescribed[i] : Real{0};
   });

   Apply(A, lift, applied);
   const auto source = ReadKernelVector<OnDevice>(b);
   const auto action = ReadKernelVector<OnDevice>(applied);
   const auto lift_values = ReadKernelVector<OnDevice>(lift);
   auto output = WriteKernelVector<OnDevice>(b_c);
   KernelLoop<OnDevice>(n, [=] GENDIL_HOST_DEVICE (const GlobalIndex i) mutable
   {
      output[i] = dofs.Contains(i) ? lift_values[i] : source[i] - action[i];
   });
   if constexpr (OnDevice) { GENDIL_DEVICE_SYNC; }
}

} // namespace gendil
