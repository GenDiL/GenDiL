// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

#include "gendil/Utilities/MemoryManagement/hostdevicepointer.hpp"
#include "gendil/Utilities/MemoryManagement/synchostdevicearray.hpp"

#include <limits>
#include <span>
#include <utility>

namespace gendil {

/**
 * @brief Borrow the prescribed algebraic DoF set in one memory space.
 *
 * Contains(i) tests membership; operator[](k) enumerates unique constrained
 * indices in ascending order. NumDofs() is the full algebraic extent, whereas
 * Size() is the number of constrained DoFs. The owner must remain alive and
 * unmoved while this view is used, including by asynchronous device work.
 * The read-view factory prepares only the requested memory space. Copying this
 * handle into a kernel neither synchronizes data nor prepares the other space.
 */
struct EssentialDofsView
{
   GlobalIndex num_dofs = 0;
   GlobalIndex count = 0;
   HostDevicePointer<const unsigned char> mask{};
   HostDevicePointer<const GlobalIndex> indices{};

   GENDIL_HOST_DEVICE GlobalIndex NumDofs() const { return num_dofs; }
   GENDIL_HOST_DEVICE GlobalIndex Size() const { return count; }

   GENDIL_HOST_DEVICE bool Contains(const GlobalIndex i) const
   {
      GENDIL_ASSERT(i < num_dofs, "Essential DoF membership index is out of range.");
      return mask[i] != 0;
   }

   GENDIL_HOST_DEVICE GlobalIndex operator[](const GlobalIndex k) const
   {
      GENDIL_ASSERT(k < count, "Essential DoF enumeration index is out of range.");
      return indices[k];
   }
};

/**
 * @brief Own an immutable set of prescribed algebraic DoFs.
 *
 * Construct with MakeEssentialDofs(n, indices), then share the same set between
 * Dirichlet matrix construction and RHS lifting. Repeated input indices have
 * set semantics. Host/device read views synchronize lazily; the mask and unique
 * index list cannot be modified independently.
 */
struct EssentialDofs
{
   EssentialDofs() = default;
   EssentialDofs(const EssentialDofs&) = delete;
   EssentialDofs& operator=(const EssentialDofs&) = delete;
   EssentialDofs(EssentialDofs&&) noexcept = default;
   EssentialDofs& operator=(EssentialDofs&&) noexcept = default;

   GlobalIndex NumDofs() const { return GetSize(mask_); }
   GlobalIndex Size() const { return GetSize(indices_); }

private:
   SyncHostDeviceArray<unsigned char> mask_;
   SyncHostDeviceArray<GlobalIndex> indices_;

   friend EssentialDofs MakeEssentialDofs(
      GlobalIndex, std::span<const GlobalIndex>);
   friend EssentialDofsView GetHostReadView(const EssentialDofs&);
   friend EssentialDofsView GetDeviceReadView(const EssentialDofs&);
};

/**
 * @brief Copy and validate prescribed indices for an n-DoF algebraic space.
 *
 * The input may be unsorted and contain duplicates. Construction takes
 * O(num_dofs + indices.size()) work and rejects indices outside [0,num_dofs).
 */
inline EssentialDofs MakeEssentialDofs(
   const GlobalIndex num_dofs,
   const std::span<const GlobalIndex> indices)
{
   EssentialDofs essential;
   essential.mask_ = MakeSyncHostDeviceArray<unsigned char>(num_dofs);
   auto* mask = WriteHost(essential.mask_);
   for (GlobalIndex i = 0; i < num_dofs; ++i) { mask[i] = 0; }

   GlobalIndex count = 0;
   for (const GlobalIndex i : indices)
   {
      GENDIL_VERIFY(i < num_dofs, "Essential DoF index is outside the algebraic extent.");
      if (!mask[i])
      {
         mask[i] = 1;
         ++count;
      }
   }

   GENDIL_VERIFY(count <= std::numeric_limits<size_t>::max() / sizeof(GlobalIndex),
      "Essential DoF index storage size overflow.");
   essential.indices_ = MakeSyncHostDeviceArray<GlobalIndex>(count);
   auto* unique = WriteHost(essential.indices_);
   GlobalIndex next = 0;
   for (GlobalIndex i = 0; i < num_dofs; ++i)
   {
      if (mask[i]) { unique[next++] = i; }
   }
   return essential;
}

/// Borrow the membership mask and unique index list in host memory.
inline EssentialDofsView GetHostReadView(const EssentialDofs& essential)
{
   EssentialDofsView view{essential.NumDofs(), essential.Size()};
   view.mask.host_pointer = ReadHost(essential.mask_);
   view.indices.host_pointer = ReadHost(essential.indices_);
   return view;
}

/// Borrow the membership mask and unique index list in device memory.
inline EssentialDofsView GetDeviceReadView(const EssentialDofs& essential)
{
#if defined(GENDIL_USE_DEVICE)
   EssentialDofsView view{essential.NumDofs(), essential.Size()};
   view.mask.device_pointer = ReadDevice(essential.mask_);
   view.indices.device_pointer = ReadDevice(essential.indices_);
   return view;
#else
   return GetHostReadView(essential);
#endif
}

/// Borrow read-only data in the memory space selected for kernel execution.
template<bool OnDevice>
auto GetKernelReadView(const EssentialDofs& essential)
{
   if constexpr (OnDevice) { return GetDeviceReadView(essential); }
   else { return GetHostReadView(essential); }
}

} // namespace gendil
