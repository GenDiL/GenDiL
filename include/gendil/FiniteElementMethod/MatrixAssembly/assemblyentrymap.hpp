// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Describe assembly contributions and route them to output destinations.
 *
 * AssemblyEntry describes where a weighted scalar came from and its algebraic
 * row/column. An output's map resolves that description to an EntryAddress;
 * its writer then accumulates the scalar at that address. A typical output
 * sink connects its map and writer as follows:
 * @code
 * const auto address = map.Resolve(entry);
 * if (address.IsActive())
 * {
 *    writer.Add(address, entry, weighted_value);
 * }
 * @endcode
 * An inactive address suppresses that output's write. Each independent output
 * can use its own map and writer for the same contribution. The recursive
 * AssemblyOutputSinks aggregate forwards an already weighted scalar to all
 * those sinks, without repeating restriction expansion or weighting.
 *
 * This header supplies the common metadata types and dispatch aggregate.
 * Concrete maps, writers, output allocation, and policy preparation belong to
 * the output implementation. A map resolves one destination within one logical
 * output; dispatching to several independent outputs is the aggregate's job.
 *
 * Entry metadata owns no numerical storage. Kernel execution requires copied
 * sink handles whose referenced data is already accessible in that execution
 * space. Copying a handle does not synchronize or prepare its host/device data.
 * Owners must keep that storage alive until all enclosing kernels finish.
 */

#include "gendil/Utilities/types.hpp"
#include "gendil/Utilities/MemoryManagement/hostdevicepointer.hpp"
#include <limits>

namespace gendil {

/// Reserved index used in EntryAddress::offset to suppress a destination write.
inline constexpr GlobalIndex InactiveAssemblyEntry =
   std::numeric_limits<GlobalIndex>::max();

/**
 * @brief Identify one contribution after native orientation and restriction expansion.
 *
 * The numerical value is supplied separately to the sink. source and block
 * identify the contribution's position in the complete logical source layout;
 * test_entry and trial_entry identify native expanded entries within its block.
 * row and col are the resulting algebraic coordinates.
 *
 * These identities serve different purposes: equal algebraic coordinates can
 * have distinct source slots, and repeated evaluations of the same local block
 * can revisit a source slot. A destination map can preserve separate RawCOO
 * contributions or map several contributions to the same accumulated entry.
 * source is therefore not necessarily a final sparse-storage offset.
 *
 * This is plain metadata with no ownership or validity checking. The caller
 * must provide identities consistent with the map's prepared source layout.
 * A zero-initialized AssemblyEntry is not an inactive-entry marker.
 *
 * @see details::VisitAssemblyBlockEntries, details::EmitAssemblyBlockEntries
 */
struct AssemblyEntry
{
   /// Logical scalar slot across all source blocks, before output selection.
   GlobalIndex source = 0;
   /// Block ordinal across the complete logical source layout.
   GlobalIndex block = 0;
   /// Native test restriction-entry ordinal within this block's test axis.
   GlobalIndex test_entry = 0;
   /// Native trial restriction-entry ordinal within this block's trial axis.
   GlobalIndex trial_entry = 0;
   /// Algebraic test DoF coordinate in the output's common row numbering.
   GlobalIndex row = 0;
   /// Algebraic trial DoF coordinate in the output's common column numbering.
   GlobalIndex col = 0;
   /// Element index within the participating test cell space.
   GlobalIndex row_element = 0;
   /// Element index within the participating trial cell space.
   GlobalIndex col_element = 0;
};

/**
 * @brief Select one storage slot in one piece of a logical output.
 *
 * target chooses a piece within that output; it is not an index into an
 * AssemblyOutputSinks collection. Single-piece outputs normally use target=0.
 * offset is a slot index interpreted by the selected writer, rather than a
 * byte offset or an algebraic row/column.
 *
 * EntryAddress{} is inactive. Any address whose offset is
 * InactiveAssemblyEntry is inactive regardless of target. Test IsActive before
 * calling a writer: the address itself does not guard accesses or check target
 * counts, storage bounds, ownership, or concurrent updates.
 */
struct EntryAddress
{
   /// Destination piece within one logical output.
   GlobalIndex target = 0;
   /// Destination slot within that piece, or the inactive sentinel.
   GlobalIndex offset = InactiveAssemblyEntry;

   /// Test only the offset sentinel; this is not a bounds or ownership check.
   GENDIL_HOST_DEVICE bool IsActive() const
   { return offset != InactiveAssemblyEntry; }
};

namespace details {

/**
 * @brief Forward one weighted contribution to independently configured sinks.
 *
 * Every leaf must support a const Add(entry, Real) call in the selected
 * execution space. The recursive aggregate visits leaves in declaration order
 * within each call, passing the same entry and value to each. Leaves perform
 * their own selection, address resolution, and writes; this dispatch does not
 * check activity or deduplicate destinations. Repeating a sink repeats its call.
 *
 * The aggregate stores sink handles by value and avoids device-side std::tuple
 * access. For kernel use those handles must be kernel-copyable and refer to
 * prepared storage. This template does not enforce those memory contracts.
 * Leaf order supplies no synchronization between concurrent callers; writers
 * remain responsible for safe accumulation. Entry references must not escape
 * the call unless the metadata is copied.
 */
template<class... Leaves> struct AssemblyOutputSinks;
/// Empty dispatch terminates recursion and performs no output operation.
template<> struct AssemblyOutputSinks<>
{
   GENDIL_HOST_DEVICE void Add(const AssemblyEntry&, Real) const {}
};
/// One sink followed by the remaining sinks in the same call order.
template<class Head, class... Tail>
struct AssemblyOutputSinks<Head, Tail...>
{
   Head head;
   AssemblyOutputSinks<Tail...> tail;
   GENDIL_HOST_DEVICE void Add(const AssemblyEntry& entry, Real value) const
   {
      head.Add(entry, value);
      tail.Add(entry, value);
   }
};

/// Construct the empty host-side dispatch aggregate.
inline auto MakeAssemblyOutputSinks() { return AssemblyOutputSinks<>{}; }
/**
 * @brief Copy lightweight sink handles into an ordered dispatch aggregate.
 *
 * Construct this aggregate on the host after preparing each leaf's execution
 * views, then capture it in the numerical traversal. Construction does not bind
 * policies, allocate output buffers, synchronize memory, or establish ownership
 * of storage borrowed by the leaves.
 */
template<class Head, class... Tail>
auto MakeAssemblyOutputSinks(Head head, Tail... tail)
{
   return AssemblyOutputSinks<Head, Tail...>{head, MakeAssemblyOutputSinks(tail...)};
}

} // namespace details
} // namespace gendil
