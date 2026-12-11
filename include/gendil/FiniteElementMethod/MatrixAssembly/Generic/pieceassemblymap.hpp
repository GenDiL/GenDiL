// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Route each computed contribution to one matrix piece of an output.
 *
 * Preparation supplies a source-to-piece table and the address maps and writers
 * of those pieces. These borrowed execution handles take an @ref gendil::AssemblyEntry
 * and its already weighted value, resolve one destination, and accumulate there
 * if the entry was retained. They do not evaluate policies or weak forms.
 *
 * A source slot identifies a local contribution position before selection;
 * repeated terms may accumulate into the same slot. A piece identifies one
 * stored matrix in the logical output. Neither is a numerical buffer offset.
 * @ref gendil::details::PieceRoutingEntryMap combines the piece
 * choice with that piece's map to produce an @ref gendil::EntryAddress.
 * Recursive aggregates keep this dispatch independent of device-side tuple
 * operations. Their pointers borrow storage from the enclosing preparation,
 * which must remain accessible and alive until numerical kernels complete.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/preparedsparsematrixassembly.hpp"

namespace gendil::details {

/**
 * @brief Hold one borrowed address map per matrix piece, in routing order.
 * @tparam Count Number of maps, with cell pieces preceding interface pieces.
 * Constructed by @ref MakePieceEntryMaps from prepared piece handles; resolving
 * an entry consults only the selected map, preserving its inactive-entry result.
 */
template<size_t Count> struct PieceEntryMaps
{
   PreparedAssemblyEntryMap head;
   PieceEntryMaps<Count - 1> tail;

   /**
    * @brief Find a destination within the selected matrix piece.
    * @param[in] piece Zero-based piece index in this collection.
    * @param[in] entry Original contribution metadata expected by the child map.
    * @return A piece index and piece-local slot, or an inactive address.
    * The slot may refer to a retained contribution buffer or final CSR storage.
    */
   GENDIL_HOST_DEVICE EntryAddress Resolve(GlobalIndex piece, const AssemblyEntry& entry) const
   {
      if (piece == 0) return head.Resolve(entry);
      auto address = tail.Resolve(piece - 1, entry);
      ++address.target;
      return address;
   }
};
/// End of the map collection; resolving here returns an inactive address.
template<> struct PieceEntryMaps<0>
{
   GENDIL_HOST_DEVICE EntryAddress Resolve(GlobalIndex, const AssemblyEntry&) const { return {}; }
};

/**
 * @brief Hold the numerical writers corresponding to @ref PieceEntryMaps.
 * @tparam Count Number of writers, in the same order as the maps.
 * Handles borrow each piece's value buffer; dispatch changes only the selected
 * buffer. The enclosing driver must order reset, emission, and finalization.
 */
template<size_t Count> struct PieceEntryWriters
{
   PreparedAssemblyWriter head;
   PieceEntryWriters<Count - 1> tail;

   /**
    * @brief Accumulate one weighted value at an already resolved destination.
    * @param[in] address Active address with a valid piece index and local slot.
    * @param[in] entry Original contribution metadata passed to the selected writer.
    * @param[in] value Scalar already including the restriction weights.
    * The caller checks activity; the chosen writer supplies ordinary or atomic
    * accumulation according to its prepared access contract.
    */
   GENDIL_HOST_DEVICE void Add(EntryAddress address, const AssemblyEntry& entry, Real value) const
   {
      if (address.target == 0) head.Add(address, entry, value);
      else { --address.target; tail.Add(address, entry, value); }
   }
   /**
    * @brief Restrict the writers' existing atomic flags for one execution phase.
    * @param[in] enabled Keep eligible atomic writes when @c true; disable them
    * when @c false. An already disabled writer is never enabled by this call.
    * Phase binding applies this to a handle copy, leaving RawCOO writes ordinary.
    */
   void SetAtomicUpdates(bool enabled)
   {
      // A false flag may also mean a RawCOO writer: never enable atomics there.
      head.atomic_updates = head.atomic_updates && enabled;
      tail.SetAtomicUpdates(enabled);
   }
};
/// Empty writer collection; dispatch and phase configuration have no effect.
template<> struct PieceEntryWriters<0>
{
   GENDIL_HOST_DEVICE void Add(EntryAddress, const AssemblyEntry&, Real) const {}
   void SetAtomicUpdates(bool) {}
};

/**
 * @brief Combine source-to-piece routing with each piece's storage addressing.
 * @tparam Count Number of destination matrices in this logical output.
 * The borrowed @c source_pieces table has one entry per original source slot;
 * @c pieces holds the corresponding child maps. @ref Resolve returns one
 * destination without changing algebraic coordinates or numerical storage.
 */
template<size_t Count> struct PieceRoutingEntryMap
{
   /// Borrowed routing metadata, ready in the selected host/device memory space.
   HostDevicePointer<const GlobalIndex> source_pieces;
   PieceEntryMaps<Count> pieces;
   /**
    * @brief Resolve an original source through its selected piece's map.
    * @param[in] entry Original contribution with an in-range @c source index.
    * @return The child map's address with its destination piece recorded.
    * Fixed global insertions do not pass through this map; reset restores them.
    */
   GENDIL_HOST_DEVICE EntryAddress Resolve(const AssemblyEntry& entry) const
   { return pieces.Resolve(source_pieces[entry.source], entry); }
};

/**
 * @brief Provide one kernel-copyable sink for a complete piecewise output.
 * @tparam Count Number of routed cell and interface matrices.
 * Built from a routing map and matching writers, this handle consumes computed
 * contributions and updates one retained destination per call. Copies borrow
 * the same buffers; they do not own storage, mark arrays writable, or synchronize.
 */
template<size_t Count> struct PieceOutputExecution
{
   PieceRoutingEntryMap<Count> map;
   PieceEntryWriters<Count> writer;
   /**
    * @brief Route and accumulate a contribution, skipping rejected entries.
    * @param[in] entry Original source and algebraic coordinate metadata.
    * @param[in] value Already weighted scalar to add to the selected piece.
    */
   GENDIL_HOST_DEVICE void Add(const AssemblyEntry& entry, Real value) const
   {
      const auto address = map.Resolve(entry);
      if (address.IsActive()) writer.Add(address, entry, value);
   }
   /// @copydoc PieceEntryWriters::SetAtomicUpdates
   void SetAtomicUpdates(bool enabled) { writer.SetAtomicUpdates(enabled); }
};

/// Return the empty map collection used to terminate recursive construction.
inline auto MakePieceEntryMaps() { return PieceEntryMaps<0>{}; }
/**
 * @brief Copy prepared piece maps into a kernel-copyable collection.
 * @param[in] head First piece's borrowed execution handle.
 * @param[in] tail Remaining handles in routing order.
 * @return Maps in the supplied order; ownership remains with the piece owners.
 */
template<class... Tail>
auto MakePieceEntryMaps(PreparedOutputExecution head, Tail... tail)
{ return PieceEntryMaps<1 + sizeof...(Tail)>{head.map, MakePieceEntryMaps(tail...)}; }
/// Return the empty writer collection used to terminate recursive construction.
inline auto MakePieceEntryWriters() { return PieceEntryWriters<0>{}; }
/**
 * @brief Copy prepared piece writers in the same order as their maps.
 * @param[in] head First piece's borrowed execution handle.
 * @param[in] tail Remaining handles in routing order.
 * @return Writers borrowing the existing numerical buffers and access flags.
 */
template<class... Tail>
auto MakePieceEntryWriters(PreparedOutputExecution head, Tail... tail)
{ return PieceEntryWriters<1 + sizeof...(Tail)>{head.writer, MakePieceEntryWriters(tail...)}; }

} // namespace gendil::details
