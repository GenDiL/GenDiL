// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Describe where assembly contributions originate before choosing storage.
 *
 * Sparse preparation needs the row and column of every possible contribution
 * before numerical evaluation begins. AssemblyStructure records those original
 * coordinates and their element blocks; a stream of OutputContribution records
 * then describes the contributions retained or inserted for one output.
 *
 * Two source slots can have the same algebraic coordinates. Keeping their
 * identities separate lets RawCOO preserve contributions while canonical
 * formats combine them. Neither a source slot nor a source block identifies a
 * final sparse-storage position: the prepared output map supplies that address.
 *
 * These are internal preparation records, not sparse matrices. The structure's
 * vectors own host metadata and are not captured by numerical kernels. Output
 * preparation copies the necessary information into its own execution storage.
 * The records do not perform enumeration, policy evaluation, or validation.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/assemblyentrymap.hpp"
#include <cstddef>
#include <vector>

namespace gendil::details {

/**
 * @brief Identify one element-pair block in the original contribution layout.
 *
 * test_count and trial_count include restriction expansion and vector
 * components. Native expanded test entries vary fastest: for ordinals r and t,
 * the original scalar slot is begin + t * test_count + r. For example, a 2-by-3
 * block beginning at slot 10 places (r=1, t=2) at slot 15. The block occupies
 * test_count * trial_count slots, independently of later output selection.
 *
 * The block's position in AssemblyStructure::blocks is the AssemblyEntry::block
 * identity. Equal element pairs may occur in different source blocks, and
 * several numerical terms may accumulate into one source block's slots.
 * Element indices are local to their respective cell-space parts; piece routes
 * the block to a destination piece without changing its algebraic coordinates.
 */
struct AssemblySourceBlock
{
   /// First logical source slot, indexing AssemblyStructure::rows and cols.
   GlobalIndex begin = 0;
   /// Number of native expanded test entries, including components and aliases.
   GlobalIndex test_count = 0;
   /// Number of native expanded trial entries, including components and aliases.
   GlobalIndex trial_count = 0;
   /// Test element index within test_part's cell space.
   GlobalIndex row_element = 0;
   /// Trial element index within trial_part's cell space.
   GlobalIndex col_element = 0;
   /// Test cell-space part; zero for a single cell space.
   GlobalIndex test_part = 0;
   /// Trial cell-space part; zero for a single cell space.
   GlobalIndex trial_part = 0;
   /// Destination piece ordinal: cell parts first, then cross-part interfaces.
   GlobalIndex piece = 0;
   /// Source restrictions admit direct DG assembly; not proof of an analytical map.
   bool direct_eligible = false;
};

/**
 * @brief Own the complete source coordinates and block metadata on the host.
 *
 * rows[s] and cols[s] describe original source slot s before selection or
 * insertion. Both vectors have source_count entries; every coordinate lies
 * within the corresponding algebraic extent. Source slots cover the logical
 * contribution layout, not the number of numerical visits or unique matrix
 * entries. Coordinates can repeat and need not be sorted.
 *
 * num_rows and num_cols are independent algebraic extents, so rectangular
 * matrices, shifted numbering, and unrepresented rows or columns are possible.
 * Output selection does not renumber coordinates or shrink these extents.
 * blocks uses the same block ordering as the numerical traversal, with each
 * block's scalar range inside [0, source_count).
 *
 * Piece metadata describes source routing, not MPI ranks or ownership. For a
 * partition, cell pieces follow cell-part order; interface pieces follow the
 * cross-part interior-face parts in partition order. Attached boundaries and
 * same-part interiors belong to their cell piece. A nonpartitioned source uses
 * one cell piece and no interface pieces.
 *
 * Direct-eligibility metadata describes supported source restrictions even
 * when no contribution block exists. It does not establish that selected CSR
 * addresses are analytical; output preparation checks the final pattern.
 */
struct AssemblyStructure
{
   /// Full test-space algebraic extent, including unused rows.
   GlobalIndex num_rows = 0;
   /// Full trial-space algebraic extent, including unused columns.
   GlobalIndex num_cols = 0;
   /// Number of original logical scalar slots, before selection and insertion.
   GlobalIndex source_count = 0;
   /// Algebraic test coordinates indexed by source slot.
   std::vector<GlobalIndex> rows;
   /// Algebraic trial coordinates indexed by source slot.
   std::vector<GlobalIndex> cols;
   /// Source blocks indexed by AssemblyEntry::block.
   std::vector<AssemblySourceBlock> blocks;
   /// Number of cell pieces in the common piece numbering.
   size_t cell_piece_count = 1;
   /// Number of cross-part interface pieces, following all cell pieces.
   size_t interface_piece_count = 0;
   /// Whether this source uses a partition integration domain.
   bool partition = false;
   /// Whole-source direct eligibility used when there are no source blocks.
   bool empty_direct_eligible = true;
   /// Optional per-piece eligibility, also usable for pieces with no blocks.
   std::vector<bool> piece_direct_eligible;
};

/**
 * @brief Retain an original source contribution or supply an inserted value.
 *
 * An original entry has source < AssemblyStructure::source_count, coordinates
 * matching that source slot, and an ignored value member: numerical assembly
 * supplies its weighted contributions later. An original source identity may
 * appear at most once in a prepared output stream.
 *
 * source == InactiveAssemblyEntry instead denotes an insertion with the given
 * value. Here the sentinel means "no original source", not "discard this
 * entry". Insertions may repeat coordinates, including those of originals;
 * the destination format determines whether they remain separate or are summed.
 * Their values are fixed when output preparation caches its initial contents.
 *
 * The surrounding stream records selection and insertion order before sparse
 * canonicalization. This record owns no source data and performs no filtering.
 */
struct OutputContribution
{
   /// Algebraic test coordinate in the unchanged output extent.
   GlobalIndex row = 0;
   /// Algebraic trial coordinate in the unchanged output extent.
   GlobalIndex col = 0;
   /// Original source slot, or InactiveAssemblyEntry for an inserted constant.
   GlobalIndex source = InactiveAssemblyEntry;
   /// Inserted value; ignored when source identifies an original contribution.
   Real value = 0;
};

} // namespace gendil::details
