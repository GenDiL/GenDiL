// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Combine assembled and matrix-free linear pieces into one matrix action.
 *
 * @ref gendil::MakePiecewiseMatrix takes a tuple of known-linear pieces with
 * common algebraic dimensions. Its result applies their sum through
 * @ref gendil::PiecewiseVectorMap, preserving each piece's storage and execution
 * choices. @ref gendil::PiecewiseOutput additionally prepares separate cell,
 * interface, and insertion matrices from a weak form.
 *
 * @code
 * auto A = MakePiecewiseMatrix(std::tie(linear_operator, interface_matrix));
 * Apply(A, x, y); // Sum the matrix-free and assembled contributions.
 * @endcode
 * Each piece must represent its intended contribution subset. Supplying a full
 * operator as well as its interface contribution would count that interface twice.
 * This composition does not apply sparse construction policies to matrix-free
 * pieces or perform MPI communication.
 */

#include "gendil/Algebra/piecewisevectormap.hpp"
#include <tuple>
#include <type_traits>
#include <utility>

namespace gendil {

/// Compatibility dispatch tag; application is implemented by the generic map sum.
struct PiecewiseMatrixBackend {};

namespace piecewise_matrix_detail {

/// A manually composed matrix has no separate assembly-insertion piece.
struct NoInsertions {};

/** Borrow summands in application order: assembly insertions first, then pieces. */
template<class Pieces, class Insertions>
auto BorrowPieces(const Pieces& pieces, const Insertions& insertions)
{
   return std::apply([&](const auto&... piece)
   {
      if constexpr (std::is_same_v<Insertions, NoInsertions>)
         return std::tie(piece...);
      else
         return std::tie(insertions, piece...);
   }, pieces);
}

} // namespace piecewise_matrix_detail

/**
 * @brief Store a sum whose every piece is declared linear in its input.
 *
 * @tparam Pieces Tuple of owning maps/matrices or explicit const references.
 * @tparam Insertions Optional separate matrix for global assembly insertions.
 * @ref MakePiecewiseMatrix infers dimensions from a nonempty tuple. Assembly
 * supplies explicit dimensions and the insertion matrix. The object exposes
 * @c pieces and, for assembly results, @c insertions without merging their storage.
 * Their sum is @f$A=A_{\mathrm{insertions}}+\sum_p A_p@f$.
 *
 * @ref is_linear_map_v must hold for every summand. Unknown custom types require
 * an explicit @ref linear_map_traits specialization. Linear weak-form operators
 * qualify; affine loads, nonlinear residuals, and opaque active-input callbacks
 * do not. Linearity does not imply application support: RawCOO can be stored,
 * but the result remains construction-only until every piece is applicable.
 *
 * Value members own their pieces; reference members borrow them. Keep borrowed
 * owners alive and unmoved, and do not overlap application with updates.
 * Replacement/addition, dimension validation, ordering, memory accessibility,
 * and nonoverlap follow @ref PiecewiseVectorMap. No numerical buffers are copied
 * or allocated when delegating application to that shared implementation.
 */
template<class Pieces, class Insertions = piecewise_matrix_detail::NoInsertions>
struct PiecewiseMatrix
{
   static_assert(linear_map_detail::tuple_is_linear_v<Pieces> &&
      (std::is_same_v<Insertions, piecewise_matrix_detail::NoInsertions> ||
         is_linear_map_v<Insertions>),
      "PiecewiseMatrix requires every piece to be known linear.");

   /// Common full output and input dimensions, including unused coordinates.
   GlobalIndex num_rows = 0, num_cols = 0;
   /// Owning maps or borrowed references, in summation order.
   Pieces pieces;
   /// Once-per-output assembly insertions; absent for the tuple-only factory.
   Insertions insertions;
   /// Compatibility tag for explicit backend dispatch.
   PiecewiseMatrixBackend backend;

   /**
    * @brief Retain a nonempty tuple of linear pieces and infer its dimensions.
    * @param[in] values Tuple moved into @c pieces, preserving reference elements.
    */
   explicit PiecewiseMatrix(Pieces values)
      requires std::is_same_v<Insertions, piecewise_matrix_detail::NoInsertions>
      : pieces(std::move(values))
   {
      const auto map = BorrowMap();
      num_rows = map.OutputSize();
      num_cols = map.InputSize();
   }

   /**
    * @brief Retain the pieces and fixed insertions prepared by sparse assembly.
    * @param[in] rows Full algebraic output extent.
    * @param[in] cols Full algebraic input extent.
    * @param[in] values Cell/interface matrices in target order.
    * @param[in] inserted Separate insertion matrix, owning or borrowed.
    * All piece dimensions must match @p rows and @p cols. The final unnamed
    * argument preserves explicit @ref PiecewiseMatrixBackend dispatch construction.
    */
   PiecewiseMatrix(
      GlobalIndex rows,
      GlobalIndex cols,
      Pieces values,
      Insertions inserted,
      PiecewiseMatrixBackend = {})
      : num_rows(rows), num_cols(cols), pieces(std::move(values)),
        insertions(std::forward<Insertions>(inserted))
   {
      ValidateDimensions(BorrowMap());
   }

private:
   using BorrowedPieces = decltype(piecewise_matrix_detail::BorrowPieces(
      std::declval<const Pieces&>(), std::declval<const Insertions&>()));

   auto BorrowMap() const
   {
      return MakePiecewiseVectorMap(piecewise_matrix_detail::BorrowPieces(pieces, insertions));
   }

   template<class Map>
   void ValidateDimensions(const Map& map) const
   {
      GENDIL_VERIFY(map.InputSize() == num_cols && map.OutputSize() == num_rows,
         "PiecewiseMatrix dimensions must match its pieces.");
   }

public:
   /**
    * @brief Replace the output with the complete matrix action.
    * @param[in] input Nonoverlapping input of @c num_cols entries.
    * @param[out] output Pre-sized vector of @c num_rows entries, fully overwritten.
    */
   template<class Input, class Output>
      requires piecewise_vector_map_detail::ApplicablePieces<BorrowedPieces, Input, Output>
   void operator()(const Input& input, Output& output) const
   {
      const auto map = BorrowMap();
      ValidateDimensions(map);
      map(input, output);
   }

   /**
    * @brief Add the complete matrix action to the existing output.
    * @param[in] input Full input vector readable by every piece.
    * @param[in,out] output Pre-sized vector incremented by the sum.
    */
   template<class Input, class Output>
      requires piecewise_vector_map_detail::ApplicablePieces<BorrowedPieces, Input, Output>
   void ApplyAdd(const Input& input, Output& output) const
   {
      const auto map = BorrowMap();
      ValidateDimensions(map);
      map.ApplyAdd(input, output);
   }
};

/// Propagate the same semantic checks when a matrix is nested in another sum.
template<class Pieces, class Insertions>
struct linear_map_traits<PiecewiseMatrix<Pieces, Insertions>>
   : std::bool_constant<linear_map_detail::tuple_is_linear_v<Pieces> &&
      (std::is_same_v<Insertions, piecewise_matrix_detail::NoInsertions> ||
         is_linear_map_v<Insertions>)> {};

/**
 * @brief Construct a checked linear sum from a nonempty tuple of pieces.
 * @param[in] pieces Tuple of values or explicit references with common dimensions.
 * @return An owning @ref PiecewiseMatrix tuple wrapper. Reference elements stay
 * borrowed; use @c std::tie to borrow or move tuples containing move-only owners.
 */
template<class Pieces>
auto MakePiecewiseMatrix(Pieces&& pieces)
{
   return PiecewiseMatrix<std::remove_cvref_t<Pieces>>{std::forward<Pieces>(pieces)};
}

/// Explicit backend dispatch preserves @ref PiecewiseMatrix replacement semantics.
template<class Pieces, class Insertions, class Input, class Output>
   requires requires(const PiecewiseMatrix<Pieces, Insertions>& matrix,
      const Input& input, Output& output) { matrix(input, output); }
void Apply(
   const PiecewiseMatrixBackend&,
   const PiecewiseMatrix<Pieces, Insertions>& matrix,
   const Input& input,
   Output& output)
{ matrix(input, output); }

/// Explicit backend dispatch preserves @ref PiecewiseMatrix::ApplyAdd semantics.
template<class Pieces, class Insertions, class Input, class Output>
   requires requires(const PiecewiseMatrix<Pieces, Insertions>& matrix,
      const Input& input, Output& output) { matrix.ApplyAdd(input, output); }
void ApplyAdd(
   const PiecewiseMatrixBackend&,
   const PiecewiseMatrix<Pieces, Insertions>& matrix,
   const Input& input,
   Output& output)
{ matrix.ApplyAdd(input, output); }

} // namespace gendil
