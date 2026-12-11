// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Sum heterogeneous vector maps over one common input and output space.
 *
 * Supply a nonempty tuple of maps to @ref gendil::MakePiecewiseVectorMap. The
 * result represents @f$F(x)=\sum_p F_p(x)@f$, including affine or nonlinear
 * pieces. Each piece sees the complete input vector and contributes to the same
 * output numbering; this is not a partition into vector subranges.
 *
 * @code
 * auto sum = MakePiecewiseVectorMap(std::tie(cell_operator, interface_matrix));
 * Apply(sum, x, y);    // y = cell_operator(x) + interface_matrix*x
 * ApplyAdd(sum, x, y); // Add the same action to the existing y.
 * @endcode
 * Here @c std::tie borrows the pieces. A tuple of values owns its pieces and may
 * contain move-only matrices. Keep borrowed pieces and their captured data alive
 * through application. For a sum restricted to known linear pieces, use
 * @ref gendil::PiecewiseMatrix.
 */

#include "gendil/Algebra/linearmaptraits.hpp"
#include "gendil/Algebra/Vector/access.hpp"
#include "gendil/prelude.hpp"
#include <tuple>
#include <type_traits>
#include <utility>

namespace gendil {
namespace piecewise_vector_map_detail {

/// Test application of every tuple member to the same complete vector types.
template<class Pieces, class Input, class Output, size_t... I>
consteval bool SupportsApply(std::index_sequence<I...>)
{
   return (VectorMap<std::remove_cvref_t<std::tuple_element_t<I, Pieces>>,
      Input, Output> && ...);
}

template<class Pieces, class Input, class Output>
concept ApplicablePieces = SupportsApply<Pieces, Input, Output>(
   std::make_index_sequence<std::tuple_size_v<Pieces>>{}) &&
   requires(const Input& input, const Output& output)
   {
      GetVectorSize(input);
      GetVectorSize(output);
   };

// Use free dispatch so maps need no backend member and may customize through ADL.
template<class Map, class Input, class Output>
void Add(const Map& map, const Input& input, Output& output)
{
   ApplyAdd(map, input, output);
}

} // namespace piecewise_vector_map_detail

/**
 * @brief Store maps whose actions add over the same algebraic vector spaces.
 *
 * @tparam Pieces Nonempty tuple of owning maps or explicit map references.
 * Construct from that tuple to retain its ownership choices and infer common
 * dimensions. @ref InputSize and @ref OutputSize expose those extents. Application
 * overwrites or adds the sum without allocating an intermediate vector.
 *
 * Every piece must have the same dimensions, including gaps in its numbering.
 * Dimensions are checked at construction and again before application; captured
 * coefficients may change while extents stay fixed. Availability of application
 * is checked separately for the supplied vector types. A construction-only
 * representation may be stored but makes the sum non-applicable.
 *
 * Host application uses the first piece for replacement and adds the rest in
 * tuple order; children may launch device work. This owner is not a device-kernel handle.
 * Each child controls its execution space and completion; this layer adds no
 * synchronization or MPI communication. The children must order accesses to the
 * common output consistently. Input and output storage must not overlap, and
 * pieces must not be updated concurrently with application.
 */
template<class Pieces>
class PiecewiseVectorMap
{
   static_assert(std::tuple_size_v<Pieces> != 0,
      "PiecewiseVectorMap requires at least one piece.");

public:
   /// Owned maps or explicit references, in their summation order.
   Pieces pieces;

   /**
    * @brief Retain the pieces and check their common dimensions.
    * @param[in] values Tuple moved into @c pieces; reference elements stay borrowed.
    */
   explicit PiecewiseVectorMap(Pieces values)
      : pieces(std::move(values))
   {
      if constexpr (std::tuple_size_v<Pieces> != 0)
      {
         input_size_ = GetInputSize(std::get<0>(pieces));
         output_size_ = GetOutputSize(std::get<0>(pieces));
         ValidatePieceSizes();
      }
   }

   /// Return the common full input extent; no per-piece renumbering is performed.
   size_t InputSize() const { return input_size_; }
   /// Return the common full output extent, including rows absent from some pieces.
   size_t OutputSize() const { return output_size_; }

   /**
    * @brief Replace the output with the sum of the pieces' actions.
    * @param[in] input Vector of @ref InputSize entries, readable by every piece.
    * @param[out] output Pre-sized vector of @ref OutputSize entries, fully overwritten.
    */
   template<class Input, class Output>
      requires piecewise_vector_map_detail::ApplicablePieces<Pieces, Input, Output>
   void operator()(const Input& input, Output& output) const
   {
      ValidateVectorSizes(input, output);
      Apply(std::get<0>(pieces), input, output);
      [&]<size_t... I>(std::index_sequence<I...>)
      {
         (piecewise_vector_map_detail::Add(std::get<I + 1>(pieces), input, output), ...);
      }(std::make_index_sequence<std::tuple_size_v<Pieces> - 1>{});
   }

   /**
    * @brief Add every piece's action to the current output.
    * @param[in] input Vector of @ref InputSize entries, shared by all pieces.
    * @param[in,out] output Pre-sized vector incremented by the complete sum.
    */
   template<class Input, class Output>
      requires piecewise_vector_map_detail::ApplicablePieces<Pieces, Input, Output>
   void ApplyAdd(const Input& input, Output& output) const
   {
      ValidateVectorSizes(input, output);
      std::apply([&](const auto&... piece)
      { (piecewise_vector_map_detail::Add(piece, input, output), ...); }, pieces);
   }

private:
   void ValidatePieceSizes() const
   {
      std::apply([&](const auto&... piece)
      {
         GENDIL_VERIFY(((GetInputSize(piece) == input_size_ &&
            GetOutputSize(piece) == output_size_) && ...),
            "PiecewiseVectorMap pieces must have common input and output extents.");
      }, pieces);
   }

   template<class Input, class Output>
   void ValidateVectorSizes(const Input& input, const Output& output) const
   {
      ValidatePieceSizes();
      GENDIL_VERIFY(GetVectorSize(input) == input_size_,
         "PiecewiseVectorMap input vector has the wrong extent.");
      GENDIL_VERIFY(GetVectorSize(output) == output_size_,
         "PiecewiseVectorMap output vector has the wrong extent.");
   }

   size_t input_size_ = 0;
   size_t output_size_ = 0;
};

/// A sum is known linear when each of its pieces is individually known linear.
template<class Pieces>
struct linear_map_traits<PiecewiseVectorMap<Pieces>>
   : std::bool_constant<linear_map_detail::tuple_is_linear_v<Pieces>> {};

/**
 * @brief Construct a sum of maps with the tuple's explicit ownership choices.
 * @param[in] pieces Nonempty tuple of values or references with common dimensions.
 * @return A @ref PiecewiseVectorMap owning the tuple, preserving its reference
 * elements. Use @c std::tie to borrow, or move a tuple containing move-only owners.
 */
template<class Pieces>
auto MakePiecewiseVectorMap(Pieces&& pieces)
{
   return PiecewiseVectorMap<std::remove_cvref_t<Pieces>>{std::forward<Pieces>(pieces)};
}

} // namespace gendil
