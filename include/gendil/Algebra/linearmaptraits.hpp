// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Identify maps whose action is known to be linear in their input.
 *
 * @ref gendil::is_linear_map_v inspects a type's semantic declaration, independently
 * of vector storage and application support. @ref gendil::LinearVectorMap combines
 * that declaration with the callable @ref gendil::VectorMap interface. Unknown
 * types remain unclassified; dimensions or an application backend do not prove
 * linearity. Native matrix types and linear weak-form operators opt in beside
 * their definitions.
 */

#include "gendil/Algebra/vectormapconcept.hpp"
#include <tuple>
#include <type_traits>
#include <utility>

namespace gendil {

/**
 * @brief Declare linearity for a map type, without requiring application support.
 * @tparam Map Unqualified map or matrix representation type.
 * The inherited @c value is false for unknown types. A specialization deriving
 * from @c std::true_type promises @f$F(ax+by)=aF(x)+bF(y)@f$ for fixed captured
 * data. It is a semantic contract, not a numerical test. Affine offsets are
 * excluded. Specializations must be visible before the trait is queried.
 */
template<class Map>
struct linear_map_traits : std::false_type {};

/// Whether @p Map is declared linear, ignoring constness and reference qualifiers.
template<class Map>
inline constexpr bool is_linear_map_v =
   linear_map_traits<std::remove_cvref_t<Map>>::value;

/**
 * @brief Require both known linearity and application to particular vector types.
 * @tparam Map Map type whose semantic declaration is inspected.
 * @tparam InputVector Input storage accepted by the map.
 * @tparam OutputVector Mutable output storage accepted by the map.
 * RawCOO is a linear representation without application support, so it can
 * satisfy @ref is_linear_map_v without satisfying this concept.
 */
template<class Map, class InputVector, class OutputVector>
concept LinearVectorMap = is_linear_map_v<Map> &&
   VectorMap<Map, InputVector, OutputVector>;

namespace linear_map_detail {

/// Inspect a tuple's element types without constructing or copying its objects.
template<class Tuple, size_t... I>
consteval bool TupleIsLinear(std::index_sequence<I...>)
{
   return (is_linear_map_v<std::tuple_element_t<I, std::remove_cvref_t<Tuple>>> && ...);
}

template<class Tuple>
inline constexpr bool tuple_is_linear_v = TupleIsLinear<Tuple>(
   std::make_index_sequence<std::tuple_size_v<std::remove_cvref_t<Tuple>>>{});

} // namespace linear_map_detail
} // namespace gendil
