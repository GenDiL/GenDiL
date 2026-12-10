// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

/**
 * @file
 * @brief Select sparse contributions and construct prescribed matrix entries.
 *
 * Pass a policy to AssembleSparseMatrix, for example
 * `Compose(DiagonalSelection{}, DirichletElimination{essential})`.
 * Local policies select resolved algebraic coordinates before emission; global
 * policies select completed RawCOO contributions before duplicate reduction.
 * Global policies may then insert entries once per complete output. This is a
 * matrix construction interface, not an inverse-preconditioner interface.
 */

#include "gendil/Algebra/Constraints/essentialdofs.hpp"
#include "gendil/Utilities/MemoryManagement/synchostdevicearray.hpp"

#include <concepts>
#include <type_traits>
#include <utility>

namespace gendil {

enum class FilterStage { Local, Global };

/** Retain all contributions to the algebraic diagonal. */
struct DiagonalSelection
{
   static constexpr auto stage = FilterStage::Local;

   GENDIL_HOST_DEVICE
   constexpr bool Keep(GlobalIndex row, GlobalIndex col) const
   {
      return row == col;
   }
};

/**
 * Replace constrained equations by unit diagonals, retaining the original size.
 *
 * The essential owner is borrowed and must remain alive and unmoved for the
 * assembly call. Nonzero prescribed values require UpdateDirichletRhs using
 * the original operator; this policy changes only the matrix.
 */
struct DirichletElimination
{
   static constexpr auto stage = FilterStage::Global;
   const EssentialDofs* essential;

   explicit DirichletElimination(const EssentialDofs& dofs) : essential(&dofs) {}
   DirichletElimination(EssentialDofs&&) = delete;
   DirichletElimination(const EssentialDofs&&) = delete;
};

/**
 * Retain entries whose algebraic row and column have the same block label.
 *
 * Labels describe a disjoint partition and need not be consecutive. Storage is
 * borrowed and must remain alive, unmoved, and unchanged during assembly.
 */
struct BlockDiagonalSelection
{
   static constexpr auto stage = FilterStage::Local;
   const SyncHostDeviceArray<GlobalIndex, GlobalIndex>* block_ids;

   explicit BlockDiagonalSelection(
      const SyncHostDeviceArray<GlobalIndex, GlobalIndex>& ids) : block_ids(&ids) {}
   BlockDiagonalSelection(SyncHostDeviceArray<GlobalIndex, GlobalIndex>&&) = delete;
   BlockDiagonalSelection(const SyncHostDeviceArray<GlobalIndex, GlobalIndex>&&) = delete;
};

namespace details {

struct ConstructedOutputEntry
{
   GlobalIndex row;
   GlobalIndex col;
   Real value;
};

struct DirichletEliminationView
{
   static constexpr auto stage = FilterStage::Global;
   EssentialDofsView essential;

   GENDIL_HOST_DEVICE bool Keep(GlobalIndex row, GlobalIndex col) const
   {
      return !essential.Contains(row) && !essential.Contains(col);
   }
   GENDIL_HOST_DEVICE GlobalIndex InsertedEntryCount() const
   {
      return essential.Size();
   }
   GENDIL_HOST_DEVICE ConstructedOutputEntry InsertedEntry(GlobalIndex k) const
   {
      const auto i = essential[k];
      return {i, i, Real{1}};
   }
};

struct BlockDiagonalSelectionView
{
   static constexpr auto stage = FilterStage::Local;
   const GlobalIndex* block_ids;
   GlobalIndex size;

   GENDIL_HOST_DEVICE bool Keep(GlobalIndex row, GlobalIndex col) const
   {
      return block_ids[row] == block_ids[col];
   }
};

// A recursive aggregate keeps kernel-side traversal independent of std::tuple
// host-library annotations. Only borrowed views are captured by kernels.
template<class... Policies> struct OutputPolicySequence;
template<> struct OutputPolicySequence<> {};
template<class Head, class... Tail>
struct OutputPolicySequence<Head, Tail...>
{
   Head head;
   OutputPolicySequence<Tail...> tail;
};

template<class T> struct IsOutputPolicySequence : std::false_type {};
template<class... P>
struct IsOutputPolicySequence<OutputPolicySequence<P...>> : std::true_type {};

template<class T>
inline constexpr bool HasOutputPolicyStage = requires { std::remove_cvref_t<T>::stage; };

// Recognize malformed policy candidates too, so they receive policy diagnostics
// instead of accidentally entering the existing backend-taking overload.
template<class T>
inline constexpr bool IsOutputPolicy = HasOutputPolicyStage<T> ||
   IsOutputPolicySequence<std::remove_cvref_t<T>>::value;

template<class P, class = void>
struct ValidOutputPolicyStage : std::false_type {};
template<class P>
struct ValidOutputPolicyStage<P, std::void_t<decltype(
   std::integral_constant<FilterStage, std::remove_cvref_t<P>::stage>{})>>
   : std::bool_constant<std::remove_cvref_t<P>::stage == FilterStage::Local ||
                        std::remove_cvref_t<P>::stage == FilterStage::Global> {};
template<class P>
inline constexpr bool HasValidOutputPolicyStage = ValidOutputPolicyStage<P>::value;

template<class P>
inline constexpr bool HasInsertedEntryCount = requires(const P& p)
{
   p.InsertedEntryCount();
};
template<class P>
inline constexpr bool HasInsertedEntry = requires(const P& p)
{
   p.InsertedEntry(GlobalIndex{});
};

template<class P>
consteval void ValidateOutputPolicyDeclaration()
{
   static_assert(HasValidOutputPolicyStage<P>,
      "Output policy must declare a constant FilterStage::Local or FilterStage::Global stage.");
   static_assert(HasInsertedEntryCount<P> == HasInsertedEntry<P>,
      "Output policy must provide both InsertedEntryCount and InsertedEntry, or neither.");
   if constexpr (HasValidOutputPolicyStage<P>)
      static_assert(P::stage != FilterStage::Local ||
                    !(HasInsertedEntryCount<P> || HasInsertedEntry<P>),
         "Local output policies cannot insert entries.");
}

template<class... P>
consteval void ValidateOutputPolicyOrder(OutputPolicySequence<P...>*)
{
   (ValidateOutputPolicyDeclaration<P>(), ...);
   if constexpr ((HasValidOutputPolicyStage<P> && ...))
   {
      constexpr bool valid = []
      {
         bool global_seen = false;
         bool ordered = true;
         ((ordered = ordered && !(global_seen && P::stage == FilterStage::Local),
           global_seen = global_seen || P::stage == FilterStage::Global), ...);
         return ordered;
      }();
      static_assert(valid, "Output policies require all Local stages before all Global stages.");
   }
}

template<class P>
consteval void ValidateBoundOutputPolicy()
{
   ValidateOutputPolicyDeclaration<P>();
   static_assert(requires(const P& p) {
      { p.Keep(GlobalIndex{}, GlobalIndex{}) } -> std::convertible_to<bool>;
   }, "Bound output policy must provide Keep(row, col) const.");
   if constexpr (HasInsertedEntryCount<P> && HasInsertedEntry<P>)
   {
      static_assert(requires(const P& p) {
         { p.InsertedEntryCount() } -> std::convertible_to<GlobalIndex>;
         p.InsertedEntry(GlobalIndex{}).row;
         p.InsertedEntry(GlobalIndex{}).col;
         p.InsertedEntry(GlobalIndex{}).value;
      }, "InsertedEntry must return row, col, and value members and a valid entry count.");
   }
}

template<class Head, class... Tail>
auto PrependOutputPolicy(Head head, OutputPolicySequence<Tail...> tail)
{
   return OutputPolicySequence<Head, Tail...>{std::move(head), std::move(tail)};
}

template<class P>
auto AsOutputPolicySequence(P p)
{
   return OutputPolicySequence<P>{std::move(p), {}};
}
template<class... P>
auto AsOutputPolicySequence(OutputPolicySequence<P...> p) { return p; }

template<class... Right>
auto ConcatOutputPolicies(OutputPolicySequence<>, OutputPolicySequence<Right...> right)
{
   return right;
}
template<class Head, class... Tail, class... Right>
auto ConcatOutputPolicies(
   OutputPolicySequence<Head, Tail...> left,
   OutputPolicySequence<Right...> right)
{
   return PrependOutputPolicy(std::move(left.head),
      ConcatOutputPolicies(std::move(left.tail), std::move(right)));
}

inline auto ComposeOutputPolicies() { return OutputPolicySequence<>{}; }
template<class Head, class... Tail>
auto ComposeOutputPolicies(Head head, Tail... tail)
{
   return ConcatOutputPolicies(AsOutputPolicySequence(std::move(head)),
      ComposeOutputPolicies(std::move(tail)...));
}

template<class P, bool Valid = HasValidOutputPolicyStage<P>>
struct LocalOutputPolicyLeaf : std::false_type {};
template<class P>
struct LocalOutputPolicyLeaf<P, true>
   : std::bool_constant<P::stage == FilterStage::Local> {};
template<class P> struct HasLocalOutputPoliciesTrait : LocalOutputPolicyLeaf<P> {};
template<class... P>
struct HasLocalOutputPoliciesTrait<OutputPolicySequence<P...>>
   : std::bool_constant<(HasLocalOutputPoliciesTrait<P>::value || ...)> {};
template<class P>
inline constexpr bool HasLocalOutputPolicies =
   HasLocalOutputPoliciesTrait<std::remove_cvref_t<P>>::value;

template<class P>
void ValidateOutputPolicyExtents(const P&, GlobalIndex, GlobalIndex) {}
inline void ValidateOutputPolicyExtents(
   const DirichletElimination& p, GlobalIndex rows, GlobalIndex cols)
{
   GENDIL_VERIFY(rows == cols && p.essential->NumDofs() == rows,
      "Dirichlet elimination requires a square matrix matching the essential DoF extent.");
}
inline void ValidateOutputPolicyExtents(
   const DirichletEliminationView& p, GlobalIndex rows, GlobalIndex cols)
{
   GENDIL_VERIFY(rows == cols && p.essential.NumDofs() == rows,
      "Dirichlet elimination requires a square matrix matching the essential DoF extent.");
}
inline void ValidateOutputPolicyExtents(
   const BlockDiagonalSelection& p, GlobalIndex rows, GlobalIndex cols)
{
   GENDIL_VERIFY(rows == cols && GetSize(*p.block_ids) == rows,
      "Block-diagonal selection requires a square matrix and one block ID per algebraic DoF.");
}
inline void ValidateOutputPolicyExtents(
   const BlockDiagonalSelectionView& p, GlobalIndex rows, GlobalIndex cols)
{
   GENDIL_VERIFY(rows == cols && p.size == rows,
      "Block-diagonal selection requires a square matrix and one block ID per algebraic DoF.");
}
inline void ValidateOutputPolicyExtents(const OutputPolicySequence<>&, GlobalIndex, GlobalIndex) {}
template<class Head, class... Tail>
void ValidateOutputPolicyExtents(
   const OutputPolicySequence<Head, Tail...>& p, GlobalIndex rows, GlobalIndex cols)
{
   ValidateOutputPolicyExtents(p.head, rows, cols);
   ValidateOutputPolicyExtents(p.tail, rows, cols);
}

GENDIL_HOST_DEVICE inline constexpr bool KeepLocalOutputEntry(
   const OutputPolicySequence<>&, GlobalIndex, GlobalIndex) { return true; }
template<class Head, class... Tail>
GENDIL_HOST_DEVICE bool KeepLocalOutputEntry(
   const OutputPolicySequence<Head, Tail...>& p, GlobalIndex row, GlobalIndex col)
{
   if constexpr (Head::stage == FilterStage::Local)
      return p.head.Keep(row, col) && KeepLocalOutputEntry(p.tail, row, col);
   else return KeepLocalOutputEntry(p.tail, row, col);
}

} // namespace details

/** Compose matrix transformations left to right, with Local before Global. */
template<class... Policies>
auto Compose(Policies... policies)
{
   auto result = details::ComposeOutputPolicies(std::move(policies)...);
   details::ValidateOutputPolicyOrder(static_cast<decltype(result)*>(nullptr));
   return result;
}

/**
 * Bind a ready-to-use custom policy by value.
 *
 * Custom types may overload this function in their associated namespace to
 * acquire selected-memory views. Keep and insertion hooks must be callable in
 * the chosen execution space; policy data must remain stable during assembly.
 */
template<bool OnDevice, class Policy>
auto BindOutputPolicy(const Policy& policy) { return policy; }

template<bool OnDevice>
auto BindOutputPolicy(const DirichletElimination& policy)
{
   return details::DirichletEliminationView{
      GetKernelReadView<OnDevice>(*policy.essential)};
}

template<bool OnDevice>
auto BindOutputPolicy(const BlockDiagonalSelection& policy)
{
   const auto* ids = [&] {
      if constexpr (OnDevice) return ReadDevice(*policy.block_ids);
      else return ReadHost(*policy.block_ids);
   }();
   return details::BlockDiagonalSelectionView{
      ids, static_cast<GlobalIndex>(GetSize(*policy.block_ids))};
}

namespace details {

template<bool OnDevice>
auto BindOutputPolicySequence(const OutputPolicySequence<>&) { return OutputPolicySequence<>{}; }
template<bool OnDevice, class Head, class... Tail>
auto BindOutputPolicySequence(const OutputPolicySequence<Head, Tail...>& p)
{
   // The unqualified call deliberately enables user-defined ADL binding.
   auto head = BindOutputPolicy<OnDevice>(p.head);
   ValidateBoundOutputPolicy<decltype(head)>();
   static_assert(decltype(head)::stage == Head::stage,
      "Binding an output policy must preserve its declared stage.");
   return PrependOutputPolicy(std::move(head), BindOutputPolicySequence<OnDevice>(p.tail));
}

template<bool OnDevice, class Policy>
auto BindOutputPolicies(const Policy& policy)
{
   auto sequence = AsOutputPolicySequence(policy);
   ValidateOutputPolicyOrder(static_cast<decltype(sequence)*>(nullptr));
   return BindOutputPolicySequence<OnDevice>(sequence);
}

} // namespace details
} // namespace gendil
