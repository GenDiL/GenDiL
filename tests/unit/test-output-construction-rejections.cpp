// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)

#include "gendil/FiniteElementMethod/MatrixAssembly/outputconstruction.hpp"

#ifndef GENDIL_OUTPUT_REJECT_CASE
#define GENDIL_OUTPUT_REJECT_CASE 0
#endif

#if GENDIL_OUTPUT_REJECT_CASE == 7 || GENDIL_OUTPUT_REJECT_CASE == 8
#include "gendil/gendil.hpp"
#endif

using namespace gendil;

namespace {
struct GlobalKeep
{
   [[maybe_unused]] static constexpr auto stage = FilterStage::Global;
   bool Keep(GlobalIndex, GlobalIndex) const { return true; }
};
struct LocalInsertion
{
   [[maybe_unused]] static constexpr auto stage = FilterStage::Local;
   bool Keep(GlobalIndex, GlobalIndex) const { return true; }
   GlobalIndex InsertedEntryCount() const { return 0; }
   auto InsertedEntry(GlobalIndex) const { return details::ConstructedOutputEntry{0,0,1}; }
};
struct CountOnly
{
   [[maybe_unused]] static constexpr auto stage = FilterStage::Global;
   bool Keep(GlobalIndex, GlobalIndex) const { return true; }
   GlobalIndex InsertedEntryCount() const { return 0; }
};
struct EntryOnly
{
   [[maybe_unused]] static constexpr auto stage = FilterStage::Global;
   bool Keep(GlobalIndex, GlobalIndex) const { return true; }
   auto InsertedEntry(GlobalIndex) const { return details::ConstructedOutputEntry{0,0,1}; }
};
struct WrongStageType
{
   [[maybe_unused]] static constexpr bool stage = true;
   bool Keep(GlobalIndex, GlobalIndex) const { return true; }
};
struct MissingKeep { [[maybe_unused]] static constexpr auto stage = FilterStage::Global; };
struct UnknownStage
{
   [[maybe_unused]] static constexpr auto stage = static_cast<FilterStage>(42);
   bool Keep(GlobalIndex, GlobalIndex) const { return true; }
};
} // namespace

namespace bad_binding {
struct DeclaredLocal { [[maybe_unused]] static constexpr auto stage = FilterStage::Local; };
template<bool OnDevice>
auto BindOutputPolicy(const DeclaredLocal&) { return GlobalKeep{}; }
} // namespace bad_binding

int main()
{
#if GENDIL_OUTPUT_REJECT_CASE == 0
   (void) details::BindOutputPolicies<false>(Compose(DiagonalSelection{}, Compose(), GlobalKeep{}));
#elif GENDIL_OUTPUT_REJECT_CASE == 1
   (void) Compose(GlobalKeep{}, DiagonalSelection{});
#elif GENDIL_OUTPUT_REJECT_CASE == 2
   (void) Compose(LocalInsertion{});
#elif GENDIL_OUTPUT_REJECT_CASE == 3
   (void) Compose(CountOnly{});
#elif GENDIL_OUTPUT_REJECT_CASE == 4
   (void) Compose(EntryOnly{});
#elif GENDIL_OUTPUT_REJECT_CASE == 5
   (void) Compose(WrongStageType{});
#elif GENDIL_OUTPUT_REJECT_CASE == 6
   (void) details::BindOutputPolicies<false>(MissingKeep{});
#elif GENDIL_OUTPUT_REJECT_CASE == 7 || GENDIL_OUTPUT_REJECT_CASE == 8
   CartesianMesh<1> mesh({1}, {1.}, {0.}, false);
   const auto fe = MakeLegendreFiniteElement(FiniteElementOrders<0>{});
   const auto space = MakeFiniteElementSpace(mesh, fe);
   const auto rules = MakeIntegrationRule(IntegrationRuleNumPoints<1>{});
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto a = integrate(Cells<"mesh">{}, TrialSpace<"u">{} * TestSpace<"v">{});
#if GENDIL_OUTPUT_REJECT_CASE == 7
   (void) AssembleSparseMatrix<MatrixAssemblyType::BSR, SerialKernelConfiguration>(
      a, context, rules, DiagonalSelection{});
#else
   (void) AssembleSparseMatrix<MatrixAssemblyType::SGBSR, SerialKernelConfiguration>(
      a, context, rules, DiagonalSelection{});
#endif
#elif GENDIL_OUTPUT_REJECT_CASE == 9
   (void) details::BindOutputPolicies<false>(bad_binding::DeclaredLocal{});
#elif GENDIL_OUTPUT_REJECT_CASE == 10
   (void) Compose(UnknownStage{});
#else
#error "Unknown GENDIL_OUTPUT_REJECT_CASE"
#endif
}
