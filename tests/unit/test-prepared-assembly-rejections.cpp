// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
/**
 * @file
 * @brief Exercise diagnostics for unsupported or invalid prepared-assembly requests.
 *
 * @c GENDIL_PREPARED_REJECT_CASE selects an intentionally invalid compile-time
 * request. In the default build, an optional command-line mode selects a runtime
 * rejection; no mode checks that an unrecognized global policy falls back to
 * contribution-stream assembly. CTest checks the expected failure and diagnostic
 * for rejection cases; the no-mode control returns zero when fallback succeeds.
 * The @c piecewise-local mode checks that @ref gendil::PiecewiseOutput rejects an
 * ordinary mesh context rather than a partition integration domain.
 */
#include <gendil/gendil.hpp>
#include <array>
#include <string_view>

#ifndef GENDIL_PREPARED_REJECT_CASE
#define GENDIL_PREPARED_REJECT_CASE 0
#endif

using namespace gendil;
using enum MatrixAssemblyType;
struct UnloweredGlobal
{
   static constexpr auto stage = FilterStage::Global;
   GENDIL_HOST_DEVICE bool Keep(GlobalIndex, GlobalIndex) const { return true; }
};

template<FormExpr Form>
auto EmptyForm(const Form&)
{
   using Signature = form_signature_t<Form>;
   using Original = typename form_symbols_t<Form>::plain_declarations;
   using Declarations = weak_form_traits::symbol_summary<Original::supported,
      typename Original::active, typename Original::tests, typename Original::bound,
      typename Signature::callable_input_relations>;
   using Zero = ZeroExpr<Original, typename Signature::logical_output_sides>;
   auto term = integrate(Cells<"mesh">{}, Zero{});
   return SumFormExpr<std::tuple<decltype(term)>, Declarations>{std::tuple{term}};
}

int main(int argc, char** argv)
{
#if GENDIL_PREPARED_REJECT_CASE == 1
   (void)Output<BSR>();
#elif GENDIL_PREPARED_REJECT_CASE == 2
   (void)Output<SGBSR>();
#elif GENDIL_PREPARED_REJECT_CASE == 3
   (void)Output<COO>(Compose(), DirectDG{});
#elif GENDIL_PREPARED_REJECT_CASE == 5
   (void)Outputs();
#else
   const Cartesian1DMesh mesh(1, 1);
   const auto fe = MakeLobattoFiniteElement(FiniteElementOrders<1>{});
   const auto space = MakeFiniteElementSpace(mesh, fe);
   const auto context = MakeWeakFormContext(MakeTrialField<"u">(space),
      MakeTestField<"v">(space), MakeIntegrationDomain<"mesh">(mesh));
   const auto form = integrate(Cells<"mesh">{}, TrialSpace<"u">{} * TestSpace<"v">{});
   const auto rules = MakeIntegrationRule(IntegrationRuleNumPoints<2>{});
#if GENDIL_PREPARED_REJECT_CASE == 4
   (void)PrepareAssembly<SerialKernelConfiguration>(form, context, rules,
      Outputs(Output<CSR>(UnloweredGlobal{}, DirectDG{})));
#else
   // Custom globals without direct lowering remain valid on AutoAssembly.
   auto prepared = PrepareAssembly<SerialKernelConfiguration>(form, context, rules,
      Outputs(Output<CSR>(UnloweredGlobal{})));
   const std::string_view mode = argc > 1 ? argv[1] : "";
   if (mode == "released")
   {
      auto matrices = ReleaseOutputs(std::move(prepared));
      (void)matrices;
      AssembleInto(prepared, form, context, rules);
   }
   else if (mode == "direct-indirect" || mode == "direct-indirect-empty")
   {
      const std::array<int, 2> indices{0, 1};
      HostDevicePointer<const int> map{};
      map.host_pointer = indices.data();
      const auto indirect = MakeFiniteElementSpace(mesh, fe,
         IndirectH1RestrictionSpecification{map, 2});
      const auto ctx = MakeWeakFormContext(MakeTrialField<"u">(indirect),
         MakeTestField<"v">(indirect), MakeIntegrationDomain<"mesh">(mesh));
      if (mode == "direct-indirect-empty")
         (void)PrepareAssembly<SerialKernelConfiguration>(EmptyForm(form), ctx, rules,
            Outputs(Output<CSR>(Compose(), DirectDG{})));
      else
         (void)PrepareAssembly<SerialKernelConfiguration>(form, ctx, rules,
            Outputs(Output<CSR>(Compose(), DirectDG{})));
   }
   else if (mode == "extent-change")
   {
      const auto shifted = MakeFiniteElementSpace(mesh, fe,
         ContiguousL2RestrictionSpecification{1, 3});
      const auto ctx = MakeWeakFormContext(MakeTrialField<"u">(shifted),
         MakeTestField<"v">(shifted), MakeIntegrationDomain<"mesh">(mesh));
      AssembleInto(prepared, form, ctx, rules);
   }
   else if (mode == "piecewise-local")
      (void)PrepareAssembly<SerialKernelConfiguration>(form, context, rules,
         Outputs(PiecewiseOutput(std::tuple{Target<CSR>()}, std::tuple{})));
   else
   {
      AssembleInto(prepared, form, context, rules);
      if (std::get<0>(prepared.output_plans).direct) return 1;
   }
#endif
#endif
}
