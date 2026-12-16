// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
#pragma once

/**
 * @file
 * @brief Prepare cell and facet contribution coordinates before choosing storage.
 *
 * @ref gendil::details::MakeAssemblySource reads a weak form and its spaces/integration domains
 * from a context. It returns a source: an owner of potential contribution
 * coordinates and layouts. @ref gendil::details::LocalAssemblySource::MakeTargets or
 * @ref gendil::details::PartitionAssemblySource::MakeTargets binds them to a numerical output sink.
 */

#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/assemblysourcelayout.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/Generic/assemblysourcecoordinates.hpp"
#include "gendil/FiniteElementMethod/MatrixAssembly/COO/rawcooassembly.hpp"
#include "gendil/FiniteElementMethod/Restrictions/RestrictionTypes/contiguousl2restriction.hpp"

#include <array>
#include <tuple>
#include <type_traits>
#include <utility>

namespace gendil::details {

/**
 * @brief Identify restriction families considered for direct DG assembly.
 * @tparam Restriction Restriction type whose family is tested by @c value.
 */
template<class Restriction> struct DirectAssemblyRestriction : std::false_type {};
template<StaticDofShape Shape>
struct DirectAssemblyRestriction<ContiguousL2Restriction<Shape>> : std::true_type {};
template<StaticDofShape... Shapes>
struct DirectAssemblyRestriction<VectorRestriction<ContiguousL2Restriction<Shapes>...>>
   : std::true_type {};

/**
 * @brief Check whether a restriction's algebraic numbering permits direct assembly.
 *
 * @param[in] restriction Scalar or vector restriction supplying algebraic intervals.
 * @return @c true for an in-bounds contiguous scalar interval, or disjoint vector
 * component intervals with the vector's algebraic extent. Component order need
 * not match global interval order. Unsupported restriction families return @c false.
 *
 * This reads numbering only; it does not validate the final sparse pattern or
 * establish that concurrent numerical writes have distinct destinations.
 */
template<class Restriction>
bool ValidateDirectAssemblyIntervals(const Restriction& restriction)
{
   if constexpr (!DirectAssemblyRestriction<Restriction>::value) { return false; }
   else if constexpr (requires { restriction.component_restrictions; })
   {
      constexpr size_t n = std::tuple_size_v<typename Restriction::component_restrictions_type>;
      std::array<std::pair<GlobalIndex, GlobalIndex>, n> intervals;
      size_t i = 0;
      bool valid = true;
      std::apply([&](const auto&... component)
      {
         ((valid = ValidateDirectAssemblyIntervals(component) &&
            component.algebraic_dof_extent == restriction.algebraic_dof_extent && valid,
           intervals[i++] = {component.shift, component.num_local_dofs}), ...);
      }, restriction.component_restrictions);
      if (!valid) return false;
      for (size_t a = 0; a < n; ++a)
         for (size_t b = a + 1; b < n; ++b)
         {
            const auto [ab, an] = intervals[a];
            const auto [bb, bn] = intervals[b];
            if (an && bn && !(ab + an <= bb || bb + bn <= ab)) valid = false;
         }
      return valid;
   }
   else
      return restriction.shift <= restriction.algebraic_dof_extent &&
         restriction.num_local_dofs <= restriction.algebraic_dof_extent - restriction.shift;
}

/**
 * @brief Test both spaces' restrictions for direct-assembly eligibility.
 * @param[in] trial Trial space supplying the column restriction.
 * @param[in] test Test space supplying the row restriction; its extent may differ.
 * @return Whether both pass @ref ValidateDirectAssemblyIntervals.
 */
template<class Trial, class Test>
bool IsDirectAssemblyPair(const Trial& trial, const Test& test)
{
   return ValidateDirectAssemblyIntervals(GetRestriction(trial)) &&
      ValidateDirectAssemblyIntervals(GetRestriction(test));
}

/**
 * @brief Advance slot/block origins without changing part or piece identities.
 * @param[in,out] segment Origins advanced by the layout's counts.
 * @param[in] layout Layout supplying the reserved slot and block counts.
 */
template<class Layout>
void AdvanceAssemblySegment(AssemblySourceSegment& segment, const Layout& layout)
{
   segment.source = CheckedAdd(segment.source, RawCOOLayoutCapacity(layout), "Assembly source count overflow.");
   segment.block = CheckedAdd(segment.block, AssemblyLayoutBlockCount(layout), "Assembly source block overflow.");
}

/**
 * @brief Count cross-part interfaces in a partition type.
 * @tparam Partition Partition whose interior-face parts supply cell-part identities.
 * @return Number of interior-face parts joining distinct cell parts.
 */
template<class Partition>
constexpr size_t CrossAssemblyInterfaceCount()
{
   size_t n = 0;
   ConstexprLoop<Partition::num_interior_face_parts>([&](auto i)
   {
      using Part = std::tuple_element_t<decltype(i)::value, typename Partition::interior_face_parts_type>;
      if constexpr (Part::minus_cell_index != Part::plus_cell_index) ++n;
   });
   return n;
}

/**
 * @brief Record partition counts and direct-assembly eligibility, including zero forms.
 *
 * @param[in,out] structure Metadata receiving counts and eligibility; coordinates
 * and block records are unchanged.
 * @param[in] trial Mixed trial space supplying each cell part's restriction.
 * @param[in] test Mixed test space supplying each cell part's restriction.
 * @tparam Partition Partition type supplying the cell and interface grouping.
 *
 * Cell pieces use their restrictions' eligibility; cross-part pieces are
 * ineligible. An empty source is eligible only with one eligible cell part.
 * Output preparation still checks the selected pattern for direct assembly.
 */
template<class Partition, class Trial, class Test>
void SetPartitionAssemblyEligibility(AssemblyStructure& structure,
   const Trial& trial, const Test& test)
{
   structure.partition = true;
   structure.cell_piece_count = Partition::num_cell_parts;
   structure.interface_piece_count = CrossAssemblyInterfaceCount<Partition>();
   structure.piece_direct_eligible.assign(
      structure.cell_piece_count + structure.interface_piece_count, false);
   ConstexprLoop<Partition::num_cell_parts>([&](auto i)
   {
      constexpr size_t P = decltype(i)::value;
      structure.piece_direct_eligible[P] = IsDirectAssemblyPair(
         trial.template GetCellFiniteElementSpace<P>(),
         test.template GetCellFiniteElementSpace<P>());
   });
   structure.empty_direct_eligible = structure.cell_piece_count == 1 &&
      structure.piece_direct_eligible[0];
}

/**
 * @brief Prepare a nonzero partition source from mixed spaces and domains.
 *
 * @param[in] context Context supplying the partition integration domain.
 * @param[in] trial Mixed trial space with one cell space per partition part.
 * @param[in] test Mixed test space with the same part count.
 * @param[in] structure Metadata supplying validated algebraic extents, taken by value.
 * @return A @ref PartitionAssemblySource owning completed coordinates, eligibility
 * metadata, and layouts in cell/boundary/interior order.
 * @tparam KernelPolicy Execution policy used to enumerate restriction indices.
 * @tparam Form Weak-form type identifying the domain and active terms.
 */
template<class KernelPolicy, class Form, class Context, class Trial, class Test>
auto MakePartitionAssemblySource(
   const Context& context,
   const Trial& trial,
   const Test& test,
   AssemblyStructure structure)
{
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   static_assert(is_mixed_finite_element_space_v<Trial> && is_mixed_finite_element_space_v<Test>,
      "Partition assembly requires mixed trial and test spaces.");
   constexpr auto Domain = local_facet_assembly_domain_name_v<Form>;
   const auto& partition = context.template GetDomain<Domain>().domain.partition;
   using Partition = std::remove_cvref_t<decltype(partition)>;
   static_assert(Partition::num_cell_parts == Trial::num_cell_spaces &&
      Trial::num_cell_spaces == Test::num_cell_spaces,
      "Partition assembly field and integration part counts disagree.");
   auto cells = MakePartitionCellRawCOOLayouts<Form>(partition, trial, test,
      std::make_index_sequence<Partition::num_cell_parts>{});
   auto boundaries = [&] {
      if constexpr (has_boundary_facet_contributions_v<Form>)
         return MakePartitionBoundaryRawCOOLayouts(partition, trial, test,
            std::make_index_sequence<Partition::num_boundary_face_parts>{});
      else return std::tuple{};
   }();
   auto interiors = [&] {
      if constexpr (has_interior_facet_contributions_v<Form>)
         return MakePartitionInteriorRawCOOLayouts(partition, trial, test,
            std::make_index_sequence<Partition::num_interior_face_parts>{});
      else return std::tuple{};
   }();
   SetPartitionAssemblyEligibility<Partition>(structure, trial, test);
   AssemblySourceSegment segment;
   std::apply([&](const auto&... layout) { (AdvanceAssemblySegment(segment, layout), ...); }, cells);
   std::apply([&](const auto&... layout) { (AdvanceAssemblySegment(segment, layout), ...); }, boundaries);
   std::apply([&](const auto&... layout) { (AdvanceAssemblySegment(segment, layout), ...); }, interiors);
   structure.source_count = segment.source;
   AssemblyCoordinateBuffers buffers;
   const auto out = PrepareAssemblyCoordinateBuffers<device>(buffers, segment.source, segment.block);
   segment = {};
   ConstexprLoop<std::tuple_size_v<decltype(cells)>>([&](auto i)
   {
      constexpr size_t P = decltype(i)::value;
      const auto& tr = trial.template GetCellFiniteElementSpace<P>();
      const auto& te = test.template GetCellFiniteElementSpace<P>();
      segment.test_part = segment.trial_part = segment.piece = P;
      segment.direct = IsDirectAssemblyPair(tr, te);
      const auto& layout = std::get<P>(cells);
      EnumerateAssemblyCellSource<KernelPolicy, false>(layout,
         std::get<P>(partition.CellParts()).mesh, tr, te, segment, out);
      AdvanceAssemblySegment(segment, layout);
   });
   ConstexprLoop<std::tuple_size_v<decltype(boundaries)>>([&](auto i)
   {
      constexpr size_t P = decltype(i)::value;
      const auto& part = std::get<P>(partition.BoundaryFaceParts());
      constexpr size_t C = std::remove_cvref_t<decltype(part)>::cell_index;
      const auto& tr = trial.template GetCellFiniteElementSpace<C>();
      const auto& te = test.template GetCellFiniteElementSpace<C>();
      segment.test_part = segment.trial_part = segment.piece = C;
      segment.direct = IsDirectAssemblyPair(tr, te);
      const auto& layout = std::get<P>(boundaries);
      EnumerateAssemblyFaceSource<KernelPolicy, false, false>(layout,
         part.face_mesh, tr, te, segment, out);
      AdvanceAssemblySegment(segment, layout);
   });
   GlobalIndex next_interface = Partition::num_cell_parts;
   ConstexprLoop<std::tuple_size_v<decltype(interiors)>>([&](auto i)
   {
      constexpr size_t P = decltype(i)::value;
      const auto& part = std::get<P>(partition.InteriorFaceParts());
      using Part = std::remove_cvref_t<decltype(part)>;
      constexpr size_t M = Part::minus_cell_index, N = Part::plus_cell_index;
      if constexpr (M == N) segment.piece = M;
      else segment.piece = next_interface++;
      const auto& tm = trial.template GetCellFiniteElementSpace<M>();
      const auto& tp = trial.template GetCellFiniteElementSpace<N>();
      const auto& rm = test.template GetCellFiniteElementSpace<M>();
      const auto& rp = test.template GetCellFiniteElementSpace<N>();
      const auto& layouts = std::get<P>(interiors);
      auto block = [&]<bool R, bool C>(const auto& layout, const auto& tr, const auto& te)
      {
         segment.test_part = R ? N : M;
         segment.trial_part = C ? N : M;
         segment.direct = M == N && IsDirectAssemblyPair(tr, te);
         EnumerateAssemblyFaceSource<KernelPolicy, R, C>(layout, part.face_mesh,
            tr, te, segment, out);
         AdvanceAssemblySegment(segment, layout);
      };
      block.template operator()<false, false>(layouts.minus_minus, tm, rm);
      block.template operator()<false, true>(layouts.minus_plus, tp, rm);
      block.template operator()<true, false>(layouts.plus_minus, tm, rp);
      block.template operator()<true, true>(layouts.plus_plus, tp, rp);
   });
   CompleteAssemblyCoordinates<device>(buffers, structure);
   return PartitionAssemblySource<decltype(cells), decltype(boundaries), decltype(interiors)>{
      std::move(structure), std::move(cells), std::move(boundaries), std::move(interiors)};
}

/**
 * @brief Prepare a nonzero source for one trial/test cell-space pair.
 *
 * @param[in] form Weak form identifying the active cell and facet terms.
 * @param[in] context Context supplying the integration mesh.
 * @param[in] trial Trial cell space supplying column restrictions.
 * @param[in] test Test cell space supplying row restrictions.
 * @param[in] structure Metadata supplying validated extents and eligibility, taken by value.
 * @return A @ref LocalAssemblySource owning completed coordinates and the
 * cell-owned block layout.
 * @tparam KernelPolicy Execution policy used to enumerate restriction indices.
 */
template<class KernelPolicy, class Form, class Context, class Trial, class Test>
auto MakeLocalAssemblySource(
   const Form& form,
   const Context& context,
   const Trial& trial,
   const Test& test,
   AssemblyStructure structure)
{
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   const auto& mesh = GetCellIntegrationDomainMesh(form, context);
   constexpr GlobalIndex nt = CountElementRestrictionEntries<Trial>();
   constexpr GlobalIndex nr = CountElementRestrictionEntries<Test>();
   auto layout = MakeRawCOOAssemblyLayout<has_cell_contributions_v<Form>,
      has_boundary_facet_contributions_v<Form>, has_interior_facet_contributions_v<Form>>(
         mesh, CheckedMultiply(nt, nr, "Assembly local block count overflow."));
   structure.source_count = layout.nnz_raw;
   AssemblyCoordinateBuffers buffers;
   const auto out = PrepareAssemblyCoordinateBuffers<device>(buffers,
      layout.nnz_raw, AssemblyLayoutBlockCount(layout));
   AssemblySourceSegment segment;
   segment.direct = IsDirectAssemblyPair(trial, test);
   EnumerateAssemblyCellSource<KernelPolicy, has_interior_facet_contributions_v<Form>>(
      layout, mesh, trial, test, segment, out);
   CompleteAssemblyCoordinates<device>(buffers, structure);
   return LocalAssemblySource{std::move(structure), std::move(layout)};
}

/**
 * @brief Prepare the contribution coordinates and layouts for a weak form.
 *
 * @param[in] form Weak form identifying one named trial field, one test field,
 * and the active cell/facet terms.
 * @param[in] context Context supplying their finite-element spaces and domains.
 * @return An owner of host coordinates, block records, and layouts bindable to
 * a numerical sink through its @c MakeTargets member.
 * @tparam KernelPolicy Host or device policy used to enumerate restriction indices.
 *
 * Inputs are read only; no matrix values are computed, restriction weights
 * applied, or destination format selected.
 *
 * A single cell-space pair returns @ref LocalAssemblySource. For a nonzero form,
 * mixed spaces (one cell space per partition part) return @ref PartitionAssemblySource
 * and must have matching trial, test, and partition cell-part counts. Cell terms,
 * attached boundaries, and same-part interiors belong to their cell piece.
 * Each cross-part interface has one piece identity shared by its four side
 * pairings, with separate test/trial part identities for each pairing.
 *
 * A zero form returns @ref LocalAssemblySource with empty layouts/coordinates but
 * full dimensions and eligibility metadata, including partition metadata.
 *
 * @ref gendil::PrepareAssembly validates the form/context contract before this call.
 * Restriction access is checked for @p KernelPolicy; connectivity must support host
 * layout construction and selected-space enumeration. Device enumeration completes
 * before return. Reusing bound targets requires unchanged topology, restriction
 * indices, and source ordering; source/output storage must outlive execution.
 */
template<class KernelPolicy, class Form, class Context>
auto MakeAssemblySource(const Form& form, const Context& context)
{
   constexpr auto TrialName = weak_form_traits::only_trial_field_name_v<Form>;
   constexpr auto TestName = weak_form_traits::only_test_field_name_v<Form>;
   const auto& trial = context.template GetFiniteElementField<TrialName>().space;
   const auto& test = context.template GetFiniteElementField<TestName>().space;
   using Trial = std::remove_cvref_t<decltype(trial)>;
   using Test = std::remove_cvref_t<decltype(test)>;
   constexpr bool device = is_device_configuration_v<KernelPolicy>;
   ValidateRawCOORestrictionMemoryAccess<device>(trial);
   ValidateRawCOORestrictionMemoryAccess<device>(test);
   AssemblyStructure structure;
   structure.num_rows = GetAlgebraicDofExtent(test);
   structure.num_cols = GetAlgebraicDofExtent(trial);
   if constexpr (!is_mixed_finite_element_space_v<Trial> &&
      !is_mixed_finite_element_space_v<Test>)
   {
      structure.empty_direct_eligible = IsDirectAssemblyPair(trial, test);
      structure.piece_direct_eligible = {structure.empty_direct_eligible};
   }

   if constexpr (is_zero<Form>)
   {
      if constexpr (is_mixed_finite_element_space_v<Trial>)
      {
         constexpr auto Domain = local_facet_assembly_domain_name_v<Form>;
         using Partition = std::remove_cvref_t<decltype(context.template GetDomain<Domain>().domain.partition)>;
         SetPartitionAssemblyEligibility<Partition>(structure, trial, test);
      }
      return LocalAssemblySource{std::move(structure), {}};
   }
   else if constexpr (is_mixed_finite_element_space_v<Trial> || is_mixed_finite_element_space_v<Test>)
   {
      return MakePartitionAssemblySource<KernelPolicy, Form>(
         context,
         trial,
         test,
         std::move(structure));
   }
   else
   {
      return MakeLocalAssemblySource<KernelPolicy>(
         form,
         context,
         trial,
         test,
         std::move(structure));
   }
}

} // namespace gendil::details
