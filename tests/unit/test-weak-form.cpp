// Copyright GenDiL Project Developers. See COPYRIGHT file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#include <gendil/gendil.hpp>

#include <cmath>

using namespace std;
using namespace gendil;

namespace {

struct CountOnlyMesh
{
   using cell_type = SegmentCell;

   GlobalIndex num_cells;
   Real h;

   GlobalIndex GetNumberOfCells() const { return num_cells; }

   cell_type GetCell(GlobalIndex i) const
   {
      return cell_type(Point<1>{h * i}, h);
   }
};

struct TraitFaceSide
{
   using geometry = mesh::mesh_geometry_t<CountOnlyMesh>;
};

struct TraitFaceInfo
{
   using minus_side_type = TraitFaceSide;
   using plus_side_type = TraitFaceSide;
};

struct TraitFaceMesh
{
   TraitFaceInfo GetGlobalFaceInfo(GlobalIndex) const { return {}; }
};

struct IndexedIdentityMesh
{
   using cell_type = SegmentCell;
   struct Connectivity { GlobalIndex size; };
   Real h;
   Real mesh_origin;
   Connectivity connectivity;

   GlobalIndex GetNumberOfCells() const { return connectivity.size; }
   cell_type GetCell(GlobalIndex index) const
   {
      return cell_type(Point<1>{mesh_origin + h * index}, h);
   }
};

struct ProductIdentityMesh
{
   using cell_type = SegmentCell;
   std::tuple<IndexedIdentityMesh, IndexedIdentityMesh> sub_meshes;
   const auto& GetSubMeshes() const { return sub_meshes; }
   GlobalIndex GetNumberOfCells() const
   {
      return std::get<0>(sub_meshes).GetNumberOfCells() *
             std::get<1>(sub_meshes).GetNumberOfCells();
   }
   cell_type GetCell(GlobalIndex index) const
   {
      return std::get<0>(sub_meshes).GetCell(index);
   }
};

bool TestIndexedIntegrationDomainIdentity()
{
   static_assert(MeshIdentityTraits<IndexedIdentityMesh>::available);
   static_assert(!MeshIdentityTraits<CountOnlyMesh>::available);
   static_assert(MeshIdentityTraits<ProductIdentityMesh>::available);
   using IndexedCompatibility =
      IsCompatibleMeshDomain<IndexedIdentityMesh, IndexedIdentityMesh>;
   using ProductCompatibility =
      IsCompatibleMeshDomain<ProductIdentityMesh, ProductIdentityMesh>;
   static_assert(IndexedCompatibility::value);
   static_assert(IndexedCompatibility::has_indexed_identity);
   static_assert(!IsCompatibleMeshDomain<
      IndexedIdentityMesh, CountOnlyMesh>::value);

   const IndexedIdentityMesh mesh{0.25, 1.5, {4}};
   const IndexedIdentityMesh same_mesh{0.25, 1.5, {4}};
   const IndexedIdentityMesh different_geometry{0.5, 1.5, {4}};
   const ProductIdentityMesh product{{mesh, {0.5, -0.5, {3}}}};
   const ProductIdentityMesh same_product{{same_mesh, {0.5, -0.5, {3}}}};
   const ProductIdentityMesh different_product{{same_mesh, {0.5, 0.0, {3}}}};
   const auto partition = MakePartition(MakeCellPart(mesh));
   const auto same_partition = MakePartition(MakeCellPart(same_mesh));
   const auto different_partition =
      MakePartition(MakeCellPart(different_geometry));
   const auto count_only_partition =
      MakePartition(MakeCellPart(CountOnlyMesh{4, 0.25}));
   using Partition = std::remove_cvref_t<decltype(partition)>;
   using CountOnlyPartition = std::remove_cvref_t<decltype(count_only_partition)>;
   using PartitionCompatibility =
      IsCompatiblePartitionTopology<Partition, Partition>;
   static_assert(PartitionCompatibility::value);
   static_assert(PartitionCompatibility::has_indexed_identity);
   static_assert(!IsCompatiblePartitionTopology<
      Partition, CountOnlyPartition>::value);

   const bool checks[]{
      IndexedCompatibility::Check(mesh, same_mesh),
      !IndexedCompatibility::Check(mesh, different_geometry),
      ProductCompatibility::Check(product, same_product),
      !ProductCompatibility::Check(product, different_product),
      PartitionCompatibility::Check(partition, same_partition),
      !PartitionCompatibility::Check(partition, different_partition)};
   for (const bool passed : checks)
   {
      if (!passed)
      {
         std::cerr << "Indexed integration-domain identity mismatch\n";
         return false;
      }
   }
   return true;
}

} // namespace

int main()
{
   if (!TestIndexedIntegrationDomainIdentity())
   {
      return 1;
   }
   using MeshCellSelection =
      SelectedCellExecutionDomain<"mesh", 0, CountOnlyMesh, false>;
   using PartitionCellSelection =
      SelectedCellExecutionDomain<"partition", 0, CountOnlyMesh, true>;
   using BoundarySelection =
      SelectedBoundaryFaceExecutionDomain<
         "partition",
         0,
         BoundaryFacePart<0, TraitFaceMesh>,
         CountOnlyMesh>;
   using InteriorSelection =
      SelectedInteriorFaceExecutionDomain<
         "partition",
         0,
         InteriorFacePart<0, 0, TraitFaceMesh>,
         CountOnlyMesh,
         CountOnlyMesh>;

   static_assert(
      !is_partitioned_selected_execution_domain_v<MeshCellSelection>);
   static_assert(
      is_partitioned_selected_execution_domain_v<PartitionCellSelection>);
   static_assert(
      is_partitioned_selected_execution_domain_v<BoundarySelection>);
   static_assert(
      is_partitioned_selected_execution_domain_v<InteriorSelection>);
   static_assert(
      !is_partitioned_selected_execution_domain_v<
         const MeshCellSelection&>);
   static_assert(
      is_partitioned_selected_execution_domain_v<
         const PartitionCellSelection&>);

   // Creating trial and test spaces
   using T = TrialSpace< "trial" >;
   static_assert(T::name.view() == "trial");
   TrialSpace<"temp"> u;
   TestSpace<"temp"> v;
   // Simple coefficient and expression tests
   auto c = MakeCoefficient<
      "diffusivity",
      PhysicalCoordinates,
      ReferenceCoordinates,
      Jacobian,
      VectorFieldValue<"displacement">>(
      []( const auto& x_phys,
          const auto& x_ref,
          const auto& J,
          const auto& u ) {
         return 1.0 + x_phys[0]*x_phys[0] + x_ref[0] + J[0][0] + u[0];
      }
   );
   auto product = u * v;
   std::cout << product << std::endl;
   std::cout << c << std::endl;
   // auto gradient = c * grad(product);
   auto gradient = c * grad(v);
   std::cout << gradient << std::endl;
   // auto fields_names = GetFieldsNames(gradient);
   // std::cout << fields_names << std::endl;
   // Creating weak forms
   Cells<"mesh1"> domain;
   auto vol_form = integrate(domain, gradient);
   std::cout << vol_form << std::endl;
   using VolumeSignature = integrand_signature_t<decltype(vol_form)>;
   static_assert(is_empty_type_list_v<typename VolumeSignature::active_inputs>);
   static_assert(contains_named_field_requirement_v<typename VolumeSignature::bound_inputs, "displacement">);
   InteriorFacets<"mesh1"> facet_domain;
   auto jump_term = jump(u) * average(dot(grad(v), Normal{}));
   auto surf_form = integrate(facet_domain, jump_term);
   std::cout << surf_form << std::endl;
   auto total_form = vol_form + surf_form;
   std::cout << total_form << std::endl;
   // Testing static map
   constexpr auto m = std::tuple{
      Entry<StringKey<"width">, int>{1920},
      Entry<StringKey<"title">, std::string_view>{"demo"}
   };

   static_assert(Get<"width">(m) == 1920);
   constexpr auto keys = std::tuple{
      StaticString{"width"},
      StaticString{"height"},
      StaticString{"depth"}
   };
   std::cout << keys << "\n";
   // Testing weak form context
   const Integer n = 10;
   const Real h = 1.0/n;
   Cartesian1DMesh mesh(h,n);
   Cartesian1DMesh same_mesh(h,n);
   Cartesian1DMesh different_geometry(2.0 * h,n);
   Cartesian1DMesh different_count(h,n + 1);

   static_assert(
      IsCompatibleMeshDomain<
         Cartesian1DMesh,
         Cartesian1DMesh>::value);
   static_assert(MeshIdentityTraits<Cartesian1DMesh>::available);
   static_assert(
      !IsCompatibleMeshDomain<
         Cartesian1DMesh,
         Cartesian2DMesh>::value);
   assert((
      IsCompatibleMeshDomain<
         Cartesian1DMesh,
         Cartesian1DMesh>::Check(mesh, same_mesh)));
   assert((
      !IsCompatibleMeshDomain<
         Cartesian1DMesh,
         Cartesian1DMesh>::Check(mesh, different_geometry)));
   assert((
      !IsCompatibleMeshDomain<
         Cartesian1DMesh,
         Cartesian1DMesh>::Check(mesh, different_count)));
   assert((
      !IsCompatibleMeshDomain<
         CountOnlyMesh,
         CountOnlyMesh>::Check(
            CountOnlyMesh{n, h},
            CountOnlyMesh{n, 2.0 * h})));

   static_assert(!MeshIdentityTraits<CountOnlyMesh>::available);
   static_assert(
      MeshIdentityTraits<Cartesian2DMesh>::available &&
      MeshIdentityTraits<Cartesian3DMesh>::available &&
      MeshIdentityTraits<PeriodicCartesian1DMesh>::available &&
      MeshIdentityTraits<PeriodicCartesian2DMesh>::available &&
      MeshIdentityTraits<PeriodicCartesian3DMesh>::available);

   Cartesian1DMesh mesh_y(h, 3);
   Cartesian1DMesh same_mesh_y(h, 3);
   Cartesian1DMesh different_mesh_y(2.0 * h, 3);
   auto product_mesh = MakeCartesianProductMesh(mesh, mesh_y);
   using ProductMesh = std::remove_cvref_t<decltype(product_mesh)>;
   static_assert(MeshIdentityTraits<ProductMesh>::available);
   if (!IsCompatibleMeshDomain<ProductMesh, ProductMesh>::Check(
          product_mesh,
          MakeCartesianProductMesh(same_mesh, same_mesh_y)))
   {
      return 1;
   }
   if (IsCompatibleMeshDomain<ProductMesh, ProductMesh>::Check(
          product_mesh,
          MakeCartesianProductMesh(same_mesh, different_mesh_y)))
   {
      return 1;
   }

   using UnstructuredMesh = LineMesh<1>;
   static_assert(MeshIdentityTraits<UnstructuredMesh>::available);
   StridedView<1, const Real> empty_nodes{
      PointerContainer<const Real>{nullptr},
      StridedLayout<1>{GlobalIndex{1}}};
   HostDeviceStridedView<2, const int> empty_restriction{
      HostDevicePointer<const int>{},
      StridedLayout<2>{GlobalIndex{1}, GlobalIndex{1}}};
   UnstructuredConformingConnectivity<HyperCube<1>> connectivity(1);
   UnstructuredMesh unstructured_mesh{
      empty_nodes,
      empty_restriction,
      connectivity,
      1};
   if (!IsCompatibleMeshDomain<
          UnstructuredMesh,
          UnstructuredMesh>::Check(
             unstructured_mesh,
             UnstructuredMesh{unstructured_mesh}))
   {
      return 1;
   }
   if (IsCompatibleMeshDomain<
          UnstructuredMesh,
          UnstructuredMesh>::Check(
             unstructured_mesh,
             UnstructuredMesh{
                empty_nodes,
                empty_restriction,
                UnstructuredConformingConnectivity<HyperCube<1>>{1},
                1}))
   {
      return 1;
   }

   static_assert(MeshIdentityTraits<LineCellMesh<1>>::available);
   static_assert(MeshIdentityTraits<QuadCellMesh<1>>::available);
   static_assert(MeshIdentityTraits<HexCellMesh<1>>::available);

   auto mesh_domain_entry = MakeIntegrationDomain<"mesh_type">(mesh);
   using MeshDomain =
      typename decltype(mesh_domain_entry)::value_type;
   static_assert(is_mesh_integration_domain_v<MeshDomain>);
   auto cell_only_partition =
      MakePartition(MakeCellPart(mesh));
   auto partition_domain_entry =
      MakeIntegrationDomain<"partition_type">(cell_only_partition);
   using PartitionDomain =
      typename decltype(partition_domain_entry)::value_type;
   static_assert(is_partition_integration_domain_v<PartitionDomain>);

   constexpr Integer order = 2;
   FiniteElementOrders<order> orders;
   auto fe = MakeLegendreFiniteElement( orders );
   auto fe_space = MakeFiniteElementSpace( mesh, fe );
   Vector u_h(fe_space.GetNumberOfFiniteElementDofs());
   u_h = 1.0;
   FillRandom( u_h );
   Vector v_h(fe_space.GetNumberOfFiniteElementDofs());
   v_h = 0.0;
   auto weak_form_context = MakeWeakFormContext(
      MakeFiniteElementField<"displacement">(fe_space, u_h),
      MakeIntegrationDomain<"mesh1">(mesh)
   );

   auto& u_f = weak_form_context.GetFiniteElementField<"displacement">();
   auto& domain_f = weak_form_context.GetDomain<"mesh1">();
   std::cout << "u_f size: " << u_f.dofs.Size()
             << ", domain size: "
             << GetCellIntegrationDomainMesh(domain_f).GetNumberOfCells()
             << "\n";

   ////////////////
   // Mass Operator
   // Testing operator application
   
   TrialSpace<"displacement"> u_mass;
   TestSpace<"displacement"> v_mass;
   // InteriorFacets<"mesh1"> domain_interior_facets;
   auto rho = MakeCoefficient<"density", PhysicalCoordinates>(
      [] GENDIL_HOST_DEVICE ( const std::array<Real, 1>& x_phys ) {
         return 1.0 + x_phys[0]*x_phys[0];
      }
   );

   auto mass_weak_form = integrate( domain, rho * u_mass * v_mass );
   // auto mass_weak_form = integrate( domain, dot( grad(u_mass), grad(v_mass) ) ) + integrate( domain_interior_facets, jump(u_mass) * v_mass );//Add( integrate( domain, u_mass * v_mass ) , integrate( domain, u_mass * v_mass ));//integrate( domain, dot( grad(u_mass), grad(v_mass) ) );
   
   std::cout << "\nMass weak form: " << mass_weak_form << "\n";
   
   auto mass_wf_context = MakeWeakFormContext(
      MakeTrialField<"displacement">(fe_space),
      MakeIntegrationDomain<"mesh1">(mesh),
      MakeIntegrationDomain<"unused_partition">(cell_only_partition)
   );
   [[maybe_unused]] const auto& mass_domain_mesh =
      GetCellIntegrationDomainMesh(mass_weak_form, mass_wf_context);
   assert((
      IsCompatibleMeshDomain<
         Cartesian1DMesh,
         Cartesian1DMesh>::Check(mesh, mass_domain_mesh)));

   constexpr Integer num_quad_1d = order + 2;
   IntegrationRuleNumPoints<num_quad_1d> nq;
   auto integration_rule = MakeIntegrationRule(nq);
   
   using KernelPolicy = SerialKernelConfiguration;
   
   auto mass_op = MakeWeakFormResidualOperator<KernelPolicy>( mass_weak_form, mass_wf_context, integration_rule );
   
   mass_op(u_h, v_h);

   // Testing assembly
   auto mass_bsr_matrix = AssembleSparseMatrix<MatrixAssemblyType::BSR, KernelPolicy>(
      mass_weak_form,
      mass_wf_context,
      integration_rule
   );
   // Comparing matrix-free application to assembled application
   Vector v_h_matrix(fe_space.GetNumberOfFiniteElementDofs());
   v_h_matrix = 0.0;

   mass_bsr_matrix(u_h, v_h_matrix);

   std::cout << "v_h after matrix-free application: " << v_h << "\n";
   std::cout << "v_h after assembled application: " << v_h_matrix << "\n";

   v_h -= v_h_matrix;
   Real error = 0.0;
   Real reference_scale = 0.0;
   for (size_t i = 0; i < v_h.Size(); ++i)   {
      error += std::abs(v_h[i]);
      reference_scale += std::abs(v_h_matrix[i]);
   }
   std::cout << "Error between matrix-free and assembled application: " << error << "\n";
   if (!std::isfinite(error) || !std::isfinite(reference_scale) ||
       error > 1e-12*(1.0 + reference_scale))
   {
      std::cerr << "Matrix-free and assembled mass applications disagree.\n";
      return 1;
   }

   /////////////////////
   // Advection Operator
   TrialSpace<"displacement"> u_adv;
   TestSpace<"displacement"> v_adv;
   Cells<"mesh1"> cells;
   InteriorFacets<"mesh1"> interior_facets;

   constexpr Integer Dim = 1;
   auto beta_fn = [] GENDIL_HOST_DEVICE (const std::array<Real, Dim>& X)
      -> std::array<Real, Dim>
   {
      const Real x = X[0];
      return { x * (1.0 - x) };
   };
   auto beta = MakeVectorCoefficient<"beta", PhysicalCoordinates>(beta_fn);

   auto advection_dg_wf =
      integrate(cells, -u_adv * dot(beta, grad(v_adv)))
      + integrate(interior_facets, upwind(beta, u_adv) * jump(v_adv));
   
      std::cout << "\nAdvection weak form: " << advection_dg_wf << "\n";

   auto advection_wf_context = MakeWeakFormContext(
      MakeTrialField<"displacement">(fe_space),
      MakeIntegrationDomain<"mesh1">(mesh)
   );
   [[maybe_unused]] const auto& advection_domain_mesh =
      GetCellIntegrationDomainMesh(advection_dg_wf, advection_wf_context);
   assert((
      IsCompatibleMeshDomain<
         Cartesian1DMesh,
         Cartesian1DMesh>::Check(mesh, advection_domain_mesh)));
   
   auto advection_op = MakeWeakFormResidualOperator<KernelPolicy>( advection_dg_wf, advection_wf_context, integration_rule );

   advection_op(u_h, v_h);

   auto advection_matrix = AssembleSparseMatrix<MatrixAssemblyType::BSR, KernelPolicy>(
      advection_dg_wf,
      advection_wf_context,
      integration_rule
   );

   advection_matrix(u_h, v_h_matrix);

   std::cout << "v_h after matrix-free advection application: " << v_h << "\n";
   std::cout << "v_h after assembled advection application: " << v_h_matrix << "\n";

   v_h -= v_h_matrix;
   error = 0.0;
   reference_scale = 0.0;
   for (size_t i = 0; i < v_h.Size(); ++i)   {
      error += std::abs(v_h[i]);
      reference_scale += std::abs(v_h_matrix[i]);
   }
   std::cout << "Error between matrix-free and assembled advection application: " << error << "\n";
   if (!std::isfinite(error) || !std::isfinite(reference_scale) ||
       error > 1e-12*(1.0 + reference_scale))
   {
      std::cerr << "Matrix-free and assembled advection applications disagree.\n";
      return 1;
   }

   return 0;
}
