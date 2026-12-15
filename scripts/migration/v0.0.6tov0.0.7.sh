#!/usr/bin/env bash
set -u

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MIGRATION_NAME="GenDiL v0.0.6 to v0.0.7 migration"
MIGRATION_DESCRIPTION="Update public symbols and direct includes, and flag calls that depend on field shapes, facet semantics, or result types."

. "${SCRIPT_DIR}/common.sh"

migration_parse_args "$@"

migration_replace_symbol "GenericAssembly" "AssembleSparseMatrix"
migration_replace_symbol "MakeGenericOperator" "MakeWeakFormResidualOperator"
migration_replace_symbol "BiCGSTAB_no_alloc" "BiCGSTAB"
migration_replace_symbol "vector_access" "GetValue"
migration_replace_symbol "matrix_access" "GetValue"

# Report the original file before renaming the input. The correct trace depends
# on the form that uses the coefficient, which may be in another file.
migration_warn_regex \
   "On interior facets use minus(tau), plus(tau), or average(tau) for a coefficient tau using InverseNormalCellSize" \
   '\bInverseFacetSize\b'
migration_replace_symbol "InverseFacetSize" "InverseNormalCellSize"

# Preserve the operations supplied by the combined headers, including Zero
# from vectoraccess.hpp and the factories from finiteelement.hpp.
migration_replace_literal \
   "gendil/Algebra/vector.hpp" \
   "gendil/Algebra/Vector/vector.hpp"
migration_replace_literal \
   "gendil/Algebra/vectoraccess.hpp" \
   "gendil/Algebra/Vector/operations.hpp"
migration_replace_literal \
   "gendil/Algebra/staticvector.hpp" \
   "gendil/Algebra/staticvectorops.hpp"
migration_replace_literal \
   "gendil/Solvers/gmres.hpp" \
   "gendil/Solvers/GMRES/gmres.hpp"

fem="gendil/FiniteElementMethod"
migration_replace_literal \
   "$fem/finiteelement.hpp" \
   "$fem/FiniteElements/finiteelements.hpp"
for header in weakformtraits fielddependencies testlineartraits; do
   migration_replace_literal \
      "$fem/WeakForm/$header.hpp" \
      "$fem/WeakForm/WeakFormTraits/$header.hpp"
done
migration_replace_literal \
   "$fem/MatrixFreeOperators/GenericOperator/Context/domainiteration.hpp" \
   "$fem/MatrixFreeOperators/GenericOperator/domainiteration.hpp"

# A field's name alone does not tell us whether its values are vectors.
migration_warn_regex \
   "FieldValue and FieldGradient default to scalar fields. For vector fields use VectorFieldValue and VectorFieldGradient" \
   '\bField(?:Value|Gradient)\s*<[^,<>;]*>'

# Recognize common two-argument calls, including upwind(average(beta), u).
upwind_argument='(?:[^(),;]|\([^();]*\))+'
migration_warn_regex \
   "Keep upwind(beta, u) on interior facets. On boundaries supply inflow data with upwind(beta, u, g)" \
   "\bupwind\s*\($upwind_argument,$upwind_argument\)"
migration_warn_regex \
   "Use auto or Vector for the result of MakeLinearForm" \
   '\bMakeLinearForm\b'
migration_warn_regex \
   "Let RawCOOOffdiagBlockOffset deduce its template arguments. The third argument now names the slot map" \
   '\bRawCOOOffdiagBlockOffset\s*<[^,;>]+,[^,;>]+,'

# Vector access and arithmetic depend on how the caller uses the result.
migration_warn_regex \
   "Kernel vector accessors return sized views. Use auto and index the view. Lambdas writing a view captured by value need mutable" \
   '\b(?:Read|ReadWrite|Write)KernelVector\s*<'
migration_warn_regex \
   "Review GenDiL static_vector<V, T>. StaticVector<V, T> checks conversion to T, so check exact type equality separately if needed" \
   '\bstatic_vector\s*<'
migration_warn_regex \
   "Check for promoted element types when multiplying recursive arrays by a scalar of a different type" \
   '\b(?:Serial)?RecursiveArray\s*<'
migration_warn_regex \
   "Check for narrowing when storing averages of integer vectors or matrices with fractional results" \
   '\b(?:average|AverageValues)\s*\('

# Stored local endpoints and mathematical traces can have different orderings.
migration_warn_regex \
   "Custom local faces need CurrentSide(), NeighborSide(), their type aliases, and GetNormalOrientation(). Runtime signs also need WithStaticNormalOrientation<Sign>(face)" \
   '\b(?:GetLocalFaceInfo|ConformingCellFaceView|minus_side_type|plus_side_type|MinusSide|PlusSide)\b'
migration_warn_regex \
   "Custom facet contexts use free GetMinusSide, GetPlusSide, GetFacetNormal, and GetCoefficientJacobianInverse with (context, point)" \
   '\b(?:FacetContext|(?:One|Two)SidedFacetQuadraturePointContext|MakeLocalInteriorFacetContext|local_interior_context_requires_plus_side_jacobian_v)\b|\.plus_cell\b'
migration_warn_regex \
   "Store the inverse normal cell size for each side. Selected points expose inverse_normal_cell_size" \
   '\binverse_facet_size(?:_minus|_plus)?\b'

# These removed headers also changed the interfaces they provided.
migration_warn_regex \
   "Review trial requirements using form_signature_t<Form> in WeakForm/WeakFormTraits/weakformtraits.hpp" \
   'WeakForm/gettrialoperators\.hpp|\b(?:GetTrialOperators|TrialOperatorType|TrialOperator)\b|\brequirements\s*<'
migration_warn_regex \
   "Port custom boundary kernels to BoundaryFacetIntegrandOperator in GenericOperator/BoundaryFacetOperator/boundaryfacet.hpp" \
   '\b(?:(?:global|local)boundaryfacet\.hpp|LocalBoundaryFacet(?:Integrand)?Operator|GenericGlobalBoundary(?:FacetIntegrand|FacetDomain|FaceDomain)Operator)\b'
migration_warn_regex \
   "Include GenericOperator/genericoperator.hpp and review the arguments to ApplyAddTestFunctions for the test channels" \
   'TestSpaceOperators/applytestfunctionsgeneric\.hpp'

migration_finish
