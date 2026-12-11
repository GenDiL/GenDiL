# Generic weak-form execution

The generic operator evaluates a weak-form DSL expression using its named
field bindings, integration geometry, and quadrature rule. This guide covers
the numerical entry points, optional validation, and extension contracts for
custom facet connectivity and contexts. For mathematical expressions,
coefficient inputs, and complete examples, start with the
[weak-form DSL guide](../../WeakForm/README.md).

## Constructing and applying an operator

Given a form, context, and quadrature rule from that guide:

```cpp
auto op = MakeWeakFormResidualOperator<SerialKernelConfiguration>(form, context, rules);
Vector x(op.InputSize()), y(op.OutputSize());
x = 1.0;
op(x, y); // Replace y with the evaluated residual.
```

Use `op(y)` for an input-free form, such as a load. The kernel policy selects
execution; GPU policies require a CUDA or HIP build, device-accessible data,
and device-callable coefficients. Keep referenced meshes, spaces, and
prescribed data alive while using an operator.

| API | Behavior |
| --- | --- |
| `MakeWeakFormResidualOperator<Policy>(form, context, rules)` | Construct a matrix-free residual operator. |
| `MakePullbackGenericOperator<Policy>(form, context, rules)` | Equivalent underlying factory. |
| `op.InputSize()`, `op.OutputSize()` | Required algebraic vector extents. |
| `op(x, y)` | Evaluate a form with active inputs, replacing the entire output. |
| `op(y)` | Evaluate an input-free form such as a load, replacing the entire output. |
| `op.ApplyAdd(x, y)`, `op.ApplyAdd(y)` | Add into an existing output vector. |
| `GenericExplicitOperator<Policy>(form, context, rules, x, y)` | Direct additive evaluation; omit `x` for an input-free form. |
| `AssembleSparseMatrix<Format, Policy>(form, context, rules)` | Assemble a supported linear form into a sparse matrix. |
| `ValidateOperator(op, checks)` | Run explicitly selected host checks on a generic operator. |
| `ValidateOperator(form, context, rules, checks)` | Run the same checks before direct evaluation or assembly. |

`GenericExplicitOperator` adds to the existing output, unlike `op(x, y)`;
initialize that output before direct evaluation. For sparse assembly formats
and their restrictions, see the [assembly guide](../../MatrixAssembly/README.md).

You can sum an existing matrix-free operator with other operators or sparse
matrices using `MakePiecewiseVectorMap(std::tie(op, another_map))`. Every piece
uses the same complete vector dimensions and numbering. For a linear sum, use
`MakePiecewiseMatrix`; it admits this operator only when the weak-form semantics
establish strict linearity in its callable inputs. Affine loads, nonlinear
residuals, and opaque callbacks reading active inputs remain unsupported by that
linear-only wrapper. Frozen coefficient fields may still enter coefficients
nonlinearly because they are fixed during each application. See the
[composition guide](../../../Algebra/SparseMatrixTypes/README.md#combining-assembled-and-matrix-free-pieces)
for ownership and application examples.

## Prescribing Dirichlet values at nodes

Use `UpdateDirichletRhs` to construct the right-hand side for strong Dirichlet
elimination. These overloads are available through
`gendil/FiniteElementMethod/MatrixFreeOperators/dirichletrhs.hpp` or the
matrix-free umbrella header. A coordinate coefficient lets you prescribe
boundary data without first filling a vector of nodal values:

```cpp
// One-dimensional physical coordinates.
auto g = MakeCoefficient<"dirichlet", PhysicalCoordinates>(
    [] GENDIL_HOST_DEVICE (const std::array<Real, 1>& x) { return x[0] * x[0]; });

// essential contains constrained algebraic DoF indices; b_c is pre-sized.
UpdateDirichletRhs<SerialKernelConfiguration>(
    essential, form, context, rules, b, g, b_c);
```

The coefficient is sampled at constrained **finite-element nodes** in physical
coordinates. Those samples define a discrete lifting: its free DoFs are zero,
and the original operator evaluates it at the operator's quadrature points.
Thus the lifting uses the finite-element interpolant of `g`, which need not
equal the analytic function between nodes. For constrained indices $C$,
the result is $b_{c,i}=g_i$ on $C$ and
$b_{c,i}=b_i-(A\bar g)_i$ elsewhere, where $\bar g$ is that discrete lifting.
The matrix must receive the corresponding row/column elimination separately.

To reuse prescribed values with several operators or right-hand sides, build
them separately:

```cpp
Vector prescribed(essential.NumDofs());
InterpolateEssentialValues<SerialKernelConfiguration>(
    essential, trial_space, g, prescribed);
UpdateDirichletRhs<SerialKernelConfiguration>(
    essential, form, context, rules, b, prescribed, b_c);
```

`InterpolateEssentialValues` overwrites its pre-sized output, setting free DoFs
to zero. It never calls `g` at free nodes. Shared H1 nodes use a deterministic
representative; their other essential proposals must agree, which debug builds
check with a scale-aware floating-point tolerance. Repeated calls rebuild
ownership metadata and can use updated geometry or coefficient data.

Use `MakeVectorCoefficient<"dirichlet", PhysicalCoordinates>` for a vector space;
the return value must have the space's component count. Scalar and componentwise
vector tensor-product nodal spaces, including compatible mixed parts, are
supported. Restrictions must map each local node to one global DoF with unit
weight. Signed, weighted, multi-entry, and nonnodal restrictions are rejected.
Free gaps in algebraic numbering remain zero; each constrained index must have
a nodal representative, and aliases between vector components are rejected.

Coefficients may request any combination of `PhysicalCoordinates`,
`ReferenceCoordinates`, `ElementIndex`, `Jacobian`, `JacobianDeterminant`, and
`JacobianInverse`, in the declared argument order. Repeated tags are allowed.
An empty input list supports constants or captured parameters without requiring
an unused coordinate argument:

```cpp
const Real time = 0.5;
auto g = MakeCoefficient<"dirichlet">(
    [time] GENDIL_HOST_DEVICE () { return 2 * time + 1; });
InterpolateEssentialValues<SerialKernelConfiguration>(
    essential, trial_space, g, prescribed);
```

Reference coordinates and Jacobians belong to the cell containing the node.
`ElementIndex` is local to each homogeneous mesh part, so different mixed parts
may both contain element zero. Determinant and inverse inputs require a
supported Jacobian representation. Geometry and derived quantities are evaluated
only when requested. All cell representations of a shared essential DoF must
still prescribe compatible values, even when their input coordinates or
Jacobians differ.

Field inputs, facet-dependent inputs such as `InverseNormalCellSize`, and
`QuadraturePointIndex` are rejected. This interpolation call has neither bound
field values nor a selected facet; its nodes do not index the operator's
quadrature rule.

The coefficient-taking RHS overload requires exactly one callable input field
and obtains its space from the context. For multiple named inputs, supply the
prescribed DoF vector explicitly. Both overloads require a strictly linear,
square form matching the essential extent; use `lhs(residual)` when extracting
the linear part of an affine form. Pre-size `b_c` to the same extent as `b` and
keep its storage disjoint from the input vectors. The RHS operation preserves
its inputs and fully replaces `b_c`.

The kernel policy selects CPU or GPU execution. Geometry, restriction data,
output storage, and captured coefficient data must be accessible in that
execution space, and GPU functions must be device-callable. Ownership planning
may transfer integer metadata to the host; coefficient and geometry evaluation
stay in the selected execution space. The helper completes device work before
returning. It does not discover boundary DoFs or construct weak boundary loads.

## Strong Dirichlet operator and residual actions

For a linear system, wrap the original matrix-free operator and construct the
RHS separately. The wrapper accepts a strictly linear form, including a frozen
linearization whose dependence on its input is known to be linear:

```cpp
auto A = MakeWeakFormResidualOperator<KernelPolicy>(a, context, rules);
auto constrained = MakeDirichletOperator<KernelPolicy>(essential, A);
UpdateDirichletRhs<KernelPolicy>(essential, A, b, prescribed, b_c);
Apply(constrained, x, y); // y = P A P x + Q x
```

Here `P` selects free DoFs and `Q` selects essential DoFs. Essential equations
have unit diagonals. The same wrapper accepts known-linear matrix types,
including BSR and SGBSR. It applies an eliminated action without changing the
original operator or stored matrices.

For an affine or nonlinear **residual**, substitute prescribed values before
evaluating the free equations:

```cpp
InterpolateEssentialValues<KernelPolicy>(essential, space, g, prescribed);
auto R = MakeWeakFormResidualOperator<KernelPolicy>(residual, context, rules);
auto constrained_residual = MakeDirichletResidualOperator<KernelPolicy>(
   essential, R, prescribed);
Apply(constrained_residual, x, residual_values);
```

The result is `P R(P x + Q prescribed) + Q (x - prescribed)`. Thus free
equations see the prescribed boundary state even when the current iterate's
essential entries differ from it. Each essential equation is `x[i]-prescribed[i]`.
The original residual must include its loads with their residual signs; do not
also perform RHS lifting. For `R(x)=A*x-b`, this agrees with `A_c*x-b_c` from the
linear-system interface. With fixed prescribed data, its derivative is
`P R'(P x + Q prescribed) P + Q`; derivative construction is separate.

The residual wrapper accepts `GenericOperator` instances with callable inputs,
including linear, affine, and nonlinear forms. It takes a prescribed **vector**;
use the nodal helper above to evaluate a coefficient. Prescribed free entries
are ignored, and borrowed prescribed values may be updated between calls.

Both wrappers require a square operator with the essential set's full extent
and common trial/test numbering. Lvalue operators and prescribed vectors are
borrowed; rvalues are owned. The essential owner is always borrowed. Keep all
borrowed objects alive and unmoved. Output storage must not overlap input or
prescribed storage. Replacement and `ApplyAdd` are supported. Each instance
reuses two work vectors, cannot be applied concurrently, and completes device
work before returning. Empty sets leave the original action unchanged; fully
constrained sets skip it. Constraints act on the complete operator, so shared
nodes and repeated facet contributions do not duplicate the constraint equations.

Include [`dirichletoperator.hpp`](../../../Algebra/Constraints/dirichletoperator.hpp)
for the linear wrapper and
[`dirichletresidualoperator.hpp`](../dirichletresidualoperator.hpp) for the residual
wrapper, or use the corresponding umbrella headers.

## Optional quadrature validation

Local interior-facet execution requires corresponding tangential quadrature
rules to agree after the face's coordinate permutation or reflection. For
example, rotating an x-face onto a y-face requires matching rules on the
exchanged axes. Equal Gauss or Gauss-Lobatto rules satisfy this condition;
anisotropic rules remain valid when the actual orientations preserve them.
This compatibility is a precondition of local traversal. Use compatible rules
or global traversal when the condition does not hold.

To check local facet quadrature compatibility before using an operator, enable
the check in a policy defined at namespace scope:

```cpp
struct Checks : OperatorChecks
{
   static constexpr bool local_facet_quadrature = true;
};

auto op = MakeWeakFormResidualOperator<SerialKernelConfiguration>(form, context, rules);
Checks checks;
ValidateOperator(op, checks);
op(x, y);

// Alternatively, validate before direct evaluation or sparse assembly:
ValidateOperator(form, context, rules, checks);
```

`OperatorChecks` disables all optional checks by default. The concrete policy
type selects checks at compile time; disabled checks are not instantiated, and
the `checks` object need not be `constexpr`. Both validation overloads return
`void`. A failed check prints a diagnostic and aborts, including in Release
builds. The operator overload supports both factories listed above.

Construction, evaluation, and assembly do not automatically run these checks.
Validation is a separate host operation, including for GPU operators, and does
not launch a device kernel. It needs host-readable connectivity if inspection
is required. Rules and coordinate-orientation types that prove compatibility
avoid a mesh scan; otherwise validation examines actual local connectivity.
Global-facet and cell-only forms need no local quadrature check.

Validation stores no state in the operator. Repeat it after changing topology,
connectivity, or quadrature; changing only coefficient or field values does not
require revalidation. Mandatory DSL/context compatibility and vector-size
checks remain part of the numerical API.

## Implementing facet execution

These contracts are for extending connectivity, point factories, or kernels.
Weak-form authors use `Normal{}`, `minus`, `plus`, `jump`, and `average`;
the evaluator presents their shared mathematical convention through the
storage and accessors below.

### Stored sides and expression traces

Local face information exposes stored endpoints through `CurrentSide()` and
`NeighborSide()`. These identities remain fixed during local execution.
`GetNormalOrientation()` supplies the sign $s$ in
$n_F = s\,n_{\mathrm{current}}$, where $n_{\mathrm{current}}$ is the current
cell's outward unit normal and $n_F$ is the shared normal used by the form.
Thus `+1` means the normals agree and `-1` means they oppose; the sign does
not rename or reorder the stored sides. A local record's `GetReferenceNormal()`
remains the current cell's outward reference normal.

The weak-form evaluator uses this sign to select traces from local storage:

| Normal orientation | `minus(e)` reads | `plus(e)` reads |
| --- | --- | --- |
| `+1` | Current cell | Neighbor cell |
| `-1` | Neighbor cell | Current cell |

Local interpolation, geometry, and output ownership use current/neighbor.
Once a local face has a compile-time normal orientation, its `MinusSide()`
and `PlusSide()` accessors select the canonical endpoints in the table above.
Their `minus_side_type` and `plus_side_type` aliases follow that selection.
Runtime-oriented local records provide only current/neighbor accessors until
dispatch. Global face records already store canonical minus/plus endpoints
and retain their `MinusSide()`/`PlusSide()` interface.
The canonical local ordering describes interior facets; physical boundary
evaluation uses `CurrentSide()` and its outward `GetReferenceNormal()`.

Canonical endpoint selection does not transform reference coordinates or
Jacobian representations. `LocalFacetContext` applies the trace convention
to point data: it selects the two traces and normalizes coefficient Jacobian
inputs when needed. The local point factory applies the normal orientation
when constructing point data. Physical-gradient mapping continues to use each
stored side's unmodified inverse Jacobian.

This distinction between stored sides and expression traces preserves the
same form under local and global traversal. Local output always belongs to
the current cell. The default sign is static `+1`, appropriate for global
faces; custom local factories must supply the opposite sign where needed.
This sign is separate from `GetOrientation()`, which maps reference
coordinates and tensor indices. Built-in Cartesian faces encode normal
signs at compile time; unstructured faces can store them.

### Custom face information

Local execution passes a face with a compile-time normal orientation to its
interpolation and geometry helpers. Runtime signs are dispatched before those
helpers run; the stored connectivity is unchanged. Custom runtime face-info
types provide `CurrentSide()` / `NeighborSide()` and matching
`current_side_type` / `neighbor_side_type` aliases. They must also provide
`WithStaticNormalOrientation<Sign>(face)` in their own namespace.
It must preserve their endpoints and metadata and return a face
whose `GetNormalOrientation()` exposes the requested static sign. Already-static
custom faces pass through without rebinding.

### Point data and facet accessors

Custom local kernels obtain a `LocalFacetContext` from
`MakeLocalInteriorFacetContext(...)`, including when the form needs no neighbor
geometry. Local point data keeps current/neighbor geometry; access its
canonical traces with `GetMinusSide(facet, point)` and `GetPlusSide(facet, point)`.
For built-in contexts, side access requires an interior pair: physical boundaries
and already selected points cannot be selected again. Zero-argument connectivity
and storage accessors such as `MinusSide()` and `PlusSide()` keep their existing
roles. Selecting a trace leaves the stored normal unchanged.
Read their shared unit normal with `GetFacetNormal(facet, point)`. Built-in
point data stores the ready-to-use `physical_normal`: the local interior factory
applies the compile-time sign once, global interior data stores the canonical
normal, and boundary data stores the adjacent cell's outward normal. The accessor
returns this stored value, so repeated reads, untraced `n`, and both interior
traces use the same normal. Custom factories and direct point-data construction
must supply a canonical-minus outward unit normal on interior facets and an
outward unit normal on physical boundaries.
Point data without `physical_normal` requires a custom free `GetFacetNormal`
overload returning a unit normal with this same orientation convention. The
accessor does not compute a normal from `inv_J_mesh` and a reference normal.
`ComputePhysicalNormal` remains available for explicit geometry calculations;
its result is unnormalized.

Built-in point data and selected traces own their values and retain no reference
to the facet; selecting from a temporary facet is safe. The stored normal does
not need the originating facet to interpret its orientation. Keep the
corresponding local facet context for trace selection and coefficient-Jacobian
normalization. The facet argument remains part of `GetFacetNormal` for custom
overloads.

`Normal{}`, `minus`, `plus`, and `upwind` call the normal and side accessors
without qualification, allowing custom contexts to provide overloads in their
own namespace. The overloads must preserve canonical trace ordering and the
shared interior or outward boundary unit-normal convention.
Custom side accessors retain their own reference or value return semantics.
Built-in overloads retain global and boundary evaluation's existing contexts;
no additional context wrapper is required for normal access.

### Coefficient Jacobian inputs

`JacobianInverse` coefficient inputs call
`GetCoefficientJacobianInverse(context, point)` without qualification, so custom
contexts can provide their own overloads. On local facets this expresses the
selected inverse Jacobian in the canonical-minus reference frame, obtaining
the reference-coordinate orientation only when needed. Physical gradients keep
using the raw matrix. Built-in cell, global-facet, and boundary inputs read
`point.inv_J_mesh` directly.

Custom implementations of `GetMinusSide`, `GetPlusSide`, and
`GetCoefficientJacobianInverse` use free overloads in the context or point type's
namespace. Mark overloads used in GPU kernels `GENDIL_HOST_DEVICE`.

`GetCoefficientJacobianInverse` preserves a const reference when it can use a
named built-in point's matrix directly. Transformed results and results from
temporary built-in points own their storage. A returned reference remains valid
only while its point data remains alive.
Custom endpoint or orientation getters may return values: their temporaries
remain alive through normalization, without cached orientation storage or a
borrowed reference in the selected point. Neighbor cell geometry is
acquired only when the form requires it.

## Source map

- [Operator construction and invocation](genericoperator.hpp).
- [Weak-form Dirichlet RHS lifting](../dirichletrhs.hpp).
- [Prescribed nodal-value interpolation](../essentialvalues.hpp).
- [Facet contexts and canonical local trace access](Context/facetcontext.hpp).
- [Global trace access](Context/facetsides.hpp),
  [stored normals](Context/facetnormal.hpp), and
  [coefficient Jacobian access](Context/coefficientjacobian.hpp).
- [Point-data construction](Context/quadraturepointcontext.hpp).
- [Local facet execution](LocalFacetOperator/localinteriorfacet.hpp) and
  [global facet execution](GlobalFacetOperator).
- [Face information and orientation dispatch](../../../Meshes/Connectivities/faceconnectivity.hpp).
- [Opt-in operator validation](../../OperatorValidation/operatorvalidation.hpp).
