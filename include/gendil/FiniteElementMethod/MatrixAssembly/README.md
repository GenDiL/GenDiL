# Sparse Matrix Assembly

GenDiL assembles weak forms into BSR, SGBSR, RawCOO, COO, CSR, CSC, and
optional HypreCSR storage. The primary entry point is:

```cpp
auto matrix =
   AssembleSparseMatrix<MatrixAssemblyType::BSR, KernelPolicy>(
      weak_form,
      weak_form_context,
      integration_rule);
```

An overload accepting an explicit backend is available for formats that store
an apply backend. `GenericElementBlockDiagonalAssembly` provides the analogous
element-block-diagonal path. RawCOO is the intermediate unsorted triplet
representation; canonical COO, CSR, and CSC finalization sorts and reduces it.

See the [sparse matrix documentation](../../Algebra/SparseMatrixTypes/README.md)
for ownership, views, synchronization, and matrix application.

## Constructing constrained and selected matrices

Output construction policies build a Dirichlet-constrained matrix, its diagonal,
or disjoint diagonal blocks directly in a RawCOO-derived format. Prescribed DoF
indices use the same algebraic numbering as the operator; matrix dimensions
remain unchanged.

```cpp
auto essential = MakeEssentialDofs(num_dofs, boundary_indices);

auto A_c = AssembleSparseMatrix<MatrixAssemblyType::CSR, KernelPolicy>(
   a, context, rules, DirichletElimination{essential});

UpdateDirichletRhs<KernelPolicy>(
   essential, a, context, rules, b, prescribed_values, b_c);
```

Here `a` is the original linear left-hand-side form, and `b_c` is an already
sized output vector. For an affine residual, pass `lhs(residual)`. The RHS helper
also accepts an existing sized linear operator in place of the form, context,
and rules. It uses the original operator's action to subtract constrained-column
couplings from free equations; applying an eliminated or diagonal approximation
would give the wrong correction. Only constrained entries of `prescribed_values`
are consumed. Inputs are preserved, and `b_c` must not overlap the input vectors.

`MakeEssentialDofs` copies a host span of indices, validates them, and treats
duplicates as set membership. Its synchronized owner must remain alive and
unmoved while a borrowing policy is used. Empty and fully constrained sets are
supported. Dirichlet construction keeps free/free entries and replaces every
constrained equation with a single unit diagonal, including missing diagonals.

For Jacobi or block-Jacobi matrix construction:

```cpp
auto diagonal = AssembleSparseMatrix<MatrixAssemblyType::CSR, KernelPolicy>(
   a, context, rules, DiagonalSelection{});

// block_ids is a SyncHostDeviceArray<GlobalIndex>, one label per algebraic DoF.
auto blocks = AssembleSparseMatrix<MatrixAssemblyType::CSR, KernelPolicy>(
   a, context, rules, BlockDiagonalSelection{block_ids});

auto constrained_diagonal =
   AssembleSparseMatrix<MatrixAssemblyType::CSR, KernelPolicy>(
      a, context, rules,
      Compose(DiagonalSelection{}, DirichletElimination{essential}));
```

Block labels describe a disjoint partition and need not be consecutive. The
label storage is borrowed and must remain alive, unmoved, and unchanged during
assembly. These operations construct matrices; diagonal inversion and block
factorization are separate. Dirichlet and block selection require square
matrices with common row/column numbering. Diagonal selection also supports
rectangular matrices.

Policies work with RawCOO, COO, CSR, CSC, and optional HypreCSR. An explicit
backend can precede the policy argument. Existing BSR/SGBSR assembly and
`GenericElementBlockDiagonalAssembly` use separate paths; element-self
contributions are not a general algebraic block partition.

### Custom policies and composition

A custom policy declares its execution stage and a pure coordinate predicate:

```cpp
struct KeepUpperTriangle
{
   static constexpr auto stage = FilterStage::Local;

   GENDIL_HOST_DEVICE bool Keep(GlobalIndex row, GlobalIndex col) const
   {
      return row <= col;
   }
};
```

`Local` evaluates on resolved algebraic coordinates before numerical emission,
after restriction expansion. The structural pass allocates only retained
triplets and maps each original logical slot to its destination. Different
source slots retain separate contributions even when they share a coordinate.
Repeated weak-form contributions still accumulate in their corresponding slots.
The mapping metadata scales with the original logical slots; this selection
does not itself avoid dense finite-element probing.

Internally, local assembly captures a prepared `RawCOOAssemblyEntryMap` directly.
Its `HostDevicePointer<const GlobalIndex>` borrows immutable metadata owned by
the scoped emission plan. Preparation makes only the selected execution-space
pointer ready, and assembly completes device work before releasing that storage.
Partition slices retain their destinations in the complete triplet buffer.

`Global` filters the completed, unsorted RawCOO stream. A global policy may also
provide both `InsertedEntryCount()` and `InsertedEntry(k)`, whose result has
`row`, `col`, and `value` members. Those entries are appended once after that
policy filters the stream, and bypass its own predicate. Dirichlet uses this
pair to insert one unit diagonal per unique constrained DoF. Original duplicate
contributions remain duplicated until canonical finalization; RawCOO output
itself is not reduced.

`InsertedEntryCount()` is called on the host to allocate the output, including
for device execution. Store its count as host-readable metadata in the bound
view; this method must not dereference device-only arrays. `Keep` and
`InsertedEntry(k)` execute in the selected kernel memory space.

`Compose` applies policies left to right and requires all local stages before
all global stages. Nested compositions flatten, and an empty composition keeps
the original output. Local predicates combine with logical AND. Global stages
each filter the current stream and then append their entries; subsequent stages
can therefore filter earlier insertions. In particular, repeating Dirichlet
elimination keeps unit diagonals rather than adding them twice. A custom later
policy can also remove constrained diagonals, so composition order matters.

Execution views must be kernel-copyable and reference accessible storage.
Built-in policies bind synchronized data automatically. Custom descriptors can
provide an ADL-visible `BindOutputPolicy<OnDevice>(policy)` returning such a view;
otherwise the policy is copied unchanged. Binding must preserve the declared
stage. Keep referenced storage stable for the call, and do not make predicates
depend on evaluation order or mutable state.

Global filtering still precedes duplicate reduction. This interface does not
threshold fully summed matrix values. Device filtering uses device scans when
available; the fallback scans only integer selection metadata on the host and
keeps predicate evaluation and triplet fills in the selected execution space.

For local interior facets, compatible tangential quadrature is a precondition.
To check it explicitly before assembly, call
`ValidateOperator(weak_form, weak_form_context, integration_rule, checks)` with
a policy enabling `local_facet_quadrature`. Assembly does not scan connectivity
for this optional check. See [operator validation](../MatrixFreeOperators/GenericOperator/README.md#optional-quadrature-validation)
for the policy and host/GPU usage.

## Default backends

CPU assembly defaults BSR, SGBSR, COO, CSR, and CSC matrices to host backends.
CUDA and HIP assembly defaults COO, CSR, and CSC to the active vendor backend.
HypreCSR uses the Hypre device backend only when both GenDiL and Hypre have
matching device support; otherwise it uses the Hypre host backend. RawCOO is
assembly-only and has no apply backend.

BSR and SGBSR make a more specific choice. `MakeDefaultBSRBackend` inspects the
trial and test spaces named by the weak form and obtains their local DoF
counts from the weak-form context:

- a CPU build selects `HostBSRBackend`;
- a device build selects `VendorDeviceBSRBackend` only for square blocks when
  generic vendor BSR SpMV is available;
- rectangular blocks, or a toolkit without generic BSR SpMV, select
  `NativeDeviceBSRBackend`.

The selected type is fixed when the assembled matrix is returned. Explicit
backend arguments override this default policy; explicit vendor BSR
application remains subject to the capability and square-block requirements
described in the [vendor documentation](../../Algebra/SparseMatrixTypes/VendorSparse/README.md).

## Assembly memory placement

The `KernelPolicy` determines whether assembly runs in host or device memory.
Format-specific entry points acquire an appropriate non-owning assembly target
before calling generic dispatch. BSR and SGBSR use a values-only
`GetKernelValuesReadWriteView` so row offsets and column indices remain const
while coefficients are accumulated. This preserves reusable vendor sparsity
preprocessing.

RawCOO assembly constructs a `RawCOOAssemblyTarget` from synchronized triplet
and layout storage. Device assembly synchronizes before locally owned layout
storage is destroyed. Sorting and canonical finalization explicitly acquire
the host or device views they require rather than guessing a synchronization
direction.

Assembly leaves the side selected by the kernel policy authoritative. A later
host or device consumer synchronizes lazily through the matrix view interface.

## Weak-form contexts and domains

A weak-form context binds named trial, test, and coefficient fields to the
named domains used by a weak form. Pass a mesh for a homogeneous domain, or a
partition for a partitioned global-face domain:

```cpp
auto global_context = MakeWeakFormContext(
   MakeTrialField<"u">(trial_mixed),
   MakeTestField<"v">(test_mixed),
   MakeFiniteElementField<"conductivity">(
      conductivity_mixed,
      conductivity_mixed_dofs),
   MakeIntegrationDomain<"skeleton">(partition));
```

Matrix-free operators support mesh and partition domain kinds. Full RawCOO
assembly supports partition cell, boundary-face, same-part interior-face, and
cross-part interior-face terms. COO, CSR, CSC, and process-local HypreCSR obtain
the same support through RawCOO finalization. Homogeneous assembly contexts
bind `MakeIntegrationDomain<Name>(mesh)`.

SGBSR cell assembly accepts independently supported trial gather and test
scatter mappings, including rectangular pairs. The same independently valid
mappings are accepted for boundary and interior facet terms; potentially
sharing restrictions use zeroing plus atomic accumulation during scatter. The
default `RestrictionGatherToBsr<Space>` and
`RestrictionScatterFromBsr<Space>` mappings require the restriction
to provide `ValidateRestrictionMemoryAccess<OnDevice>(restriction,
num_elements)` through normal lookup or ADL. This operation validates any
borrowed mapping storage for the memory space selected by the matvec backend;
contiguous restrictions implement it as a no-op, while vector and tensor
products recurse into their children. Weighted mappings, including custom
runtime-cardinality restrictions, gather through the restriction and scatter
through its adjoint while retaining the same unweighted element-block matrix.
Replacement through a
complete, conflict-free, statically one-entry mapping writes every output
coordinate directly and therefore needs no preliminary zeroing pass. Gapped or
shared mappings initialize the complete algebraic destination once before
accumulation, including coordinates not covered by the restriction.

RawCOO and its derived COO/CSR/CSC formats support conforming mesh-local and
partition global-facet terms for completed restrictions whose native rows all
have exact compile-time entry counts. RawCOO incorporates the adjoint test and
trial restriction weights exactly once while emitting contributions to
`E_test^* A_local E_trial`; it does not require a separately materialized local
matrix. Uniform cardinalities use closed-form placement, while genuinely
nonuniform rows use compile-time prefix metadata. Partition assembly emits one
monolithic matrix in the independent trial/test algebraic extents and preserves
explicit placement, automatic L2 direct sums, and shared aliases as duplicate
raw coordinates. Each interior-face part owns exact `--`, `-+`, `+-`, and `++`
segments; canonical finalization reduces duplicates within and across parts.
These segments reserve dense element-pair blocks; RawCOO does not infer
basis-dependent trace sparsity from nodal zeros. Dynamic-cardinality RawCOO
planning remains unsupported.

`FixedStencilRestriction<Shape, Stencil>` supplies one such statically
plannable weighted map. Its stencil definition provides exact native-row
cardinalities and compile-time weights, while the completed restriction
borrows only the runtime algebraic indices. Every stencil definition produces
a distinct restriction type, so p-adaptive spaces compose homogeneous groups
such as Q2--Q3 and Q3--Q4 constraints without runtime stencil dispatch.
Matrix-free and SGBSR
kernels therefore load no weight table, and RawCOO uses the same exact row
metadata for its uniform or nonuniform placement path. GenDiL does not provide
a completed dynamic-stencil restriction; custom runtime-cardinality
restrictions remain possible through the generic visitation protocol. The
fixed representation describes manually supplied constraints; it does not
construct p-nonconforming constraints from mesh topology automatically.

Nonconforming global facets support scalar and componentwise
`VectorShapeFunctions` value/gradient transformations. Geometric Piola,
H(div), H(curl), and de Rham-style transformations remain unsupported. The
partition output is process-local; HypreCSR continues to use
`hypre_MPI_COMM_SELF`. RawCOO execution may use batched device policies through
the existing `BlockLoop`; BSR/SGBSR batching and partition assembly remain
outside this path.
