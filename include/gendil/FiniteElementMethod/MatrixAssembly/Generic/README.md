# Prepared assembly internals

Prepared assembly connects one finite-element evaluation to several sparse
outputs, and reuses their structure for later numerical updates. This guide is
for extending that machinery. For matrix construction and reuse examples, start
with the [assembly guide](../README.md).

The preparation layer receives a weak form, its field/domain context, and output
requests. It reads connectivity and restrictions to produce shared contribution
coordinates, then creates each output's matrix storage, address maps, fixed
insertions, and any duplicate-reduction schedule. It does not evaluate the weak
form. Numerical assembly receives the preparation and current form, context,
and quadrature rules; it overwrites matrix values using those cached structures.
Rows and columns retain the test and trial spaces' algebraic numbering and
independent extents.

## Shared traversal and source slots

The prepared path reuses the cell and facet evaluation in
[localfacetassembly.hpp](localfacetassembly.hpp) and
[globalfacetassembly.hpp](globalfacetassembly.hpp), reached through
[assemblydispatch.hpp](assemblydispatch.hpp). Source preparation, destination
maps, direct CSR storage, and cached reduction sit around that traversal; they
do not introduce a separate finite-element evaluator.

A **source slot** identifies one original local contribution before selection.
Several terms can add to the same slot, and distinct slots can share algebraic
coordinates. A source block groups expanded test/trial restriction-entry pairs
for two elements. Its test ordinal varies fastest: for block origin `begin`,
test count `ntest`, test ordinal `r`, and trial ordinal `t`, the source slot is
`begin + t * ntest + r`. These are logical identities, not sparse-storage offsets
or numerical callback counts.

The shared [entry visitor](assemblyentryvisitor.hpp) expands restrictions,
restores native DoF orientation, and applies the adjoint test and trial weights
once per scalar contribution. The resulting scalar is sent to every requested
output. Extra outputs add addressing, storage, and finalization work without
repeating finite-element evaluation or restriction weighting. Selection does
not itself avoid dense finite-element probing.

For output $q$, the coordinate value is

$$
A^{(q)}_{ij} = D^{(q)}_{ij}
  + \sum_{s \in C_q:\,(r_s,c_s)=(i,j)} x_s.
$$

Here $C_q$ is the retained source-slot set, $x_s$ sums the weighted terms added
to slot $s$, and $D^{(q)}$ contains fixed insertions. Preparation fixes the
coordinates, selection, and insertions; an update recomputes $x_s$. RawCOO keeps
separate records at duplicate coordinates, while canonical formats sum them.

The map/writer boundary sends a weighted contribution to its numerical buffer:

```cpp
EntryAddress address = map.Resolve(entry);
if (address.IsActive()) writer.Add(address, entry, weighted_value);
```

`AssemblyEntry` supplies the original source slot and block, expanded test/trial
ordinals, algebraic coordinates, and adjacent elements. `EntryAddress` identifies
a destination target and slot, or is inactive when selection excludes the
contribution. The writer adds the already weighted value either to final CSR
values or to a separate contribution buffer for later reduction.

## Selection and insertion order

[preparedpolicies.hpp](preparedpolicies.hpp) turns original coordinates into
an ordered stream of retained sources and fixed insertions. Original source
identities remain distinct, even at equal coordinates. An insertion has no
source identity and carries its fixed value instead.

`Compose` flattens nested compositions and applies policies left to right, with
all `Local` stages before `Global` stages. Local predicates combine with logical
AND and act on resolved algebraic coordinates after restriction expansion.
Each global stage filters the current stream, then appends its insertions in
`InsertedEntry` order. An insertion bypasses its own and earlier predicates but
passes later global predicates. Empty streams still receive insertions, and
repeated insertion coordinates remain valid. Filtering occurs before duplicate
reduction, so it cannot threshold fully summed matrix values.

Policy views must be kernel-copyable and reference storage accessible in the
selected execution space. Built-ins bind synchronized data; custom descriptors
can provide ADL-visible `BindOutputPolicy<OnDevice>(policy)` while preserving the
declared stage. `Keep` and `InsertedEntry(k)` execute in that space, but
`InsertedEntryCount()` runs on the host even for device assembly and must read
host-accessible metadata. Keep predicates pure and borrowed policy storage
stable through preparation. The preparation retains the resulting choices and
values, not the descriptors.

## Construction strategies

An output's strategy controls numerical storage independently of its application
backend. The default `AutoAssembly{}` selects direct accumulation for eligible
CSR outputs. To choose a route explicitly, keep the empty policy argument:

```cpp
using enum MatrixAssemblyType;
auto direct = Output<CSR>(Compose(), DirectDG{});
auto streamed = Output<CSR>(Compose(), ViaRawCOO{});
```

`ViaRawCOO` retains separate numerical contributions until finalization.
Preparation caches the sorted coordinate groups; updates reduce values using
that schedule without sorting again. RawCOO preserves stream order and
duplicates, while COO, CSR, CSC, and optional HypreCSR use canonical storage.

Direct CSR accepts scalar contiguous L2 restrictions and vectors of these
restrictions within one trial/test cell-space pair. Test/trial orders may differ;
shifted extents and disjoint component intervals in any global order are valid.
Preparation constructs sorted unique CSR coordinates, consolidating repeated
and periodic neighbors. Complete retained blocks whose column ranks agree
across test rows use compact analytical column runs. Partial-block selection or
row-dependent ranks, including those caused by insertions, use stored source
addresses. Both maps accumulate into final CSR values without numerical RawCOO
triplets or reduction buffers. Filtering reduces the allocated pattern,
including when every original contribution is removed.

`AutoAssembly` uses the contribution stream for other formats, weighted or
indirect restrictions, leaves spanning multiple trial/test cell-space pairs,
and custom global policies without direct lowering. A **leaf** is one concrete
sparse matrix within an output; an ordinary output has one leaf. For piecewise
outputs, eligibility is checked separately for each leaf, so eligible cell
leaves may use direct CSR while mixed-space interface leaves use the stream.
`DirectDG` diagnoses unsupported requests. Custom local coordinate predicates
qualify automatically.
To admit a custom global policy, specialize
`enable_direct_assembly_policy<YourPolicy>` to `true` for the original descriptor
type before binding. This promises fixed coordinate selection and fixed
insertion values throughout the preparation's life; it does not bypass source
or policy validation.

Direct row-owned work uses ordinary accumulation. Partition global facets use
atomic direct writes in phases ordered after cell writes. Atomic writes do not
make concurrent reset, finalization, or non-atomic access safe.

## Fixed structure and execution lifetime

Each update resets numerical storage to the cached insertion values, emits
contributions, then finalizes any reduction. It overwrites the preceding update
and restores insertions exactly once, including for zero forms. Matrix
allocations and associated backend caches are reused.

Connectivity, restriction indices, source-block layout, selected coordinates,
insertions, formats, and backends must remain fixed. Changing policy data after
preparation does not change the cached output. Coefficients, field values,
restriction weights, and geometry values may change with the same C++
form/context/rule types. Updates check algebraic extents but do not rescan
topology or compare restriction indices.

Execution maps and writers borrow storage through `HostDevicePointer` handles
and can be copied directly into kernels; no plan-specific `GetKernelReadView`
is needed. Preparation makes only the selected execution-space pointers ready.
The prepared owner keeps their allocations alive. Moving it preserves buffer
addresses but requires reacquiring borrowed matrix-object references. Borrowed
results expire when the owner is destroyed or consumed by `ReleaseOutputs`.

Public `PrepareAssembly` and `AssembleInto` complete device work before returning.
Low-level reset, emission, and finalization helpers do not individually promise
completion: their caller must order these phases and wait before observing
results or releasing storage. Keep borrowed input data alive and accessible for
each call. An instance cannot be updated concurrently or applied during an
update.

## Header responsibilities

| Header | Supplied data → result |
| --- | --- |
| [assemblysource.hpp](assemblysource.hpp) | Form and context → shared coordinates, layouts, and source eligibility. |
| [assemblysourcelayout.hpp](assemblysourcelayout.hpp) | Owned layouts and a numerical sink → borrowed execution targets. |
| [assemblysourcecoordinates.hpp](assemblysourcecoordinates.hpp) | Connectivity, restrictions, and layouts → original coordinate/block records. |
| [outputcontribution.hpp](outputcontribution.hpp) | Record types for original sources and selected or inserted contributions. |
| [assemblyentryvisitor.hpp](assemblyentryvisitor.hpp) | Local residuals and restrictions → weighted algebraic contributions. |
| [assemblyentrymap.hpp](../assemblyentrymap.hpp) | Source-entry and destination-address interfaces; sinks dispatch to outputs. |
| [preparedpolicies.hpp](preparedpolicies.hpp) | Coordinates and policies → retained sources and fixed insertions. |
| [preparedassemblyoutput.hpp](preparedassemblyoutput.hpp) | Shared source structure and one request → owned output plan and per-leaf construction routes. |
| [pieceassemblymap.hpp](pieceassemblymap.hpp) | Source-to-piece routing and child maps → one destination map/writer call per contribution. |
| [preparedsparsematrixassembly.hpp](preparedsparsematrixassembly.hpp) | Selected contributions → sparse storage, execution maps, and cached reduction. |
| [preparedassembly.hpp](../preparedassembly.hpp) | Source/output owners → public preparation, update, borrowing, and release lifecycle. |

## Piecewise outputs

Piecewise outputs keep independently chosen sparse formats for mesh regions and
their connecting interfaces while representing one additive matrix. Preparation
receives shared source coordinates and a `PiecewiseOutput` request: cell targets
in partition cell order, interface targets in cross-part interior-face order,
and one policy for the complete logical output. It returns owned storage and
routing maps for those pieces, plus a matrix for fixed insertions. Numerical
assembly fills the values later.

Every piece has the full test/trial algebraic extents and numbering. With piece
matrices $A_p$ and the insertion matrix $D$, the logical result is
$A = D + \sum_p A_p$. Pieces may contribute to the same coordinate; their sum,
rather than disjoint row/column ranges, defines the operator. Preparation checks
that the request supplies a target for every cell part and cross-part interface.

Cell terms, attached boundaries, and same-part interiors route to their cell
piece. All four test-side/trial-side quadrants (`--`, `-+`, `+-`, and `++`) of a
cross-part interface route to its interface piece. The routing map selects one
child map and one writer for each original source contribution. Source routing
remains separate from a leaf's choice of direct or streamed numerical storage.
The result's `pieces` tuple contains all cell matrices first, then the interface
matrices, preserving the respective request orders. Routing uses source-slot
identities; the selected child map resolves the offset in that piece's storage.

Policies first act on the complete logical output. Retained original sources
then route to their pieces, while global insertions are stored once in a
dedicated canonical COO piece. Thus repeated coordinates in insertions are
reduced there, without replicating insertions across cell or interface pieces.
Each update restores this insertion piece alongside the other outputs.

[PiecewiseMatrix](../../../Algebra/SparseMatrixTypes/Composite/piecewisematrix.hpp)
exposes the matrix tuple as `pieces` and the insertion matrix as `insertions`.
It requires every summand to be known linear and delegates numerical application
to [PiecewiseVectorMap](../../../Algebra/piecewisevectormap.hpp), the shared sum of
vector maps. Storage and routing remain assembly responsibilities.
`GetOutputs` returns a lightweight view borrowing those owned pieces;
`ReleaseOutputs` transfers ownership. Application overwrites or adds by applying
the insertion matrix first and then the pieces in tuple order. Every piece must
support application with the supplied vectors and its selected backend. A
RawCOO piece makes the composite construction-only. The result is a process-local
additive operator with no MPI communication; BSR/SGBSR integration and
preconditioner inversion are outside this interface.
