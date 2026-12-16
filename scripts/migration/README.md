# Migrating a GenDiL project

Run the script for your current GenDiL version on a source file or project
directory. The default `--dry-run` mode previews symbol and include-path
changes and flags code that needs review. Only `--apply` edits files.
The scripts use Bash and Perl.

## From v0.0.6 to the planned v0.0.7 API

From the GenDiL checkout, preview the changes to your project.

```sh
scripts/migration/v0.0.6tov0.0.7.sh /path/to/project
```

Review the proposed changes, then apply them and check for remaining renames.

```sh
scripts/migration/v0.0.6tov0.0.7.sh --apply --backup /path/to/project
scripts/migration/v0.0.6tov0.0.7.sh --check /path/to/project
```

`--backup` saves a `.bak` copy before the first edit to each file in that run.
`--check` exits with status 1 if automatic replacements remain. **Manual
warnings do not fail the check.** Review the diff and any `[manual]` messages,
then rebuild and run your tests.

The scripts match text, so they can also change comments, strings, and
unrelated identifiers with the same spelling. Add `--include-docs` to scan
`.md`, `.rst`, and `.txt` files too. Omitting the path scans the current
directory.

### Automatic changes

| v0.0.6 symbol | Replacement |
| --- | --- |
| `GenericAssembly` | `AssembleSparseMatrix` |
| `MakeGenericOperator` | `MakeWeakFormResidualOperator` |
| `BiCGSTAB_no_alloc` | `BiCGSTAB` |
| `vector_access`, `matrix_access` | `GetValue` |
| `InverseFacetSize` | `InverseNormalCellSize` |

The script also updates direct includes for vectors, finite elements,
weak-form traits, domain iteration, and GMRES. It flags removed headers
whose replacements require changes to the calling code.

### What to review

The script cannot infer a field's shape, where a flux is integrated, or the
type of an expression. A warning can refer to valid code, and some uses may
go undetected.

- **Coefficient inputs.** Keep `FieldValue` and `FieldGradient` for scalar fields.
  Use `VectorFieldValue` and `VectorFieldGradient` for vector fields.
- **Facet terms.** If `tau` uses `InverseNormalCellSize`, choose `minus(tau)`,
  `plus(tau)`, or `average(tau)` on interior facets. On boundaries use `tau`
  directly. Keep `upwind(beta, u)` on interiors and supply the inflow value
  with `upwind(beta, u, g)` on boundaries. See the
  [weak-form guide](../../include/gendil/FiniteElementMethod/WeakForm/README.md).
- **Vector storage.** Use `auto` or `Vector` for the result of `MakeLinearForm`.
  Kernel vector accessors return sized views. Use `auto` and index the view.
- **Arithmetic.** `StaticVector<V, T>` accepts entries convertible to `T`.
  If you relied on GenDiL's `static_vector<V, T>` for an exact type match,
  check that separately. Check assignments that could narrow a promoted
  array product or a fractional average of integer entries.
- **Custom kernels.** Check local face endpoints, normal orientation, and
  trace access against the [facet execution guide](../../include/gendil/FiniteElementMethod/MatrixFreeOperators/GenericOperator/README.md#implementing-facet-execution).

See the [changelog](../../CHANGELOG.md) for the full list of breaking changes.

## Starting from an earlier version

Start with the script for your version and run each subsequent step in order.
For example, to migrate from v0.0.3 through v0.0.7, review each step before
continuing to the next.

```sh
scripts/migration/v0.0.3tov0.0.4.sh --apply /path/to/project
scripts/migration/v0.0.4tov0.0.5.sh --apply /path/to/project
scripts/migration/v0.0.5tov0.0.6.sh --apply /path/to/project
scripts/migration/v0.0.6tov0.0.7.sh --apply /path/to/project
```
