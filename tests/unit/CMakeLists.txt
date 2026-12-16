# Named weak-form tests remain excluded for NVCC, including CUDA 13.5.0.
# The shared helper keeps CPU, Clang CUDA, and HIP coverage enabled.
gendil_add_non_nvcc_test(test-generalized-interior-residual test-generalized-interior-residual.cpp)
gendil_add_non_nvcc_test(test-upwind-transported-fields test-upwind-transported-fields.cpp)
gendil_add_non_nvcc_test(test-generalized-partition-facets test-generalized-partition-facets.cpp)
gendil_add_non_nvcc_test(test-boundary-upwind test-boundary-upwind.cpp)
gendil_add_non_nvcc_test(test-execution-context test-execution-context.cpp)
if(TARGET test-execution-context)
  foreach(mode bound-local-extent bound-element-extent)
    if(mode STREQUAL "bound-local-extent")
      set(diagnostic "Persistent field element storage has an insufficient local extent.")
    else()
      set(diagnostic "Persistent field element storage has an insufficient element extent.")
    endif()
    add_test(NAME test-execution-context-${mode}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-execution-context>
        -DMODE=${mode} "-DEXPECTED_TEXT=${diagnostic}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
endif()
gendil_add_non_nvcc_test(test-cell-invocation-validation test-cell-invocation-validation.cpp NO_CTEST)
if(TARGET test-cell-invocation-validation)
  foreach(mode input-replace input-add direct-input output-replace output-add
               load-replace load-add direct-output direct-load domain-topology)
    if(mode STREQUAL "domain-topology")
      set(diagnostic "Active finite-element field is not compatible with the selected integration-domain cell topology.")
    elseif(mode MATCHES "input")
      set(diagnostic "Weak-form input vector is smaller than its required algebraic extent.")
    else()
      set(diagnostic "Weak-form output vector is smaller than its required algebraic extent.")
    endif()
    add_test(NAME test-cell-invocation-${mode}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-cell-invocation-validation>
        -DMODE=${mode} "-DEXPECTED_TEXT=${diagnostic}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
endif()

gendil_add_non_nvcc_test(test-boundary-invocation-validation test-cell-invocation-validation.cpp NO_CTEST)
if(TARGET test-boundary-invocation-validation)
  target_compile_definitions(test-boundary-invocation-validation PRIVATE GENDIL_TEST_BOUNDARY_INVOCATION)
  foreach(mode input-replace input-add direct-input output-replace output-add
               load-replace load-add direct-output direct-load domain-topology)
    if(mode STREQUAL "domain-topology")
      set(diagnostic "Active finite-element field is not compatible with the selected integration-domain cell topology.")
    elseif(mode MATCHES "input")
      set(diagnostic "Weak-form input vector is smaller than its required algebraic extent.")
    else()
      set(diagnostic "Weak-form output vector is smaller than its required algebraic extent.")
    endif()
    add_test(NAME test-boundary-invocation-${mode}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-boundary-invocation-validation>
        -DMODE=${mode} "-DEXPECTED_TEXT=${diagnostic}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
endif()

gendil_add_test(test-dot test-dot.cpp)
gendil_add_test(test-caliper-interface test-caliper-interface.cpp)
gendil_add_test(test-array-arithmetic test-array-arithmetic.cpp)
gendil_add_non_nvcc_test(test-matrix-product-pullback test-matrix-product-pullback.cpp)
gendil_add_test(test-vector-l2-error test-vector-l2-error.cpp)
gendil_add_non_nvcc_test(test-divergence-pullback test-divergence-pullback.cpp)
gendil_add_non_nvcc_test(test-curl-pullback test-curl-pullback.cpp)
gendil_add_test(test-threaded-view-indexing test-threaded-view-indexing.cpp)
gendil_add_test(test-kernel-configuration test-kernel-configuration.cpp)
gendil_add_test(test-getpoint test-getpoint.cpp)
gendil_add_test(test-point-array-origin test-point-array-origin.cpp)
gendil_add_test(test-garbage-collector test-garbage-collector.cpp)
gendil_add_test(test-read-write test-read-write.cpp)
gendil_add_test(test-vector-access test-vector-access.cpp)
gendil_add_test(test-container-access test-container-access.cpp)
gendil_add_test(test-vector-operations test-vector-operations.cpp TIMEOUT 60)
gendil_add_test(test-extent-validation test-extent-validation.cpp NO_CTEST)
if(TARGET test-extent-validation)
  foreach(case negative query_negative_after_zero query_overflow
               narrowing signed_narrowing array_negative product_overflow
               negative_stride negative_offset strided_offset_overflow indirected_negative
               fifo_negative_after_zero fifo_overflow_before_zero permuted_overflow_before_zero
               oriented_reverse_overflow oriented_base_offset_overflow
               oriented_stride_overflow oriented_product_overflow
               oriented_zero_dimension oriented_pair_zero_dimension)
    if(case STREQUAL "strided_offset_overflow")
      set(extent_diagnostic "Strided layout offset overflows")
    elseif(case STREQUAL "fifo_overflow_before_zero")
      set(extent_diagnostic "FIFO strided layout stride overflows")
    elseif(case STREQUAL "permuted_overflow_before_zero")
      set(extent_diagnostic "Permuted strided layout size overflows")
    elseif(case STREQUAL "oriented_reverse_overflow")
      set(extent_diagnostic "Oriented layout reverse offset overflows")
    elseif(case STREQUAL "oriented_base_offset_overflow")
      set(extent_diagnostic "Oriented layout base offset overflows")
    elseif(case STREQUAL "oriented_stride_overflow")
      set(extent_diagnostic "Oriented layout stride does not fit in int")
    elseif(case STREQUAL "oriented_product_overflow")
      set(extent_diagnostic "Oriented layout extent product overflows")
    elseif(case STREQUAL "oriented_zero_dimension" OR case STREQUAL "oriented_pair_zero_dimension")
      set(extent_diagnostic "Oriented layout dimensions must be positive")
    else()
      set(extent_diagnostic "extent")
    endif()
    add_test(NAME test-extents-reject-${case}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-extent-validation>
        -DMODE=${case}
        "-DEXPECTED_TEXT=${extent_diagnostic}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
endif()
if(TARGET test-extent-validation)
  add_test(NAME test-vector-view-rejects-negative-extent
    COMMAND ${CMAKE_COMMAND}
      -DTEST_PROGRAM=$<TARGET_FILE:test-extent-validation>
      -DMODE=negative_vector_extent
      "-DEXPECTED_TEXT=View extents must be nonnegative"
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  add_test(
    NAME test-vector-view-rejects-invalid-range
    COMMAND
      ${CMAKE_COMMAND}
      -DTEST_PROGRAM=$<TARGET_FILE:test-extent-validation>
      -DMODE=invalid_vector_range
      "-DEXPECTED_TEXT=Vector subview range exceeds its parent vector"
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake
  )
endif()
gendil_add_non_nvcc_test(test-gmres-variants test-gmres-variants.cpp)
gendil_add_non_nvcc_test(test-gmres-borrowed-host test-gmres-borrowed-host.cpp)
gendil_add_non_nvcc_test(test-gmres-borrowed-host-release test-gmres-borrowed-host.cpp)
if(TARGET test-gmres-borrowed-host)
  target_compile_definitions(test-gmres-borrowed-host PRIVATE GENDIL_TEST_FORCE_DEBUG)
  target_compile_definitions(test-gmres-borrowed-host-release PRIVATE NDEBUG)
  foreach(target test-gmres-borrowed-host test-gmres-borrowed-host-release)
  foreach(mode short-rotations short-sines short-rhs short-coefficients short-basis short-work short-Hrows restart short-directions)
    add_test(NAME ${target}-rejects-${mode}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:${target}>
        -DMODE=${mode}
        "-DEXPECTED_TEXT=GMRES"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
  endforeach()
endif()
if(NOT (USE_CUDA OR USE_HIP))
  gendil_add_test(test-gmres-core test-gmres-core.cpp TIMEOUT 60)
endif()

# Shared arithmetic is independently includable; no solver header is needed.
gendil_add_test(test-vector-reductions test-vector-reductions.cpp)
foreach(mode missing-dot-scratch missing-norm-scratch missing-project-scratch
             missing-combine-scratch projection-size-overflow)
  add_test(NAME test-vector-reductions-rejects-${mode}
    COMMAND ${CMAKE_COMMAND}
      -DTEST_PROGRAM=$<TARGET_FILE:test-vector-reductions>
      -DMODE=${mode}
      "-DEXPECTED_TEXT=scratch"
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
endforeach()
if(USE_OPENMP AND NOT (USE_CUDA OR USE_HIP))
  gendil_add_test(test-gmres-cooperative test-gmres-cooperative.cpp TIMEOUT 60)
endif()

gendil_add_test(test-kernel-loop test-kernel-loop.cpp)
gendil_add_test(test-atomic-add test-atomic-add.cpp)
gendil_add_non_nvcc_test(test-checked-arithmetic test-checked-arithmetic.cpp)
gendil_add_non_nvcc_test(test-checked-arithmetic-release test-checked-arithmetic.cpp)
if(TARGET test-checked-arithmetic)
  target_compile_definitions(test-checked-arithmetic PRIVATE GENDIL_TEST_FORCE_DEBUG)
  target_compile_definitions(test-checked-arithmetic-release PRIVATE NDEBUG)
  add_test(NAME test-assert-evaluates-failure-once
    COMMAND ${CMAKE_COMMAND}
      -DTEST_PROGRAM=$<TARGET_FILE:test-checked-arithmetic>
      -DMODE=assert-evaluation-failure
      "-DEXPECTED_TEXT=Assertion predicate and message evaluated once."
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  foreach(target test-checked-arithmetic test-checked-arithmetic-release)
    add_test(NAME ${target}-verify-evaluates-failure-once
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:${target}>
        -DMODE=verify-evaluation-failure
        "-DEXPECTED_TEXT=Verification predicate and message evaluated once."
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
  foreach(operation add multiply)
    if(operation STREQUAL "add")
      set(message "CheckedAdd overflow test")
    else()
      set(message "CheckedMultiply overflow test")
    endif()
    add_test(NAME test-checked-${operation}-release-rejects-overflow
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-checked-arithmetic-release>
        -DMODE=${operation}-overflow
        "-DEXPECTED_TEXT=${message}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
  add_test(
    NAME test-checked-add-rejects-overflow
    COMMAND
      ${CMAKE_COMMAND}
      -DTEST_PROGRAM=$<TARGET_FILE:test-checked-arithmetic>
      -DMODE=add-overflow
      "-DEXPECTED_TEXT=CheckedAdd overflow test"
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake
  )
  add_test(
    NAME test-checked-multiply-rejects-overflow
    COMMAND
      ${CMAKE_COMMAND}
      -DTEST_PROGRAM=$<TARGET_FILE:test-checked-arithmetic>
      -DMODE=multiply-overflow
      "-DEXPECTED_TEXT=CheckedMultiply overflow test"
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake
  )
endif()
gendil_add_test(test-dof-to-quad-policies test-dof-to-quad-policies.cpp)
gendil_add_non_nvcc_test(test-facet-quad-data test-facet-quad-data.cpp)
gendil_add_test(test-restriction-layout test-restriction-layout.cpp)
gendil_add_test(
  test-weighted-restriction-operations
  test-weighted-restriction-operations.cpp
)
gendil_add_non_nvcc_test(
  test-p-nonconforming-fixed-stencil
  test-p-nonconforming-fixed-stencil.cpp
)
gendil_add_test(test-structural-broken-space-restriction test-structural-broken-space-restriction.cpp)
gendil_add_test(test-cell-reference-geometry test-cell-reference-geometry.cpp)
gendil_add_test(test-orientation test-orientation.cpp)
gendil_add_test(test-quad-cell-header test-quad-cell-header.cpp)
gendil_add_test(test-hex-cell-header test-hex-cell-header.cpp)
gendil_add_test(test-normal-orientation test-normal-orientation.cpp)
gendil_add_non_nvcc_test(test-local-facet-geometry-view test-local-facet-geometry-view.cpp)
gendil_add_non_nvcc_test(test-local-facet-quadrature-validation test-local-facet-quadrature-validation.cpp)
if(TARGET test-local-facet-quadrature-validation)
  target_compile_definitions(test-local-facet-quadrature-validation PRIVATE NDEBUG)
  foreach(mode operator form)
    add_test(NAME test-local-facet-quadrature-reject-${mode}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-local-facet-quadrature-validation>
        -DMODE=reject-${mode}
        "-DEXPECTED_TEXT=Local interior-facet quadrature is incompatible with the face coordinate orientation."
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
  if(USE_CUDA OR USE_HIP)
    add_test(NAME test-local-facet-quadrature-reject-device-operator
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-local-facet-quadrature-validation>
        -DMODE=reject-device-operator
        "-DEXPECTED_TEXT=Local interior-facet quadrature is incompatible with the face coordinate orientation."
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endif()
endif()
gendil_add_test(test-face-read-dofs-direct-global test-face-read-dofs-direct-global.cpp)
gendil_add_non_nvcc_test(test-face-read-dofs-direct-global-vector test-face-read-dofs-direct-global-vector.cpp)
gendil_add_test(test-generic-oriented-dof-view test-generic-oriented-dof-view.cpp)
gendil_add_non_nvcc_test(test-bsr-block-layout test-bsr-block-layout.cpp)
gendil_add_test(test-bsr-dof-layout test-bsr-dof-layout.cpp)
gendil_add_non_nvcc_test(test-sgbsr-matrix test-sgbsr-matrix.cpp)
gendil_add_non_nvcc_test(test-matrix-assembly-defaults test-matrix-assembly-defaults.cpp)
gendil_add_non_nvcc_test(test-element-block-diagonal-assembly test-element-block-diagonal-assembly.cpp)
gendil_add_non_nvcc_test(test-coo-matrix test-coo-matrix.cpp)
gendil_add_non_nvcc_test(test-csr-matrix test-csr-matrix.cpp)
gendil_add_non_nvcc_test(test-csc-matrix test-csc-matrix.cpp)
gendil_add_non_nvcc_test(test-sparse-matrix-apply-arithmetic test-sparse-matrix-apply-arithmetic.cpp)
gendil_add_non_nvcc_test(test-sparse-matrix-apply-add test-sparse-matrix-apply-add.cpp)
gendil_add_non_nvcc_test(test-raw-coo-assembly test-raw-coo-assembly.cpp)

# Output construction shares one RawCOO path across canonical formats.
gendil_add_test(test-block-ids test-block-ids.cpp)
gendil_add_non_nvcc_test(test-block-ids-assembly test-block-ids-assembly.cpp)
foreach(block_case RANGE 1 6)
  if(block_case EQUAL 1 OR block_case EQUAL 2)
    set(block_diagnostic "Nodal block IDs require matching component nodal grids.")
  elseif(block_case EQUAL 6)
    set(block_diagnostic "Nodal block IDs require tensor-product nodal elements.")
  else()
    set(block_diagnostic "Block IDs require one-entry unit-weight restrictions.")
  endif()
  set(block_target test-block-ids-reject-${block_case})
  gendil_add_target_compile_failure_test(${block_target}
    test-block-ids.cpp "${block_diagnostic}")
  target_compile_definitions(${block_target}-probe PRIVATE GENDIL_BLOCK_IDS_REJECT_CASE=${block_case})
endforeach()
foreach(mode index shared-elements shared-parts cross-component element-cross-component anchor-alias member-alias)
  if(mode STREQUAL "index")
    set(block_diagnostic "Block-ID construction produced an out-of-range global DoF.")
  elseif(mode STREQUAL "shared-elements" OR mode STREQUAL "shared-parts")
    set(block_diagnostic "Element block IDs require DoFs that are not shared between elements.")
  elseif(mode STREQUAL "cross-component" OR mode STREQUAL "element-cross-component")
    set(block_diagnostic "Block IDs reject aliases between vector components.")
  else()
    set(block_diagnostic "Nodal block IDs require consistent shared-node component membership.")
  endif()
  add_test(NAME test-block-ids-reject-${mode}
    COMMAND ${CMAKE_COMMAND}
      -DTEST_PROGRAM=$<TARGET_FILE:test-block-ids>
      -DMODE=${mode} "-DEXPECTED_TEXT=${block_diagnostic}"
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
endforeach()

gendil_add_test(test-output-construction test-output-construction.cpp)
gendil_add_non_nvcc_test(test-output-construction-assembly test-output-construction-assembly.cpp)
gendil_add_non_nvcc_test(test-prepared-assembly test-prepared-assembly.cpp)
gendil_add_test(test-prepared-assembly-maps test-prepared-assembly-maps.cpp)
# Heterogeneous piece values, additive application, insertion ownership, and reuse.
gendil_add_non_nvcc_test(test-prepared-assembly-pieces test-prepared-assembly-pieces.cpp)
# Generic map sums, hybrid matrix-free/sparse pieces, and semantic linearity.
gendil_add_non_nvcc_test(test-piecewise-vector-map test-piecewise-vector-map.cpp)
gendil_add_non_nvcc_test(test-piecewise-vector-map-admission-controls test-piecewise-vector-map-rejections.cpp)
if(TARGET test-piecewise-vector-map-admission-controls)
  foreach(piecewise_case RANGE 1 6)
    if(piecewise_case EQUAL 5)
      set(piecewise_diagnostic "PiecewiseVectorMap requires at least one piece.")
    else()
      set(piecewise_diagnostic "PiecewiseMatrix requires every piece to be known linear.")
    endif()
    set(piecewise_target test-piecewise-vector-map-reject-${piecewise_case})
    gendil_add_target_compile_failure_test(${piecewise_target}
      test-piecewise-vector-map-rejections.cpp "${piecewise_diagnostic}")
    target_compile_definitions(${piecewise_target}-probe PRIVATE GENDIL_PIECEWISE_REJECT_CASE=${piecewise_case})
  endforeach()
  foreach(mode pieces matrix-pieces changed-piece input output)
    if(mode STREQUAL "input")
      set(piecewise_diagnostic "PiecewiseVectorMap input vector has the wrong extent.")
    elseif(mode STREQUAL "output")
      set(piecewise_diagnostic "PiecewiseVectorMap output vector has the wrong extent.")
    else()
      set(piecewise_diagnostic "PiecewiseVectorMap pieces must have common input and output extents.")
    endif()
    add_test(NAME test-piecewise-vector-map-reject-${mode}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-piecewise-vector-map-admission-controls>
        -DMODE=${mode} "-DEXPECTED_TEXT=${piecewise_diagnostic}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
endif()
gendil_add_non_nvcc_test(test-prepared-assembly-admission-controls test-prepared-assembly-rejections.cpp)
if(TARGET test-prepared-assembly-admission-controls)
  foreach(prepared_case RANGE 1 5)
    if(prepared_case EQUAL 1 OR prepared_case EQUAL 2)
      set(prepared_diagnostic "Fused assembly targets support algebraic RawCOO-derived formats only.")
    elseif(prepared_case EQUAL 3)
      set(prepared_diagnostic "DirectDG assembly requires CSR output.")
    elseif(prepared_case EQUAL 4)
      set(prepared_diagnostic "DirectDG requires enable_direct_assembly_policy for every custom global policy.")
    else()
      set(prepared_diagnostic "Outputs requires at least one result.")
    endif()
    set(prepared_target test-prepared-assembly-reject-${prepared_case})
    gendil_add_target_compile_failure_test(${prepared_target}
      test-prepared-assembly-rejections.cpp "${prepared_diagnostic}")
    target_compile_definitions(${prepared_target}-probe PRIVATE GENDIL_PREPARED_REJECT_CASE=${prepared_case})
  endforeach()
  foreach(mode released direct-indirect direct-indirect-empty extent-change piecewise-local)
    if(mode STREQUAL "released")
      set(prepared_diagnostic "Cannot assemble into a moved-from or released preparation.")
    elseif(mode STREQUAL "direct-indirect" OR mode STREQUAL "direct-indirect-empty")
      set(prepared_diagnostic "DirectDG requires contiguous DG restrictions within one trial/test cell-space pair.")
    elseif(mode STREQUAL "extent-change")
      set(prepared_diagnostic "Reusable assembly algebraic extents changed; prepare again.")
    else()
      set(prepared_diagnostic "PiecewiseOutput requires a partition integration domain.")
    endif()
    add_test(NAME test-prepared-assembly-reject-${mode}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-prepared-assembly-admission-controls>
        -DMODE=${mode} "-DEXPECTED_TEXT=${prepared_diagnostic}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
endif()
gendil_add_non_nvcc_test(test-output-construction-admission-controls test-output-construction-rejections.cpp)
if(TARGET test-output-construction-admission-controls)
  foreach(policy_case RANGE 1 10)
    if(policy_case EQUAL 1)
      set(policy_diagnostic "all Local stages before all Global stages")
    elseif(policy_case EQUAL 2)
      set(policy_diagnostic "Local output policies cannot insert entries")
    elseif(policy_case EQUAL 3 OR policy_case EQUAL 4)
      set(policy_diagnostic "both InsertedEntryCount and InsertedEntry")
    elseif(policy_case EQUAL 5 OR policy_case EQUAL 10)
      set(policy_diagnostic "constant FilterStage::Local or FilterStage::Global")
    elseif(policy_case EQUAL 6)
      set(policy_diagnostic "must provide Keep(row, col)")
    elseif(policy_case EQUAL 7 OR policy_case EQUAL 8)
      set(policy_diagnostic "Output construction policies support only RawCOO-derived formats.")
    else()
      set(policy_diagnostic "preserve its declared stage")
    endif()
    set(policy_target test-output-construction-reject-${policy_case})
    gendil_add_target_compile_failure_test(${policy_target}
      test-output-construction-rejections.cpp "${policy_diagnostic}")
    target_compile_definitions(${policy_target}-probe PRIVATE GENDIL_OUTPUT_REJECT_CASE=${policy_case})
  endforeach()
endif()

gendil_add_test(test-dirichlet-rhs test-dirichlet-rhs.cpp)
# Strong constraints around stored matrices and generic weak-form residuals.
gendil_add_non_nvcc_test(test-dirichlet-operator test-dirichlet-operator.cpp)
gendil_add_non_nvcc_test(test-dirichlet-residual-operator test-dirichlet-residual-operator.cpp)
foreach(dirichlet_kind operator residual-operator)
  if(TARGET test-dirichlet-${dirichlet_kind})
    if(dirichlet_kind STREQUAL "operator")
      set(dirichlet_modes operator-extent changed-operator input-extent output-extent)
    else()
      set(dirichlet_modes prescribed-extent changed-prescribed input-extent output-extent)
    endif()
    foreach(mode IN LISTS dirichlet_modes)
      if(mode MATCHES "prescribed")
        set(dirichlet_diagnostic "Dirichlet prescribed values must match the essential DoF extent.")
      elseif(mode MATCHES "operator")
        set(dirichlet_diagnostic "Dirichlet operators require a square operator matching the essential DoF extent.")
      else()
        set(dirichlet_diagnostic "Dirichlet operator vectors must match the essential DoF extent.")
      endif()
      add_test(NAME test-dirichlet-${dirichlet_kind}-reject-${mode}
        COMMAND ${CMAKE_COMMAND}
          -DTEST_PROGRAM=$<TARGET_FILE:test-dirichlet-${dirichlet_kind}>
          -DMODE=${mode} "-DEXPECTED_TEXT=${dirichlet_diagnostic}"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
    endforeach()
  endif()
endforeach()
gendil_add_non_nvcc_test(test-dirichlet-operator-admission-controls test-dirichlet-operator-rejections.cpp)
if(TARGET test-dirichlet-operator-admission-controls)
  foreach(dirichlet_case RANGE 1 8)
    if(dirichlet_case LESS_EQUAL 3)
      set(dirichlet_diagnostic "DirichletOperator requires a known-linear original operator.")
    elseif(dirichlet_case EQUAL 4)
      set(dirichlet_diagnostic "DirichletResidualOperator requires a GenericOperator residual.")
    elseif(dirichlet_case EQUAL 5)
      set(dirichlet_diagnostic "DirichletResidualOperator requires prescribed vector storage.")
    elseif(dirichlet_case EQUAL 6)
      set(dirichlet_diagnostic "DirichletResidualOperator requires a residual with callable input fields.")
    else()
      set(dirichlet_diagnostic "deleted")
    endif()
    set(dirichlet_target test-dirichlet-operator-reject-${dirichlet_case})
    gendil_add_target_compile_failure_test(${dirichlet_target}
      test-dirichlet-operator-rejections.cpp "${dirichlet_diagnostic}")
    target_compile_definitions(${dirichlet_target}-probe PRIVATE
      GENDIL_DIRICHLET_OPERATOR_REJECT_CASE=${dirichlet_case})
  endforeach()
endif()
gendil_add_non_nvcc_test(test-dirichlet-rhs-weakform test-dirichlet-rhs-rejections.cpp)
if(TARGET test-dirichlet-rhs-weakform)
  foreach(rhs_case RANGE 1 5)
    set(rhs_target test-dirichlet-rhs-reject-${rhs_case})
    gendil_add_target_compile_failure_test(${rhs_target}
      test-dirichlet-rhs-rejections.cpp
      "Dirichlet RHS weak-form lifting requires a strictly linear left-hand-side form")
    target_compile_definitions(${rhs_target}-probe PRIVATE GENDIL_DIRICHLET_RHS_REJECT_CASE=${rhs_case})
  endforeach()
endif()

gendil_add_test(test-essential-values test-essential-values.cpp)
# Exercise shared-node consistency checks even in a Release test build.
gendil_add_test(test-essential-values-debug test-essential-values.cpp)
target_compile_options(test-essential-values-debug PRIVATE -UNDEBUG)
foreach(essential_case RANGE 1 16)
  if(essential_case EQUAL 1 OR essential_case EQUAL 2 OR essential_case EQUAL 11
     OR essential_case EQUAL 12 OR essential_case EQUAL 13)
    set(essential_diagnostic "Essential-value interpolation requires a scalar or vector coefficient with supported nodal inputs.")
  elseif(essential_case EQUAL 3 OR essential_case EQUAL 6 OR essential_case EQUAL 14)
    set(essential_diagnostic "Essential-value coefficient result does not match the finite-element space.")
  elseif(essential_case EQUAL 4 OR essential_case EQUAL 5)
    set(essential_diagnostic "Essential-value coefficient shape does not match the finite-element space.")
  elseif(essential_case EQUAL 10)
    set(essential_diagnostic "Essential-value interpolation requires tensor-product nodal elements.")
  elseif(essential_case EQUAL 15 OR essential_case EQUAL 16)
    set(essential_diagnostic "Essential-value interpolation requires a supported Jacobian representation for determinant or inverse inputs.")
  else()
    set(essential_diagnostic "Essential-value interpolation requires one-entry unit-weight nodal restrictions.")
  endif()
  set(essential_target test-essential-values-reject-${essential_case})
  gendil_add_target_compile_failure_test(${essential_target}
    test-essential-values.cpp "${essential_diagnostic}")
  target_compile_definitions(${essential_target}-probe PRIVATE GENDIL_ESSENTIAL_VALUES_REJECT_CASE=${essential_case})
endforeach()
foreach(mode extent essential-extent gap cross-component aliases aliases-nonfinite element-aliases)
  if(mode STREQUAL "extent" OR mode STREQUAL "essential-extent")
    set(essential_diagnostic "Essential-value interpolation requires matching algebraic extents.")
  elseif(mode STREQUAL "gap")
    set(essential_diagnostic "An essential DoF has no nodal representative.")
  elseif(mode STREQUAL "cross-component")
    set(essential_diagnostic "Essential-value interpolation rejects aliases between vector components.")
  else()
    set(essential_diagnostic "Essential-value interpolation proposals disagree.")
  endif()
  add_test(NAME test-essential-values-reject-${mode}
    COMMAND ${CMAKE_COMMAND}
      -DTEST_PROGRAM=$<TARGET_FILE:test-essential-values-debug>
      -DMODE=${mode} "-DEXPECTED_TEXT=${essential_diagnostic}"
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
endforeach()

gendil_add_non_nvcc_test(test-dirichlet-coordinate-rhs test-dirichlet-coordinate-rhs.cpp)
if(TARGET test-dirichlet-coordinate-rhs)
  foreach(mode rhs-extent operator-extent)
    if(mode STREQUAL "rhs-extent")
      set(coordinate_diagnostic "Dirichlet RHS lifting requires matching vector extents.")
    else()
      set(coordinate_diagnostic "Dirichlet RHS lifting requires a square operator matching the essential DoF extent.")
    endif()
    add_test(NAME test-dirichlet-coordinate-rhs-reject-${mode}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-dirichlet-coordinate-rhs>
        -DMODE=${mode} "-DEXPECTED_TEXT=${coordinate_diagnostic}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
  foreach(coordinate_case RANGE 1 6)
    if(coordinate_case EQUAL 3)
      set(coordinate_diagnostic "Nodal Dirichlet RHS lifting requires exactly one callable input field")
    elseif(coordinate_case EQUAL 6)
      set(coordinate_diagnostic "Essential-value interpolation requires a scalar or vector coefficient with supported nodal inputs.")
    else()
      set(coordinate_diagnostic "Dirichlet RHS weak-form lifting requires a strictly linear left-hand-side form")
    endif()
    set(coordinate_target test-dirichlet-coordinate-rhs-reject-${coordinate_case})
    gendil_add_target_compile_failure_test(${coordinate_target}
      test-dirichlet-coordinate-rhs.cpp "${coordinate_diagnostic}")
    target_compile_definitions(${coordinate_target}-probe PRIVATE GENDIL_COORDINATE_RHS_REJECT_CASE=${coordinate_case})
  endforeach()
endif()

gendil_add_test(
  test-device-sparse-finalization
  test-device-sparse-finalization.cpp
)
gendil_add_test(
  test-sparse-storage-ownership
  test-sparse-storage-ownership.cpp
)
if(USE_HYPRE)
  gendil_add_test(test-hypre-csr-matrix test-hypre-csr-matrix.cpp)
endif()
if(NOT (USE_CUDA OR USE_HIP))
  gendil_add_test(test-cell-iterator test-cell-iterator.cpp)
endif()
if(USE_CUDA OR USE_HIP)
  gendil_add_test(test-bsr-device-apply test-bsr-device-apply.cpp)
  gendil_add_test(test-coo-device-apply test-coo-device-apply.cpp)
  gendil_add_test(test-csr-device-apply test-csr-device-apply.cpp)
  gendil_add_test(test-csc-device-apply test-csc-device-apply.cpp)
  gendil_add_test(
    test-sgbsr-device-gather-scatter
    test-sgbsr-device-gather-scatter.cpp
  )
  gendil_add_test(
    test-vendor-sparse-device-apply
    test-vendor-sparse-device-apply.cpp
  )
  gendil_add_test(test-device-kernel-configuration test-device-kernel-configuration.cpp)
  gendil_add_test(test-cell-iterator-device test-cell-iterator-device.cpp)
  gendil_add_test(test-threaded-dot-shared-arena test-threaded-dot-shared-arena.cpp)

  if(GENDIL_ENABLE_FILTERED_SYNC_EXPERIMENT_CTEST)
    gendil_add_test(
    test-cell-iterator-filtered-sync-experiment
      test-cell-iterator-filtered-sync-experiment.cpp
      EXCLUDE_FROM_ALL
      TIMEOUT 15
    )
  else()
    gendil_add_test(
      test-cell-iterator-filtered-sync-experiment
      test-cell-iterator-filtered-sync-experiment.cpp
      EXCLUDE_FROM_ALL
      NO_CTEST
    )
  endif()

  gendil_add_test(
    test-device-kernel-configuration-one-index-batched
    test-device-kernel-configuration-one-index-batched.cpp
  )
endif()
# gendil_add_test(test-gmres test-gmres.cpp)
gendil_add_non_nvcc_test(test-conjugate-gradient test-conjugate-gradient.cpp)
gendil_add_test(test-bicgstab test-bicgstab.cpp)
foreach(mode negative-tolerance nan-tolerance infinite-tolerance
             single-negative-tolerance single-nan-tolerance single-infinite-tolerance)
  add_test(NAME test-bicgstab-rejects-${mode}
    COMMAND ${CMAKE_COMMAND}
      -DTEST_PROGRAM=$<TARGET_FILE:test-bicgstab>
      -DMODE=${mode}
      "-DEXPECTED_TEXT=BiCGSTAB requires a finite, nonnegative tolerance."
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
endforeach()
gendil_add_test(test-iterative-solver-utilities test-iterative-solver-utilities.cpp)
if(TARGET test-conjugate-gradient)
  foreach(mode negative-tolerance nan-tolerance infinite-tolerance size-mismatch)
    if(mode STREQUAL "size-mismatch")
      set(diagnostic "CG requires matching RHS and solution sizes.")
    else()
      set(diagnostic "CG requires a finite, nonnegative tolerance.")
    endif()
    add_test(NAME test-conjugate-gradient-rejects-${mode}
      COMMAND ${CMAKE_COMMAND}
        -DTEST_PROGRAM=$<TARGET_FILE:test-conjugate-gradient>
        -DMODE=${mode} "-DEXPECTED_TEXT=${diagnostic}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_runtime_failure.cmake)
  endforeach()
endif()
# gendil_add_test(test-solvers test-solvers.cpp)
gendil_add_non_nvcc_test(test-weak-form test-weak-form.cpp)
gendil_add_non_nvcc_test(test-vector-h1-generic-operator test-vector-h1-generic-operator.cpp)
gendil_add_non_nvcc_test(test-named-field-requirements test-named-field-requirements.cpp)
gendil_add_non_nvcc_test(test-shaped-coefficient-inputs test-shaped-coefficient-inputs.cpp)
gendil_add_non_nvcc_test(test-shaped-coefficient-construction test-shaped-coefficient-construction.cpp)
if(TARGET test-shaped-coefficient-construction)
  set(shaped_case 0)
  foreach(mode bound-value-vector-on-scalar bound-value-scalar-on-vector
               bound-gradient-vector-on-scalar bound-gradient-scalar-on-vector
               active-value-vector-on-scalar active-value-scalar-on-vector
               active-gradient-vector-on-scalar active-gradient-scalar-on-vector
               plus-value-vector-on-scalar plus-value-scalar-on-vector
               plus-gradient-vector-on-scalar plus-gradient-scalar-on-vector
               default-bound-value-on-vector default-bound-gradient-on-vector
               default-active-value-on-vector default-active-gradient-on-vector
               default-plus-value-on-vector default-plus-gradient-on-vector)
    math(EXPR shaped_case "${shaped_case} + 1")
    set(shaped_target test-shaped-coefficient-reject-${mode})
    gendil_add_target_compile_failure_test(${shaped_target}
      test-shaped-coefficient-construction.cpp
      "Coefficient field input shape declaration does not match the selected finite-element space.")
    target_compile_definitions(${shaped_target}-probe PRIVATE GENDIL_SHAPED_REJECT_CASE=${shaped_case})
  endforeach()
endif()
gendil_add_non_nvcc_test(test-facet-size-dimensions test-facet-size-dimensions.cpp)
gendil_add_non_nvcc_test(test-vector-weakform-traits test-vector-weakform-traits.cpp)
gendil_add_non_nvcc_test(test-vector-expression-construction test-vector-expression-construction.cpp)
gendil_add_non_nvcc_test(test-transpose-expression test-transpose-expression.cpp)
gendil_add_non_nvcc_test(test-pullback-skeleton test-pullback-skeleton.cpp)
gendil_add_non_nvcc_test(test-pullback-generic-cell test-pullback-generic-cell.cpp)

if(USE_OPENMP)
  gendil_add_test(test-openmp test-openmp.cpp)
endif()

gendil_add_non_nvcc_test(test-form-transpose-traits test-form-transpose-traits.cpp)
gendil_add_non_nvcc_test(test-form-transpose-admission-controls test-form-transpose-rejections.cpp)
if(TARGET test-form-transpose-admission-controls)
  set(transpose_case 0)
  foreach(mode load rhs-load affine joint-nonlinear opaque-active active-selector
               prescribed-callback-name invalid-test rhs-zero local-element-index
               traced-local-element-index local-quadrature-index local-reference-coordinates
               runtime-zero-nonlinear cancelling-loads prescribed-expression-name input-free-zero
               nonscalar-prescribed-multiplier)
    math(EXPR transpose_case "${transpose_case} + 1")
    if(transpose_case EQUAL 1 OR transpose_case EQUAL 2 OR transpose_case EQUAL 9 OR transpose_case EQUAL 17)
      set(diagnostic "transpose requires a callable input space.")
    elseif(transpose_case EQUAL 3 OR transpose_case EQUAL 15)
      set(diagnostic "transpose rejects an affine residual or nonzero load; use lhs first.")
    elseif(transpose_case EQUAL 4 OR transpose_case EQUAL 14)
      set(diagnostic "transpose rejects nonlinear active dependence.")
    elseif(transpose_case EQUAL 5 OR transpose_case EQUAL 6)
      set(diagnostic "transpose cannot prove linearity of active-dependent callbacks or selectors.")
    elseif(transpose_case EQUAL 7 OR transpose_case EQUAL 16)
      set(diagnostic "transpose would rebind a prescribed field as an active trial.")
    elseif(transpose_case EQUAL 8)
      set(diagnostic "transpose requires a valid bilinear weak form.")
    elseif(transpose_case EQUAL 10 OR transpose_case EQUAL 11)
      set(diagnostic "transpose on local interior facets does not support ElementIndex.")
    elseif(transpose_case EQUAL 12)
      set(diagnostic "transpose on local interior facets does not support QuadraturePointIndex.")
    elseif(transpose_case EQUAL 18)
      set(diagnostic "Weak-form field shape obligations are incompatible with the selected finite element spaces.")
    else()
      set(diagnostic "transpose on local interior facets does not support ReferenceCoordinates.")
    endif()
    set(transpose_target test-form-transpose-reject-${mode})
    gendil_add_target_compile_failure_test(${transpose_target}
      test-form-transpose-rejections.cpp "${diagnostic}")
    target_compile_definitions(${transpose_target}-probe PRIVATE GENDIL_TRANSPOSE_REJECT_CASE=${transpose_case})
  endforeach()
endif()

# Host/device tuple construction must retain non-literal expression values.
gendil_add_test(test-device-tuple test-device-tuple.cpp)
target_compile_options(test-device-tuple PRIVATE
  "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--diag-error=20011,20014>")
