# Ceres Solver - A fast non-linear least squares minimizer
# Copyright 2026 Google Inc. All rights reserved.
# http://ceres-solver.org/
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of Google Inc. nor the names of its contributors may be
#   used to endorse or promote products derived from this software without
#   specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
# Author: keir@google.com (Keir Mierle)

# Build the list of dependencies for Ceres based on the current configuration.

list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES Threads::Threads)

# Apply $<LINK_LIBRARY:...> generator expression only if the corresponding
# target is a static library. Otherwise link only to the target. The library
# type is determined at configure time because SBOM generation does not
# support generator expressions in link libraries.
get_target_property(_Ceres_ABSL_LOG_FLAGS_TYPE absl::log_flags TYPE)
if (_Ceres_ABSL_LOG_FLAGS_TYPE STREQUAL STATIC_LIBRARY)
  list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES
    $<LINK_LIBRARY:WHOLE_ARCHIVE,absl::log_flags>)
else()
  list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::log_flags)
endif()
unset(_Ceres_ABSL_LOG_FLAGS_TYPE)

list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::algorithm_container)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::any_invocable)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::check)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::core_headers)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::span)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::status)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::statusor)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::strings)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::str_format)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::synchronization)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::time)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::vlog_is_on)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::flat_hash_map)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::flat_hash_set)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::inlined_vector)
list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES absl::btree)

list(APPEND CERES_LIBRARY_PUBLIC_DEPENDENCIES absl::absl_check)
list(APPEND CERES_LIBRARY_PUBLIC_DEPENDENCIES absl::log)
list(APPEND CERES_LIBRARY_PUBLIC_DEPENDENCIES absl::fixed_array)

# Source files that contain public symbols and live in the ceres namespaces.
# Such symbols are expected to be marked with CERES_EXPORT and the files below
# sorted in lexicographical order.
set(CERES_EXPORTED_SRCS
    c_api.cc
    conditioned_cost_function.cc
    context.cc
    cost_function.cc
    covariance.cc
    dynamic_cost_function_to_functor.cc
    evaluation_callback.cc
    first_order_function.cc
    gradient_checker.cc
    gradient_problem.cc
    gradient_problem_solver.cc
    iteration_callback.cc
    loss_function.cc
    manifold.cc
    normal_prior.cc
    problem.cc
    solver.cc
    types.cc
)

# Also depend on the header files so that they appear in IDEs.
file(GLOB CERES_INTERNAL_HDRS *.h)
# Depend also on public headers so they appear in IDEs.
file(GLOB CERES_PUBLIC_HDRS ${Ceres_SOURCE_DIR}/include/ceres/*.h)
file(GLOB CERES_PUBLIC_INTERNAL_HDRS ${Ceres_SOURCE_DIR}/include/ceres/internal/*.h)
# The generated headers are listed explicitly because export.h does not exist
# yet when configuring for the first time.
list(APPEND CERES_PUBLIC_INTERNAL_HDRS
  ${Ceres_BINARY_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/ceres/internal/config.h
  ${Ceres_BINARY_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/ceres/internal/export.h)

# Include the specialized schur solvers.
if (WITH_SCHUR_SPECIALIZATIONS)
  file(GLOB CERES_INTERNAL_SCHUR_FILES generated/*.cc)
else (WITH_SCHUR_SPECIALIZATIONS)
  # Only the fully dynamic solver. The build is much faster this way.
  file(GLOB CERES_INTERNAL_SCHUR_FILES generated/*_d_d_d.cc)
endif (WITH_SCHUR_SPECIALIZATIONS)

# The generated specializations of the Schur eliminator include
# schur_eliminator_impl.h which defines EIGEN_CACHEFRIENDLY_PRODUCT_THRESHOLD
# to a different value than Eigen's default.  Depending on the order of files
# in the unity build this can lead to clashes.  Additionally, these files are
# already generated in a way which leads to fairly large compilation units,
# so the gains from a unity build would be marginal.
set_source_files_properties(${CERES_INTERNAL_SCHUR_FILES} PROPERTIES
  SKIP_UNITY_BUILD_INCLUSION ON)

if (_Ceres_FEATURE_SUITESPARSE)
  list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES SuiteSparse::CHOLMOD
    SuiteSparse::SPQR)
  # SuiteSparse::Partition only signals METIS support in CHOLMOD. Linking it
  # would make consumers depend on the partitioning check succeeding in their
  # environment. CHOLMOD and METIS are linked explicitly instead.
endif (_Ceres_FEATURE_SUITESPARSE)

if (_Ceres_FEATURE_MKL)
  list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES MKL::MKL)
endif (_Ceres_FEATURE_MKL)

if (_Ceres_FEATURE_EIGEN_METIS OR
    (_Ceres_FEATURE_CHOLMOD_PARTITION AND
      SuiteSparse_CHOLMOD_NEEDS_EXTERNAL_METIS))
  list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES METIS::METIS)
endif ()

if (_Ceres_FEATURE_ACCELERATE)
  list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES AccelerateSparse::Accelerate)
endif()

if (_Ceres_FEATURE_CUDA)
  list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES ${CERES_CUDA_LIBRARIES})
  set_source_files_properties(cuda_kernels_vector_ops.cu.cc PROPERTIES LANGUAGE CUDA)
  add_library(ceres_cuda_kernels STATIC cuda_kernels_vector_ops.cu.cc)
  # CUDA 13 Thrust headers require at least C++17.
  target_compile_features(ceres_cuda_kernels PRIVATE cuda_std_17)
  target_compile_definitions(ceres_cuda_kernels PRIVATE CERES_STATIC_DEFINE)
  # Enable __host__ / __device__ annotations in lambda declarations
  target_compile_options(ceres_cuda_kernels PRIVATE --expt-extended-lambda)
  if (MSVC AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
    # CUDA 13 CCCL headers require MSVC's standard conforming preprocessor.
    target_compile_options(ceres_cuda_kernels PRIVATE -Xcompiler=/Zc:preprocessor)
  endif (MSVC AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
  target_include_directories(ceres_cuda_kernels PRIVATE  ${Ceres_SOURCE_DIR}/include  ${Ceres_SOURCE_DIR}/internal ${Ceres_BINARY_DIR}/${CMAKE_INSTALL_INCLUDEDIR})
  list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES ceres_cuda_kernels)
endif (_Ceres_FEATURE_CUDA)

if (_Ceres_FEATURE_LAPACK)
  list(APPEND CERES_LIBRARY_PRIVATE_DEPENDENCIES ${CERES_LAPACK_LIBRARIES})
endif ()

# Source files that contain private symbols and live in the ceres::internal
# namespace. The corresponding symbols (classes, functions, etc.) are expected
# to be marked with CERES_NO_EXPORT and the files below sorted in
# lexicographical order.
add_library(ceres_internal OBJECT
    ${CERES_INTERNAL_SCHUR_FILES}
    accelerate_sparse.cc
    array_utils.cc
    block_evaluate_preparer.cc
    block_jacobi_preconditioner.cc
    block_jacobian_writer.cc
    block_random_access_dense_matrix.cc
    block_random_access_diagonal_matrix.cc
    block_random_access_matrix.cc
    block_random_access_sparse_matrix.cc
    block_sparse_matrix.cc
    block_structure.cc
    callbacks.cc
    canonical_views_clustering.cc
    cgnr_solver.cc
    compressed_col_sparse_matrix_utils.cc
    compressed_row_jacobian_writer.cc
    compressed_row_sparse_matrix.cc
    context_impl.cc
    coordinate_descent_minimizer.cc
    corrector.cc
    covariance_impl.cc
    cuda_sparse_matrix.cc
    cuda_sparse_cholesky.cc
    cuda_vector.cc
    dense_cholesky.cc
    dense_normal_cholesky_solver.cc
    dense_qr.cc
    dense_qr_solver.cc
    dense_sparse_matrix.cc
    detect_structure.cc
    dogleg_strategy.cc
    dynamic_compressed_row_jacobian_writer.cc
    dynamic_compressed_row_sparse_matrix.cc
    dynamic_sparse_normal_cholesky_solver.cc
    eigensparse.cc
    evaluator.cc
    event_logger.cc
    fake_bundle_adjustment_jacobian.cc
    file.cc
    function_sample.cc
    gradient_checking_cost_function.cc
    implicit_schur_complement.cc
    inner_product_computer.cc
    is_close.cc
    iterative_refiner.cc
    iterative_schur_complement_solver.cc
    levenberg_marquardt_strategy.cc
    line_search.cc
    line_search_direction.cc
    line_search_minimizer.cc
    line_search_preprocessor.cc
    linear_least_squares_problems.cc
    linear_operator.cc
    linear_solver.cc
    low_rank_inverse_hessian.cc
    minimizer.cc
    mkl_sparse.cc
    parallel_utils.cc
    parameter_block_ordering.cc
    partitioned_matrix_view.cc
    polynomial.cc
    power_series_expansion_preconditioner.cc
    preconditioner.cc
    preprocessor.cc
    problem_impl.cc
    program.cc
    reorder_program.cc
    residual_block.cc
    residual_block_utils.cc
    schur_complement_solver.cc
    schur_eliminator.cc
    schur_jacobi_preconditioner.cc
    schur_templates.cc
    scratch_evaluate_preparer.cc
    single_linkage_clustering.cc
    solver_utils.cc
    sparse_cholesky.cc
    sparse_matrix.cc
    sparse_normal_cholesky_solver.cc
    subset_preconditioner.cc
    suitesparse.cc
    thread_pool.cc
    triplet_sparse_matrix.cc
    trust_region_minimizer.cc
    trust_region_preprocessor.cc
    trust_region_step_evaluator.cc
    trust_region_strategy.cc
    visibility.cc
    visibility_based_preconditioner.cc
)

set(CERES_LIBRARY_SOURCE
    ${CERES_EXPORTED_SRCS}
    ${CERES_INTERNAL_HDRS}
    ${CERES_PUBLIC_HDRS}
    ${CERES_PUBLIC_INTERNAL_HDRS})

add_library(ceres $<TARGET_OBJECTS:ceres_internal> ${CERES_LIBRARY_SOURCE})

if(BUILD_SHARED_LIBS)
  # While building shared libraries, we additionally require a static variant to
  # be able to access internal symbols which are not intended for general use.
  # Therefore, create a static library from object files and apply all the
  # compiler options from the main library to the static one.
  add_library(ceres_static STATIC $<TARGET_OBJECTS:ceres_internal> ${CERES_LIBRARY_SOURCE})
  target_include_directories(ceres_static PUBLIC $<TARGET_PROPERTY:ceres,INCLUDE_DIRECTORIES>)
  target_compile_definitions(ceres_static PUBLIC $<TARGET_PROPERTY:ceres,COMPILE_DEFINITIONS>)
  target_compile_features(ceres_static PUBLIC $<TARGET_PROPERTY:ceres,COMPILE_FEATURES>)
  target_compile_options(ceres_static PUBLIC $<TARGET_PROPERTY:ceres,COMPILE_OPTIONS>)
  target_link_libraries(ceres_static
    INTERFACE $<TARGET_PROPERTY:ceres,INTERFACE_LINK_LIBRARIES>
    PRIVATE ${CERES_LIBRARY_PRIVATE_DEPENDENCIES})
  # CERES_STATIC_DEFINE is generated by the GenerateExportHeader CMake module
  # used to autogerate export.h. The macro should not be renamed without
  # updating the corresponding generate_export_header invocation.
  target_compile_definitions(ceres_static PUBLIC CERES_STATIC_DEFINE)
else()
  # In a static library build, not additional access layer is necessary as all
  # symbols are visible.
  add_library(ceres_static ALIAS ceres)
endif()

# Create a local alias target that matches the expected installed target.
add_library(Ceres::ceres ALIAS ceres)

# Apply all compiler options from the main Ceres target. Compiler options should
# be generally defined on the main target referenced by the ceres_target CMake
# variable.
target_include_directories(ceres_internal PUBLIC $<TARGET_PROPERTY:ceres,INCLUDE_DIRECTORIES>)
target_compile_definitions(ceres_internal PUBLIC $<TARGET_PROPERTY:ceres,COMPILE_DEFINITIONS>)
target_compile_options(ceres_internal PUBLIC $<TARGET_PROPERTY:ceres,COMPILE_OPTIONS>)
target_compile_definitions(ceres_internal PRIVATE ceres_EXPORTS)
target_compile_features(ceres_internal PRIVATE $<TARGET_PROPERTY:ceres,COMPILE_FEATURES>)

# Ensure the minimum required C++ language version is fulfilled as our
# requirement by downstream clients. Consumers can choose the same or a newer
# language standard revision.
target_compile_features(ceres PUBLIC cxx_std_17)

set_target_properties(ceres PROPERTIES
  VERSION ${CERES_VERSION}
  SOVERSION 4)

if (BUILD_SHARED_LIBS)
  # Allow installed shared libceres to locate co-installed shared dependencies
  # (such as bundled libabsl_*) in the same directory without requiring
  # LD_LIBRARY_PATH or DYLD_LIBRARY_PATH, matching Abseil's own INSTALL_RPATH.
  if (APPLE)
    set_property(TARGET ceres APPEND PROPERTY INSTALL_RPATH "@loader_path")
  elseif (UNIX)
    set_property(TARGET ceres APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
  endif ()
endif ()

target_link_libraries(ceres
  PUBLIC ${CERES_LIBRARY_PUBLIC_DEPENDENCIES}
  PRIVATE ${CERES_LIBRARY_PRIVATE_DEPENDENCIES})

if (NOT _Ceres_FEATURE_EIGEN_SPARSE)
  target_compile_definitions(ceres PRIVATE EIGEN_MPL2_ONLY)
endif()
if (_Ceres_FEATURE_SUITESPARSE)
  # Define version information for use in Solver::FullReport.
  target_compile_definitions(ceres PRIVATE
    CERES_SUITESPARSE_VERSION="${SuiteSparse_VERSION}")
endif()
if (_Ceres_FEATURE_EIGEN_METIS OR
    (_Ceres_FEATURE_CHOLMOD_PARTITION AND
      SuiteSparse_CHOLMOD_NEEDS_EXTERNAL_METIS))
  # Define version information for use in Solver::FullReport.
  target_compile_definitions(ceres PRIVATE
    CERES_METIS_VERSION="${METIS_VERSION}")
endif()
if (_Ceres_FEATURE_MKL)
  # Define version information for use in Solver::FullReport.
  target_compile_definitions(ceres PRIVATE CERES_MKL_VERSION="${MKL_VERSION}")
endif()

# Add the Ceres headers to its target.
#
# Force the location containing the configured config.h to the front of the
# include_directories list (by default it is appended to the back) to ensure
# that if the user has an installed version of Ceres in the same location as one
# of the dependencies (e.g. /usr/local) that we find the config.h we just
# configured, not the (older) installed config.h.
target_include_directories(ceres
  BEFORE PUBLIC
  $<BUILD_INTERFACE:${Ceres_BINARY_DIR}/${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE ${Ceres_SOURCE_DIR}/internal
  PUBLIC $<BUILD_INTERFACE:${Ceres_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# Eigen SparseQR generates various compiler warnings related to unused and
# uninitialised local variables.  To avoid having to individually suppress these
# warnings around the #include statements for Eigen headers across all GCC/Clang
# versions, we tell CMake to treat Eigen headers as system headers.  This
# results in all compiler warnings from them being suppressed.
target_link_libraries(ceres PUBLIC Eigen3::Eigen)

# Generate an export header for annotating symbols visibility. The header is
# an implementation detail that must not be included directly by users.
include(GenerateExportHeader)
set(_Ceres_EXPORT_HEADER_CONTENT "// IWYU pragma: private")
generate_export_header(ceres EXPORT_FILE_NAME
  ${Ceres_BINARY_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/ceres/internal/export.h
  CUSTOM_CONTENT_FROM_VARIABLE _Ceres_EXPORT_HEADER_CONTENT)
unset(_Ceres_EXPORT_HEADER_CONTENT)

if (_Ceres_FEATURE_CUDA)
  install(TARGETS ceres_cuda_kernels
          EXPORT  CeresExport
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif(_Ceres_FEATURE_CUDA)

install(TARGETS ceres
        EXPORT  CeresExport
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})

if (BUILD_TESTING)
  add_library(test_util STATIC
              evaluator_test_utils.cc
              numeric_diff_test_utils.cc
              test_util.cc)

  target_include_directories(test_util PUBLIC ${Ceres_SOURCE_DIR}/internal)
  target_link_libraries (test_util PUBLIC GTest::gmock absl::base
    absl::str_format absl::span ceres_static)
  target_compile_definitions(test_util PUBLIC CERES_HAS_GTEST)
  target_compile_definitions(test_util PRIVATE
    CERES_TEST_DATA_DIR="${Ceres_SOURCE_DIR}/data")

  # GoogleTest built as part of Ceres provides the definition only to consumers
  # of its installed package. Imported targets already provide it. On MSVC,
  # gmock and gmock_main compile gtest-all.cc directly without linking gtest,
  # so propagate the definition on both if they are non-imported shared
  # libraries. gtest must not propagate it to gtest_main, which would then
  # declare the main function it defines as imported.
  foreach (_Ceres_GTEST_TARGET IN ITEMS gmock gmock_main)
    if (TARGET ${_Ceres_GTEST_TARGET})
      get_target_property(_Ceres_GTEST_TYPE ${_Ceres_GTEST_TARGET} TYPE)
      get_target_property(_Ceres_GTEST_IMPORTED ${_Ceres_GTEST_TARGET} IMPORTED)
      if (_Ceres_GTEST_TYPE STREQUAL SHARED_LIBRARY AND NOT _Ceres_GTEST_IMPORTED)
        target_compile_definitions(${_Ceres_GTEST_TARGET} INTERFACE
          $<BUILD_INTERFACE:GTEST_LINKED_AS_SHARED_LIBRARY=1>)
      endif()
      unset(_Ceres_GTEST_TYPE)
      unset(_Ceres_GTEST_IMPORTED)
    endif()
  endforeach()
  unset(_Ceres_GTEST_TARGET)

  function (CERES_TEST NAME)
    add_executable(${NAME}_test ${NAME}_test.cc)

    # Pull in local headers from the generated test directories when ceres_test()
    # is invoked there, as well as the private headers in this directory which
    # may be referenced without the 'ceres' path prefix.
    target_include_directories(${NAME}_test
      PRIVATE ${Ceres_SOURCE_DIR}/internal/ceres)

    # Some tests include direct references/includes of private dependency
    # headers which are not propagated via the ceres targets, so link them
    # explicitly.
    target_link_libraries(${NAME}_test PRIVATE test_util ceres_static
      ${CERES_LIBRARY_PRIVATE_DEPENDENCIES} GTest::gmock_main)

    add_test(NAME ${NAME}_test COMMAND ${NAME}_test)
  endfunction (CERES_TEST)

  ceres_test(accurate_norm)

  # The compensated arithmetic of AccurateNorm must survive optimizations that
  # reassociate floating-point operations. Compiling its tests a second time
  # with such optimizations checks that. Finite math is excluded because it
  # rules out the infinities and NaNs the tests pass. Without optimization, the
  # compiler applies none of these simplifications and the test passes
  # regardless of the protection. Hence, the test runs in optimized
  # configurations only.
  set(_Ceres_OPTIMIZED_CONFIGURATIONS RELEASE RELWITHDEBINFO MINSIZEREL)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _Ceres_BUILD_TYPE)
  get_property(_Ceres_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)

  if (_Ceres_MULTI_CONFIG OR _Ceres_BUILD_TYPE IN_LIST
      _Ceres_OPTIMIZED_CONFIGURATIONS)
    add_executable(accurate_norm_fast_math_test accurate_norm_test.cc)
    target_link_libraries(accurate_norm_fast_math_test PRIVATE test_util
      GTest::gmock_main)

    if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      target_compile_options(accurate_norm_fast_math_test PRIVATE /fp:fast)

      if (CMAKE_CXX_COMPILER_ID STREQUAL Clang)
        target_compile_options(accurate_norm_fast_math_test PRIVATE
          /clang:-fno-finite-math-only)
      endif (CMAKE_CXX_COMPILER_ID STREQUAL Clang)
    else (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      target_compile_options(accurate_norm_fast_math_test PRIVATE -ffast-math
        -fno-finite-math-only)
    endif (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")

    # Multi-config generators select the configuration when running the tests.
    if (_Ceres_MULTI_CONFIG)
      add_test(NAME accurate_norm_fast_math_test
        COMMAND accurate_norm_fast_math_test
        CONFIGURATIONS Release RelWithDebInfo MinSizeRel)
    else (_Ceres_MULTI_CONFIG)
      add_test(NAME accurate_norm_fast_math_test
        COMMAND accurate_norm_fast_math_test)
    endif (_Ceres_MULTI_CONFIG)
  endif (_Ceres_MULTI_CONFIG OR _Ceres_BUILD_TYPE IN_LIST
    _Ceres_OPTIMIZED_CONFIGURATIONS)

  unset(_Ceres_MULTI_CONFIG)
  unset(_Ceres_BUILD_TYPE)
  unset(_Ceres_OPTIMIZED_CONFIGURATIONS)

  ceres_test(array_utils)
  ceres_test(array_selector)
  ceres_test(autodiff)
  ceres_test(autodiff_first_order_function)
  ceres_test(autodiff_cost_function)
  ceres_test(autodiff_manifold)
  ceres_test(block_jacobi_preconditioner)
  ceres_test(block_random_access_dense_matrix)
  ceres_test(block_random_access_diagonal_matrix)
  ceres_test(block_random_access_sparse_matrix)
  ceres_test(block_sparse_matrix)
  ceres_test(c_api)
  ceres_test(canonical_views_clustering)
  ceres_test(compressed_col_sparse_matrix_utils)
  ceres_test(compressed_row_sparse_matrix)
  ceres_test(concurrent_queue)
  ceres_test(conditioned_cost_function)
  ceres_test(conjugate_gradients_solver)
  ceres_test(corrector)
  ceres_test(coordinate_descent_minimizer)
  ceres_test(cost_function_to_functor)
  ceres_test(covariance)
  ceres_test(cubic_interpolation)
  ceres_test(cuda_dense_cholesky)
  ceres_test(cuda_dense_qr)
  ceres_test(cuda_kernels_vector_ops)
  ceres_test(cuda_sparse_matrix)
  ceres_test(cuda_vector)
  ceres_test(dense_linear_solver)
  ceres_test(dense_cholesky)
  ceres_test(dense_qr)
  ceres_test(dense_sparse_matrix)
  ceres_test(detect_structure)
  ceres_test(dogleg_strategy)
  ceres_test(dynamic_autodiff_cost_function)
  ceres_test(dynamic_compressed_row_sparse_matrix)
  ceres_test(dynamic_numeric_diff_cost_function)
  ceres_test(dynamic_sparse_normal_cholesky_solver)
  ceres_test(dynamic_sparsity)
  ceres_test(eigensparse)
  ceres_test(evaluation_callback)
  ceres_test(evaluator)
  ceres_test(gradient_checker)
  ceres_test(gradient_checking_cost_function)
  ceres_test(gradient_problem)
  ceres_test(gradient_problem_solver)
  ceres_test(graph)
  ceres_test(graph_algorithms)
  ceres_test(householder_vector)
  ceres_test(implicit_schur_complement)
  ceres_test(inner_product_computer)
  ceres_test(invert_psd_matrix)
  ceres_test(integer_sequence_algorithm)
  ceres_test(is_close)
  ceres_test(iterative_refiner)
  ceres_test(iterative_schur_complement_solver)
  ceres_test(jet)
  ceres_test(jet_traits)
  ceres_test(levenberg_marquardt_strategy)
  ceres_test(line_search_minimizer)
  ceres_test(line_search_preprocessor)
  ceres_test(loss_function)
  ceres_test(manifold)
  ceres_test(minimizer)
  ceres_test(mkl_sparse)
  ceres_test(normal_prior)
  ceres_test(numeric_diff_cost_function)
  ceres_test(numeric_diff_first_order_function)
  ceres_test(ordered_groups)
  ceres_test(parallel_for)
  ceres_test(parallel_utils)
  ceres_test(parameter_block)
  ceres_test(parameter_block_ordering)
  ceres_test(parameter_dims)
  ceres_test(partitioned_matrix_view)
  ceres_test(polynomial)
  ceres_test(power_series_expansion_preconditioner)
  ceres_test(problem)
  ceres_test(program)
  ceres_test(reorder_program)
  ceres_test(residual_block)
  ceres_test(residual_block_utils)
  ceres_test(rotation)
  ceres_test(schur_complement_solver)
  ceres_test(schur_eliminator)
  ceres_test(single_linkage_clustering)
  ceres_test(small_blas)
  ceres_test(solver)
  ceres_test(sparse_cholesky)
  ceres_test(sparse_normal_cholesky_solver)
  ceres_test(subset_preconditioner)
  ceres_test(suitesparse)
  ceres_test(system)
  ceres_test(test_util)
  ceres_test(tiny_solver)
  ceres_test(tiny_solver_autodiff_function)
  ceres_test(tiny_solver_cost_function_adapter)
  ceres_test(thread_pool)
  ceres_test(triplet_sparse_matrix)
  ceres_test(trust_region_minimizer)
  ceres_test(trust_region_preprocessor)
  ceres_test(visibility)
  ceres_test(visibility_based_preconditioner)

  add_subdirectory(generated_bundle_adjustment_tests)

endif (BUILD_TESTING)

function(add_dependencies_to_benchmark BENCHMARK_TARGET)
  target_include_directories(${BENCHMARK_TARGET}
    PRIVATE ${Ceres_SOURCE_DIR}/internal)
  # Benchmarks include direct references/includes of private
  # dependency headers which are not propagated via the ceres targets,
  # so link them explicitly.
  target_link_libraries(${BENCHMARK_TARGET}
    PRIVATE ceres_static benchmark::benchmark
            ${CERES_LIBRARY_PRIVATE_DEPENDENCIES})
  if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Honor EIGEN_STRONG_INLINE across deep Jet/Eigen expression templates and
    # disable MachineOutliner so hot inner loops are not outlined into calls.
    target_compile_options(${BENCHMARK_TARGET} PRIVATE
      "-mllvm" "-inlinehint-threshold=1000000" "-mno-outline")
  endif()
endfunction()

if (_Ceres_FEATURE_BENCHMARKS)
  add_executable(evaluation_benchmark evaluation_benchmark.cc)
  add_dependencies_to_benchmark(evaluation_benchmark)

  add_executable(small_blas_gemv_benchmark small_blas_gemv_benchmark.cc)
  add_dependencies_to_benchmark(small_blas_gemv_benchmark)

  add_executable(small_blas_gemm_benchmark small_blas_gemm_benchmark.cc)
  add_dependencies_to_benchmark(small_blas_gemm_benchmark)

  add_executable(invert_psd_matrix_benchmark invert_psd_matrix_benchmark.cc)
  add_dependencies_to_benchmark(invert_psd_matrix_benchmark)

  add_executable(schur_eliminator_benchmark schur_eliminator_benchmark.cc)
  add_dependencies_to_benchmark(schur_eliminator_benchmark)

  add_executable(jet_operator_benchmark jet_operator_benchmark.cc)
  add_dependencies_to_benchmark(jet_operator_benchmark)

  add_executable(dense_linear_solver_benchmark dense_linear_solver_benchmark.cc)
  add_dependencies_to_benchmark(dense_linear_solver_benchmark)

  add_executable(spmv_benchmark spmv_benchmark.cc)
  add_dependencies_to_benchmark(spmv_benchmark)

  add_executable(parallel_vector_operations_benchmark parallel_vector_operations_benchmark.cc)
  add_dependencies_to_benchmark(parallel_vector_operations_benchmark)

  add_executable(parallel_for_benchmark parallel_for_benchmark.cc)
  add_dependencies_to_benchmark(parallel_for_benchmark)

  add_executable(block_jacobi_preconditioner_benchmark
    block_jacobi_preconditioner_benchmark.cc)
  add_dependencies_to_benchmark(block_jacobi_preconditioner_benchmark)

  add_executable(autodiff_manifold_benchmark autodiff_manifold_benchmark.cc)
  add_dependencies_to_benchmark(autodiff_manifold_benchmark)

  add_executable(cost_function_differentiation_benchmark
    cost_function_differentiation_benchmark.cc)
  add_dependencies_to_benchmark(cost_function_differentiation_benchmark)

  add_executable(first_order_function_differentiation_benchmark
    first_order_function_differentiation_benchmark.cc)
  add_dependencies_to_benchmark(first_order_function_differentiation_benchmark)

  add_executable(covariance_benchmark covariance_benchmark.cc)
  add_dependencies_to_benchmark(covariance_benchmark)
endif (_Ceres_FEATURE_BENCHMARKS)
