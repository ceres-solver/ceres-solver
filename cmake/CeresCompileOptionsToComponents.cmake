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
# Authors: alexs.mac@gmail.com (Alex Stewart)
#

# Convert the Ceres compile options specified by: CURRENT_CERES_COMPILE_OPTIONS
# into the corresponding list of Ceres components (names), which may be used in:
# find_package(Ceres COMPONENTS <XXX>).
function(ceres_compile_options_to_components CURRENT_CERES_COMPILE_OPTIONS CERES_COMPONENTS_VAR)
  # To enable users to specify that they want *a* sparse linear algebra backend
  # without having to specify explicitly which one, for each sparse library we
  # add the 'meta-module': SparseLinearAlgebraLibrary in addition to their own
  # module name.
  set(COMPONENTS)
  if (CERES_USE_EIGEN_SPARSE IN_LIST CURRENT_CERES_COMPILE_OPTIONS)
    list(APPEND COMPONENTS EigenSparse SparseLinearAlgebraLibrary)
  endif()
  if (NOT CERES_NO_LAPACK IN_LIST CURRENT_CERES_COMPILE_OPTIONS)
    list(APPEND COMPONENTS LAPACK)
  endif()
  if (NOT CERES_NO_SUITESPARSE IN_LIST CURRENT_CERES_COMPILE_OPTIONS)
    list(APPEND COMPONENTS SuiteSparse SparseLinearAlgebraLibrary)
  endif()
  if (NOT CERES_NO_MKL IN_LIST CURRENT_CERES_COMPILE_OPTIONS)
    list(APPEND COMPONENTS MKL SparseLinearAlgebraLibrary)
  endif()
  if (NOT CERES_NO_ACCELERATE_SPARSE IN_LIST CURRENT_CERES_COMPILE_OPTIONS)
    list(APPEND COMPONENTS AccelerateSparse SparseLinearAlgebraLibrary)
  endif()
  if (NOT CERES_NO_CUDA IN_LIST CURRENT_CERES_COMPILE_OPTIONS)
    list(APPEND COMPONENTS CUDA)
  endif()
  if (NOT CERES_NO_CUDSS IN_LIST CURRENT_CERES_COMPILE_OPTIONS)
    list(APPEND COMPONENTS cuDSS SparseLinearAlgebraLibrary)
  endif()
  if (NOT CERES_RESTRICT_SCHUR_SPECIALIZATION IN_LIST CURRENT_CERES_COMPILE_OPTIONS)
    list(APPEND COMPONENTS SchurSpecializations)
  endif()
  # Multithreading is always available.
  list(APPEND COMPONENTS Multithreading)
  # Remove duplicates of SparseLinearAlgebraLibrary if multiple sparse backends
  # are present.
  list(REMOVE_DUPLICATES COMPONENTS)
  set(${CERES_COMPONENTS_VAR} "${COMPONENTS}" PARENT_SCOPE)
endfunction()
