# Ceres Solver - A fast non-linear least squares minimizer
# Copyright 2023 Google Inc. All rights reserved.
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
# Author: vitus@google.com (Michael Vitus)

add_executable(pose_graph_2d
  chordal_initialization.h
  pose_graph_2d.cc
  pose_graph_2d_error_term.h
  rotation_matrix_2d.h
  types.h
  unit_complex_manifold.h)
target_include_directories(pose_graph_2d PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(pose_graph_2d PRIVATE absl::flags absl::flags_parse absl::log absl::check absl::log_initialize Ceres::ceres)

if (BUILD_TESTING)
  add_executable(chordal_initialization_test
    chordal_initialization.h
    chordal_initialization_test.cc
    rotation_matrix_2d.h
    types.h)
  target_include_directories(chordal_initialization_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/..")
  target_link_libraries(chordal_initialization_test PRIVATE
    Ceres::ceres
    GTest::gmock_main)
  add_test(NAME chordal_initialization_test
    COMMAND chordal_initialization_test)

  add_executable(pose_graph_2d_error_term_test
    pose_graph_2d_error_term.h
    pose_graph_2d_error_term_test.cc
    rotation_matrix_2d.h)
  target_link_libraries(pose_graph_2d_error_term_test PRIVATE
    Ceres::ceres
    GTest::gmock_main)
  add_test(NAME pose_graph_2d_error_term_test
    COMMAND pose_graph_2d_error_term_test)

  add_executable(unit_complex_manifold_test
    rotation_matrix_2d.h
    unit_complex_manifold.h
    unit_complex_manifold_test.cc)
  target_link_libraries(unit_complex_manifold_test PRIVATE
    Ceres::ceres
    GTest::gmock_main)
  add_test(NAME unit_complex_manifold_test COMMAND unit_complex_manifold_test)

  add_executable(pose_graph_2d_types_test
    types.h
    types_test.cc)
  target_link_libraries(pose_graph_2d_types_test PRIVATE
    Ceres::ceres
    GTest::gmock_main)
  add_test(NAME pose_graph_2d_types_test COMMAND pose_graph_2d_types_test)
endif (BUILD_TESTING)
