# Ceres Solver - A fast non-linear least squares minimizer
# Copyright 2018 Google Inc. All rights reserved.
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
# Author: mierle@gmail.com (Keir Mierle)



load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_test")

EXAMPLE_DEPS = [
    "//:ceres",
    "@eigen//:eigen",
    "@abseil-cpp//absl/log",
    "@abseil-cpp//absl/flags:parse",
    "@abseil-cpp//absl/flags:flag",
    "@abseil-cpp//absl/time",
    "@abseil-cpp//absl/log:check",
    "@abseil-cpp//absl/log:initialize",
    "@abseil-cpp//absl/strings",
]

cc_binary(
    name = "bundle_adjuster",
    srcs = [
        "bal_problem.cc",
        "bal_problem.h",
        "bundle_adjuster.cc",
        "snavely_reprojection_error.h",
    ],
    deps = EXAMPLE_DEPS,
)

cc_test(
    name = "bal_problem_test",
    timeout = "short",
    srcs = [
        "bal_problem.cc",
        "bal_problem.h",
        "bal_problem_test.cc",
    ],
    copts = [
        "-DCERES_TEST_DATA_DIR=\\\"data\\\"",
    ],
    data = ["//:data/problem-16-22106-pre.txt"],
    deps = EXAMPLE_DEPS + [
        "@googletest//:gtest_main",
    ],
)

cc_binary(
    name = "curve_fitting_c",
    srcs = [
        "curve_fitting.c",
    ],
    deps = EXAMPLE_DEPS,
)

cc_binary(
    name = "denoising",
    srcs = [
        "denoising.cc",
        "fields_of_experts.cc",
        "fields_of_experts.h",
        "pgm_image.h",
    ],
    deps = EXAMPLE_DEPS,
)

cc_binary(
    name = "robot_pose_mle",
    srcs = [
        "robot_pose_mle.cc",
    ],
    deps = EXAMPLE_DEPS,
)

cc_binary(
    name = "pose_graph_2d",
    srcs = [
        "slam/common/read_g2o.h",
        "slam/common/sqrt_information.h",
        "slam/pose_graph_2d/chordal_initialization.h",
        "slam/pose_graph_2d/pose_graph_2d.cc",
        "slam/pose_graph_2d/pose_graph_2d_error_term.h",
        "slam/pose_graph_2d/rotation_matrix_2d.h",
        "slam/pose_graph_2d/types.h",
        "slam/pose_graph_2d/unit_complex_manifold.h",
    ],
    includes = ["slam"],
    deps = EXAMPLE_DEPS,
)

cc_test(
    name = "sqrt_information_test",
    timeout = "short",
    srcs = [
        "slam/common/sqrt_information.h",
        "slam/common/sqrt_information_test.cc",
    ],
    includes = ["slam"],
    deps = EXAMPLE_DEPS + [
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "pose_graph_2d_error_term_test",
    timeout = "short",
    srcs = [
        "slam/pose_graph_2d/pose_graph_2d_error_term.h",
        "slam/pose_graph_2d/pose_graph_2d_error_term_test.cc",
        "slam/pose_graph_2d/rotation_matrix_2d.h",
    ],
    deps = EXAMPLE_DEPS + [
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "unit_complex_manifold_test",
    timeout = "short",
    srcs = [
        "slam/pose_graph_2d/rotation_matrix_2d.h",
        "slam/pose_graph_2d/unit_complex_manifold.h",
        "slam/pose_graph_2d/unit_complex_manifold_test.cc",
    ],
    deps = EXAMPLE_DEPS + [
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "chordal_initialization_test",
    timeout = "short",
    srcs = [
        "slam/common/sqrt_information.h",
        "slam/pose_graph_2d/chordal_initialization.h",
        "slam/pose_graph_2d/chordal_initialization_test.cc",
        "slam/pose_graph_2d/rotation_matrix_2d.h",
        "slam/pose_graph_2d/types.h",
    ],
    includes = ["slam"],
    deps = EXAMPLE_DEPS + [
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "pose_graph_2d_types_test",
    timeout = "short",
    srcs = [
        "slam/pose_graph_2d/types.h",
        "slam/pose_graph_2d/types_test.cc",
    ],
    deps = EXAMPLE_DEPS + [
        "@googletest//:gtest_main",
    ],
)

cc_binary(
    name = "pose_graph_3d",
    srcs = [
        "slam/common/read_g2o.h",
        "slam/common/sqrt_information.h",
        "slam/pose_graph_3d/pose_graph_3d.cc",
        "slam/pose_graph_3d/pose_graph_3d_error_term.h",
        "slam/pose_graph_3d/types.h",
    ],
    includes = ["slam"],
    deps = EXAMPLE_DEPS,
)

[cc_binary(
    name = example,
    srcs = [example + ".cc"],
    deps = EXAMPLE_DEPS,
) for example in [
    "bicubic_interpolation",
    "bicubic_interpolation_analytic",
    "circle_fit",
    "curve_fitting",
    "ellipse_approximation",
    "evaluation_callback_example",
    "helloworld",
    "helloworld_analytic_diff",
    "helloworld_numeric_diff",
    "iteration_callback_example",
    "libmv_bundle_adjuster",
    "libmv_homography",
    "more_garbow_hillstrom",
    "nist",
    "powell",
    "robust_curve_fitting",
    "rosenbrock",
    "rosenbrock_analytic_diff",
    "rosenbrock_numeric_diff",
    "sampled_function/sampled_function",
    "simple_bundle_adjuster",
]]
