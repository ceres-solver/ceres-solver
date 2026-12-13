// Ceres Solver - A fast non-linear least squares minimizer
// Copyright 2026 Google Inc. All rights reserved.
// http://ceres-solver.org/
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
// * Neither the name of Google Inc. nor the names of its contributors may be
//   used to endorse or promote products derived from this software without
//   specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Author: sergiu.deitsch@gmail.com (Sergiu Deitsch)

#ifndef CERES_EXAMPLES_POSE_GRAPH_2D_UNIT_COMPLEX_MANIFOLD_H_
#define CERES_EXAMPLES_POSE_GRAPH_2D_UNIT_COMPLEX_MANIFOLD_H_

#include <cmath>

#include "Eigen/Core"
#include "ceres/autodiff_manifold.h"
#include "ceres/manifold.h"
#include "rotation_matrix_2d.h"

namespace ceres::examples {

// The circle of planar rotations z = [cos(yaw), sin(yaw)] whose tangent
// coordinate is the change of the yaw in radians.
//
// TODO(sergiud): Once Ceres provides ceres::Complex in ceres/complex.h,
// replace the rotation matrices with complex products: write Plus as
// x * polar(1, delta) divided by its modulus and Minus as arg(conj(x) * y),
// compute the position error of PoseGraph2dErrorTerm as conj(z_a) * (p_b - p_a)
// - p_ab and its rotation error as conj(z_ab) * conj(z_a) * z_b, and remove
// rotation_matrix_2d.h.
class UnitComplexManifold {
 public:
  // Rotates x by delta radians, which multiplies it by exp(i delta), and
  // projects the product onto the unit circle. Without the projection, the
  // rounding errors of each step accumulate in the modulus.
  template <typename T>
  bool Plus(const T* x, const T* delta, T* x_plus_delta) const {
    using std::cos;
    using std::hypot;
    using std::sin;

    const Eigen::Matrix<T, 2, 1> exp_i_delta(cos(*delta), sin(*delta));
    const Eigen::Matrix<T, 2, 1> product = RotationMatrix2D(x) * exp_i_delta;
    Eigen::Map<Eigen::Matrix<T, 2, 1>> result(x_plus_delta);
    result = product / hypot(product.x(), product.y());
    return true;
  }

  // Returns the yaw of conj(x) y in [-pi, pi], which is the rotation by the
  // smaller angle that takes x to y.
  template <typename T>
  bool Minus(const T* y, const T* x, T* y_minus_x) const {
    using std::atan2;

    const Eigen::Matrix<T, 2, 1> conj_x_y =
        RotationMatrix2D(x).transpose() *
        Eigen::Map<const Eigen::Matrix<T, 2, 1>>(y);
    *y_minus_x = atan2(conj_x_y.y(), conj_x_y.x());
    return true;
  }

  static ceres::Manifold* Create() {
    return new ceres::AutoDiffManifold<UnitComplexManifold, 2, 1>;
  }
};

}  // namespace ceres::examples

#endif  // CERES_EXAMPLES_POSE_GRAPH_2D_UNIT_COMPLEX_MANIFOLD_H_
