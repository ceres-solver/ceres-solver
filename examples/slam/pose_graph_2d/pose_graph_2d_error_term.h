// Ceres Solver - A fast non-linear least squares minimizer
// Copyright 2024 Google Inc. All rights reserved.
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
// Author: vitus@google.com (Michael Vitus)
//
// Cost function for a 2D pose graph formulation.

#ifndef CERES_EXAMPLES_POSE_GRAPH_2D_POSE_GRAPH_2D_ERROR_TERM_H_
#define CERES_EXAMPLES_POSE_GRAPH_2D_POSE_GRAPH_2D_ERROR_TERM_H_

#include "Eigen/Core"
#include "ceres/autodiff_cost_function.h"
#include "rotation_matrix_2d.h"

namespace ceres::examples {

// Computes the error term for two poses that have a relative pose measurement
// between them. Let the hat variables be the measurement and let each
// orientation be the unit complex number z = [cos(yaw), sin(yaw)]. With the
// rotation error w = conj(\hat{z_ab}) * conj(z_a) * z_b = exp(i delta), where
// delta is the yaw error, the residuals are
//
// residual = [ S * [ r_a^T * (p_b - p_a) - \hat{p_ab} ] ]
//            [     [ Im(w)                           ] ]
//            [ sqrt(kappa) * (1 - Re(w))               ]
//
// where r_a is the rotation matrix of z_a, S the square root of the information
// matrix with S^T S = information, and kappa = information(2, 2) its yaw entry.
//
// The yaw part of 0.5 * |residual|^2 is kappa * (1 - cos(delta)), the negative
// log-likelihood of the von Mises distribution with concentration kappa up to
// a constant, which agrees with a Gaussian of variance 1 / kappa to second
// order in delta. The residuals are smooth and periodic in the yaws, so neither
// the yaw error nor the orientations need to be normalized to [-pi, pi).
class PoseGraph2dErrorTerm {
 public:
  PoseGraph2dErrorTerm(double x_ab,
                       double y_ab,
                       const Eigen::Vector2d& rotation_ab,
                       const Eigen::Matrix3d& sqrt_information)
      : p_ab_(x_ab, y_ab),
        rotation_ab_transpose_(
            RotationMatrix2D(rotation_ab.data()).transpose()),
        sqrt_information_(sqrt_information),
        sqrt_yaw_information_(sqrt_information.col(2).norm()) {}

  template <typename T>
  bool operator()(const T* const x_a,
                  const T* const y_a,
                  const T* const rotation_a,
                  const T* const x_b,
                  const T* const y_b,
                  const T* const rotation_b,
                  T* residuals_ptr) const {
    const Eigen::Matrix<T, 2, 1> p_a(*x_a, *y_a);
    const Eigen::Matrix<T, 2, 1> p_b(*x_b, *y_b);
    const Eigen::Map<const Eigen::Matrix<T, 2, 1>> z_b(rotation_b);
    const Eigen::Matrix<T, 2, 2> r_a_transpose =
        RotationMatrix2D(rotation_a).transpose();
    const Eigen::Matrix<T, 2, 1> rotation_error =
        rotation_ab_transpose_.cast<T>() * (r_a_transpose * z_b);

    Eigen::Matrix<T, 3, 1> error;
    error.template head<2>() = r_a_transpose * (p_b - p_a) - p_ab_.cast<T>();
    error(2) = rotation_error.y();

    Eigen::Map<Eigen::Matrix<T, kNumResiduals, 1>> residuals(residuals_ptr);
    residuals.template head<3>() = sqrt_information_.template cast<T>() * error;
    residuals(3) = sqrt_yaw_information_ * (T(1) - rotation_error.x());

    return true;
  }

  static ceres::CostFunction* Create(double x_ab,
                                     double y_ab,
                                     const Eigen::Vector2d& rotation_ab,
                                     const Eigen::Matrix3d& sqrt_information) {
    return new ceres::AutoDiffCostFunction<PoseGraph2dErrorTerm,
                                           kNumResiduals,
                                           1,
                                           1,
                                           2,
                                           1,
                                           1,
                                           2>(
        x_ab, y_ab, rotation_ab, sqrt_information);
  }

  static constexpr int kNumResiduals = 4;

 private:
  // The position of B relative to A in the A frame.
  const Eigen::Vector2d p_ab_;
  // The transposed rotation matrix of the orientation of frame B relative to
  // frame A.
  const Eigen::Matrix2d rotation_ab_transpose_;
  // The square root of the information matrix of the measurement.
  const Eigen::Matrix3d sqrt_information_;
  // The square root of the yaw entry of the information matrix.
  const double sqrt_yaw_information_;
};

}  // namespace ceres::examples

#endif  // CERES_EXAMPLES_POSE_GRAPH_2D_POSE_GRAPH_2D_ERROR_TERM_H_
