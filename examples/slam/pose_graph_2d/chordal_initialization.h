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

#ifndef CERES_EXAMPLES_POSE_GRAPH_2D_CHORDAL_INITIALIZATION_H_
#define CERES_EXAMPLES_POSE_GRAPH_2D_CHORDAL_INITIALIZATION_H_

#include <cmath>
#include <iterator>
#include <map>
#include <vector>

#include "Eigen/Core"
#include "Eigen/Geometry"
#include "Eigen/SparseCholesky"
#include "Eigen/SparseCore"
#include "common/sqrt_information.h"
#include "types.h"

namespace ceres::examples {
namespace chordal_initialization_internal {

// The linear least squares problem min |A x - b|^2 over the 2-vectors of all
// poses but the first, whose 2-vector is fixed.
class LinearProblem {
 public:
  LinearProblem(int num_poses, int num_constraints)
      : num_unknowns_(2 * (num_poses - 1)),
        rhs_(Eigen::VectorXd::Zero(2 * num_constraints)) {}

  // Adds block * x_pose to the two rows of the constraint, or moves it to the
  // right-hand side for the first pose, whose 2-vector is fixed.
  void Add(int constraint,
           int pose,
           const Eigen::Matrix2d& block,
           const Eigen::Vector2d& fixed) {
    const int row = 2 * constraint;
    if (pose == 0) {
      rhs_.segment<2>(row) -= block * fixed;
      return;
    }
    const int column = 2 * (pose - 1);
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        triplets_.emplace_back(row + i, column + j, block(i, j));
      }
    }
  }

  // Adds the value to the right-hand side of the two rows of the constraint.
  void AddRhs(int constraint, const Eigen::Vector2d& value) {
    rhs_.segment<2>(2 * constraint) += value;
  }

  // Computes the 2-vectors of all poses but the first, stacked in order.
  // Returns false if the factorization of the normal equations fails.
  bool Solve(Eigen::VectorXd* solution) const {
    Eigen::SparseMatrix<double> matrix(rhs_.size(), num_unknowns_);
    matrix.setFromTriplets(triplets_.begin(), triplets_.end());
    const Eigen::SparseMatrix<double> normal = matrix.transpose() * matrix;
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(normal);
    if (solver.info() != Eigen::Success) {
      return false;
    }
    *solution = solver.solve(matrix.transpose() * rhs_);
    return true;
  }

 private:
  int num_unknowns_;
  Eigen::VectorXd rhs_;
  std::vector<Eigen::Triplet<double>> triplets_;
};

}  // namespace chordal_initialization_internal

// Replaces all poses but the first by an estimate computed from the
// constraints alone, which needs no initial guess.
//
// The orientations z, written as unit complex numbers [cos(yaw), sin(yaw)],
// minimize the linear least squares cost
//
//   sum information(2, 2) * |z_b - z_a * \hat{z_ab}|^2
//
// over all complex numbers, and are then projected onto the unit circle. With
// these orientations fixed, the positions minimize the linear least squares
// cost
//
//   sum |S * (r_a^T * (p_b - p_a) - \hat{p_ab})|^2
//
// where S is the square root of the position block of the information matrix.
//
// Returns false and leaves the poses unchanged if the constraints do not
// connect every pose to the first one or do not determine the estimate.
inline bool InitializeChordally(const std::vector<Constraint2d>& constraints,
                                std::map<int, Pose2d>* poses) {
  using chordal_initialization_internal::LinearProblem;
  // The first pose is fixed, so fewer poses leave nothing to estimate.
  if (poses->size() < 2) {
    return true;
  }
  std::map<int, int> index;
  for (const auto& [id, pose] : *poses) {
    index.emplace(id, static_cast<int>(index.size()));
  }
  const int num_poses = static_cast<int>(poses->size());
  const int num_constraints = static_cast<int>(constraints.size());
  const Pose2d& first = poses->begin()->second;
  const Eigen::Vector2d first_rotation(std::cos(first.yaw_radians),
                                       std::sin(first.yaw_radians));
  const Eigen::Vector2d first_position(first.x, first.y);

  LinearProblem rotations(num_poses, num_constraints);
  for (int i = 0; i < num_constraints; ++i) {
    const Constraint2d& constraint = constraints[i];
    const double weight = std::sqrt(constraint.information(2, 2));
    // Multiplying z_a by \hat{z_ab} rotates it by the measured yaw.
    const Eigen::Matrix2d rotation_ab =
        Eigen::Rotation2Dd(constraint.yaw_radians).toRotationMatrix();
    rotations.Add(i,
                  index.at(constraint.id_end),
                  weight * Eigen::Matrix2d::Identity(),
                  first_rotation);
    rotations.Add(i,
                  index.at(constraint.id_begin),
                  -weight * rotation_ab,
                  first_rotation);
  }
  Eigen::VectorXd z;
  if (!rotations.Solve(&z)) {
    return false;
  }

  // Projecting z onto the unit circle keeps only its angle.
  std::vector<double> yaws(num_poses, first.yaw_radians);
  for (int i = 1; i < num_poses; ++i) {
    yaws[i] = std::atan2(z(2 * i - 1), z(2 * (i - 1)));
  }

  LinearProblem positions(num_poses, num_constraints);
  for (int i = 0; i < num_constraints; ++i) {
    const Constraint2d& constraint = constraints[i];
    const Eigen::Matrix2d sqrt_information = SqrtInformation(
        Eigen::Matrix2d(constraint.information.topLeftCorner<2, 2>()));
    const int a = index.at(constraint.id_begin);
    const Eigen::Matrix2d block =
        sqrt_information *
        Eigen::Rotation2Dd(yaws[a]).toRotationMatrix().transpose();
    positions.Add(i, index.at(constraint.id_end), block, first_position);
    positions.Add(i, a, -block, first_position);
    positions.AddRhs(
        i, sqrt_information * Eigen::Vector2d(constraint.x, constraint.y));
  }
  Eigen::VectorXd p;
  if (!positions.Solve(&p)) {
    return false;
  }

  for (auto pose = std::next(poses->begin()); pose != poses->end(); ++pose) {
    const int i = index.at(pose->first);
    pose->second.x = p(2 * (i - 1));
    pose->second.y = p(2 * i - 1);
    pose->second.yaw_radians = yaws[i];
  }
  return true;
}

}  // namespace ceres::examples

#endif  // CERES_EXAMPLES_POSE_GRAPH_2D_CHORDAL_INITIALIZATION_H_
