// Ceres Solver - A fast non-linear least squares minimizer
// Copyright 2023 Google Inc. All rights reserved.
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
// Author: sameeragarwal@google.com (Sameer Agarwal)

#include "ceres/autodiff_first_order_function.h"

#include <memory>
#include <type_traits>
#include <vector>

#include "ceres/array_utils.h"
#include "ceres/first_order_function.h"
#include "ceres/types.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres {
namespace internal {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

class QuadraticCostFunctor {
 public:
  explicit QuadraticCostFunctor(double a) : a_(a) {}
  template <typename T>
  bool operator()(const T* const x, T* cost) const {
    cost[0] = x[0] * x[1] + x[2] * x[3] - a_;
    return true;
  }

 private:
  double a_;
};

TEST(AutoDiffFirstOrderFunction, BilinearDifferentiationTest) {
  std::unique_ptr<FirstOrderFunction> function =
      std::make_unique<AutoDiffFirstOrderFunction<QuadraticCostFunctor, 4>>(
          1.0);

  double parameters[4] = {1.0, 2.0, 3.0, 4.0};
  double gradient[4];
  double cost;

  ASSERT_TRUE(function->Evaluate(parameters, &cost, nullptr));
  EXPECT_EQ(cost, 13.0);

  cost = -1.0;
  ASSERT_TRUE(function->Evaluate(parameters, &cost, gradient));
  EXPECT_EQ(cost, 13.0);
  EXPECT_THAT(
      gradient,
      ElementsAre(parameters[1], parameters[0], parameters[3], parameters[2]));
}

TEST(AutoDiffFirstOrderFunction, OwnershipTest) {
  QuadraticCostFunctor functor(1.0);
  {
    AutoDiffFirstOrderFunction<QuadraticCostFunctor, 4> function(
        &functor, DO_NOT_TAKE_OWNERSHIP);
    double parameters[4] = {1.0, 2.0, 3.0, 4.0};
    double cost;
    ASSERT_TRUE(function.Evaluate(parameters, &cost, nullptr));
    EXPECT_EQ(cost, 13.0);
  }
  // If ownership was taken, this would be a use-after-free or double-free
  // (though here it's on stack, so it would just be wrong).
  // The test is that it doesn't crash during destruction of 'function'.
}

// Computes sum_i (i + 1) x_i x_{(i + 1) mod n}, whose partial derivative with
// respect to x_k is (k + 1) x_{(k + 1) mod n} + ((k - 1) mod n + 1) x_{(k - 1)
// mod n}.
class CyclicBilinearFunctor {
 public:
  explicit CyclicBilinearFunctor(int num_parameters)
      : num_parameters_(num_parameters) {}

  template <typename T>
  bool operator()(const T* const x, T* cost) const {
    *cost = T(0.0);
    for (int i = 0; i < num_parameters_; ++i) {
      *cost += T(i + 1) * x[i] * x[(i + 1) % num_parameters_];
    }
    return true;
  }

 private:
  int num_parameters_;
};

class AutoDiffFirstOrderFunctionDynamicTest
    : public ::testing::TestWithParam<int> {};

TEST_P(AutoDiffFirstOrderFunctionDynamicTest, EvaluatesCostAndGradient) {
  const int num_parameters = GetParam();
  AutoDiffFirstOrderFunction<CyclicBilinearFunctor, DYNAMIC> function(
      std::make_unique<CyclicBilinearFunctor>(num_parameters), num_parameters);
  EXPECT_EQ(function.NumParameters(), num_parameters);

  std::vector<double> parameters(num_parameters);
  double expected_cost = 0.0;
  for (int i = 0; i < num_parameters; ++i) {
    parameters[i] = i + 1;
  }
  std::vector<double> expected_gradient(num_parameters);
  for (int k = 0; k < num_parameters; ++k) {
    const int next = (k + 1) % num_parameters;
    const int previous = (k + num_parameters - 1) % num_parameters;
    expected_cost += (k + 1) * parameters[k] * parameters[next];
    expected_gradient[k] =
        (k + 1) * parameters[next] + (previous + 1) * parameters[previous];
  }

  double cost = -1.0;
  ASSERT_TRUE(function.Evaluate(parameters.data(), &cost, nullptr));
  EXPECT_EQ(cost, expected_cost);

  cost = -1.0;
  std::vector<double> gradient(num_parameters, -1.0);
  ASSERT_TRUE(function.Evaluate(parameters.data(), &cost, gradient.data()));
  EXPECT_EQ(cost, expected_cost);
  EXPECT_THAT(gradient, ElementsAreArray(expected_gradient));
}

// The sizes cover fewer parameters than the default stride of 4, exact
// multiples of it and sizes that leave a partial last pass.
INSTANTIATE_TEST_SUITE_P(Sizes,
                         AutoDiffFirstOrderFunctionDynamicTest,
                         ::testing::Values(1, 3, 4, 5, 8, 9));

TEST(AutoDiffFirstOrderFunction, DynamicGradientMatchesStatic) {
  constexpr int kNumParameters = 4;
  AutoDiffFirstOrderFunction<QuadraticCostFunctor, kNumParameters> fixed(1.0);
  AutoDiffFirstOrderFunction<QuadraticCostFunctor, DYNAMIC> dynamic(
      std::make_unique<QuadraticCostFunctor>(1.0), kNumParameters);

  double parameters[kNumParameters] = {1.0, 2.0, 3.0, 4.0};
  double fixed_gradient[kNumParameters];
  double dynamic_gradient[kNumParameters];
  double fixed_cost;
  double dynamic_cost;
  ASSERT_TRUE(fixed.Evaluate(parameters, &fixed_cost, fixed_gradient));
  ASSERT_TRUE(dynamic.Evaluate(parameters, &dynamic_cost, dynamic_gradient));
  EXPECT_EQ(dynamic_cost, fixed_cost);
  EXPECT_THAT(dynamic_gradient, ElementsAreArray(fixed_gradient));
}

TEST(AutoDiffFirstOrderFunction, DynamicNonDefaultStride) {
  constexpr int kNumParameters = 4;
  constexpr int kStride = 3;
  AutoDiffFirstOrderFunction<QuadraticCostFunctor, DYNAMIC, kStride> function(
      std::make_unique<QuadraticCostFunctor>(1.0), kNumParameters);

  double parameters[kNumParameters] = {1.0, 2.0, 3.0, 4.0};
  double gradient[kNumParameters];
  double cost = -1.0;
  ASSERT_TRUE(function.Evaluate(parameters, &cost, gradient));
  EXPECT_EQ(cost, 13.0);
  EXPECT_THAT(
      gradient,
      ElementsAre(parameters[1], parameters[0], parameters[3], parameters[2]));
}

class FailingFunctor {
 public:
  template <typename T>
  bool operator()(const T* const /*x*/, T* /*cost*/) const {
    return false;
  }
};

TEST(AutoDiffFirstOrderFunction, PropagatesFunctorFailure) {
  constexpr int kNumParameters = 5;
  AutoDiffFirstOrderFunction<FailingFunctor, kNumParameters> fixed;
  AutoDiffFirstOrderFunction<FailingFunctor, DYNAMIC> dynamic(
      std::make_unique<FailingFunctor>(), kNumParameters);

  double parameters[kNumParameters] = {1.0, 2.0, 3.0, 4.0, 5.0};
  double gradient[kNumParameters];
  double cost;
  EXPECT_FALSE(fixed.Evaluate(parameters, &cost, nullptr));
  EXPECT_FALSE(fixed.Evaluate(parameters, &cost, gradient));
  EXPECT_FALSE(dynamic.Evaluate(parameters, &cost, nullptr));
  EXPECT_FALSE(dynamic.Evaluate(parameters, &cost, gradient));
}

// Counts its destructions to show who owns it.
class DestructionCountingFunctor {
 public:
  explicit DestructionCountingFunctor(int* num_destructions)
      : num_destructions_(num_destructions) {}
  DestructionCountingFunctor(const DestructionCountingFunctor&) = delete;
  DestructionCountingFunctor& operator=(const DestructionCountingFunctor&) =
      delete;
  ~DestructionCountingFunctor() { ++*num_destructions_; }

  template <typename T>
  bool operator()(const T* const x, T* cost) const {
    *cost = x[0] * x[0];
    return true;
  }

 private:
  int* num_destructions_;
};

TEST(AutoDiffFirstOrderFunction, DynamicUniquePtrTakesOwnership) {
  constexpr int kNumParameters = 1;
  int num_destructions = 0;
  {
    AutoDiffFirstOrderFunction<DestructionCountingFunctor, DYNAMIC> function(
        std::make_unique<DestructionCountingFunctor>(&num_destructions),
        kNumParameters);
    EXPECT_EQ(num_destructions, 0);
  }
  EXPECT_EQ(num_destructions, 1);
}

TEST(AutoDiffFirstOrderFunction, DynamicPointerTakesOwnershipByDefault) {
  constexpr int kNumParameters = 1;
  int num_destructions = 0;
  {
    AutoDiffFirstOrderFunction<DestructionCountingFunctor, DYNAMIC> function(
        new DestructionCountingFunctor(&num_destructions), kNumParameters);
    EXPECT_EQ(num_destructions, 0);
  }
  EXPECT_EQ(num_destructions, 1);
}

TEST(AutoDiffFirstOrderFunction, DynamicPointerWithoutOwnershipKeepsFunctor) {
  constexpr int kNumParameters = 1;
  const double parameters[kNumParameters] = {3.0};
  int num_destructions = 0;
  DestructionCountingFunctor functor(&num_destructions);
  {
    AutoDiffFirstOrderFunction<DestructionCountingFunctor, DYNAMIC> function(
        &functor, kNumParameters, DO_NOT_TAKE_OWNERSHIP);
    double cost;
    double gradient[kNumParameters];
    ASSERT_TRUE(function.Evaluate(parameters, &cost, gradient));
    EXPECT_EQ(cost, 9.0);
    EXPECT_EQ(gradient[0], 6.0);
  }
  EXPECT_EQ(num_destructions, 0);
}

// With DYNAMIC, the number of parameters must be passed to the constructor, so
// the constructor forwarding its arguments to the functor must not apply.
static_assert(std::is_constructible_v<CyclicBilinearFunctor, int> &&
              !std::is_constructible_v<
                  AutoDiffFirstOrderFunction<CyclicBilinearFunctor, DYNAMIC>,
                  int>);

// The ownership of the pointer constructor must not convert to the number of
// parameters of the constructor taking a std::unique_ptr.
static_assert(!std::is_constructible_v<
              AutoDiffFirstOrderFunction<CyclicBilinearFunctor, DYNAMIC>,
              std::unique_ptr<CyclicBilinearFunctor>,
              Ownership>);

template <typename T>
void AcceptByCopyListInitialization(T /*value*/);

template <typename T, typename Functor, typename = void>
struct IsCopyListInitializableFromFunctorAndSize : std::false_type {};

template <typename T, typename Functor>
struct IsCopyListInitializableFromFunctorAndSize<
    T,
    Functor,
    std::void_t<decltype(AcceptByCopyListInitialization<T>(
        {std::declval<Functor>(), 1}))>> : std::true_type {};

// The constructors taking the number of parameters are explicit.
static_assert(std::is_constructible_v<
              AutoDiffFirstOrderFunction<CyclicBilinearFunctor, DYNAMIC>,
              std::unique_ptr<CyclicBilinearFunctor>,
              int>);
static_assert(!IsCopyListInitializableFromFunctorAndSize<
              AutoDiffFirstOrderFunction<CyclicBilinearFunctor, DYNAMIC>,
              std::unique_ptr<CyclicBilinearFunctor>>::value);
static_assert(std::is_constructible_v<
              AutoDiffFirstOrderFunction<CyclicBilinearFunctor, DYNAMIC>,
              CyclicBilinearFunctor*,
              int>);
static_assert(!IsCopyListInitializableFromFunctorAndSize<
              AutoDiffFirstOrderFunction<CyclicBilinearFunctor, DYNAMIC>,
              CyclicBilinearFunctor*>::value);

// A std::unique_ptr always transfers ownership, so the constructor taking one
// accepts no Ownership.
static_assert(!std::is_constructible_v<
              AutoDiffFirstOrderFunction<CyclicBilinearFunctor, DYNAMIC>,
              std::unique_ptr<CyclicBilinearFunctor>,
              int,
              Ownership>);

class PassCountingFunctor {
 public:
  explicit PassCountingFunctor(int* num_passes) : num_passes_(num_passes) {}

  template <typename T>
  bool operator()(const T* const x, T* cost) const {
    if constexpr (!std::is_same_v<T, double>) {
      ++*num_passes_;
    }
    *cost = x[0];
    return true;
  }

 private:
  int* num_passes_;
};

TEST(AutoDiffFirstOrderFunction, DynamicEvaluatesOncePerStride) {
  constexpr int kNumParameters = 7;
  constexpr int kStride = 3;
  // ceil(kNumParameters / kStride)
  constexpr int kExpectedNumPasses = 3;
  int num_passes = 0;
  AutoDiffFirstOrderFunction<PassCountingFunctor, DYNAMIC, kStride> function(
      std::make_unique<PassCountingFunctor>(&num_passes), kNumParameters);

  const std::vector<double> parameters(kNumParameters, 1.0);
  std::vector<double> gradient(kNumParameters);
  double cost = 0.0;
  ASSERT_TRUE(function.Evaluate(parameters.data(), &cost, gradient.data()));
  EXPECT_EQ(num_passes, kExpectedNumPasses);
}

TEST(AutoDiffFirstOrderFunction, DynamicEvaluatesFourPartialsPerPassByDefault) {
  // ceil(13 / 4) differs from ceil(13 / 3) and ceil(13 / 5), so the number of
  // passes reveals a different default.
  constexpr int kNumParameters = 13;
  constexpr int kExpectedNumPasses = 4;
  int num_passes = 0;
  AutoDiffFirstOrderFunction<PassCountingFunctor, DYNAMIC> function(
      std::make_unique<PassCountingFunctor>(&num_passes), kNumParameters);

  const std::vector<double> parameters(kNumParameters, 1.0);
  std::vector<double> gradient(kNumParameters);
  double cost = 0.0;
  ASSERT_TRUE(function.Evaluate(parameters.data(), &cost, gradient.data()));
  EXPECT_EQ(num_passes, kExpectedNumPasses);
}

TEST(AutoDiffFirstOrderFunction, DynamicRejectsNonPositiveNumParameters) {
  EXPECT_DEATH_IF_SUPPORTED(
      (AutoDiffFirstOrderFunction<QuadraticCostFunctor, DYNAMIC>(
          std::make_unique<QuadraticCostFunctor>(1.0), 0)),
      "num_parameters > 0");
}

TEST(AutoDiffFirstOrderFunction, StaticRejectsMismatchedNumParameters) {
  EXPECT_DEATH_IF_SUPPORTED(
      (AutoDiffFirstOrderFunction<QuadraticCostFunctor, 4>(
          std::make_unique<QuadraticCostFunctor>(1.0), 3)),
      "num_parameters == kNumParameters \\(3 vs. 4\\)");
}

}  // namespace internal
}  // namespace ceres
