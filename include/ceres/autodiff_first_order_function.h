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
// Author: sameeragarwal@google.com (Sameer Agarwal)

#ifndef CERES_PUBLIC_AUTODIFF_FIRST_ORDER_FUNCTION_H_
#define CERES_PUBLIC_AUTODIFF_FIRST_ORDER_FUNCTION_H_

#include <memory>
#include <type_traits>
#include <utility>

#include "Eigen/Core"
#include "absl/log/absl_check.h"
#include "ceres/dynamic_autodiff_cost_function.h"
#include "ceres/eigen.h"
#include "ceres/first_order_function.h"
#include "ceres/internal/array_selector.h"
#include "ceres/internal/autodiff.h"
#include "ceres/internal/variadic_evaluate.h"
#include "ceres/jet.h"
#include "ceres/types.h"

namespace ceres {

// Create FirstOrderFunctions as needed by the GradientProblem
// framework, with gradients computed via automatic
// differentiation. For more information on automatic differentiation,
// see the Wikipedia article at
// http://en.wikipedia.org/wiki/Automatic_differentiation
//
// To get an auto differentiated function, you must define a class
// with a templated operator() (a functor) that computes the cost
// function in terms of the template parameter T. The autodiff
// framework substitutes appropriate "Jet" objects for T in order to
// compute the derivative when necessary, but this is hidden, and you
// should write the function as if T were a scalar type (e.g. a
// double-precision floating point number).
//
// The function must write the computed value in the last argument
// (the only non-const one) and return true to indicate
// success.
//
// For example, consider a scalar error e = x'y - a, where both x and y are
// two-dimensional column vector parameters, the prime sign indicates
// transposition, and a is a constant.
//
// To write an auto-differentiable FirstOrderFunction for the above model, first
// define the object
//
//  class QuadraticCostFunctor {
//   public:
//    explicit QuadraticCostFunctor(double a) : a_(a) {}
//    template <typename T>
//    bool operator()(const T* const xy, T* cost) const {
//      const T* const x = xy;
//      const T* const y = xy + 2;
//      *cost = x[0] * y[0] + x[1] * y[1] - T(a_);
//      return true;
//    }
//
//   private:
//    double a_;
//  };
//
// Note that in the declaration of operator() the input parameters xy come
// first, and are passed as const pointers to arrays of T. The
// output is the last parameter.
//
// Then given this class definition, the auto differentiated FirstOrderFunction
// for it can be constructed as follows.
//
//    FirstOrderFunction* function =
//      new AutoDiffFirstOrderFunction<QuadraticCostFunctor, 4>(
//          std::make_unique<QuadraticCostFunctor>(1.0));
//
// In the instantiation above, the template parameters following
// "QuadraticCostFunctor", "4", describe the functor as computing a
// 1-dimensional output from a four dimensional vector.
//
// If the number of parameters is not known at compile time, pass DYNAMIC as
// the template argument and the number of parameters to the constructor:
//
//    auto function = std::make_unique<
//        AutoDiffFirstOrderFunction<QuadraticCostFunctor, DYNAMIC>>(
//            std::make_unique<QuadraticCostFunctor>(1.0), 4);
//
// The gradient is then computed in passes of Stride partial derivatives each,
// four by default, which evaluate the functor once per pass, as
// DynamicAutoDiffCostFunction does. Stride applies only to DYNAMIC, since a
// fixed number of parameters is differentiated in a single pass.
//
// WARNING: Since the functor will get instantiated with different types for
// T, you must convert from other numeric types to T before mixing
// computations with other variables of type T. In the example above, this is
// seen where instead of using a_ directly, a_ is wrapped with T(a_).

namespace internal {
// Partial derivatives per pass of AutoDiffFirstOrderFunction with DYNAMIC.
inline constexpr int kDefaultFirstOrderStride = 4;
}  // namespace internal

template <typename FirstOrderFunctor,
          int kNumParameters,
          int Stride = internal::kDefaultFirstOrderStride>
class AutoDiffFirstOrderFunction final : public FirstOrderFunction {
 public:
  // Takes ownership of functor by default.
  explicit AutoDiffFirstOrderFunction(
      std::unique_ptr<FirstOrderFunctor> functor)
      : AutoDiffFirstOrderFunction(
            std::move(functor), TAKE_OWNERSHIP, kNumParameters) {
    static_assert(kNumParameters != DYNAMIC,
                  "With DYNAMIC, pass the number of parameters to the "
                  "constructor.");
  }

  // Constructs the FirstOrderFunctor on the heap and takes ownership.
  template <typename... Args,
            typename = std::enable_if_t<
                (kNumParameters != DYNAMIC) &&
                std::is_constructible_v<FirstOrderFunctor, Args&&...>>>
  explicit AutoDiffFirstOrderFunction(Args&&... args)
      // NOTE We explicitly use direct initialization using parentheses instead
      // of uniform initialization using braces to avoid narrowing conversion
      // warnings.
      : AutoDiffFirstOrderFunction(
            std::make_unique<FirstOrderFunctor>(std::forward<Args>(args)...),
            TAKE_OWNERSHIP,
            kNumParameters) {}

  // Takes ownership of functor if ownership == TAKE_OWNERSHIP.
  explicit AutoDiffFirstOrderFunction(FirstOrderFunctor* functor,
                                      Ownership ownership = TAKE_OWNERSHIP)
      : AutoDiffFirstOrderFunction(std::unique_ptr<FirstOrderFunctor>(functor),
                                   ownership,
                                   kNumParameters) {
    static_assert(kNumParameters != DYNAMIC,
                  "With DYNAMIC, pass the number of parameters to the "
                  "constructor.");
  }

  // Constructor for the case where the number of parameters is specified at
  // run time. Takes ownership of functor.
  explicit AutoDiffFirstOrderFunction(
      std::unique_ptr<FirstOrderFunctor> functor, int num_parameters)
      : AutoDiffFirstOrderFunction(
            std::move(functor), TAKE_OWNERSHIP, num_parameters) {}

  // Constructor for the case where the number of parameters is specified at
  // run time. Takes ownership of functor if ownership == TAKE_OWNERSHIP.
  explicit AutoDiffFirstOrderFunction(FirstOrderFunctor* functor,
                                      int num_parameters,
                                      Ownership ownership = TAKE_OWNERSHIP)
      : AutoDiffFirstOrderFunction(std::unique_ptr<FirstOrderFunctor>(functor),
                                   ownership,
                                   num_parameters) {}

  // Ownership converts to int, so without this overload the ownership would
  // silently become the number of parameters.
  AutoDiffFirstOrderFunction(std::unique_ptr<FirstOrderFunctor> functor,
                             Ownership ownership) = delete;

  AutoDiffFirstOrderFunction(const AutoDiffFirstOrderFunction&) = delete;
  AutoDiffFirstOrderFunction& operator=(const AutoDiffFirstOrderFunction&) =
      delete;
  AutoDiffFirstOrderFunction(AutoDiffFirstOrderFunction&& other) noexcept =
      default;
  AutoDiffFirstOrderFunction& operator=(
      AutoDiffFirstOrderFunction&& other) noexcept = default;

  ~AutoDiffFirstOrderFunction() override {
    if (ownership_ == DO_NOT_TAKE_OWNERSHIP) {
      functor_.release();
    }
  }

  bool Evaluate(const double* const parameters,
                double* cost,
                double* gradient) const override {
    if (gradient == nullptr) {
      return (*functor_)(parameters, cost);
    }

    if constexpr (kNumParameters == DYNAMIC) {
      return cost_function_->Evaluate(&parameters, cost, &gradient);
    } else {
      using JetT = Jet<double, kNumParameters>;
      internal::ArraySelector<JetT,
                              kNumParameters,
                              CERES_AUTODIFF_MAX_PARAMETERS_ON_STACK>
          x(kNumParameters);
      internal::Make1stOrderPerturbation<kNumParameters, 0>(parameters,
                                                            x.data());

      JetT output;
      output.a = kImpossibleValue;
      output.v.setConstant(kImpossibleValue);

      if (!(*functor_)(x.data(), &output)) {
        return false;
      }

      *cost = output.a;
      Eigen::Map<Eigen::Matrix<double, kNumParameters, 1>>(
          gradient, kNumParameters) = output.v;
      return true;
    }
  }

  int NumParameters() const override { return num_parameters_; }

  const FirstOrderFunctor& functor() const { return *functor_; }

 private:
  // Reuses the strided evaluation of DynamicAutoDiffCostFunction by treating
  // the cost as the only residual of a single parameter block. Its Jacobian, a
  // row vector, is the gradient.
  using DynamicCostFunction = DynamicAutoDiffCostFunction<
      internal::FirstOrderFunctorAdapter<FirstOrderFunctor>,
      Stride>;

  AutoDiffFirstOrderFunction(std::unique_ptr<FirstOrderFunctor> functor,
                             Ownership ownership,
                             int num_parameters)
      : functor_(std::move(functor)),
        ownership_(ownership),
        num_parameters_(num_parameters) {
    static_assert(kNumParameters > 0 || kNumParameters == DYNAMIC,
                  "kNumParameters must be positive or DYNAMIC.");
    static_assert(Stride > 0, "Stride must be positive");
    static_assert(kNumParameters == DYNAMIC ||
                      Stride == internal::kDefaultFirstOrderStride,
                  "Stride applies only to DYNAMIC, since a fixed number of "
                  "parameters is differentiated in a single pass. Omit Stride "
                  "or use DYNAMIC.");
    if constexpr (kNumParameters == DYNAMIC) {
      ABSL_CHECK_GT(num_parameters, 0);
      // The adapter refers to the functor on the heap, which moving this
      // object keeps in place.
      cost_function_ = std::make_unique<DynamicCostFunction>(*functor_);
      cost_function_->AddParameterBlock(num_parameters);
      cost_function_->SetNumResiduals(1);
    } else {
      ABSL_CHECK_EQ(num_parameters, kNumParameters);
    }
  }

  std::unique_ptr<FirstOrderFunctor> functor_;
  Ownership ownership_;
  int num_parameters_;
  // Only used with DYNAMIC.
  std::unique_ptr<DynamicCostFunction> cost_function_;
};

}  // namespace ceres

#endif  // CERES_PUBLIC_AUTODIFF_FIRST_ORDER_FUNCTION_H_
