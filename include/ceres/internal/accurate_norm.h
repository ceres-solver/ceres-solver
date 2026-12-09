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
//
// This header implements functions for accurately computing the Euclidean norm
// of two or more arguments and its reciprocal while avoiding underflow and
// overflow.
//
// Both functions accumulate the squares of the arguments as an unevaluated sum
// of the rounded sum and its rounding error, and correct the square root of
// the rounded sum, or its reciprocal, by a single Newton step that accounts for
// the rounding errors. They share the same implementation for any number of
// arguments: the result is computed without rescaling if the largest magnitude
// is within a range where rescaling cannot change the result, and otherwise
// after rescaling all arguments by a fixed radix power.
//
// Unlike the 2-argument algorithm in [1], the functions do not return the
// larger argument if the smaller one is negligible. Neglecting arguments does
// not generalize to more arguments since the errors of several neglected
// squares accumulate, and the reciprocal of the larger argument can differ from
// the correctly rounded reciprocal norm.
//
// The implementation is derived from the following two papers:
//
// [1] Borges, C. F. (2021). Algorithm 1014: An Improved Algorithm for
//     hypot(x,y). ACM Transactions on Mathematical Software, 47(1), 1–12.
//     https://doi.org/10.1145/3428446
//
// [2] Borges, C. F. (2021). Fast Compensated Algorithms for the Reciprocal
//     Square Root, the Reciprocal Hypotenuse, and Givens Rotations.
//     http://arxiv.org/abs/2103.08694

#ifndef CERES_PUBLIC_INTERNAL_ACCURATE_NORM_H_
#define CERES_PUBLIC_INTERNAL_ACCURATE_NORM_H_

// IWYU pragma: private

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include "Eigen/Core"
#include "ceres/jet_fwd.h"

// Optimizations that reassociate floating-point operations, such as those of
// -ffast-math and /fp:fast, simplify the error-free transformations below to
// zero and lose the compensation. Clang and MSVC evaluate the code between
// these pragmas with precise semantics regardless of such options. Clang
// supports the pragma only on targets with strict floating-point semantics and
// otherwise rejects it under -Werror=ignored-pragmas. GCC and the remaining
// Clang targets rely on OptimizationBarrier instead.
#if (defined(_MSC_VER) && !defined(__clang__)) ||                         \
    (defined(__clang__) &&                                                \
     (defined(__x86_64__) || defined(__i386__) || defined(__aarch64__) || \
      defined(__riscv) || defined(__s390__) ||                            \
      (defined(__powerpc__) && !defined(__SPE__))))
#define CERES_HAS_FLOAT_CONTROL_PRAGMA
#endif

#if defined(CERES_HAS_FLOAT_CONTROL_PRAGMA)
#pragma float_control(precise, on, push)
#endif

namespace ceres::internal {

// Helper trait to promote integral types to double and keep floating-point
// types unchanged.
template <typename T, typename Enable = void>
struct Promote {};

template <typename T>
struct Promote<T, std::enable_if_t<std::is_integral_v<T>>> {
  // The canonical floating-point type for integral inputs.
  using type = double;
};

template <typename T>
struct Promote<T, std::enable_if_t<std::is_floating_point_v<T>>> {
  // Identity mapping.
  using type = T;
};

// The type of the sum of the promoted arguments, e.g., double if any argument
// is integral and float if all arguments are float. References and
// cv-qualifiers of the argument types are ignored.
template <typename... Ts>
using Promote_t =
    decltype((typename Promote<std::decay_t<Ts>>::type(0) + ... + 0));

// Computes 2^exponent exactly. Unlike std::scalbn, the function can be
// evaluated in constant expressions which avoids runtime library calls for
// compilers that do not fold std::scalbn.
template <typename T>
constexpr T PowerOfTwo(int exponent) noexcept {
  T base = exponent < 0 ? T{0.5} : T{2};
  int n = exponent < 0 ? -exponent : exponent;
  T result{1};

  while (n > 0) {
    if (n % 2 == 1) {
      result *= base;
    }

    n /= 2;

    // Avoid squaring the base beyond the representable range once all bits of
    // the exponent have been consumed.
    if (n > 0) {
      base *= base;
    }
  }

  return result;
}

// Computes ⌈log₂(n)⌉ for a positive n.
constexpr int CeilLog2(std::int64_t n) noexcept {
  int result = 0;

  while ((std::int64_t{1} << result) < n) {
    ++result;
  }

  return result;
}

// The second template parameter allows this trait to be customized using
// SFINAE.
//
// In the following, p denotes the precision of T, and e_min and e_max denote
// its minimum and maximum exponent as defined by IEEE 754, i.e.,
// std::numeric_limits<T>::min_exponent − 1 and max_exponent − 1, respectively.
template <typename T, typename Enable = void>
struct AccurateNormTraits {
  // Smallest magnitude x whose square has an exactly representable rounding
  // error. The error is a multiple of ulp(x)² = 𝛽^(2(e−p+1)) for
  // x ∈ [𝛽^e, 𝛽^(e+1)) which must not fall below the smallest subnormal
  // 𝛽^(e_min−p+1), i.e., e ≥ ⌈(e_min+p−1)/2⌉. Integer division truncates the
  // negative numerator toward zero which yields the ceiling.
  static constexpr T Tiny() noexcept {
    constexpr int e_min = std::numeric_limits<T>::min_exponent - 1;
    return PowerOfTwo<T>((e_min + std::numeric_limits<T>::digits - 1) / 2);
  }

  // The norm is computed without rescaling if the largest magnitude among the
  // arguments lies within [UnscaledMinimum(), UnscaledMaximum(num_arguments)].
  // Otherwise, all arguments are rescaled by a power of the radix.
  //
  // Lower bound of the range. Every argument whose square has an inexact
  // rounding error is then smaller than 𝛽^(-p) times the largest magnitude and
  // cannot affect the result.
  static constexpr T UnscaledMinimum() noexcept {
    return Tiny() * PowerOfTwo<T>(std::numeric_limits<T>::digits);
  }

  // Upper bound of the range for num_arguments arguments. Each square is then
  // at most 𝛽^(e_max − ⌈log₂(num_arguments)⌉) such that the sum of the squares
  // cannot overflow.
  static constexpr T UnscaledMaximum(std::int64_t num_arguments) noexcept {
    constexpr int e_max = std::numeric_limits<T>::max_exponent - 1;
    return PowerOfTwo<T>((e_max - CeilLog2(num_arguments)) / 2);
  }

  // Exponent of ulp(√F_min) = 𝛽^(e_min/2−p+1) where F_min = 𝛽^e_min is the
  // smallest normal value.
  static constexpr int ScaleExponent() noexcept {
    return (std::numeric_limits<T>::min_exponent - 1) / 2 -
           std::numeric_limits<T>::digits + 1;
  }

  // Upper bound of the range for the reciprocal norm of num_arguments
  // arguments, replacing UnscaledMaximum(num_arguments). The bound is tighter
  // because the reciprocal norm must be at least Tiny() to keep the rounding
  // error of its square exact. Larger arguments make the rounding error inexact
  // even though the sum of their squares does not overflow. The norm is at most
  // the largest magnitude times 𝛽^⌈⌈log₂(num_arguments)⌉/2⌉ ≥ √num_arguments.
  static constexpr T ReciprocalUnscaledMaximum(
      std::int64_t num_arguments) noexcept {
    return T{1} / (Tiny() * PowerOfTwo<T>((CeilLog2(num_arguments) + 1) / 2));
  }
};

// Determines the largest magnitude of the arguments. An infinite argument
// yields positive infinity, even if another argument is NaN. Otherwise, a NaN
// argument yields a NaN with its payload preserved.
template <typename T, typename... Args>
inline T MaximumMagnitude(T x, Args... args) noexcept {
  using std::fabs;
  using std::fmax;
  using std::isinf;
  using std::isnan;

  // Fold expressions instead of a loop over the arguments allow compilers to
  // generate branch-free code for the common case of finite arguments.
  if ((isinf(x) || ... || isinf(args))) {
    return std::numeric_limits<T>::infinity();
  }

  if ((isnan(x) || ... || isnan(args))) {
    // Arithmetic operations propagate the payload of a NaN operand.
    return (fabs(x) + ... + fabs(args));
  }

  T maximum = fabs(x);
  ((maximum = fmax(maximum, T(fabs(args)))), ...);
  return maximum;
}

// Returns the value hidden from the optimizer of GCC, and of Clang on targets
// without the pragma above, which then cannot simplify the operations that
// produce and consume it by algebraic identities that do not hold in
// floating-point arithmetic. The empty assembly statement claims to modify the
// value in place, preferably in a vector register.
//
// GCC 12 and later define __ASSOCIATIVE_MATH__ if they may apply such
// identities. Without it, the statement is omitted unless intermediate results
// have excess precision, which the statement also removes. __FAST_MATH__ does
// not cover options that enable only some of these optimizations, such as
// -funsafe-math-optimizations. Clang provides no equivalent macro.
template <typename T>
inline T OptimizationBarrier(T value) noexcept {
#if !defined(CERES_HAS_FLOAT_CONTROL_PRAGMA) &&                               \
    (defined(__clang__) ||                                                    \
     (defined(__GNUC__) && (__GNUC__ < 12 || defined(__ASSOCIATIVE_MATH__) || \
                            __FLT_EVAL_METHOD__ != 0)))
#if defined(__x86_64__) || defined(__i386__)
  __asm__("" : "+g,x"(value));
#elif defined(__aarch64__)
  __asm__("" : "+g,w"(value));
#else
  __asm__("" : "+m"(value));
#endif
#endif
  return value;
}

// The standard library may define the float and long double overloads of
// std::fma and std::sqrt as inline functions outside the precise region above.
// Their operations then keep the semantics of the translation unit, which
// allow simplifying fma(-h, h, σ) with h = √σ to zero. Clang evaluates a
// builtin with the semantics of the code that calls it instead.
template <typename T>
inline T FusedMultiplyAdd(T x, T y, T z) noexcept {
#if defined(__clang__)
  if constexpr (std::is_same_v<T, float>) {
    return __builtin_fmaf(x, y, z);
  } else if constexpr (std::is_same_v<T, double>) {
    return __builtin_fma(x, y, z);
  } else if constexpr (std::is_same_v<T, long double>) {
    return __builtin_fmal(x, y, z);
  }
#endif
  using std::fma;
  return fma(x, y, z);
}

template <typename T>
inline T SquareRoot(T x) noexcept {
#if defined(__clang__)
  if constexpr (std::is_same_v<T, float>) {
    return __builtin_sqrtf(x);
  } else if constexpr (std::is_same_v<T, double>) {
    return __builtin_sqrt(x);
  } else if constexpr (std::is_same_v<T, long double>) {
    return __builtin_sqrtl(x);
  }
#endif
  using std::sqrt;
  return sqrt(x);
}

// Similar to Fast2Sum, but without requiring ordering or a specific radix.
template <typename T>
inline std::pair<T, T> TwoSum(T a, T b) noexcept {
  const T s = OptimizationBarrier(a + b);
  const T a_prime = OptimizationBarrier(s - b);
  const T b_prime = OptimizationBarrier(s - a_prime);
  const T delta_a = OptimizationBarrier(a - a_prime);
  const T delta_b = OptimizationBarrier(b - b_prime);
  const T t = delta_a + delta_b;
  return std::make_pair(s, t);
}

// Accumulates the squares of values as their rounded sum σ and the rounding
// error σ_e of that sum. The values must be finite and scaled such that the
// sum of their squares does not overflow and the rounding errors of all squares
// that affect the result are exact.
template <typename T>
class SquaredNormAccumulator {
 public:
  // Starts the sums with the square of the first value and its exact rounding
  // error, saving the error-free transform of adding it to zero.
  explicit SquaredNormAccumulator(T value) : sum_of_squares_(value * value) {
    sum_of_squares_error_ = FusedMultiplyAdd(value, value, -sum_of_squares_);
  }

  void Add(T value) {
    // Use 2MultFMA to recover the rounding error from squaring the value, and a
    // radix-independent error-free transform for the rounding error of the
    // sum. The rounding errors are small compared to the sum. Accumulating
    // them using plain additions is therefore sufficient.
    const T value_sq = value * value;
    const auto [sum, sum_error] = TwoSum(sum_of_squares_, value_sq);
    sum_of_squares_ = sum;
    sum_of_squares_error_ +=
        sum_error + FusedMultiplyAdd(value, value, -value_sq);
  }

  // Computes √(σ + σ_e).
  T Norm() const {
    const T sum_of_squares = sum_of_squares_;
    const T h = SquareRoot(sum_of_squares);
    const T tau =
        sum_of_squares_error_ + FusedMultiplyAdd(-h, h, sum_of_squares);
    // To solve h² = σ, Newton's correction term f/df is
    //
    //           h² − σ
    //     δ_h = ────── .
    //            2⋅h
    //
    // The update h − δ_h adds its negation, (σ − h²) / (2⋅h).
    return FusedMultiplyAdd(tau / h, T(0.5), h);
  }

  // Computes 1 / √(σ + σ_e). In addition to the requirements of the class, the
  // reciprocal norm must be at least Tiny() to keep the rounding error of its
  // square exact.
  T RNorm() const {
    const T sum_of_squares = sum_of_squares_;
    const T sum_of_squares_error = sum_of_squares_error_;
    const T r = T(1) / sum_of_squares;
    // Rounding error of the reciprocal, 1 − r⋅(σ + σ_e)
    const T residual = FusedMultiplyAdd(
        -r, sum_of_squares_error, FusedMultiplyAdd(-r, sum_of_squares, T(1)));
    const T rho = SquareRoot(r);
    // Rounding error of the square root, r − ρ²
    const T tau = FusedMultiplyAdd(-rho, rho, r);
    // To solve 1/ρ² = σ, Newton's correction term g/dg is
    //
    //           ρ⋅(ρ²⋅σ − 1)
    //     δ_ρ = ──────────── .
    //                 2
    //
    // The update ρ − δ_ρ adds its negation, ρ⋅(1 − ρ²⋅σ) / 2, through the final
    // fused multiply-add. Both rounding errors contribute to
    //
    //     1 − ρ²⋅σ = (1 − r⋅σ) + σ⋅(r − ρ²).
    //
    // The update combines both terms as in the compensated reciprocal square
    // root of [2], here applied to the sum of squares.
    const T nu = FusedMultiplyAdd(sum_of_squares, tau, residual) / T(2);
    return FusedMultiplyAdd(rho, nu, rho);
  }

 private:
  T sum_of_squares_;
  T sum_of_squares_error_;
};

// Computes the norm of values whose largest magnitude is maximum. The bound
// unscaled_maximum is AccurateNormTraits<T>::UnscaledMaximum() for the number
// of values, passed in so that it can be a constant expression. The function
// unscaled_norm(scale) computes the norm of the values multiplied by scale with
// a SquaredNormAccumulator.
template <typename T, typename UnscaledNorm>
inline T ScaledAccurateNorm(T maximum,
                            T unscaled_maximum,
                            UnscaledNorm unscaled_norm) {
  using std::fpclassify;
  using std::isfinite;

  if (!isfinite(maximum)) {
    return maximum;
  }

  if (fpclassify(maximum) == FP_ZERO) {
    return 0;
  }

  // Multiplying by a radix power rounds exactly as std::scalbn does.
  constexpr int exponent = AccurateNormTraits<T>::ScaleExponent();
  constexpr T down = PowerOfTwo<T>(exponent);
  constexpr T up = PowerOfTwo<T>(-exponent);

  // Rescale only if the largest magnitude is outside the range where rescaling
  // cannot change the result. Rescaling moves the largest magnitude into that
  // range. Arguments that underflow or whose squares have inexact rounding
  // errors after scaling down are negligible compared to the largest one.
  // Scaling up makes the rounding errors of all squares exact, including those
  // of subnormal arguments. Selecting the scale before a single call of
  // unscaled_norm keeps one inlined copy of the accumulation.
  T scale{1};
  T unscale{1};

  if (maximum > unscaled_maximum) {
    scale = down;
    unscale = up;
  } else if (maximum < AccurateNormTraits<T>::UnscaledMinimum()) {
    scale = up;
    unscale = down;
  }

  return unscaled_norm(scale) * unscale;
}

// Computes the reciprocal norm of values whose largest magnitude is maximum.
// The bound reciprocal_unscaled_maximum is
// AccurateNormTraits<T>::ReciprocalUnscaledMaximum() for the number of values.
// The function unscaled_rnorm(scale) computes the reciprocal norm of the values
// multiplied by scale with a SquaredNormAccumulator.
template <typename T, typename UnscaledRNorm>
inline T ScaledAccurateRNorm(T maximum,
                             T reciprocal_unscaled_maximum,
                             UnscaledRNorm unscaled_rnorm) {
  using std::fpclassify;
  using std::isinf;
  using std::isnan;

  if (isinf(maximum)) {
    return 0;
  }

  if (isnan(maximum)) {
    return maximum;
  }

  if (fpclassify(maximum) == FP_ZERO) {
    return std::numeric_limits<T>::quiet_NaN();
  }

  // Multiplying by a radix power rounds exactly as std::scalbn does.
  constexpr int exponent = AccurateNormTraits<T>::ScaleExponent();
  constexpr T down = PowerOfTwo<T>(exponent);
  constexpr T up = PowerOfTwo<T>(-exponent);

  // Rescale as in ScaledAccurateNorm, but apply the scale to the reciprocal
  // instead of its inverse. The reciprocal of the rescaled arguments cannot
  // overflow or underflow because the rescaled largest magnitude is bounded.
  T scale{1};

  if (maximum > reciprocal_unscaled_maximum) {
    scale = down;
  } else if (maximum < AccurateNormTraits<T>::UnscaledMinimum()) {
    // Only a largest magnitude below Tiny() requires the larger power to make
    // the rounding errors of the squares of subnormal arguments exact. Scaling
    // a larger magnitude by that power could exceed
    // ReciprocalUnscaledMaximum(). Scaling by 𝛽^p instead suffices to reach
    // UnscaledMinimum().
    scale = maximum < AccurateNormTraits<T>::Tiny()
                ? up
                : PowerOfTwo<T>(std::numeric_limits<T>::digits);
  }

  return unscaled_rnorm(scale) * scale;
}

// Computes a bound of AccurateNormTraits<T> for the number of coefficients of
// values, as a constant expression if the number is fixed at compile time.
template <typename Values, typename Bound>
inline typename Values::Scalar DenseBound(const Values& values, Bound bound) {
  if constexpr (Values::SizeAtCompileTime != Eigen::Dynamic) {
    constexpr typename Values::Scalar kBound = bound(Values::SizeAtCompileTime);
    return kBound;
  } else {
    return bound(values.size());
  }
}

// Evaluates an expression whose coefficients are not stored in memory, such as
// a product, once. Objects with direct access to their coefficients, such as
// matrices, maps and blocks of them, are used without a copy.
template <typename Derived>
inline decltype(auto) EvaluateCoefficients(const Eigen::DenseBase<Derived>& x) {
  if constexpr ((Derived::Flags & Eigen::DirectAccessBit) != 0) {
    return x.derived();
  } else {
    return x.derived().eval();
  }
}

// Invokes f for each coefficient of values in column-major order, starting at
// the coefficient with the linear index first, which is either 0 or 1.
template <typename Values, typename Function>
inline void ForEachCoefficient(const Values& values,
                               Eigen::Index first,
                               Function f) {
  for (Eigen::Index j = 0; j < values.cols(); ++j) {
    for (Eigen::Index i = j == 0 ? first : 0; i < values.rows(); ++i) {
      f(values.coeff(i, j));
    }
  }
}

// Determines the largest magnitude of the coefficients with the conventions of
// MaximumMagnitude.
template <typename Values>
inline typename Values::Scalar DenseMaximumMagnitude(const Values& values) {
  using T = typename Values::Scalar;
  using std::fabs;
  using std::fmax;
  using std::isinf;
  using std::isnan;

  bool infinite = false;
  bool not_a_number = false;
  T maximum{0};
  ForEachCoefficient(values, 0, [&infinite, &not_a_number, &maximum](T value) {
    infinite = infinite || isinf(value);
    not_a_number = not_a_number || isnan(value);
    maximum = fmax(maximum, T(fabs(value)));
  });

  if (infinite) {
    return std::numeric_limits<T>::infinity();
  }

  if (not_a_number) {
    // Arithmetic operations propagate the payload of a NaN operand.
    T sum{0};
    ForEachCoefficient(
        values, 0, [&sum](T value) { sum = sum + T(fabs(value)); });
    return sum;
  }

  return maximum;
}

// Computes the Euclidean norm of two or more floating-point values of the same
// type while avoiding intermediate underflow and overflow. An infinite argument
// produces positive infinity, even if another argument is NaN. Otherwise, a NaN
// argument produces a NaN with its payload preserved. When all arguments are
// zero, the result is zero.
template <typename T, typename... Args>
inline auto AccurateNorm(T a, T b, Args... args)
    -> std::enable_if_t<std::is_floating_point_v<T> &&
                            (std::is_same_v<T, Args> && ...),
                        T> {
  const T maximum = MaximumMagnitude(a, b, args...);
  constexpr T kBound =
      AccurateNormTraits<T>::UnscaledMaximum(2 + sizeof...(Args));
  return ScaledAccurateNorm(maximum, kBound, [a, b, args...](T scale) {
    SquaredNormAccumulator<T> accumulator(a * scale);
    accumulator.Add(b * scale);
    (accumulator.Add(args * scale), ...);
    return accumulator.Norm();
  });
}

// Computes the Euclidean norm of two or more arithmetic values after promoting
// all arguments to a common floating-point type.
template <typename T, typename U, typename... Args>
inline Promote_t<T, U, Args...> AccurateNorm(T a, U b, Args... args) {
  using PromotedType = Promote_t<T, U, Args...>;
  return AccurateNorm(PromotedType(a), PromotedType(b), PromotedType(args)...);
}

// Computes the reciprocal of the Euclidean norm of two or more floating-point
// values of the same type while avoiding intermediate underflow and overflow.
// An infinite argument produces zero, even if another argument is NaN.
// Otherwise, a NaN argument produces a NaN with its payload preserved. When all
// arguments are zero, the result is NaN.
template <typename T, typename... Args>
inline auto AccurateRNorm(T a, T b, Args... args)
    -> std::enable_if_t<std::is_floating_point_v<T> &&
                            (std::is_same_v<T, Args> && ...),
                        T> {
  const T maximum = MaximumMagnitude(a, b, args...);
  constexpr T kBound =
      AccurateNormTraits<T>::ReciprocalUnscaledMaximum(2 + sizeof...(Args));
  return ScaledAccurateRNorm(maximum, kBound, [a, b, args...](T scale) {
    SquaredNormAccumulator<T> accumulator(a * scale);
    accumulator.Add(b * scale);
    (accumulator.Add(args * scale), ...);
    return accumulator.RNorm();
  });
}

// Computes the reciprocal of the Euclidean norm of two or more arithmetic
// values after promoting all arguments to a common floating-point type.
template <typename T, typename U, typename... Args>
inline Promote_t<T, U, Args...> AccurateRNorm(T a, U b, Args... args) {
  using PromotedType = Promote_t<T, U, Args...>;
  return AccurateRNorm(PromotedType(a), PromotedType(b), PromotedType(args)...);
}

// Computes the Euclidean norm of the coefficients of a vector, or the Frobenius
// norm of a matrix, with the accuracy and conventions of the variadic
// AccurateNorm. The norm of an empty object is zero. Expressions without direct
// access to their coefficients are evaluated once.
template <typename Derived>
inline auto AccurateNorm(const Eigen::DenseBase<Derived>& x)
    -> std::enable_if_t<std::is_floating_point_v<typename Derived::Scalar>,
                        typename Derived::Scalar> {
  using T = typename Derived::Scalar;
  const auto& values = EvaluateCoefficients(x);
  return ScaledAccurateNorm(
      DenseMaximumMagnitude(values),
      DenseBound(values,
                 [](std::int64_t size) constexpr {
                   return AccurateNormTraits<T>::UnscaledMaximum(size);
                 }),
      [&values](T scale) {
        // A nonzero largest magnitude implies at least one coefficient.
        SquaredNormAccumulator<T> accumulator(values.coeff(0, 0) * scale);
        ForEachCoefficient(values, 1, [&accumulator, scale](T value) {
          accumulator.Add(value * scale);
        });
        return accumulator.Norm();
      });
}

// Computes the reciprocal of the norm that the dense AccurateNorm computes,
// with the accuracy and conventions of the variadic AccurateRNorm. The
// reciprocal norm of an empty object is NaN.
template <typename Derived>
inline auto AccurateRNorm(const Eigen::DenseBase<Derived>& x)
    -> std::enable_if_t<std::is_floating_point_v<typename Derived::Scalar>,
                        typename Derived::Scalar> {
  using T = typename Derived::Scalar;
  const auto& values = EvaluateCoefficients(x);
  return ScaledAccurateRNorm(
      DenseMaximumMagnitude(values),
      DenseBound(values,
                 [](std::int64_t size) constexpr {
                   return AccurateNormTraits<T>::ReciprocalUnscaledMaximum(
                       size);
                 }),
      [&values](T scale) {
        // A nonzero largest magnitude implies at least one coefficient.
        SquaredNormAccumulator<T> accumulator(values.coeff(0, 0) * scale);
        ForEachCoefficient(values, 1, [&accumulator, scale](T value) {
          accumulator.Add(value * scale);
        });
        return accumulator.RNorm();
      });
}

}  // namespace ceres::internal

#if defined(CERES_HAS_FLOAT_CONTROL_PRAGMA)
#pragma float_control(pop)
#undef CERES_HAS_FLOAT_CONTROL_PRAGMA
#endif

namespace ceres::internal {

// The Jet overloads depend on the forward declaration of Jet only. Declaring
// them here lets templates that include this header find them regardless of
// whether jet.h is included before or after. Unlike the norms themselves, the
// derivatives need no precise floating-point semantics.

// AccurateNorm(x, y, ...) computes the Euclidean norm of its arguments while
// avoiding underflow and overflow. Therefore, the function can be formally
// defined as
//
//   AccurateNorm(x, y, ...) = sqrt(x^2 + y^2 + ...)
//
// where
//
//   d/dx sqrt(x^2 + y^2 + ...) = x / sqrt(x^2 + y^2 + ...)
//   d/dy sqrt(x^2 + y^2 + ...) = y / sqrt(x^2 + y^2 + ...)
//   ...
//
// with the dual representation given by
//
//   AccurateNorm(x + dx, y + dy, ...) ~=
//       sqrt(x^2 + y^2 + ...) +
//       (x dx + y dy + ...) / sqrt(x^2 + y^2 + ...)
//
// The derivatives are undefined when all arguments are zero.
template <typename T, int N, typename... Args>
EIGEN_STRONG_INLINE auto AccurateNorm(const Jet<T, N>& x,
                                      const Jet<T, N>& y,
                                      const Args&... args)
    -> std::enable_if_t<(std::is_same_v<Args, Jet<T, N>> && ...), Jet<T, N>> {
  const T tmp = AccurateNorm(x.a, y.a, args.a...);
  return Jet<T, N>(
      tmp,
      ((x.a / tmp * x.v + y.a / tmp * y.v) + ... + (args.a / tmp * args.v)));
}

// AccurateRNorm(x, y, ...) computes the reciprocal of the Euclidean norm of its
// arguments while avoiding underflow and overflow. Therefore, the function can
// be formally defined as
//
//   AccurateRNorm(x, y, ...) = 1 / sqrt(x^2 + y^2 + ...)
//
// where
//
//   d/dx 1 / sqrt(x^2 + y^2 + ...) =
//       -x / (x^2 + y^2 + ...)^3/2
//   d/dy 1 / sqrt(x^2 + y^2 + ...) =
//       -y / (x^2 + y^2 + ...)^3/2
//   ...
//
// with the dual representation given by
//
//   AccurateRNorm(x + dx, y + dy, ...) ~=
//       1 / sqrt(x^2 + y^2 + ...) -
//       (x dx + y dy + ...) / (x^2 + y^2 + ...)^3/2
//
// The derivatives are undefined when all arguments are zero.
template <typename T, int N, typename... Args>
EIGEN_STRONG_INLINE auto AccurateRNorm(const Jet<T, N>& x,
                                       const Jet<T, N>& y,
                                       const Args&... args)
    -> std::enable_if_t<(std::is_same_v<Args, Jet<T, N>> && ...), Jet<T, N>> {
  const T tmp = AccurateRNorm(x.a, y.a, args.a...);
  // Multiplying the argument first avoids overflowing the cube of a large
  // reciprocal norm.
  return Jet<T, N>(
      tmp,
      ((-(x.a * tmp * tmp * tmp) * x.v - y.a * tmp * tmp * tmp * y.v) - ... -
       (args.a * tmp * tmp * tmp * args.v)));
}

}  // namespace ceres::internal

#endif  // CERES_PUBLIC_INTERNAL_ACCURATE_NORM_H_
