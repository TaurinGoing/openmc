#include "openmc/random_dist.h"

#include <cmath>
#include <cstdlib>
#include <string>

#include "openmc/constants.h"
#include "openmc/random_lcg.h"

namespace openmc {

namespace {

enum class WattMethod {
  DEFAULT,
  BOOSTED_MAXWELLIAN,
  MCNP_REJECTION,
  OPTIMUM_REJECTION,
  SHIFTED_NORMAL
};

// 初回呼び出し時に1回だけ環境変数 OPENMC_WATT_METHOD を読み込む（実行時オーバーヘッドゼロ）
WattMethod get_watt_method()
{
  static const WattMethod method = []() {
    const char* env = std::getenv("OPENMC_WATT_METHOD");
    if (!env) return WattMethod::DEFAULT;
    std::string val(env);
    if (val == "boosted_maxwellian") return WattMethod::BOOSTED_MAXWELLIAN;
    if (val == "mcnp_rejection") return WattMethod::MCNP_REJECTION;
    if (val == "optimum_rejection" || val == "candidate_rejection") {
      return WattMethod::OPTIMUM_REJECTION;
    }
    if (val == "shifted_normal") return WattMethod::SHIFTED_NORMAL;
    return WattMethod::DEFAULT;
  }();
  return method;
}

// =========================================================================
// 1. Boosted Maxwellian Direct Method (HW4 Problem 8 - Method i)
// =========================================================================
inline double watt_boosted_maxwellian(double a, double b, uint64_t* seed)
{
  double w = maxwell_spectrum(a, seed);
  return w + 0.25 * a * a * b +
         uniform_distribution(-1.0, 1.0, seed) * std::sqrt(a * a * b * w);
}

// =========================================================================
// 2a. MCNP Linear Rejection Algorithm (HW4 Problem 8 - Method ii)
// =========================================================================
inline double watt_mcnp_rejection(double a, double b, uint64_t* seed)
{
  double k = 1.0 + 0.125 * a * b;
  double L = a * (k + std::sqrt(k * k - 1.0));
  double M = L / a - 1.0;
  double bL = b * L;

  while (true) {
    double x = -std::log(prn(seed));
    double y = -std::log(prn(seed));
    double diff = y - M * (x + 1.0);
    if (diff * diff <= bL * x) {
      return L * x;
    }
  }
}

// =========================================================================
// 2b. Optimum Sqrt-Shift Rejection Algorithm (HW4 Problem 8 - Method iii & Prob 10)
// =========================================================================
inline double watt_optimum_rejection(double a, double b, uint64_t* seed)
{
  double sqrt_b = std::sqrt(b);
  double c1 = 0.5 * (sqrt_b - std::sqrt(b + 16.0 / a));
  double diff_b = sqrt_b - c1;
  double c2 = 0.25 * a * diff_b * diff_b;
  double inv_abs_c1 = 1.0 / std::abs(c1);
  double inv_a = 1.0 / a;

  while (true) {
    double r1 = prn(seed);
    double r2 = prn(seed);
    double w = -std::log(r1 * r2) * inv_abs_c1;
    double y = -std::log(prn(seed));
    double z = w * w * inv_a + c1 * w + c2;
    if (std::abs(y - z) <= sqrt_b * w) {
      return w * w;
    }
  }
}

// =========================================================================
// 3. Novel Exponential + Shifted-Normal Direct Method (HW4 Problem 8 - Method iv)
// =========================================================================
inline double watt_shifted_normal(double a, double b, uint64_t* seed)
{
  double exp_part = -a * std::log(prn(seed));
  double z = normal_variate(0.0, 1.0, seed);
  double shift_norm = 0.5 * a * std::sqrt(b) + std::sqrt(0.5 * a) * z;
  return exp_part + shift_norm * shift_norm;
}

} // namespace

double uniform_distribution(double a, double b, uint64_t* seed)
{
  return a + (b - a) * prn(seed);
}

int64_t uniform_int_distribution(int64_t a, int64_t b, uint64_t* seed)
{
  return a + static_cast<int64_t>(prn(seed) * (b - a + 1));
}

double maxwell_spectrum(double T, uint64_t* seed)
{
  // Set the random numbers
  double r1 = prn(seed);
  double r2 = prn(seed);
  double r3 = prn(seed);

  // determine cosine of pi/2*r
  double c = std::cos(PI / 2. * r3);

  // Determine outgoing energy
  return -T * (std::log(r1) + std::log(r2) * c * c);
}

double watt_spectrum(double a, double b, uint64_t* seed)
{
  switch (get_watt_method()) {
    case WattMethod::BOOSTED_MAXWELLIAN:
      return watt_boosted_maxwellian(a, b, seed);
    case WattMethod::MCNP_REJECTION:
      return watt_mcnp_rejection(a, b, seed);
    case WattMethod::OPTIMUM_REJECTION:
      return watt_optimum_rejection(a, b, seed);
    case WattMethod::SHIFTED_NORMAL:
      return watt_shifted_normal(a, b, seed);
    case WattMethod::DEFAULT:
    default: {
      double w = maxwell_spectrum(a, seed);
      return w + 0.25 * a * a * b +
             uniform_distribution(-1., 1., seed) * std::sqrt(a * a * b * w);
    }
  }
}

double normal_variate(double mean, double standard_deviation, uint64_t* seed)
{
  // Sample a normal variate using Marsaglia's polar method
  double x, y, r2;
  do {
    x = uniform_distribution(-1., 1., seed);
    y = uniform_distribution(-1., 1., seed);
    r2 = x * x + y * y;
  } while (r2 > 1 || r2 == 0);
  double z = std::sqrt(-2.0 * std::log(r2) / r2);
  return mean + standard_deviation * z * x;
}

} // namespace openmc