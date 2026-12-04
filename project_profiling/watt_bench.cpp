#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "openmc/random_dist.h"
#include "openmc/random_lcg.h"

using Sampler = double (*)(double, double, uint64_t*);

void run(const char* name, Sampler f, double a, double b)
{
    // determine time taken to resolve a sampler call
    constexpr int N = 10'000'000;
    constexpr int REPS = 7;
    double best = 1e300;
    double sum = 0;
    double sum2 = 0;
    for (int r = 0; r < REPS; ++r)
    {
        uint64_t seed = 12345 + r;
        double s = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i)
        {
          s += f(a, b, &seed);
        }

        auto t1 = std::chrono::steady_clock::now();
        volatile double sink = s; (void)sink;
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / N;
        if (ns < best)
        {
          best = ns;
        }
    }

    // determine random numbers consumed per sample
    uint64_t seed = 999;
    long long draws = 0;
    for (int i = 0; i < N; ++i)
    {
        uint64_t probe = seed;
        double E = f(a, b, &seed);
        while (probe != seed)
        {
          openmc::prn(&probe);
          ++draws;
        }
        sum += E;
        sum2 += E * E;
    }
    double mean = sum / N;
    double var = sum2 / N - mean * mean;
    double mu = 1.5 * a + 0.25 * a * a * b;
    double v = 1.5 * a * a + 0.5 * a * a * a * b;
    std::printf("%-20s %7.2f ns  %6.3f random numbers  mean z=%+.2f  var ratio=%.5f\n", name, best, double(draws) / N,
        (mean - mu) / std::sqrt(v / N), var / v);
}

int main(int argc, char** argv)
{
    // Defaults: U-235 thermal, a in eV and b in 1/eV
    double a = argc > 1 ? std::atof(argv[1]) : 0.988e6;
    double b = argc > 2 ? std::atof(argv[2]) : 2.249e-6;
    const char* env = std::getenv("OPENMC_WATT_METHOD");
    std::string m = env ? env : "default";
    if (m != "default" && m != "boosted_maxwellian" && m != "mcnp_rejection" && m != "optimum_rejection" && m != "shifted_normal")
    {
        std::fprintf(stderr, "unknown OPENMC_WATT_METHOD: %s\n", m.c_str());
        return 1;
    }

    run(m.c_str(), openmc::watt_spectrum, a, b);
}