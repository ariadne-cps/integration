/***************************************************************************
 *            benchmark_picard_native_precision.cpp
 *
 *  Copyright  2026  Luca Geretti
 *
 ****************************************************************************/

/*
 *  This file is part of Ariadne Integration.
 *
 *  Ariadne Integration is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Ariadne Integration is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file benchmarks/benchmark_picard_native_precision.cpp
 *  @brief Early paired DP53/MP53 checkpoint through common Picard acceptance.
 */

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../src/numerical_producer.hpp"
#include "ariadne-integration.hpp"
#include "function/taylor_function.hpp"

using namespace Ariadne;

namespace {

using Clock = std::chrono::steady_clock;
constexpr unsigned samples = 9u;
constexpr unsigned repetitions = 16u;

template<class Model>
void verify(const ValidatedIntegrationStep& result, const StepSizeType& duration,
            const ExactBoxType& chart, const typename Model::PrecisionType& precision) {
    const auto* endpoint = dynamic_cast<const Model*>(result.evolve_model().raw_pointer());
    if (endpoint == nullptr || endpoint->precision() != precision ||
        !definitely(endpoint->domain() == chart) || result.time_step() != duration)
        throw std::logic_error("Native precision benchmark changed the prescribed contract");
    using Raw = RawFloat<typename Model::PrecisionType>;
    using B = Bounds<Raw>;
    // x'=p*x, with time-independent p. Check the same analytic fibres at
    // both precisions before and after timing; do not time the oracle.
    for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
        for (const auto& b : {chart[1u].lower_bound(), chart[1u].upper_bound()}) {
            const B state(Dyadic(a), precision), parameter(Dyadic(b), precision);
            const B elapsed(Dyadic(duration), precision);
            if (!definitely(refines(state * exp(parameter * elapsed),
                                    (*endpoint)(Vector<B>{state, parameter})[0u])))
                throw std::logic_error("Native precision benchmark failed analytic inclusion");
        }
    }
}

template<class Run>
double measure(const Run& run, ValidatedIntegrationStep& result) {
    const auto start = Clock::now();
    for (unsigned i = 0u; i != repetitions; ++i)
        result = run();
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repetitions;
}

double median(std::vector<double> timings) {
    std::sort(timings.begin(), timings.end());
    return timings[timings.size() / 2u];
}

template<class Solver>
void compare(const char* label, Solver& ordinary, Solver& multiple,
             const ValidatedIntegrationRequest& request, const ExactBoxType& chart,
             const StepSizeType& duration) {
    using DPModel = ValidatedVectorMultivariateTaylorFunctionModelDP;
    using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
    const MultiplePrecision precision(53_bits);
    const FloatMP limit(0.125_x, precision);
    // Transitional internal switch selects the SAME common acceptance
    // mechanism on DP, rather than comparing legacy DP with native MP.
    IntegrationDetail::NumericalProducerTestAccess::enable(ordinary, 0u, ParameterPartitionPolicy::STATIC);
    const auto run_dp = [&] { return ordinary.step(request); };
    const auto run_mp = [&] { return multiple.step_native(request, limit); };
    auto dp_result = run_dp();
    auto mp_result = run_mp();
    verify<DPModel>(dp_result, duration, chart, dp);
    verify<MPModel>(mp_result, duration, chart, precision);
    std::vector<double> dp_times, mp_times;
    for (unsigned i = 0u; i != samples; ++i) {
        // Alternate timing order to reduce systematic warm-cache bias.
        if (i % 2u == 0u) {
            dp_times.push_back(measure(run_dp, dp_result));
            mp_times.push_back(measure(run_mp, mp_result));
        } else {
            mp_times.push_back(measure(run_mp, mp_result));
            dp_times.push_back(measure(run_dp, dp_result));
        }
    }
    verify<DPModel>(dp_result, duration, chart, dp);
    verify<MPModel>(mp_result, duration, chart, precision);
    const auto dp_median = median(dp_times), mp_median = median(mp_times);
    const auto* dp_endpoint = dynamic_cast<const DPModel*>(dp_result.evolve_model().raw_pointer());
    const auto* mp_endpoint = dynamic_cast<const MPModel*>(mp_result.evolve_model().raw_pointer());
    std::cout << label << ',' << samples << ',' << repetitions << ','
              << dp_median << ',' << mp_median << ',' << mp_median / dp_median << ','
              << dp_endpoint->error().raw() << ',' << mp_endpoint->error().raw() << '\n';
}

} // namespace

int main() {
    const ExactBoxType initial{{0.125_x, 0.1875_x}};
    const ExactBoxType parameters{{0.5_x, 0.75_x}};
    const auto chart = product(initial, parameters);
    const StepSizeType duration(0.03125_x);
    const auto x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
    const auto p = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
    const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x*p});
    const auto request = IntegrationDetail::NumericalProducerTestAccess::fixed_request(
        ValidatedIntegrationRequest(field, initial, StepSizeType(0u), suggest(duration), parameters));
    const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
    const Sweeper<FloatMP> mp_sweeper = TrivialSweeper<FloatMP>(MultiplePrecision(53_bits));
    const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(mp_sweeper));

    TaylorPicardIntegrator ordinary(StepMaximumError(0.125), dp_sweeper,
        DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
    TaylorPicardIntegrator multiple(ordinary);
    multiple.set_function_factory(factory);
    std::cout << std::setprecision(17)
              << "method,samples,repetitions,dp53_us,mp53_us,mp_over_dp,dp_endpoint_error,mp_endpoint_error\n";
    compare("TaylorPicard", ordinary, multiple, request, chart, duration);
    return 0;
}
