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
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../src/numerical_producer.hpp"
#include "ariadne-integration.hpp"
#include "function/taylor_function.hpp"
#include "numeric/floatdp.hpp"
#include "numeric/floatmp.hpp"

using namespace Ariadne;

namespace {

using Clock = std::chrono::steady_clock;
using DPModel = ValidatedVectorMultivariateTaylorFunctionModelDP;
using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
constexpr unsigned samples = 9u;

//! \brief Normalize the native decimal writer's fixed-point text for CSV.
//! \details No floating-point conversion or further rounding of the formatted value.
std::string scientific_decimal(std::string decimal) {
    if (decimal == "nan" || decimal == "inf" || decimal == "-inf")
        return decimal;
    const bool negative = !decimal.empty() && decimal.front() == '-';
    if (negative)
        decimal.erase(0u, 1u);
    const auto point = decimal.find('.');
    if (point == std::string::npos)
        throw std::logic_error("Expected native fixed-point decimal text");
    decimal.erase(point, 1u);
    const auto first = decimal.find_first_not_of('0');
    if (first == std::string::npos)
        return negative ? "-0e+0" : "0e+0";
    const auto exponent = static_cast<long long>(point) - static_cast<long long>(first) - 1;
    auto digits = decimal.substr(first);
    if (digits.size() > 1u)
        digits.insert(1u, 1u, '.');
    return (negative ? "-" : "") + digits + "e" +
        (exponent >= 0 ? "+" : "") + std::to_string(exponent);
}

std::string csv_error(const FloatDP& value) {
    std::ostringstream stream;
    write(stream, value, DecimalPrecision(std::numeric_limits<double>::max_digits10),
          FloatDP::ROUND_TO_NEAREST);
    return scientific_decimal(stream.str());
}

std::string csv_error(const FloatMP& value) {
    const auto figures = static_cast<Nat>(
        std::ceil(1.0 + static_cast<double>(value.precision().bits()) * std::log10(2.0)));
    return scientific_decimal(print(value, DecimalPrecision(figures), FloatMP::ROUND_TO_NEAREST));
}

template<class Model>
const Model& checked_endpoint(const ValidatedIntegrationStep& result,
    const ExactBoxType& chart, const StepSizeType& final_time,
    const typename Model::PrecisionType& precision) {
    const auto* endpoint = dynamic_cast<const Model*>(result.evolve_model().raw_pointer());
    if (endpoint == nullptr || endpoint->precision() != precision ||
        !definitely(endpoint->domain() == chart) || result.final_time() != final_time)
        throw std::logic_error("Native precision benchmark changed the chart, precision or horizon");
    return *endpoint;
}

//! \brief Traverse all corners of the original chart at the native precision.
template<class Model, class Oracle>
void verify(const ValidatedIntegrationStep& result, const ExactBoxType& chart,
    const StepSizeType& final_time, const typename Model::PrecisionType& precision,
    const Oracle& oracle) {
    const auto& endpoint = checked_endpoint<Model>(result, chart, final_time, precision);
    using Raw = RawFloat<typename Model::PrecisionType>;
    using B = Bounds<Raw>;
    const B elapsed(Dyadic(final_time), precision);
    const SizeType corners = SizeType(1u) << chart.dimension();
    for (SizeType corner = 0u; corner != corners; ++corner) {
        Vector<B> point(chart.dimension(), B(0u, precision));
        for (SizeType j = 0u; j != chart.dimension(); ++j) {
            const auto bound = (corner & (SizeType(1u) << j))
                ? chart[j].upper_bound() : chart[j].lower_bound();
            point[j] = B(Dyadic(bound), precision);
        }
        const auto actual = endpoint(point);
        const auto expected = oracle(point, elapsed);
        if (actual.size() != expected.size())
            throw std::logic_error("Native precision benchmark changed the result dimension");
        for (SizeType j = 0u; j != actual.size(); ++j)
            if (!definitely(refines(expected[j], actual[j])))
                throw std::logic_error("Native precision benchmark failed analytic inclusion");
    }
}

//! \brief Continue the actual carried map, never restart from its range.
//! \details Keep the ordinary adaptive continuation constructor so the inherited
//! partition and bounding history survive. Reject a shortened step: this
//! fixed-grid performance checkpoint must compare identical workloads.
template<class Step>
ValidatedIntegrationStep trajectory(const Step& step,
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationRequest& first, const StepSizeType& duration,
    unsigned steps) {
    auto result = step(first);
    if (result.initial_time() != StepSizeType(0u) || result.time_step() != duration)
        throw std::logic_error("Native precision benchmark shortened the initial step");
    for (unsigned i = 1u; i != steps; ++i) {
        const auto start = result.final_time();
        const ValidatedIntegrationRequest next(field, result, suggest(duration));
        result = step(next);
        if (result.initial_time() != start || result.time_step() != duration)
            throw std::logic_error("Native precision benchmark shortened a continuation step");
    }
    return result;
}

template<class Run>
double measure(const Run& run, ValidatedIntegrationStep& result, unsigned repetitions) {
    const auto start = Clock::now();
    for (unsigned i = 0u; i != repetitions; ++i)
        result = run();
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repetitions;
}

double median(std::vector<double> timings) {
    std::sort(timings.begin(), timings.end());
    return timings[timings.size() / 2u];
}

template<class Solver, class Oracle>
void compare(const char* label, Solver& ordinary, Solver& multiple,
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedIntegrationRequest& first, const ExactBoxType& chart,
    const StepSizeType& duration, unsigned steps, unsigned repetitions,
    const Oracle& oracle) {
    const MultiplePrecision precision(53_bits);
    const FloatMP limit(0.125_x, precision);
    // Compare the same common acceptance and partition policy on both paths.
    IntegrationDetail::NumericalProducerTestAccess::enable(ordinary, 0u, ParameterPartitionPolicy::STATIC);
    IntegrationDetail::NumericalProducerTestAccess::enable(multiple, 0u, ParameterPartitionPolicy::STATIC);
    const auto run_dp = [&] {
        return trajectory([&](const auto& request) { return ordinary.step(request); },
                          field, first, duration, steps);
    };
    const auto run_mp = [&] {
        return trajectory([&](const auto& request) { return multiple.step_native(request, limit); },
                          field, first, duration, steps);
    };
    StepSizeType horizon(0u);
    for (unsigned i = 0u; i != steps; ++i)
        horizon = horizon + duration;
    auto dp_result = run_dp();
    auto mp_result = run_mp();
    verify<DPModel>(dp_result, chart, horizon, dp, oracle);
    verify<MPModel>(mp_result, chart, horizon, precision, oracle);
    std::vector<double> dp_times, mp_times;
    for (unsigned i = 0u; i != samples; ++i) {
        if (i % 2u == 0u) {
            dp_times.push_back(measure(run_dp, dp_result, repetitions));
            mp_times.push_back(measure(run_mp, mp_result, repetitions));
        } else {
            mp_times.push_back(measure(run_mp, mp_result, repetitions));
            dp_times.push_back(measure(run_dp, dp_result, repetitions));
        }
    }
    verify<DPModel>(dp_result, chart, horizon, dp, oracle);
    verify<MPModel>(mp_result, chart, horizon, precision, oracle);
    const auto dp_median = median(dp_times), mp_median = median(mp_times);
    const auto& dp_endpoint = checked_endpoint<DPModel>(dp_result, chart, horizon, dp);
    const auto& mp_endpoint = checked_endpoint<MPModel>(mp_result, chart, horizon, precision);
    std::cout << "TaylorPicard," << label << ',' << steps << ',' << horizon << ','
              << samples << ',' << repetitions << ','
              << dp_median / steps << ',' << mp_median / steps << ','
              << mp_median / dp_median << ','
              << dp_median << ',' << mp_median << ','
              << csv_error(dp_endpoint.error().raw()) << ','
              << csv_error(mp_endpoint.error().raw()) << std::endl;
}

void single_step_baseline() {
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
    const auto oracle = [](const auto& point, const auto& elapsed) {
        using B = std::decay_t<decltype(elapsed)>;
        return Vector<B>{point[0u] * exp(point[1u] * elapsed)};
    };
    compare("single_step_baseline", ordinary, multiple, field, request, chart, duration, 1u, 16u, oracle);
}

void coupled_polynomial_trajectory() {
    const ExactBoxType initial{{0.0625_x, 0.125_x}, {0.0625_x, 0.125_x}, {0.0625_x, 0.125_x}};
    const ExactBoxType parameters{{0.125_x, 0.25_x}};
    const auto chart = product(initial, parameters);
    const StepSizeType duration(0.03125_x);
    const auto x = EffectiveScalarMultivariateFunction::coordinate(5u, 0u);
    const auto y = EffectiveScalarMultivariateFunction::coordinate(5u, 1u);
    const auto z = EffectiveScalarMultivariateFunction::coordinate(5u, 2u);
    const auto p = EffectiveScalarMultivariateFunction::coordinate(5u, 4u);
    const ValidatedVectorMultivariateFunction field(
        EffectiveVectorMultivariateFunction{p*x, 2*p*y + sqr(x), 3*p*z + x*y});
    const ValidatedIntegrationRequest request(field, initial, StepSizeType(0u), suggest(duration), parameters);
    const MultiplePrecision precision(53_bits);
    // A matched hard degree cap avoids unbounded polynomial growth during
    // repeated composition. Both sweepers use the same exact dyadic threshold.
    const Sweeper<FloatDP> dp_sweeper = GradedThresholdSweeper<FloatDP>(dp, 8u, FloatDP(0x1p-40_x, dp));
    const Sweeper<FloatMP> mp_sweeper = GradedThresholdSweeper<FloatMP>(precision, 8u, FloatMP(0x1p-40_x, precision));
    const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(mp_sweeper));
    TaylorPicardIntegrator ordinary(StepMaximumError(0.125), dp_sweeper,
        DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
    TaylorPicardIntegrator multiple(ordinary);
    multiple.set_function_factory(factory);
    const auto oracle = [](const auto& point, const auto& elapsed) {
        using B = std::decay_t<decltype(elapsed)>;
        const auto& x0 = point[0u];
        const auto& y0 = point[1u];
        const auto& z0 = point[2u];
        const auto& parameter = point[3u];
        const auto e = exp(parameter * elapsed);
        return Vector<B>{x0*e,
                         sqr(e)*(y0 + sqr(x0)*elapsed),
                         sqr(e)*e*(z0 + x0*y0*elapsed + hlf(sqr(x0)*x0*sqr(elapsed)))};
    };
    compare("coupled_polynomial_trajectory", ordinary, multiple, field, request, chart, duration, 32u, 4u, oracle);
}

} // namespace

int main() {
    std::cout << std::setprecision(17)
              << "method,case,steps,horizon,samples,repetitions,dp53_us,mp53_us,mp_over_dp,"
                 "dp53_trajectory_us,mp53_trajectory_us,dp_endpoint_error,mp_endpoint_error\n";
    single_step_baseline();
    coupled_polynomial_trajectory();
    return 0;
}
