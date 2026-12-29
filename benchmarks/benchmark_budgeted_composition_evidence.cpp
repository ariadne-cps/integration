/***************************************************************************
 *            benchmark_budgeted_composition_evidence.cpp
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

/** @file benchmarks/benchmark_budgeted_composition_evidence.cpp
 *  @brief Matched local budget capture and affine replay costs.
 */
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "function/taylor_remainder_policy.hpp"
#include "native_precision_csv.hpp"

using namespace Ariadne;
using namespace Ariadne::TaylorRemainderDetail;
using Ariadne::IntegrationBenchmark::csv_error;

namespace {

//! \brief Compare the same mandatory composition and subsequent candidates.
template<class State, class Capture, class Ordinary, class Replay, class Quality>
void compare(const char* policy, const char* arithmetic, unsigned bits, bool retry,
             const std::vector<State>& inputs, Capture capture, Ordinary ordinary,
             Replay replay, Quality quality) {
    const auto recorded = capture(inputs.front());
    quality(recorded.first, ordinary(inputs.front()));
    SizeType hits = 0u;
    for (SizeType i = 1u; i != inputs.size(); ++i) {
        const auto result = replay(recorded.second, inputs[i]);
        if (result) {
            ++hits;
            quality(*result, ordinary(inputs[i]));
        }
    }
    if (hits != inputs.size() - 1u) throw std::logic_error("Unexpected budget replay rejection");
    std::vector<double> times[3];
    const auto run = [&](unsigned mode) {
        if (mode == 0u) {
            for (const auto& input : inputs) (void)ordinary(input);
        } else {
            const auto evidence = capture(inputs.front());
            for (SizeType i = 1u; i != inputs.size(); ++i) {
                if (mode == 2u && replay(evidence.second, inputs[i])) continue;
                (void)ordinary(inputs[i]);
            }
        }
    };
    for (unsigned sample = 0u; sample != 7u; ++sample) {
        for (unsigned rotation = 0u; rotation != 3u; ++rotation) {
            const unsigned mode = (sample + rotation) % 3u;
            const auto start = std::chrono::steady_clock::now();
            for (unsigned repeat = 0u; repeat != 16u; ++repeat) run(mode);
            times[mode].push_back(std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count() / 16.0);
        }
    }
    for (auto& values : times) std::sort(values.begin(), values.end());
    std::cout << "TIMING," << policy << ',' << arithmetic << ',' << bits << ',' << retry << ','
              << hits << ',' << times[0][3u] << ',' << times[1][3u] << ',' << times[2][3u] << std::endl;
}

//! \brief Use the qualified Function fixture with actual threshold retries.
template<class Raw>
void campaign(const char* arithmetic, unsigned bits, typename Raw::PrecisionType pr) {
    using PR = typename Raw::PrecisionType;
    using X = Bounds<Raw>;
    using S = ValidatedVectorTaylorFunction<Raw, SymbolicRemainderPolicy>;
    using P = typename S::Polynomial;
    using R = typename S::Remainder;
    using E = typename P::ErrorType;
    using Report = PhysicalCompositionBudgetReport<PR>;
    const Raw zero(0u, pr), one(1u, pr);
    const Raw threshold(0.03125_x, pr), eighth(0.125_x, pr);
    const Sweeper<Raw> exact = TrivialSweeper<Raw>(pr);
    const Sweeper<Raw> carried = GradedThresholdSweeper<Raw>(pr, 2u, threshold);
    const P identity = P::identity(BoxDomainType{{-1, 1}}, exact);
    const auto x = identity[0u];
    P polynomial({x * X(eighth)});
    polynomial.set_properties(carried);
    const P outer({x, sqr(x)});
    const Matrix<X> output(1u, 2u, X(one));
    const Vector<Raw> offset(1u, one);
    const SymbolicRemainderPolicy policy(8u);
    const R fresh = R::from_bounds(Vector<X>(1u, X(neg(eighth), eighth)));
    for (bool retry : {false, true}) {
        const std::vector<Raw> targets(2u, retry ? Raw(0.0078125_x, pr) : threshold);
        for (SizeType count : {0u, 1u, 4u, 16u}) {
            std::vector<P> intervals;
            std::vector<S> symbolic;
            for (SizeType i = 0u; i <= count; ++i) {
                const Raw radius = (X(eighth) / X(1u << (i % 4u), pr)).upper_raw();
                auto inner = polynomial;
                inner.model(0u).set_error(E(radius));
                intervals.push_back(inner);
                symbolic.emplace_back(polynomial, R::from_bounds(Vector<X>(1u, X(neg(radius), radius))), policy);
            }
            const auto verify = [&](const Report& report, bool reused) {
                if (!report.physical_certified || report.local.reused_local_evidence != reused)
                    throw std::logic_error("Invalid physical budget report");
                if (!reused && (report.local.attempts.at(1u).size() > 1u) != retry)
                    throw std::logic_error("Unexpected local retry fixture");
            };
            compare("interval", arithmetic, bits, retry, intervals,
                [&](const P& inner) {
                    Report report;
                    auto result = IntervalCompositionEvidence<Raw>::capture_affine(output, offset, outer, inner, targets, report);
                    verify(report, false);
                    return result;
                },
                [&](const P& inner) {
                    Report report;
                    auto result = compose_affine_with_budget(output, offset, outer, inner, targets, report);
                    verify(report, false);
                    return result;
                },
                [&](const auto& evidence, const P& inner) {
                    Report report;
                    auto result = evidence.replay_affine(output, offset, outer, inner, targets, report);
                    if (result) verify(report, true);
                    return result;
                },
                [](const P& actual, const P& expected) {
                    if (!same(actual, expected)) throw std::logic_error("Interval replay quality mismatch");
                });
            compare("symbolic", arithmetic, bits, retry, symbolic,
                [&](const S& inner) {
                    Report report;
                    auto result = S::capture_affine_composition_with_budget(output, offset, outer, inner, targets, policy, report, {}, &fresh);
                    verify(report, false);
                    return result;
                },
                [&](const S& inner) {
                    Report report;
                    auto result = compose_affine_with_budget(output, offset, outer, inner, targets, policy, report, {}, &fresh);
                    verify(report, false);
                    return result;
                },
                [&](const auto& evidence, const S& inner) {
                    Report report;
                    auto result = evidence.replay_affine_with_budget(output, offset, outer, inner, targets, policy, report, &fresh);
                    if (result) verify(report, true);
                    return result;
                },
                [&](const S& actual, const S& expected) {
                    if (!same(actual.polynomial_part(), expected.polynomial_part()) ||
                        actual.symbolic_remainder().support(Vector<Raw>(1u, one)).raw() !=
                        expected.symbolic_remainder().support(Vector<Raw>(1u, one)).raw() ||
                        actual.symbolic_remainder().support(Vector<Raw>(1u, neg(one))).raw() !=
                        expected.symbolic_remainder().support(Vector<Raw>(1u, neg(one))).raw())
                        throw std::logic_error("Symbolic replay quality mismatch");
                });
        }
    }
}

} // namespace

int main() {
    std::cout << std::setprecision(17)
              << "# TIMING,policy,arithmetic,bits,retry,hits,ordinary_us,capture_us,replay_us\n";
    campaign<FloatDP>("DP", 53u, dp);
    campaign<FloatMP>("MP", 53u, MultiplePrecision(53_bits));
    campaign<FloatMP>("MP", 128u, MultiplePrecision(128_bits));
}
