/***************************************************************************
 *            benchmark_taylor_composition_evidence.cpp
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

/** @file benchmarks/benchmark_taylor_composition_evidence.cpp
 *  @brief Matched Taylor substitution capture/replay cost and quality.
 */

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

#include "function/taylor_function.hpp"
#include "function/taylor_model.tpl.hpp"
#include "function/taylor_remainder_policy.hpp"
#include "native_precision_csv.hpp"

using namespace Ariadne;
using Ariadne::IntegrationBenchmark::csv_error;

namespace {

using Clock = std::chrono::steady_clock;
constexpr unsigned sample_count = 7u;
constexpr unsigned batch_repetitions = 8u;

//! \brief One local benchmark, not a complete integration step.
template<class Raw>
void compare(const char* arithmetic, unsigned bits, typename Raw::PrecisionType precision,
             unsigned exponent, bool include_misses, SizeType reuse_count) {
    using Patch = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
    using Radius = typename Patch::ErrorType;
    using X = Bounds<Raw>;
    using Evidence = TaylorCompositionDetail::VectorCompositionEvidence<Raw>;
    const Sweeper<Raw> exact = TrivialSweeper<Raw>(precision);
    const Sweeper<Raw> carried = GradedThresholdSweeper<Raw>(
        precision, 8u, Raw(0x1p-30_x, precision));
    const BoxDomainType chart{{-2, 2}, {-2, 2}};
    const BoxDomainType source_chart{{-1, 1}, {-1, 1}};
    const Patch coordinates = Patch::identity(chart, exact);
    const auto u = coordinates[0u];
    const auto v = coordinates[1u];
    auto power = u;
    for (unsigned k = 1u; k != exponent; ++k) power = power * u;
    const Patch outer({power + u * v, v * v + u});
    const Patch source = Patch::identity(source_chart, carried);
    const auto x = source[0u];
    const auto y = source[1u];
    Patch original({x / X(8u, precision) + sqr(y) / X(16u, precision),
                    y / X(8u, precision) + x * y / X(16u, precision)});
    original.set_properties(carried);
    const Raw initial_radius(0.0625_x, precision);
    original.model(0u).set_error(Radius(initial_radius));
    original.model(1u).set_error(Radius(initial_radius));
    std::vector<Patch> inputs;
    inputs.reserve(reuse_count + 1u);
    inputs.push_back(original);
    for (SizeType i = 0u; i != reuse_count; ++i) {
        auto candidate = original;
        // Exact dyadic sequence, independent of future composition results.
        const Raw radius = (X(initial_radius) / X(1u << (1u + i % 4u), precision)).upper_raw();
        candidate.model(0u).set_error(Radius(radius));
        candidate.model(1u).set_error(Radius(radius));
        if (include_misses && i % 2u == 1u) {
            candidate.model(0u) += X(0.03125_x, precision);
        }
        inputs.push_back(std::move(candidate));
    }
    const auto capture = [&] {
        // Preserve the ordinary patch containment check; capture adds the
        // certified physical chart and records the existing substitution.
        if (!definitely(subset(inputs.front().codomain(), outer.domain())))
            throw std::logic_error("Invalid matched Taylor fixture");
        return Evidence::capture_physical(outer.models(), outer.domain(), inputs.front().models());
    };
    const auto replay = [&](const Evidence& evidence, const Patch& candidate) -> std::optional<Patch> {
        if (!TaylorRemainderDetail::fixed_composition_operand_matches(inputs.front(), candidate, false) ||
            !definitely(subset(candidate.codomain(), outer.domain()))) return std::nullopt;
        std::vector<Radius> inner_errors, outer_errors;
        for (SizeType i = 0u; i != candidate.result_size(); ++i)
            inner_errors.push_back(candidate.model(i).error());
        for (SizeType i = 0u; i != outer.result_size(); ++i)
            outer_errors.push_back(outer.model(i).error());
        auto result = evidence.replay(inner_errors, outer_errors);
        if (!result) return std::nullopt;
        return Patch(candidate.domain(), *result);
    };

    // Untimed checks retain native radii, compare fixed expansions and
    // verify sample enclosures of the actual polynomial field independently.
    const auto evidence = capture();
    const Patch captured(inputs.front().domain(), evidence.result());
    if (!same(captured, compose(outer, inputs.front())))
        throw std::logic_error("Captured first composition differs from ordinary result");
    SizeType hits = 0u;
    for (SizeType i = 1u; i != inputs.size(); ++i) {
        const auto ordinary = compose(outer, inputs[i]);
        const auto reused = replay(evidence, inputs[i]);
        if (reused) ++hits;
        const auto& result = reused ? *reused : ordinary;
        for (SizeType j = 0u; j != result.result_size(); ++j) {
            if (!same(result.model(j).expansion(), ordinary.model(j).expansion()) ||
                !TaylorCompositionDetail::valid_remainder_radius(result.model(j).error(), precision))
                throw std::logic_error("Invalid fixed-polynomial replay");
            std::cout << "QUALITY," << arithmetic << ',' << bits << ',' << exponent << ','
                      << include_misses << ',' << reuse_count << ',' << i << ',' << j << ','
                      << reused.has_value() << ',' << csv_error(ordinary.model(j).error().raw()) << ','
                      << csv_error(result.model(j).error().raw()) << '\n';
        }
        for (int side : {-1, 0, 1}) {
            const Vector<X> point{X(side, precision), X(-side, precision)};
            const auto inner_value = inputs[i](point);
            const auto observed = result(point);
            // The independent sample uses the fixed inner polynomial
            // values plus interior perturbations, not a dependency-losing
            // product of full interval enclosures.
            auto centre = inputs[i];
            for (SizeType j = 0u; j != centre.result_size(); ++j)
                centre.model(j).set_error(Radius(Raw(0u, precision)));
            const auto values = centre(point);
            for (int sign : {-1, 1}) {
                Vector<X> displaced(2u, X(0u, precision));
                for (SizeType j = 0u; j != 2u; ++j) {
                    const X shift = X(sign, precision) * X(inputs[i].model(j).error().raw()) / X(2u, precision);
                    displaced[j] = values[j] + shift;
                    if (!definitely(refines(displaced[j], inner_value[j])))
                        throw std::logic_error("Invalid sample perturbation");
                }
                const auto expected = outer(displaced);
                for (SizeType j = 0u; j != result.result_size(); ++j)
                    if (!definitely(refines(expected[j], observed[j])))
                        throw std::logic_error("Replay failed analytic sample enclosure");
            }
        }
    }
    const SizeType expected_hits = include_misses ? (reuse_count + 1u) / 2u : reuse_count;
    if (hits != expected_hits) throw std::logic_error("Unexpected matched reuse count");

    Raw checksum(0u, precision);
    const auto consume = [&](const Patch& result) {
        checksum = add(up, checksum, result.model(0u).error().raw());
    };
    // A: no capture. B: capture the mandatory result, then ordinary updates.
    // C: capture the same mandatory result, guard/replay or ordinary fallback.
    // All modes pay for exactly the same requested sequence, including
    // output construction, compatibility checks and evidence destruction.
    const auto run = [&](unsigned mode) {
        if (mode == 0u) {
            for (const auto& input : inputs) consume(compose(outer, input));
            return;
        }
        const auto recorded = capture();
        consume(Patch(inputs.front().domain(), recorded.result()));
        for (SizeType i = 1u; i != inputs.size(); ++i) {
            if (mode == 2u) {
                if (auto reused = replay(recorded, inputs[i])) {
                    consume(*reused);
                    continue;
                }
            }
            consume(compose(outer, inputs[i]));
        }
    };
    std::vector<double> timings[3];
    for (unsigned sample = 0u; sample != sample_count; ++sample) {
        for (unsigned offset = 0u; offset != 3u; ++offset) {
            const unsigned mode = (sample + offset) % 3u;
            const auto start = Clock::now();
            for (unsigned repeat = 0u; repeat != batch_repetitions; ++repeat) run(mode);
            timings[mode].push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count()
                                    / batch_repetitions);
        }
    }
    for (auto& values : timings) std::sort(values.begin(), values.end());
    std::cout << "TIMING," << arithmetic << ',' << bits << ',' << exponent << ',' << include_misses << ','
              << reuse_count << ',' << hits << ',' << sample_count << ',' << batch_repetitions << ','
              << timings[0][sample_count / 2u] << ',' << timings[1][sample_count / 2u] << ','
              << timings[2][sample_count / 2u] << ',' << csv_error(checksum) << std::endl;
}

template<class Raw>
void campaign(const char* arithmetic, unsigned bits, typename Raw::PrecisionType precision) {
    for (unsigned exponent : {2u, 6u})
        for (SizeType reuse_count : {0u, 1u, 4u, 16u})
            for (bool misses : {false, true}) {
                if (misses && reuse_count < 2u) continue;
                compare<Raw>(arithmetic, bits, precision, exponent, misses, reuse_count);
            }
}

} // namespace

int main() {
    std::cout << std::setprecision(17)
              << "# QUALITY,arithmetic,bits,degree,mixed_hits,reuse_count,update,output,hit,ordinary_radius,replay_or_fallback_radius\n"
              << "# TIMING,arithmetic,bits,degree,mixed_hits,reuse_count,hits,samples,repetitions,ordinary_us,capture_us,replay_us,checksum\n";
    campaign<FloatDP>("DP", 53u, dp);
    campaign<FloatMP>("MP", 53u, MultiplePrecision(53_bits));
    campaign<FloatMP>("MP", 128u, MultiplePrecision(128_bits));
    return 0;
}
