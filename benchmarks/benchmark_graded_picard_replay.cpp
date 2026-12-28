/***************************************************************************
 *            benchmark_graded_picard_replay.cpp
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

/** @file benchmarks/benchmark_graded_picard_replay.cpp
 *  @brief Local matched-input cost and quality discriminator for G4 image replay.
 */

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#include "ariadne-integration.hpp"
#include "function/taylor_function.hpp"
#include "native_precision_csv.hpp"
#include "../src/picard_flow_evidence.hpp"

using namespace Ariadne;
using namespace Ariadne::IntegrationDetail;

namespace {

using Clock = std::chrono::steady_clock;
using Ariadne::IntegrationBenchmark::csv_error;
constexpr unsigned samples = 5u;
constexpr unsigned repetitions = 2u;

template<class Run>
double measure(const Run& run) {
    const auto start = Clock::now();
    for (unsigned i = 0u; i != repetitions; ++i)
        run();
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repetitions;
}

double median(std::vector<double> timings) {
    std::sort(timings.begin(), timings.end());
    return timings[timings.size() / 2u];
}

//! \brief Compare the same retained input tubes, not two adaptive trajectories.
//! \details Include fresh defect construction under the selected policy in replay preparation.
//! Report nonstationary and already exact-fixed cases instead of silently
//! treating them as opportunities for a changing-radius replay.
template<class Raw, class Model>
void compare(const char* label, const char* arithmetic, unsigned bits, typename Raw::PrecisionType precision,
             const ValidatedVectorMultivariateFunction& field, const ExactBoxType& initial,
             DegreeType graded_order, const Raw& threshold, BoundingMethod defect_method, bool sweep_defect) {
    const char* sweeper_label = sweep_defect ? "graded" : "unswept";
    const char* method_label = defect_method == BoundingMethod::Native ? "native" : "bernstein";
    std::cout << "BEGIN," << label << ',' << arithmetic << ',' << bits << ',' << graded_order << ','
              << csv_error(threshold) << ',' << method_label << ',' << sweeper_label << std::endl;
    const StepSizeType h(0.03125_x);
    const SeriesFlowChart chart{initial, ExactIntervalType(0u, h), ExactBoxType(0u), std::nullopt};
    const Sweeper<Raw> sweeper = GradedThresholdSweeper<Raw>(precision, graded_order, threshold);
    const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<TaylorModel<ValidatedTag, Raw>>(sweeper));
    const ValidatedVectorMultivariateFunctionPatch mapping(Model::identity(initial, sweeper));
    GradedTaylorPicardIntegrator solver(StepMaximumError(1e-6), Order(graded_order));
    solver.set_function_factory(factory);
    solver.set_maximum_error_refinement_iterations(6u);
    const auto candidate = [&]() {
        if constexpr (std::is_same_v<Raw, FloatDP>)
            return prepare_dp_graded_picard_candidate(solver, field, mapping, chart);
        else
            return prepare_mp_graded_picard_candidate(solver, field, mapping, chart);
    }();
    const auto& point = candidate.point();
    const SizeType n = point.result_size();
    const SizeType updates = candidate.previous().size();
    const auto report_status = [&](const char* status) {
        std::cout << "STATUS," << label << ',' << arithmetic << ',' << bits << ',' << graded_order << ','
                  << csv_error(threshold) << ',' << updates << ',' << status << ',' << method_label << ',' << sweeper_label << std::endl;
    };
    if (updates == 0u || candidate.native_update_radii.size() != updates)
        throw std::logic_error("Missing native graded Picard recurrence");
    // Use the maximal stationary suffix. The first update of this suffix
    // would still have been computed normally to establish stationarity;
    // this benchmark isolates candidate replay cost, not solver acceptance.
    SizeType begin = updates;
    while (begin != 0u && same_picard_model(candidate.previous()[begin - 1u], point))
        --begin;
    if (begin == updates) {
        report_status("nonstationary");
        return;
    }
    const auto input_radii = [&](SizeType k) -> const std::vector<Raw>& {
        return k == 0u ? candidate.native_trial_radii : candidate.native_update_radii[k - 1u];
    };
    std::vector<Raw> cap(n, Raw(0u, precision));
    std::vector<SizeType> selected;
    for (SizeType k = begin; k != updates; ++k) {
        bool changing = false;
        for (SizeType j = 0u; j != n; ++j) {
            const auto& r = input_radii(k)[j];
            if (!is_finite(r) || !is_finite(candidate.native_update_radii[k][j])) {
                report_status("nonfinite");
                return;
            }
            if (r > cap[j]) cap[j] = r;
            if (r != candidate.native_update_radii[k][j]) changing = true;
        }
        // Exclude exact fixed images already covered by the production shortcut.
        if (changing) selected.push_back(k);
    }
    if (selected.empty()) {
        report_status("fixed-tube");
        return;
    }
    const auto wide_domain = point.domain();
    const FlowStepModelType identity = factory.create_projection(wide_domain, range(0u, n));
    const FlowStepModelType suffix = factory.create_projection(wide_domain, picard_argument_suffix(field, chart));
    const auto native_image = [&](SizeType k) -> Model {
        auto input = point;
        for (SizeType j = 0u; j != n; ++j)
            input.model(j).set_error(Error<Raw>(input_radii(k)[j]));
        const ValidatedVectorMultivariateFunctionPatch phi(input);
        const FlowStepModelType image = antiderivative(compose(field, join(phi, suffix)), n) + identity;
        return native_picard_model<Model>(image);
    };
    const Raw duration(Dyadic(h), precision);
    const std::optional<Sweeper<Raw>> auxiliary_sweeper = sweep_defect
        ? std::optional<Sweeper<Raw>>(sweeper) : std::nullopt;
    const auto prepare = [&]() {
        const TypedGradedPicardRecurrence<Model> recurrence(field,
            native_picard_model<Model>(identity), native_picard_model<Model>(suffix),
            std::vector<Model>{point}, point, auxiliary_sweeper);
        return prepare_picard_bounded_image_replay(field, recurrence.defects().inclusion, duration, cap, defect_method);
    };
    // A separate untimed profiled preparation identifies the inclusive
    // stages without adding timer overhead to the paired measurements.
    AffineStepProfile preparation_profile;
    const auto replay = [&]() {
        ScopedAffineStepProfile scope(&preparation_profile);
        return prepare();
    }();
    if (!replay) {
        report_status("replay-unavailable");
        return;
    }
    for (const auto stage : {AffineProfileStage::PicardAuxiliary, AffineProfileStage::PicardDefectConstruction,
                             AffineProfileStage::PicardPointRange, AffineProfileStage::PicardJacobian,
                             AffineProfileStage::PicardDefectRange}) {
        const auto& measurement = preparation_profile.measurements[static_cast<std::size_t>(stage)];
        std::cout << "PROFILE," << label << ',' << arithmetic << ',' << bits << ',' << graded_order << ','
                  << csv_error(threshold) << ',' << method_label << ',' << affine_profile_stage_name(stage) << ','
                  << measurement.calls << ',' << measurement.seconds * 1e6 << ',' << sweeper_label << std::endl;
    }
    for (const auto k : selected) {
        const auto image = native_image(k);
        const auto native = picard_component_radii(image);
        if (!same_picard_model(series_point_reference(image), point))
            throw std::logic_error("Native replay comparison changed the stationary point");
        const auto bound = replay->apply(input_radii(k));
        if (!bound) throw std::logic_error("Prepared replay rejected a capped input");
        for (SizeType j = 0u; j != n; ++j) {
            if (native[j] != candidate.native_update_radii[k][j])
                throw std::logic_error("Native replay comparison changed the retained radius");
            std::cout << "QUALITY," << label << ',' << arithmetic << ',' << bits << ',' << graded_order << ','
                      << csv_error(threshold) << ',' << k << ',' << j << ','
                      << csv_error(input_radii(k)[j]) << ',' << csv_error(native[j]) << ','
                      << csv_error((*bound)[j]) << ',' << csv_error(cap[j]) << ',' << method_label << ',' << sweeper_label << '\n';
        }
    }
    std::cout.flush();
    // Consume every result in the timed blocks. Alternate the order of the
    // native and preparation-inclusive replay blocks across samples.
    Raw checksum(0u, precision);
    const auto run_native = [&]() {
        for (const auto k : selected) {
            const auto image = native_image(k);
            checksum = add(up, checksum, image.model(0u).error().raw());
        }
    };
    const auto run_preparation = [&]() {
        const auto prepared = prepare();
        if (!prepared) throw std::logic_error("Replay preparation changed during timing");
        const auto bound = prepared->apply(input_radii(selected.front()));
        if (!bound) throw std::logic_error("Replay rejected a capped input");
        checksum = add(up, checksum, (*bound)[0u]);
    };
    const auto run_replay = [&]() {
        for (const auto k : selected) {
            const auto bound = replay->apply(input_radii(k));
            if (!bound) throw std::logic_error("Replay rejected a capped input");
            checksum = add(up, checksum, (*bound)[0u]);
        }
    };
    const auto run_total = [&]() {
        const auto prepared = prepare();
        if (!prepared) throw std::logic_error("Replay preparation changed during timing");
        for (const auto k : selected) {
            const auto bound = prepared->apply(input_radii(k));
            if (!bound) throw std::logic_error("Replay rejected a capped input");
            checksum = add(up, checksum, (*bound)[0u]);
        }
    };
    std::vector<double> native_times, total_times, first_times, replay_times;
    for (unsigned i = 0u; i != samples; ++i) {
        if (i % 2u == 0u) {
            native_times.push_back(measure(run_native));
            total_times.push_back(measure(run_total));
        } else {
            total_times.push_back(measure(run_total));
            native_times.push_back(measure(run_native));
        }
        first_times.push_back(measure(run_preparation));
        replay_times.push_back(measure(run_replay));
    }
    std::cout << "TIMING," << label << ',' << arithmetic << ',' << bits << ',' << graded_order << ','
              << csv_error(threshold) << ',' << updates << ',' << selected.size() << ','
              << samples << ',' << repetitions << ',' << median(native_times) << ','
              << median(total_times) << ',' << median(first_times) << ',' << median(replay_times) << ','
              << csv_error(checksum) << ',' << method_label << ',' << sweeper_label << std::endl;
    report_status("compared");
}

template<class Raw, class Model>
void campaign(const char* arithmetic, unsigned bits, typename Raw::PrecisionType precision,
              BoundingMethod defect_method, bool sweep_defect) {
    const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
    const auto u = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
    const auto v = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
    const ExactBoxType scalar{{0.125_x, 0.25_x}};
    const ExactBoxType coupled{{0.125_x, 0.25_x}, {0.25_x, 0.375_x}};
    for (const DegreeType graded_order : {DegreeType{2u}, DegreeType{4u}, DegreeType{8u}}) {
        for (const Raw& threshold : {Raw(0u, precision), Raw(0x1p-40_x, precision)}) {
            compare<Raw, Model>("constant", arithmetic, bits, precision,
                ValidatedVectorMultivariateFunction(EffectiveVectorMultivariateFunction{x * 0u + 0.125_x}),
                scalar, graded_order, threshold, defect_method, sweep_defect);
            compare<Raw, Model>("linear", arithmetic, bits, precision,
                ValidatedVectorMultivariateFunction(EffectiveVectorMultivariateFunction{x}),
                scalar, graded_order, threshold, defect_method, sweep_defect);
            compare<Raw, Model>("coupled-polynomial", arithmetic, bits, precision,
                ValidatedVectorMultivariateFunction(EffectiveVectorMultivariateFunction{sqr(u), u + v}),
                coupled, graded_order, threshold, defect_method, sweep_defect);
            compare<Raw, Model>("analytic", arithmetic, bits, precision,
                ValidatedVectorMultivariateFunction(EffectiveVectorMultivariateFunction{sin(x)}),
                scalar, graded_order, threshold, defect_method, sweep_defect);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view mode = argc >= 2 ? std::string_view(argv[1]) : std::string_view("--native");
    const std::string_view policy = argc >= 3 ? std::string_view(argv[2]) : std::string_view("--swept");
    if (argc > 3 || (mode != "--native" && mode != "--bernstein" && mode != "--both") ||
        (policy != "--swept" && policy != "--unswept")) {
        std::cerr << "Usage: benchmark_graded_picard_replay [--native|--bernstein|--both] [--swept|--unswept]\n";
        return 2;
    }
    std::cout << std::setprecision(17)
              << "# BEGIN,case,arithmetic,bits,order,threshold,defect_bounding,defect_sweeper\n"
              << "# STATUS,case,arithmetic,bits,order,threshold,retained_updates,status,defect_bounding,defect_sweeper\n"
              << "# QUALITY,case,arithmetic,bits,order,threshold,update,component,input_radius,native_radius,replay_radius,cap,defect_bounding,defect_sweeper\n"
              << "# PROFILE,case,arithmetic,bits,order,threshold,defect_bounding,stage,calls,us,defect_sweeper\n"
              << "# TIMING,case,arithmetic,bits,order,threshold,retained_updates,compared_updates,samples,repetitions,"
                 "native_batch_us,replay_with_preparation_batch_us,prepare_plus_first_us,replay_only_batch_us,checksum,defect_bounding,defect_sweeper\n"
              << std::flush;
    const auto run = [policy](BoundingMethod defect_method) {
        const bool sweep_defect = policy == "--swept";
        campaign<FloatDP, ValidatedVectorMultivariateTaylorFunctionModelDP>("DP", 53u, dp, defect_method, sweep_defect);
        campaign<FloatMP, ValidatedVectorMultivariateTaylorFunctionModelMP>("MP", 53u, MultiplePrecision(53_bits), defect_method, sweep_defect);
        campaign<FloatMP, ValidatedVectorMultivariateTaylorFunctionModelMP>("MP", 128u, MultiplePrecision(128_bits), defect_method, sweep_defect);
    };
    if (mode != "--bernstein") run(BoundingMethod::Native);
    if (mode != "--native") run(BoundingMethod::Bernstein);
    return 0;
}
