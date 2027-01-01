/***************************************************************************
 *            tests/test_output_compression.cpp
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

/** @file tests/test_output_compression.cpp
 *  @brief Scoped output compression, acceptance, and rollback regressions.
 */

#include <iostream>
#include <new>
#include <string>
#include <string_view>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../src/coordinated_accuracy_controller.hpp"
#include "../src/native_parameter_step.hpp"
#include "../src/native_interval_affine_frame.hpp"
#include "../src/native_affine_completion.hpp"
#include "../src/step_orchestration.hpp"
#include "../src/numerical_producer.hpp"
#include "../src/affine_step_profile.hpp"
#include "../src/bounding_search_context.hpp"
#include "../src/posterior_flow_evidence.hpp"
#include "../src/series_flow_evidence.hpp"
#include "../src/picard_flow_evidence.hpp"
#include "function/formula.hpp"
#include "function/taylor_function.hpp"
#include "integration/posterior_correction.hpp"
#include "integration/coordinated_integration_controller.hpp"
#include "ariadne-integration.hpp"
#include "ariadne-testing.hpp"
#include "logging/test_runner.hpp"
#include "common_equation_producers.hpp"
#include "native_parameter_test_support.hpp"
#include "native_proof_test_fixture.hpp"
#include "step_orchestration_test_support.hpp"

using namespace Ariadne;

namespace {

using Ariadne::Testing::for_each_common_equation_producer;

using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPBounds;
using Ariadne::Testing::NativeParameterSupport::NativeParameterTestDPModel;
using Ariadne::Testing::NativeParameterSupport::native_test_error;
using Ariadne::Testing::NativeParameterSupport::BoundingCandidate;

using IntegrationDetail::NativeParameterStepTrial;
using IntegrationDetail::certify_native_parameter_step;

using Ariadne::Testing::NativeParameterSupport::NativeProofFixture;

using Ariadne::Testing::NativeParameterSupport::AlternativeProducerFixture;
using Ariadne::Testing::NativeParameterSupport::Candidate;
using Ariadne::Testing::NativeParameterSupport::make_candidate;
using Ariadne::Testing::NativeParameterSupport::certify_correction;

class TestOutputCompression : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Replay compressed interval operands without projecting an MP range to DP.
    //! \brief Replay compressed symbolic operands using the original correlated state.
    void test_mp_compressed_symbolic_maps() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const ExactBoxType local{{-1, 1}, {-1, 1}};
        const StepSizeType start(0.5_x), h(0.125_x);
        const ExactIntervalType slab(0u, h);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x[0u]-x[0u], x[1u]-x[1u]});
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const FloatMP zero(0u, precision), one(1u, precision), inherited(0.0625_x, precision);
            const FloatMP small(0.0078125_x, precision), threshold(0.015625_x, precision);
            const FloatMP limit(0.03125_x, precision);
            const State previous(M::identity(chart, exact),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, inherited),
                    Vector<FloatMP>(2u, zero)), SymbolicRemainderPolicy(16u));
            const auto coordinates = M::identity(local, exact);
            const M point({coordinates[0u] + sqr(coordinates[0u]) * B(small), coordinates[1u]});
            const TypedNativeParameterAdditiveMaps<M> points{{embed(point, slab)}, point};
            // For a stationary ODE the small quadratic perturbation is
            // bounded by small everywhere on the reference rectangle.
            const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{small, zero}}, {small, zero}};
            auto maps = PreparedSymbolicComposition::assemble_native<FloatMP>(points, correction,
                previous, nullptr, start, h, 2u, false, ExactBoxType(0u), start,
                TypedNativeParameterOutputCompression<FloatMP>{threshold, limit});
            const auto fresh = maps.fresh;
            const auto original = materialize_native_step_maps(h, maps);
            const ValidatedIntegrationRequest numerical(field, native_symbolic_flow_domain(previous),
                suggest(h), start);
            auto compressed = compressed_native_output_maps(original, *fresh, numerical, &previous, nullptr);
            ARIADNE_TESTING_REQUIRE(compressed.has_value());
            ARIADNE_TESTING_REQUIRE(compressed->symbolic != nullptr && compressed->fresh != nullptr);
            ARIADNE_TESTING_PROVE(!compressed->fresh->interval_composition);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->fresh->correction.endpoint[0u], small);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->fresh->points->endpoint.model(0u).number_of_terms(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh->points->endpoint.model(0u).number_of_terms(), 2u);
            const auto result = materialize_native_step_maps(h, *compressed);
            const auto* flow = result.native_symbolic_continuation<FloatMP>();
            ARIADNE_TESTING_REQUIRE(flow != nullptr);
            const Vector<FloatMP> direction{one, -one};
            const auto check = [&](const State& branch) {
                ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                const auto value = branch(Vector<B>(2u, B(zero)));
                for (SizeType i = 0u; i != 2u; ++i) {
                    ARIADNE_TESTING_PROVE(refines(B(-inherited), value[i]));
                    ARIADNE_TESTING_PROVE(refines(B(inherited), value[i]));
                }
                ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(direction).raw() < inherited);
            };
            check(flow->reach_section(start + hlf(h)));
            check(flow->evolve_model());
            auto tentative = original;
            SizeType trials = 0u, fallbacks = 0u, completions = 0u;
            const auto accepted = complete_with_optional_native_compression<FloatMP>(
                tentative, fresh.get(), fresh.get(), numerical, false,
                [&](const auto& step, const auto& evidence) {
                    return compressed_native_output_maps(step, evidence, numerical, &previous, nullptr);
                },
                [&](auto&, const auto& evidence) {
                    ++trials;
                    ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.model(0u).number_of_terms(), 1u);
                },
                [&](bool attempted) {
                    ARIADNE_TESTING_PROVE(attempted);
                    ++fallbacks;
                },
                [&](auto&, const auto* evidence) {
                    ++completions;
                    return evidence == fresh.get();
                });
            ARIADNE_TESTING_PROVE(accepted);
            ARIADNE_TESTING_EXPECT_EQUAL(trials, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(fallbacks, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
            ARIADNE_TESTING_PROVE(tentative.native_symbolic_continuation<FloatMP>() ==
                original.native_symbolic_continuation<FloatMP>());
            ARIADNE_TESTING_EXPECT_EQUAL(tentative.native_evolve<FloatMP>()[0u].upper_bound().raw(),
                original.native_evolve<FloatMP>()[0u].upper_bound().raw());
        }
    }

    //! \brief Replay compressed interval operands without projecting an MP range to DP.
    void test_mp_compressed_interval_maps() {
        using namespace IntegrationDetail;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const MultiplePrecision precision(128_bits);
        const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
        const ExactBoxType chart{{-1, 1}};
        const StepSizeType h(0.125_x);
        const ExactIntervalType slab(0u, h);
        const auto coordinates = Model::identity(chart, exact);
        const FloatMP small(0.0078125_x, precision), radius(0.015625_x, precision);
        const FloatMP zero(0u, precision), threshold(0.015625_x, precision);
        const FloatMP limit(0.03125_x, precision);
        const Model point({coordinates[0u] + sqr(coordinates[0u]) * B(small)});
        const auto reach = embed(point, slab);
        const Model inner({coordinates[0u] * B(0.5_x, precision)});
        const ValidatedVectorMultivariateFunctionPatch mapping(inner);
        const TypedNativeParameterAdditiveMaps<Model> points{{reach}, point};
        const TypedNativeParameterErrorEnvelope<FloatMP> correction{{{radius}}, {radius}};
        using Composition = TypedNativeParameterAdditiveComposition<Model>;
        auto operands = std::make_shared<const Composition>(Composition{
            {native_additive_branch(reach, mapping, ExactBoxType(0u), 1u, slab)},
            native_additive_branch(point, mapping, ExactBoxType(0u), std::nullopt, std::nullopt)});
        auto maps = assemble_typed_native_additive_maps(prepare_native_additive_maps(*operands), correction,
            StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
        maps = retain_native_fresh_evidence(std::move(maps), points, correction, std::nullopt,
            operands, TypedNativeParameterOutputCompression<FloatMP>{threshold, limit});
        const auto fresh = maps.fresh;
        const auto original = materialize_native_step_maps(h, maps);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const ValidatedIntegrationRequest numerical(field, chart, suggest(h));
        auto compressed = compressed_native_output_maps(original, *fresh, numerical, nullptr, nullptr);
        ARIADNE_TESTING_REQUIRE(compressed.has_value());
        ARIADNE_TESTING_REQUIRE(compressed->fresh != nullptr);
        ARIADNE_TESTING_REQUIRE(compressed->fresh->interval_composition != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(compressed->fresh->points->endpoint.model(0u).number_of_terms(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(fresh->points->endpoint.model(0u).number_of_terms(), 2u);
        const auto result = materialize_native_step_maps(h, *compressed);
        // Reject the actual compressed operands at downstream completion.
        // Retry the untouched original representation, not a new covering.
        auto tentative = original;
        SizeType builds = 0u, trials = 0u, fallbacks = 0u, completions = 0u;
        const auto accepted = complete_with_optional_native_compression<FloatMP>(
            tentative, fresh.get(), fresh.get(), numerical, false,
            [&](const auto& step, const auto& evidence) {
                ++builds;
                return compressed_native_output_maps(step, evidence, numerical, nullptr, nullptr);
            },
            [&](auto&, const auto& evidence) {
                ++trials;
                ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.model(0u).number_of_terms(), 1u);
            },
            [&](bool attempted) {
                ARIADNE_TESTING_PROVE(attempted);
                ++fallbacks;
            },
            [&](auto&, const auto* evidence) {
                ++completions;
                return evidence == fresh.get();
            });
        ARIADNE_TESTING_PROVE(accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(builds, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(trials, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(fallbacks, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(completions, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(tentative.native_evolve<FloatMP>()[0u].upper_bound().raw(),
            original.native_evolve<FloatMP>()[0u].upper_bound().raw());
        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(result.native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
        for (const auto& sample : {B(-1, precision), B(0u, precision), B(1u, precision)}) {
            const auto arg = sample * B(0.5_x, precision);
            const auto actual = arg + sqr(arg) * B(small);
            const auto value = result.evolve_model()(Vector<B>{sample})[0u];
            ARIADNE_TESTING_PROVE(refines(actual - B(radius), value));
            ARIADNE_TESTING_PROVE(refines(actual + B(radius), value));
        }
        // A tight supplied MP tube can refuse the optional representation.
        const auto tight = numerical.with_native_mp_bounding_box(Vector<B>{B(-1, 1, precision)});
        ARIADNE_TESTING_PROVE(!compressed_native_output_maps(original, *fresh, tight, nullptr, nullptr).has_value());
        // Direct bound check distinguishes a native endpoint just beyond
        // the constraint even when both share the same outward DP view.
        const FloatMP tiny(0x1p-80_x, precision);
        const FloatMP one(1u, precision);
        const auto shifted = add(up, one, tiny);
        const FloatMPUpperBox box(1u, [&](SizeType) {
            return make_interval(B(zero, shifted));
        });
        const auto wider = numerical.with_native_mp_bounding_box(Vector<B>{B(zero, shifted)});
        const auto narrower = numerical.with_native_mp_bounding_box(Vector<B>{B(zero, one)});
        ARIADNE_TESTING_PROVE(native_compression_box_fits<FloatMP>(box, precision, wider));
        ARIADNE_TESTING_PROVE(!native_compression_box_fits<FloatMP>(box, precision, narrower));
    }

    //! \brief Exercise an opt-in MP producer through the real public transaction.
    //! \details For x'=0 the point x+small*x^2 differs from the exact
    //! stationary flow by at most small on the entire chart. The separate
    //! correction therefore certifies both reach and endpoint, independent
    //! of whether the optional sweep is accepted.
    void test_mp_optional_compression_transaction() {
        using namespace IntegrationDetail;
        using Model = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        using Points = TypedNativeParameterAdditiveMaps<Model>;
        using Proof = NativeParameterErrorProof<FloatMP, FloatMP>;
        struct Fixture final : IntegratorBase {
            struct Candidate {
                StepSizeType duration;
                ValidatedVectorMultivariateFunctionPatch mapping;
                Points points;
                FloatMP radius;
                const StepSizeType& time_step() const { return duration; }
                const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
            };
            mutable SizeType generations = 0u, proofs = 0u, assemblies = 0u;
            Fixture* clone() const override { return new Fixture(*this); }
            OutputStream& _write(OutputStream& os) const override { return os << "MPCompressionFixture"; }
            ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest&) const override {
                throw std::logic_error("Expected native MP dispatch");
            }
            std::unique_ptr<NumericalProducerInterface<FloatMP>> _mp_numerical_producer(const FloatMP& limit) const override {
                const auto precision = limit.precision();
                const auto generate = [this, precision](const FixedNumericalRequest& request) {
                    ++generations;
                    const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
                    const auto identity = Model::identity(request.initial(), exact);
                    const FloatMP small(0.0078125_x, precision);
                    const Model point({identity[0u] + sqr(identity[0u]) * B(small)});
                    const auto reach = embed(point, ExactIntervalType(0u, request.time_step()));
                    return std::optional(Candidate{request.time_step(),
                        ValidatedVectorMultivariateFunctionPatch(identity), Points{{reach}, point},
                        FloatMP(0.015625_x, precision)});
                };
                const auto certify = [this](const Candidate& candidate, const ExactBoxType&)
                    -> std::optional<Proof> {
                    ++proofs;
                    const TypedNativeParameterErrorEnvelope<FloatMP> correction{
                        {{candidate.radius}}, {candidate.radius}};
                    const auto errors = typed_native_additive_error_envelope(candidate.points, correction);
                    if (!errors) return std::nullopt;
                    return Proof{candidate.radius, *errors, *errors};
                };
                const auto assemble = [this, limit](const Candidate& candidate,
                    const std::vector<NativeParameterLeafCertificate<Proof>>& covering) {
                    ++assemblies;
                    const auto correction = covering_parameter_errors(covering, [](const Proof& proof) {
                        return TypedNativeParameterErrorEnvelope<FloatMP>{{{proof.native}}, {proof.native}};
                    });
                    auto maps = assemble_typed_native_additive_maps(candidate.points, correction,
                        StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
                    return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                        std::nullopt, nullptr, TypedNativeParameterOutputCompression<FloatMP>{
                            FloatMP(0.015625_x, limit.precision()), limit});
                };
                return make_numerical_producer<Candidate, FloatMP, FloatMP>(
                    StepSizeType(0.0625_x), limit, SizeType(0u), generate, certify, assemble);
            }
        };
        const ExactBoxType chart{{-1, 1}};
        const StepSizeType h(0.125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x});
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, chart, suggest(h)));
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            for (const bool compress : {false, true}) {
                Fixture fixture;
                const FloatMP limit(compress ? 0.03125_x : 0.015625_x, precision);
                const auto result = fixture.step_native(request, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.generations, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.proofs, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.assemblies, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                const auto* endpoint = dynamic_cast<const Model*>(result.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).number_of_terms(), compress ? 1u : 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).error().raw(),
                    FloatMP(compress ? 0.0234375_x : 0.015625_x, precision));
                for (const auto& sample : {B(-1, precision), B(0u, precision), B(1u, precision)}) {
                    ARIADNE_TESTING_PROVE(refines(sample, result.evolve_model()(Vector<B>{sample})[0u]));
                    ARIADNE_TESTING_PROVE(refines(sample, result.reach_models()[0u](
                        Vector<B>{sample, B(h, precision)})[0u]));
                }
            }

            // The real MP dispatcher must pass the fresh representation
            // being tried, not the original proof with compressed maps.
            for (const bool reject_compressed : {false, true}) {
                Fixture fixture;
                const FloatMP limit(0.03125_x, precision);
                SizeType completions = 0u;
                const auto accepted = NumericalProducerTestAccess::accept_mp_prepared(
                    fixture, PreparedNumericalStep(request), limit,
                    [&](ValidatedIntegrationStep& tentative, const TypedNativeParameterFreshEvidence<FloatMP>& evidence) {
                        ++completions;
                        const auto* endpoint = dynamic_cast<const Model*>(tentative.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        const auto terms = evidence.points->endpoint.model(0u).number_of_terms();
                        ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).number_of_terms(), terms);
                        ARIADNE_TESTING_EXPECT_EQUAL(evidence.points->endpoint.precision(), precision);
                        ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(terms, completions == 1u ? 1u : 2u);
                        return !reject_compressed || terms == 2u;
                    });
                ARIADNE_TESTING_EXPECT_EQUAL(completions, reject_compressed ? 2u : 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.generations, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.proofs, 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(fixture.assemblies, 1u);
                const auto* endpoint = dynamic_cast<const Model*>(accepted.evolve_model().raw_pointer());
                ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(0u).number_of_terms(), reject_compressed ? 2u : 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), h);
            }
            Fixture rejected;
            SizeType refusals = 0u;
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                NumericalProducerTestAccess::accept_mp_prepared(rejected,
                    PreparedNumericalStep(request), FloatMP(0.03125_x, precision),
                    [&](ValidatedIntegrationStep&, const TypedNativeParameterFreshEvidence<FloatMP>&) {
                        ++refusals;
                        return false;
                    }));
            ARIADNE_TESTING_EXPECT_EQUAL(refusals, 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.generations, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.proofs, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(rejected.assemblies, 1u);
        }
    }

    //! \brief Native MP compression must distinguish budgets below binary64 resolution.
    void test_mp_scoped_output_compression() {
        using namespace IntegrationDetail;
        using MPModel = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const ExactBoxType chart{{-1, 1}};
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const FloatMP small(0.0078125_x, precision), original_error(0.00390625_x, precision);
            const FloatMP threshold(0.015625_x, precision), limit(0.02734375_x, precision);
            const FloatMP correction(0.015625_x, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-60_x : 0x1p-80_x, precision);
            const FloatMP expected(0.01171875_x, precision);
            const auto coordinates = MPModel::identity(chart, exact);
            auto endpoint = MPModel({coordinates[0u] + sqr(coordinates[0u]) * FloatMPBounds(small)});
            endpoint.model(0u).set_error(FloatMPError(original_error));
            const auto reach = embed(endpoint, ExactIntervalType(0u, 1u));
            const TypedNativeParameterAdditiveMaps<MPModel> points{{reach}, endpoint};
            const TypedNativeParameterErrorEnvelope<FloatMP> radii{{{correction}}, {correction}};
            const auto below = sub(down, limit, delta);
            ARIADNE_TESTING_PROVE(below < limit);
            ARIADNE_TESTING_PROVE(!compress_native_additive_points(points, radii, threshold, below).has_value());
            const auto compressed = compress_native_additive_points(points, radii, threshold, limit);
            ARIADNE_TESTING_REQUIRE(compressed.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).number_of_terms(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).error().raw(), expected);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->reaches[0u].model(0u).error().raw(), expected);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), original_error);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).number_of_terms(), 2u);
            ARIADNE_TESTING_PROVE(native_additive_errors_fit(*compressed, radii, limit));
            ARIADNE_TESTING_PROVE(!native_additive_errors_fit(*compressed, radii, below));
            if (precision.bits() > 53u)
                ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(below, up, dp), FloatDP(limit, up, dp));
            const auto assembled = assemble_typed_native_additive_maps(*compressed, radii,
                StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            const auto* native = dynamic_cast<const MPModel*>(assembled.endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->model(0u).error().raw(), limit);
            for (const auto& sample : {FloatMPBounds(-1, precision), FloatMPBounds(0u, precision),
                                       FloatMPBounds(1u, precision)}) {
                const auto actual = sample + sqr(sample) * FloatMPBounds(small);
                const auto enclosure = assembled.endpoint(Vector<FloatMPBounds>{sample})[0u];
                ARIADNE_TESTING_PROVE(refines(actual - FloatMPBounds(correction), enclosure));
                ARIADNE_TESTING_PROVE(refines(actual + FloatMPBounds(correction), enclosure));
            }
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                compress_native_additive_points(points, radii, FloatMP(1u, other), limit));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                compress_native_additive_points(points, radii, threshold, FloatMP(1u, other)));
            auto malformed = radii;
            malformed.endpoint[0u] = FloatMP(0u, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                compress_native_additive_points(points, malformed, threshold, limit));
        }
    }

    //! \brief Optional point compression reserves, but does not absorb, fibre correction.
    void test_scoped_output_compression() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-1, 1}};
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0.0009765625_x, dp));
        const FloatDP small(0.0078125_x, dp), original_error(0.00390625_x, dp);
        const FloatDP correction(0.015625_x, dp), limit(0.02734375_x, dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, exact);
        auto endpoint = NativeParameterTestDPModel({coordinates[0u] + sqr(coordinates[0u]) * NativeParameterTestDPBounds(small)});
        endpoint.model(0u).set_error(NativeParameterTestDPModel::ErrorType(original_error));
        const auto reach = embed(endpoint, ExactIntervalType(0u, 1u));
        const NativeParameterAdditiveMaps points{{reach}, endpoint};
        const NativeParameterErrorEnvelope radii{{{correction}}, {correction}};
        const FloatDP threshold(0.015625_x, dp);
        ARIADNE_TESTING_PROVE(!compress_native_additive_points(points, radii, threshold,
            FloatDP(0.0234375_x, dp)).has_value());
        const auto compressed = compress_native_additive_points(points, radii, threshold, limit);
        ARIADNE_TESTING_REQUIRE(compressed.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).number_of_terms(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(compressed->endpoint.model(0u).error().raw(), FloatDP(0.01171875_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), original_error);
        ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).number_of_terms(), 2u);
        ARIADNE_TESTING_PROVE(native_additive_errors_fit(*compressed, radii, limit));
        auto inner = NativeParameterTestDPModel::identity(chart, carried);
        // Keep the carried map inside the point domain, even with inherited error.
        inner = NativeParameterTestDPModel({inner[0u] * NativeParameterTestDPBounds(0.5_x, dp)});
        inner.model(0u).set_error(NativeParameterTestDPModel::ErrorType(FloatDP(0.125_x, dp)));
        CompositionAccuracyRecord record;
        const auto result = compose_with_scoped_accuracy(compressed->endpoint, inner,
            radii.endpoint, std::vector<FloatDP>{limit}, record,
            [](NativeParameterTestDPModel composed, const std::vector<FloatDP>& extra) {
                composed.model(0u).error() += NativeParameterTestDPModel::ErrorType(extra[0u]);
                return composed;
            });
        ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
        ARIADNE_TESTING_EXPECT_EQUAL(record.certified_scalar_errors[0u], limit);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
            const auto nominal = sample * NativeParameterTestDPBounds(0.5_x, dp);
            const auto enclosure = result(Vector<NativeParameterTestDPBounds>{sample})[0u];
            for (const NativeParameterTestDPBounds& sign : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
                const auto actual = nominal + sign * NativeParameterTestDPBounds(0.125_x, dp);
                const auto value = actual + sqr(actual) * NativeParameterTestDPBounds(small);
                ARIADNE_TESTING_PROVE(refines(value - NativeParameterTestDPBounds(correction), enclosure));
                ARIADNE_TESTING_PROVE(refines(value + NativeParameterTestDPBounds(correction), enclosure));
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(inner.model(0u).error().raw(), FloatDP(0.125_x, dp));
    }

    //! \brief Reject an actual optional sweep at completion, not the numerical proof.
    void check_prepared_compression_fallback(bool symbolic) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x);
        const FloatDP zero(0u, dp), threshold(0.015625_x, dp), limit(0.125_x, dp);
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, zero);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(chart, carried));
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(y), stationary});
        struct ExactCandidate {
            StepSizeType duration;
            StepSizeType start;
            ValidatedVectorMultivariateFunctionPatch mapping;
            NativeParameterAdditiveMaps points;
            std::shared_ptr<const NativeParameterAdditiveComposition> operands;
            std::shared_ptr<const SymbolicTaylorState> symbolic;
            const StepSizeType& time_step() const { return duration; }
            const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return mapping; }
        };
        SizeType generations = 0u, proofs = 0u, assemblies = 0u;
        const auto generate = [&](const FixedNumericalRequest& request) {
            ++generations;
            const auto dt = request.time_step();
            const auto slab = ExactIntervalType(0u, dt);
            const auto coordinates = NativeParameterTestDPModel::identity(chart, exact);
            const auto tube = NativeParameterTestDPModel::identity(product(chart, ExactBoxType{slab}), exact);
            const NativeParameterTestDPModel endpoint({coordinates[0u] + sqr(coordinates[1u]) * NativeParameterTestDPBounds(dt, dp), coordinates[1u]});
            const NativeParameterTestDPModel reach({tube[0u] + tube[2u] * sqr(tube[1u]), tube[1u]});
            const auto& initial = request.initial_mapping();
            auto operands = std::make_shared<const NativeParameterAdditiveComposition>(
                NativeParameterAdditiveComposition{{native_additive_branch(reach, initial,
                    ExactBoxType(0u), 2u, slab)}, native_additive_branch(endpoint, initial,
                    ExactBoxType(0u), std::nullopt, std::nullopt)});
            return std::optional(ExactCandidate{dt, request.initial_time(), initial,
                NativeParameterAdditiveMaps{{reach}, endpoint}, std::move(operands), request.symbolic_state()});
        };
        const auto certify = [&](const ExactCandidate&, const ExactBoxType&)
            -> std::optional<NativeParameterErrorProof<SizeType>> {
            ++proofs;
            // Exact flow x+t*y^2, y on a dyadic chart.
            return NativeParameterErrorProof<SizeType>{0u, {{{zero, zero}}, {zero, zero}}};
        };
        const auto assemble = [&](const ExactCandidate& candidate, const auto& covering) {
            ++assemblies;
            const auto correction = covering_parameter_errors(covering,
                [](const auto& proof) { return proof.errors; });
            if (candidate.symbolic)
                return PreparedSymbolicComposition::assemble(candidate.points, correction, *candidate.symbolic,
                    nullptr, candidate.start, candidate.duration, 2u, false, ExactBoxType(0u),
                    candidate.start, NativeParameterOutputCompression{threshold, limit});
            auto maps = assemble_native_additive_maps(prepare_native_additive_maps(*candidate.operands),
                correction, candidate.start, 2u, false, ExactBoxType(0u), candidate.start);
            return retain_native_fresh_evidence(std::move(maps), candidate.points, correction,
                std::nullopt, candidate.operands, NativeParameterOutputCompression{threshold, limit});
        };
        AlternativeProducerFixture<ExactCandidate, decltype(generate), decltype(certify), decltype(assemble)>
            fixture(generate, certify, assemble, 1u);
        NumericalProducerTestAccess::enable(fixture, 0u, ParameterPartitionPolicy::STATIC);
        if (symbolic) fixture.set_remainder_policy(SymbolicRemainderPolicy(16u));
        // Zero endpoint target: the exact unswept polynomial fits, but
        // removal of its nonzero dyadic y^2 term necessarily exceeds it.
        const CoordinatedAccuracyConfiguration settings{
            {std::nullopt, std::vector<FloatDP>{zero, zero}}, 0u, false, std::nullopt,
            CoordinatedLocalAccuracyConfiguration{limit, 0u, false, std::nullopt, false}};
        CoordinatedAccuracyController controller(settings);
        const auto result = controller.step(fixture, ValidatedIntegrationRequest(field, mapping, suggest(h)));
        const auto& report = controller.last_attempt();
        ARIADNE_TESTING_PROVE(report.accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(report.output_compression_trials, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(report.output_compression_fallbacks, 1u);
        ARIADNE_TESTING_PROVE(report.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(result.symbolic_continuation() != nullptr, symbolic);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(report.record.endpoint && report.local);
        ARIADNE_TESTING_PROVE(composition_certificate(*report.record.endpoint).complete());
        ARIADNE_TESTING_EXPECT_EQUAL(report.record.endpoint->certified_scalar_errors[0u], zero);
        ARIADNE_TESTING_EXPECT_EQUAL(report.local->endpoint[0u], zero);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            const auto value = result.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
            ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
            ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
        }

        // The very same optional sweep must be retained when the actual
        // composition allowance permits it, with its increased fresh error.
        generations = proofs = assemblies = 0u;
        auto permissive = settings;
        permissive.targets.endpoint = std::vector<FloatDP>{limit, limit};
        CoordinatedAccuracyController permissive_controller(permissive);
        const auto sparse = permissive_controller.step(fixture,
            ValidatedIntegrationRequest(field, mapping, suggest(h)));
        const auto& accepted = permissive_controller.last_attempt();
        ARIADNE_TESTING_PROVE(accepted.accepted && accepted.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.output_compression_trials, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.output_compression_fallbacks, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(sparse.symbolic_continuation() != nullptr, symbolic);
        ARIADNE_TESTING_REQUIRE(accepted.record.endpoint && accepted.local);
        ARIADNE_TESTING_PROVE(composition_certificate(*accepted.record.endpoint).complete());
        ARIADNE_TESTING_PROVE(accepted.local->endpoint[0u] > zero);
        ARIADNE_TESTING_EXPECT_EQUAL(accepted.record.endpoint->allocation.local_errors[0u],
            accepted.local->endpoint[0u]);
        ARIADNE_TESTING_PROVE(accepted.record.endpoint->certified_scalar_errors[0u] <= limit);
        for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            const auto value = sparse.evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
            ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
            ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
        }

        if (symbolic) {
            ARIADNE_TESTING_EXPECT_EQUAL(sparse.symbolic_continuation()->evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(result.symbolic_continuation()->evolve_model().domain(), chart);
            return;
        }

        // Prediction must consume only the accepted UNSWEPT completion.
        // The carried cap removes the exact quadratic term in the first
        // Horner trial; a zero target requires the degree-only fallback.
        const Sweeper<FloatDP> predictive_sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, threshold);
        const ValidatedVectorMultivariateFunctionPatch predictive_mapping(
            NativeParameterTestDPModel::identity(chart, predictive_sweeper));
        auto predictive_settings = settings;
        predictive_settings.predict_thresholds = true;
        predictive_settings.local->predict = true;
        CoordinatedAccuracyController predictive(predictive_settings);
        const auto predictive_request = ValidatedIntegrationRequest(field, predictive_mapping, suggest(h));
        generations = proofs = assemblies = 0u;
        const auto first_prediction = predictive.step(fixture, predictive_request);
        const auto first_report = predictive.last_attempt();
        ARIADNE_TESTING_PROVE(first_report.accepted && first_report.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(first_report.output_compression_fallbacks, 1u);
        ARIADNE_TESTING_REQUIRE(first_report.record.endpoint && first_report.local);
        const auto& first_endpoint = *first_report.record.endpoint;
        ARIADNE_TESTING_PROVE(composition_certificate(first_endpoint).complete());
        ARIADNE_TESTING_REQUIRE(first_endpoint.composition.thresholds[0u].size() > 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(first_endpoint.composition.thresholds[0u].front(), threshold);
        ARIADNE_TESTING_EXPECT_EQUAL(first_endpoint.composition.thresholds[0u].back(), zero);
        ARIADNE_TESTING_REQUIRE(predictive.suggestions().endpoint.size() == 2u);
        const auto suggestion = predictive.suggestions().endpoint[0u];
        ARIADNE_TESTING_EXPECT_EQUAL(suggestion, (NativeParameterTestDPBounds(threshold) * NativeParameterTestDPBounds(0.5_x, dp)).lower_raw());
        ARIADNE_TESTING_REQUIRE(predictive.local_suggestion().has_value());
        const auto previous_tolerance = predictive.local_suggestion()->step_maximum_error;
        auto fork = predictive;
        const auto second_prediction = predictive.step(fixture, predictive_request);
        const auto& second_report = predictive.last_attempt();
        ARIADNE_TESTING_PROVE(second_report.accepted && second_report.rejected_steps.empty());
        ARIADNE_TESTING_EXPECT_EQUAL(second_report.output_compression_fallbacks, 1u);
        ARIADNE_TESTING_REQUIRE(second_report.record.endpoint && second_report.local);
        const auto& second_endpoint = *second_report.record.endpoint;
        ARIADNE_TESTING_PROVE(composition_certificate(second_endpoint).complete());
        ARIADNE_TESTING_PROVE(second_endpoint.composition.suggested_start[0u]);
        ARIADNE_TESTING_EXPECT_EQUAL(second_endpoint.composition.thresholds[0u].front(), suggestion);
        ARIADNE_TESTING_PROVE(second_report.local->proposal.step_maximum_error == previous_tolerance);
        ARIADNE_TESTING_EXPECT_EQUAL(fork.suggestions().endpoint[0u], suggestion);
        ARIADNE_TESTING_EXPECT_EQUAL(generations, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(proofs, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(assemblies, 2u);
        for (const auto* step : {&first_prediction, &second_prediction}) {
            ARIADNE_TESTING_EXPECT_EQUAL(step->time_step(), h);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                const auto value = step->evolve_model()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), sample});
                ARIADNE_TESTING_PROVE(refines(NativeParameterTestDPBounds(h, dp) * sqr(sample), value[0u]));
                ARIADNE_TESTING_PROVE(refines(sample, value[1u]));
            }
        }
        predictive.reset_history();
        ARIADNE_TESTING_PROVE(predictive.suggestions().endpoint.empty());
        ARIADNE_TESTING_PROVE(!predictive.local_suggestion());
        ARIADNE_TESTING_EXPECT_EQUAL(fork.suggestions().endpoint[0u], suggestion);
    }

    void test_prepared_compression_fallback() {
        check_prepared_compression_fallback(false);
    }

    //! \brief The same optional sweep and fallback on the retained symbolic chart.
    void test_prepared_symbolic_compression_fallback() {
        check_prepared_compression_fallback(true);
    }
};

} // namespace

int main(int argc, char** argv) {
    // Each CTest invocation registers a complete one-case suite, rather
    // than treating a filtered (partial) Testing run as a full success.
    std::string selected;
    std::vector<const char*> arguments{argv[0]};
    int first = 1;
    if (argc > 1 && std::string_view(argv[1]) == "--case") {
        if (argc < 3 || std::string_view(argv[2]).empty()) {
            std::cerr << "--case requires an exact output-compression test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_output_compression"
        : "test_output_compression." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define OUTPUT_COMPRESSION_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestOutputCompression, method);    \
        ++registered;                                                            \
    }
#include "output_compression_cases.inc"
#undef OUTPUT_COMPRESSION_CASE
    if (registered == 0u) {
        std::cerr << "Unknown output-compression test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
