/***************************************************************************
 *            tests/test_conditioned_continuation.cpp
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

/** @file tests/test_conditioned_continuation.cpp
 *  @brief Conditioned continuation, affine frames and physical section regressions.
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

class TestConditionedContinuation : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    void test_prepared_affine_fresh_completion() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const ExactBoxType native_box{{-1, 1}};
        const StepSizeType h(0.125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p + q}));
        const PreconditionedState frame(Vector<FloatDP>(1u, FloatDP(2u, dp)),
            Matrix<FloatDP>(1u, 1u, FloatDP(-4, dp)), native_box, mapping);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x - x + 1});
        const auto numerical = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, native_box, suggest(h)));
        const auto inherited = ParameterPartition(chart).certify(mapping, 1u,
            [&](const ExactBoxType& leaf) { return !definitely(leaf == chart); },
            ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_REQUIRE(inherited.has_value());
        const PreparedNumericalStep prepared(numerical, chart, inherited, mapping);
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
        const ValidatedFunctionPatchFactory factory(make_taylor_function_patch_factory(sweeper));

        // Independent exact point maps check absolute-matrix transport
        // and distinct reach and endpoint radii.
        const auto endpoint = NativeParameterTestDPModel::identity(native_box, sweeper);
        const auto reach = embed(endpoint, ExactIntervalType(0u, h));
        const NativeParameterFreshEvidence fixture{{{reach}, endpoint},
            {{{FloatDP(0.125_x, dp)}}, {FloatDP(0.0625_x, dp)}}};
        const auto physical = prepared_affine_fresh_errors(fixture, frame, factory);
        ARIADNE_TESTING_REQUIRE(physical.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(physical->reach[0u][0u], FloatDP(0.5_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(physical->endpoint[0u], FloatDP(0.25_x, dp));
        ARIADNE_TESTING_PROVE(!native_parameter_errors_fit(*physical, FloatDP(0.375_x, dp)));
        ARIADNE_TESTING_PROVE(native_parameter_errors_fit(*physical, FloatDP(0.5_x, dp)));

        SizeType completions = 0u;
        const auto complete = [&](ValidatedIntegrationStep& tentative, const NativeParameterFreshEvidence& fresh) {
            ++completions;
            ARIADNE_TESTING_REQUIRE(tentative.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(tentative.parameter_partition()->maximum_depth(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(tentative.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.points->endpoint.argument_size(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.points->reaches.size(), tentative.reach_models().size());
            const auto errors = prepared_affine_fresh_errors(fresh, frame, factory);
            ARIADNE_TESTING_REQUIRE(errors.has_value());
            return native_parameter_errors_fit(*errors, FloatDP(ExactDouble(1e-6), dp));
        };
        const auto result = NumericalProducerTestAccess::accept_prepared(solver, prepared, {}, complete);
        ARIADNE_TESTING_EXPECT_EQUAL(completions, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 1u);
        for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
            for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(u + v + NativeParameterTestDPBounds(h, dp), result.evolve_model()(Vector<NativeParameterTestDPBounds>{u, v})[0u]));
            }
        }
        SizeType rejected = 0u;
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
            NumericalProducerTestAccess::accept_prepared(solver, prepared, {},
                [&](ValidatedIntegrationStep&, const NativeParameterFreshEvidence& fresh) {
                    ++rejected;
                    ARIADNE_TESTING_PROVE(prepared_affine_fresh_errors(fresh, frame, factory).has_value());
                    return false;
                }));
        ARIADNE_TESTING_EXPECT_EQUAL(rejected, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(inherited->maximum_depth(), 1u);
    }

    //! \brief Public affine interval continuation uses the common covering and completion.
    void check_prepared_affine_autonomous_equation(const IntegratorBase& prototype,
                                                     bool physical_bounding = false,
                                                     bool physical_section = false) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), q + NativeParameterTestDPBounds(3u, dp)}));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(2u, Real(1)),
            EffectiveScalarMultivariateFunction::constant(2u, Real(0))});
        const StepSizeType start(0.5_x), h(0.125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            std::unique_ptr<IntegratorBase> local(prototype.clone());
            auto& solver = *local;
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            if (physical_bounding)
                solver.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
            if (physical_section)
                solver.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver.step(ValidatedIntegrationRequest(field, mapping, suggest(h), start));
            ARIADNE_TESTING_REQUIRE(first.time_step() > StepSizeType(0u));
            ARIADNE_TESTING_REQUIRE(first.time_step() <= h);
            ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
            ARIADNE_TESTING_REQUIRE(first.has_affine_continuation());
            const auto original_leaves = first.parameter_partition()->subdomains();
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(result->affine_continuation()->strategy, strategy);
                const auto& next = result->affine_continuation()->state;
                ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                ARIADNE_TESTING_EXPECT_EQUAL(next.physical_mapping().domain(), chart);
                const auto middle = result->initial_time() + hlf(result->time_step());
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                    for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                        const Vector<NativeParameterTestDPBounds> sample{u, v};
                        const NativeParameterTestDPBounds elapsed(result->final_time() - start, dp);
                        const Vector<NativeParameterTestDPBounds> exact{u + v + NativeParameterTestDPBounds(2u, dp) + elapsed, v + NativeParameterTestDPBounds(3u, dp)};
                        const auto value = result->evolve_model()(sample);
                        const auto carried = next.normalised_mapping()(sample);
                        const auto retained = next.physical_mapping()(sample);
                        for (SizeType j = 0u; j != 2u; ++j) {
                            NativeParameterTestDPBounds reconstructed(next.centre()[j]);
                            for (SizeType k = 0u; k != 2u; ++k)
                                reconstructed += NativeParameterTestDPBounds(next.linear_map()[j][k]) * carried[k];
                            ARIADNE_TESTING_PROVE(refines(exact[j], value[j]));
                            ARIADNE_TESTING_PROVE(refines(exact[j], retained[j]));
                            ARIADNE_TESTING_PROVE(refines(exact[j], reconstructed));
                        }
                        ARIADNE_TESTING_PROVE(refines(value[1u], exact[1u]));
                        for (const auto& section : sections) {
                            const auto at_middle = section(sample);
                            ARIADNE_TESTING_PROVE(refines(u + v + NativeParameterTestDPBounds(2u, dp) + NativeParameterTestDPBounds(middle - start, dp), at_middle[0u]));
                            ARIADNE_TESTING_PROVE(refines(at_middle[1u], exact[1u]));
                            ARIADNE_TESTING_PROVE(refines(exact[1u], at_middle[1u]));
                        }
                    }
                }
            }
            // The same prescribed step succeeds with a generous physical
            // bound above, but must reject a bound that excludes its drift.
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                solver.step(ValidatedIntegrationRequest(field, first, h, first.evolve())));
            const auto unchanged = first.parameter_partition()->subdomains();
            ARIADNE_TESTING_EXPECT_EQUAL(unchanged.size(), original_leaves.size());
            for (SizeType j = 0u; j != unchanged.size(); ++j)
                ARIADNE_TESTING_EXPECT_EQUAL(unchanged[j], original_leaves[j]);
        }
    }

    void test_prepared_affine_autonomous_equation() {
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_affine_autonomous_equation(solver);
    }

    //! \brief Original physical Procedure uses the same prepared acceptance and completion.
    void test_prepared_original_affine_series() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(StepMaximumError(1e-6), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(5u), MinimumTemporalOrder(5u), MaximumSpacialOrder(5u), MaximumTemporalOrder(5u));
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        for (bool physical : {false, true}) {
            for (bool section : {false, true})
                check_prepared_affine_autonomous_equation(solver, physical, section);
        }

        // Nonconstant Procedure and nonzero temporal truncation: prove
        // actual solution inclusion over two steps, not just a zero defect.
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 2}};
        for (bool timed : {false, true}) {
            const auto x = EffectiveScalarMultivariateFunction::coordinate(timed ? 2u : 1u, 0u);
            const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
            solver.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver.step(timed
                ? ValidatedIntegrationRequest(field, chart, start, h, ExactBoxType(0u), bound)
                : ValidatedIntegrationRequest(field, chart, h, bound, start));
            const auto next = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            for (const auto* result : {&first, &next}) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_EXPECT_EQUAL(result->has_explicit_time(), timed);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                const auto middle = result->initial_time() + hlf(h);
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(result->final_time() - start, dp)),
                        result->evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                    for (const auto& section : sections)
                        ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(middle - start, dp)),
                            section(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                }
            }
        }
    }

    //! \brief Affine hybrid proposals and original Procedure fallback use common slots.
    void test_prepared_original_affine_hybrid() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction linear_field(EffectiveVectorMultivariateFunction{x});
        const ValidatedVectorMultivariateFunction nonlinear_field(EffectiveVectorMultivariateFunction{sqr(x)});
        const ExactBoxType narrow{{1.0_x, 1.015625_x}};
        const StepSizeType requested(0.125_x);
        const auto fixed = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(linear_field, narrow, suggest(requested)));
        const auto mapping = ValidatedVectorMultivariateFunctionPatch(NativeParameterTestDPModel::identity(narrow, sweeper));
        const auto make_solver = [&](double tolerance, DegreeType series_order, GradedTaylorSeriesCandidate construction) {
            GradedTaylorSeriesIntegrator solver(StepMaximumError(tolerance), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
                MinimumSpacialOrder(series_order), MinimumTemporalOrder(series_order),
                MaximumSpacialOrder(series_order), MaximumTemporalOrder(series_order));
            solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
            solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
            solver.set_candidate_construction(construction);
            solver.set_gronwall_residual_evaluation_degree(8u);
            return solver;
        };
        for (auto construction : {GradedTaylorSeriesCandidate::DIRECT,
                                  GradedTaylorSeriesCandidate::TAYLOR_PATCH,
                                  GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH}) {
            // Use an identity affine frame to isolate the actual two proof
            // slots, then separate their tolerances at the same duration.
            auto probe = make_solver(1.0, 1u, construction);
            const auto A = Matrix<FloatDP>::identity(1u, dp);
            const auto context = std::make_shared<const AffineNumericalContext>(AffineNumericalContext{
                linear_field, Vector<FloatDP>(1u, FloatDP(0u, dp)), A, inverse(A), probe.function_factory()});
            const PreparedNumericalStep prepared(fixed, narrow, std::nullopt, mapping,
                nullptr, nullptr, nullptr, context);
            auto producer = NumericalProducerTestAccess::producer(probe);
            ARIADNE_TESTING_EXPECT_EQUAL(producer->candidate_count(), 2u);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt));
            const auto gronwall = producer->generate(prepared.fixed(fixed), 0u, std::nullopt);
            ARIADNE_TESTING_REQUIRE(gronwall != nullptr);
            const auto gp = producer->certify(*gronwall, narrow);
            ARIADNE_TESTING_REQUIRE(gp.has_value());
            const NativeProposalFeedback feedback{true, NativeParameterProofStatus::AboveTolerance, gp->errors};
            const auto series = producer->generate(prepared.fixed(fixed), 1u, feedback);
            ARIADNE_TESTING_REQUIRE(series != nullptr);
            const auto sp = producer->certify(*series, narrow);
            ARIADNE_TESTING_REQUIRE(sp.has_value());
            const auto ge = max(gp->errors.reach[0u][0u], gp->errors.endpoint[0u]);
            const auto se = max(sp->errors.reach[0u][0u], sp->errors.endpoint[0u]);
            ARIADNE_TESTING_REQUIRE(se < ge);
            auto fallback = make_solver((se.get_d() + ge.get_d()) / 2.0, 1u, construction);
            NumericalProducerTestAccess::enable(fallback, 0u, ParameterPartitionPolicy::STATIC);
            const auto accepted = NumericalProducerTestAccess::accept_prepared(fallback, prepared);
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.time_step(), requested);
            ARIADNE_TESTING_REQUIRE(accepted.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(accepted.parameter_partition()->maximum_depth(), 0u);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(1u, dp), NativeParameterTestDPBounds(1.0078125_x, dp), NativeParameterTestDPBounds(1.015625_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(requested, dp)),
                    accepted.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            }

            // Public continuation with nonzero translation, nonlinear
            // proposal and exact prescribed durations. The proof field is
            // the true local equation regardless of materialization order.
            auto solver = make_solver(1e-4, 5u, construction);
            const ExactBoxType chart{{0.125_x, 0.25_x}};
            const UpperBoxType bound{{0, 2}};
            const StepSizeType start(0.5_x), h(0.03125_x);
            for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                solver.set_affine_preconditioning(strategy, ExactDouble(1e-4));
                NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
                for (auto bounding : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                    solver.set_affine_bounding_coordinates(bounding);
                    for (auto endpoint : {AffineEndpointEvaluation::NATIVE_ENDPOINT,
                                          AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION}) {
                        solver.set_affine_endpoint_evaluation(endpoint);
                        const auto first = solver.step(ValidatedIntegrationRequest(nonlinear_field, chart, h, bound, start));
                        const auto next = solver.step(ValidatedIntegrationRequest(nonlinear_field, first, h, bound));
                        for (const auto* result : {&first, &next}) {
                            ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                            ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                            ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                            const auto middle = result->initial_time() + hlf(h);
                            const auto sections = result->reach_sections(middle);
                            ARIADNE_TESTING_REQUIRE(!sections.empty());
                            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                                const auto exact = [&](const StepSizeType& time) {
                                    return sample / (NativeParameterTestDPBounds(1u, dp) - sample * NativeParameterTestDPBounds(time - start, dp));
                                };
                                ARIADNE_TESTING_PROVE(refines(exact(result->final_time()),
                                    result->evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                                for (const auto& section : sections)
                                    ARIADNE_TESTING_PROVE(refines(exact(middle), section(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                            }
                        }
                    }
                }
            }
        }
    }

    //! \brief Physical and explicit native bounding share the common fixed proposal loop.
    void test_prepared_affine_bounding_coordinates() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(StepMaximumError(1e-8), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        check_prepared_affine_autonomous_equation(classical, true);

        // A genuine fixed-duration Lipschitz limit rejects the maximum
        // before generation. The same common halving rule is used for
        // physical and native bound preparation, including timed fields.
        const ExactBoxType initial{{0.125_x, 0.25_x}}, parameters(0u);
        const UpperBoxType bound{{0, 2}};
        const StepSizeType start(0.5_x), h(0.125_x), accepted(0.0625_x);
        const EulerBounder limited(LipschitzTolerance(0.09375_x), DEFAULT_MINIMUM_STEP_SIZE);
        for (bool timed : {false, true}) {
            const auto x = EffectiveScalarMultivariateFunction::coordinate(timed ? 2u : 1u, 0u);
            const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
            for (auto mode : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                if (timed && mode == AffineBoundingCoordinates::PHYSICAL) continue;
                std::unique_ptr<TaylorSeriesIntegrator> solver(classical.clone());
                solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
                solver->set_affine_bounding_coordinates(mode);
                solver->set_affine_bounder(limited);
                NumericalProducerTestAccess::enable(*solver, 0u, ParameterPartitionPolicy::STATIC);
                const auto fixed = timed
                    ? ValidatedIntegrationRequest(field, initial, start, h, parameters, bound)
                    : ValidatedIntegrationRequest(field, initial, h, bound, start);
                ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver->step(fixed));
                const auto adaptive = timed
                    ? ValidatedIntegrationRequest(field, initial, start, suggest(h), parameters)
                    : ValidatedIntegrationRequest(field, initial, suggest(h), start);
                AffineStepProfile profile;
                const auto result = [&] {
                    const ScopedAffineStepProfile scope(&profile);
                    return solver->step(adaptive);
                }();
                const auto count = [&](AffineProfileEvent event) {
                    return profile.events[static_cast<std::size_t>(event)];
                };
                ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), accepted);
                ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
                ARIADNE_TESTING_EXPECT_EQUAL(result.has_explicit_time(), timed);
                ARIADNE_TESTING_REQUIRE(result.has_affine_continuation());
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), initial);
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), initial);
                ARIADNE_TESTING_PROVE(count(AffineProfileEvent::EulerFixedLipschitzRejected) > 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::EulerAdaptiveCalls), 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(count(AffineProfileEvent::CoveringAscentAttempt), 0u);
                const auto sections = result.reach_sections(start + hlf(accepted));
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(accepted, dp)),
                        result.evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                    for (const auto& section : sections)
                        ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(hlf(accepted), dp)),
                            section(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                }
            }
        }
    }

    //! \brief Physical reconstruction before endpoint section and carried composition.
    void test_prepared_affine_interval_physical_section() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(StepMaximumError(1e-8), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        for (bool physical_bounding : {false, true})
            check_prepared_affine_autonomous_equation(classical, physical_bounding, true);

        // A non-polynomial exact solution requires an actual native
        // correction; check the carried section rather than only the
        // zero-defect constant-drift case above.
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType h(0.0625_x), start(0.5_x);
        const UpperBoxType bound{{0, 2}};
        classical.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
        classical.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        NumericalProducerTestAccess::enable(classical, 0u, ParameterPartitionPolicy::STATIC);
        const auto first = classical.step(ValidatedIntegrationRequest(field, chart, h, bound, start));
        const auto next = classical.step(ValidatedIntegrationRequest(field, first, h, bound));
        for (const auto* result : {&first, &next}) {
            ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
            ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
            const auto middle = result->initial_time() + hlf(h);
            const auto sections = result->reach_sections(middle);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.1875_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(result->final_time() - start, dp)),
                    result->evolve_model()(Vector<NativeParameterTestDPBounds>{sample})[0u]));
                for (const auto& section : sections)
                    ARIADNE_TESTING_PROVE(refines(sample * exp(NativeParameterTestDPBounds(middle - start, dp)),
                        section(Vector<NativeParameterTestDPBounds>{sample})[0u]));
            }
        }
        // Preserve the single-flow and autonomous capability boundaries.
        PosteriorTaylorIntegrator posterior(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        posterior.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
        posterior.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        NumericalProducerTestAccess::enable(posterior, 0u, ParameterPartitionPolicy::STATIC);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            posterior.step(ValidatedIntegrationRequest(field, chart, suggest(h), start)));
        const auto xt = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const ValidatedVectorMultivariateFunction timed(EffectiveVectorMultivariateFunction{xt});
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            classical.step(ValidatedIntegrationRequest(timed, chart, start, suggest(h), ExactBoxType(0u))));
    }

    void test_prepared_affine_self_bounding_autonomous() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesBounderIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(2u));
        // Self-bounding must remain native under the common affine policy.
        solver.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
        check_prepared_affine_autonomous_equation(solver);
    }

    //! \brief Affine symbolic continuation retains the joint physical remainder.
    void check_prepared_affine_symbolic_equation(const IntegratorBase& prototype) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        // A non-axis-aligned Jacobian gives QR an actual rotated frame.
        const NativeParameterTestDPModel polynomial({p + q + NativeParameterTestDPBounds(2u, dp), p - q + NativeParameterTestDPBounds(3u, dp)});
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicRemainderPolicy policy(32u);
        const SymbolicTaylorState initial(polynomial,
            SymbolicTaylorState::Remainder(Vector<FloatDP>(2u, zero),
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero)), policy);
        const auto one = EffectiveScalarMultivariateFunction::constant(2u, Real(1));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{one, one});
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            std::unique_ptr<IntegratorBase> local(prototype.clone());
            auto& solver = *local;
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            solver.set_remainder_policy(policy);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver.step(ValidatedIntegrationRequest(field, initial, h, bound, start));
            ARIADNE_TESTING_REQUIRE(first.symbolic_continuation() != nullptr);
            ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
            const auto leaves = first.parameter_partition()->subdomains();
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(result->affine_continuation()->strategy, strategy);
                const auto* symbolic = result->symbolic_continuation();
                ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(symbolic->initial_time(), result->initial_time());
                ARIADNE_TESTING_EXPECT_EQUAL(symbolic->time_step(), result->time_step());
                ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().remainder_policy().max_generators, policy.max_generators);
                const auto& next = result->affine_continuation()->state;
                ARIADNE_TESTING_REQUIRE(next.symbolic_mapping() != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(next.symbolic_mapping()->physical_policy.max_generators, policy.max_generators);
                ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                if (strategy == AffinePreconditioningStrategy::QR) {
                    ARIADNE_TESTING_PROVE(abs(next.linear_map()[1u][0u]) > FloatDP(0.25_x, dp));
                }
                // Observe the next local remainder back in physical
                // coordinates, without boxing away its shared directions.
                const auto next_physical = next.symbolic_mapping()->local.linear_image(next.linear_map());
                ARIADNE_TESTING_PROVE(next_physical.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
                const auto middle = result->initial_time() + hlf(h);
                const auto sections = symbolic->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                const auto check_branch = [&](const SymbolicTaylorState& branch, const NativeParameterTestDPBounds& elapsed) {
                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
                    for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                        for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                            const Vector<NativeParameterTestDPBounds> sample{u, v};
                            const Vector<NativeParameterTestDPBounds> exact{u + v + NativeParameterTestDPBounds(2u, dp) + elapsed, u - v + NativeParameterTestDPBounds(3u, dp) + elapsed};
                            const auto value = branch(sample);
                            for (SizeType j = 0u; j != 2u; ++j) {
                                ARIADNE_TESTING_PROVE(refines(exact[j] - NativeParameterTestDPBounds(radius), value[j]));
                                ARIADNE_TESTING_PROVE(refines(exact[j] + NativeParameterTestDPBounds(radius), value[j]));
                            }
                        }
                    }
                };
                check_branch(symbolic->evolve_model(), NativeParameterTestDPBounds(result->final_time() - start, dp));
                for (const auto& section : sections)
                    check_branch(section, NativeParameterTestDPBounds(middle - start, dp));
                const auto retained = next.physical_mapping()(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0u, dp)});
                const auto carried = next_physical(Vector<NativeParameterTestDPBounds>{NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0u, dp)});
                const NativeParameterTestDPBounds elapsed(result->final_time() - start, dp);
                for (SizeType j = 0u; j != 2u; ++j) {
                    const NativeParameterTestDPBounds exact = NativeParameterTestDPBounds(2u + j, dp) + elapsed;
                    const NativeParameterTestDPBounds reconstructed = NativeParameterTestDPBounds(next.centre()[j]) + carried[j];
                    ARIADNE_TESTING_PROVE(refines(exact - NativeParameterTestDPBounds(radius), retained[j]));
                    ARIADNE_TESTING_PROVE(refines(exact + NativeParameterTestDPBounds(radius), retained[j]));
                    ARIADNE_TESTING_PROVE(refines(exact - NativeParameterTestDPBounds(radius), reconstructed));
                    ARIADNE_TESTING_PROVE(refines(exact + NativeParameterTestDPBounds(radius), reconstructed));
                }
            }
            const auto second_leaves = second.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(second_leaves.size() == leaves.size());
            for (SizeType i = 0u; i != leaves.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(second_leaves[i], leaves[i]);
        }
    }

    //! \brief Transfer only compatible native history, or a scalar tolerance across rotations.
    void check_prepared_affine_prediction(bool composition_targets) {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.125_x), start(0.5_x);
        const FloatDP zero(0u, dp), threshold(0.00000095367431640625_x, dp);
        const FloatDP budget(0.0009765625_x, dp);
        const Sweeper<FloatDP> carried = GradedPolicySweeper<FloatDP>(
            dp, 6u, GradedSweepMode::Threshold, threshold);
        const SymbolicRemainderPolicy policy(16u);
        const auto initial = SymbolicTaylorState::identity(chart, carried, policy);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel::identity(chart, carried));
        const auto one = EffectiveScalarMultivariateFunction::constant(2u, Real(1));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        for (bool joint : {false, true}) {
            for (bool scalar_only : {false, true}) {
                const auto strategy = scalar_only ? AffinePreconditioningStrategy::QR
                                                  : AffinePreconditioningStrategy::TRANSLATE;
                const ValidatedVectorMultivariateFunction field(scalar_only
                    ? EffectiveVectorMultivariateFunction{-x, x}
                    : EffectiveVectorMultivariateFunction{one, one});
                TaylorSeriesIntegrator solver(StepMaximumError(1e-8), carried,
                    DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
                solver.set_affine_preconditioning(strategy, ExactDouble(1e-5));
                if (joint) solver.set_remainder_policy(policy);
                NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
                const auto baseline = solver.step_maximum_error();
                CoordinatedAccuracyConfiguration settings{
                    composition_targets
                        ? CoordinatedAccuracyTargets{std::vector<FloatDP>(2u, budget), std::vector<FloatDP>(2u, budget)}
                        : CoordinatedAccuracyTargets{},
                    2u, composition_targets, std::nullopt,
                    CoordinatedLocalAccuracyConfiguration{FloatDP(ExactDouble(1e-6), dp), 2u, true}};
                settings.predict_compatible_affine = !scalar_only;
                settings.predict_affine_scalar = scalar_only;
                CoordinatedAccuracyController controller(settings);
                const auto check_step = [&](const ValidatedIntegrationStep& step,
                                            const CoordinatedAccuracyController& active) {
                    const auto& report = active.last_attempt();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_REQUIRE(step.has_affine_continuation());
                    ARIADNE_TESTING_REQUIRE(step.parameter_partition());
                    ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.symbolic_continuation() != nullptr, joint);
                    ARIADNE_TESTING_REQUIRE(report.affine_input_frame && report.local);
                    ARIADNE_TESTING_PROVE(report.record.reaches.empty() && !report.record.endpoint);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.affine_record.has_value(), composition_targets);
                    ARIADNE_TESTING_REQUIRE(report.local->endpoint.size() == 2u);
                    ARIADNE_TESTING_REQUIRE(!report.local->reaches.empty());
                    const auto check_local = [&](const auto& radii) {
                        ARIADNE_TESTING_REQUIRE(radii.size() == 2u);
                        for (const auto& radius : radii)
                            ARIADNE_TESTING_PROVE(radius <= settings.local->maximum_error);
                    };
                    check_local(report.local->endpoint);
                    for (const auto& reach : report.local->reaches) check_local(reach);
                    if (composition_targets) {
                        ARIADNE_TESTING_REQUIRE(report.affine_record->endpoint);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.affine_record->reaches.size(), step.reach_models().size());
                        const auto check_record = [&](const auto& record) {
                            ARIADNE_TESTING_PROVE(composition_certificate(record).complete());
                            for (const auto& radius : record.composition.physical_total_error)
                                ARIADNE_TESTING_PROVE(radius <= budget);
                        };
                        check_record(*report.affine_record->endpoint);
                        for (const auto& reach : report.affine_record->reaches) check_record(reach);
                    }
                    const auto check_map = [&](const auto& map, const StepSizeType& instant) {
                        const Vector<NativeParameterTestDPBounds> sample{NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(zero)};
                        const NativeParameterTestDPBounds elapsed(instant - start, dp);
                        const NativeParameterTestDPBounds decay = NativeParameterTestDPBounds(0.125_x, dp) * exp(-elapsed);
                        const auto value = map(sample);
                        ARIADNE_TESTING_PROVE(refines(scalar_only ? decay : sample[0u] + elapsed, value[0u]));
                        ARIADNE_TESTING_PROVE(refines(scalar_only ? sample[0u] - decay : elapsed, value[1u]));
                    };
                    check_map(step.evolve_model(), step.final_time());
                    const auto middle = step.initial_time() + hlf(step.time_step());
                    const auto sections = step.reach_sections(middle);
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const auto& section : sections) check_map(section, middle);
                    ARIADNE_TESTING_EXPECT_EQUAL(solver.step_maximum_error(), baseline);
                };
                const auto first = controller.step(solver, joint
                    ? ValidatedIntegrationRequest(field, initial, suggest(h), start)
                    : ValidatedIntegrationRequest(field, mapping, suggest(h), start));
                check_step(first, controller);
                const auto& first_report = controller.last_attempt();
                ARIADNE_TESTING_PROVE(!first_report.reused_affine_prediction && !first_report.reused_affine_scalar);
                const auto outgoing = AffinePredictionFrame::from(strategy, first.affine_continuation()->state);
                ARIADNE_TESTING_PROVE(first_report.affine_input_frame->same_context(outgoing));
                ARIADNE_TESTING_EXPECT_EQUAL(first_report.affine_input_frame->compatible(outgoing), !scalar_only);
                ARIADNE_TESTING_EXPECT_EQUAL(first_report.published_affine_prediction, !scalar_only);
                ARIADNE_TESTING_EXPECT_EQUAL(first_report.published_affine_scalar, scalar_only);
                ARIADNE_TESTING_REQUIRE(controller.local_suggestion());
                const auto prior = *controller.local_suggestion();
                ARIADNE_TESTING_REQUIRE(prior.step_maximum_error);
                if (scalar_only) {
                    ARIADNE_TESTING_PROVE(controller.suggestions().reach.empty() && controller.suggestions().endpoint.empty());
                    ARIADNE_TESTING_PROVE(!prior.absolute_sweep_threshold && !prior.ordinary_sweep_budget);
                } else {
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().reach.size(),
                        composition_targets ? SizeType(2u) : SizeType(0u));
                    ARIADNE_TESTING_EXPECT_EQUAL(controller.suggestions().endpoint.size(),
                        composition_targets ? SizeType(2u) : SizeType(0u));
                    ARIADNE_TESTING_REQUIRE(prior.absolute_sweep_threshold);
                }
                auto fork = controller;
                const auto second = controller.step(solver, ValidatedIntegrationRequest(field, first, suggest(h)));
                check_step(second, controller);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                const auto& second_report = controller.last_attempt();
                ARIADNE_TESTING_EXPECT_EQUAL(second_report.reused_affine_prediction, !scalar_only);
                ARIADNE_TESTING_EXPECT_EQUAL(second_report.reused_affine_scalar, scalar_only);
                ARIADNE_TESTING_PROVE(second_report.affine_input_frame->compatible(outgoing));
                ARIADNE_TESTING_PROVE(second_report.rejected_steps.empty());
                ARIADNE_TESTING_PROVE(second_report.local->proposal.step_maximum_error == prior.step_maximum_error);
                // Equal clock and physical map do not establish frame identity.
                const auto restarted = fork.step(solver, joint
                    ? ValidatedIntegrationRequest(field, first.symbolic_continuation()->evolve_model(), suggest(h), first.final_time())
                    : ValidatedIntegrationRequest(field, first.evolve_model(), suggest(h), first.final_time()));
                check_step(restarted, fork);
                ARIADNE_TESTING_PROVE(!fork.last_attempt().reused_affine_prediction && !fork.last_attempt().reused_affine_scalar);
                ARIADNE_TESTING_EXPECT_EQUAL(restarted.initial_time(), first.final_time());
                controller.reset_history();
                ARIADNE_TESTING_PROVE(!controller.local_suggestion());
                ARIADNE_TESTING_PROVE(controller.suggestions().reach.empty() && controller.suggestions().endpoint.empty());
            }
        }
    }

    void test_prepared_affine_prediction() {
        check_prepared_affine_prediction(true);
    }

    //! \brief The same frame-history contract without composition targets.
    void test_prepared_affine_local_prediction() {
        check_prepared_affine_prediction(false);
    }

    void test_prepared_affine_symbolic_equation() {
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(2u), TemporalOrder(2u));
        check_prepared_affine_symbolic_equation(solver);
    }

    //! \brief Original Procedure numerical evidence composes with the same symbolic policy.
    void test_prepared_original_affine_symbolic() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(3u), MinimumTemporalOrder(4u),
            MaximumSpacialOrder(3u), MaximumTemporalOrder(4u));
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        for (auto bounding : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
            solver.set_affine_bounding_coordinates(bounding);
            solver.set_correction(GradedTaylorSeriesCorrection::SERIES);
            solver.set_candidate_construction(GradedTaylorSeriesCandidate::DIRECT);
            check_prepared_affine_symbolic_equation(solver);
            solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
            for (auto construction : {GradedTaylorSeriesCandidate::DIRECT,
                                      GradedTaylorSeriesCandidate::TAYLOR_PATCH,
                                      GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH}) {
                solver.set_candidate_construction(construction);
                check_prepared_affine_symbolic_equation(solver);
            }
        }
    }

    //! \brief Physical endpoint section uses joint symbolic correction and common completion.
    void test_prepared_symbolic_physical_section() {
        using namespace IntegrationDetail;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator classical(StepMaximumError(1e-8), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(8u));
        classical.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        for (auto bounding : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
            classical.set_affine_bounding_coordinates(bounding);
            check_prepared_affine_symbolic_equation(classical);
        }
        GradedTaylorSeriesIntegrator graded(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(3u), MinimumTemporalOrder(5u), MaximumSpacialOrder(3u), MaximumTemporalOrder(5u));
        graded.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        graded.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        check_prepared_affine_symbolic_equation(graded);
        graded.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
        graded.set_candidate_construction(GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH);
        graded.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
        check_prepared_affine_symbolic_equation(graded);

        // A nonzero truncation remainder must survive the physical section,
        // along with inherited uncertainty, on both steps.
        const ExactBoxType chart{{0.125_x, 0.25_x}};
        const FloatDP zero(0u, dp), radius(0.00390625_x, dp);
        const SymbolicRemainderPolicy policy(32u);
        const SymbolicTaylorState initial(NativeParameterTestDPModel::identity(chart, sweeper),
            SymbolicTaylorState::Remainder(Vector<FloatDP>(1u, zero),
                Matrix<FloatDP>(1u, 1u, radius), Vector<FloatDP>(1u, zero)), policy);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x});
        const StepSizeType start(0.5_x), h(0.0625_x);
        const UpperBoxType bound{{0, 2}};
        classical.set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
        classical.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(1e-6));
        classical.set_remainder_policy(policy);
        NumericalProducerTestAccess::enable(classical, 1u, ParameterPartitionPolicy::STATIC);
        const auto first = classical.step(ValidatedIntegrationRequest(field, initial, h, bound, start));
        const auto second = classical.step(ValidatedIntegrationRequest(field, first, h, bound));
        for (const auto* result : {&first, &second}) {
            ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
            ARIADNE_TESTING_REQUIRE(result->symbolic_continuation() != nullptr);
            ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
            const auto& endpoint = result->symbolic_continuation()->evolve_model();
            ARIADNE_TESTING_EXPECT_EQUAL(endpoint.domain(), chart);
            const NativeParameterTestDPBounds elapsed(result->final_time() - start, dp);
            for (const NativeParameterTestDPBounds& sample : {NativeParameterTestDPBounds(0.125_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                const auto actual = endpoint(Vector<NativeParameterTestDPBounds>{sample});
                ARIADNE_TESTING_PROVE(refines((sample - NativeParameterTestDPBounds(radius)) * exp(elapsed), actual[0u]));
                ARIADNE_TESTING_PROVE(refines((sample + NativeParameterTestDPBounds(radius)) * exp(elapsed), actual[0u]));
            }
        }
    }

    void test_prepared_affine_self_bounding_symbolic() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesBounderIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(2u));
        // Self-bounding must remain native under the common affine policy.
        solver.set_bounder(EulerBounder(LipschitzTolerance(0.0009765625_x), DEFAULT_MINIMUM_STEP_SIZE));
        check_prepared_affine_symbolic_equation(solver);
    }

    //! \brief Restore a stationary symbolic coordinate without decoupling its moving neighbour.
    void check_prepared_affine_symbolic_stationary_equation(const IntegratorBase& prototype) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const FloatDP centre(0.015625_x, dp), independent(0.00390625_x, dp);
        const SymbolicRemainderPolicy policy(64u);
        const SymbolicTaylorState initial(NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), p - q + NativeParameterTestDPBounds(3u, dp)}),
            SymbolicTaylorState::Remainder(Vector<FloatDP>{zero, centre},
                Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>{zero, independent}), policy);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const auto stationary = EffectiveScalarMultivariateFunction::constant(2u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{y, stationary});
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const Vector<FloatDP> difference{FloatDP(1u, dp), FloatDP(-1, dp)};
        const auto check_support = [&](const SymbolicTaylorState& state) {
            ARIADNE_TESTING_PROVE(state.symbolic_remainder().support(difference).raw() < radius);
            ARIADNE_TESTING_PROVE(state.symbolic_remainder().support(-difference).raw() < radius);
        };
        const auto check_branch = [&](const SymbolicTaylorState& branch, const NativeParameterTestDPBounds& elapsed) {
            ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(branch.remainder_policy().max_generators, policy.max_generators);
            check_support(branch);
            for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const Vector<NativeParameterTestDPBounds> sample{u, v};
                    const auto value = branch(sample);
                    const auto before = initial(sample);
                    ARIADNE_TESTING_PROVE(refines(before[1u], value[1u]));
                    ARIADNE_TESTING_PROVE(refines(value[1u], before[1u]));
                    const NativeParameterTestDPBounds x0 = u + v + NativeParameterTestDPBounds(2u, dp);
                    const NativeParameterTestDPBounds y0 = u - v + NativeParameterTestDPBounds(3u, dp) + NativeParameterTestDPBounds(centre);
                    for (const NativeParameterTestDPBounds& sign : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
                        for (const NativeParameterTestDPBounds& axis : {NativeParameterTestDPBounds(-1, dp), NativeParameterTestDPBounds(1u, dp)}) {
                            const NativeParameterTestDPBounds actual_y = y0 + sign * NativeParameterTestDPBounds(radius) + axis * NativeParameterTestDPBounds(independent);
                            const NativeParameterTestDPBounds actual_x = x0 + sign * NativeParameterTestDPBounds(radius) + elapsed * actual_y;
                            ARIADNE_TESTING_PROVE(refines(actual_x, value[0u]));
                            ARIADNE_TESTING_PROVE(refines(actual_y, value[1u]));
                        }
                    }
                }
            }
        };
        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            std::unique_ptr<IntegratorBase> owned(prototype.clone());
            auto& solver = *owned;
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            solver.set_remainder_policy(policy);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto chosen = precondition_state(initial.polynomial_part(), solver.function_factory(), strategy);
            const PreconditionedState frame(chosen.centre(), chosen.linear_map(), initial);
            const auto preparation = PreparedSymbolicComposition::prepare_stationary_physical(frame, initial);
            ARIADNE_TESTING_PROVE(subset(frame.local_domain(), preparation.numerical_domain));
            ARIADNE_TESTING_PROVE(subset(symbolic_flow_domain(preparation.normalized), preparation.numerical_domain));
            const std::string orientation = strategy == AffinePreconditioningStrategy::QR ? "QR" : "TRANSLATE";
            const auto run = [&](const ValidatedIntegrationRequest& request, const char* stage) {
                try {
                    return solver.step(request);
                } catch (const FlowTimeStepException& failure) {
                    throw std::runtime_error(orientation + " stationary " + stage + ": " + failure.what());
                }
            };
            const auto first = run(ValidatedIntegrationRequest(field, initial, h, bound, start), "first step");
            ARIADNE_TESTING_REQUIRE(first.symbolic_continuation() != nullptr);
            ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
            ARIADNE_TESTING_REQUIRE(first.has_affine_continuation());
            const auto& carried_frame = first.affine_continuation()->state;
            const auto continued = PreparedSymbolicComposition::prepare_stationary_physical(
                carried_frame, first.symbolic_continuation()->evolve_model());
            ARIADNE_TESTING_PROVE(subset(carried_frame.local_domain(), continued.numerical_domain));
            ARIADNE_TESTING_PROVE(subset(symbolic_flow_domain(continued.normalized), continued.numerical_domain));
            const auto second = run(ValidatedIntegrationRequest(field, first, h, bound), "second step");
            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->time_step(), h);
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(result->symbolic_continuation() != nullptr);
                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                const auto* symbolic = result->symbolic_continuation();
                check_branch(symbolic->evolve_model(), NativeParameterTestDPBounds(result->final_time() - start, dp));
                const auto middle = result->initial_time() + hlf(h);
                const auto sections = symbolic->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const auto& section : sections)
                    check_branch(section, NativeParameterTestDPBounds(middle - start, dp));
                const auto& next = result->affine_continuation()->state;
                ARIADNE_TESTING_REQUIRE(next.symbolic_mapping() != nullptr);
                ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                check_support(next.symbolic_mapping()->local.linear_image(next.linear_map()));
                const Vector<NativeParameterTestDPBounds> sample{NativeParameterTestDPBounds(0u, dp), NativeParameterTestDPBounds(0u, dp)};
                const auto before = initial(sample);
                const auto retained = next.physical_mapping()(sample);
                ARIADNE_TESTING_PROVE(refines(before[1u], retained[1u]));
                ARIADNE_TESTING_PROVE(refines(retained[1u], before[1u]));
            }
            const auto leaves = first.parameter_partition()->subdomains();
            const auto next_leaves = second.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(next_leaves.size() == leaves.size());
            for (SizeType i = 0u; i != leaves.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(next_leaves[i], leaves[i]);
        }
    }

    void test_prepared_affine_symbolic_stationary_equation() {
        const PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(3u));
        check_prepared_affine_symbolic_stationary_equation(solver);
    }

    void test_prepared_symbolic_stationary_physical_section() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        solver.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
        check_prepared_affine_symbolic_stationary_equation(solver);
    }

    //! \brief Retain joint symbolic uncertainty with both kinds of affine timed coordinates.
    void check_prepared_affine_symbolic_timed_equations(const IntegratorBase& prototype,
                                                        bool check_conditioned = true) {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const ExactBoxType parameters{{-0.25_x, 0.25_x}};
        const auto timed_chart = product(chart, parameters);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto coordinates = NativeParameterTestDPModel::identity(chart, sweeper);
        const auto timed_coordinates = NativeParameterTestDPModel::identity(timed_chart, sweeper);
        const auto p = coordinates.get(0u);
        const auto q = coordinates.get(1u);
        const auto u = timed_coordinates.get(0u);
        const auto v = timed_coordinates.get(1u);
        const auto a0 = timed_coordinates.get(2u);
        const FloatDP zero(0u, dp), radius(0.03125_x, dp);
        const SymbolicRemainderPolicy policy(32u);
        const SymbolicTaylorState::Remainder remainder(Vector<FloatDP>(2u, zero),
            Matrix<FloatDP>(2u, 1u, radius), Vector<FloatDP>(2u, zero));
        const SymbolicTaylorState initial(NativeParameterTestDPModel({p + q + NativeParameterTestDPBounds(2u, dp), p - q + NativeParameterTestDPBounds(3u, dp)}),
            remainder, policy);
        const SymbolicTaylorState timed_initial(NativeParameterTestDPModel({u + v + a0 + NativeParameterTestDPBounds(2u, dp), u - v + a0 + NativeParameterTestDPBounds(3u, dp)}),
            remainder, policy);
        const ValidatedScalarMultivariateFunctionPatch clock(p + NativeParameterTestDPBounds(1u, dp));
        const ValidatedVectorMultivariateFunctionPatch parameter_map(NativeParameterTestDPModel({p + q}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto a = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + a, time + a});
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{0, 5}, {0, 5}};
        const Vector<FloatDP> difference({FloatDP(1u, dp), FloatDP(-1, dp)});
        const auto check_result = [&](const ValidatedIntegrationStep& result,
            const ExactBoxType& original, const ExactBoxType& fixed, bool timed,
            const StepSizeType& expected_start, AffinePreconditioningStrategy strategy) {
            ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), expected_start);
            ARIADNE_TESTING_EXPECT_EQUAL(result.has_explicit_time(), timed);
            ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain(), fixed);
            ARIADNE_TESTING_REQUIRE(result.time_step() > StepSizeType(0u));
            ARIADNE_TESTING_REQUIRE(result.time_step() <= h);
            ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), original);
            ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), original);
            for (SizeType i = 0u; i != result.reach_models().size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(result.reach_parameter_domain(i), original);
            const auto* symbolic = result.symbolic_continuation();
            ARIADNE_TESTING_REQUIRE(symbolic != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->initial_time(), expected_start);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->time_step(), result.time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->has_explicit_time(), timed);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->constant_parameter_domain(), fixed);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().domain(), original);
            ARIADNE_TESTING_EXPECT_EQUAL(symbolic->evolve_model().remainder_policy().max_generators, policy.max_generators);
            ARIADNE_TESTING_REQUIRE(result.has_affine_continuation());
            ARIADNE_TESTING_EXPECT_EQUAL(result.affine_continuation()->strategy, strategy);
            const auto& next = result.affine_continuation()->state;
            ARIADNE_TESTING_REQUIRE(next.symbolic_mapping() != nullptr);
            ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
            ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), original);
            ARIADNE_TESTING_EXPECT_EQUAL(next.symbolic_mapping()->physical_policy.max_generators, policy.max_generators);
            ARIADNE_TESTING_PROVE(symbolic->evolve_model().symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
            const auto next_physical = next.symbolic_mapping()->local.linear_image(next.linear_map());
            ARIADNE_TESTING_PROVE(next_physical.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
        };
        const auto check_fibre = [&](const ValidatedIntegrationStep& result,
            const StepSizeType& elapsed_before, const Vector<NativeParameterTestDPBounds>& sample,
            const Vector<NativeParameterTestDPBounds>& initial_value, const NativeParameterTestDPBounds& clock0, const NativeParameterTestDPBounds& fixed) {
            const auto exact = [&](SizeType j, const NativeParameterTestDPBounds& elapsed) {
                return initial_value[j] + (clock0 + fixed) * elapsed + sqr(elapsed) / NativeParameterTestDPBounds(2u, dp);
            };
            const auto* symbolic = result.symbolic_continuation();
            const auto& next = result.affine_continuation()->state;
            const auto next_physical = next.symbolic_mapping()->local.linear_image(next.linear_map());
            const NativeParameterTestDPBounds elapsed(elapsed_before + result.time_step(), dp);
            const auto endpoint = symbolic->evolve_model()(sample);
            const auto ordinary = result.evolve_model()(sample);
            const auto retained = next.physical_mapping()(sample);
            const auto carried = next_physical(sample);
            for (SizeType j = 0u; j != 2u; ++j) {
                const auto lower = exact(j, elapsed) - NativeParameterTestDPBounds(radius);
                const auto upper = exact(j, elapsed) + NativeParameterTestDPBounds(radius);
                const auto reconstructed = NativeParameterTestDPBounds(next.centre()[j]) + carried[j];
                ARIADNE_TESTING_PROVE(refines(lower, endpoint[j]));
                ARIADNE_TESTING_PROVE(refines(upper, endpoint[j]));
                ARIADNE_TESTING_PROVE(refines(lower, ordinary[j]));
                ARIADNE_TESTING_PROVE(refines(upper, ordinary[j]));
                ARIADNE_TESTING_PROVE(refines(lower, retained[j]));
                ARIADNE_TESTING_PROVE(refines(upper, retained[j]));
                ARIADNE_TESTING_PROVE(refines(lower, reconstructed));
                ARIADNE_TESTING_PROVE(refines(upper, reconstructed));
            }
            const auto middle = result.initial_time() + hlf(result.time_step());
            const NativeParameterTestDPBounds middle_elapsed(elapsed_before + hlf(result.time_step()), dp);
            const auto sections = symbolic->reach_sections(middle);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const auto& section : sections) {
                ARIADNE_TESTING_PROVE(section.symbolic_remainder().support(difference).raw() < FloatDP(0.0009765625_x, dp));
                const auto value = section(sample);
                for (SizeType j = 0u; j != 2u; ++j) {
                    ARIADNE_TESTING_PROVE(refines(exact(j, middle_elapsed) - NativeParameterTestDPBounds(radius), value[j]));
                    ARIADNE_TESTING_PROVE(refines(exact(j, middle_elapsed) + NativeParameterTestDPBounds(radius), value[j]));
                }
            }
        };
        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            // Isolate each frame strategy, including its numerical configuration.
            std::unique_ptr<IntegratorBase> local(prototype.clone());
            auto& solver = *local;
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            solver.set_remainder_policy(policy);
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);
            const auto first = solver.step(ValidatedIntegrationRequest(field, timed_initial, start, h, parameters, bound));
            check_result(first, timed_chart, parameters, true, start, strategy);
            ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), h);
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            check_result(second, timed_chart, parameters, true, first.final_time(), strategy);
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            const auto check_geometry = [&](const ValidatedIntegrationStep& previous_step,
                                             const ValidatedIntegrationStep& continued_step) {
                const auto leaves = previous_step.parameter_partition()->subdomains();
                const auto continued = continued_step.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(continued.size() == leaves.size());
                for (SizeType i = 0u; i != leaves.size(); ++i)
                    ARIADNE_TESTING_EXPECT_EQUAL(continued[i], leaves[i]);
            };
            check_geometry(first, second);
            for (const NativeParameterTestDPBounds& r : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& t : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    for (const NativeParameterTestDPBounds& fixed : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                        const Vector<NativeParameterTestDPBounds> sample{r, t, fixed};
                        const Vector<NativeParameterTestDPBounds> value{r + t + fixed + NativeParameterTestDPBounds(2u, dp), r - t + fixed + NativeParameterTestDPBounds(3u, dp)};
                        check_fibre(first, StepSizeType(0u), sample, value, NativeParameterTestDPBounds(start, dp), fixed);
                        check_fibre(second, first.time_step(), sample, value, NativeParameterTestDPBounds(start, dp), fixed);
                    }
                }
            }
            if (!check_conditioned) {
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver.step(ValidatedIntegrationRequest::with_conditioning(
                        field, initial, clock, parameter_map, suggest(h))));
                continue;
            }
            const auto correlated_first = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field, initial, clock, parameter_map, suggest(h)));
            check_result(correlated_first, chart, ExactBoxType(0u), false, StepSizeType(0u), strategy);
            const auto next_clock = correlated_first.endpoint_clock_map(clock);
            const auto correlated_second = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field, correlated_first, next_clock, parameter_map, suggest(h)));
            check_result(correlated_second, chart, ExactBoxType(0u), false, StepSizeType(0u), strategy);
            check_geometry(correlated_first, correlated_second);
            for (const NativeParameterTestDPBounds& r : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& t : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    const Vector<NativeParameterTestDPBounds> sample{r, t};
                    const Vector<NativeParameterTestDPBounds> value{r + t + NativeParameterTestDPBounds(2u, dp), r - t + NativeParameterTestDPBounds(3u, dp)};
                    check_fibre(correlated_first, StepSizeType(0u), sample, value, r + NativeParameterTestDPBounds(1u, dp), r + t);
                    check_fibre(correlated_second, correlated_first.time_step(), sample, value, r + NativeParameterTestDPBounds(1u, dp), r + t);
                    ARIADNE_TESTING_PROVE(refines(r + NativeParameterTestDPBounds(1u, dp) + NativeParameterTestDPBounds(correlated_first.time_step(), dp), next_clock(sample)));
                }
            }
        }
    }

    void test_prepared_affine_symbolic_timed_equations() {
        PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(3u));
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_affine_symbolic_timed_classical() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorSeriesIntegrator solver(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_affine_symbolic_timed_graded() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_original_affine_symbolic_timed() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        GradedTaylorSeriesIntegrator solver(step_maximum_error = 1e-8, sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumSpacialOrder(2u), MinimumTemporalOrder(4u), MaximumSpacialOrder(2u), MaximumTemporalOrder(4u));
        solver.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
        check_prepared_affine_symbolic_timed_equations(solver, false);
    }

    void test_prepared_affine_symbolic_timed_picard() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        TaylorPicardIntegrator solver(StepMaximumError(1e-8), sweeper, DEFAULT_LIPSCHITZ_TOLERANCE,
            MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_affine_symbolic_timed_graded_picard() {
        GradedTaylorPicardIntegrator solver(StepMaximumError(1e-8), Order(4u));
        solver.set_maximum_error_refinement_iterations(1u);
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    void test_prepared_affine_symbolic_timed_exponential() {
        ExponentialSeriesIntegrator solver(StepMaximumError(1e-8), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        check_prepared_affine_symbolic_timed_equations(solver);
    }

    //! \brief Affine fixed parameters and correlated maps retain different time semantics.
    void test_prepared_affine_timed_equations() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType states{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const ExactBoxType parameters{{-0.25_x, 0.25_x}};
        const auto timed_chart = product(states, parameters);
        const StepSizeType start(0.5_x), h(0.03125_x);
        const UpperBoxType bound{{-1, 5}, {-1, 5}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto timed_coordinates = NativeParameterTestDPModel::identity(timed_chart, sweeper);
        const auto correlated_coordinates = NativeParameterTestDPModel::identity(states, sweeper);
        const auto p = correlated_coordinates.get(0u);
        const auto q = correlated_coordinates.get(1u);
        const ValidatedVectorMultivariateFunctionPatch mapping(NativeParameterTestDPModel({
            p + q + NativeParameterTestDPBounds(2u, dp), q + NativeParameterTestDPBounds(3u, dp)}));
        const ValidatedScalarMultivariateFunctionPatch clock(p + NativeParameterTestDPBounds(1u, dp));
        const ValidatedVectorMultivariateFunctionPatch correlated_parameters(NativeParameterTestDPModel({p + q}));
        const ValidatedVectorMultivariateFunctionPatch timed_mapping(NativeParameterTestDPModel({
            timed_coordinates.get(0u) + timed_coordinates.get(2u) + NativeParameterTestDPBounds(2u, dp),
            timed_coordinates.get(1u) + NativeParameterTestDPBounds(3u, dp)}));
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto a = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(4u, Real(0));
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + a, zero});

        for (auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
            PosteriorTaylorIntegrator solver(StepMaximumError(1e-8), SpacialOrder(3u), TemporalOrder(3u));
            solver.set_affine_preconditioning(strategy, ExactDouble(1e-6));
            NumericalProducerTestAccess::enable(solver, 1u, ParameterPartitionPolicy::STATIC);

            const auto check_result = [&](const ValidatedIntegrationStep& result, const ExactBoxType& chart,
                const ExactBoxType& fixed, bool timed, const StepSizeType& expected_start,
                const StepSizeType& elapsed_before, const Vector<NativeParameterTestDPBounds>& sample,
                const NativeParameterTestDPBounds& x0, const NativeParameterTestDPBounds& y0, const NativeParameterTestDPBounds& clock0, const NativeParameterTestDPBounds& parameter) {
                ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), expected_start);
                ARIADNE_TESTING_EXPECT_EQUAL(result.has_explicit_time(), timed);
                ARIADNE_TESTING_EXPECT_EQUAL(result.constant_parameter_domain(), fixed);
                ARIADNE_TESTING_REQUIRE(result.time_step() > StepSizeType(0u));
                ARIADNE_TESTING_REQUIRE(result.time_step() <= h);
                ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(result.has_affine_continuation());
                ARIADNE_TESTING_EXPECT_EQUAL(result.affine_continuation()->strategy, strategy);
                const auto& next = result.affine_continuation()->state;
                ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_domain(), chart);
                ARIADNE_TESTING_REQUIRE(next.has_physical_mapping());
                const auto exact_x = [&](const NativeParameterTestDPBounds& elapsed) {
                    return x0 + (clock0 + parameter) * elapsed + hlf(sqr(elapsed));
                };
                const NativeParameterTestDPBounds end(elapsed_before + result.time_step(), dp);
                const auto value = result.evolve_model()(sample);
                const auto retained = next.physical_mapping()(sample);
                const auto carried = next.normalised_mapping()(sample);
                const Vector<NativeParameterTestDPBounds> exact{exact_x(end), y0};
                for (SizeType j = 0u; j != 2u; ++j) {
                    NativeParameterTestDPBounds reconstructed(next.centre()[j]);
                    for (SizeType k = 0u; k != 2u; ++k)
                        reconstructed += NativeParameterTestDPBounds(next.linear_map()[j][k]) * carried[k];
                    ARIADNE_TESTING_PROVE(refines(exact[j], value[j]));
                    ARIADNE_TESTING_PROVE(refines(exact[j], retained[j]));
                    ARIADNE_TESTING_PROVE(refines(exact[j], reconstructed));
                }
                ARIADNE_TESTING_PROVE(refines(value[1u], y0));
                for (SizeType slab = 0u; slab != result.reach_models().size(); ++slab)
                    ARIADNE_TESTING_EXPECT_EQUAL(result.reach_parameter_domain(slab), chart);
                const auto sections = result.reach_sections(expected_start + hlf(result.time_step()));
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                const NativeParameterTestDPBounds middle(elapsed_before + hlf(result.time_step()), dp);
                for (const auto& section : sections) {
                    const auto v = section(sample);
                    ARIADNE_TESTING_PROVE(refines(exact_x(middle), v[0u]));
                    ARIADNE_TESTING_PROVE(refines(y0, v[1u]));
                    ARIADNE_TESTING_PROVE(refines(v[1u], y0));
                }
            };

            const auto first = solver.step(ValidatedIntegrationRequest(field, timed_mapping, start, suggest(h), parameters));
            const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
            ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), h);
            const auto correlated_first = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field, mapping, clock, correlated_parameters, suggest(h)));
            const auto next_clock = correlated_first.endpoint_clock_map(clock);
            const auto correlated_second = solver.step(ValidatedIntegrationRequest::with_conditioning(
                field, correlated_first, next_clock, correlated_parameters, suggest(h)));
            for (const NativeParameterTestDPBounds& u : {NativeParameterTestDPBounds(-0.125_x, dp), NativeParameterTestDPBounds(0.125_x, dp)}) {
                for (const NativeParameterTestDPBounds& v : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                    for (const NativeParameterTestDPBounds& fixed : {NativeParameterTestDPBounds(-0.25_x, dp), NativeParameterTestDPBounds(0.25_x, dp)}) {
                        const Vector<NativeParameterTestDPBounds> sample{u, v, fixed};
                        check_result(first, timed_chart, parameters, true, start, StepSizeType(0u),
                            sample, u + fixed + NativeParameterTestDPBounds(2u, dp), v + NativeParameterTestDPBounds(3u, dp), NativeParameterTestDPBounds(start, dp), fixed);
                        check_result(second, timed_chart, parameters, true, first.final_time(), first.time_step(),
                            sample, u + fixed + NativeParameterTestDPBounds(2u, dp), v + NativeParameterTestDPBounds(3u, dp), NativeParameterTestDPBounds(start, dp), fixed);
                    }
                    const Vector<NativeParameterTestDPBounds> sample{u, v};
                    check_result(correlated_first, states, ExactBoxType(0u), false, StepSizeType(0u), StepSizeType(0u),
                        sample, u + v + NativeParameterTestDPBounds(2u, dp), v + NativeParameterTestDPBounds(3u, dp), u + NativeParameterTestDPBounds(1u, dp), u + v);
                    check_result(correlated_second, states, ExactBoxType(0u), false, StepSizeType(0u), correlated_first.time_step(),
                        sample, u + v + NativeParameterTestDPBounds(2u, dp), v + NativeParameterTestDPBounds(3u, dp), u + NativeParameterTestDPBounds(1u, dp), u + v);
                    ARIADNE_TESTING_PROVE(refines(u + NativeParameterTestDPBounds(1u, dp) + NativeParameterTestDPBounds(correlated_first.time_step(), dp), next_clock(sample)));
                }
            }
        }
    }

    //! \brief Public native affine symbolic dispatch, both endpoint policies.
    void test_mp_public_affine_symbolic_dispatch() {
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const State initial(M::identity(chart, exact),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0.0009765625_x, precision);
            for (auto* solver : {static_cast<IntegratorBase*>(&ordinary), static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                solver->set_remainder_policy(policy);
                for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    solver->set_affine_preconditioning(strategy, ExactDouble(0.0009765625));
                    for (const auto endpoint : {AffineEndpointEvaluation::NATIVE_ENDPOINT,
                                                AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION}) {
                        solver->set_affine_endpoint_evaluation(endpoint);
                        for (const auto coordinates : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                            solver->set_affine_bounding_coordinates(coordinates);
                            const auto first = solver->step_native(ValidatedIntegrationRequest(field, initial, suggest(h), start), limit);
                            const auto second = solver->step_native(ValidatedIntegrationRequest(field, first, suggest(h)), limit);
                            ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                            ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                            for (const auto* result : {&first, &second}) {
                                ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                                const auto& frame = result->affine_continuation()->state;
                                ARIADNE_TESTING_REQUIRE(frame.native_symbolic_mapping<FloatMP>() != nullptr);
                                ARIADNE_TESTING_EXPECT_EQUAL(frame.parameter_domain(), chart);
                                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                                const auto* flow = result->native_symbolic_continuation<FloatMP>();
                                ARIADNE_TESTING_REQUIRE(flow != nullptr);
                                const auto check = [&](const State& branch, const StepSizeType& instant) {
                                    ARIADNE_TESTING_EXPECT_EQUAL(branch.precision(), precision);
                                    ARIADNE_TESTING_EXPECT_EQUAL(branch.domain(), chart);
                                    const auto value = branch(Vector<B>(2u, B(zero)));
                                    const B elapsed(instant-start, precision);
                                    ARIADNE_TESTING_PROVE(refines(elapsed-B(radius), value[0u]));
                                    ARIADNE_TESTING_PROVE(refines(elapsed+B(radius), value[0u]));
                                    ARIADNE_TESTING_EXPECT_EQUAL(value[1u].lower_raw(), -radius);
                                    ARIADNE_TESTING_EXPECT_EQUAL(value[1u].upper_raw(), radius);
                                    ARIADNE_TESTING_PROVE(branch.symbolic_remainder().support(Vector<FloatMP>{one,-one}).raw() < radius);
                                };
                                check(flow->reach_section(result->initial_time()+hlf(result->time_step())),
                                    result->initial_time()+hlf(result->time_step()));
                                check(flow->evolve_model(), result->final_time());
                                ARIADNE_TESTING_EXPECT_EQUAL(result->native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                            }
                        }
                    }
                }
            }
        }
    }

    //! \brief Exercise the common affine transaction through public MP dispatch.
    //! \brief Physical row certificates and exact stationary restoration in native MP dispatch.
    void check_mp_coordinated_affine_dispatch(const IntegratorBase& prototype, bool check_all_precisions = false) {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using State = SymbolicRemainderPolicy::Function<FloatMP>;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.125_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[0u]-x[0u]+1, x[1u]-x[1u]});
        const SymbolicRemainderPolicy policy(16u);
        for (const auto& precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                      MultiplePrecision(256_bits)}) {
            // All producers retain MP128, including the sub-DP shifts where used.
            // The representative TaylorPicard also exercises MP53 and MP256.
            if (!check_all_precisions && precision.bits() != 128u) continue;
            const FloatMP zero(0u, precision), one(1u, precision), radius(0.03125_x, precision);
            const FloatMP limit(0.125_x, precision), reach_budget(0.015625_x, precision),
                endpoint_budget(0.0078125_x, precision);
            const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(precision, 4u,
                GradedSweepMode::Threshold, FloatMP(0x1p-15_x, precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const State initial(M::identity(chart, sweeper),
                State::Remainder(Vector<FloatMP>(2u, zero), Matrix<FloatMP>(2u, 1u, radius),
                    Vector<FloatMP>(2u, zero)), policy);
            const ValidatedVectorMultivariateFunctionPatch mapping(initial.materialize());
            const std::unique_ptr<IntegratorBase> solver(prototype.clone());
            solver->set_function_factory(factory);
            for (bool symbolic : {false, true}) {
                if (symbolic) solver->set_remainder_policy(policy);
                else solver->set_remainder_policy(IntervalRemainderPolicy{});
                for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    solver->set_affine_preconditioning(strategy, ExactDouble(0.03125));
                    solver->set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
                    solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::NATIVE_ENDPOINT);
                    for (bool target_reach : {false, true}) {
                        TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                            {target_reach ? std::optional<std::vector<FloatMP>>(std::vector<FloatMP>{reach_budget, zero})
                                          : std::nullopt,
                             std::vector<FloatMP>{endpoint_budget, zero}}, 0u, false, std::nullopt,
                            TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 0u, true, std::nullopt}};
                        configuration.predict_compatible_affine = true;
                        const TypedCoordinatedAccuracyHistory<FloatMP> history;
                        TypedCoordinatedAccuracyAttemptReport<FloatMP> report;
                        TypedNativeCoordinatedAccuracyCandidate<FloatMP> candidate{configuration, history, report};
                        const auto request = symbolic ? ValidatedIntegrationRequest(field, initial, suggest(h))
                            : ValidatedIntegrationRequest(field, mapping, suggest(h));
                        const auto result = NumericalProducerTestAccess::dispatch_mp_coordinated(
                            *solver, request, limit, candidate);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                        ARIADNE_TESTING_REQUIRE(result.has_affine_continuation());
                        ARIADNE_TESTING_PROVE(result.affine_continuation()->state.uses_native_mp());
                        ARIADNE_TESTING_REQUIRE(report.affine_input_frame.has_value());
                        ARIADNE_TESTING_EXPECT_EQUAL(report.affine_input_frame->linear.zero_element().precision(), precision);
                        ARIADNE_TESTING_REQUIRE(report.affine_record.has_value());
                        ARIADNE_TESTING_REQUIRE(report.affine_record->endpoint.has_value());
                        ARIADNE_TESTING_PROVE(report.record.reaches.empty() && !report.record.endpoint);
                        const auto check = [&](const auto& record, const FloatMP& budget) {
                            const auto certificate = composition_certificate(record);
                            ARIADNE_TESTING_PROVE(certificate.complete());
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_targets[0u], budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[0u].precision(), precision);
                            ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] <= budget);
                            ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[1u], zero);
                            ARIADNE_TESTING_EXPECT_EQUAL(record.mapped_local_errors[1u], zero);
                        };
                        check(*report.affine_record->endpoint, endpoint_budget);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.affine_record->reaches.size(),
                            target_reach ? result.reach_models().size() : 0u);
                        for (const auto& reach : report.affine_record->reaches) check(reach, reach_budget);
                        const auto* endpoint = dynamic_cast<const M*>(result.evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        const auto value = (*endpoint)(Vector<B>(2u, B(zero)));
                        ARIADNE_TESTING_PROVE(refines(B(h, precision) - B(radius), value[0u]));
                        ARIADNE_TESTING_PROVE(refines(B(h, precision) + B(radius), value[0u]));
                        ARIADNE_TESTING_EXPECT_EQUAL(value[1u].lower_raw(), -radius);
                        ARIADNE_TESTING_EXPECT_EQUAL(value[1u].upper_raw(), radius);
                        if (symbolic) {
                            const auto* flow = result.native_symbolic_continuation<FloatMP>();
                            ARIADNE_TESTING_REQUIRE(flow != nullptr);
                            ARIADNE_TESTING_PROVE(flow->evolve_model().symbolic_remainder()
                                .support(Vector<FloatMP>{one, -one}).raw() < radius);
                        }
                        ARIADNE_TESTING_PROVE(!report.accepted && !history.local);
                    }
                }
                // An implicit first chart is prepared using the original
                // factory, before any local retuning or affine factorization.
                const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                    {{}, std::vector<FloatMP>{endpoint_budget, zero}}, 0u, false, std::nullopt,
                    TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 0u, true, 1024u}};
                const TypedCoordinatedAccuracyHistory<FloatMP> history;
                TypedCoordinatedAccuracyAttemptReport<FloatMP> report;
                TypedNativeCoordinatedAccuracyCandidate<FloatMP> candidate{configuration, history, report};
                const auto first = NumericalProducerTestAccess::dispatch_mp_coordinated(*solver,
                    ValidatedIntegrationRequest(field, chart, suggest(h)), limit, candidate);
                ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), chart);
                ARIADNE_TESTING_REQUIRE(report.affine_record && report.affine_record->endpoint);
                ARIADNE_TESTING_PROVE(composition_certificate(*report.affine_record->endpoint).complete());
                ARIADNE_TESTING_EXPECT_EQUAL(*native_mp_local_accuracy_baseline(*solver, limit).absolute_sweep_threshold,
                    FloatMP(0x1p-15_x, precision));
            }
        }
    }

    //! \brief All seven methods use the common MP physical accuracy transaction.
    void test_mp_coordinated_affine_dispatch() {
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(4u));
        graded.set_maximum_error_refinement_iterations(2u);
        check_mp_coordinated_affine_dispatch(ordinary, true);
        check_mp_coordinated_affine_dispatch(graded);
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr &&
                dynamic_cast<const GradedTaylorPicardIntegrator*>(&prototype) == nullptr)
                check_mp_coordinated_affine_dispatch(prototype);
        });
    }

    void test_mp_public_affine_dispatch() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[1u], EffectiveScalarMultivariateFunction::constant(2u, 0u)});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const auto id = M::identity(chart, exact);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const M carried({id.get(0u) + B(delta), id.get(1u)});
            const ValidatedVectorMultivariateFunctionPatch mapping(carried);
            const Sweeper<FloatDP> dp_sweeper = TrivialSweeper<FloatDP>(dp);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), dp_sweeper,
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0.03125_x, precision);
            for (auto* solver : {static_cast<IntegratorBase*>(&ordinary), static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    solver->set_affine_preconditioning(strategy, ExactDouble(0.03125));
                    const ValidatedIntegrationRequest request(field, mapping, suggest(h));
                    const auto first = solver->step_native(request, limit);
                    const auto next = solver->step_native(ValidatedIntegrationRequest(field, first, suggest(h)), limit);
                    for (const auto* result : {&first, &next}) {
                        ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                        ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                        const auto& continuation = *result->affine_continuation();
                        ARIADNE_TESTING_EXPECT_EQUAL(continuation.strategy, strategy);
                        ARIADNE_TESTING_PROVE(continuation.state.uses_native_mp());
                        ARIADNE_TESTING_EXPECT_EQUAL(continuation.state.native_centre<FloatMP>()[0u].precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                        ARIADNE_TESTING_PROVE(result->time_step() > StepSizeType(0u));
                        ARIADNE_TESTING_PROVE(result->time_step() <= h);
                        const auto* endpoint = dynamic_cast<const M*>(result->evolve_model().raw_pointer());
                        ARIADNE_TESTING_REQUIRE(endpoint != nullptr);
                        ARIADNE_TESTING_EXPECT_EQUAL(endpoint->precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(endpoint->model(1u).error().raw(), FloatMP(0u, precision));
                        ARIADNE_TESTING_EXPECT_EQUAL(result->native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                        for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                            for (const auto& b : {chart[1u].lower_bound(), chart[1u].upper_bound()}) {
                                const B state(Dyadic(a), precision), parameter(Dyadic(b), precision);
                                const B elapsed(Dyadic(result->final_time()), precision);
                                const auto value = (*endpoint)(Vector<B>{state, parameter});
                                ARIADNE_TESTING_PROVE(refines(state + B(delta) + elapsed * parameter, value[0u]));
                                ARIADNE_TESTING_EXPECT_EQUAL(value[1u].lower_raw(), parameter.lower_raw());
                                ARIADNE_TESTING_EXPECT_EQUAL(value[1u].upper_raw(), parameter.upper_raw());
                            }
                        }
                    }
                    ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), first.final_time());
                    const auto other = MultiplePrecision(precision.bits() == 53u ? 128_bits : 53_bits);
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        solver->step_native(ValidatedIntegrationRequest(field, first, suggest(h)),
                            FloatMP(0.03125_x, other)));
                }
            }
        }
    }

    //! \brief Public affine conditioning retains native clock/state/parameter fibres.
    void check_mp_public_affine_conditioning(const IntegratorBase& prototype, bool symbolic, bool check_all_precisions = false) {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using S = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}, {-0.25_x, 0.25_x}};
        const StepSizeType h(0.03125_x);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(4u, 2u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(4u, 3u);
        const auto zero = EffectiveScalarMultivariateFunction::constant(4u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + parameter, zero});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            // All producers retain MP128, including the sub-DP shifts where used.
            // The representative TaylorPicard also exercises MP53 and MP256.
            if (!check_all_precisions && precision.bits() != 128u) continue;
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto id = M::identity(chart, exact);
            const B one(1u, precision), two(2u, precision), three(3u, precision), shift(delta);
            const M initial({id.get(0u) + id.get(1u) + two + shift, id.get(1u) + three});
            const ValidatedVectorMultivariateFunctionPatch mapping(initial);
            const ValidatedScalarMultivariateFunctionPatch clock(id.get(0u) + one + shift);
            const ValidatedVectorMultivariateFunctionPatch parameters(M({-id.get(0u) + one + shift}));
            const FloatMP limit(0.0009765625_x, precision);
            for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                const std::unique_ptr<IntegratorBase> solver(prototype.clone());
                solver->set_function_factory(factory);
                if (symbolic) solver->set_remainder_policy(SymbolicRemainderPolicy(16u));
                solver->set_affine_preconditioning(strategy, ExactDouble(0.0009765625));
                solver->set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
                solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::NATIVE_ENDPOINT);
                const auto request = ValidatedIntegrationRequest::with_conditioning(
                    field, mapping, clock, parameters, suggest(h));
                const auto first = solver->step_native(request, limit);
                const auto next_clock = first.endpoint_clock_map(clock);
                const auto* native_clock = dynamic_cast<const S*>(next_clock.raw_pointer());
                ARIADNE_TESTING_REQUIRE(native_clock != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(native_clock->precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(next_clock.domain(), chart);
                const auto second = solver->step_native(ValidatedIntegrationRequest::with_conditioning(
                    field, first, next_clock, parameters, suggest(h)), limit);
                for (const auto* result : {&first, &second}) {
                    ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                    ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                    const auto& frame = result->affine_continuation()->state;
                    if (symbolic) {
                        ARIADNE_TESTING_REQUIRE(result->native_symbolic_continuation<FloatMP>() != nullptr);
                        ARIADNE_TESTING_REQUIRE(frame.native_symbolic_mapping<FloatMP>() != nullptr);
                    }
                    ARIADNE_TESTING_PROVE(frame.uses_native_mp());
                    ARIADNE_TESTING_EXPECT_EQUAL(frame.parameter_domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(!result->has_explicit_time());
                    ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain(), ExactBoxType(0u));
                    ARIADNE_TESTING_REQUIRE(result->time_step() > StepSizeType(0u));
                    ARIADNE_TESTING_PROVE(result->time_step() <= h);
                    const auto before = result == &first ? StepSizeType(0u) : first.time_step();
                    for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                        for (const auto& b : {chart[1u].lower_bound(), chart[1u].upper_bound()}) {
                            const B u(Dyadic(a), precision), v(Dyadic(b), precision);
                            const Vector<B> sample{u, v};
                            const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& map, const StepSizeType& elapsed) {
                                const auto* native = dynamic_cast<const M*>(map.raw_pointer());
                                ARIADNE_TESTING_REQUIRE(native != nullptr);
                                ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                                ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                                const B t(Dyadic(elapsed), precision);
                                const auto value = (*native)(sample);
                                const auto expected = u + v + two + shift + (two + shift + shift)*t + hlf(sqr(t));
                                ARIADNE_TESTING_PROVE(refines(expected, value[0u]));
                                ARIADNE_TESTING_PROVE(refines(v + three, value[1u]));
                                ARIADNE_TESTING_PROVE(refines(value[1u], v + three));
                                // At a fixed fibre, clock and parameter cancel their
                                // shared uncertain coordinate. A box-only replacement
                                // would introduce spurious width of order h.
                                ARIADNE_TESTING_PROVE(sub(up, value[0u].upper_raw(), value[0u].lower_raw())
                                    < FloatMP(0.00390625_x, precision));
                            };
                            check(result->evolve_model(), before + result->time_step());
                            check(frame.physical_mapping(), before + result->time_step());
                            const auto middle = hlf(result->time_step());
                            const auto sections = result->reach_sections(middle);
                            ARIADNE_TESTING_REQUIRE(!sections.empty());
                            for (const auto& section : sections) check(section, before + middle);
                            const auto actual_clock = (*native_clock)(sample);
                            ARIADNE_TESTING_PROVE(refines(u + one + shift + B(Dyadic(first.time_step()), precision), actual_clock));
                        }
                    }
                }
                const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
                const auto wrong = M::identity(chart, TrivialSweeper<FloatMP>(other));
                const ValidatedVectorMultivariateFunctionPatch wrong_parameters(M({wrong.get(0u)}));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    solver->step_native(ValidatedIntegrationRequest::with_conditioning(
                        field, mapping, clock, wrong_parameters, suggest(h)), limit));
                // Unsupported coordinate/endpoint combinations must not
                // silently fall back to an autonomous DP path.
                solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step_native(request, limit));
                solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::NATIVE_ENDPOINT);
                solver->set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver->step_native(request, limit));
                solver->set_affine_bounding_coordinates(AffineBoundingCoordinates::NATIVE);
            }
        }
    }

    //! \\brief Non-affine MP conditioning retains the original chart and correlated fibres.
    void check_mp_public_nonaffine_conditioning(const IntegratorBase& prototype, bool symbolic, bool controlled = false, bool check_all_precisions = false) {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using S = ValidatedScalarMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{time + parameter});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            // All producers retain MP128, including the sub-DP shifts where used.
            // The representative TaylorPicard also exercises MP53 and MP256.
            if (!check_all_precisions && precision.bits() != 128u) continue;
            const Sweeper<FloatMP> exact = controlled
                ? Sweeper<FloatMP>(GradedThresholdSweeper<FloatMP>(precision, 4u, FloatMP(0x1p-15_x, precision)))
                : Sweeper<FloatMP>(TrivialSweeper<FloatMP>(precision));
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const B one(1u, precision), two(2u, precision), shift(delta);
            const auto id = M::identity(chart, exact);
            const FloatMP initial_radius(symbolic ? 0x1p-12_x : 0.0_x, precision);
            M initial({id.get(0u) + two + shift});
            if (symbolic)
                initial.model(0u).set_error(FloatMPError(initial_radius));
            const ValidatedVectorMultivariateFunctionPatch mapping(initial);
            const ValidatedScalarMultivariateFunctionPatch clock(id.get(0u) + one + shift);
            const ValidatedVectorMultivariateFunctionPatch parameters(M({-id.get(0u) + one + shift}));
            // Isolate configuration and controller history for each method and bit count.
            const std::unique_ptr<IntegratorBase> instance(prototype.clone());
            auto& solver = *instance;
            solver.set_function_factory(factory);
            if (symbolic)
                solver.set_remainder_policy(SymbolicRemainderPolicy(16u));
            const FloatMP limit(0.0009765625_x, precision);
            const auto request = ValidatedIntegrationRequest::with_conditioning(
                field, mapping, clock, parameters, suggest(h));
            const FloatMP reach_budget(0.001953125_x, precision), endpoint_budget(0.0009765625_x, precision);
            const TypedCoordinatedAccuracyConfiguration<FloatMP> configuration{
                {std::vector<FloatMP>{reach_budget}, std::vector<FloatMP>{endpoint_budget}},
                0u, false, std::nullopt,
                TypedCoordinatedLocalAccuracyConfiguration<FloatMP>{limit, 0u, true, std::nullopt}};
            NativeMPCoordinatedAccuracyController controller(configuration, limit);
            const auto advance = [&](const ValidatedIntegrationRequest& input) {
                if (!controlled) return solver.step_native(input, limit);
                auto result = controller.step(solver, input);
                const auto& report = controller.last_attempt();
                ARIADNE_TESTING_PROVE(report.accepted);
                ARIADNE_TESTING_REQUIRE(report.local.has_value());
                ARIADNE_TESTING_REQUIRE(report.record.endpoint.has_value());
                ARIADNE_TESTING_PROVE(!report.affine_record.has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(report.record.reaches.size(), result.reach_models().size());
                const auto check_certificate = [&](const auto& record, const FloatMP& target) {
                    const auto certificate = composition_certificate(record);
                    ARIADNE_TESTING_PROVE(certificate.complete());
                    ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_targets[0u], target);
                    ARIADNE_TESTING_EXPECT_EQUAL(certificate.physical_total_errors[0u].precision(), precision);
                    ARIADNE_TESTING_PROVE(certificate.physical_total_errors[0u] <= target);
                };
                check_certificate(*report.record.endpoint, endpoint_budget);
                for (const auto& reach : report.record.reaches)
                    check_certificate(reach, reach_budget);
                return result;
            };
            const auto first = advance(request);
            const auto next_clock = first.endpoint_clock_map(clock);
            const auto* native_clock = dynamic_cast<const S*>(next_clock.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native_clock != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native_clock->precision(), precision);
            const auto second = advance(ValidatedIntegrationRequest::with_conditioning(
                field, first, next_clock, parameters, suggest(h)));
            for (const auto* result : {&first, &second}) {
                ARIADNE_TESTING_PROVE(!result->has_affine_continuation());
                if (symbolic) {
                    const auto* flow = result->native_symbolic_continuation<FloatMP>();
                    ARIADNE_TESTING_REQUIRE(flow != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(flow->evolve_model().domain(), chart);
                    const auto middle = flow->reach_section(hlf(result->time_step()));
                    ARIADNE_TESTING_EXPECT_EQUAL(middle.domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(middle.precision(), precision);
                } else {
                    ARIADNE_TESTING_PROVE(!result->has_symbolic_continuation());
                }
                ARIADNE_TESTING_PROVE(!result->has_explicit_time());
                ARIADNE_TESTING_EXPECT_EQUAL(result->constant_parameter_domain(), ExactBoxType(0u));
                ARIADNE_TESTING_EXPECT_EQUAL(result->initial_time(), StepSizeType(0u));
                ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_PROVE(result->time_step() > StepSizeType(0u));
                ARIADNE_TESTING_PROVE(result->time_step() <= h);
                const auto before = result == &first ? StepSizeType(0u) : first.time_step();
                const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& patch, const StepSizeType& elapsed) {
                    const auto* native = dynamic_cast<const M*>(patch.raw_pointer());
                    ARIADNE_TESTING_REQUIRE(native != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                    for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                        const B u(Dyadic(a), precision), duration(elapsed, precision);
                        const auto value = (*native)(Vector<B>{u})[0u];
                        const B expected = u + two + shift + (two + shift + shift)*duration + hlf(sqr(duration));
                        // In the symbolic case an actual inherited remainder
                        // must survive both steps and intermediate sections.
                        ARIADNE_TESTING_PROVE(refines(expected - B(initial_radius), value));
                        ARIADNE_TESTING_PROVE(refines(expected + B(initial_radius), value));
                        ARIADNE_TESTING_PROVE(sub(up, value.upper_raw(), value.lower_raw()) <
                            FloatMP(0.00390625_x, precision));
                    }
                };
                check(result->evolve_model(), before + result->time_step());
                const auto middle = hlf(result->time_step());
                const auto sections = result->reach_sections(middle);
                ARIADNE_TESTING_REQUIRE(!sections.empty());
                for (const auto& section : sections) check(section, before + middle);
            }
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const auto wrong = M::identity(chart, TrivialSweeper<FloatMP>(other));
            const ValidatedVectorMultivariateFunctionPatch wrong_parameters(M({wrong.get(0u)}));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                solver.step_native(ValidatedIntegrationRequest::with_conditioning(
                    field, mapping, clock, wrong_parameters, suggest(h)), limit));
            const auto wrong_limit = FloatMP(0.0009765625_x, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.step_native(request, wrong_limit));
        }
    }

    //! \brief All seven equation producers preserve the same MP correlated interval chart.
    void test_mp_public_interval_conditioning() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_mp_public_nonaffine_conditioning(prototype, false, false,
                dynamic_cast<const TaylorPicardIntegrator*>(&prototype) != nullptr);
        });
    }

    //! \brief All seven equation producers preserve the inherited symbolic uncertainty.
    void test_mp_public_symbolic_conditioning() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_mp_public_nonaffine_conditioning(prototype, true, false,
                dynamic_cast<const TaylorPicardIntegrator*>(&prototype) != nullptr);
        });
    }

    //! \brief All seven equation producers satisfy the native physical accuracy contract.
    void test_mp_public_coordinated_conditioning() {
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            check_mp_public_nonaffine_conditioning(prototype, false, true,
                dynamic_cast<const TaylorPicardIntegrator*>(&prototype) != nullptr);
            check_mp_public_nonaffine_conditioning(prototype, true, true,
                dynamic_cast<const TaylorPicardIntegrator*>(&prototype) != nullptr);
        });
    }

    //! \brief Preserve the original Picard configurations while extending to every producer.
    void check_mp_affine_conditioning_matrix(bool symbolic) {
        TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
            DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
        GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
        graded.set_maximum_error_refinement_iterations(2u);
        check_mp_public_affine_conditioning(ordinary, symbolic, true);
        check_mp_public_affine_conditioning(graded, symbolic);
        for_each_common_equation_producer([&](const IntegratorBase& prototype) {
            if (dynamic_cast<const TaylorPicardIntegrator*>(&prototype) == nullptr &&
                dynamic_cast<const GradedTaylorPicardIntegrator*>(&prototype) == nullptr)
                check_mp_public_affine_conditioning(prototype, symbolic);
        });
    }

    void test_mp_public_affine_conditioning() { check_mp_affine_conditioning_matrix(false); }

    void test_mp_public_affine_symbolic_conditioning() { check_mp_affine_conditioning_matrix(true); }

    //! \brief Public physical sections compose the native reach on the carried chart.
    void test_mp_public_affine_physical_sections() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.125_x, 0.25_x}, {0.5_x, 0.75_x}};
        const StepSizeType start(0.5_x), h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinates(2u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            x[1u], EffectiveScalarMultivariateFunction::constant(2u, 0u)});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const auto id = M::identity(chart, exact);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const ValidatedVectorMultivariateFunctionPatch mapping(M({id.get(0u) + B(delta), id.get(1u)}));
            const FloatMP limit(0.0009765625_x, precision);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
            graded.set_maximum_error_refinement_iterations(2u);
            for (auto* solver : {static_cast<IntegratorBase*>(&ordinary), static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                solver->set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
                for (const auto strategy : {AffinePreconditioningStrategy::TRANSLATE, AffinePreconditioningStrategy::QR}) {
                    solver->set_affine_preconditioning(strategy, ExactDouble(0.0009765625));
                    for (const auto coordinates : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                        solver->set_affine_bounding_coordinates(coordinates);
                        const auto first = solver->step_native(ValidatedIntegrationRequest(field, mapping, suggest(h), start), limit);
                        const auto second = solver->step_native(ValidatedIntegrationRequest(field, first, suggest(h)), limit);
                        ARIADNE_TESTING_EXPECT_EQUAL(first.initial_time(), start);
                        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                        for (const auto* result : {&first, &second}) {
                            ARIADNE_TESTING_REQUIRE(result->has_affine_continuation());
                            ARIADNE_TESTING_REQUIRE(result->parameter_partition().has_value());
                            ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                            ARIADNE_TESTING_EXPECT_EQUAL(result->evolve_model().domain(), chart);
                            const auto& frame = result->affine_continuation()->state;
                            ARIADNE_TESTING_PROVE(frame.uses_native_mp());
                            ARIADNE_TESTING_EXPECT_EQUAL(frame.parameter_domain(), chart);
                            ARIADNE_TESTING_REQUIRE(result->time_step() > StepSizeType(0u));
                            ARIADNE_TESTING_PROVE(result->time_step() <= h);
                            for (const auto& a : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                                for (const auto& b : {chart[1u].lower_bound(), chart[1u].upper_bound()}) {
                                    const B u(Dyadic(a), precision), v(Dyadic(b), precision);
                                    const Vector<B> sample{u, v};
                                    const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& map, const StepSizeType& instant) {
                                        const auto* native = dynamic_cast<const M*>(map.raw_pointer());
                                        ARIADNE_TESTING_REQUIRE(native != nullptr);
                                        ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                                        ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                                        const auto actual = (*native)(sample);
                                        const B elapsed(Dyadic(instant - start), precision);
                                        ARIADNE_TESTING_PROVE(refines(u + B(delta) + elapsed*v, actual[0u]));
                                        ARIADNE_TESTING_EXPECT_EQUAL(actual[1u].lower_raw(), v.lower_raw());
                                        ARIADNE_TESTING_EXPECT_EQUAL(actual[1u].upper_raw(), v.upper_raw());
                                    };
                                    check(result->evolve_model(), result->final_time());
                                    check(frame.physical_mapping(), result->final_time());
                                    for (const auto& instant : {result->initial_time() + hlf(result->time_step()), result->final_time()}) {
                                        const auto sections = result->reach_sections(instant);
                                        ARIADNE_TESTING_REQUIRE(!sections.empty());
                                        for (const auto& section : sections) check(section, instant);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    //! \brief Explicit affine bounder uses the selected coordinates and native precision.
    void test_mp_explicit_affine_bounder() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        struct RecordingBounder final : BounderBase {
            EulerBounder native;
            mutable std::vector<StepSizeType> durations;
            mutable std::vector<Vector<B>> observations;
            StepSizeType maximum;
            explicit RecordingBounder(const StepSizeType& cap)
                : BounderBase(DEFAULT_LIPSCHITZ_TOLERANCE, DEFAULT_MINIMUM_STEP_SIZE), maximum(cap) {}
            using BounderBase::compute;
            RecordingBounder* clone() const override { return new RecordingBounder(*this); }
            Void _write(OutputStream& os) const override { os << "RecordingMPAffineBounder"; }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction&,
                const BoxDomainType&, const BoxDomainType&, const Suggestion<StepSizeType>&) const override {
                throw std::logic_error("MP affine bounding fell back to adaptive DP");
            }
            Pair<StepSizeType, UpperBoxType> compute(const ValidatedVectorMultivariateFunction&,
                const BoxDomainType&, const StepSizeType&, const BoxDomainType&,
                const Suggestion<StepSizeType>&) const override {
                throw std::logic_error("MP affine bounding fell back to adaptive DP");
            }
            std::optional<UpperBoxType> try_compute_fixed(const ValidatedVectorMultivariateFunction&,
                const BoxDomainType&, const StepSizeType&, const BoxDomainType&,
                bool, const StepSizeType&) const override {
                throw std::logic_error("MP affine bounding fell back to fixed DP");
            }
            std::optional<Vector<B>> try_compute_fixed_mp(const ValidatedVectorMultivariateFunction& field,
                const Vector<B>& initial, const StepSizeType& start, const Vector<B>& parameters,
                bool timed, const StepSizeType& duration, MultiplePrecision precision) const override {
                durations.push_back(duration);
                observations.push_back(initial);
                if (duration > maximum) return std::nullopt;
                return native.try_compute_fixed_mp(field, initial, start, parameters, timed, duration, precision);
            }
        };
        const ExactBoxType chart{{1, 1.125_x}};
        const StepSizeType h(0.03125_x), cap(0.015625_x);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            EffectiveScalarMultivariateFunction::constant(1u, 1u)});
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto id = M::identity(chart, exact);
            const M carried({id.get(0u) + B(delta)});
            const ValidatedVectorMultivariateFunctionPatch mapping(carried);
            TaylorPicardIntegrator ordinary(StepMaximumError(1e-6), TrivialSweeper<FloatDP>(dp),
                DEFAULT_LIPSCHITZ_TOLERANCE, MinimumTemporalOrder(4u), MaximumTemporalOrder(4u));
            GradedTaylorPicardIntegrator graded(StepMaximumError(1e-6), Order(3u));
            graded.set_maximum_error_refinement_iterations(2u);
            const FloatMP limit(0.03125_x, precision);
            for (auto* solver : {static_cast<IntegratorBase*>(&ordinary), static_cast<IntegratorBase*>(&graded)}) {
                solver->set_function_factory(factory);
                solver->set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.03125));
                for (const auto coordinates : {AffineBoundingCoordinates::NATIVE, AffineBoundingCoordinates::PHYSICAL}) {
                    solver->set_affine_bounding_coordinates(coordinates);
                    solver->set_affine_bounder(RecordingBounder(cap));
                    const ValidatedIntegrationRequest request(field, mapping, suggest(h));
                    const auto result = solver->step_native(request, limit);
                    const auto& bounder = dynamic_cast<const RecordingBounder&>(solver->affine_bounder());
                    ARIADNE_TESTING_REQUIRE(bounder.durations.size() >= 2u);
                    ARIADNE_TESTING_EXPECT_EQUAL(bounder.durations.front(), h);
                    ARIADNE_TESTING_EXPECT_EQUAL(bounder.durations[1u], cap);
                    ARIADNE_TESTING_PROVE(result.time_step() <= cap);
                    ARIADNE_TESTING_PROVE(result.time_step() > StepSizeType(0u));
                    for (const auto& observed : bounder.observations) {
                        ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].lower_raw().precision(), precision);
                        ARIADNE_TESTING_EXPECT_EQUAL(observed[0u].upper_raw().precision(), precision);
                        if (coordinates == AffineBoundingCoordinates::PHYSICAL)
                            ARIADNE_TESTING_PROVE(observed[0u].lower_raw() > FloatMP(0.5_x, precision));
                        else
                            ARIADNE_TESTING_PROVE(observed[0u].upper_raw() < FloatMP(0.5_x, precision));
                    }
                    ARIADNE_TESTING_EXPECT_EQUAL(result.native_evolve<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                    for (const auto& x0 : {chart[0u].lower_bound(), chart[0u].upper_bound()}) {
                        const auto x = B(Dyadic(x0), precision);
                        const auto actual = result.evolve_model()(Vector<B>{x})[0u];
                        ARIADNE_TESTING_PROVE(refines(x + B(delta) + B(Dyadic(result.time_step()), precision), actual));
                    }

                    // A fixed request cannot accept a shorter bounder result.
                    solver->set_affine_bounder(RecordingBounder(cap));
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                        solver->step_native(NumericalProducerTestAccess::fixed_request(request), limit));
                    const auto& refused = dynamic_cast<const RecordingBounder&>(solver->affine_bounder());
                    ARIADNE_TESTING_EXPECT_EQUAL(refused.durations.size(), 1u);
                    ARIADNE_TESTING_EXPECT_EQUAL(refused.durations.front(), h);

                    // Internal local proof and caller's physical hard tube
                    // are different constraints, including on continuation.
                    solver->set_affine_bounder(RecordingBounder(h));
                    const Vector<B> wide{B(0u, 4u, precision)};
                    const auto continuation = ValidatedIntegrationRequest(field, result, suggest(cap));
                    const auto bounded = solver->step_native(continuation.with_native_mp_bounding_box(wide), limit);
                    ARIADNE_TESTING_EXPECT_EQUAL(bounded.time_step(), cap);
                    ARIADNE_TESTING_PROVE(refines(cast_singleton(bounded.native_reach<FloatMP>()[0u]), wide[0u]));
                    ARIADNE_TESTING_EXPECT_EQUAL(bounded.initial_time(), result.final_time());
                    const auto end = result.native_evolve<FloatMP>()[0u];
                    const Vector<B> tight{B(end.lower_bound().raw(), end.upper_bound().raw())};
                    ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                        solver->step_native(continuation.with_native_mp_bounding_box(tight), limit));
                }
            }
        }
    }

    //! \brief Preserve the native physical point and its separate certified radii.
    void test_mp_affine_fresh_reconstruction() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}, {-1, 1}};
        const StepSizeType h(0.125_x);
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(exact));
            const FloatMP zero(0u, precision), one(1u, precision), two(2u, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto shift = add(up, one, delta);
            const Vector<FloatMP> centre{shift, two};
            auto matrix = Matrix<FloatMP>::identity(2u, precision);
            matrix[0u][0u] = FloatMP(-2, precision);
            matrix[0u][1u] = shift;
            matrix[1u][1u] = FloatMP(4u, precision);
            auto endpoint = M::identity(chart, exact);
            const FloatMP arithmetic(0.03125_x, precision);
            endpoint.model(0u).set_error(FloatMPError(arithmetic));
            const auto reach = embed(endpoint, ExactIntervalType(0u, h));
            const FloatMP r(0.125_x, precision), e(0.0625_x, precision);
            const TypedNativeParameterFreshEvidence<FloatMP> fresh{
                {{reach}, endpoint}, {{{r, r}}, {e, e}}};
            const auto transform = [&](const M& point) {
                const auto patch = reconstruct_native_affine_patch<FloatMP>(
                    ValidatedVectorMultivariateFunctionPatch(point), centre, matrix, factory);
                return dynamic_cast<const M&>(patch.reference());
            };
            const auto mapped = prepare_native_affine_fresh_maps<FloatMP>(
                fresh, centre, matrix, factory, nullptr);
            ARIADNE_TESTING_REQUIRE(mapped.has_value());
            const auto& [points, correction] = *mapped;
            const auto sum = B(two) + B(shift);
            const auto expected_reach = (sum * B(r)).upper_raw();
            const auto expected_endpoint = (sum * B(e)).upper_raw();
            ARIADNE_TESTING_EXPECT_EQUAL(correction.reach[0u][0u], expected_reach);
            ARIADNE_TESTING_EXPECT_EQUAL(correction.endpoint[0u], expected_endpoint);
            ARIADNE_TESTING_EXPECT_EQUAL(correction.reach[0u][1u], FloatMP(0.5_x, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(correction.endpoint[1u], FloatMP(0.25_x, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(points.reaches[0u].domain(), reach.domain());
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.model(0u).error().raw(), FloatMP(0.0625_x, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.points->endpoint.model(0u).error().raw(), arithmetic);
            const auto assembled = assemble_typed_native_additive_maps(points, correction,
                StepSizeType(0u), 2u, false, ExactBoxType(0u), StepSizeType(0u));
            const auto* native = dynamic_cast<const M*>(assembled.endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->model(0u).error().raw(),
                add(up, FloatMP(0.0625_x, precision), expected_endpoint));
            const auto value = points.endpoint(Vector<B>{B(zero), B(zero)});
            ARIADNE_TESTING_PROVE(refines(B(shift), value[0u]));
            ARIADNE_TESTING_EXPECT_EQUAL(value[1u].lower_raw(), two);
            ARIADNE_TESTING_EXPECT_EQUAL(value[1u].upper_raw(), two);
            // The physical box is the image of the whole local chart, not
            // merely the nominal centre or the narrower carried mapping.
            const auto box = native_affine_physical_box<FloatMP>(chart, centre, matrix, factory);
            ARIADNE_TESTING_EXPECT_EQUAL(box[1u].lower_bound().raw(), FloatMP(-2, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(box[1u].upper_bound().raw(), FloatMP(6u, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(box[0u].lower_bound().raw().precision(), precision);
            ARIADNE_TESTING_PROVE(Dyadic(box[0u].lower_bound().raw()) <= Dyadic(-2));
            const auto upper = (B(shift) + B(two) + B(shift)).upper_raw();
            ARIADNE_TESTING_PROVE(Dyadic(upper) <= Dyadic(box[0u].upper_bound().raw()));
            // Detect loss of the native-only correction contribution even
            // if a rounded DP value would remain an outward enclosure.
            ARIADNE_TESTING_PROVE(correction.endpoint[0u] > FloatMP(0.1875_x, precision));
            // Complete the already certified carried maps, retaining native
            // bounds and all time metadata. The stationary second row of
            // this identity-flow fixture is restored from its original map.
            auto local_maps = assemble_typed_native_additive_maps(*fresh.points, fresh.correction,
                StepSizeType(0u), 2u, false, ExactBoxType(0u), StepSizeType(0u));
            const auto local = materialize_native_step_maps(h, local_maps);
            const auto physical = reconstruct_native_affine_step<FloatMP>(local, centre, matrix, factory);
            ARIADNE_TESTING_EXPECT_EQUAL(physical.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(physical.reach_time_index(), local.reach_time_index());
            ARIADNE_TESTING_EXPECT_EQUAL(physical.evolve_model().domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(physical.native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
            const auto original = ValidatedVectorMultivariateFunctionPatch(transform(M::identity(chart, exact)));
            Vector<Bool> stationary(2u, false);
            stationary[1u] = true;
            const auto restored = preserve_native_stationary_components<FloatMP>(stationary, physical, original);
            const auto* restored_model = dynamic_cast<const M*>(restored.evolve_model().raw_pointer());
            ARIADNE_TESTING_REQUIRE(restored_model != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(restored_model->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(restored_model->model(1u).error().raw(), zero);
            ARIADNE_TESTING_EXPECT_EQUAL(restored.native_evolve<FloatMP>()[1u].lower_bound().raw(), FloatMP(-2, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(restored.native_evolve<FloatMP>()[1u].upper_bound().raw(), FloatMP(6u, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(restored.native_evolve<FloatMP>()[0u].upper_bound().raw(),
                physical.native_evolve<FloatMP>()[0u].upper_bound().raw());
            ARIADNE_TESTING_EXPECT_EQUAL(restored.reach_models()[0u].domain(), physical.reach_models()[0u].domain());

            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const auto wrong = Matrix<FloatMP>::identity(2u, other);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                reconstruct_native_affine_fresh<FloatMP>(fresh, wrong, transform));
        }
    }

    //! \brief Correlated conditioning and physical sections retain native arithmetic.
    void test_mp_affine_conditioning_and_sections() {
        using namespace IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{-1, 1}};
        const StepSizeType h(0.125_x);
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> exact = TrivialSweeper<FloatMP>(precision);
            const FloatMP zero(0u, precision), one(1u, precision);
            const FloatMP delta(precision.bits() == 53u ? 0x1p-48_x : 0x1p-80_x, precision);
            const auto shift = add(up, one, delta);
            const auto id = M::identity(chart, exact);
            const auto clock = id.get(0u) * B(0.125_x, precision) + B(shift);
            const M parameters({-id.get(0u) * B(0.125_x, precision) + B(shift)});
            const auto conditioned = StepOrchestration::prepare_conditioning(
                ValidatedScalarMultivariateFunctionPatch(clock),
                ValidatedVectorMultivariateFunctionPatch(parameters), false);
            const auto* joint = dynamic_cast<const M*>(conditioned.mapping.raw_pointer());
            ARIADNE_TESTING_REQUIRE(joint != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(joint->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(joint->domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(conditioned.domain.dimension(), 2u);
            const auto range = joint->range();
            for (SizeType i = 0u; i != 2u; ++i) {
                ARIADNE_TESTING_PROVE(Dyadic(conditioned.domain[i].lower_bound()) <= Dyadic(range[i].lower_bound().raw()));
                ARIADNE_TESTING_PROVE(Dyadic(range[i].upper_bound().raw()) <= Dyadic(conditioned.domain[i].upper_bound()));
            }
            const auto centre = (*joint)(Vector<B>{B(zero)});
            ARIADNE_TESTING_EXPECT_EQUAL(centre[0u].lower_raw(), shift);
            ARIADNE_TESTING_EXPECT_EQUAL(centre[0u].upper_raw(), shift);
            ARIADNE_TESTING_EXPECT_EQUAL(centre[1u].lower_raw(), shift);
            const auto cancel = joint->get(0u) + joint->get(1u);
            const auto combined = cancel(Vector<B>{B(one)});
            ARIADNE_TESTING_EXPECT_EQUAL(combined.lower_raw(), add(up, shift, shift));
            ARIADNE_TESTING_EXPECT_EQUAL(combined.upper_raw(), add(up, shift, shift));
            const auto other = MultiplePrecision(precision.bits() == 128u ? 256_bits : 128_bits);
            const M wrong = M::identity(chart, TrivialSweeper<FloatMP>(other));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                StepOrchestration::prepare_conditioning(ValidatedScalarMultivariateFunctionPatch(clock),
                    ValidatedVectorMultivariateFunctionPatch(wrong), false));

            // Independent reach branches have distinct covering corrections.
            // Select a noninitial slab and fix its time at an exact dyadic.
            const auto first_chart = product(chart, ExactBoxType{{0, 0.125_x}});
            const auto second_chart = product(chart, ExactBoxType{{0.125_x, 0.25_x}});
            const auto first_id = M::identity(first_chart, exact);
            const auto second_id = M::identity(second_chart, exact);
            const M first({first_id.get(0u) + first_id.get(1u) + B(shift)});
            const M second({second_id.get(0u) + second_id.get(1u) + B(shift)});
            const M endpoint({id.get(0u)});
            const FloatMP first_radius(0.03125_x, precision), second_radius(0.0625_x, precision);
            const FloatMP endpoint_radius(0.015625_x, precision);
            TypedNativeParameterAdditiveMaps<M> points{{first, second}, endpoint};
            TypedNativeParameterErrorEnvelope<FloatMP> correction{{{first_radius}, {second_radius}}, {endpoint_radius}};
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                select_native_affine_section<FloatMP>(points, correction, 1u, 1u, StepSizeType(0u)));
            ARIADNE_TESTING_EXPECT_EQUAL(correction.endpoint[0u], endpoint_radius);
            const StepSizeType section_time = h + Dyadic(delta);
            const auto selected = select_native_affine_section<FloatMP>(points, correction, 1u, 1u, section_time);
            ARIADNE_TESTING_PROVE(selected);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(points.endpoint.domain(), chart);
            ARIADNE_TESTING_EXPECT_EQUAL(correction.endpoint[0u], second_radius);
            ARIADNE_TESTING_EXPECT_EQUAL(correction.reach[0u][0u], first_radius);
            const auto value = points.endpoint(Vector<B>{B(zero)})[0u];
            const auto expected = add(up, shift, FloatMP(section_time, precision));
            ARIADNE_TESTING_EXPECT_EQUAL(value.lower_raw(), expected);
            ARIADNE_TESTING_EXPECT_EQUAL(value.upper_raw(), expected);
            const auto assembled = assemble_typed_native_additive_maps(points, correction,
                StepSizeType(0u), 1u, false, ExactBoxType(0u), StepSizeType(0u));
            const auto* native = dynamic_cast<const M*>(assembled.endpoint.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native->model(0u).error().raw(), second_radius);
        }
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
            std::cerr << "--case requires an exact conditioned continuation test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_conditioned_continuation"
        : "test_conditioned_continuation." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define CONDITIONED_CONTINUATION_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestConditionedContinuation, method);    \
        ++registered;                                                            \
    }
#include "conditioned_continuation_cases.inc"
#undef CONDITIONED_CONTINUATION_CASE
    if (registered == 0u) {
        std::cerr << "Unknown conditioned continuation test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
