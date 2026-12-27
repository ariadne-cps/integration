/***************************************************************************
 *            tests/test_exponential_series_integrator.cpp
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

/** @file tests/test_exponential_series_integrator.cpp
 *  @brief Analytic and failure tests of polynomial convolution and residual certification.
 */

#include "../src/directional_flow.hpp"
#include "../src/exponential_polynomial.hpp"
#include "../src/native_parameter_step.hpp"
#include "../src/numerical_producer.hpp"
#include "function/taylor_function.hpp"
#include "integration/exponential_integration_profile.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;

//! \brief Evaluate a native patch on a point of the original state domain.
X evaluate_scalar(const ValidatedVectorMultivariateFunctionPatch& patch, const X& initial) {
    const auto* concrete = dynamic_cast<const P*>(patch.raw_pointer());
    if (concrete == nullptr) {
        throw std::runtime_error("Expected a native exponential series patch");
    }
    return (*concrete)(Vector<X>(1u, initial))[0u];
}

//! \brief Evaluate a scalar endpoint or time section with a fixed parameter.
X evaluate_parametric(const ValidatedVectorMultivariateFunctionPatch& patch, const X& initial, const X& parameter) {
    const auto* concrete = dynamic_cast<const P*>(patch.raw_pointer());
    if (concrete == nullptr) {
        throw std::runtime_error("Expected a native parametric exponential patch");
    }
    return (*concrete)(Vector<X>({initial, parameter}))[0u];
}

//! \brief Tests for independently computed reference and nonlinear solution maps.
class TestExponentialSeriesIntegrator : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief A left null row is only a numerical candidate, not an invariant proof.
    void test_directional_candidate() {
        const X zero(0u, dp);
        Matrix<X> jacobian(2u, 2u, zero);
        jacobian[0u][0u] = X(-2, dp);
        jacobian[0u][1u] = X(3u, dp);
        jacobian[1u][0u] = X(2u, dp);
        jacobian[1u][1u] = X(-3, dp);
        const auto direction = IntegrationDetail::choose_near_null_direction(jacobian);
        ARIADNE_TESTING_PROVE(direction.has_value());
        if (direction.has_value()) {
            ARIADNE_TESTING_PROVE((*direction)[0u][0u].lower_raw() == FloatDP(1u, dp));
            ARIADNE_TESTING_PROVE((*direction)[0u][1u].lower_raw() == FloatDP(1u, dp));
        }
        jacobian[1u][1u] = X(-2, dp);
        ARIADNE_TESTING_PROVE(!IntegrationDetail::choose_near_null_direction(jacobian).has_value());
    }

    //! \brief Independently certify the error of deliberately coarse valid flow maps.
    //! \details For x'=1,y'=-1 and x'=1,y'=0, the identity
    //! polynomial plus an independent 1/8 error per coordinate is a valid
    //! tube and endpoint certificate on [0,1/8]. The first field preserves
    //! x+y, the second does not, although both have zero Jacobians.
    void test_directional_flow_certificate() {
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const StepSizeType duration(0.125_x);
        const FloatDP radius(0.125_x, dp);
        auto endpoint = P::identity(domain, sweeper);
        for (SizeType i = 0u; i != 2u; ++i) {
            endpoint.model(i).set_error(P::ErrorType(radius));
        }
        const auto reach = embed(endpoint, IntervalDomainType(StepSizeType(0u), duration));
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
        const ValidatedIntegrationStep local(duration, UpperBoxType(reach.range()),
                                             UpperBoxType(endpoint.range()), {}, reaches, ValidatedVectorMultivariateFunctionPatch(endpoint));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const EffectiveVectorMultivariateFunction conservative = {1 + 0 * x, -1 + 0 * x};
        const EffectiveVectorMultivariateFunction drifting = {1 + 0 * x, 0 * x};
        Matrix<X> direction(1u, 2u, X(1u, dp));
        const auto preserved = IntegrationDetail::certify_directional_flow_error(conservative, local, direction);
        ARIADNE_TESTING_PROVE(preserved.has_value());
        if (preserved.has_value()) {
            ARIADNE_TESTING_EXPECT_EQUAL(preserved->tube_radii.size(), std::size_t(1u));
            ARIADNE_TESTING_PROVE(preserved->endpoint_box_radius == FloatDP(0.25_x, dp));
            ARIADNE_TESTING_PROVE(preserved->maximum_derivative == FloatDP(0u, dp));
            ARIADNE_TESTING_PROVE(preserved->endpoint_radius == FloatDP(0u, dp));
            ARIADNE_TESTING_PROVE(preserved->tube_radii[0u] == FloatDP(0u, dp));
        }
        const auto nonconservative = IntegrationDetail::certify_directional_flow_error(drifting, local, direction);
        ARIADNE_TESTING_PROVE(nonconservative.has_value());
        if (nonconservative.has_value()) {
            ARIADNE_TESTING_PROVE(nonconservative->maximum_derivative == FloatDP(1u, dp));
            ARIADNE_TESTING_PROVE(nonconservative->endpoint_radius == radius);
            ARIADNE_TESTING_PROVE(nonconservative->tube_radii[0u] == radius);
        }
        direction[0u][0u] = X(0u, dp);
        direction[0u][1u] = X(0u, dp);
        ARIADNE_TESTING_PROVE(!IntegrationDetail::certify_directional_flow_error(conservative, local, direction).has_value());
    }

    //! \brief Continue two certified coarse translation steps in a fixed chart.
    //! \details Retain original point arguments, full tube and independent
    //! endpoint. A nonconservative constant field must advance the
    //! directional coordinate rather than erroneously pinning it.
    //! \brief A certificate whose tube partition disagrees with the composed step is rejected.
    void test_directional_chart_partition_rejection() {
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const StepSizeType duration(0.125_x);
        const auto local_endpoint = P::identity(domain, sweeper);
        const auto local_reach = embed(local_endpoint, IntervalDomainType(StepSizeType(0u), duration));
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        reaches.append(ValidatedVectorMultivariateFunctionPatch(local_reach));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const Matrix<X> row(1u, 2u, X(1u, dp));
        const IntegrationDetail::DirectionalFlowChart chart(row);
        const P initial = P::constant(domain, Vector<X>(2u, X(0u, dp)), sweeper);
        const EffectiveVectorMultivariateFunction field = {1 + 0 * x, 0 * x};
        const ValidatedIntegrationStep local(duration, UpperBoxType(local_reach.range()),
                                             UpperBoxType(local_endpoint.range()), {}, reaches,
                                             ValidatedVectorMultivariateFunctionPatch(local_endpoint),
                                             StepSizeType(0u), 2u, false, ExactBoxType(0u), StepSizeType(0u));
        const auto cert = IntegrationDetail::certify_directional_flow_error(field, local, row);
        ARIADNE_TESTING_REQUIRE(cert.has_value());
        auto broken = *cert;
        broken.tube_increments.clear();
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      IntegrationDetail::compose_directional_chart_step(
                                          chart, chart.encode(initial), local, broken));
    }

    void test_directional_chart_continuation() {
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const StepSizeType duration(0.125_x);
        const FloatDP radius(0.125_x, dp);
        auto local_endpoint = P::identity(domain, sweeper);
        for (SizeType i = 0u; i != 2u; ++i) {
            local_endpoint.model(i).set_error(P::ErrorType(radius));
        }
        const auto local_reach = embed(local_endpoint, IntervalDomainType(StepSizeType(0u), duration));
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        reaches.append(ValidatedVectorMultivariateFunctionPatch(local_reach));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const Matrix<X> row(1u, 2u, X(1u, dp));
        const IntegrationDetail::DirectionalFlowChart chart(row);
        const Vector<X> probe(2u, X(0u, dp));
        // The inverse of [x+y,y] recovers x by subtracting the second coordinate.
        const auto uncharted = chart.inverse() * Vector<X>{X(0.375_x, dp), X(0.125_x, dp)};
        ARIADNE_TESTING_PROVE(uncharted[0u] == X(0.25_x, dp) && uncharted[1u] == X(0.125_x, dp));
        const P initial = P::constant(domain, probe, sweeper);
        for (const bool conservative: {true, false}) {
            const EffectiveVectorMultivariateFunction field = {1 + 0 * x,
                                                               (conservative ? -1 : 0) + 0 * x};
            auto current = chart.encode(initial);
            for (SizeType step = 0u; step != 2u; ++step) {
                const auto start = step == 0u ? StepSizeType(0u) : duration;
                const ValidatedIntegrationStep local(duration, UpperBoxType(local_reach.range()),
                                                     UpperBoxType(local_endpoint.range()), {}, reaches,
                                                     ValidatedVectorMultivariateFunctionPatch(local_endpoint),
                                                     start, 2u, false, ExactBoxType(0u), start);
                const auto cert = IntegrationDetail::certify_directional_flow_error(field, local, row);
                ARIADNE_TESTING_PROVE(cert.has_value());
                if (!cert.has_value()) {
                    return;
                }
                const auto composed = IntegrationDetail::compose_directional_chart_step(
                    chart, current, local, cert.value(), true);
                ARIADNE_TESTING_PROVE(composed.endpoint_integral_used);
                ARIADNE_TESTING_EXPECT_EQUAL(composed.reaches.size(), std::size_t(1u));
                ARIADNE_TESTING_PROVE(composed.endpoint.domain() == domain);
                const auto q = chart.observable(row, composed.endpoint)(probe)[0u];
                const FloatDP expected = conservative ? FloatDP(0u, dp)
                                                      : (step == 0u ? radius : FloatDP(0.25_x, dp));
                ARIADNE_TESTING_PROVE(q.lower_raw() == expected);
                ARIADNE_TESTING_PROVE(q.upper_raw() == expected);
                const auto physical = chart.physical(composed.endpoint)(probe);
                const FloatDP position = step == 0u ? radius : FloatDP(0.25_x, dp);
                const FloatDP second = conservative ? -position : FloatDP(0u, dp);
                ARIADNE_TESTING_PROVE(physical[0u].lower_raw() <= position);
                ARIADNE_TESTING_PROVE(physical[0u].upper_raw() >= position);
                ARIADNE_TESTING_PROVE(physical[1u].lower_raw() <= second);
                ARIADNE_TESTING_PROVE(physical[1u].upper_raw() >= second);
                // A physical affine guard can be evaluated directly through
                // its transformed row. Boxing each physical component
                // first loses the cancellation in the conservative case.
                const FloatDP threshold(0.0625_x, dp);
                if (conservative) {
                    ARIADNE_TESTING_PROVE(q.upper_raw() < threshold);
                    const X boxed_guard = physical[0u] + physical[1u];
                    ARIADNE_TESTING_PROVE(boxed_guard.upper_raw() >= threshold);
                } else {
                    ARIADNE_TESTING_PROVE(q.lower_raw() > threshold);
                }
                const Vector<X> tube_probe({X(0u, dp), X(0u, dp), X(0.0625_x, dp)});
                const auto tube_q = chart.observable(row, composed.reaches.front())(tube_probe)[0u];
                const FloatDP expected_mid = conservative ? FloatDP(0u, dp)
                                                          : (step == 0u ? FloatDP(0.0625_x, dp) : FloatDP(0.1875_x, dp));
                ARIADNE_TESTING_PROVE(tube_q.lower_raw() <= expected_mid);
                ARIADNE_TESTING_PROVE(tube_q.upper_raw() >= expected_mid);
                if (conservative) {
                    ARIADNE_TESTING_PROVE(tube_q.lower_raw() == FloatDP(0u, dp));
                    ARIADNE_TESTING_PROVE(tube_q.upper_raw() == FloatDP(0u, dp));
                }
                current = composed.endpoint;
            }
        }
    }

    //! \brief Select a direction even for a nonsingular field and retain
    //! a precise projected coordinate when the integral bound is coarse.
    void test_directional_general_field() {
        Matrix<X> jacobian(2u, 2u, X(0u, dp));
        jacobian[0u][0u] = X(2u, dp);
        jacobian[1u][1u] = X(1u, dp);
        ARIADNE_TESTING_PROVE(!IntegrationDetail::choose_near_null_direction(jacobian).has_value());
        const auto row = IntegrationDetail::choose_chart_direction(jacobian);
        ARIADNE_TESTING_PROVE(row.has_value());
        if (!row.has_value()) {
            return;
        }
        const IntegrationDetail::DirectionalFlowChart chart(row.value());
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const StepSizeType duration(0.125_x);
        const auto initial = P::identity(domain, sweeper);
        const auto reach = embed(initial, IntervalDomainType(StepSizeType(0u), duration));
        List<ValidatedVectorMultivariateFunctionPatch> reaches;
        reaches.append(ValidatedVectorMultivariateFunctionPatch(reach));
        const ValidatedIntegrationStep local(duration, UpperBoxType(reach.range()),
                                             UpperBoxType(initial.range()), {}, reaches,
                                             ValidatedVectorMultivariateFunctionPatch(initial), StepSizeType(0u), 2u);
        // Zero field with an intentionally loose but valid signed integral.
        const FloatDP radius(0.125_x, dp);
        const X coarse(-radius, radius);
        const IntegrationDetail::DirectionalFlowCertificate certificate{
            {radius}, radius, radius, radius, {coarse}, coarse};
        const auto prior = chart.encode(initial);
        const auto forced = IntegrationDetail::compose_directional_chart_step(
            chart, prior, local, certificate);
        const auto guarded = IntegrationDetail::compose_directional_chart_step(
            chart, prior, local, certificate, true);
        ARIADNE_TESTING_PROVE(forced.endpoint_integral_used);
        ARIADNE_TESTING_PROVE(!guarded.endpoint_integral_used);
        ARIADNE_TESTING_PROVE(guarded.endpoint.model(chart.pivot()).error().raw() <
                              forced.endpoint.model(chart.pivot()).error().raw());
    }

    //! \brief Malformed chart directions and coordinate updates are rejected.
    //! \brief Pivot swap and elimination overflow in the near-null selector.
    void test_near_null_direction_edge_cases() {
        using IntegrationDetail::choose_near_null_direction;
        // A larger pivot in a lower row is swapped in.
        Matrix<X> swapped(2u, 2u, X(0u, dp));
        swapped[0u][0u] = X(0.25_x, dp);
        swapped[0u][1u] = X(0.5_x, dp);
        swapped[1u][0u] = X(1u, dp);
        swapped[1u][1u] = X(2u, dp);
        ARIADNE_TESTING_PROVE(choose_near_null_direction(swapped).has_value());
        // Elimination overflow is reported as nullopt.
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        Matrix<X> overflow(2u, 2u, X(0u, dp));
        overflow[0u][0u] = X(1u, dp);
        overflow[0u][1u] = X(FloatDP(dbl_max, dp));
        overflow[1u][0u] = X(1u, dp);
        overflow[1u][1u] = X(FloatDP(-dbl_max, dp));
        ARIADNE_TESTING_PROVE(!choose_near_null_direction(overflow).has_value());
    }

    void test_directional_chart_rejection() {
        using IntegrationDetail::choose_chart_direction;
        using IntegrationDetail::directional_chart_update;
        using IntegrationDetail::DirectionalFlowChart;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        // A 1x1 matrix has no two-coordinate direction and n < 2.
        const Matrix<X> tiny(1u, 1u, X(1u, dp));
        ARIADNE_TESTING_PROVE(!choose_chart_direction(tiny).has_value());
        const Matrix<X> rectangular(2u, 1u, X(1u, dp));
        ARIADNE_TESTING_PROVE(!choose_chart_direction(rectangular).has_value());
        // An exactly null column short-circuits to the near-null direction.
        Matrix<X> null_column(2u, 2u, X(0u, dp));
        null_column[0u][0u] = X(1u, dp);
        ARIADNE_TESTING_PROVE(choose_chart_direction(null_column).has_value());
        // Without a near-null direction, a non-singleton entry rejects the fallback.
        Matrix<X> interval_entry(2u, 2u, X(0u, dp));
        interval_entry[0u][0u] = X(2u, dp);
        interval_entry[1u][1u] = X(1u, dp);
        interval_entry[0u][1u] = X(FloatDP(0.5_x, dp), FloatDP(1.5_x, dp));
        ARIADNE_TESTING_PROVE(!choose_chart_direction(interval_entry).has_value());
        // choose_near_null_direction rejects non-square, non-singleton, and degenerate matrices.
        ARIADNE_TESTING_PROVE(!IntegrationDetail::choose_near_null_direction(Matrix<X>(1u, 2u, X(1u, dp))).has_value());
        Matrix<X> bad_weight(2u, 2u, X(1u, dp));
        bad_weight[0u][1u] = X(FloatDP(0.5_x, dp), FloatDP(1.5_x, dp));
        ARIADNE_TESTING_PROVE(!IntegrationDetail::choose_near_null_direction(bad_weight).has_value());
        const Matrix<X> zero_matrix(2u, 2u, X(0u, dp));
        ARIADNE_TESTING_PROVE(IntegrationDetail::choose_near_null_direction(zero_matrix).has_value());
        // A chart direction must be a single row.
        const Matrix<X> two_rows(2u, 2u, X(1u, dp));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, DirectionalFlowChart{two_rows});
        const Matrix<X> empty_row(1u, 0u, X(0u, dp));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, DirectionalFlowChart{empty_row}, "Directional chart requires a nonempty row");
        // Weights must be finite singletons.
        Matrix<X> row(1u, 2u, X(1u, dp));
        row[0u][0u] = X(FloatDP(0.5_x, dp), FloatDP(1.5_x, dp));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, DirectionalFlowChart{row});
        // A positive unit pivot is required.
        const Matrix<X> no_unit(1u, 2u, X(FloatDP(0.5_x, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, DirectionalFlowChart{no_unit});
        // Incompatible update geometry is rejected.
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        const auto physical = P::identity(domain, sweeper);
        const auto other = P::identity(ExactBoxType({
                                           {-2, 2},
                                           {-1, 1}
        }),
                                       sweeper);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      directional_chart_update(physical, other, 0u, X(1u, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      directional_chart_update(physical, physical, 5u, X(1u, dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      directional_chart_update(physical, physical, 0u, X(FloatDP::inf(dp))));
    }

    //! \brief Check rectangular interval matrix action, cancellation and uniform errors.
    void test_reference_matrix_product() {
        using M = ValidatedTaylorModelDP;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        M first(2u, sweeper), second(2u, sweeper);
        first._append(MultiIndex{0, 1}, FloatDP(3u, dp));
        first._append(MultiIndex{1, 0}, FloatDP(2u, dp));
        first._append(MultiIndex{0, 0}, FloatDP(1u, dp));
        first.set_error(M::ErrorType(FloatDP(0.0625_x, dp)));
        second._append(MultiIndex{0, 1}, FloatDP(-2, dp));
        second._append(MultiIndex{1, 0}, FloatDP(2u, dp));
        second._append(MultiIndex{0, 0}, FloatDP(4u, dp));
        second.set_error(M::ErrorType(FloatDP(0.03125_x, dp)));
        P patch(2u, domain, sweeper);
        patch.model(0u) = first;
        patch.model(1u) = second;
        Matrix<X> matrix(3u, 2u, X(0u, dp));
        matrix[0u][0u] = X(1u, dp);
        matrix[0u][1u] = X(-1, dp);
        matrix[1u][0u] = X(FloatDP(-0.5_x, dp), FloatDP(-0.25_x, dp));
        matrix[1u][1u] = X(FloatDP(0.5_x, dp), FloatDP(0.75_x, dp));
        const auto result = IntegrationDetail::coefficient_matrix_product(matrix, patch);
        ARIADNE_TESTING_PROVE(result.domain() == domain);
        ARIADNE_TESTING_EXPECT_EQUAL(result.result_size(), 3u);
        const auto& exact = result.model(0u);
        ARIADNE_TESTING_EXPECT_EQUAL((exact[{0, 1}]), FloatDP(5u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((exact[{1, 0}]), FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((exact[{0, 0}]), FloatDP(-3, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(exact.error().raw(), FloatDP(0.09375_x, dp));
        // Independent exact corner calculation for the interval row.
        // The coefficient discrepancy plus propagated remainder is convex
        // in each matrix entry, so the four corners bound the whole row.
        const auto& interval = result.model(1u);
        for (const auto& aa: {Dyadic(-1, 1u), Dyadic(-1, 2u)}) {
            for (const auto& bb: {Dyadic(1, 1u), Dyadic(3, 2u)}) {
                Dyadic discrepancy(0u);
                discrepancy += abs(Dyadic(interval[{0, 1}]) - (Dyadic(3u) * aa - Dyadic(2u) * bb));
                discrepancy += abs(Dyadic(interval[{1, 0}]) - (Dyadic(2u) * aa + Dyadic(2u) * bb));
                discrepancy += abs(Dyadic(interval[{0, 0}]) - (aa + Dyadic(4u) * bb));
                discrepancy += abs(aa) * Dyadic(1, 4u) + abs(bb) * Dyadic(1, 5u);
                ARIADNE_TESTING_PROVE(Dyadic(interval.error().raw()) >= discrepancy);
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(result.model(2u).number_of_terms(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.model(2u).error().raw(), FloatDP(0u, dp));
        const auto handle = exact.sweeper();
        ARIADNE_TESTING_PROVE(dynamic_cast<const TrivialSweeper<FloatDP>*>(handle.raw_const_pointer()) != nullptr);
        ARIADNE_TESTING_EXPECT_EQUAL(patch.model(0u).error().raw(), first.error().raw());
    }

    //! \brief Bound a nonrepresentable exact matrix dot product.
    void test_reference_matrix_roundoff() {
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ExactBoxType domain{
            {-1, 1}
        };
        const Dyadic tiny(1, 53u);
        const auto patch = P::constant(domain,
                                       Vector<X>({X(1u, dp), X(tiny, dp)}), sweeper);
        const Matrix<X> matrix(1u, 2u, X(1u, dp));
        const auto result = IntegrationDetail::coefficient_matrix_product(matrix, patch);
        const auto& model = result.model(0u);
        const Dyadic discrepancy = abs(Dyadic(model[{0}]) - (Dyadic(1u) + tiny));
        ARIADNE_TESTING_PROVE(discrepancy > Dyadic(0u));
        ARIADNE_TESTING_PROVE(Dyadic(model.error().raw()) >= discrepancy);
        ARIADNE_TESTING_PROVE(model.error().raw() < FloatDP(Dyadic(1, 45u), dp));
    }

    //! \brief Aggregate before graded truncation and account for every omitted term.
    void test_coefficient_matrix_graded_sweep() {
        using M = ValidatedTaylorModelDP;
        const Sweeper<FloatDP> trivial = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> graded = GradedSweeper<FloatDP>(dp, 1u);
        const ExactBoxType domain{
            {-1, 1}
        };
        M first(1u, trivial), second(1u, trivial);
        first._append(MultiIndex{3}, FloatDP(3u, dp));
        first._append(MultiIndex{2}, FloatDP(2u, dp));
        first._append(MultiIndex{1}, FloatDP(1u, dp));
        first._append(MultiIndex{0}, FloatDP(1u, dp));
        first.set_error(M::ErrorType(FloatDP(0.0625_x, dp)));
        second._append(MultiIndex{3}, FloatDP(-3, dp));
        second._append(MultiIndex{2}, FloatDP(4u, dp));
        second._append(MultiIndex{1}, FloatDP(2u, dp));
        second._append(MultiIndex{0}, FloatDP(-1, dp));
        second.set_error(M::ErrorType(FloatDP(0.03125_x, dp)));
        P patch(2u, domain, trivial);
        patch.model(0u) = first;
        patch.model(1u) = second;
        // The defect preparation selects a new policy without sweeping
        // the input; the matrix product must perform the validated sweep.
        patch.set_properties(graded);
        // Verify the actual scalar policies independently of the vector's
        // cached zero element. The latter is not updated by set_properties
        // in the pinned Function revision.
        for (SizeType i = 0u; i != patch.result_size(); ++i) {
            const auto handle = patch.model(i).sweeper();
            const auto* policy = dynamic_cast<const GradedSweeper<FloatDP>*>(handle.raw_const_pointer());
            ARIADNE_TESTING_PROVE(policy != nullptr);
            if (policy != nullptr) {
                ARIADNE_TESTING_EXPECT_EQUAL(policy->degree(), 1u);
            }
        }
        ARIADNE_TESTING_EXPECT_EQUAL(patch.model(0u).degree(), 3u);
        Matrix<X> matrix(2u, 2u, X(1u, dp));
        matrix[1u][1u] = X(-1, dp);
        const auto result = IntegrationDetail::coefficient_matrix_product(matrix, patch);
        ARIADNE_TESTING_PROVE(result.domain() == domain);
        // Sum: 6*x^2 + 3*x, cubic terms cancel before truncation.
        const auto& sum = result.model(0u);
        ARIADNE_TESTING_EXPECT_EQUAL(sum.degree(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(sum.number_of_terms(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL((sum[{3}]), FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((sum[{2}]), FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((sum[{1}]), FloatDP(3u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((sum[{0}]), FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(sum.error().raw(), FloatDP(6.09375_x, dp));
        // Difference: 6*x^3 - 2*x^2 - x + 2, both high terms
        // must be charged, in addition to the propagated input errors.
        const auto& difference = result.model(1u);
        ARIADNE_TESTING_EXPECT_EQUAL(difference.degree(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(difference.number_of_terms(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL((difference[{1}]), FloatDP(-1, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((difference[{0}]), FloatDP(2u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(difference.error().raw(), FloatDP(8.09375_x, dp));
        const auto handle = sum.sweeper();
        const auto* policy = dynamic_cast<const GradedSweeper<FloatDP>*>(handle.raw_const_pointer());
        ARIADNE_TESTING_PROVE(policy != nullptr);
        if (policy != nullptr) {
            ARIADNE_TESTING_EXPECT_EQUAL(policy->degree(), 1u);
        }
        const auto result_handle = result.properties();
        const auto* result_policy = dynamic_cast<const GradedSweeper<FloatDP>*>(result_handle.raw_const_pointer());
        ARIADNE_TESTING_PROVE(result_policy != nullptr);
        if (result_policy != nullptr) {
            ARIADNE_TESTING_EXPECT_EQUAL(result_policy->degree(), 1u);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(patch.model(0u).degree(), 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(patch.model(0u).error().raw(), first.error().raw());
    }

    //! \brief Charge an excluded mixed monomial using its whole interval coefficient.
    void test_coefficient_matrix_graded_interval_tail() {
        using M = ValidatedTaylorModelDP;
        const Sweeper<FloatDP> trivial = TrivialSweeper<FloatDP>(dp);
        const Sweeper<FloatDP> graded = GradedSweeper<FloatDP>(dp, 1u);
        const ExactBoxType domain{
            {-1, 1},
            {-1, 1}
        };
        M model(2u, trivial);
        model._append(MultiIndex{1, 1}, FloatDP(2u, dp));
        model._append(MultiIndex{1, 0}, FloatDP(1u, dp));
        model.set_error(M::ErrorType(FloatDP(0.0625_x, dp)));
        P patch(1u, domain, trivial);
        patch.model(0u) = model;
        patch.set_properties(graded);
        const auto handle = patch.model(0u).sweeper();
        const auto* policy = dynamic_cast<const GradedSweeper<FloatDP>*>(handle.raw_const_pointer());
        ARIADNE_TESTING_PROVE(policy != nullptr);
        if (policy != nullptr) {
            ARIADNE_TESTING_EXPECT_EQUAL(policy->degree(), 1u);
        }
        const Matrix<X> matrix(1u, 1u, X(FloatDP(-0.5_x, dp), FloatDP(0.25_x, dp)));
        const auto result = IntegrationDetail::coefficient_matrix_product(matrix, patch);
        const auto& component = result.model(0u);
        ARIADNE_TESTING_EXPECT_EQUAL(component.degree(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(component.number_of_terms(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL((component[{1, 1}]), FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((component[{1, 0}]), FloatDP(-0.5_x, dp));
        // Retained coefficient discrepancy 3/4, omitted interval
        // [-1,1/2] contributes 1, input remainder contributes 1/32.
        ARIADNE_TESTING_EXPECT_EQUAL(component.error().raw(), FloatDP(1.78125_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(patch.model(0u).degree(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(patch.model(0u).error().raw(), FloatDP(0.0625_x, dp));
    }

    //! \brief Apply one block matrix to scalar models from distinct vector patches.
    void test_coefficient_matrix_block_action() {
        const ExactBoxType domain{
            {-1, 1}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto identity = P::identity(domain, sweeper);
        auto state = X(2u, dp) * identity;
        state.model(0u).set_error(P::ErrorType(FloatDP(0.125_x, dp)));
        auto forcing = P::constant(domain, Vector<X>(1u, X(4u, dp)), sweeper);
        forcing.model(0u).set_error(P::ErrorType(FloatDP(0.0625_x, dp)));
        Matrix<X> weights(1u, 2u, X(0u, dp));
        weights[0u][0u] = X(-0.5_x, dp);
        weights[0u][1u] = X(0.25_x, dp);
        const auto result = IntegrationDetail::coefficient_matrix_product(weights, domain, 2u,
                                                                          [&](SizeType j) -> const ValidatedTaylorModelDP& {
                                                                              return j == 0u ? state.model(0u) : forcing.model(0u);
                                                                          });
        const auto& model = result.model(0u);
        ARIADNE_TESTING_EXPECT_EQUAL((model[{1}]), FloatDP(-1, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((model[{0}]), FloatDP(1u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(model.error().raw(), FloatDP(0.078125_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(state.model(0u).error().raw(), FloatDP(0.125_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(forcing.model(0u).error().raw(), FloatDP(0.0625_x, dp));
    }

    //! \brief Malformed coefficient-matrix products are rejected.
    void test_coefficient_matrix_rejection() {
        using M = ValidatedTaylorModelDP;
        const ExactBoxType domain{
            {-1, 1}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto patch = P::identity(domain, sweeper);
        // Incompatible matrix dimensions.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      IntegrationDetail::coefficient_matrix_product(
                                          Matrix<X>(1u, 2u, X(1u, dp)), patch));
        const P no_components(0u, domain, sweeper);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, IntegrationDetail::coefficient_matrix_product(Matrix<X>(1u, 0u, X(0u, dp)), no_components),
            "Incompatible exponential reference matrix product");
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, IntegrationDetail::coefficient_matrix_product(Matrix<X>(0u, 1u, X(0u, dp)), patch),
            "Incompatible exponential reference matrix product");
        // Unsupported sweep policy on the reference component.
        const Sweeper<FloatDP> thresholded = ThresholdSweeper<FloatDP>(dp, FloatDP(0.5_x, dp));
        const auto odd = P::identity(domain, thresholded);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      IntegrationDetail::coefficient_matrix_product(
                                          Matrix<X>(1u, 1u, X(1u, dp)), odd));
        // Non-finite matrix entry.
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                                      IntegrationDetail::coefficient_matrix_product(
                                          Matrix<X>(1u, 1u, X(FloatDP::inf(dp))), patch));
        const Matrix<X> unbounded_above(1u, 1u, X(FloatDP(0u, dp), FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::overflow_error, IntegrationDetail::coefficient_matrix_product(unbounded_above, patch), "reference matrix entry");
        const Matrix<X> reversed(1u, 1u, X(FloatDP(1u, dp), FloatDP(0u, dp)));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::overflow_error, IntegrationDetail::coefficient_matrix_product(reversed, patch), "reference matrix entry");
        // Non-finite input remainder.
        auto bad_error = P::identity(domain, sweeper);
        bad_error.model(0u).set_error(M::ErrorType(FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                                      IntegrationDetail::coefficient_matrix_product(
                                          Matrix<X>(1u, 1u, X(1u, dp)), bad_error));
        // Non-finite input coefficient.
        auto bad_term = P::identity(domain, sweeper);
        bad_term.model(0u)._append(MultiIndex{0}, FloatDP::inf(dp));
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                                      IntegrationDetail::coefficient_matrix_product(
                                          Matrix<X>(1u, 1u, X(1u, dp)), bad_term));
        // Inconsistent component sweep policies and argument dimensions.
        const Sweeper<FloatDP> graded = GradedSweeper<FloatDP>(dp, 1u);
        const Matrix<X> weights(1u, 2u, X(1u, dp));
        P mixed({patch[0u], patch[0u]});
        mixed.model(1u).set_sweeper(graded);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, IntegrationDetail::coefficient_matrix_product(weights, mixed), "Inconsistent exponential coefficient matrix sweep policies");
        mixed.model(0u).set_sweeper(graded);
        mixed.model(1u).set_sweeper(sweeper);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, IntegrationDetail::coefficient_matrix_product(weights, mixed), "Inconsistent exponential coefficient matrix sweep policies");
        mixed.model(1u).set_sweeper(GradedSweeper<FloatDP>(dp, 2u));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, IntegrationDetail::coefficient_matrix_product(weights, mixed), "Inconsistent exponential coefficient matrix sweep policies");
        const ExactBoxType domain2{
            {-1, 1},
            {-1, 1}
        };
        const auto wide = P::identity(domain2, sweeper);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      IntegrationDetail::coefficient_matrix_product(
                                          weights, domain, 2u,
                                          [&](SizeType j) -> const M& {
                                              return j == 0u ? patch.model(0u) : wide.model(0u);
                                          }));
        // The patch overload must also detect a replacement model with a
        // different arity from the enclosing patch domain.
        auto wrong_arity = patch;
        wrong_arity.model(0u) = wide.model(0u);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::invalid_argument, IntegrationDetail::coefficient_matrix_product(Matrix<X>(1u, 1u, X(1u, dp)), wrong_arity),
            "Incompatible exponential coefficient matrix argument dimension");
    }

    //! \brief Distinguish failures of rounded centres, directed bounds and accumulated remainders.
    void test_coefficient_matrix_overflow() {
        using IntegrationDetail::coefficient_matrix_product;
        const ExactBoxType domain{
            {-1, 1}
        };
        const Sweeper<FloatDP> exact = TrivialSweeper<FloatDP>(dp);
        const FloatDP zero(0u, dp), largest = FloatDP::max(dp);
        const auto twice = P::constant(domain, Vector<X>{X(2u, dp)}, exact);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::overflow_error, coefficient_matrix_product(Matrix<X>(1u, 1u, X(largest)), twice),
            "matrix coefficient");

        // The lower endpoint gives a finite centre and the upper endpoint overflows.
        const Matrix<X> positive(1u, 1u, X(zero, largest));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::overflow_error, coefficient_matrix_product(positive, twice), "matrix coefficient bound");

        // Nearest rounds -max - 2^969 to -max, but the directed magnitude is infinite.
        Matrix<X> negative(1u, 2u, X(-largest));
        negative[0u][1u] = X(-0x1p969_x, dp);
        const auto units = P::constant(domain, Vector<X>{X(1u, dp), X(1u, dp)}, exact);
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::overflow_error, coefficient_matrix_product(negative, units), "matrix coefficient bound");

        auto uncertain = P::identity(domain, exact);
        uncertain.model(0u).set_error(P::ErrorType(largest));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::overflow_error, coefficient_matrix_product(Matrix<X>(1u, 1u, X(2u, dp)), uncertain),
            "matrix remainder");
    }

    //! \brief Direct normalized basis transform with exact cancellation and input errors.
    void test_normalized_temporal_polynomial() {
        using M = ValidatedTaylorModelDP;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        // Degree bounds and coefficient arity are validated.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      IntegrationDetail::assemble_normalized_temporal_polynomial({}));
        M wide(2u, sweeper);
        wide._append(MultiIndex{0u, 0u}, FloatDP(1u, dp));
        M c0(1u, sweeper);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      IntegrationDetail::assemble_normalized_temporal_polynomial({&c0, &wide}));
        const std::vector<const M*> too_many(66u, &c0);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      IntegrationDetail::assemble_normalized_temporal_polynomial(too_many));
        c0._append(MultiIndex{1}, FloatDP(-1, dp));
        c0._append(MultiIndex{0}, FloatDP(1u, dp));
        c0.set_error(M::ErrorType(FloatDP(0.0625_x, dp)));
        M c1(1u, sweeper);
        c1._append(MultiIndex{1}, FloatDP(2u, dp));
        c1._append(MultiIndex{0}, FloatDP(2u, dp));
        c1.set_error(M::ErrorType(FloatDP(0.125_x, dp)));
        M c2(1u, sweeper);
        c2._append(MultiIndex{0}, FloatDP(8u, dp));
        const auto result = IntegrationDetail::assemble_normalized_temporal_polynomial({&c0, &c1, &c2});
        // 1-x+(2*x+2)*u+8*u^2 = x*v+2*v^2+5*v+4.
        ARIADNE_TESTING_EXPECT_EQUAL((result[{0, 2}]), FloatDP(2u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((result[{1, 1}]), FloatDP(1u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((result[{0, 1}]), FloatDP(5u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((result[{1, 0}]), FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((result[{0, 0}]), FloatDP(4u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(result.error().raw(), FloatDP(0.1875_x, dp));
        ARIADNE_TESTING_EXPECT_EQUAL(c1.error().raw(), FloatDP(0.125_x, dp));
        const auto handle = result.sweeper();
        ARIADNE_TESTING_PROVE(dynamic_cast<const TrivialSweeper<FloatDP>*>(handle.raw_const_pointer()) != nullptr);
    }

    //! \brief Charge the actual rounding error of overlapping temporal coefficients.
    void test_normalized_temporal_roundoff() {
        using M = ValidatedTaylorModelDP;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        M c0(1u, sweeper), c1(1u, sweeper), c2(1u, sweeper), c3(1u, sweeper);
        c0._append(MultiIndex{0}, FloatDP(2u, dp));
        c1._append(MultiIndex{0}, FloatDP(-4, dp));
        c2._append(MultiIndex{0}, FloatDP(4u, dp));
        c3._append(MultiIndex{0}, FloatDP(Dyadic(1, 52u), dp));
        const auto result = IntegrationDetail::assemble_normalized_temporal_polynomial({&c0, &c1, &c2, &c3});
        // 2-4*u+4*u^2+2^-52*u^3 = 1+v^2+2^-55*(1+v)^3.
        const Dyadic tiny(1, 55u);
        const auto triple = tiny + tiny + tiny;
        Dyadic difference(0u);
        difference += abs(Dyadic(result[{0, 3}]) - tiny);
        difference += abs(Dyadic(result[{0, 2}]) - (Dyadic(1u) + triple));
        difference += abs(Dyadic(result[{0, 1}]) - triple);
        difference += abs(Dyadic(result[{0, 0}]) - (Dyadic(1u) + tiny));
        ARIADNE_TESTING_PROVE(Dyadic(result.error().raw()) >= difference);
        ARIADNE_TESTING_PROVE(result.error().raw() > FloatDP(0u, dp));
        ARIADNE_TESTING_PROVE(result.error().raw() < FloatDP(Dyadic(1, 45u), dp));
    }

    //! \brief Non-finite temporal coefficients and remainders are rejected.
    void test_normalized_temporal_nonfinite_rejection() {
        using M = ValidatedTaylorModelDP;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        // An infinite coefficient overflows the rounded centre.
        M infinite(1u, sweeper);
        infinite._append(MultiIndex{0}, FloatDP::inf(dp));
        M zero(1u, sweeper);
        zero._append(MultiIndex{0}, FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                                      IntegrationDetail::assemble_normalized_temporal_polynomial({&infinite, &zero}));
        // An infinite input remainder overflows the final remainder.
        M huge_error(1u, sweeper);
        huge_error._append(MultiIndex{0}, FloatDP(1u, dp));
        huge_error.set_error(M::ErrorType(FloatDP::inf(dp)));
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                                      IntegrationDetail::assemble_normalized_temporal_polynomial({&huge_error}));
        // The constant coefficient is max + 2^969. It rounds to max at
        // nearest and to infinity upward, overflowing only the roundoff bound.
        M c0(1u, sweeper), c1(1u, sweeper);
        c0._append(MultiIndex{0}, FloatDP::max(dp));
        c1._append(MultiIndex{0}, FloatDP(0x1p970_x, dp));
        ARIADNE_TESTING_EXPECT_THROWS_MESSAGE(
            std::overflow_error, IntegrationDetail::assemble_normalized_temporal_polynomial({&c0, &c1}),
            "Nonfinite exponential temporal rounding-error bound");
    }

    //! \brief Check the entire degree-64 transform against exact dyadic Pascal weights.
    void test_normalized_temporal_high_degree() {
        using M = ValidatedTaylorModelDP;
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        std::vector<M> models(65u, M(1u, sweeper));
        models.back()._append(MultiIndex{0}, FloatDP(1u, dp));
        std::vector<const M*> coefficients;
        for (const auto& model: models) {
            coefficients.push_back(&model);
        }
        const auto result = IntegrationDetail::assemble_normalized_temporal_polynomial(coefficients);
        std::vector<Dyadic> expected(65u, Dyadic(0u));
        expected[0u] = Dyadic(1u);
        for (SizeType k = 1u; k <= 64u; ++k) {
            for (SizeType j = k; j != 0u; --j) {
                expected[j] = hlf(expected[j] + expected[j - 1u]);
            }
            expected[0u] = hlf(expected[0u]);
        }
        Dyadic difference(0u);
        MultiIndex index{0, 0};
        for (SizeType j = 0u; j <= 64u; ++j) {
            index[1u] = static_cast<DegreeType>(j);
            difference += abs(Dyadic(result[index]) - expected[j]);
        }
        ARIADNE_TESTING_PROVE(difference > Dyadic(0u));
        ARIADNE_TESTING_PROVE(Dyadic(result.error().raw()) >= difference);
        ARIADNE_TESTING_PROVE(result.error().raw() < FloatDP(Dyadic(1, 45u), dp));
    }

    //! \brief Count the new reference stages on a single exact polynomial slab.
    void test_reference_profile() {
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto identity = P::identity(domain, sweeper);
        const Matrix<X> linear(1u, 1u, X(0u, dp));
        const std::vector<P> forcing{identity, X(2u, dp) * identity};
        const StepSizeType duration(0.5_x);
        ExponentialIntegrationProfile collection;
        const auto step = [&]() {
            const ScopedExponentialIntegrationProfile scope(&collection);
            return exponential_polynomial_step(linear, forcing, duration,
                                               StepMaximumError(1e-8), TemporalOrder(4u), 16u);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(step.reach_models().size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(collection.measurement(ExponentialProfileStage::ReferenceSection).calls, 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(collection.measurement(ExponentialProfileStage::ReferenceRecurrence).calls, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(collection.measurement(ExponentialProfileStage::ReferenceRecurrenceWeights).calls, 5u);
        ARIADNE_TESTING_EXPECT_EQUAL(collection.measurement(ExponentialProfileStage::ReferenceRecurrenceProduct).calls, 5u);
        ARIADNE_TESTING_EXPECT_EQUAL(collection.measurement(ExponentialProfileStage::ReferenceTemporalAssembly).calls, 1u);
        // y=x0*(1+t+t^2/h)=1/4 at x0=1/8, t=h=1/2.
        const auto value = evaluate_scalar(step.evolve_model(), X(0.125_x, dp));
        ARIADNE_TESTING_PROVE(value.lower_raw() <= FloatDP(0.25_x, dp));
        ARIADNE_TESTING_PROVE(value.upper_raw() >= FloatDP(0.25_x, dp));
    }

    //! \brief Divided-power forcing with a singular L and exact dyadic references.
    void test_polynomial_forcing() {
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto identity = P::identity(domain, sweeper);
        const Matrix<X> linear(1u, 1u, X(0u, dp));
        const auto constant = P::constant(domain, Vector<X>(1u, X(6u, dp)), sweeper);
        const std::vector<P> forcing{identity, X(2u, dp) * identity, constant};
        const StepSizeType duration(0.5_x);
        const StepSizeType start(0.25_x);
        const auto step = exponential_polynomial_step(linear, forcing, duration,
                                                      StepMaximumError(1e-8), TemporalOrder(4u), 16u, start);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), duration);
        ARIADNE_TESTING_EXPECT_EQUAL(step.final_time(), StepSizeType(0.75_x));
        ARIADNE_TESTING_PROVE(step.evolve_model().domain() == domain);
        // y=x0+x0*t+x0*t^2/h+t^3/h^2 at x0=1/8.
        const X initial(0.125_x, dp);
        const auto end = evaluate_scalar(step.evolve_model(), initial);
        ARIADNE_TESTING_PROVE(end.lower_raw() <= FloatDP(0.75_x, dp));
        ARIADNE_TESTING_PROVE(end.upper_raw() >= FloatDP(0.75_x, dp));
        for (const auto& section: step.reach_sections(StepSizeType(0.5_x))) {
            const auto actual = evaluate_scalar(section, initial);
            ARIADNE_TESTING_PROVE(actual.lower_raw() <= FloatDP(0.234375_x, dp));
            ARIADNE_TESTING_PROVE(actual.upper_raw() >= FloatDP(0.234375_x, dp));
        }
        ARIADNE_TESTING_EXPECT_EXCEPTION(exponential_polynomial_step(linear, forcing, duration,
                                                                     StepMaximumError(1e-8), TemporalOrder(1u)));
        auto inexact = identity;
        inexact.model(0u).set_error(P::ErrorType(FloatDP(0.125_x, dp)));
        ARIADNE_TESTING_EXPECT_EXCEPTION(exponential_polynomial_step(linear, std::vector<P>{inexact}, duration));
    }

    //! \brief A nonzero phi_2 contribution and a stiff transient across time slabs.
    void test_stiff_forcing() {
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto identity = P::identity(domain, sweeper);
        const X stiffness(128u, dp);
        const Matrix<X> linear(1u, 1u, -stiffness);
        const std::vector<P> forcing{X(0u, dp) * identity, identity};
        const StepSizeType duration(1u);
        const auto step = exponential_polynomial_step(linear, forcing, duration,
                                                      StepMaximumError(1e-7), TemporalOrder(8u));
        ARIADNE_TESTING_PROVE(step.reach_models().size() > 1u);
        const X initial(0.125_x, dp);
        const X one(1u, dp);
        for (const StepSizeType& time: {StepSizeType(0u), StepSizeType(0.0078125_x),
                                        StepSizeType(0.5_x), duration}) {
            const X elapsed(time, dp);
            const X decay = exp(-stiffness * elapsed);
            const X reference = initial * (decay + elapsed / stiffness - (one - decay) / sqr(stiffness));
            for (const auto& section: step.reach_sections(time)) {
                const auto actual = evaluate_scalar(section, initial);
                ARIADNE_TESTING_PROVE(actual.lower_raw() <= reference.upper_raw());
                ARIADNE_TESTING_PROVE(actual.upper_raw() >= reference.lower_raw());
            }
            if (time == duration) {
                const auto actual = evaluate_scalar(step.evolve_model(), initial);
                ARIADNE_TESTING_PROVE(actual.lower_raw() <= reference.upper_raw());
                ARIADNE_TESTING_PROVE(actual.upper_raw() >= reference.lower_raw());
            }
        }
    }

    //! \brief Split a DP duration whose exact three-quarter point needs 55 bits.
    void test_nonrepresentable_slab_midpoints() {
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto identity = P::identity(domain, sweeper);
        const X stiffness(128u, dp);
        const Matrix<X> linear(1u, 1u, -stiffness);
        const std::vector<P> forcing{X(0u, dp) * identity, identity};
        const StepSizeType duration = StepSizeType(1u) - StepSizeType(1, 53u);
        const StepSizeType three_quarters = hlf(duration + hlf(duration));
        ARIADNE_TESTING_PROVE(Dyadic(FloatDP(duration, dp)) == duration);
        ARIADNE_TESTING_PROVE(Dyadic(FloatDP(three_quarters, FloatDP::ROUND_DOWNWARD, dp)) < three_quarters);
        // Keep absolute time exact even when it is not DP-representable.
        const StepSizeType start = StepSizeType(1u) + StepSizeType(1, 54u);
        const auto step = exponential_polynomial_step(linear, forcing, duration,
                                                      StepMaximumError(1e-7), TemporalOrder(8u), 4096u, start);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), duration);
        ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(step.final_time(), start + duration);
        ARIADNE_TESTING_PROVE(step.reach_models().size() > 2u);
        StepSizeType previous_end(0u);
        for (const auto& patch: step.reach_models()) {
            const auto time_domain = patch.domain()[1u];
            const StepSizeType left(time_domain.lower_bound());
            const StepSizeType right(time_domain.upper_bound());
            ARIADNE_TESTING_EXPECT_EQUAL(left, previous_end);
            ARIADNE_TESTING_PROVE(right > left);
            previous_end = right;
        }
        ARIADNE_TESTING_EXPECT_EQUAL(previous_end, duration);
        const X initial(0.125_x, dp);
        for (const StepSizeType& time: {StepSizeType(0u), StepSizeType(0.5_x), duration}) {
            const X elapsed(time, dp);
            const X decay = exp(-stiffness * elapsed);
            const X reference = initial * (decay +
                                           (elapsed / stiffness - (X(1u, dp) - decay) / sqr(stiffness)) / X(duration, dp));
            for (const auto& section: step.reach_sections(start + time)) {
                const auto actual = evaluate_scalar(section, initial);
                ARIADNE_TESTING_PROVE(actual.lower_raw() <= reference.upper_raw());
                ARIADNE_TESTING_PROVE(actual.upper_raw() >= reference.lower_raw());
            }
            if (time == duration) {
                const auto actual = evaluate_scalar(step.evolve_model(), initial);
                ARIADNE_TESTING_PROVE(actual.lower_raw() <= reference.upper_raw());
                ARIADNE_TESTING_PROVE(actual.upper_raw() >= reference.lower_raw());
            }
        }
    }

    //! \brief A nonlinear stiff unit step certified independently of any bounder.
    void test_nonlinear_stiff() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {-128 * x + sqr(x)};
        const ExactBoxType domain{
            {-0.015625_x, 0.015625_x}
        };
        const StepSizeType duration(1u);
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-4));
        const auto step = solver.step(field, domain, duration);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), duration);
        ARIADNE_TESTING_PROVE(step.evolve_model().domain() == domain);
        ARIADNE_TESTING_PROVE(step.reach_models().size() > 1u);
        const X stiffness(128u, dp);
        const X one(1u, dp);
        for (const X& initial: {X(-0.015625_x, dp), X(0u, dp), X(0.015625_x, dp)}) {
            for (const StepSizeType& time: {StepSizeType(0u), StepSizeType(0.0078125_x),
                                            StepSizeType(0.5_x), duration}) {
                const X decay = exp(-stiffness * X(time, dp));
                const X reference = stiffness * initial * decay / (stiffness - initial * (one - decay));
                for (const auto& section: step.reach_sections(time)) {
                    const auto actual = evaluate_scalar(section, initial);
                    ARIADNE_TESTING_PROVE(actual.lower_raw() <= reference.lower_raw());
                    ARIADNE_TESTING_PROVE(actual.upper_raw() >= reference.upper_raw());
                }
                if (time == duration) {
                    const auto actual = evaluate_scalar(step.evolve_model(), initial);
                    ARIADNE_TESTING_PROVE(actual.lower_raw() <= reference.lower_raw());
                    ARIADNE_TESTING_PROVE(actual.upper_raw() >= reference.upper_raw());
                }
            }
        }
        ARIADNE_TESTING_PROVE(EulerBounder().compute(field, domain, suggest(duration)).first < duration);
    }

    //! \brief The dissipative component is not limited by an unrelated neutral one.
    //! \details The nonlinear stiff coordinate is the scalar logistic test,
    //! augmented with a stationary independent coordinate. The vector
    //! comparison certificate uses the negative diagonal of the full
    //! Jacobian rather than the maximum logarithmic norm (zero).
    void test_vector_comparison_nonlinear() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field = {-128 * x + sqr(x), 0 * y};
        const ExactBoxType domain{
            {-0.015625_x, 0.015625_x},
            {   -0.125_x,    0.125_x}
        };
        const StepSizeType duration(1u);
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-4));
        ExponentialIntegrationProfile profile;
        const ScopedExponentialIntegrationProfile scope(&profile);
        const auto step = solver.step(field, domain, duration);
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), duration);
        ARIADNE_TESTING_PROVE(profile.measurement(ExponentialProfileStage::ComparisonSlabCertified).calls > 0u);
        const X stiffness(128u, dp);
        const X one(1u, dp);
        const X neutral(0.125_x, dp);
        for (const X& initial: {X(-0.015625_x, dp), X(0u, dp), X(0.015625_x, dp)}) {
            for (const StepSizeType& time: {StepSizeType(0u), StepSizeType(0.5_x), duration}) {
                const X decay = exp(-stiffness * X(time, dp));
                const X exact = stiffness * initial * decay / (stiffness - initial * (one - decay));
                const auto check = [&](const auto& patch) {
                    const auto* native = dynamic_cast<const P*>(patch.raw_pointer());
                    if (native == nullptr) {
                        throw std::logic_error("Expected native vector correction patch");
                    }
                    const auto actual = (*native)(Vector<X>({initial, neutral}));
                    ARIADNE_TESTING_PROVE(actual[0u].lower_raw() <= exact.lower_raw());
                    ARIADNE_TESTING_PROVE(actual[0u].upper_raw() >= exact.upper_raw());
                    ARIADNE_TESTING_PROVE(actual[1u].lower_raw() <= neutral.lower_raw());
                    ARIADNE_TESTING_PROVE(actual[1u].upper_raw() >= neutral.upper_raw());
                    ARIADNE_TESTING_PROVE(native->model(1u).error().raw() < FloatDP(0.00000095367431640625_x, dp));
                };
                for (const auto& section: step.reach_sections(time)) {
                    check(section);
                }
                if (time == duration) {
                    check(step.evolve_model());
                }
            }
        }
    }

    //! \brief A higher temporal forcing degree certifies a step rejected at order zero.
    //! \details For x'=x^2, the first constant-forcing reference has a
    //! time-dependent quadratic residual. Two interpolation refinements
    //! should resolve it on this moderate interval without reducing h.
    void test_residual_refinement() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {sqr(x)};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType duration(0.25_x);
        const StepSizeType start(0.5_x);
        const StepMaximumError tolerance(2e-5);
        const ExponentialSeriesIntegrator constant(tolerance, SpacialOrder(8u), TemporalOrder(8u));
        const ExponentialSeriesIntegrator refined(tolerance, SpacialOrder(8u), TemporalOrder(8u),
                                                  4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(2u), 2u);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, constant.step(field, domain, duration, start));
        const auto result = refined.step(field, domain, duration, start);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
        ARIADNE_TESTING_EXPECT_EQUAL(result.final_time(), StepSizeType(0.75_x));
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == domain);
        const X one(1u, dp);
        for (const X& initial: {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
            for (const StepSizeType& time: {StepSizeType(0u), StepSizeType(0.0625_x),
                                            StepSizeType(0.125_x), duration}) {
                const X reference = initial / (one - initial * X(time, dp));
                for (const auto& section: result.reach_sections(start + time)) {
                    const X actual = evaluate_scalar(section, initial);
                    ARIADNE_TESTING_PROVE(actual.lower_raw() <= reference.lower_raw());
                    ARIADNE_TESTING_PROVE(actual.upper_raw() >= reference.upper_raw());
                }
            }
            const X reference = initial / (one - initial * X(duration, dp));
            const X actual = evaluate_scalar(result.evolve_model(), initial);
            ARIADNE_TESTING_PROVE(actual.lower_raw() <= reference.lower_raw());
            ARIADNE_TESTING_PROVE(actual.upper_raw() >= reference.upper_raw());
        }
        const auto* native = dynamic_cast<const P*>(result.evolve_model().raw_pointer());
        ARIADNE_TESTING_PROVE(native != nullptr);
        if (native != nullptr) {
            const auto limit = (X(1u, dp) / X(50000u, dp)).upper_raw();
            ARIADNE_TESTING_PROVE(native->error().raw() <= limit);
        }
    }

    //! \brief Check that decay of earlier defects is reflected in the endpoint radius.
    void test_dissipative_defect_localization() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {-128 * x + sqr(x)};
        const ExactBoxType domain{
            {-0.015625_x, 0.015625_x}
        };
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-4));
        const auto result = solver.step(field, domain, StepSizeType(1u));
        const auto* endpoint = dynamic_cast<const P*>(result.evolve_model().raw_pointer());
        ARIADNE_TESTING_PROVE(endpoint != nullptr);
        FloatDP max_tube_error(0u, dp);
        for (const auto& reach: result.reach_models()) {
            const auto* native = dynamic_cast<const P*>(reach.raw_pointer());
            ARIADNE_TESTING_PROVE(native != nullptr);
            if (native != nullptr) {
                if (native->error().raw() > max_tube_error) {
                    max_tube_error = native->error().raw();
                }
            }
        }
        if (endpoint != nullptr) {
            ARIADNE_TESTING_PROVE(endpoint->error().raw() < max_tube_error);
        }
    }

    //! \brief A stiff timed equation preserves fixed parameters and the absolute clock.
    //! \details x'=-128*x+t+a, with t starting at 1/2. The residual is
    //! exactly affine in time and parameter; order one is sufficient.
    void test_timed_parametric() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field = {-128 * x + time + parameter};
        const ExactBoxType domain{
            {-0.015625_x, 0.015625_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const StepSizeType start(0.5_x);
        const StepSizeType duration(1u);
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-6), SpacialOrder(4u),
                                                 TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        const UpperBoxType bounding(ExactBoxType{
            {-0.125_x, 0.125_x}
        });
        const auto result = solver.step(ValidatedIntegrationRequest(field, domain, start, duration,
                                                                    parameters, bounding));
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);
        ARIADNE_TESTING_EXPECT_EQUAL(result.initial_time(), start);
        ARIADNE_TESTING_EXPECT_EQUAL(result.final_time(), StepSizeType(1.5_x));
        ARIADNE_TESTING_PROVE(result.has_explicit_time());
        ARIADNE_TESTING_PROVE(result.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_time_index().value(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_time_offset(), start);
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == product(domain, parameters));
        ARIADNE_TESTING_PROVE(result.reach_models().size() > 1u);
        const X stiffness(128u, dp);
        const X one(1u, dp);
        const auto width_limit = (X(1u, dp) / X(100000u, dp)).lower_raw();
        for (const X& initial: {X(-0.015625_x, dp), X(0.015625_x, dp)}) {
            for (const X& fixed: {X(0.25_x, dp), X(0.5_x, dp)}) {
                for (const StepSizeType& elapsed: {StepSizeType(0u), StepSizeType(0.0078125_x),
                                                   StepSizeType(0.5_x), duration}) {
                    const X dt(elapsed, dp);
                    const X decay = exp(-stiffness * dt);
                    const X offset = X(start, dp) + fixed;
                    const X expected = decay * initial + (offset + dt) / stiffness -
                                       one / sqr(stiffness) - decay * (offset / stiffness - one / sqr(stiffness));
                    for (const auto& section: result.reach_sections(start + elapsed)) {
                        const X actual = evaluate_parametric(section, initial, fixed);
                        ARIADNE_TESTING_PROVE(actual.lower_raw() <= expected.upper_raw());
                        ARIADNE_TESTING_PROVE(actual.upper_raw() >= expected.lower_raw());
                        ARIADNE_TESTING_PROVE(sub(up, actual.upper_raw(), actual.lower_raw()) < width_limit);
                    }
                    if (elapsed == duration) {
                        const X actual = evaluate_parametric(result.evolve_model(), initial, fixed);
                        ARIADNE_TESTING_PROVE(actual.lower_raw() <= expected.upper_raw());
                        ARIADNE_TESTING_PROVE(actual.upper_raw() >= expected.lower_raw());
                    }
                }
            }
        }
        const auto low = evaluate_parametric(result.evolve_model(), X(0u, dp), X(0.25_x, dp));
        const auto high = evaluate_parametric(result.evolve_model(), X(0u, dp), X(0.5_x, dp));
        ARIADNE_TESTING_PROVE(low.upper_raw() < high.lower_raw());
        ARIADNE_TESTING_EXPECT_EXCEPTION(solver.step(field, domain, start, duration, ExactBoxType(0u)));
    }

    //! \brief Timed equation without fixed parameters, singular linear part.
    void test_timed_only() {
        const auto time = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field = {time};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType start(0.5_x);
        const StepSizeType duration(0.5_x);
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-8), SpacialOrder(4u),
                                                 TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        const auto result = solver.step(field, domain, start, duration, ExactBoxType(0u));
        ARIADNE_TESTING_PROVE(result.has_explicit_time());
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_time_index().value(), 1u);
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == domain);
        // x0=1/8, integral_0^1/2 (1/2+s) ds = 3/8.
        const X actual = evaluate_scalar(result.evolve_model(), X(0.125_x, dp));
        ARIADNE_TESTING_PROVE(actual.lower_raw() <= FloatDP(0.5_x, dp));
        ARIADNE_TESTING_PROVE(actual.upper_raw() >= FloatDP(0.5_x, dp));
    }

    //! \brief Two stiff timed steps retain the original state and fixed parameter.
    void test_timed_continuation() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(3u, 0u);
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field = {-128 * x + time + parameter};
        const ExactBoxType domain{
            {-0.015625_x, 0.015625_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const StepSizeType start(0.5_x);
        const StepSizeType h(0.125_x);
        const UpperBoxType bound{
            {-0.125_x, 0.125_x}
        };
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-6), SpacialOrder(4u),
                                                 TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u);
        const auto first = solver.step(ValidatedIntegrationRequest(field, domain, start, h, parameters, bound));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, h, bound));
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), start + h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.final_time(), start + h + h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_offset(), start + h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.reach_time_index().value(), 2u);
        ARIADNE_TESTING_PROVE(second.has_explicit_time());
        ARIADNE_TESTING_PROVE(second.constant_parameter_domain() == parameters);
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == product(domain, parameters));
        ARIADNE_TESTING_PROVE(second.reach_models().size() > 1u);
        const X stiffness(128u, dp);
        const X one(1u, dp);
        const auto width_limit = (X(1u, dp) / X(100000u, dp)).lower_raw();
        for (const X& initial: {X(-0.015625_x, dp), X(0.015625_x, dp)}) {
            for (const X& fixed: {X(0.25_x, dp), X(0.5_x, dp)}) {
                for (const StepSizeType& elapsed: {h, h + StepSizeType(0.0625_x), h + h}) {
                    const X dt(elapsed, dp);
                    const X decay = exp(-stiffness * dt);
                    const X offset = X(start, dp) + fixed;
                    const X expected = decay * initial + (offset + dt) / stiffness -
                                       one / sqr(stiffness) - decay * (offset / stiffness - one / sqr(stiffness));
                    for (const auto& section: second.reach_sections(start + elapsed)) {
                        const X actual = evaluate_parametric(section, initial, fixed);
                        ARIADNE_TESTING_PROVE(actual.lower_raw() <= expected.upper_raw());
                        ARIADNE_TESTING_PROVE(actual.upper_raw() >= expected.lower_raw());
                        ARIADNE_TESTING_PROVE(sub(up, actual.upper_raw(), actual.lower_raw()) < width_limit);
                    }
                    if (elapsed == h + h) {
                        const X actual = evaluate_parametric(second.evolve_model(), initial, fixed);
                        ARIADNE_TESTING_PROVE(actual.lower_raw() <= expected.upper_raw());
                        ARIADNE_TESTING_PROVE(actual.upper_raw() >= expected.lower_raw());
                    }
                }
            }
        }
        const auto low = evaluate_parametric(second.evolve_model(), X(0u, dp), X(0.25_x, dp));
        const auto high = evaluate_parametric(second.evolve_model(), X(0u, dp), X(0.5_x, dp));
        ARIADNE_TESTING_PROVE(low.upper_raw() < high.lower_raw());
    }

    //! \brief Adaptive ordinary continuation retains the original autonomous domain.
    void test_adaptive_continuation() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {-16 * x};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType h(0.125_x);
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-6));
        const auto first = solver.step(ValidatedIntegrationRequest(field, domain, suggest(h)));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, suggest(h)));
        ARIADNE_TESTING_PROVE(second.time_step() <= h);
        ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
        ARIADNE_TESTING_PROVE(second.evolve_model().domain() == domain);
        const X initial(0.125_x, dp);
        const X expected = initial * exp(X(-16, dp) * X(second.final_time(), dp));
        const X actual = evaluate_scalar(second.evolve_model(), initial);
        ARIADNE_TESTING_PROVE(actual.lower_raw() <= expected.upper_raw());
        ARIADNE_TESTING_PROVE(actual.upper_raw() >= expected.lower_raw());
    }

    //! \brief Retain independent local-reference and carried-composition policies.
    //! \details Reproduce the P8 scalar workload. The uncapped legacy
    //! reference is deliberately retained; start the capped trajectories
    //! from an explicit native identity instead of changing the solver.
    template<class Raw>
    void check_independent_carried_sweeping(typename Raw::PrecisionType precision, bool common) {
        using namespace Ariadne::IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
        using B = Bounds<Raw>;
        const ExactBoxType chart{{0.0625_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(x)});
        const Raw limit(0.0078125_x, precision);
        const DegreeType cap = 8u;
        const Sweeper<Raw> carried = GradedPolicySweeper<Raw>(
            precision, cap, GradedSweepMode::Threshold, Raw(0x1p-40_x, precision));
        const M identity = M::identity(chart, carried);
        const ValidatedVectorMultivariateFunctionPatch mapping(identity);
        ExponentialSeriesIntegrator solver(StepMaximumError(0.0078125), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<TaylorModel<ValidatedTag, Raw>>(carried));
        solver.set_function_factory(factory);
        if (common)
            NumericalProducerTestAccess::enable(solver, 0u, ParameterPartitionPolicy::STATIC);
        const auto advance = [&](const ValidatedIntegrationRequest& request) {
            if constexpr (std::is_same_v<Raw, FloatMP>)
                return solver.step_native(request, limit);
            else
                return solver.step(request);
        };
        const auto check_shape = [&](const ValidatedVectorMultivariateFunctionPatch& patch) {
            const auto* model = dynamic_cast<const M*>(patch.raw_pointer());
            ARIADNE_TESTING_REQUIRE(model != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(model->precision(), precision);
            const auto policy = model->model(0u).sweeper();
            ARIADNE_TESTING_REQUIRE(policy.hard_degree_cap().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(*policy.hard_degree_cap(), cap);
            ARIADNE_TESTING_PROVE(model->model(0u).degree() <= cap);
            ARIADNE_TESTING_PROVE(model->error().raw() < limit);
        };
        const auto check_section = [&](const ValidatedVectorMultivariateFunctionPatch& patch,
                                       const StepSizeType& time) {
            check_shape(patch);
            const auto* model = dynamic_cast<const M*>(patch.raw_pointer());
            ARIADNE_TESTING_REQUIRE(model != nullptr);
            ARIADNE_TESTING_PROVE(model->domain() == chart);
            for (const auto& initial : {B(0.0625_x, precision), B(0.09375_x, precision), B(0.125_x, precision)}) {
                const B exact = initial / (B(1u, precision) - initial * B(time, precision));
                ARIADNE_TESTING_PROVE(refines(exact, (*model)(Vector<B>(1u, initial))[0u]));
            }
        };
        const auto check_step = [&](const ValidatedIntegrationStep& result) {
            ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition().has_value(), common);
            check_section(result.evolve_model(), result.final_time());
            for (const auto& patch : result.reach_models()) check_shape(patch);
            const auto middle = result.initial_time() + hlf(h);
            const auto sections = result.reach_sections(middle);
            ARIADNE_TESTING_REQUIRE(!sections.empty());
            for (const auto& section : sections) check_section(section, middle);
        };
        auto result = advance(ValidatedIntegrationRequest(field, mapping, suggest(h)));
        check_step(result);
        for (unsigned i = 1u; i != 8u; ++i) {
            const auto previous = result.evolve_model();
            const auto* before = dynamic_cast<const M*>(previous.raw_pointer());
            ARIADNE_TESTING_REQUIRE(before != nullptr);
            const auto previous_degree = before->model(0u).degree();
            const auto terms = before->model(0u).number_of_terms();
            const auto error = before->error().raw();
            auto next = advance(ValidatedIntegrationRequest(field, result, suggest(h)));
            ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), result.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(before->model(0u).degree(), previous_degree);
            ARIADNE_TESTING_EXPECT_EQUAL(before->model(0u).number_of_terms(), terms);
            ARIADNE_TESTING_EXPECT_EQUAL(before->error().raw(), error);
            check_step(next);
            result = std::move(next);
        }
        ARIADNE_TESTING_EXPECT_EQUAL(result.final_time(), StepSizeType(0.25_x));
        ARIADNE_TESTING_EXPECT_EQUAL(identity.model(0u).degree(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(identity.error().raw(), Raw(0u, precision));
    }

    //! \brief Check the real uncapped reference and the shared bounded substitution.
    void test_independent_carried_sweeping() {
        const ExactBoxType chart{{0.0625_x, 0.125_x}};
        const StepSizeType h(0.03125_x);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(x)});
        const ExponentialSeriesIntegrator solver(StepMaximumError(0.0078125), SpacialOrder(4u),
            TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
            ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        const auto first = solver.step(ValidatedIntegrationRequest(field, chart, suggest(h)));
        const auto second = solver.step(ValidatedIntegrationRequest(field, first, suggest(h)));
        const auto endpoint = second.evolve_model();
        const auto* uncapped = dynamic_cast<const P*>(endpoint.raw_pointer());
        ARIADNE_TESTING_REQUIRE(uncapped != nullptr);
        ARIADNE_TESTING_PROVE(!uncapped->model(0u).sweeper().hard_degree_cap());
        ARIADNE_TESTING_PROVE(uncapped->model(0u).degree() > 8u);
        check_independent_carried_sweeping<FloatDP>(dp, false);
        check_independent_carried_sweeping<FloatDP>(dp, true);
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)})
            check_independent_carried_sweeping<FloatMP>(precision, true);
    }

    //! \brief Graded residual jets improve a moderate nonlinear candidate.
    //! \details For x'=x^2, L=0 at the midpoint and the exact residual
    //! coefficients through degree two are x0^2, 2*h*x0^3, 6*h^2*x0^4.
    void test_graded_residual() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {sqr(x)};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType h(0.25_x);
        const StepMaximumError tolerance(2e-5);
        const ExponentialSeriesIntegrator baseline(tolerance, SpacialOrder(8u), TemporalOrder(8u));
        const ExponentialSeriesIntegrator graded(tolerance, SpacialOrder(8u), TemporalOrder(8u),
                                                 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(2u), 0u,
                                                 ExponentialResidualConstruction::GRADED);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, baseline.step(field, domain, h));
        const auto result = graded.step(field, domain, h);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == domain);
        for (const X& initial: {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
            for (const StepSizeType& elapsed: {StepSizeType(0u), StepSizeType(0.125_x), h}) {
                const X exact = initial / (X(1u, dp) - initial * X(elapsed, dp));
                for (const auto& section: result.reach_sections(elapsed)) {
                    const X actual = evaluate_scalar(section, initial);
                    ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
                    ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
                }
            }
            const X exact = initial / (X(1u, dp) - initial * X(h, dp));
            const X actual = evaluate_scalar(result.evolve_model(), initial);
            ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
            ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
        }
    }

    //! \brief Direct graded construction retains the certified graded result without a baseline.
    void test_graded_candidate_policy() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {sqr(x)};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType h(0.25_x);
        const StepMaximumError tolerance(2e-5);
        const ExponentialSeriesIntegrator both(tolerance, SpacialOrder(8u), TemporalOrder(8u),
                                               4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(2u), 0u,
                                               ExponentialResidualConstruction::GRADED);
        const ExponentialSeriesIntegrator direct(tolerance, SpacialOrder(8u), TemporalOrder(8u),
                                                 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(2u), 0u,
                                                 ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        ExponentialIntegrationProfile both_profile, direct_profile;
        const auto expected = [&]() {
            const ScopedExponentialIntegrationProfile scope(&both_profile);
            return both.step(field, domain, h);
        }();
        const auto result = [&]() {
            const ScopedExponentialIntegrationProfile scope(&direct_profile);
            return direct.step(field, domain, h);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), h);
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == domain);
        ARIADNE_TESTING_EXPECT_EQUAL(both_profile.measurement(ExponentialProfileStage::BaselineUncertified).calls,
                                     std::size_t(1u));
        for (const auto stage: {ExponentialProfileStage::ConstantForcing, ExponentialProfileStage::BaselineReference,
                                ExponentialProfileStage::BaselineCertified, ExponentialProfileStage::BaselineUncertified}) {
            ARIADNE_TESTING_EXPECT_EQUAL(direct_profile.measurement(stage).calls, std::size_t(0u));
        }
        ARIADNE_TESTING_EXPECT_EQUAL(direct_profile.measurement(ExponentialProfileStage::GradedForcing).calls,
                                     std::size_t(1u));
        ARIADNE_TESTING_EXPECT_EQUAL(direct_profile.measurement(ExponentialProfileStage::RefinedCertified).calls,
                                     std::size_t(1u));
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_models().size(), expected.reach_models().size());
        for (const X& initial: {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
            const auto prior = evaluate_scalar(expected.evolve_model(), initial);
            const auto actual = evaluate_scalar(result.evolve_model(), initial);
            const X exact = initial / (X(1u, dp) - initial * X(h, dp));
            ARIADNE_TESTING_PROVE(actual.lower_raw() == prior.lower_raw());
            ARIADNE_TESTING_PROVE(actual.upper_raw() == prior.upper_raw());
            ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
            ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
            for (const auto& section: result.reach_sections(StepSizeType(0.125_x))) {
                const X middle = initial / (X(1u, dp) - initial * X(0.125_x, dp));
                const auto enclosed = evaluate_scalar(section, initial);
                ARIADNE_TESTING_PROVE(enclosed.lower_raw() <= middle.lower_raw());
                ARIADNE_TESTING_PROVE(enclosed.upper_raw() >= middle.upper_raw());
            }
        }
        const EffectiveVectorMultivariateFunction affine = {-16 * x};
        const ExponentialSeriesIntegrator constant(tolerance, SpacialOrder(4u), TemporalOrder(8u),
                                                   4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(0u), 0u,
                                                   ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        ExponentialIntegrationProfile zero_profile;
        const auto zero_result = [&]() {
            const ScopedExponentialIntegrationProfile scope(&zero_profile);
            return constant.step(affine, domain, h);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(zero_profile.measurement(ExponentialProfileStage::BaselineCertified).calls,
                                     std::size_t(1u));
        ARIADNE_TESTING_EXPECT_EQUAL(zero_profile.measurement(ExponentialProfileStage::GradedForcing).calls,
                                     std::size_t(0u));
        const X initial(0.125_x, dp);
        const X exact = initial * exp(X(-16, dp) * X(h, dp));
        const X actual = evaluate_scalar(zero_result.evolve_model(), initial);
        ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.upper_raw());
        ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.lower_raw());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      ExponentialSeriesIntegrator(tolerance, SpacialOrder(4u), TemporalOrder(8u),
                                                                  4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 1u,
                                                                  ExponentialResidualConstruction::INTERPOLATION, ExponentialGradedCandidatePolicy::GRADED_ONLY));
    }

    //! \brief Graded timed residual retains absolute time and parameter coordinates.
    void test_graded_timed_parametric() {
        const auto time = EffectiveScalarMultivariateFunction::coordinate(3u, 1u);
        const auto parameter = EffectiveScalarMultivariateFunction::coordinate(3u, 2u);
        const EffectiveVectorMultivariateFunction field = {time + parameter};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const ExactBoxType parameters{
            {0.25_x, 0.5_x}
        };
        const StepSizeType start(0.5_x);
        const StepSizeType h(0.25_x);
        const ExponentialSeriesIntegrator graded(StepMaximumError(1e-8), SpacialOrder(4u),
                                                 TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
                                                 ExponentialResidualConstruction::GRADED);
        const ExponentialSeriesIntegrator direct(StepMaximumError(1e-8), SpacialOrder(4u),
                                                 TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(1u), 0u,
                                                 ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY);
        const auto result = direct.step(field, domain, start, h, parameters);
        const auto prior = graded.step(field, domain, start, h, parameters);
        ARIADNE_TESTING_EXPECT_EQUAL(prior.time_step(), result.time_step());
        ARIADNE_TESTING_PROVE(result.evolve_model().domain() == product(domain, parameters));
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_time_index().value(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_time_offset(), start);
        for (const X& fixed: {X(0.25_x, dp), X(0.5_x, dp)}) {
            const X initial(0.125_x, dp);
            for (const StepSizeType& elapsed: {StepSizeType(0.125_x), h}) {
                const X dt(elapsed, dp);
                const X exact = initial + dt * (X(start, dp) + fixed) + sqr(dt) / X(2u, dp);
                for (const auto& section: result.reach_sections(start + elapsed)) {
                    const X actual = evaluate_parametric(section, initial, fixed);
                    ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
                    ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
                }
            }
            const X dt(h, dp);
            const X exact = initial + dt * (X(start, dp) + fixed) + sqr(dt) / X(2u, dp);
            const X actual = evaluate_parametric(result.evolve_model(), initial, fixed);
            ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
            ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
        }
    }

    //! \brief A low slab degree forces a multi-slab reference partition of one step.
    void test_multislab_reference_partition() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {sqr(x)};
        const ExactBoxType domain{
            {0.0_x, 0.125_x}
        };
        const StepSizeType h(0.5_x);
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-4), SpacialOrder(8u), TemporalOrder(2u),
                                                 64u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(2u), 1u,
                                                 ExponentialResidualConstruction::INTERPOLATION);
        const auto result = solver.step(ValidatedIntegrationRequest(field, domain, suggest(h)));
        ARIADNE_TESTING_PROVE(result.time_step() > StepSizeType(0u));
        ARIADNE_TESTING_PROVE(result.time_step() <= h);
        ARIADNE_TESTING_PROVE(result.reach_models().size() > 1u);
        const X x0(0.125_x, dp);
        const X exact = x0 / (X(1u, dp) - x0 * X(result.time_step(), dp));
        const X actual = evaluate_scalar(result.evolve_model(), x0);
        ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
        ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
    }

    //! \brief Defect order is independent of the reference construction.
    void test_defect_order() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {sqr(x)};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType h(0.125_x);
        const StepMaximumError tolerance(2e-5);
        const auto make_solver = [&](unsigned selected_defect_order) {
            return ExponentialSeriesIntegrator(tolerance, SpacialOrder(8u), TemporalOrder(8u),
                                               4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(2u), 0u,
                                               ExponentialResidualConstruction::GRADED, ExponentialGradedCandidatePolicy::GRADED_ONLY, selected_defect_order);
        };
        const auto automatic = make_solver(0u).step(field, domain, h);
        const auto explicit_sum = make_solver(16u).step(field, domain, h);
        const auto reduced = make_solver(8u).step(field, domain, h);
        ARIADNE_TESTING_EXPECT_EQUAL(automatic.time_step(), explicit_sum.time_step());
        ARIADNE_TESTING_EXPECT_EQUAL(reduced.time_step(), h);
        ARIADNE_TESTING_EXPECT_EQUAL(automatic.reach_models().size(), explicit_sum.reach_models().size());
        ARIADNE_TESTING_PROVE(reduced.evolve_model().domain() == domain);
        for (const X& initial: {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
            const X exact = initial / (X(1u, dp) - initial * X(h, dp));
            const X prior = evaluate_scalar(automatic.evolve_model(), initial);
            const X same = evaluate_scalar(explicit_sum.evolve_model(), initial);
            const X actual = evaluate_scalar(reduced.evolve_model(), initial);
            ARIADNE_TESTING_PROVE(prior.lower_raw() == same.lower_raw());
            ARIADNE_TESTING_PROVE(prior.upper_raw() == same.upper_raw());
            ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
            ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
            const StepSizeType middle(0.0625_x);
            const X exact_middle = initial / (X(1u, dp) - initial * X(middle, dp));
            for (const auto& section: reduced.reach_sections(middle)) {
                const X enclosed = evaluate_scalar(section, initial);
                ARIADNE_TESTING_PROVE(enclosed.lower_raw() <= exact_middle.lower_raw());
                ARIADNE_TESTING_PROVE(enclosed.upper_raw() >= exact_middle.upper_raw());
            }
        }
        // A nonpolynomial field with an analytic solution: x'=exp(-x).
        const EffectiveVectorMultivariateFunction transcendental = {exp(-x)};
        const auto nonpolynomial = make_solver(8u).step(
            ValidatedIntegrationRequest(transcendental, domain, suggest(h)));
        ARIADNE_TESTING_PROVE(nonpolynomial.time_step() > StepSizeType(0u));
        for (const X& initial: {X(-0.125_x, dp), X(0.125_x, dp)}) {
            const X exact = log(exp(initial) + X(nonpolynomial.time_step(), dp));
            const X actual = evaluate_scalar(nonpolynomial.evolve_model(), initial);
            ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact.lower_raw());
            ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact.upper_raw());
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, make_solver(129u));
    }

    //! \brief Malformed exponential series requests are rejected.
    void test_request_contract_violations() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {x};
        const ExactBoxType domain{
            {0.0_x, 0.125_x}
        };
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-4));
        // The initial domain must lie inside the supplied bound.
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest(field, domain, StepSizeType(0.125_x),
                                                                              UpperBoxType({
                                                                                  {-1, 0}
        }))));
        // A timed request with a mismatched field arity is rejected.
        const EffectiveVectorMultivariateFunction wide = {EffectiveScalarMultivariateFunction::coordinate(3u, 0u)};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest(wide, domain, StepSizeType(0u),
                                                                              StepSizeType(0.125_x), ExactBoxType(0u),
                                                                              UpperBoxType({
                                                                                  {-1, 1}
        }))));
        // A multifunction field is rejected.
        BoxDomainType mf_domain({
            {-1, 1}
        });
        ThresholdSweeper<FloatDP> sweeper(dp, 1e-10);
        using Scalar = ValidatedIntervalTaylorFunctionModel<FloatDP>;
        using VectorModel = ValidatedVectorIntervalTaylorFunctionModel<FloatDP>;
        const VectorModel model({Scalar::coordinate(mf_domain, 0u, sweeper)});
        const ValidatedIntervalTaylorBoxMultifunctionDP multifunction(model);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      solver.step(ValidatedIntegrationRequest(std::cref(multifunction), domain,
                                                                              StepSizeType(0.125_x),
                                                                              UpperBoxType({
                                                                                  {-1, 1}
        }))));
    }

    //! \brief Non-finite residuals and over-tolerance flows are rejected.
    void test_nonfinite_step_rejection() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        const EffectiveVectorMultivariateFunction huge({x * dbl_max});
        const ExactBoxType domain{
            {-1, 1}
        };
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-4));
        ARIADNE_TESTING_EXPECT_THROWS(BoundingNotFoundException, solver.step(huge, domain, StepSizeType(0.125_x)));
        // A finite but over-tolerance flow is rejected.
        const EffectiveVectorMultivariateFunction steep({EffectiveScalarMultivariateFunction::constant(1u, 100.0_x) * x});
        const ExponentialSeriesIntegrator strict(StepMaximumError(1e-12));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, strict.step(steep, domain, StepSizeType(0.125_x)));
    }

    //! \brief Exact omitted coefficient mass, equality at threshold and budget fallback.
    void test_output_compression_budget() {
        using M = ValidatedTaylorModelDP;
        const Sweeper<FloatDP> trivial = TrivialSweeper<FloatDP>(dp);
        M model(2u, trivial);
        model._append(MultiIndex{0, 3}, FloatDP(-0.0078125_x, dp));
        model._append(MultiIndex{0, 2}, FloatDP(0.015625_x, dp));
        model._append(MultiIndex{1, 0}, FloatDP(0.03125_x, dp));
        model._append(MultiIndex{0, 0}, FloatDP(1u, dp));
        model.set_error(M::ErrorType(FloatDP(0.03125_x, dp)));
        const auto original = model;
        const FloatDP threshold(0.03125_x, dp);
        const bool rejected = IntegrationDetail::compress_output_model(
            model, threshold, FloatDP(0.046875_x, dp));
        ARIADNE_TESTING_PROVE(!rejected);
        ARIADNE_TESTING_EXPECT_EQUAL(model.number_of_terms(), original.number_of_terms());
        ARIADNE_TESTING_EXPECT_EQUAL(model.error().raw(), original.error().raw());
        ARIADNE_TESTING_EXPECT_EQUAL((model[{0, 3}]), FloatDP(-0.0078125_x, dp));
        ARIADNE_TESTING_PROVE(!IntegrationDetail::compress_output_model(
            model, FloatDP(0u, dp), FloatDP(0.0625_x, dp)));
        // A sweep that removes no term leaves the model untouched.
        M incompressible(1u, trivial);
        incompressible._append(MultiIndex{0}, FloatDP(1u, dp));
        ARIADNE_TESTING_PROVE(!IntegrationDetail::compress_output_model(
            incompressible, FloatDP(0.5_x, dp), FloatDP(1u, dp)));
        ARIADNE_TESTING_EXPECT_EQUAL(incompressible.number_of_terms(), 1u);
        // Both coefficients are below the threshold, but their combined charge overflows.
        const FloatDP large_coefficient(0x1p1023_x, dp);
        M huge(2u, trivial);
        huge._append(MultiIndex{0u, 1u}, large_coefficient);
        huge._append(MultiIndex{0u, 0u}, large_coefficient);
        ARIADNE_TESTING_PROVE(!IntegrationDetail::compress_output_model(
            huge, FloatDP::max(dp), FloatDP::max(dp)));
        ARIADNE_TESTING_EXPECT_EQUAL(huge.number_of_terms(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL((huge[{0u, 1u}]), large_coefficient);
        ARIADNE_TESTING_EXPECT_EQUAL((huge[{0u, 0u}]), large_coefficient);
        ARIADNE_TESTING_EXPECT_EQUAL(huge.error().raw(), FloatDP(0u, dp));
        const bool accepted = IntegrationDetail::compress_output_model(
            model, threshold, FloatDP(0.0625_x, dp));
        ARIADNE_TESTING_PROVE(accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(model.number_of_terms(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL((model[{0, 3}]), FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((model[{0, 2}]), FloatDP(0u, dp));
        ARIADNE_TESTING_EXPECT_EQUAL((model[{1, 0}]), threshold);
        ARIADNE_TESTING_EXPECT_EQUAL((model[{0, 0}]), FloatDP(1u, dp));
        // Independent exact charge: 1/32 + 1/64 + 1/128 = 7/128.
        ARIADNE_TESTING_EXPECT_EQUAL(model.error().raw(), FloatDP(0.0546875_x, dp));
        const auto handle = model.sweeper();
        ARIADNE_TESTING_PROVE(dynamic_cast<const TrivialSweeper<FloatDP>*>(handle.raw_const_pointer()) != nullptr);
    }

    //! \brief Retune the numerical tolerance without changing degree or the caller's solver.
    void test_local_accuracy_retuning() {
        using namespace Ariadne::IntegrationDetail;
        const ExponentialSeriesIntegrator solver(StepMaximumError(0.0009765625), SpacialOrder(4u));
        const auto initial = solver.local_accuracy_settings();
        ARIADNE_TESTING_REQUIRE(initial && initial->step_maximum_error);
        ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*initial->step_maximum_error, dp), FloatDP(0.0009765625_x, dp));
        ARIADNE_TESTING_PROVE(!initial->sweeper.absolute_sweep_threshold());
        ARIADNE_TESTING_PROVE(!initial->sweeper.ordinary_sweep_budget());
        LocalAccuracyProposal proposal;
        proposal.step_maximum_error = ExactDouble(0.000244140625);
        const auto retuned = solver.with_local_accuracy(proposal);
        ARIADNE_TESTING_REQUIRE(dynamic_cast<const ExponentialSeriesIntegrator*>(retuned.get()) != nullptr);
        const auto settings = retuned->local_accuracy_settings();
        ARIADNE_TESTING_REQUIRE(settings && settings->step_maximum_error);
        const FloatDP target(0.000244140625_x, dp);
        ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(*settings->step_maximum_error, dp), target);
        const auto producer = NumericalProducerTestAccess::producer(*retuned);
        ARIADNE_TESTING_REQUIRE(producer->maximum_error().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(*producer->maximum_error(), target);
        const auto original = NumericalProducerTestAccess::producer(solver);
        ARIADNE_TESTING_EXPECT_EQUAL(*original->maximum_error(), FloatDP(0.0009765625_x, dp));
        ARIADNE_TESTING_PROVE(settings->sweeper.hard_degree_cap() == initial->sweeper.hard_degree_cap());
        proposal.absolute_sweep_threshold = FloatDP(0.00000095367431640625_x, dp);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.with_local_accuracy(proposal));
        proposal.absolute_sweep_threshold.reset();
        proposal.ordinary_sweep_budget = FloatDP(0.00000095367431640625_x, dp);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, solver.with_local_accuracy(proposal));
    }

    //! \brief Compress a validated flow without losing its independent endpoint.
    void test_output_compression_flow() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {x};
        const ExactBoxType domain{
            {-0.125_x, 0.125_x}
        };
        const StepSizeType duration(0.125_x);
        const StepSizeType start(0.25_x);
        const auto solver = [](bool compression) {
            return ExponentialSeriesIntegrator(StepMaximumError(1e-5), SpacialOrder(4u),
                                               TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(0u), 2u,
                                               ExponentialResidualConstruction::INTERPOLATION,
                                               ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, 0u, compression);
        };
        for (bool qualified : {false, true}) {
            using namespace Ariadne::IntegrationDetail;
            auto plain = solver(false), compressed_solver = solver(true);
            if (qualified) {
                NumericalProducerTestAccess::enable(plain, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
                NumericalProducerTestAccess::enable(compressed_solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
            }
            const auto request = NumericalProducerTestAccess::fixed_request(
                ValidatedIntegrationRequest(field, domain, suggest(duration), start));
            const auto ordinary = qualified ? plain.step(request) : plain.step(field, domain, duration, start);
            const auto compressed = qualified ? compressed_solver.step(request) : compressed_solver.step(field, domain, duration, start);
            if (qualified) {
                ARIADNE_TESTING_REQUIRE(ordinary.parameter_partition().has_value());
                ARIADNE_TESTING_REQUIRE(compressed.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(compressed.parameter_partition()->maximum_depth(),
                    ordinary.parameter_partition()->maximum_depth());
            }
            ARIADNE_TESTING_EXPECT_EQUAL(compressed.time_step(), ordinary.time_step());
            ARIADNE_TESTING_EXPECT_EQUAL(compressed.initial_time(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(compressed.reach_time_index(), ordinary.reach_time_index());
            ARIADNE_TESTING_EXPECT_EQUAL(compressed.reach_time_offset(), ordinary.reach_time_offset());
            ARIADNE_TESTING_EXPECT_EQUAL(compressed.reach_models().size(), ordinary.reach_models().size());
            ARIADNE_TESTING_PROVE(compressed.evolve_model().domain() == domain);
            bool reduced = false;
            const auto verify = [&](const auto& before, const auto& after) {
                const auto* old = dynamic_cast<const P*>(before.raw_pointer());
                const auto* sparse = dynamic_cast<const P*>(after.raw_pointer());
                if (!old || !sparse) {
                    throw std::runtime_error("Expected native Taylor patches");
                }
                ARIADNE_TESTING_PROVE(old->domain() == sparse->domain());
                const auto& a = old->model(0u);
                const auto& b = sparse->model(0u);
                ARIADNE_TESTING_PROVE(b.number_of_terms() <= a.number_of_terms());
                if (b.number_of_terms() < a.number_of_terms()) {
                    reduced = true;
                }
                // Exact coefficient difference plus old remainder, independently of
                // the threshold and its upward floating-point accumulation.
                Dyadic required(a.error().raw());
                for (auto iter = a.begin(); iter != a.end(); ++iter) {
                    const MultiIndex index(iter->index());
                    required += abs(Dyadic(FloatDP(iter->coefficient())) - Dyadic(FloatDP(b[index])));
                }
                for (auto iter = b.begin(); iter != b.end(); ++iter) {
                    const MultiIndex index(iter->index());
                    ARIADNE_TESTING_EXPECT_EQUAL(FloatDP(iter->coefficient()), FloatDP(a[index]));
                }
                ARIADNE_TESTING_PROVE(required <= Dyadic(b.error().raw()));
                ARIADNE_TESTING_PROVE(b.error().raw() <= FloatDP(cast_exact(StepMaximumError(1e-5).value()), dp));
            };
            for (SizeType i = 0u; i != ordinary.reach_models().size(); ++i) {
                verify(ordinary.reach_models()[i], compressed.reach_models()[i]);
            }
            verify(ordinary.evolve_model(), compressed.evolve_model());
            ARIADNE_TESTING_PROVE(reduced);
            for (const X& initial: {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                const auto exact = initial * exp(X(duration, dp));
                const auto end = evaluate_scalar(compressed.evolve_model(), initial);
                ARIADNE_TESTING_PROVE(end.lower_raw() <= exact.lower_raw());
                ARIADNE_TESTING_PROVE(end.upper_raw() >= exact.upper_raw());
                const StepSizeType middle(0.0625_x);
                const auto exact_middle = initial * exp(X(middle, dp));
                for (const auto& section: compressed.reach_sections(start + middle)) {
                    const auto actual = evaluate_scalar(section, initial);
                    ARIADNE_TESTING_PROVE(actual.lower_raw() <= exact_middle.lower_raw());
                    ARIADNE_TESTING_PROVE(actual.upper_raw() >= exact_middle.upper_raw());
                }
            }
            if (qualified) {
                const UpperBoxType bound{{-1, 1}};
                const auto next = compressed_solver.step(ValidatedIntegrationRequest(field, compressed, duration, bound));
                ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), start + duration);
                ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), duration);
                ARIADNE_TESTING_EXPECT_EQUAL(next.evolve_model().domain(), domain);
                ARIADNE_TESTING_REQUIRE(next.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_partition()->domain(), domain);
                for (const X& sample : {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                    ARIADNE_TESTING_PROVE(refines(sample * exp(X(duration + duration, dp)),
                        evaluate_scalar(next.evolve_model(), sample)));
                    for (const auto& section : next.reach_sections(start + duration + hlf(duration)))
                        ARIADNE_TESTING_PROVE(refines(sample * exp(X(duration + hlf(duration), dp)),
                            evaluate_scalar(section, sample)));
                }
            }
        }
    }

    //! \brief Count failed and successful attempts without changing the certified result.
    void test_profile() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {sqr(x)};
        const ExactBoxType domain{
            {1, 1.125_x}
        };
        const StepSizeType duration(2u);
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-4));
        const ValidatedIntegrationRequest request(field, domain, suggest(duration));
        const auto ordinary = solver.step(request);
        ExponentialIntegrationProfile collection;
        const auto profiled = [&]() {
            const ScopedExponentialIntegrationProfile scope(&collection);
            return solver.step(request);
        }();
        ARIADNE_TESTING_EXPECT_EQUAL(profiled.time_step(), ordinary.time_step());
        ARIADNE_TESTING_EXPECT_EQUAL(profiled.reach_models().size(), ordinary.reach_models().size());
        const X initial(1.125_x, dp);
        const auto original_value = evaluate_scalar(ordinary.evolve_model(), initial);
        const auto profiled_value = evaluate_scalar(profiled.evolve_model(), initial);
        ARIADNE_TESTING_PROVE(original_value.lower_raw() == profiled_value.lower_raw());
        ARIADNE_TESTING_PROVE(original_value.upper_raw() == profiled_value.upper_raw());
        const auto accepted = collection.measurement(ExponentialProfileStage::AttemptAccepted).calls;
        const auto rejected = collection.measurement(ExponentialProfileStage::AttemptRejected).calls;
        ARIADNE_TESTING_EXPECT_EQUAL(accepted, std::size_t(1u));
        ARIADNE_TESTING_PROVE(rejected > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(collection.measurement(ExponentialProfileStage::Linearization).calls,
                                     accepted + rejected);
        ARIADNE_TESTING_PROVE(collection.measurement(ExponentialProfileStage::MatrixPhi).calls > 0u);
        ARIADNE_TESTING_PROVE(collection.measurement(ExponentialProfileStage::BaselineCertified).calls > 0u);
        ARIADNE_TESTING_PROVE(collection.measurement(ExponentialProfileStage::SlabAccepted).calls > 0u);
        const auto defects = collection.measurement(ExponentialProfileStage::Defect).calls;
        ARIADNE_TESTING_PROVE(defects > 0u);
        for (const auto stage: {ExponentialProfileStage::DefectPreparation,
                                ExponentialProfileStage::DefectFieldComposition,
                                ExponentialProfileStage::DefectLinearProduct,
                                ExponentialProfileStage::DefectForcing,
                                ExponentialProfileStage::DefectRange}) {
            ARIADNE_TESTING_EXPECT_EQUAL(collection.measurement(stage).calls, defects);
        }
        (void)solver.step(request);
        ARIADNE_TESTING_EXPECT_EQUAL(collection.measurement(ExponentialProfileStage::AttemptAccepted).calls, accepted);
        ARIADNE_TESTING_EXPECT_EQUAL(collection.measurement(ExponentialProfileStage::AttemptRejected).calls, rejected);
        ARIADNE_TESTING_PROVE(ScopedExponentialIntegrationProfile::current() == nullptr);
    }

    //! \brief A timed adaptive step whose duration underflows, and a flow exceeding its bound, are rejected.
    void test_timed_underflow_and_bound_rejection() {
        const EffectiveVectorMultivariateFunction timed_field{
            EffectiveScalarMultivariateFunction::coordinate(2u, 0u)};
        const ExactBoxType initial{
            {0.0_x, 1.0_x}
        };
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-4));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      solver.step(ValidatedIntegrationRequest(timed_field, initial, StepSizeType(0u),
                                                                              suggest(StepSizeType(1, 1200u)),
                                                                              ExactBoxType(0u))));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction f = {x};
        const UpperBoxType narrow{
            {-0.0625_x, 0.125_x}
        };
        const ExactBoxType small{
            {0.0_x, 0.125_x}
        };
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException,
                                      solver.step(ValidatedIntegrationRequest(f, small, StepSizeType(0.125_x), narrow)));
    }

    //! \brief Common acceptance stops at the first adequate exponential reference.
    void test_native_candidate_selection() {
        using namespace Ariadne::IntegrationDetail;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(x)});
        const ExactBoxType domain{{-0.125_x, 0.125_x}};
        const StepSizeType h(0.25_x), start(0.5_x);
        const auto request = NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, domain, suggest(h), start));
        const auto make_solver = [](double tolerance, ExponentialResidualConstruction construction,
                                    ExponentialGradedCandidatePolicy policy) {
            return ExponentialSeriesIntegrator(StepMaximumError(tolerance), SpacialOrder(8u),
                TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(2u), 2u,
                construction, policy);
        };
        const auto check = [&](const ValidatedIntegrationStep& step) {
            ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
            ARIADNE_TESTING_EXPECT_EQUAL(step.initial_time(), start);
            ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->maximum_depth(), 0u);
            for (const X& sample : {X(-0.125_x, dp), X(0u, dp), X(0.125_x, dp)}) {
                for (const StepSizeType& elapsed : {StepSizeType(0u), StepSizeType(0.125_x), h}) {
                    const X exact = sample / (X(1u, dp) - sample * X(elapsed, dp));
                    for (const auto& section : step.reach_sections(start + elapsed))
                        ARIADNE_TESTING_PROVE(refines(exact, evaluate_scalar(section, sample)));
                }
                ARIADNE_TESTING_PROVE(refines(sample / (X(1u, dp) - sample * X(h, dp)),
                    evaluate_scalar(step.evolve_model(), sample)));
            }
        };
        for (const auto construction : {ExponentialResidualConstruction::INTERPOLATION,
                                        ExponentialResidualConstruction::GRADED}) {
            auto loose = make_solver(0.01, construction, ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED);
            NumericalProducerTestAccess::enable(loose, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
            ExponentialIntegrationProfile loose_profile;
            {
                const ScopedExponentialIntegrationProfile scope(&loose_profile);
                check(loose.step(request));
            }
            ARIADNE_TESTING_EXPECT_EQUAL(loose_profile.measurement(ExponentialProfileStage::BaselineReference).calls, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(loose_profile.measurement(ExponentialProfileStage::RefinedReference).calls, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(loose_profile.measurement(ExponentialProfileStage::InterpolatedForcing).calls, 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(loose_profile.measurement(ExponentialProfileStage::GradedForcing).calls, 0u);

            // The original nonlinear example needs a higher-order forcing
            // at this duration and tolerance. Do not shorten the step.
            auto tight = make_solver(2e-5, construction, ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED);
            NumericalProducerTestAccess::enable(tight, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
            ExponentialIntegrationProfile tight_profile;
            {
                const ScopedExponentialIntegrationProfile scope(&tight_profile);
                check(tight.step(request));
            }
            ARIADNE_TESTING_EXPECT_EQUAL(tight_profile.measurement(ExponentialProfileStage::BaselineReference).calls, 1u);
            ARIADNE_TESTING_PROVE(tight_profile.measurement(ExponentialProfileStage::RefinedReference).calls > 0u);
        }
        auto direct = make_solver(2e-5, ExponentialResidualConstruction::GRADED,
            ExponentialGradedCandidatePolicy::GRADED_ONLY);
        NumericalProducerTestAccess::enable(direct, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ExponentialIntegrationProfile direct_profile;
        {
            const ScopedExponentialIntegrationProfile scope(&direct_profile);
            check(direct.step(request));
        }
        ARIADNE_TESTING_EXPECT_EQUAL(direct_profile.measurement(ExponentialProfileStage::BaselineReference).calls, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(direct_profile.measurement(ExponentialProfileStage::RefinedReference).calls, 1u);
    }

    //! \brief Observe one exponential reference on a carried partition.
    void test_native_exponential_splitting() {
        using namespace Ariadne::IntegrationDetail;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const auto p = P::identity(chart, sweeper).get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(P({(p - sqr(p)) * (p + p - X(1u, dp))}));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(x)});
        const StepSizeType h(0.125_x), start(0.5_x);
        const ValidatedIntegrationRequest request(field, mapping, suggest(h), start);
        const auto fixed = NumericalProducerTestAccess::fixed_request(request);
        const auto halves = chart.split(0u);
        // The native trial ball itself depends on the tolerance. Find a
        // dyadic tolerance with a rejected root and two accepted leaves,
        // rather than deriving a new tolerance from a different trial ball.
        double selected = 0.0;
        for (double tolerance = 0.00390625; tolerance >= 0.0000002384185791015625; tolerance *= 0.5) {
            ExponentialSeriesIntegrator probe(StepMaximumError(tolerance), SpacialOrder(8u), TemporalOrder(8u));
            auto producer = NumericalProducerTestAccess::producer(probe);
            const auto candidate = producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
            if (!candidate) continue;
            const auto status = [&](const ExactBoxType& domain) {
                return native_parameter_proof_status(producer->certify(*candidate, domain), producer->maximum_error());
            };
            if (status(chart) != NativeParameterProofStatus::Certified &&
                status(halves.first) == NativeParameterProofStatus::Certified &&
                status(halves.second) == NativeParameterProofStatus::Certified) {
                selected = tolerance;
                break;
            }
        }
        ARIADNE_TESTING_REQUIRE(selected > 0.0);
        ExponentialSeriesIntegrator solver(StepMaximumError(selected), SpacialOrder(8u), TemporalOrder(8u));
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(fixed));
        const auto reduced = solver.step(request);
        ARIADNE_TESTING_PROVE(reduced.time_step() < h);
        NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto split = solver.step(fixed);
        ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), h);
        ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(split.evolve_model().domain(), chart);
        ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);
        const StepSizeType short_step(0.0009765625_x);
        const auto next = solver.step(ValidatedIntegrationRequest(field, split, suggest(short_step)));
        ARIADNE_TESTING_REQUIRE(next.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), short_step);
        ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), split.final_time());
        for (const X& sample : {X(0u, dp), X(0.125_x, dp), X(0.5_x, dp), X(0.875_x, dp), X(1u, dp)}) {
            const X initial = sample * (X(1u, dp) - sample) * (sample + sample - X(1u, dp));
            for (const StepSizeType& elapsed : {StepSizeType(0u), StepSizeType(0.0625_x), h}) {
                const X exact = initial / (X(1u, dp) - initial * X(elapsed, dp));
                for (const auto& section : split.reach_sections(start + elapsed))
                    ARIADNE_TESTING_PROVE(refines(exact, evaluate_scalar(section, sample)));
            }
            ARIADNE_TESTING_PROVE(refines(initial / (X(1u, dp) - initial * X(h, dp)),
                evaluate_scalar(split.evolve_model(), sample)));
            ARIADNE_TESTING_PROVE(refines(initial / (X(1u, dp) - initial * X(h + short_step, dp)),
                evaluate_scalar(next.evolve_model(), sample)));
        }
    }

    //! \brief Native MP spatial splitting for a nonlinear exponential residual certificate.
    //! \details Preserve the DP discriminator x'=x^2 on the odd cubic carried chart.
    //! The trial correction ball and reference accuracy depend on the target:
    //! search actual native dyadic tolerances, certifying every candidate at
    //! the same tolerance that will be used in the public transaction.
    void test_mp_native_exponential_splitting() {
        using namespace Ariadne::IntegrationDetail;
        using M = ValidatedVectorMultivariateTaylorFunctionModelMP;
        using B = FloatMPBounds;
        const ExactBoxType chart{{0.0_x, 1.0_x}};
        const auto halves = chart.split(0u);
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{sqr(x)});
        const StepSizeType h(0.125_x), start(0.5_x), short_step(0.0009765625_x);
        for (const auto precision : {MultiplePrecision(53_bits), MultiplePrecision(128_bits),
                                     MultiplePrecision(256_bits)}) {
            const Sweeper<FloatMP> sweeper = TrivialSweeper<FloatMP>(precision);
            const ValidatedFunctionPatchFactory factory(new ScaledFunctionPatchFactory<ValidatedTaylorModelMP>(sweeper));
            const auto coordinates = M::identity(chart, sweeper);
            const auto p = coordinates.get(0u);
            const M carried({(p-sqr(p))*(p+p-B(1u, precision))});
            const ValidatedVectorMultivariateFunctionPatch mapping(carried);
            const ValidatedIntegrationRequest request(field, mapping, suggest(h), start);
            const auto fixed = NumericalProducerTestAccess::fixed_request(request);
            ARIADNE_TESTING_PROVE(!request.inherited_parameter_partition().has_value());
            ExponentialSeriesIntegrator solver(StepMaximumError(1.0), SpacialOrder(8u), TemporalOrder(8u));
            solver.set_function_factory(factory);
            NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);

            // Match the DP search range [2^-22,2^-8], without converting the
            // chosen target, certificate or correction ball through DP.
            std::optional<FloatMP> selected;
            Dyadic tolerance(0.00390625_x);
            for (unsigned i = 0u; i != 15u; ++i, tolerance = hlf(tolerance)) {
                const FloatMP limit(tolerance, precision);
                auto producer = NumericalProducerTestAccess::producer(solver, limit);
                ARIADNE_TESTING_REQUIRE(producer != nullptr);
                ARIADNE_TESTING_EXPECT_EQUAL(producer->candidate_count(), 1u);
                const auto candidate = producer->generate(FixedNumericalRequest(fixed), 0u, std::nullopt);
                if (!candidate) continue;
                const auto status = [&](const ExactBoxType& domain) {
                    return native_parameter_proof_status(producer->certify(*candidate, domain),
                        producer->maximum_error(), producer->strict_maximum_error());
                };
                if (status(chart) != NativeParameterProofStatus::Certified &&
                    status(halves.first) == NativeParameterProofStatus::Certified &&
                    status(halves.second) == NativeParameterProofStatus::Certified) {
                    selected.emplace(limit);
                    break;
                }
            }
            ARIADNE_TESTING_REQUIRE(selected.has_value());
            const auto& limit = *selected;
            ARIADNE_TESTING_EXPECT_EQUAL(limit.precision(), precision);
            ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step_native(fixed, limit));
            const auto reduced = solver.step_native(request, limit);
            ARIADNE_TESTING_PROVE(reduced.time_step() > StepSizeType(0u));
            ARIADNE_TESTING_PROVE(reduced.time_step() < h);
            ARIADNE_TESTING_REQUIRE(reduced.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(reduced.parameter_partition()->maximum_depth(), 0u);

            NumericalProducerTestAccess::enable(solver, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
            const auto split = solver.step_native(fixed, limit);
            ARIADNE_TESTING_EXPECT_EQUAL(split.time_step(), h);
            ARIADNE_TESTING_REQUIRE(split.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
            const auto leaves = split.parameter_partition()->subdomains();
            ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
            ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);
            const auto next = solver.step_native(
                ValidatedIntegrationRequest(field, split, suggest(short_step)), limit);
            ARIADNE_TESTING_REQUIRE(next.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(next.time_step(), short_step);
            ARIADNE_TESTING_EXPECT_EQUAL(next.parameter_partition()->maximum_depth(), 0u);
            ARIADNE_TESTING_EXPECT_EQUAL(next.initial_time(), split.final_time());
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->subdomains()[0u], leaves[0u]);
            ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->subdomains()[1u], leaves[1u]);
            ARIADNE_TESTING_EXPECT_EQUAL(reduced.initial_time(), start);
            ARIADNE_TESTING_EXPECT_EQUAL(split.initial_time(), start);

            const auto verify_result = [&](const ValidatedIntegrationStep* result) {
                ARIADNE_TESTING_EXPECT_EQUAL(result->parameter_partition()->domain(), chart);
                ARIADNE_TESTING_EXPECT_EQUAL(result->native_evolve<FloatMP>()[0u].lower_bound().raw().precision(), precision);
                ARIADNE_TESTING_EXPECT_EQUAL(result->native_reach<FloatMP>()[0u].upper_bound().raw().precision(), precision);
                const auto check = [&](const ValidatedVectorMultivariateFunctionPatch& patch, const StepSizeType& time) {
                    const auto* native = dynamic_cast<const M*>(patch.raw_pointer());
                    ARIADNE_TESTING_REQUIRE(native != nullptr);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->precision(), precision);
                    ARIADNE_TESTING_EXPECT_EQUAL(native->domain(), chart);
                    for (const B& sample : {B(0u, precision), B(0.125_x, precision), B(0.5_x, precision),
                                            B(0.875_x, precision), B(1u, precision)}) {
                        const B initial = sample*(B(1u, precision)-sample)*(sample+sample-B(1u, precision));
                        const B exact = initial/(B(1u, precision)-initial*B(time-start, precision));
                        ARIADNE_TESTING_PROVE(refines(exact, (*native)(Vector<B>{sample})[0u]));
                    }
                };
                check(result->evolve_model(), result->final_time());
                for (const auto& time : {result->initial_time(),
                    result->initial_time()+hlf(result->time_step()), result->final_time()}) {
                    const auto sections = result->reach_sections(time);
                    ARIADNE_TESTING_REQUIRE(!sections.empty());
                    for (const auto& section : sections) check(section, time);
                }
            };
            verify_result(&reduced);
            verify_result(&split);
            verify_result(&next);

            // The original two leaves were necessary for the numerical
            // certificate. Both retaining policies must preserve them.
            const ValidatedIntegrationRequest inherited(field, split, suggest(short_step));
            ARIADNE_TESTING_REQUIRE(inherited.inherited_parameter_partition().has_value());
            const auto* original_endpoint = split.evolve_model().raw_pointer();
            for (const auto policy : {ParameterPartitionPolicy::STATIC,
                    ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY}) {
                const std::unique_ptr<IntegratorBase> branch(solver.clone());
                NumericalProducerTestAccess::enable(*branch, 1u, policy);
                const auto retained = branch->step_native(inherited, limit);
                ARIADNE_TESTING_EXPECT_EQUAL(retained.initial_time(), split.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(retained.time_step(), short_step);
                ARIADNE_TESTING_REQUIRE(retained.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(retained.parameter_partition()->maximum_depth(), 1u);
                const auto current = retained.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(current.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(current[0u], leaves[0u]);
                ARIADNE_TESTING_EXPECT_EQUAL(current[1u], leaves[1u]);
                verify_result(&retained);
                ARIADNE_TESTING_EXPECT_EQUAL(split.parameter_partition()->maximum_depth(), 1u);
                const auto original = split.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(original.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(original[0u], leaves[0u]);
                ARIADNE_TESTING_EXPECT_EQUAL(original[1u], leaves[1u]);
                ARIADNE_TESTING_PROVE(split.evolve_model().raw_pointer() == original_endpoint);
            }
            ARIADNE_TESTING_EXPECT_EQUAL(carried.model(0u).error().raw(), FloatMP(0u, precision));
        }
    }

    //! \brief Native multi-slab certification retains independent endpoint and time coverage.
    void test_native_exponential_multislab() {
        using namespace Ariadne::IntegrationDetail;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{-128 * x + sqr(x)});
        const ExactBoxType domain{{-0.015625_x, 0.015625_x}};
        const StepSizeType h(1u);
        ExponentialSeriesIntegrator solver(StepMaximumError(1e-4));
        NumericalProducerTestAccess::enable(solver, 0u, DEFAULT_PARAMETER_PARTITION_POLICY);
        const auto step = solver.step(NumericalProducerTestAccess::fixed_request(
            ValidatedIntegrationRequest(field, domain, suggest(h))));
        ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), h);
        ARIADNE_TESTING_PROVE(step.reach_models().size() > 1u);
        ARIADNE_TESTING_REQUIRE(step.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(step.parameter_partition()->maximum_depth(), 0u);
        for (const X& sample : {X(-0.015625_x, dp), X(0u, dp), X(0.015625_x, dp)}) {
            const X stiffness(128u, dp);
            for (const StepSizeType& elapsed : {StepSizeType(0u), StepSizeType(0.0078125_x), StepSizeType(0.5_x), h}) {
                const X decay = exp(-stiffness * X(elapsed, dp));
                const X exact = stiffness * sample * decay / (stiffness - sample * (X(1u, dp) - decay));
                for (const auto& section : step.reach_sections(elapsed))
                    ARIADNE_TESTING_PROVE(refines(exact, evaluate_scalar(section, sample)));
                if (elapsed == h) ARIADNE_TESTING_PROVE(refines(exact, evaluate_scalar(step.evolve_model(), sample)));
            }
        }
    }

    //! \brief Reject a step past blowup and reduce a maximum-step request.
    void test_adaptive_and_rejection() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const EffectiveVectorMultivariateFunction field = {sqr(x)};
        const ExactBoxType domain{
            {1, 1.125_x}
        };
        const StepSizeType duration(2u);
        const ExponentialSeriesIntegrator solver(StepMaximumError(1e-4));
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, solver.step(field, domain, duration));
        const auto result = solver.step(ValidatedIntegrationRequest(field, domain, suggest(duration)));
        ARIADNE_TESTING_PROVE(result.time_step() > StepSizeType(0u));
        ARIADNE_TESTING_PROVE(result.time_step() < StepSizeType(0.5_x));
        const X initial(1.125_x, dp);
        const X reference = initial / (X(1u, dp) - initial * X(result.time_step(), dp));
        const auto actual = evaluate_scalar(result.evolve_model(), initial);
        ARIADNE_TESTING_PROVE(actual.lower_raw() <= reference.lower_raw());
        ARIADNE_TESTING_PROVE(actual.upper_raw() >= reference.upper_raw());
        ARIADNE_TESTING_EXPECT_EXCEPTION(solver.step(field, domain, StepSizeType(0u)));
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_exponential_series_integrator");
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_directional_candidate);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_directional_flow_certificate);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_directional_chart_continuation);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_directional_chart_partition_rejection);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_directional_general_field);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_directional_chart_rejection);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_near_null_direction_edge_cases);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_reference_matrix_product);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_reference_matrix_roundoff);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_coefficient_matrix_graded_sweep);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_coefficient_matrix_graded_interval_tail);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_coefficient_matrix_block_action);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_coefficient_matrix_rejection);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_coefficient_matrix_overflow);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_normalized_temporal_polynomial);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_normalized_temporal_roundoff);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_normalized_temporal_nonfinite_rejection);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_normalized_temporal_high_degree);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_reference_profile);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_polynomial_forcing);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_stiff_forcing);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_nonrepresentable_slab_midpoints);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_nonlinear_stiff);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_vector_comparison_nonlinear);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_residual_refinement);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_dissipative_defect_localization);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_timed_parametric);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_timed_only);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_timed_continuation);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_adaptive_continuation);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_independent_carried_sweeping);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_graded_residual);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_graded_candidate_policy);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_graded_timed_parametric);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_native_candidate_selection);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_native_exponential_splitting);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_mp_native_exponential_splitting);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_native_exponential_multislab);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_adaptive_and_rejection);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_timed_underflow_and_bound_rejection);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_defect_order);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_multislab_reference_partition);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_nonfinite_step_rejection);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_request_contract_violations);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_output_compression_budget);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_local_accuracy_retuning);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_output_compression_flow);
    ARIADNE_TESTING_ADD_TEST(TestExponentialSeriesIntegrator, test_profile);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
