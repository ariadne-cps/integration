/***************************************************************************
 *            tests/step_orchestration_test_support.hpp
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

/** @file tests/step_orchestration_test_support.hpp
 *  @brief Shared alternative producer and correction fixtures for orchestration regressions.
 */

#ifndef ARIADNE_INTEGRATION_STEP_ORCHESTRATION_TEST_SUPPORT_HPP
#define ARIADNE_INTEGRATION_STEP_ORCHESTRATION_TEST_SUPPORT_HPP

#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include "native_parameter_test_support.hpp"
#include "../src/numerical_producer.hpp"
#include "integration/posterior_correction.hpp"

namespace Ariadne::Testing::NativeParameterSupport {

//! \brief A typed producer fixture that exercises the real common dispatch.
//! \details Synthetic candidates isolate the orchestration; this is not
//! qualification of an additional native numerical algorithm.
template<class CandidateType, class Generate, class Certify, class Assemble>
class AlternativeProducerFixture final : public IntegratorBase {
    Generate _generate;
    Certify _certify;
    Assemble _assemble;
    SizeType _count;
    ExactDouble _tolerance = ExactDouble(0.125);
  public:
    AlternativeProducerFixture(Generate generate, Certify certify, Assemble assemble, SizeType count)
        : _generate(std::move(generate)), _certify(std::move(certify)), _assemble(std::move(assemble)), _count(count) {
        IntegrationDetail::NumericalProducerTestAccess::enable(*this, 1u, DEFAULT_PARAMETER_PARTITION_POLICY);
    }
    AlternativeProducerFixture* clone() const override { return new AlternativeProducerFixture(*this); }
    OutputStream& _write(OutputStream& os) const override { return os << "AlternativeProducerFixture"; }
  protected:
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override {
        return LocalAccuracySettings{_tolerance, TrivialSweeper<FloatDP>(dp)};
    }
    Void _apply_local_accuracy(const std::optional<ExactDouble>& tolerance,
                               const std::optional<Sweeper<FloatDP>>& sweeper) override {
        if (sweeper) throw std::logic_error("Unexpected fixture sweep retuning");
        if (tolerance) _tolerance = *tolerance;
    }
    std::unique_ptr<IntegrationDetail::NumericalProducer> _numerical_producer() const override {
        using namespace IntegrationDetail;
        // A tolerance-dependent fixture can produce different certified
        // arithmetic on the actual retuned clone, not on a call counter.
        if constexpr (std::is_invocable_v<Generate&, const FixedNumericalRequest&, const FloatDP&>) {
            auto configured_generate = [operation = _generate, tolerance = FloatDP(_tolerance, dp)]
                                       (const FixedNumericalRequest& request) mutable {
                return operation(request, tolerance);
            };
            return make_numerical_producer<CandidateType, SizeType>(
                StepSizeType(0.0625_x), FloatDP(_tolerance, dp), SizeType(1u),
                std::move(configured_generate), _certify, _assemble, _count);
        } else {
            return make_numerical_producer<CandidateType, SizeType>(
                StepSizeType(0.0625_x), FloatDP(_tolerance, dp), SizeType(1u),
                _generate, _certify, _assemble, _count);
        }
    }
    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest&) const override {
        throw std::logic_error("Alternative producer test must use common acceptance");
    }
};

//! \brief One global constant-in-time candidate p(a,t)=a for the exact
//! equation x'=a(1-a), x(0)=a, a in [0,1].
//! \details The polynomial is not declared to be the solution. The actual
//! correction operator is T(e)(t)=t*a(1-a); its state Lipschitz constant is
//! zero and its defect is bounded using the shared residual patch on each
//! parameter subdomain. The existing posterior correction theorem is used
//! in this test, not built into the common adaptation algorithm.
struct Candidate {
    StepSizeType duration;
    ValidatedVectorMultivariateFunctionPatch point;
    ValidatedVectorMultivariateFunctionPatch residual;

    const StepSizeType& time_step() const { return duration; }
    const ValidatedVectorMultivariateFunctionPatch& splitting_map() const { return point; }
};

inline Candidate make_candidate(const StepSizeType& duration, const ExactBoxType& chart) {
    const auto coordinates = NativeParameterTestDPModel::identity(chart, TrivialSweeper<FloatDP>(dp));
    const auto parameter = coordinates.get(0u);
    return {duration, ValidatedVectorMultivariateFunctionPatch(NativeParameterTestDPModel({parameter})),
            ValidatedVectorMultivariateFunctionPatch(NativeParameterTestDPModel({parameter - sqr(parameter)}))};
}

//! \brief Real numerical local error proof before assigning a uniform radius.
inline std::optional<FloatDP> certify_correction(const Candidate& candidate, const ExactBoxType& leaf_domain) {
    const UpperBoxType residual_range(candidate.residual.range(leaf_domain, BoundingMethod::Bernstein, 0u));
    const FloatDP defect = (NativeParameterTestDPBounds(candidate.time_step(), dp) * NativeParameterTestDPBounds(mag(residual_range[0u]).raw())).upper_raw();
    const PosteriorCorrectionBounds bounds{defect, FloatDP(0u, dp)};
    return certify_contractive_correction({{bounds, bounds}}, FloatDP(0.1875_x, dp));
}

} // namespace Ariadne::Testing::NativeParameterSupport

#endif
