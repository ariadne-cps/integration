/***************************************************************************
 *            tests/native_proof_test_fixture.hpp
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

/** @file tests/native_proof_test_fixture.hpp
 *  @brief Shared test fixture for native proof operations through normal numerical dispatch.
 */

#ifndef ARIADNE_INTEGRATION_NATIVE_PROOF_TEST_FIXTURE_HPP
#define ARIADNE_INTEGRATION_NATIVE_PROOF_TEST_FIXTURE_HPP

#include <optional>
#include <utility>
#include "ariadne-integration.hpp"
#include "../src/native_parameter_step.hpp"

namespace Ariadne::Testing::NativeParameterSupport {

//! \brief Test producer using the ordinary numerical virtual interface.
//! \details Supply the existing native proof operations at their normal
//! numerical boundary, not by inserting a program into a request or
//! bypassing the actual IntegratorBase dispatch. This fixture deliberately
//! does not claim that every concrete production method already exposes
//! these operations separately from its validated result.
template<class Prepare, class Certify, class Assemble>
class NativeProofFixture final : public IntegratorBase {
    StepSizeType _minimum;
    Prepare _prepare;
    Certify _certify;
    Assemble _assemble;
    std::optional<ExactDouble> _maximum_error;

  public:
    NativeProofFixture(const StepSizeType& minimum, SizeType depth,
                       ParameterPartitionPolicy policy, Prepare prepare,
                       Certify certify, Assemble assemble,
                       std::optional<ExactDouble> maximum_error = std::nullopt)
        : _minimum(minimum), _prepare(std::move(prepare)),
          _certify(std::move(certify)), _assemble(std::move(assemble)),
          _maximum_error(maximum_error) {
        this->_set_numerical_partition_policy(depth, policy);
    }
    NativeProofFixture* clone() const override { return new NativeProofFixture(*this); }
    OutputStream& _write(OutputStream& os) const override { return os << "NativeProofFixture"; }

  protected:
    std::optional<LocalAccuracySettings> _local_accuracy_settings() const override {
        if (!_maximum_error.has_value()) return std::nullopt;
        return LocalAccuracySettings{_maximum_error, TrivialSweeper<FloatDP>(dp)};
    }

    ValidatedIntegrationStep _unconditioned_step(const ValidatedIntegrationRequest& request) const override {
        const auto chart = request.has_initial_mapping()
            ? request.initial_mapping().domain()
            : product(request.initial(), request.constant_parameter_domain());
        return this->_certify_native_function(request, chart, _minimum, _prepare, _certify, _assemble);
    }
};

} // namespace Ariadne::Testing::NativeParameterSupport

#endif
