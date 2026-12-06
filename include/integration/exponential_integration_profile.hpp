/***************************************************************************
 *            integration/exponential_integration_profile.hpp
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

/** @file integration/exponential_integration_profile.hpp
 *  @brief Opt-in thread-local timing of exponential integration operations.
 */
#ifndef ARIADNE_EXPONENTIAL_INTEGRATION_PROFILE_HPP
#define ARIADNE_EXPONENTIAL_INTEGRATION_PROFILE_HPP

#include <array>
#include <chrono>
#include <cstddef>

namespace Ariadne {

//! \brief Inclusive, potentially nested operation categories.
enum class ExponentialProfileStage : std::size_t {
    AttemptAccepted,
    AttemptRejected,
    Linearization,
    ConstantForcing,
    GradedForcing,
    InterpolatedForcing,
    BaselineReference,
    RefinedReference,
    BaselineCertified,
    BaselineUncertified,
    RefinedCertified,
    RefinedUncertified,
    MatrixPhi,
    SlabAccepted,
    SlabRejected,
    ResidualJacobian,
    Defect,
    Semigroup,
    Correction,
    DefectPreparation,
    DefectFieldComposition,
    DefectLinearProduct,
    DefectForcing,
    DefectRange,
    OutputCompression,
    ReferenceTemporalAssembly,
    ReferenceSection,
    ReferenceRecurrence,
    ReferenceRecurrenceWeights,
    ReferenceRecurrenceProduct,
    ComparisonSlabCertified,
    ComparisonSlabUncertified,
    DirectionalSlabCertified,
    DirectionalSlabUncertified,
    DirectionalStepCertified,
    DirectionalOutputImproved,
    Count
};

//! \brief Invocation count and cumulative inclusive wall-clock seconds.
struct ExponentialProfileMeasurement {
    std::size_t calls = 0u;
    double seconds = 0.0;
};

//! \brief Caller-owned collection; do not share a mutable collection between threads.
struct ExponentialIntegrationProfile {
    static constexpr std::size_t stage_count = static_cast<std::size_t>(ExponentialProfileStage::Count);
    std::array<ExponentialProfileMeasurement,stage_count> measurements{};
    const ExponentialProfileMeasurement& measurement(ExponentialProfileStage stage) const noexcept {
        return measurements[static_cast<std::size_t>(stage)];
    }
};

//! \brief Install a collection on the calling thread, restoring any enclosing scope.
//! \details Null disables instrumentation inside this scope. Without an active
//! collection no timer reads the clock. No persistent solver state or logging.
class ScopedExponentialIntegrationProfile {
    inline static thread_local ExponentialIntegrationProfile* _active = nullptr;
    ExponentialIntegrationProfile* _previous;
  public:
    explicit ScopedExponentialIntegrationProfile(ExponentialIntegrationProfile* collection) noexcept
        : _previous(_active) { _active = collection; }
    ~ScopedExponentialIntegrationProfile() { _active = _previous; }
    ScopedExponentialIntegrationProfile(const ScopedExponentialIntegrationProfile&) = delete;
    ScopedExponentialIntegrationProfile& operator=(const ScopedExponentialIntegrationProfile&) = delete;
    static ExponentialIntegrationProfile* current() noexcept { return _active; }
};

namespace IntegrationDetail {

//! \brief Exception-safe inclusive timer; classify outcomes before normal return.
class ExponentialProfileTimer {
    using Clock = std::chrono::steady_clock;
    ExponentialIntegrationProfile* _collection;
    ExponentialProfileStage _stage;
    Clock::time_point _start{};
  public:
    explicit ExponentialProfileTimer(ExponentialProfileStage stage) noexcept
        : _collection(ScopedExponentialIntegrationProfile::current()), _stage(stage) {
        if (_collection != nullptr) { _start = Clock::now(); }
    }
    ~ExponentialProfileTimer() {
        if (_collection != nullptr) {
            auto& record = _collection->measurements[static_cast<std::size_t>(_stage)];
            ++record.calls;
            record.seconds += std::chrono::duration<double>(Clock::now()-_start).count();
        }
    }
    ExponentialProfileTimer(const ExponentialProfileTimer&) = delete;
    ExponentialProfileTimer& operator=(const ExponentialProfileTimer&) = delete;
    void classify(ExponentialProfileStage stage) noexcept { _stage = stage; }
};

} // namespace IntegrationDetail
} // namespace Ariadne

#endif // ARIADNE_EXPONENTIAL_INTEGRATION_PROFILE_HPP
