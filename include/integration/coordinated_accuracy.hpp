/***************************************************************************
 *            integration/coordinated_accuracy.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file integration/coordinated_accuracy.hpp
 *  @brief Public numerical accuracy configuration and typed failure.
 */
#ifndef ARIADNE_COORDINATED_ACCURACY_HPP
#define ARIADNE_COORDINATED_ACCURACY_HPP

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "integration/integrator_interface.hpp"
#include "numeric/dyadic.hpp"
#include "numeric/floatdp.hpp"

namespace Ariadne {

//! \brief Distinguish an exhausted local allowance from a failed Horner trial.
enum class CompositionAccuracyFailure { LocalError,
                                        HornerError,
                                        PhysicalError };

//! \brief Coordinate system of the failed output, not of its input domain.
enum class CompositionAccuracyCoordinates { Native,
                                            Physical };

//! \brief A requested scalar allowance cannot be met without changing the candidate.
class CompositionAccuracyExceeded : public std::runtime_error {
    CompositionAccuracyFailure _reason;
    std::size_t _output;
    CompositionAccuracyCoordinates _coordinates;

  public:
    //! \brief Identify the rejected output and its coordinate system.
    CompositionAccuracyExceeded(CompositionAccuracyFailure reason, std::size_t output,
                                CompositionAccuracyCoordinates coordinates = CompositionAccuracyCoordinates::Native)
        : std::runtime_error(std::string(reason == CompositionAccuracyFailure::LocalError
                                             ? "Local scalar accuracy budget exceeded at output "
                                         : reason == CompositionAccuracyFailure::HornerError
                                             ? "Horner accuracy budget exceeded at output "
                                             : "Fresh physical accuracy budget exceeded at output ") +
                             std::to_string(output)),
          _reason(reason), _output(output), _coordinates(coordinates) {}

    //! \brief Cause of the accuracy rejection.
    CompositionAccuracyFailure reason() const { return _reason; }
    //! \brief Zero-based output index in coordinates().
    std::size_t output() const { return _output; }
    //! \brief Coordinate system of output(), not the input chart.
    CompositionAccuracyCoordinates coordinates() const { return _coordinates; }
};

//! \brief Independent total scalar allowances for the two parallel branches.
//! \details An absent vector disables the additional scalar accuracy
//! constraint for that branch, not its validated enclosure. Every controlled
//! reach slab receives the same reach target vector, but allocates its own
//! certified local radii. Neither branch spends the other's allowance.
template<class Raw>
struct TypedCoordinatedAccuracyTargets {
    std::optional<std::vector<Raw>> reach;    //!< Physical row targets for each reach slab.
    std::optional<std::vector<Raw>> endpoint; //!< Independent physical endpoint row targets.
};

using CoordinatedAccuracyTargets = TypedCoordinatedAccuracyTargets<FloatDP>;

//! \brief Independent native local error allowance and bounded retuning.
//! \details The maximum error is a uniform bound on each actual native
//! reach/endpoint scalar radius, not merely a requested solver tolerance.
//! The positive tolerance proposal may reserve part of a controlled
//! branch's total budget for composition. Zero branch targets remain
//! valid constraints but are not passed as zero native tolerances.
template<class Raw>
struct TypedCoordinatedLocalAccuracyConfiguration {
    Raw maximum_error;
    unsigned retry_limit = 2u;
    bool predict = true;
    //! \brief Absent divisor retains the native initial sweep parameter (subject to accepted history).
    std::optional<unsigned> initial_sweep_divisor = 1024u;
    //! \brief Permit bounded relaxation after an accepted step with adequate margin.
    bool recover = false;
};

using CoordinatedLocalAccuracyConfiguration = TypedCoordinatedLocalAccuracyConfiguration<FloatDP>;

//! \brief Optional duration proposal configuration for one continuation.
//! \details The hard cap and growth interval have the same meaning as
//! AdaptiveStepProposal. A prescribed-duration request bypasses this
//! heuristic and does not update its history.
struct CoordinatedDurationConfiguration {
    StepSizeType cap;
    unsigned growth_interval = 4u;
};

//! \brief Numerical configuration, independent of any trajectory history.
//! \details An absent target leaves that branch's native validated
//! composition unchanged, including the legacy affine physical-local
//! radius guard if affine. For a branch with a physical target, the
//! coordinated fresh-error certificate replaces that intermediate guard;
//! the independent native local allowance still applies if configured.
//! An absent duration configuration preserves the original dispatched
//! maximum. No configuration is an error certificate.
template<class Raw>
struct TypedCoordinatedAccuracyConfiguration {
    TypedCoordinatedAccuracyTargets<Raw> targets;
    unsigned retry_limit = 0u;
    bool predict_thresholds = false;
    std::optional<CoordinatedDurationConfiguration> duration;
    std::optional<TypedCoordinatedLocalAccuracyConfiguration<Raw>> local = std::nullopt;
    //! \brief Opt in to native prediction on exactly compatible affine frames.
    bool predict_compatible_affine = false;
    //! \brief Reuse only a uniform solver tolerance across affine orientations.
    //! \details Never transfer native Horner columns or sweep proposals on
    //! this basis. Every candidate must pass the same independent certificates.
    bool predict_affine_scalar = false;
};

using CoordinatedAccuracyConfiguration = TypedCoordinatedAccuracyConfiguration<FloatDP>;

} // namespace Ariadne

#endif
