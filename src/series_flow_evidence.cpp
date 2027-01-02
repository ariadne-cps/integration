/***************************************************************************
 *            series_flow_evidence.cpp
 *
 *  Copyright  2006-20  Pieter Collins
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

/** @file src/series_flow_evidence.cpp
 *  @brief Shared Taylor series recurrences and evidence.
 */

#include "integration/integrator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#include "affine_step_profile.hpp"
#include "bounding_search_context.hpp"
#include "algebra/algebra.hpp"
#include "algebra/differential.hpp"
#include "algebra/expansion.inl.hpp"
#include "algebra/matrix.hpp"
#include "algebra/polynomial.hpp"
#include "algebra/sweeper.hpp"
#include "algebra/vector.hpp"
#include "function/formula.hpp"
#include "function/function.hpp"
#include "function/function_model.hpp"
#include "function/function_patch.hpp"
#include "function/functional.hpp"
#include "function/scaling.hpp"
#include "function/taylor_function.hpp"
#include "function/taylor_model.hpp"
#include "series_flow_evidence.hpp"
#include "flow_box_arithmetic.hpp"
#include "ordinary_additive_producer.hpp"
#include "numerical_producer.hpp"
#include "native_flow_chart.hpp"
#include "integration/bounder.hpp"
#include "integration/validated_integration_request.hpp"
#include "interval/interval.hpp"
#include "numeric/numeric.hpp"
#include "sweeping_step_profile.hpp"
#include "utility/container.hpp"
#include "utility/stopwatch.hpp"
#include "utility/tuple.hpp"
#include "algebra/graded.hpp"
#include "function/procedure.hpp"

namespace Ariadne {

// The DP specialization is supplied by the pinned Function library.
// The MP specialization is instantiated in native_graded_procedure.cpp.
extern template Void _execute(List<Graded<Differential<FloatDPBounds>>>&,
    const List<ProcedureInstruction>&, const List<ValidatedNumber>&,
    const Vector<Graded<Differential<FloatDPBounds>>>&);
extern template Void _execute(List<Graded<Differential<FloatMPBounds>>>&,
    const List<ProcedureInstruction>&, const List<ValidatedNumber>&,
    const Vector<Graded<Differential<FloatMPBounds>>>&);

using FlowStepTaylorModelType = ValidatedVectorMultivariateTaylorFunctionModelDP;

template<class X, class A>
static Void compute_procedure(const Vector<Procedure<X>>& p, Vector<Graded<A>>& r, List<Graded<A>>& t, const Vector<Graded<A>>& a) {
    execute(t, p, a);
    r = Vector<Graded<A>>(p._results.size(), [&t, &p](SizeType i) { return t[p._results[i]]; }, a.element_characteristics());
}

typedef Procedure<ValidatedNumber> ValidatedProcedure;
typedef Differential<FloatDPBounds> ValidatedDifferential;
typedef Graded<ValidatedDifferential> GradedValidatedDifferential;
typedef FloatDPBounds ValidatedNumericType;
Bool operator<(const MultiIndex& a1, const MultiIndex& a2);


namespace {

ExactIntervalType forwards_backwards_time_domain(ExactIntervalType domt) {
    Dyadic t0(domt.lower_bound());
    Dyadic tf(domt.upper_bound());
    return ExactIntervalType(t0 - (tf - t0), tf);
}

template<class F>
GradedValidatedDifferential flow(const F& f, const ExactIntervalType& c, DegreeType so, DegreeType to) {
    ValidatedDifferential x = make_differential_variable(1u, so, cast_singleton(c), 0u);
    GradedValidatedDifferential y = make_graded(x);
    GradedValidatedDifferential t = create_graded(x);

    for (DegreeType n = 0; n != to; ++n) {
        t = f(y);
        y = antidifferential(t);
    }

    return y;
}

template<class X>
Void append_join(Expansion<MultiIndex, X>& e, const MultiIndex& a1, const DegreeType a2, const X& c) {
    MultiIndex a(a1.size() + 1);
    for (SizeType i = 0; i != a1.size(); ++i) {
        a[i] = a1[i];
    }
    a[a1.size()] = a2;
    e.append(a, c);
}

template<class X>
Void graded_flow_init(const Vector<ValidatedProcedure>& f,
                      Vector<Graded<Differential<X>>>& fy, List<Graded<Differential<X>>>& tmp,
                      Vector<Graded<Differential<X>>>& yta,
                      const Vector<X>& x, const X& t0, const Vector<X>& a,
                      DegreeType so, DegreeType) {
    const SizeType xs = x.size();
    const SizeType as = a.size();
    const SizeType ress = f.result_size();
    const SizeType tmps = f.temporaries_size();
    const SizeType args = f.argument_size();

    // The flow entry points validate state, time and parameter dimensions.
    const bool is_autonomous = (args == xs + as);

    CharacteristicsType<Differential<X>> prs(xs + as, so, x.element_characteristics());
    Graded<Differential<X>> null(prs);
    Graded<Differential<X>> zero_differential(0u, prs);
    fy = Vector<Graded<Differential<X>>>(ress, null);
    tmp = List<Graded<Differential<X>>>(tmps, null);
    yta = Vector<Graded<Differential<X>>>(args, zero_differential);
    for (SizeType i = 0; i != xs; ++i) {
        yta[i] = Graded<Differential<X>>(Differential<X>::variable(xs + as, so, x[i], i));
    }
    if (is_autonomous) {
        for (SizeType i = 0; i != as; ++i) {
            yta[xs + i] = Graded<Differential<X>>(Differential<X>::variable(xs + as, so, a[i], xs + i));
        }
    } else {
        yta[xs] = Graded<Differential<X>>(Differential<X>::constant(xs + as, so, t0));
        for (SizeType i = 0; i != as; ++i) {
            yta[xs + 1u + i] = Graded<Differential<X>>(Differential<X>::variable(xs + as, so, a[i], xs + i));
        }
    }
}

template<class X>
Void graded_flow_iterate(const Vector<ValidatedProcedure>& p,
                         Vector<Graded<Differential<X>>>& fy, List<Graded<Differential<X>>>& tmp, Vector<Graded<Differential<X>>>& yta) {
    const bool is_autonomous = (p.argument_size() == yta[0][0].argument_size());
    const SizeType n = p.result_size();

    Differential<X> z = nul(yta[0][0]);

    Ariadne::compute_procedure(p, fy, tmp, yta);

    for (SizeType i = 0; i != n; ++i) {
        yta[i] = antidifferential(fy[i]);
    }

    if (is_autonomous) {
        for (SizeType i = n; i != yta.size(); ++i) {
            yta[i].append(z);
        }
    } else {
        Graded<Differential<X>>& t = yta[n];
        if (t.degree() == 0) {
            t.append(z + 1);
        } else {
            t.append(z);
        }
        for (SizeType i = n + 1u; i != yta.size(); ++i) {
            yta[i].append(z);
        }
    }
}

template<class X>
Vector<Graded<Differential<X>>>
    graded_flow_differential(const Vector<Graded<Differential<X>>>& dphic, const Vector<Graded<Differential<X>>>& dphib,
                             DegreeType so, DegreeType to) {
    const SizeType rs = dphic.size();
    const SizeType as = dphic[0][0].argument_size();
    auto z = dphic[0][0].zero_coefficient();

    Vector<Graded<Differential<X>>> gdphi(rs, Graded<Differential<X>>(List<Differential<X>>(to + 1u, Differential<X>(as, so, z))));
    for (SizeType i = 0; i != rs; ++i) {
        for (DegreeType j = 0; j != to; ++j) {
            for (typename Differential<X>::ConstIterator iter = dphic[i][j].begin(); iter != dphic[i][j].end(); ++iter) {
                if (iter->index().degree() < so) {
                    gdphi[i][j].expansion().append(iter->index(), iter->coefficient());
                }
            }
            for (typename Differential<X>::ConstIterator iter = dphib[i][j].begin(); iter != dphib[i][j].end(); ++iter) {
                if (iter->index().degree() == so) {
                    gdphi[i][j].expansion().append(iter->index(), iter->coefficient());
                }
            }
        }
        DegreeType j = to;
        for (typename Differential<X>::ConstIterator iter = dphib[i][j].begin(); iter != dphib[i][j].end(); ++iter) {
            gdphi[i][j].expansion().append(iter->index(), iter->coefficient());
        }
    }

    return gdphi;
}

template<class X>
Vector<Differential<X>>
    differential(const Vector<Graded<Differential<X>>>& gdphi, SizeType gind,
                 DegreeType so, DegreeType to) {
    SizeType rs = gdphi.size();
    SizeType as = gdphi[0][0].argument_size();
    auto z = gdphi[0][0].zero_coefficient();

    Vector<Differential<X>> dphi(rs, as + 1u, so + to, z);
    MultiIndex a(as + 1u);
    for (SizeType i = 0; i != rs; ++i) {
        Expansion<MultiIndex, X>& component = dphi[i].expansion();
        for (DegreeType j = 0; j <= to; ++j) {
            a[gind] = j;
            const Expansion<MultiIndex, X>& expansion = gdphi[i][j].expansion();
            for (auto term: expansion) {
                for (SizeType k = 0; k != gind; ++k) {
                    a[k] = term.index()[k];
                }
                for (SizeType k = gind; k != as; ++k) {
                    a[k + 1u] = term.index()[k];
                }
                component.append(a, term.coefficient());
            }
        }
    }
    return dphi;
}

template<class X>
Vector<Differential<X>>
    flow_differential(const Vector<Graded<Differential<X>>>& dphic, const Vector<Graded<Differential<X>>>& dphib,
                      DegreeType so, DegreeType to) {
    Vector<Graded<Differential<X>>> gdphi = graded_flow_differential(dphic, dphib, so, to);
    return differential(gdphi, dphic.size(), so, to);
}

namespace {

// The native model builder and the pre-uniform error proof must consume
// exactly the same scaled interval coefficients, in the same order.
template<class X, class Visit>
void visit_series_terms(const Differential<X>& scaled, Visit&& visit) {
    for (const auto& term : scaled) visit(term.index(), term.coefficient());
}

template<class FLT, class Visit>
void visit_classical_series_terms(const Differential<Bounds<FLT>>& centre,
                                  const Differential<Bounds<FLT>>& ranges,
                                  DegreeType truncation_degree, Visit&& visit) {
    for (auto iter = centre.begin(); iter != centre.end() && iter->index().degree() < truncation_degree; ++iter) {
        visit(iter->index(), iter->coefficient());
    }
    // Preserve the native selection rule and order, including explicit zeros.
    if (ranges.expansion().back().index().degree() >= truncation_degree) {
        auto iter = ranges.begin();
        while (iter->index().degree() < truncation_degree) ++iter;
        for (; iter != ranges.end(); ++iter) visit(iter->index(), iter->coefficient());
    }
}

template<class X>
auto scaled_graded_series_derivatives(const Vector<Differential<X>>& df,
                                      const ExactBoxType& domain) {
    const auto truncation_degree = df.degree();
    const auto precision = df.zero_element().zero_coefficient().precision();
    const auto scaling = scale(Differential<X>::variables(
        truncation_degree, Vector<X>(domain.dimension(), precision)), domain);
    // Degree-zero differentials are constant under scaling.
    return truncation_degree == 0u ? df : compose(df, scaling);
}

template<class FLT>
auto scaled_classical_series_derivatives(const ExactBoxType& domain,
    const Vector<Differential<Bounds<FLT>>>& centre,
    const Vector<Differential<Bounds<FLT>>>& ranges) {
    using X = Bounds<FLT>;
    const auto truncation_degree = ranges.degree();
    const X zero_coefficient = ranges.zero_element().zero_coefficient();
    const auto scaling = Vector<Differential<X>>(ranges.argument_size(), [&](SizeType i) {
        return Differential<X>::variable(ranges.argument_size(), truncation_degree, zero_coefficient, i) * rad(domain[i]);
    });
    auto scaled_centre = compose(centre, scaling);
    auto scaled_ranges = compose(ranges, scaling);
    return std::make_pair(std::move(scaled_centre), std::move(scaled_ranges));
}

struct IgnoreSeriesCoefficient {
    template<class Index, class Coefficient>
    void operator()(SizeType, const Index&, const Coefficient&) const {}
};

// Capture only on request, and only from the actual assembly stream.
// The ordinary branch instantiates a no-op observer, with no evidence
// allocation or second scaling/recurrence.
template<class Make>
FlowStepTaylorModelType assemble_series_observed(
    const ExactBoxType& domain, SizeType result_size,
    std::optional<IntegrationDetail::SeriesAssemblyEvidence>* output, Make&& make) {
    if (output == nullptr) return make(IgnoreSeriesCoefficient{});
    output->reset();
    IntegrationDetail::SeriesCoefficientEvidence coefficients{domain, {}};
    coefficients.coefficients.resize(result_size);
    auto model = make([&](SizeType i, const auto& index, const FloatDPBounds& coefficient) {
        coefficients.coefficients[i].emplace_back(MultiIndex(index), coefficient);
    });
    auto point = model;
    for (SizeType i = 0u; i != point.result_size(); ++i) point.model(i).set_error(0u);
    output->emplace(IntegrationDetail::SeriesAssemblyEvidence{std::move(coefficients), std::move(point)});
    return model;
}

} // namespace

template<class FLT, class Observe = IgnoreSeriesCoefficient>
ValidatedVectorMultivariateTaylorFunctionModel<FLT> make_taylor_function_model(const Vector<Differential<Bounds<FLT>>>& df,
    const ExactBoxType& dom, Sweeper<FLT> swp, Observe observe = {}) {
    // Flow differentials and their joined domain are constructed with the same arguments.
    const SizeType rs = df.size();
    ValidatedVectorMultivariateTaylorFunctionModel<FLT> tf(rs, dom, swp);
    const auto dfs = scaled_graded_series_derivatives(df, dom);

    for (SizeType i = 0; i != rs; ++i) {
        ValidatedTaylorModel<FLT>& model = tf.model(i);
        Expansion<MultiIndex, FLT>& expansion = model.expansion();
        Error<FLT>& error = model.error();
        error = 0u;
        expansion.reserve(dfs[i].expansion().number_of_nonzeros());

        visit_series_terms(dfs[i], [&](const auto& index, const auto& coefficient) {
            const MultiIndex a(index);
            const Bounds<FLT> coef(coefficient);
            observe(i, a, coef);
            FLT x = coef.value();
            error += coef.error();
            expansion.append(a, x);
        });
        model.cleanup();
    }
    return tf;
}

FlowStepTaylorModelType flow_function(const Vector<Differential<FloatBounds<DP>>>& dphi,
    const ExactBoxType& domx, const ExactIntervalType& domt, const ExactBoxType& doma,
    Sweeper<FloatDP> swp, std::optional<IntegrationDetail::SeriesAssemblyEvidence>* evidence = nullptr) {
    IntegrationDetail::AffineProfileTimer affine_timer(IntegrationDetail::AffineProfileStage::FlowAssembly);
    StepSizeType t = static_cast<StepSizeType>(domt.lower_bound());
    StepSizeType h = static_cast<StepSizeType>(domt.upper_bound()) - t;
    ExactIntervalType wdt(t - h, t + h);
    const auto domain = join(domx, wdt, doma);

    FlowStepTaylorModelType wide_model = assemble_series_observed(domain, dphi.size(), evidence,
        [&](const auto& observe) { return make_taylor_function_model(dphi, domain, swp, observe); });

    FlowStepTaylorModelType result =
        restriction(wide_model, join(domx, domt, doma));

    return result;
}

// Evaluator for an affine-preconditioned vector field which keeps
// the original physical Procedure intact.  Instead of first constructing the
// dense local function g(y)=A^{-1}f(c+Ay), transform the graded arguments to
// physical coordinates, evaluate the original sparse Procedure, and transform
// only its result back to local coordinates for the configured fixed-order SERIES capability.
template<class Raw>
Void graded_flow_iterate_affine_procedure(
    const Vector<ValidatedProcedure>& physical_p,
    const Vector<Raw>& centre,
    const Matrix<Raw>& A,
    const Matrix<Bounds<Raw>>& inverse_A,
    Vector<Graded<Differential<Bounds<Raw>>>>& local_fy,
    Vector<Graded<Differential<Bounds<Raw>>>>& physical_fy,
    List<Graded<Differential<Bounds<Raw>>>>& physical_tmp,
    Vector<Graded<Differential<Bounds<Raw>>>>& local_yta,
    const Vector<Bounds<Raw>>* direct_physical_values) {
    const SizeType n = physical_p.result_size();
    // graded_flow_init retains the original state/time/parameter signature.
    // Only the first n arguments and the n outputs are transformed.
    const SizeType spatial_arguments = local_yta[0u][0u].argument_size();
    const bool is_autonomous = physical_p.argument_size() == spatial_arguments;

    Vector<Graded<Differential<Bounds<Raw>>>> physical_yta(local_yta);

    // Build c+A*y coefficient by coefficient.  Doing this directly on the
    // Differential coefficients preserves the affine dependence instead of
    // compiling it into a denser Procedure in the rotated variables.
    for (SizeType i = 0u; i != n; ++i) {
        for (SizeType k = 0u; k != local_yta[i].size(); ++k) {
            Differential<Bounds<Raw>> d = nul(local_yta[0u][k]);
            if (k == 0u && direct_physical_values != nullptr) {
                // Keep the already validated physical flow-box value instead
                // of interval-mapping the local axis-aligned box back through
                // A.  Retain the local-coordinate gradient A so only the
                // zero-order box wrapping is avoided.
                Covector<Bounds<Raw>> gradient(spatial_arguments, Bounds<Raw>(0u, centre[0u].precision()));
                for (SizeType j = 0u; j != n; ++j) {
                    gradient[j] = Bounds<Raw>(A[i][j]);
                }
                d = Differential<Bounds<Raw>>::affine(
                    spatial_arguments, d.degree(), (*direct_physical_values)[i], gradient);
            } else {
                if (k == 0u) {
                    d += Bounds<Raw>(centre[i]);
                }
                for (SizeType j = 0u; j != n; ++j) {
                    d += local_yta[j][k] * Bounds<Raw>(A[i][j]);
                }
            }
            physical_yta[i][k] = d;
        }
    }

    Ariadne::compute_procedure(
        physical_p, physical_fy, physical_tmp, physical_yta);

    // Transform only the current temporal coefficient of f back with A^{-1}.
    // local_fy stores the previous temporal coefficients and receives one new
    // coefficient on each call, exactly like compute_procedure does in the
    // ordinary graded iterator.
    for (SizeType i = 0u; i != n; ++i) {
        Differential<Bounds<Raw>> gi = nul(physical_fy[0u].back());
        for (SizeType j = 0u; j != n; ++j) {
            gi += physical_fy[j].back() * inverse_A[i][j];
        }
        local_fy[i].append(gi);
    }

    for (SizeType i = 0u; i != n; ++i) {
        local_yta[i] = antidifferential(local_fy[i]);
    }

    // Match the ordinary graded recurrence: time advances with derivative
    // one; parameters retain their original spatial differential variables.
    const auto z = nul(local_yta[0u][0u]);
    SizeType parameter_begin = n;
    if (!is_autonomous) {
        auto& t = local_yta[n];
        if (t.degree() == 0u) {
            t.append(z + 1);
        } else {
            t.append(z);
        }
        ++parameter_begin;
    }
    for (SizeType i = parameter_begin; i != local_yta.size(); ++i) {
        local_yta[i].append(z);
    }
}

} // namespace



namespace {

//! \brief Evaluate exactly one graded branch using the existing recurrence.
//! \details The iteration callable selects ordinary or original affine
//! Procedure evaluation, not partitioning or a temporal retry policy.
template<class X, class MakeIterator>
Vector<Graded<Differential<X>>> graded_series_branch(
    const Vector<ValidatedProcedure>& procedure,
    const Vector<X>& states,
    const X& clock,
    const Vector<X>& parameters,
    DegreeType spatial_degree, DegreeType temporal_degree,
    MakeIterator&& make_iterator) {
    Differential<X> zero_jet(states.size() + parameters.size(), spatial_degree,
                                   states.element_characteristics());
    Graded<Differential<X>> null(0u, zero_jet);
    Vector<Graded<Differential<X>>> state_jet(0u, null), field_jet(0u, null);
    List<Graded<Differential<X>>> temporaries;
    graded_flow_init(procedure, field_jet, temporaries, state_jet, states, clock, parameters,
                     spatial_degree, temporal_degree);
    auto iterate = make_iterator(state_jet);
    for (DegreeType coefficient_index = 0u; coefficient_index != temporal_degree; ++coefficient_index) {
        iterate(field_jet, temporaries, state_jet);
    }
    return Vector<Graded<Differential<X>>>(project(state_jet, range(0u, states.size())));
}


// The direct Procedure recurrence is shared by both arithmetic precisions.
template<class X>
Vector<Graded<Differential<X>>> graded_series_direct_branch(
    const Vector<ValidatedProcedure>& procedure, const Vector<X>& states,
    const X& clock, const Vector<X>& parameters, DegreeType so, DegreeType to) {
    return graded_series_branch<X>(procedure, states, clock, parameters, so, to,
        [&](const auto&) {
            return [&](auto& field_jet, auto& temporaries, auto& state_jet) {
                graded_flow_iterate(procedure, field_jet, temporaries, state_jet);
            };
        });
}

} // namespace

namespace {

template<class Raw>
IntegrationDetail::TypedGradedSeriesDerivatives<Raw> graded_affine_series_branch(
    const Vector<ValidatedProcedure>& physical_p,
    const Vector<Raw>& centre, const Matrix<Raw>& A,
    const Matrix<Bounds<Raw>>& inverse_A,
    const Vector<Bounds<Raw>>& states,
    const Bounds<Raw>& clock,
    const Vector<Bounds<Raw>>& parameters,
    DegreeType so, DegreeType to,
    const Vector<Bounds<Raw>>* physical_values) {
    return graded_series_branch<Bounds<Raw>>(physical_p, states, clock, parameters, so, to,
        [&](const auto& state_jet) {
            Graded<Differential<Bounds<Raw>>> physical_null(state_jet[0u].characteristics());
            return [&, physical_field_jet = Vector<Graded<Differential<Bounds<Raw>>>>(
                           states.size(), physical_null),
                       physical_temporaries = List<Graded<Differential<Bounds<Raw>>>>(
                           physical_p.temporaries_size(), physical_null)]
                (auto& field_jet, auto&, auto& local_state_jet) mutable {
                    graded_flow_iterate_affine_procedure(physical_p, centre, A, inverse_A,
                        field_jet, physical_field_jet, physical_temporaries, local_state_jet, physical_values);
                };
        });
}

} // namespace

IntegrationDetail::GradedSeriesDerivatives IntegrationDetail::graded_affine_series_centre_derivatives(
    const Vector<ValidatedProcedure>& physical_p, const SeriesFlowChart& chart,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& A, const Matrix<FloatDPBounds>& inverse_A,
    DegreeType so, DegreeType to) {
    const Vector<ValidatedNumericType> dy = cast_singleton(chart.initial);
    const Vector<ValidatedNumericType> da = cast_singleton(chart.parameters);
    const Scalar<ValidatedNumericType> clock = midpoint(cast_singleton(forwards_backwards_time_domain(chart.time)));
    return graded_affine_series_branch<FloatDP>(physical_p, centre, A, inverse_A,
        midpoint(dy), clock, midpoint(da), so, to, nullptr);
}

IntegrationDetail::GradedSeriesDerivatives IntegrationDetail::graded_affine_series_range_derivatives(
    const Vector<ValidatedProcedure>& physical_p, const SeriesFlowChart& chart,
    const Vector<FloatDP>& centre, const Matrix<FloatDP>& A, const Matrix<FloatDPBounds>& inverse_A,
    const UpperBoxType& local_bound, const UpperBoxType& physical_bound, DegreeType so, DegreeType to) {
    const Vector<ValidatedNumericType> by = cast_singleton(local_bound);
    const Vector<ValidatedNumericType> da = cast_singleton(chart.parameters);
    const Scalar<ValidatedNumericType> clock = cast_singleton(chart.time);
    const Vector<ValidatedNumericType> physical_values = cast_singleton(physical_bound);
    return graded_affine_series_branch<FloatDP>(physical_p, centre, A, inverse_A,
        by, clock, da, so, to, &physical_values);
}


IntegrationDetail::GradedSeriesDerivatives IntegrationDetail::graded_series_centre_derivatives(
    const Vector<ValidatedProcedure>& procedure, const SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree) {
    const Vector<ValidatedNumericType> dx = cast_singleton(chart.initial);
    const Vector<ValidatedNumericType> da = cast_singleton(chart.parameters);
    const ExactIntervalType symmetric_time = forwards_backwards_time_domain(chart.time);
    const Vector<ValidatedNumericType> mdx = midpoint(dx);
    const Vector<ValidatedNumericType> mda = midpoint(da);
    const Scalar<ValidatedNumericType> clock = midpoint(symmetric_time);
    return graded_series_direct_branch<ValidatedNumericType>(procedure, mdx, clock, mda, spatial_degree, temporal_degree);
}

IntegrationDetail::GradedSeriesDerivatives IntegrationDetail::graded_series_range_derivatives(
    const Vector<ValidatedProcedure>& procedure, const SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType spatial_degree, DegreeType temporal_degree) {
    const Vector<ValidatedNumericType> bx = cast_singleton(bound);
    const Vector<ValidatedNumericType> da = cast_singleton(chart.parameters);
    const Scalar<ValidatedNumericType> clock = cast_singleton(chart.time);
    return graded_series_direct_branch<ValidatedNumericType>(procedure, bx, clock, da, spatial_degree, temporal_degree);
}

ValidatedVectorMultivariateTaylorFunctionModelDP IntegrationDetail::assemble_graded_series(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& ranges, const Sweeper<FloatDP>& sweeper,
    DegreeType spatial_degree, DegreeType temporal_degree,
    std::optional<SeriesAssemblyEvidence>* evidence) {
    const auto derivatives = flow_differential(centre, ranges, spatial_degree, temporal_degree);
    return flow_function(derivatives, chart.initial, chart.time, chart.parameters, sweeper, evidence);
}

// FIXME: Should not be necessary, as should be able to construct FloatBounds<DP> from (Float<DP>,DP)
FloatBounds<DoublePrecision> cast_singleton(const ExactIntervalType& ivl, DoublePrecision) {
    return FloatBounds<DoublePrecision>(ivl.lower_bound(), ivl.upper_bound());
}

namespace {
// Compute the midpoint of x, and add the error to e
template<class F, class FE>
F med(const Bounds<F>& x, Error<FE>& e) {
    e += x.error();
    return x.value();
}
} // namespace

template<class FLT, class Observe = IgnoreSeriesCoefficient>
ValidatedVectorMultivariateTaylorFunctionModel<FLT>
    make_taylor_function_model(ExactBoxType domain, Vector<Differential<Bounds<FLT>>> centre_derivatives,
        Vector<Differential<Bounds<FLT>>> derivative_ranges, Sweeper<FLT> swp, Observe observe = {}) {
    // Callers generate both flow differentials from the same field and order
    // on the same joined state/time/parameter domain.

    using PR = PrecisionType<FLT>;
    const SizeType m = derivative_ranges.result_size();
    const DegreeType deg = derivative_ranges.degree();
    const auto [scaled_centre_derivatives, scaled_derivative_ranges] =
        scaled_classical_series_derivatives<FLT>(domain, centre_derivatives, derivative_ranges);

    // Make the models
    ValidatedVectorMultivariateTaylorFunctionModel<FLT> tf(m, domain, swp);

    for (SizeType i = 0; i != m; ++i) {
        const Differential<FloatBounds<PR>>& dc = scaled_centre_derivatives[i];
        const Differential<FloatBounds<PR>>& dr = scaled_derivative_ranges[i];
        ValidatedTaylorModel<FLT>& model = tf.model(i);

        Expansion<MultiIndex, FLT>& expansion = model.expansion();
        FloatError<PR>& error = model.error();
        error = 0u;
        expansion.reserve(centre_derivatives[i].expansion().number_of_nonzeros());

        visit_classical_series_terms<FLT>(dc, dr, deg, [&](const auto& index, const auto& coefficient) {
            observe(i, index, coefficient);
            expansion.append(index, med(coefficient, error));
        });

        model.cleanup();
    }
    return tf;
}

template<class FLT>
ValidatedVectorMultivariateTaylorFunctionModel<FLT>
    make_taylor_flow_function_model(ExactBoxType domain, Vector<Differential<Bounds<FLT>>> centre_derivatives, Vector<Differential<Bounds<FLT>>> derivative_ranges, Sweeper<FLT> sweeper) {
    SizeType nx = derivative_ranges.size();
    ExactIntervalType domt = domain[nx];
    domain[nx] = forwards_backwards_time_domain(domt);
    ValidatedVectorMultivariateTaylorFunctionModel<FLT> phi = make_taylor_function_model(domain, centre_derivatives, derivative_ranges, sweeper);
    domain[nx] = domt;
    return restriction(phi, domain);
}
std::optional<UpperBoxType> IntegrationDetail::try_series_interpolation_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const SeriesFlowChart& chart, const ExactBoxType& initial_observation) {
    const SizeType n = chart.initial.dimension();
    const SizeType np = chart.parameters.dimension();
    const StepSizeType duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    if (chart.initial.is_empty() || !chart.initial.is_bounded() ||
        chart.parameters.is_empty() || !chart.parameters.is_bounded() ||
        initial_observation.dimension() != n || initial_observation.is_empty() ||
        !initial_observation.is_bounded() || !definitely(subset(initial_observation, chart.initial)) ||
        field.result_size() != n || !(duration > StepSizeType(0u)) ||
        (field.argument_size() != n + np && field.argument_size() != n + 1u + np)) {
        throw std::invalid_argument("Invalid SERIES interpolation observation or reference chart");
    }

    // The Taylor theorem also needs trajectories from the segment joining
    // the fixed expansion centre to each possible observed initial state.
    // The rectangular hull overapproximates all those segments. Keep the
    // full fixed-parameter domain (including its interpolation centre).
    ExactBoxType interpolation_initial = initial_observation;
    for (SizeType i = 0u; i != n; ++i) {
        const auto centre = chart.initial[i].midpoint();
        interpolation_initial[i] = hull(initial_observation[i], ExactIntervalType(centre, centre));
    }
    return try_fixed_flow_tube(bounder, field, chart, interpolation_initial);
}

namespace {

//! \brief Evaluate the same differential recurrence at native centre or range arguments.
template<class NativeScalar>
IntegrationDetail::TypedSeriesDerivatives<NativeScalar> classical_series_jet(
    const ValidatedVectorMultivariateFunction& field, const Vector<Bounds<NativeScalar>>& states,
    const Bounds<NativeScalar>& clock, const Vector<Bounds<NativeScalar>>& parameters,
    DegreeType truncation_degree) {
    const bool autonomous = field.argument_size() == states.size() + parameters.size();
    const auto field_jet = autonomous
        ? field.differential(join(states, parameters), truncation_degree)
        : field.differential(join(states, clock, parameters), truncation_degree);
    return autonomous ? flow(field_jet, states, parameters)
                      : flow(field_jet, states, clock, parameters);
}

//! \brief Embed the exact DP chart into native arithmetic; do not convert evidence back to DP.
template<class NativeScalar>
Vector<Bounds<NativeScalar>> series_chart_intervals(const ExactBoxType& box,
    typename NativeScalar::PrecisionType precision) {
    using NativeBounds = Bounds<NativeScalar>;
    Vector<NativeBounds> result(box.dimension(), precision);
    for (SizeType j = 0u; j != box.dimension(); ++j)
        result.set(j, NativeBounds(Dyadic(box[j].lower_bound()), Dyadic(box[j].upper_bound()), precision));
    return result;
}

template<class NativeScalar>
Vector<Bounds<NativeScalar>> series_chart_centres(const ExactBoxType& box,
    typename NativeScalar::PrecisionType precision) {
    if constexpr (std::is_same_v<NativeScalar, FloatDP>) {
        return Vector<FloatDPBounds>(midpoint(box), precision);
    } else {
        using NativeBounds = Bounds<NativeScalar>;
        Vector<NativeBounds> result(box.dimension(), precision);
        for (SizeType j = 0u; j != box.dimension(); ++j)
            result.set(j, NativeBounds(Ariadne::med(box[j]), precision));
        return result;
    }
}

template<class NativeScalar>
IntegrationDetail::TypedSeriesDerivatives<NativeScalar> native_classical_series_centre(
    const ValidatedVectorMultivariateFunction& field, const IntegrationDetail::SeriesFlowChart& chart,
    DegreeType truncation_degree, typename NativeScalar::PrecisionType precision) {
    using NativeBounds = Bounds<NativeScalar>;
    const auto centre = series_chart_centres<NativeScalar>(chart.initial, precision);
    const auto parameters = series_chart_centres<NativeScalar>(chart.parameters, precision);
    const NativeBounds clock(Dyadic(chart.time.lower_bound()), precision);
    return classical_series_jet(field, centre, clock, parameters, truncation_degree);
}

template<class NativeScalar>
IntegrationDetail::TypedSeriesDerivatives<NativeScalar> native_classical_series_ranges(
    const ValidatedVectorMultivariateFunction& field, const IntegrationDetail::SeriesFlowChart& chart,
    const IntegrationDetail::ClassicalSeriesBound<NativeScalar>& bound,
    DegreeType truncation_degree, typename NativeScalar::PrecisionType precision) {
    using NativeBounds = Bounds<NativeScalar>;
    if constexpr (std::is_same_v<NativeScalar, FloatDP>) {
        return classical_series_jet(field, cast_singleton(bound), cast_singleton(chart.time, dp),
            cast_singleton(chart.parameters, dp), truncation_degree);
    } else {
        const NativeBounds clock(Dyadic(chart.time.lower_bound()), Dyadic(chart.time.upper_bound()), precision);
        return classical_series_jet(field, bound, clock,
            series_chart_intervals<NativeScalar>(chart.parameters, precision), truncation_degree);
    }
}

template<class Raw>
std::vector<ValidatedVectorMultivariateTaylorFunctionModel<Raw>> native_graded_flow_residual_coefficients(
    const ValidatedVectorMultivariateFunction& field,
    const Matrix<Bounds<Raw>>& linear,
    const ExactBoxType& initial,
    const ExactBoxType& parameters,
    const StepSizeType& initial_time,
    const StepSizeType& duration,
    DegreeType spatial_degree,
    DegreeType residual_degree, typename Raw::PrecisionType precision) {
    const SizeType n = initial.dimension();
    const auto domain = product(initial, parameters);
    if (n == 0u || linear.row_size() != n || linear.column_size() != n ||
        field.result_size() != n ||
        (field.argument_size() != n + parameters.dimension() &&
         field.argument_size() != n + parameters.dimension() + 1u))
        throw std::invalid_argument("Incompatible graded residual coefficient dimensions");
    for (SizeType i = 0u; i != n; ++i)
        for (SizeType k = 0u; k != n; ++k)
            if (linear[i][k].precision() != precision)
                throw std::invalid_argument("Graded residual matrix precision mismatch");
    const Vector<Bounds<Raw>> x = [&]() -> Vector<Bounds<Raw>> {
        if constexpr (std::is_same_v<Raw, FloatDP>) return midpoint(cast_singleton(initial));
        else return series_chart_centres<Raw>(initial, precision);
    }();
    const Vector<Bounds<Raw>> a = [&]() -> Vector<Bounds<Raw>> {
        if constexpr (std::is_same_v<Raw, FloatDP>) return midpoint(cast_singleton(parameters));
        else return series_chart_centres<Raw>(parameters, precision);
    }();
    const Vector<ValidatedProcedure> procedure(field);
    Differential<Bounds<Raw>> dzero(domain.dimension(), spatial_degree, x.element_characteristics());
    Graded<Differential<Bounds<Raw>>> null(0u, dzero);
    Vector<Graded<Differential<Bounds<Raw>>>> state(0u, null), values(0u, null);
    List<Graded<Differential<Bounds<Raw>>>> temporaries;
    graded_flow_init(procedure, values, temporaries, state, x,
                     Bounds<Raw>(initial_time, precision), a, spatial_degree, residual_degree);
    for (DegreeType k = 0u; k != residual_degree; ++k) {
        graded_flow_iterate(procedure, values, temporaries, state);
    }
    // Append only the last temporal degree using retained procedure temporaries.
    // Only the local temporal jet is computed; no full-step enclosure is asserted.
    Ariadne::compute_procedure(procedure, values, temporaries, state);
    const Sweeper<Raw> sweeper = TrivialSweeper<Raw>(precision);
    std::vector<ValidatedVectorMultivariateTaylorFunctionModel<Raw>> forcing;
    forcing.reserve(static_cast<SizeType>(residual_degree) + 1u);
    Bounds<Raw> weight(1u, precision);
    for (DegreeType k = 0u; k <= residual_degree; ++k) {
        if (k != 0u) {
            weight *= Bounds<Raw>(duration, precision) * Bounds<Raw>(static_cast<unsigned>(k), precision);
        }
        Vector<Differential<Bounds<Raw>>> residual(n, dzero);
        for (SizeType row = 0u; row != n; ++row) {
            Differential<Bounds<Raw>> coefficient = values[row][k];
            for (SizeType col = 0u; col != n; ++col) {
                coefficient -= state[col][k] * linear[row][col];
            }
            residual[row] = coefficient * weight;
        }
        forcing.push_back(make_taylor_function_model(residual, domain, sweeper));
    }
    return forcing;
}


} // namespace

std::vector<ValidatedVectorMultivariateTaylorFunctionModelDP> graded_flow_residual_coefficients(
    const ValidatedVectorMultivariateFunction& field, const Matrix<FloatDPBounds>& linear,
    const ExactBoxType& initial, const ExactBoxType& parameters,
    const StepSizeType& initial_time, const StepSizeType& duration,
    DegreeType spatial_degree, DegreeType residual_degree) {
    return native_graded_flow_residual_coefficients<FloatDP>(field, linear, initial, parameters,
        initial_time, duration, spatial_degree, residual_degree, dp);
}

std::vector<ValidatedVectorMultivariateTaylorFunctionModelMP> graded_flow_residual_coefficients(
    const ValidatedVectorMultivariateFunction& field, const Matrix<FloatMPBounds>& linear,
    const ExactBoxType& initial, const ExactBoxType& parameters,
    const StepSizeType& initial_time, const StepSizeType& duration,
    DegreeType spatial_degree, DegreeType residual_degree, MultiplePrecision precision) {
    return native_graded_flow_residual_coefficients<FloatMP>(field, linear, initial, parameters,
        initial_time, duration, spatial_degree, residual_degree, precision);
}

IntegrationDetail::SeriesDerivatives IntegrationDetail::classical_series_centre_derivatives(
    const ValidatedVectorMultivariateFunction& field, const SeriesFlowChart& chart,
    DegreeType truncation_degree) {
    return native_classical_series_centre<FloatDP>(field, chart, truncation_degree, dp);
}

IntegrationDetail::SeriesDerivatives IntegrationDetail::classical_series_range_derivatives(
    const ValidatedVectorMultivariateFunction& field, const SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType truncation_degree) {
    return native_classical_series_ranges<FloatDP>(field, chart, bound, truncation_degree, dp);
}

ValidatedVectorMultivariateTaylorFunctionModelDP IntegrationDetail::assemble_classical_series(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre,
    const SeriesDerivatives& ranges, const Sweeper<FloatDP>& sweeper,
    std::optional<SeriesAssemblyEvidence>* evidence) {
    auto wide_domain = product(chart.initial, forwards_backwards_time_domain(chart.time), chart.parameters);
    auto model = assemble_series_observed(wide_domain, ranges.result_size(), evidence,
        [&](const auto& observe) { return make_taylor_function_model(wide_domain, centre, ranges, sweeper, observe); });
    wide_domain[chart.initial.dimension()] = chart.time;
    return restriction(model, wide_domain);
}

namespace {

//! \brief Use the native scaling of the existing SERIES assembly.
ExactBoxType series_reference_domain(const IntegrationDetail::SeriesFlowChart& chart) {
    return product(chart.initial, forwards_backwards_time_domain(chart.time), chart.parameters);
}


//! \brief Deterministic coefficient lookup independent of expansion ordering.
struct SeriesIndexLess {
    bool operator()(const MultiIndex& lhs, const MultiIndex& rhs) const {
        if (lhs.size() != rhs.size()) return lhs.size() < rhs.size();
        for (SizeType axis_index = 0u; axis_index != lhs.size(); ++axis_index) {
            if (lhs[axis_index] < rhs[axis_index]) return true;
            if (rhs[axis_index] < lhs[axis_index]) return false;
        }
        return false;
    }
};

} // namespace

namespace {
template<class NativeScalar>
IntegrationDetail::TypedSeriesCoefficientEvidence<NativeScalar> native_classical_series_coefficients(
    const IntegrationDetail::SeriesFlowChart& chart, const IntegrationDetail::TypedSeriesDerivatives<NativeScalar>& centre,
    const IntegrationDetail::TypedSeriesDerivatives<NativeScalar>& ranges) {
    using NativeBounds = Bounds<NativeScalar>;
    const auto reference_domain = series_reference_domain(chart);
    const SizeType argument_count = reference_domain.dimension();
    const auto truncation_degree = ranges.degree();
    if (centre.argument_size() != argument_count || ranges.argument_size() != argument_count ||
        centre.result_size() != ranges.result_size() || centre.degree() != truncation_degree ||
        truncation_degree == 0u) {
        throw std::invalid_argument("Incompatible classical series derivative evidence");
    }
    // Use the actual native scaling and degree selection, without choosing
    // midpoints or accumulating uniform errors.
    const auto [scaled_centre, scaled_ranges] =
        scaled_classical_series_derivatives<NativeScalar>(reference_domain, centre, ranges);
    IntegrationDetail::TypedSeriesCoefficientEvidence<NativeScalar> evidence{reference_domain, {}};
    evidence.coefficients.resize(ranges.result_size());
    for (SizeType component_index = 0u; component_index != ranges.result_size(); ++component_index) {
        auto& coefficients = evidence.coefficients[component_index];
        visit_classical_series_terms<NativeScalar>(scaled_centre[component_index], scaled_ranges[component_index],
            truncation_degree, [&](const auto& index, const auto& coefficient) {
                coefficients.emplace_back(MultiIndex(index), NativeBounds(coefficient));
            });
    }
    return evidence;
}

} // namespace

IntegrationDetail::SeriesCoefficientEvidence IntegrationDetail::classical_series_coefficients(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre, const SeriesDerivatives& ranges) {
    return native_classical_series_coefficients<FloatDP>(chart, centre, ranges);
}

namespace {

template<class FLT>
IntegrationDetail::TypedSeriesCoefficientEvidence<FLT> native_graded_series_coefficients(
    const IntegrationDetail::SeriesFlowChart& chart, const IntegrationDetail::TypedGradedSeriesDerivatives<FLT>& centre,
    const IntegrationDetail::TypedGradedSeriesDerivatives<FLT>& ranges, DegreeType spatial_degree, DegreeType temporal_degree) {
    using X = Bounds<FLT>;
    const auto reference_domain = series_reference_domain(chart);
    const auto derivatives = flow_differential(centre, ranges, spatial_degree, temporal_degree);
    const SizeType argument_count = reference_domain.dimension();
    if (derivatives.argument_size() != argument_count) {
        throw std::invalid_argument("Incompatible graded series derivative evidence");
    }
    // Use the actual native coefficient scaling, including degree zero.
    const auto scaled = scaled_graded_series_derivatives(derivatives, reference_domain);
    IntegrationDetail::TypedSeriesCoefficientEvidence<FLT> evidence{reference_domain, {}};
    evidence.coefficients.resize(derivatives.result_size());
    for (SizeType component_index = 0u; component_index != derivatives.result_size(); ++component_index) {
        auto& coefficients = evidence.coefficients[component_index];
        visit_series_terms(scaled[component_index], [&](const auto& index, const auto& coefficient) {
            coefficients.emplace_back(MultiIndex(index), X(coefficient));
        });
    }
    return evidence;
}

} // namespace

IntegrationDetail::SeriesCoefficientEvidence IntegrationDetail::graded_series_coefficients(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& ranges, DegreeType spatial_degree, DegreeType temporal_degree) {
    return native_graded_series_coefficients<FloatDP>(chart, centre, ranges, spatial_degree, temporal_degree);
}

FlowStepTaylorModelType IntegrationDetail::classical_series_reference(
    const SeriesFlowChart& chart, const SeriesDerivatives& centre,
    const SeriesDerivatives& reference_ranges, const Sweeper<FloatDP>& sweeper) {
    return IntegrationDetail::series_point_reference(make_taylor_function_model(
        series_reference_domain(chart), centre, reference_ranges, sweeper));
}

FlowStepTaylorModelType IntegrationDetail::graded_series_reference(
    const SeriesFlowChart& chart, const GradedSeriesDerivatives& centre,
    const GradedSeriesDerivatives& reference_ranges, const Sweeper<FloatDP>& sweeper,
    DegreeType spatial_degree, DegreeType temporal_degree) {
    return IntegrationDetail::series_point_reference(make_taylor_function_model(
        flow_differential(centre, reference_ranges, spatial_degree, temporal_degree),
        series_reference_domain(chart), sweeper));
}

namespace {

template<class NativeScalar>
std::optional<std::vector<NativeScalar>> native_series_polynomial_error(
    const ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar>& point,
    const IntegrationDetail::TypedSeriesCoefficientEvidence<NativeScalar>& evidence,
    const Vector<Bounds<NativeScalar>>& observation) {
    using NativeBounds = Bounds<NativeScalar>;
    const auto precision = point.precision();
    const auto& reference_domain = evidence.reference_domain;
    if (!definitely(point.domain() == reference_domain) ||
        point.result_size() != evidence.coefficients.size() ||
        observation.size() != reference_domain.dimension()) {
        throw std::invalid_argument("Series polynomial evidence uses an incompatible observation or reference");
    }
    const NativeScalar zero_value(0u, precision);
    std::vector<NativeScalar> magnitudes;
    magnitudes.reserve(observation.size());
    for (SizeType axis_index = 0u; axis_index != observation.size(); ++axis_index) {
        const auto& observed = observation[axis_index];
        if (observed.precision() != precision || !is_finite(observed.lower_raw()) ||
            !is_finite(observed.upper_raw()) ||
            Dyadic(observed.lower_raw()) < Dyadic(reference_domain[axis_index].lower_bound()) ||
            Dyadic(observed.upper_raw()) > Dyadic(reference_domain[axis_index].upper_bound()))
            throw std::invalid_argument("Series numerical observation outside the reference chart");
        const NativeBounds normalized = unscale(observed, reference_domain[axis_index]);
        if (!is_finite(normalized.lower_raw()) || !is_finite(normalized.upper_raw())) {
            return std::nullopt;
        }
        // Membership in the exact reference domain independently proves
        // |normalized coordinate| <= 1, even if outward rounding exceeds it.
        magnitudes.push_back(min(NativeScalar(1u, precision), abs(normalized).upper_raw()));
    }
    std::vector<NativeScalar> radii;
    radii.reserve(point.result_size());
    for (SizeType component_index = 0u; component_index != point.result_size(); ++component_index) {
        const auto& model = point.model(component_index);
        if (model.error().raw() != zero_value) {
            throw std::invalid_argument("Series polynomial evidence requires a zero-error point reference");
        }
        // Merge the supports; absence is a zero coefficient, not missing
        // uncertainty. In particular swept terms remain in the difference.
        std::map<MultiIndex, NativeBounds, SeriesIndexLess> differences;
        for (const auto& entry : evidence.coefficients[component_index]) {
            if (entry.first.size() != observation.size()) {
                throw std::invalid_argument("Invalid series evidence coefficient index");
            }
            const auto inserted = differences.emplace(entry.first, entry.second);
            if (!inserted.second) {
                throw std::invalid_argument("Duplicate series evidence coefficient index");
            }
        }
        for (const auto& term : model.expansion()) {
            const MultiIndex coefficient_index(term.index());
            const NativeBounds coefficient(term.coefficient());
            const auto found = differences.find(coefficient_index);
            if (found == differences.end()) {
                differences.emplace(coefficient_index, -coefficient);
            } else {
                found->second = found->second - coefficient;
            }
        }
        NativeScalar radius(0u, precision);
        for (const auto& entry : differences) {
            const auto& coefficient = entry.second;
            if (!is_finite(coefficient.lower_raw()) || !is_finite(coefficient.upper_raw())) {
                return std::nullopt;
            }
            NativeScalar term_bound = abs(coefficient).upper_raw();
            for (SizeType axis_index = 0u; axis_index != observation.size(); ++axis_index) {
                for (DegreeType exponent_index = 0u; exponent_index != entry.first[axis_index]; ++exponent_index) {
                    term_bound = mul(up, term_bound, magnitudes[axis_index]);
                }
            }
            radius = add(up, radius, term_bound);
            if (!is_finite(radius)) return std::nullopt;
        }
        radii.push_back(radius);
    }
    return radii;
}


//! \brief Certify the interpolation region from the expansion centre to every native observation.
std::optional<Vector<FloatMPBounds>> mp_series_interpolation_bound(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const IntegrationDetail::SeriesFlowChart& chart, const Vector<FloatMPBounds>& observation,
    MultiplePrecision precision) {
    const auto centres = series_chart_centres<FloatMP>(chart.initial, precision);
    if (observation.size() != centres.size())
        throw std::invalid_argument("Incompatible MP interpolation observation");
    auto interpolation = observation;
    for (SizeType j = 0u; j != observation.size(); ++j) {
        const auto& value = observation[j];
        if (value.precision() != precision || !is_finite(value.lower_raw()) ||
            !is_finite(value.upper_raw()) ||
            Dyadic(value.lower_raw()) < Dyadic(chart.initial[j].lower_bound()) ||
            Dyadic(value.upper_raw()) > Dyadic(chart.initial[j].upper_bound()))
            throw std::invalid_argument("MP interpolation observation outside reference chart");
        interpolation.set(j, FloatMPBounds(min(value.lower_raw(), centres[j].lower_raw()),
                                           max(value.upper_raw(), centres[j].upper_raw())));
    }
    return IntegrationDetail::try_native_solution_bound(bounder, field, chart, interpolation,
        series_chart_intervals<FloatMP>(chart.parameters, precision), precision);
}

template<class NativeScalar>
IntegrationDetail::TypedClassicalSeriesStepCandidate<NativeScalar> prepare_native_classical_series(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const IntegrationDetail::SeriesFlowChart& chart,
    DegreeType field_jet_degree, const Sweeper<NativeScalar>& sweeper,
    std::optional<NativeScalar> maximum_error) {
    using NativePatch = ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar>;
    const auto precision = sweeper.precision();
    const auto n = chart.initial.dimension(), np = chart.parameters.dimension();
    const auto duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    if (mapping.result_size() != n || field.result_size() != n || field_jet_degree == 0u ||
        (field.argument_size() != n + np && field.argument_size() != n + 1u + np) ||
        chart.initial.is_empty() || !chart.initial.is_bounded() ||
        chart.parameters.is_empty() || !chart.parameters.is_bounded() || !(duration > StepSizeType(0u)) ||
        (maximum_error && (maximum_error->precision() != precision ||
            !is_finite(*maximum_error) || *maximum_error < NativeScalar(0u, precision))))
        throw std::invalid_argument("Invalid classical SERIES candidate configuration");
    if constexpr (!std::is_same_v<NativeScalar, FloatDP>) {
        if (IntegrationDetail::native_picard_model<NativePatch>(mapping).precision() != precision)
            throw std::invalid_argument("Classical SERIES factory and carried precision differ");
    }
    auto global_bound = [&]() -> std::optional<IntegrationDetail::ClassicalSeriesBound<NativeScalar>> {
        if constexpr (std::is_same_v<NativeScalar, FloatDP>)
            return IntegrationDetail::try_series_interpolation_bound(bounder, field, chart, chart.initial);
        else
            return mp_series_interpolation_bound(bounder, field, chart,
                series_chart_intervals<FloatMP>(chart.initial, precision), precision);
    }();
    auto centre = native_classical_series_centre<NativeScalar>(field, chart, field_jet_degree, precision);
    // A centre-only reference is proposal data, not a certified flow.
    const auto ranges = global_bound
        ? native_classical_series_ranges<NativeScalar>(field, chart, *global_bound, field_jet_degree, precision)
        : centre;
    auto point = IntegrationDetail::series_point_reference(make_taylor_function_model(
        series_reference_domain(chart), centre, ranges, sweeper));
    return {duration, field, mapping, chart, field_jet_degree, maximum_error,
            std::move(centre), std::move(global_bound), std::move(point)};
}

//! \brief Consume the same fixed reference and derivative theorem on every leaf.
template<class NativeScalar>
std::optional<IntegrationDetail::TypedClassicalSeriesLeafEvidence<NativeScalar>> certify_native_classical_observation(
    const IntegrationDetail::TypedClassicalSeriesStepCandidate<NativeScalar>& candidate,
    std::optional<IntegrationDetail::ClassicalSeriesBound<NativeScalar>> bound,
    const Vector<Bounds<NativeScalar>>& observation) {
    if (!bound) return std::nullopt;
    const auto& chart = candidate.reference_chart;
    const auto precision = candidate.point.precision();
    const auto ranges = native_classical_series_ranges<NativeScalar>(
        candidate.field, chart, *bound, candidate.field_jet_degree, precision);
    const auto evidence = native_classical_series_coefficients<NativeScalar>(chart, candidate.centre, ranges);
    auto radii = native_series_polynomial_error<NativeScalar>(candidate.point, evidence, observation);
    if (!radii) return std::nullopt;
    return IntegrationDetail::TypedClassicalSeriesLeafEvidence<NativeScalar>{std::move(*bound), std::move(*radii)};
}

} // namespace

IntegrationDetail::ClassicalSeriesStepCandidate IntegrationDetail::prepare_classical_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType field_jet_degree, const Sweeper<FloatDP>& sweeper, std::optional<FloatDP> maximum_error) {
    return prepare_native_classical_series<FloatDP>(bounder, field, mapping, chart, field_jet_degree, sweeper, maximum_error);
}

IntegrationDetail::MPClassicalSeriesStepCandidate IntegrationDetail::prepare_classical_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType field_jet_degree, const Sweeper<FloatMP>& sweeper, std::optional<FloatMP> maximum_error) {
    return prepare_native_classical_series<FloatMP>(bounder, field, mapping, chart, field_jet_degree, sweeper, maximum_error);
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> IntegrationDetail::evaluate_classical_series_leaf(
    const BounderInterface& bounder, const ClassicalSeriesStepCandidate& candidate,
    const ExactBoxType& leaf_domain, const ExactBoxType* observed_parameters) {
    return evaluate_classical_series_leaf(bounder, candidate, CarriedStateObservation{
        cast_exact_box(UpperBoxType(candidate.mapping.range(leaf_domain, BoundingMethod::Bernstein, 0u))), leaf_domain},
        observed_parameters);
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> IntegrationDetail::evaluate_classical_series_leaf(
    const BounderInterface& bounder, const ClassicalSeriesStepCandidate& candidate,
    const CarriedStateObservation& state_observation, const ExactBoxType* observed_parameters) {
    const auto& observation = state_observation.states;
    const auto& chart = candidate.reference_chart;
    if (!definitely(subset(observation, chart.initial)))
        throw std::invalid_argument("Classical SERIES observation outside the reference chart");
    auto bound = definitely(observation == chart.initial)
        ? candidate.global_bound
        : try_series_interpolation_bound(bounder, candidate.field, chart, observation);
    return certify_native_classical_observation<FloatDP>(candidate, std::move(bound),
        cast_singleton(product(observation, chart.time, observed_parameters ? *observed_parameters : chart.parameters)));
}

std::optional<IntegrationDetail::TypedClassicalSeriesLeafEvidence<FloatMP>> IntegrationDetail::evaluate_classical_series_leaf(
    const BounderInterface& bounder, const MPClassicalSeriesStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters) {
    const auto& chart = candidate.reference_chart;
    const auto precision = candidate.point.precision();
    const auto observed = cast_singleton(states);
    const auto parameter_values = cast_singleton(parameters);
    if (observed.size() != chart.initial.dimension() || parameter_values.size() != chart.parameters.dimension())
        throw std::invalid_argument("Invalid native SERIES observation dimensions");
    const auto root = series_chart_intervals<FloatMP>(chart.initial, precision);
    bool same_root = true;
    for (SizeType j = 0u; j != observed.size(); ++j)
        if (observed[j].precision() != precision || observed[j].lower_raw() != root[j].lower_raw() ||
            observed[j].upper_raw() != root[j].upper_raw()) same_root = false;
    auto bound = same_root ? candidate.global_bound
        : mp_series_interpolation_bound(bounder, candidate.field, chart, observed, precision);
    const FloatMPBounds clock(Dyadic(chart.time.lower_bound()), Dyadic(chart.time.upper_bound()), precision);
    return certify_native_classical_observation<FloatMP>(candidate, std::move(bound),
        join(observed, clock, parameter_values));
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> IntegrationDetail::certify_classical_series_leaf(
    const BounderInterface& bounder, const ClassicalSeriesStepCandidate& candidate,
    const ExactBoxType& leaf_domain) {
    auto evidence = evaluate_classical_series_leaf(bounder, candidate, leaf_domain);
    if (!evidence.has_value()) return std::nullopt;
    if (candidate.maximum_error.has_value()) {
        for (const auto& radius : evidence->radii) {
            if (radius > *candidate.maximum_error) return std::nullopt;
        }
    }
    return evidence;
}

UpperBoxType IntegrationDetail::graded_affine_series_physical_bound(
    const SeriesFlowChart& chart, const UpperBoxType& local_bound) {
    if (!chart.affine)
        throw std::invalid_argument("Physical SERIES range requires affine provenance");
    const auto& affine = *chart.affine;
    auto physical = affine_physical_state_box(
        cast_exact_box(local_bound), affine.centre, affine.linear_map, affine.factory);
    if (chart.certified_physical_bound) {
        const auto direct = cast_exact_box(*chart.certified_physical_bound);
        if (direct.dimension() != physical.dimension())
            throw std::logic_error("Incompatible certified physical SERIES tube");
        // Both boxes enclose the same interpolation trajectories.
        for (SizeType i = 0u; i != physical.dimension(); ++i) {
            physical[i] = ExactIntervalType(max(physical[i].lower_bound(), direct[i].lower_bound()),
                                            min(physical[i].upper_bound(), direct[i].upper_bound()));
        }
        if (physical.is_empty())
            throw std::logic_error("Disjoint certified physical SERIES tubes");
    }
    return UpperBoxType(physical);
}

namespace {

// Both centre and leaf evidence use the selected Procedure arithmetic.
IntegrationDetail::GradedSeriesDerivatives graded_candidate_range_derivatives(
    const Vector<ValidatedProcedure>& procedure, const IntegrationDetail::SeriesFlowChart& chart,
    const UpperBoxType& bound, DegreeType spatial_degree, DegreeType temporal_degree) {
    if (!chart.affine)
        return IntegrationDetail::graded_series_range_derivatives(
            procedure, chart, bound, spatial_degree, temporal_degree);
    const auto& affine = *chart.affine;
    const auto physical_bound = IntegrationDetail::graded_affine_series_physical_bound(chart, bound);
    return IntegrationDetail::graded_affine_series_range_derivatives(
        procedure, chart, affine.centre, affine.linear_map, affine.inverse_map,
        bound, physical_bound, spatial_degree, temporal_degree);
}

} // namespace

namespace {

//! \brief Validate the frame before native coefficient evaluation.
void check_mp_series_frame(const IntegrationDetail::MPAffineNumericalContext& frame,
    SizeType n, MultiplePrecision precision) {
    if (frame.centre.size() != n || frame.linear_map.row_size() != n ||
        frame.linear_map.column_size() != n || frame.inverse_map.row_size() != n ||
        frame.inverse_map.column_size() != n)
        throw std::invalid_argument("Incompatible native MP SERIES frame dimensions");
    for (SizeType i = 0u; i != n; ++i) {
        if (frame.centre[i].precision() != precision || !is_finite(frame.centre[i]))
            throw std::invalid_argument("Invalid native MP SERIES frame centre");
        for (SizeType k = 0u; k != n; ++k) {
            const auto& inverse_entry = frame.inverse_map[i][k];
            if (frame.linear_map[i][k].precision() != precision || !is_finite(frame.linear_map[i][k]) ||
                inverse_entry.precision() != precision || !is_finite(inverse_entry.lower_raw()) ||
                !is_finite(inverse_entry.upper_raw()) || inverse_entry.lower_raw() > inverse_entry.upper_raw())
                throw std::invalid_argument("Invalid native MP SERIES frame matrix");
        }
    }
}

Vector<FloatMPBounds> mp_graded_physical_bound(const IntegrationDetail::SeriesFlowChart& chart,
    const Vector<FloatMPBounds>& local, MultiplePrecision precision) {
    const auto& affine = *chart.mp_affine;
    const auto n = local.size();
    if (chart.certified_mp_physical_bound && chart.certified_mp_physical_bound->size() != n)
        throw std::invalid_argument("Invalid native MP physical SERIES tube dimension");
    Vector<FloatMPBounds> result(n, precision);
    for (SizeType i = 0u; i != n; ++i) {
        FloatMPBounds value(affine.centre[i]);
        for (SizeType k = 0u; k != n; ++k) {
            if (local[k].precision() != precision)
                throw std::invalid_argument("Invalid native MP local tube precision");
            value += FloatMPBounds(affine.linear_map[i][k]) * local[k];
        }
        if (chart.certified_mp_physical_bound) {
            const auto& direct = (*chart.certified_mp_physical_bound)[i];
            if (direct.precision() != precision || !is_finite(direct.lower_raw()) ||
                !is_finite(direct.upper_raw()) || direct.lower_raw() > direct.upper_raw())
                throw std::invalid_argument("Invalid native MP physical SERIES tube");
            const auto lower = max(value.lower_raw(), direct.lower_raw());
            const auto upper = min(value.upper_raw(), direct.upper_raw());
            if (lower > upper) throw std::logic_error("Disjoint certified native MP physical SERIES tubes");
            value = FloatMPBounds(lower, upper);
        }
        result.set(i, value);
    }
    return result;
}

template<class Raw>
IntegrationDetail::TypedGradedSeriesDerivatives<Raw> native_graded_centre(
    const Vector<ValidatedProcedure>& procedure, const IntegrationDetail::SeriesFlowChart& chart,
    DegreeType so, DegreeType to, typename Raw::PrecisionType precision) {
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        if (chart.affine)
            return IntegrationDetail::graded_affine_series_centre_derivatives(procedure, chart,
                chart.affine->centre, chart.affine->linear_map, chart.affine->inverse_map, so, to);
        return IntegrationDetail::graded_series_centre_derivatives(procedure, chart, so, to);
    } else {
        const auto states = series_chart_centres<Raw>(chart.initial, precision);
        const auto parameters = series_chart_centres<Raw>(chart.parameters, precision);
        const Bounds<Raw> clock(Dyadic(chart.time.lower_bound()), precision);
        if (chart.mp_affine) {
            const auto& affine = *chart.mp_affine;
            return graded_affine_series_branch<Raw>(procedure, affine.centre, affine.linear_map,
                affine.inverse_map, states, clock, parameters, so, to, nullptr);
        }
        return graded_series_direct_branch<Bounds<Raw>>(procedure, states, clock, parameters, so, to);
    }
}

template<class Raw>
IntegrationDetail::TypedGradedSeriesDerivatives<Raw> native_graded_ranges(
    const Vector<ValidatedProcedure>& procedure, const IntegrationDetail::SeriesFlowChart& chart,
    const IntegrationDetail::ClassicalSeriesBound<Raw>& bound,
    DegreeType so, DegreeType to, typename Raw::PrecisionType precision) {
    if constexpr (std::is_same_v<Raw, FloatDP>) {
        return graded_candidate_range_derivatives(procedure, chart, bound, so, to);
    } else {
        const Bounds<Raw> clock(Dyadic(chart.time.lower_bound()), Dyadic(chart.time.upper_bound()), precision);
        const auto parameters = series_chart_intervals<Raw>(chart.parameters, precision);
        if (chart.mp_affine) {
            const auto& affine = *chart.mp_affine;
            const auto physical = mp_graded_physical_bound(chart, bound, precision);
            return graded_affine_series_branch<Raw>(procedure, affine.centre, affine.linear_map,
                affine.inverse_map, bound, clock, parameters, so, to, &physical);
        }
        return graded_series_direct_branch<Bounds<Raw>>(procedure, bound, clock, parameters, so, to);
    }
}

template<class Raw>
IntegrationDetail::TypedGradedSeriesStepCandidate<Raw> prepare_native_graded_series(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const IntegrationDetail::SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree, const Sweeper<Raw>& sweeper,
    bool observe_order_error) {
    using namespace IntegrationDetail;
    const auto precision = sweeper.precision();
    if (mapping.result_size() != chart.initial.dimension() ||
        spatial_degree == 0u || temporal_degree == 0u) {
        throw std::invalid_argument("Invalid graded SERIES candidate configuration");
    }
    if constexpr (!std::is_same_v<Raw, FloatDP>) {
        using Patch = ValidatedVectorMultivariateTaylorFunctionModel<Raw>;
        if (chart.affine || native_picard_model<Patch>(mapping).precision() != precision)
            throw std::invalid_argument("Native graded SERIES requires matching arithmetic and provenance");
        if (chart.mp_affine) check_mp_series_frame(*chart.mp_affine, chart.initial.dimension(), precision);
        if (!chart.mp_affine && chart.certified_mp_physical_bound)
            throw std::invalid_argument("Physical tube requires native affine SERIES provenance");
    } else {
        if (chart.mp_affine || chart.certified_mp_physical_bound)
            throw std::invalid_argument("MP affine provenance requires a native MP SERIES candidate");
    }
    const auto duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    auto global_bound = [&]() -> std::optional<ClassicalSeriesBound<Raw>> {
        if constexpr (std::is_same_v<Raw, FloatDP>)
            return try_series_interpolation_bound(bounder, field, chart, chart.initial);
        else
            return mp_series_interpolation_bound(bounder, field, chart,
                series_chart_intervals<Raw>(chart.initial, precision), precision);
    }();
    const auto& affine = chart.native_affine<Raw>();
    Vector<ValidatedProcedure> procedure(affine ? affine->physical_field : field);
    auto centre = native_graded_centre<Raw>(procedure, chart, spatial_degree, temporal_degree, precision);
    const auto ranges = global_bound
        ? native_graded_ranges<Raw>(procedure, chart, *global_bound, spatial_degree, temporal_degree, precision)
        : centre;
    auto wide = make_taylor_function_model(
        flow_differential(centre, ranges, spatial_degree, temporal_degree),
        series_reference_domain(chart), sweeper);
    std::optional<Error<Raw>> native_order_error;
    if (observe_order_error && global_bound) {
        auto forward_domain = wide.domain();
        forward_domain[chart.initial.dimension()] = chart.time;
        const auto error = restriction(wide, forward_domain).error();
        if (is_finite(error.raw())) native_order_error = error;
    }
    auto point = series_point_reference(std::move(wide));
    return {duration, field, mapping, chart, spatial_degree, temporal_degree,
            std::move(procedure), std::move(centre), std::move(global_bound), std::move(point),
            std::move(native_order_error)};
}

template<class Raw>
std::optional<IntegrationDetail::TypedClassicalSeriesLeafEvidence<Raw>> certify_native_graded_observation(
    const IntegrationDetail::TypedGradedSeriesStepCandidate<Raw>& candidate,
    std::optional<IntegrationDetail::ClassicalSeriesBound<Raw>> bound,
    const Vector<Bounds<Raw>>& observation) {
    if (!bound) return std::nullopt;
    const auto& chart = candidate.reference_chart;
    const auto precision = candidate.point.precision();
    const auto ranges = native_graded_ranges<Raw>(candidate.procedure, chart, *bound,
        candidate.spatial_degree, candidate.temporal_degree, precision);
    const auto evidence = native_graded_series_coefficients<Raw>(chart, candidate.centre, ranges,
        candidate.spatial_degree, candidate.temporal_degree);
    auto radii = native_series_polynomial_error<Raw>(candidate.point, evidence, observation);
    if (!radii) return std::nullopt;
    return IntegrationDetail::TypedClassicalSeriesLeafEvidence<Raw>{std::move(*bound), std::move(*radii)};
}

} // namespace

ValidatedVectorMultivariateTaylorFunctionModelMP IntegrationDetail::graded_series_centre_polynomial(
    const Vector<ValidatedProcedure>& procedure, const SeriesFlowChart& chart,
    const Sweeper<FloatMP>& sweeper, DegreeType spatial_degree, DegreeType temporal_degree) {
    // The Gronwall point is generated from the selected local proposal
    // field. The independent certificate evaluates the original local field.
    const SeriesFlowChart local{chart.initial, chart.time, chart.parameters};
    const auto centre = native_graded_centre<FloatMP>(procedure, local, spatial_degree,
        temporal_degree, sweeper.precision());
    return make_taylor_function_model(
        flow_differential(centre, centre, spatial_degree, temporal_degree),
        series_reference_domain(local), sweeper);
}

IntegrationDetail::GradedSeriesStepCandidate IntegrationDetail::prepare_graded_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree, const Sweeper<FloatDP>& sweeper,
    bool observe_order_error) {
    return prepare_native_graded_series<FloatDP>(bounder, field, mapping, chart,
        spatial_degree, temporal_degree, sweeper, observe_order_error);
}

IntegrationDetail::MPGradedSeriesStepCandidate IntegrationDetail::prepare_graded_series_candidate(
    const BounderInterface& bounder, const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const SeriesFlowChart& chart,
    DegreeType spatial_degree, DegreeType temporal_degree, const Sweeper<FloatMP>& sweeper,
    bool observe_order_error) {
    return prepare_native_graded_series<FloatMP>(bounder, field, mapping, chart,
        spatial_degree, temporal_degree, sweeper, observe_order_error);
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> IntegrationDetail::evaluate_graded_series_leaf(
    const BounderInterface& bounder, const GradedSeriesStepCandidate& candidate,
    const ExactBoxType& leaf_domain, const ExactBoxType* observed_parameters) {
    return evaluate_graded_series_leaf(bounder, candidate, CarriedStateObservation{
        carried_argument_observation(candidate.mapping, candidate.mapping.domain(), leaf_domain), leaf_domain}, observed_parameters);
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence> IntegrationDetail::evaluate_graded_series_leaf(
    const BounderInterface& bounder, const GradedSeriesStepCandidate& candidate,
    const CarriedStateObservation& state_observation, const ExactBoxType* observed_parameters) {
    const auto& observation = state_observation.states;
    const auto& chart = candidate.reference_chart;
    if (!definitely(subset(observation, chart.initial))) {
        throw std::invalid_argument("Graded SERIES observation outside the reference chart");
    }
    auto bound = definitely(observation == chart.initial)
        ? candidate.global_bound
        : try_series_interpolation_bound(bounder, candidate.field, chart, observation);
    return certify_native_graded_observation<FloatDP>(candidate, std::move(bound),
        cast_singleton(product(observation, chart.time, observed_parameters ? *observed_parameters : chart.parameters)));
}

std::optional<IntegrationDetail::TypedClassicalSeriesLeafEvidence<FloatMP>> IntegrationDetail::evaluate_graded_series_leaf(
    const BounderInterface& bounder, const MPGradedSeriesStepCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters) {
    const auto& chart = candidate.reference_chart;
    const auto precision = candidate.point.precision();
    const auto observed = cast_singleton(states);
    const auto parameter_values = cast_singleton(parameters);
    if (observed.size() != chart.initial.dimension() || parameter_values.size() != chart.parameters.dimension())
        throw std::invalid_argument("Invalid native graded SERIES observation dimensions");
    const auto root = series_chart_intervals<FloatMP>(chart.initial, precision);
    bool same_root = true;
    for (SizeType i = 0u; i != observed.size(); ++i)
        if (observed[i].precision() != precision || observed[i].lower_raw() != root[i].lower_raw() ||
            observed[i].upper_raw() != root[i].upper_raw()) same_root = false;
    auto bound = same_root ? candidate.global_bound
        : mp_series_interpolation_bound(bounder, candidate.field, chart, observed, precision);
    const FloatMPBounds clock(Dyadic(chart.time.lower_bound()), Dyadic(chart.time.upper_bound()), precision);
    return certify_native_graded_observation<FloatMP>(candidate, std::move(bound),
        join(observed, clock, parameter_values));
}

std::optional<std::vector<FloatDP>> IntegrationDetail::series_polynomial_error(
    const FlowStepTaylorModelType& point, const SeriesCoefficientEvidence& evidence,
    const ExactBoxType& observation) {
    if (definitely(observation.is_empty()) || !definitely(subset(observation, evidence.reference_domain)))
        throw std::invalid_argument("Series polynomial evidence uses an incompatible observation");
    return native_series_polynomial_error<FloatDP>(point, evidence, cast_singleton(observation));
}

//! \brief Native self-bounding proposal domain, independent of proof acceptance.
ExactBoxType IntegrationDetail::self_bounding_series_proposal_domain(const IntegrationDetail::SeriesFlowChart& chart) {
    const auto h = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    const auto start = StepSizeType(chart.time.lower_bound());
    const auto widened = cast_exact_box(chart.initial + (cast_singleton(chart.initial) - chart.initial.midpoint()));
    // The centre jet is evaluated at start, and assembly scales its
    // coefficients by the domain radii without translating the jet.
    // A one-sided [start,start+1.5h] chart would use radius 0.75h,
    // underestimating even a constant-velocity displacement on a point box.
    const auto radius = h + hlf(h);
    return product(widened, ExactIntervalType(start - radius, start + radius), chart.parameters);
}

namespace {

// The DP box below is a geometric chart for restriction, not a numerical
// state tube. All certified ranges and comparisons retain native arithmetic.
template<class NativeScalar>
auto native_self_bounding_proposal(const IntegrationDetail::SeriesFlowChart& chart,
    const IntegrationDetail::TypedSeriesDerivatives<NativeScalar>& centre,
    const Sweeper<NativeScalar>& sweeper) {
    return make_taylor_function_model(
        IntegrationDetail::self_bounding_series_proposal_domain(chart), centre, centre, sweeper);
}

template<class NativeScalar, class RangeBox>
bool finite_series_range(const RangeBox& enclosure, typename NativeScalar::PrecisionType precision) {
    const auto bounds = cast_singleton(enclosure);
    for (SizeType j = 0u; j != bounds.size(); ++j) {
        const auto& value = bounds[j];
        if (value.lower_raw().precision() != precision || value.upper_raw().precision() != precision)
            throw std::invalid_argument("Self-bounding SERIES range precision differs");
        if (!is_finite(value.lower_raw()) || !is_finite(value.upper_raw()) ||
            !(value.lower_raw() <= value.upper_raw())) return false;
    }
    return true;
}

template<class NativeScalar, class RangeBox>
IntegrationDetail::ClassicalSeriesBound<NativeScalar> self_bounding_jet_range(const RangeBox& enclosure) {
    if constexpr (std::is_same_v<NativeScalar, FloatDP>) return UpperBoxType(enclosure);
    else return cast_singleton(enclosure);
}

template<class NativeScalar>
IntegrationDetail::TypedSelfBoundingSeriesCandidate<NativeScalar> prepare_native_self_bounding_series(
    const ValidatedVectorMultivariateFunction& field,
    const ValidatedVectorMultivariateFunctionPatch& mapping, const IntegrationDetail::SeriesFlowChart& chart,
    DegreeType truncation_degree, const Sweeper<NativeScalar>& sweeper) {
    using NativePatch = ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar>;
    using RangeBox = typename NativePatch::RangeType;
    const auto n = chart.initial.dimension(), np = chart.parameters.dimension();
    const auto duration = StepSizeType(chart.time.upper_bound()) - StepSizeType(chart.time.lower_bound());
    const auto precision = sweeper.precision();
    if (truncation_degree == 0u || field.result_size() != n || mapping.result_size() != n ||
        (field.argument_size() != n + np && field.argument_size() != n + np + 1u) ||
        chart.initial.is_empty() || !chart.initial.is_bounded() ||
        chart.parameters.is_empty() || !chart.parameters.is_bounded() || !(duration > StepSizeType(0u)))
        throw std::invalid_argument("Invalid self-bounding SERIES configuration");
    if constexpr (!std::is_same_v<NativeScalar, FloatDP>) {
        if (IntegrationDetail::native_picard_model<NativePatch>(mapping).precision() != precision)
            throw std::invalid_argument("Self-bounding SERIES factory and carried precision differ");
        // Validate even an inadmissible supplied tube before proposal construction.
        (void)IntegrationDetail::native_mp_supplied_flow_tube(chart, precision);
    }
    auto centre = native_classical_series_centre<NativeScalar>(field, chart, truncation_degree, precision);
    auto proposal = native_self_bounding_proposal<NativeScalar>(chart, centre, sweeper);
    RangeBox proposed_range(proposal.range());
    // The widened centre-series range is conditional proposal data only.
    // In particular a finite range is not by itself a solution certificate.
    const bool finite_range = finite_series_range<NativeScalar>(proposed_range, precision);
    auto ranges = finite_range
        ? native_classical_series_ranges<NativeScalar>(field, chart,
            self_bounding_jet_range<NativeScalar>(proposed_range), truncation_degree, precision)
        : centre;
    auto point = IntegrationDetail::series_point_reference(make_taylor_function_model(
        series_reference_domain(chart), centre, ranges, sweeper));
    using Candidate = IntegrationDetail::TypedSelfBoundingSeriesCandidate<NativeScalar>;
    std::optional<typename Candidate::FullProposalEvidence> full_evidence;
    if (finite_range)
        full_evidence.emplace(typename Candidate::FullProposalEvidence{
            std::move(proposed_range), std::move(ranges)});
    return {duration, field, mapping, chart, truncation_degree, std::move(centre),
        std::move(proposal), std::move(point), std::move(full_evidence)};
}

//! \brief One conditional Taylor remainder and self-inclusion proof at either precision.
//! \details The restriction chart may outward-enclose native observed states;
//! only the final leaf budget uses the narrower native observations. No
//! external bounder, new point polynomial, or adaptive solve is invoked.
template<class NativeScalar>
std::optional<IntegrationDetail::TypedClassicalSeriesLeafEvidence<NativeScalar>>
certify_native_self_bounding_series(
    const IntegrationDetail::TypedSelfBoundingSeriesCandidate<NativeScalar>& candidate,
    const ExactBoxType& observation_chart,
    const Vector<Bounds<NativeScalar>>& observed_states,
    const Vector<Bounds<NativeScalar>>& observed_parameters) {
    using NativePatch = ValidatedVectorMultivariateTaylorFunctionModel<NativeScalar>;
    using RangeBox = typename NativePatch::RangeType;
    using NativeInterval = typename RangeBox::IntervalType;
    using NativeBounds = Bounds<NativeScalar>;
    const auto& chart = candidate.reference_chart;
    const auto precision = candidate.point.precision();
    if (observed_states.size() != chart.initial.dimension() ||
        observed_parameters.size() != chart.parameters.dimension() ||
        !definitely(subset(observation_chart, chart.initial)))
        throw std::invalid_argument("Self-bounding SERIES observation outside reference chart");

    auto interpolation = observation_chart;
    for (SizeType j = 0u; j != interpolation.dimension(); ++j) {
        const auto centre = chart.initial[j].midpoint();
        interpolation[j] = hull(interpolation[j], ExactIntervalType(centre, centre));
    }
    const IntegrationDetail::SeriesFlowChart observed_chart{interpolation, chart.time, chart.parameters};
    const auto proposal_domain = IntegrationDetail::self_bounding_series_proposal_domain(observed_chart);
    if (!definitely(subset(proposal_domain, candidate.proposal.domain()))) return std::nullopt;
    const bool full_interpolation = definitely(interpolation == chart.initial);
    const bool reuse = full_interpolation && candidate.full_proposal_evidence.has_value();
    const RangeBox bound(reuse ? candidate.full_proposal_evidence->range
        : (full_interpolation ? candidate.proposal.range()
            : candidate.proposal.range(proposal_domain, BoundingMethod::Bernstein, 0u)));
    if (!finite_series_range<NativeScalar>(bound, precision)) return std::nullopt;
    const auto interpolation_states = series_chart_intervals<NativeScalar>(interpolation, precision);
    const auto bound_values = cast_singleton(bound);
    for (SizeType j = 0u; j != interpolation_states.size(); ++j)
        if (!refines(interpolation_states[j], bound_values[j])) return std::nullopt;

    // Retain full reference parameter/time evidence in the interpolation
    // theorem. Narrowing the correlated parameters is only for the leaf error.
    auto jet_bound = self_bounding_jet_range<NativeScalar>(bound);
    const auto coefficients = [&]() {
        // The generation jet used exactly this range, field, degree,
        // time and full parameter chart. It is still conditional evidence:
        // the self-inclusion and hard-bound checks below remain mandatory.
        if (reuse)
            return native_classical_series_coefficients<NativeScalar>(
                chart, candidate.centre, candidate.full_proposal_evidence->derivatives);
        const auto ranges = native_classical_series_ranges<NativeScalar>(candidate.field, chart,
            jet_bound, candidate.degree, precision);
        return native_classical_series_coefficients<NativeScalar>(chart, candidate.centre, ranges);
    }();
    const auto interpolation_tube = product(interpolation, chart.time, chart.parameters);
    const auto inclusion_radii = native_series_polynomial_error<NativeScalar>(candidate.point, coefficients,
        series_chart_intervals<NativeScalar>(interpolation_tube, precision));
    if (!inclusion_radii) return std::nullopt;

    // This is a range enclosure of the conditional Taylor series, not a
    // validated local patch. Existence precedes any returned error radius.
    RangeBox enclosure(candidate.point.range(interpolation_tube, BoundingMethod::Bernstein, 0u));
    for (SizeType j = 0u; j != enclosure.dimension(); ++j) {
        const auto& radius = (*inclusion_radii)[j];
        enclosure[j] = enclosure[j] + NativeInterval(-radius, radius);
    }
    if (!finite_series_range<NativeScalar>(enclosure, precision) || !refines(enclosure, bound))
        return std::nullopt;
    // A prescribed hard bound is an independent acceptance constraint.
    // Internal existence evidence must not be reinterpreted as a hard bound.
    if (!chart.supplied_bound_is_existence_evidence) {
        if constexpr (std::is_same_v<NativeScalar, FloatDP>) {
            if (chart.supplied_mp_bound)
                throw std::invalid_argument("Native MP state tube requires MP SERIES proof");
            if (chart.supplied_bound &&
                !definitely(subset(cast_exact_box(UpperBoxType(enclosure)), cast_exact_box(*chart.supplied_bound))))
                return std::nullopt;
        } else {
            if (!IntegrationDetail::native_mp_supplied_flow_tube_contains(chart, cast_singleton(enclosure)))
                return std::nullopt;
        }
    }

    const NativeBounds clock(Dyadic(chart.time.lower_bound()), Dyadic(chart.time.upper_bound()), precision);
    auto radii = native_series_polynomial_error<NativeScalar>(candidate.point, coefficients,
        join(observed_states, clock, observed_parameters));
    if (!radii) return std::nullopt;
    return IntegrationDetail::TypedClassicalSeriesLeafEvidence<NativeScalar>{std::move(jet_bound), std::move(*radii)};
}

} // namespace

//! \brief One global centre-series bound proposal, not a validated flow.
FlowStepTaylorModelType IntegrationDetail::self_bounding_series_proposal(
    const IntegrationDetail::SeriesFlowChart& chart, const IntegrationDetail::SeriesDerivatives& centre,
    const Sweeper<FloatDP>& sweeper) {
    return native_self_bounding_proposal<FloatDP>(chart, centre, sweeper);
}

IntegrationDetail::SelfBoundingSeriesCandidate IntegrationDetail::prepare_self_bounding_series_candidate(
    const ValidatedVectorMultivariateFunction& field, const ValidatedVectorMultivariateFunctionPatch& mapping,
    const SeriesFlowChart& chart, DegreeType truncation_degree, const Sweeper<FloatDP>& sweeper) {
    return prepare_native_self_bounding_series<FloatDP>(field, mapping, chart, truncation_degree, sweeper);
}

IntegrationDetail::MPSelfBoundingSeriesCandidate IntegrationDetail::prepare_self_bounding_series_candidate(
    const ValidatedVectorMultivariateFunction& field, const ValidatedVectorMultivariateFunctionPatch& mapping,
    const SeriesFlowChart& chart, DegreeType truncation_degree, const Sweeper<FloatMP>& sweeper) {
    return prepare_native_self_bounding_series<FloatMP>(field, mapping, chart, truncation_degree, sweeper);
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence>
IntegrationDetail::evaluate_self_bounding_series_leaf(
    const SelfBoundingSeriesCandidate& candidate, const ExactBoxType& leaf,
    const ExactBoxType* observed_parameters) {
    return evaluate_self_bounding_series_leaf(candidate, CarriedStateObservation{
        carried_argument_observation(candidate.mapping, candidate.mapping.domain(), leaf), leaf}, observed_parameters);
}

std::optional<IntegrationDetail::ClassicalSeriesLeafEvidence>
IntegrationDetail::evaluate_self_bounding_series_leaf(
    const SelfBoundingSeriesCandidate& candidate, const CarriedStateObservation& state_observation,
    const ExactBoxType* observed_parameters) {
    const auto& chart = candidate.reference_chart;
    const auto& observation = state_observation.states;
    if (observed_parameters && !definitely(subset(*observed_parameters, chart.parameters)))
        throw std::invalid_argument("Self-bounding SERIES parameters outside reference chart");
    return certify_native_self_bounding_series<FloatDP>(candidate, observation, cast_singleton(observation),
        cast_singleton(observed_parameters ? *observed_parameters : chart.parameters));
}

std::optional<IntegrationDetail::TypedClassicalSeriesLeafEvidence<FloatMP>>
IntegrationDetail::evaluate_self_bounding_series_leaf(
    const MPSelfBoundingSeriesCandidate& candidate,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& states,
    const ValidatedVectorMultivariateTaylorFunctionModelMP::RangeType& parameters) {
    const auto precision = candidate.point.precision();
    // Only the restriction subdomain is rounded outward to the fixed DP
    // function chart. The retained observations and proof remain native MP.
    const auto observation_chart = enclosing_function_chart(states, candidate.reference_chart.initial, precision);
    (void)enclosing_function_chart(parameters, candidate.reference_chart.parameters, precision);
    return certify_native_self_bounding_series<FloatMP>(candidate, observation_chart,
        cast_singleton(states), cast_singleton(parameters));
}

} // namespace Ariadne
