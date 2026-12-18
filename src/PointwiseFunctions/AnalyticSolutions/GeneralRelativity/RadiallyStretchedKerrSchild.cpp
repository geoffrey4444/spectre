// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/RadiallyStretchedKerrSchild.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Options/ParseError.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ContainerHelpers.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeWithValue.hpp"
#include "Utilities/StdArrayHelpers.hpp"

namespace gr::Solutions {
RadiallyStretchedKerrSchild::RadiallyStretchedKerrSchild(
    const double mass, const std::array<double, 3>& spin,
    const std::array<double, 3>& center,
    const std::optional<double> horizon_gap, const double transition_start,
    const double transition_end, const Options::Context& context)
    : kerr_(mass, spin, center, {}, context),
      start_(transition_start),
      end_(transition_end) {
  const double chi = magnitude(spin);
  if (not std::isfinite(mass) or not std::isfinite(chi) or mass <= 0. or
      chi <= 0. or chi >= 1.) {
    PARSE_ERROR(context, "Require positive mass and 0 < |Spin| < 1.");
  }
  const double native_gap = 2. * mass * sqrt((1. - chi) * (1. + chi));
  const double gap = horizon_gap.value_or(native_gap);
  if (not std::isfinite(gap) or gap < native_gap or gap >= 2. * mass) {
    PARSE_ERROR(context, "HorizonGap must be at least the native gap "
                             << native_gap << " and less than twice the mass.");
  }
  if (not std::isfinite(start_) or not std::isfinite(end_) or
      start_ < mass + 0.5 * gap or end_ <= start_) {
    PARSE_ERROR(context,
                "Require outer horizon <= TransitionStart < TransitionEnd.");
  }
  slope_ = native_gap / gap;
}

RadiallyStretchedKerrSchild::RadiallyStretchedKerrSchild(
    const double mass, const std::array<double, 3>& spin,
    const std::array<double, 3>& center,
    const std::optional<double> horizon_gap,
    const std::array<double, 2>& spherical_polynomial,
    const Options::Context& context)
    : RadiallyStretchedKerrSchild(mass, spin, center, horizon_gap,
                                  spherical_polynomial[0],
                                  spherical_polynomial[1], context) {
  const double chi = magnitude(spin);
  const double outer_radius =
      mass +
      0.5 * horizon_gap.value_or(2. * mass * sqrt((1. - chi) * (1. + chi)));
  if (start_ < std::hypot(outer_radius, mass * chi)) {
    PARSE_ERROR(context,
                "SphericalPolynomial must start at or outside the "
                "equator of the outer horizon.");
  }
  spherical_polynomial_ = true;
}

void RadiallyStretchedKerrSchild::pup(PUP::er& p) {
  kerr_.pup(p);
  p | slope_;
  p | start_;
  p | end_;
  p | spherical_polynomial_;
}

namespace {
// Value and first two derivatives with respect to the transition radius.
struct Switch {
  double value;
  double first;
  double second;
};

Switch transition(const double radius, const double start, const double end,
                  const bool spherical_polynomial) {
  if (radius <= start) {
    return {.value = 0., .first = 0., .second = 0.};
  }
  if (radius >= end) {
    return {.value = 1., .first = 0., .second = 0.};
  }
  const double width = end - start;
  const double u = (radius - start) / width;
  const double v = (end - radius) / width;
  if (spherical_polynomial) {
    // Evaluate the smaller tail using S(1-u) = 1-S(u).
    const double t = std::min(u, v);
    const double tail =
        pow<5>(t) * (126. + t * (-420. + t * (540. + t * (-315. + 70. * t))));
    return {.value = u <= v ? tail : 1. - tail,
            .first = 630. * pow<4>(u * v) / width,
            .second = 2520. * cube(u * v) * (v - u) / square(width)};
  }
  const double z = 1. / v - 1. / u;
  const double tail = exp(-abs(z));
  if (tail == 0.) {
    return {.value = z < 0. ? 0. : 1., .first = 0., .second = 0.};
  }
  const double step = (z < 0. ? tail : 1.) / (1. + tail);
  const double step_times_complement = tail / square(1. + tail);
  const double dz = (1. / square(v) + 1. / square(u)) / width;
  const double ddz = 2. * (1. / cube(v) - 1. / cube(u)) / square(width);
  return {
      .value = step,
      .first = step_times_complement * dz,
      .second = step_times_complement * (ddz + (1. - 2. * step) * square(dz))};
}
}  // namespace

template <typename T, typename Fr>
auto RadiallyStretchedKerrSchild::all_variables(const tnsr::I<T, 3, Fr>& x,
                                                const double t) const
    -> Fields<T, Fr> {
  const auto& center = kerr_.center();
  const auto a = kerr_.mass() * kerr_.dimensionless_spin();
  const double a_sq = dot(a, a);
  auto y = x;
  for (size_t i = 0; i < 3; ++i) {
    y.get(i) -= gsl::at(center, i);
  }
  const T rho_sq = square(get<0>(y)) + square(get<1>(y)) + square(get<2>(y));
  const T b = rho_sq - a_sq;
  if (min(spherical_polynomial_ ? rho_sq : b) >= square(end_)) {
    return kerr_.variables(x, t, tags<T, Fr>{});
  }
  const T q = a[0] * get<0>(y) + a[1] * get<1>(y) + a[2] * get<2>(y);
  const T discriminant = sqrt(square(b) + 4. * square(q));
  T radius = make_with_value<T>(b, 0.);
  T stretch = radius;
  T d_stretch = radius;
  T dd_stretch = radius;
  const T rho = sqrt(rho_sq);
  for (size_t n = 0; n < get_size(b); ++n) {
    const double bn = get_element(b, n);
    const double dn = get_element(discriminant, n);
    const double rn =
        sqrt(bn >= 0. ? 0.5 * (bn + dn)
                      : 2. * square(get_element(q, n)) / (dn - bn));
    get_element(radius, n) = rn;
    const auto step =
        transition(spherical_polynomial_ ? get_element(rho, n) : rn, start_,
                   end_, spherical_polynomial_);
    get_element(stretch, n) = slope_ + (1. - slope_) * step.value;
    get_element(d_stretch, n) = (1. - slope_) * step.first;
    get_element(dd_stretch, n) = (1. - slope_) * step.second;
  }

  // f is the old oblate radius. The switch argument is either R or rho.
  const T offset = radius - kerr_.mass();
  const T f = radius + offset * (stretch - 1.);
  const T r_sq = square(radius);
  const T f_sq = square(f);
  const T p = sqrt((f_sq + a_sq) / (r_sq + a_sq));
  const T h = f / radius;
  const T axial_projection = q / a_sq;
  const T inv_rd = 1. / (radius * discriminant);
  const T z = q / radius;  // |a| cos(theta), invariant under the map.
  T df_d_radius = stretch;
  if (spherical_polynomial_) {
    df_d_radius += offset * d_stretch * radius / rho;
  } else {
    df_d_radius += offset * d_stretch;
  }
  // At fixed oblate angles the volume element is proportional to R^2+z^2.
  const T determinant = df_d_radius * (f_sq + square(z)) / (r_sq + square(z));

  tnsr::I<T, 3, Fr> old_x{};
  tnsr::I<T, 3, Fr> axial{};
  tnsr::I<T, 3, Fr> transverse{};
  tnsr::i<T, 3, Fr> normal{};
  tnsr::i<T, 3, Fr> d_arg{};
  tnsr::i<T, 3, Fr> df{};
  tnsr::i<T, 3, Fr> dp{};
  tnsr::i<T, 3, Fr> dh{};
  tnsr::i<T, 3, Fr> old_normal{};
  tnsr::i<T, 3, Fr> inverse_normal{};
  for (size_t i = 0; i < 3; ++i) {
    const double ai = gsl::at(a, i);
    axial.get(i) = ai * axial_projection;
    transverse.get(i) = y.get(i) - axial.get(i);
    const T mapped = p * transverse.get(i) + h * axial.get(i);
    old_x.get(i) = gsl::at(center, i) + mapped;
    normal.get(i) = (y.get(i) * r_sq + q * ai) * inv_rd;
    if (spherical_polynomial_) {
      d_arg.get(i) = y.get(i) / rho;
    } else {
      d_arg.get(i) = normal.get(i);
    }
    df.get(i) = stretch * normal.get(i) + offset * d_stretch * d_arg.get(i);
    dp.get(i) = (f * df.get(i) - square(p) * radius * normal.get(i)) /
                (p * (r_sq + a_sq));
    dh.get(i) = (df.get(i) - h * normal.get(i)) / radius;

    // Differentiate the inverse relation in the old Cartesian coordinates.
    // d rho = (R dR - z dz)/rho and dz = (a.dX - z df)/f.
    old_normal.get(i) = (f * mapped + z * ai) / (f_sq + square(z));
    inverse_normal.get(i) = old_normal.get(i);
    if (spherical_polynomial_) {
      inverse_normal.get(i) +=
          offset * d_stretch * z * (ai - z * old_normal.get(i)) / (rho * f);
    }
    inverse_normal.get(i) /= df_d_radius;
  }
  tnsr::Ij<T, 3, Fr> jac{};
  tnsr::Ij<T, 3, Fr> inv_jac{};
  tnsr::Ijj<T, 3, Fr> hessian{};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      const double parallel = gsl::at(a, i) * gsl::at(a, j) / a_sq;
      const double perpendicular = (i == j ? 1. : 0.) - parallel;
      jac.get(i, j) = p * perpendicular + h * parallel +
                      dp.get(j) * transverse.get(i) + dh.get(j) * axial.get(i);
      // Differentiate the reciprocal scalings 1/p and 1/h in the old chart.
      inv_jac.get(i, j) =
          perpendicular / p + parallel / h +
          transverse.get(i) * (radius * inverse_normal.get(j) / (r_sq + a_sq) -
                               f * old_normal.get(j) / (f_sq + a_sq)) +
          axial.get(i) *
              (inverse_normal.get(j) / radius - old_normal.get(j) / f);
    }
  }
  for (size_t j = 0; j < 3; ++j) {
    for (size_t k = j; k < 3; ++k) {
      // Twice differentiate R^4 - b R^2 - q^2 = 0.
      const T d2_radius =
          inv_rd *
          ((j == k ? 1. : 0.) * r_sq + gsl::at(a, j) * gsl::at(a, k) +
           2. * radius * (y.get(j) * normal.get(k) + y.get(k) * normal.get(j)) -
           (discriminant + 4. * r_sq) * normal.get(j) * normal.get(k));
      T d2_arg = d2_radius;
      if (spherical_polynomial_) {
        d2_arg = ((j == k ? 1. : 0.) - d_arg.get(j) * d_arg.get(k)) / rho;
      }
      const T ddf =
          stretch * d2_radius +
          d_stretch * (normal.get(j) * d_arg.get(k) +
                       normal.get(k) * d_arg.get(j) + offset * d2_arg) +
          offset * dd_stretch * d_arg.get(j) * d_arg.get(k);
      // Differentiate p^2 (R^2 + a^2) = f^2 + a^2 and h R = f.
      const T ddp =
          (df.get(j) * df.get(k) + f * ddf -
           square(p) * (normal.get(j) * normal.get(k) + radius * d2_radius) -
           2. * p * radius *
               (dp.get(j) * normal.get(k) + dp.get(k) * normal.get(j)) -
           (r_sq + a_sq) * dp.get(j) * dp.get(k)) /
          (p * (r_sq + a_sq));
      const T ddh = (ddf - h * d2_radius - dh.get(j) * normal.get(k) -
                     dh.get(k) * normal.get(j)) /
                    radius;
      for (size_t i = 0; i < 3; ++i) {
        hessian.get(i, j, k) =
            (i == j ? 1. : 0.) * dp.get(k) +
            (dh.get(k) - dp.get(k)) * (gsl::at(a, i) * gsl::at(a, j) / a_sq) +
            (i == k ? 1. : 0.) * dp.get(j) +
            (dh.get(j) - dp.get(j)) * (gsl::at(a, i) * gsl::at(a, k) / a_sq) +
            ddp * transverse.get(i) + ddh * axial.get(i);
      }
    }
  }

  using Shift = gr::Tags::Shift<T, 3, Fr>;
  using Metric = gr::Tags::SpatialMetric<T, 3, Fr>;
  using InverseMetric = gr::Tags::InverseSpatialMetric<T, 3, Fr>;
  using Curvature = gr::Tags::ExtrinsicCurvature<T, 3, Fr>;
  const auto old = kerr_.variables(old_x, t, tags<T, Fr>{});
  auto result = old;
  auto& shift = get<Shift>(result);
  tenex::evaluate<ti::I>(make_not_null(&shift),
                         inv_jac(ti::I, ti::j) * get<Shift>(old)(ti::J));
  tenex::evaluate<ti::i>(
      make_not_null(&get<DerivLapse<T, Fr>>(result)),
      jac(ti::J, ti::i) * get<DerivLapse<T, Fr>>(old)(ti::j));
  const auto shift_derivative = tenex::evaluate<ti::i, ti::J>(
      jac(ti::K, ti::i) * get<DerivShift<T, Fr>>(old)(ti::k, ti::J) -
      hessian(ti::J, ti::i, ti::k) * shift(ti::K));
  tenex::evaluate<ti::i, ti::J>(
      make_not_null(&get<DerivShift<T, Fr>>(result)),
      inv_jac(ti::J, ti::k) * shift_derivative(ti::i, ti::K));
  const auto metric_jac = tenex::evaluate<ti::i, ti::j>(
      get<Metric>(old)(ti::i, ti::k) * jac(ti::K, ti::j));
  tenex::evaluate<ti::i, ti::j>(make_not_null(&get<Metric>(result)),
                                jac(ti::K, ti::i) * metric_jac(ti::k, ti::j));
  tenex::evaluate<ti::i, ti::j>(make_not_null(&get<Curvature>(result)),
                                jac(ti::K, ti::i) *
                                    get<Curvature>(old)(ti::k, ti::l) *
                                    jac(ti::L, ti::j));
  tenex::evaluate<ti::I, ti::J>(make_not_null(&get<InverseMetric>(result)),
                                inv_jac(ti::I, ti::k) *
                                    get<InverseMetric>(old)(ti::K, ti::L) *
                                    inv_jac(ti::J, ti::l));
  tenex::evaluate<ti::k, ti::i, ti::j>(
      make_not_null(&get<DerivSpatialMetric<T, Fr>>(result)),
      get<DerivSpatialMetric<T, Fr>>(old)(ti::l, ti::m, ti::n) *
              jac(ti::L, ti::k) * jac(ti::M, ti::i) * jac(ti::N, ti::j) +
          hessian(ti::L, ti::k, ti::i) * metric_jac(ti::l, ti::j) +
          hessian(ti::L, ti::k, ti::j) * metric_jac(ti::l, ti::i));
  get(get<gr::Tags::SqrtDetSpatialMetric<T>>(result)) *= determinant;
  return result;
}

#define INSTANTIATE(_, data)                                                 \
  template RadiallyStretchedKerrSchild::Fields<BOOST_PP_TUPLE_ELEM(0, data), \
                                               BOOST_PP_TUPLE_ELEM(1, data)> \
  RadiallyStretchedKerrSchild::all_variables(                                \
      const tnsr::I<BOOST_PP_TUPLE_ELEM(0, data), 3,                         \
                    BOOST_PP_TUPLE_ELEM(1, data)>&,                          \
      double) const;
GENERATE_INSTANTIATIONS(INSTANTIATE, (double, DataVector),
                        (Frame::Grid, Frame::Inertial, Frame::Distorted))
#undef INSTANTIATE
}  // namespace gr::Solutions
