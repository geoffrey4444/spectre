// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <optional>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/ExtractPoint.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/PointwiseFunctions/AnalyticSolutions/GeneralRelativity/VerifyGrSolution.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/RadiallyStretchedKerrSchild.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/StdArrayHelpers.hpp"

namespace {
using Solution = gr::Solutions::RadiallyStretchedKerrSchild;
using Kerr = gr::Solutions::KerrSchild;

// Minimum propagating characteristic speed for the outward domain normal
// on an ellipsoid. The normal points into the excised region.
template <typename Background>
double excision_speed(const Background& background, const double polar_radius,
                      const double equatorial_radius, const double theta) {
  const tnsr::I<double, 3> x{
      {{equatorial_radius * sin(theta), 0., polar_radius * cos(theta)}}};
  const std::array<double, 3> outward_from_hole{
      {sin(theta) / equatorial_radius, 0., cos(theta) / polar_radius}};
  using Lapse = gr::Tags::Lapse<double>;
  using Shift = gr::Tags::Shift<double, 3>;
  using Inverse = gr::Tags::InverseSpatialMetric<double, 3>;
  const auto fields =
      background.variables(x, 0., tmpl::list<Lapse, Shift, Inverse>{});
  double norm_squared = 0.;
  double normal_shift = 0.;
  for (size_t i = 0; i < 3; ++i) {
    normal_shift += get<Shift>(fields).get(i) * gsl::at(outward_from_hole, i);
    for (size_t j = 0; j < 3; ++j) {
      norm_squared += get<Inverse>(fields).get(i, j) *
                      gsl::at(outward_from_hole, i) *
                      gsl::at(outward_from_hole, j);
    }
  }
  return normal_shift / sqrt(norm_squared) - get(get<Lapse>(fields));
}

// Cartesian form of an oblate spheroid, rotated away from the coordinate axes.
tnsr::I<double, 3> oblate_point(const double radius, const double cos_theta,
                                const double a,
                                const std::array<double, 3>& center) {
  const double transverse =
      sqrt((square(radius) + square(a)) * (1. - square(cos_theta)));
  const double axial = radius * cos_theta;
  return tnsr::I<double, 3>{
      {{center[0] + 0.8 * transverse + 0.6 * axial, center[1],
        center[2] - 0.6 * transverse + 0.8 * axial}}};
}

void test_polynomial() {
  const double chi = 0.9999;
  const std::array<double, 3> spin{{0.6 * chi, 0., 0.8 * chi}};
  const std::array<double, 3> center{{0.4, -0.2, 0.1}};
  const Solution solution{1., spin, center, 0.5, {{2.5, 8.5}}};
  const Kerr kerr{1., spin, center};
  test_serialization(solution);
  test_copy_semantics(solution);
  CHECK(solution != Solution{1., spin, center, 0.5, 2.5, 8.5});
  const auto parsed = TestHelpers::test_creation<Solution>(
      "Mass: 1.\nSpin: [0., 0., 0.9999]\nCenter: [0., 0., 0.]\n"
      "HorizonGap: 0.08\nSphericalPolynomial: [2.5, 8.5]");
  CHECK(parsed == Solution{1., {{0., 0., chi}}, {}, 0.08, {{2.5, 8.5}}});
  CHECK_THROWS_WITH((Solution{1., spin, center, 0.5, {{1.5, 8.5}}}),
                    Catch::Matchers::ContainsSubstring("equator"));

  // Compare several latitudes on each sphere to ordinary Kerr at the
  // corresponding oblate radius. The angular dependence enters the volume
  // Jacobian through d rho/dR at fixed oblate latitude.
  const double slope =
      4. * sqrt((1. - magnitude(spin)) * (1. + magnitude(spin)));
  using Lapse = gr::Tags::Lapse<double>;
  using Volume = gr::Tags::SqrtDetSpatialMetric<double>;
  for (const double c : {0., 0.35, 1.}) {
    for (const double u : {0., 0.25, 0.5, 0.75, 1.}) {
      CAPTURE(c, u);
      const double rho = 2.5 + 6. * u;
      const double radius = sqrt(square(rho) - square(chi) * (1. - square(c)));
      const double step = pow<5>(u) * (126. - 420. * u + 540. * square(u) -
                                       315. * cube(u) + 70. * pow<4>(u));
      const double w = slope + (1. - slope) * step;
      const double f = 1. + (radius - 1.) * w;
      const double df = w + (radius - 1.) * (1. - slope) * 105. *
                                pow<4>(u * (1. - u)) * radius / rho;
      const auto x = oblate_point(radius, c, chi, center);
      const auto fields =
          solution.variables(x, 0., tmpl::list<Lapse, Volume>{});
      const auto old = kerr.variables(oblate_point(f, c, chi, center), 0.,
                                      tmpl::list<Lapse, Volume>{});
      CHECK(get(get<Lapse>(fields)) == approx(get(get<Lapse>(old))));
      CHECK(get(get<Volume>(fields)) ==
            approx(df * (square(f) + square(chi * c)) /
                   (square(radius) + square(chi * c)) * get(get<Volume>(old))));
      TestHelpers::VerifyGrSolution::verify_consistency(solution, 0., x, 1.e-4,
                                                        1.e-7);
    }
  }
  // Off-axis patches test mixed derivatives on both sides of the midpoint.
  for (const std::array<double, 3>& lower :
       {std::array<double, 3>{{3.8, 0.6, 0.9}}, {{6.8, -0.3, 1.4}}}) {
    const std::array<double, 3> upper{
        {lower[0] + 0.02, lower[1] + 0.02, lower[2] + 0.02}};
    TestHelpers::VerifyGrSolution::verify_time_independent_einstein_solution(
        solution, 8, lower, upper, 3.e-6);
  }
}

void test_surfaces(const double chi) {
  const double mass = 1.3;
  const double a = mass * chi;
  const double gap = 0.5 * mass;
  const std::array<double, 3> spin{{0.6 * chi, 0., 0.8 * chi}};
  const std::array<double, 3> center{{0.4, -0.2, 0.1}};
  const double slope =
      2. * mass * sqrt((1. - magnitude(spin)) * (1. + magnitude(spin))) / gap;
  const Solution solution{mass, spin, center, gap, 1.5 * mass, 4. * mass};
  const Kerr kerr{mass, spin, center};
  using Lapse = gr::Tags::Lapse<double>;
  using Volume = gr::Tags::SqrtDetSpatialMetric<double>;
  for (const double radius : {mass - gap / 2., mass, mass + gap / 2.,
                              1.5 * mass, 2.75 * mass, 4. * mass, 5. * mass}) {
    // At the midpoint the sigmoid and its u-derivative are 1/2 and 2.
    const bool midpoint = (radius == 2.75 * mass);
    const double local_stretch = midpoint ? 0.5 * (1. + slope) : slope;
    const double old_radius =
        radius >= 4. * mass ? radius : mass + local_stretch * (radius - mass);
    const double derivative =
        radius >= 4. * mass
            ? 1.
            : local_stretch +
                  (midpoint ? 2. * (1. - slope) * (radius - mass) / (2.5 * mass)
                            : 0.);
    for (const double c : {0., 0.35, 1.}) {
      CAPTURE(chi, radius, c);
      const auto vars = solution.variables(oblate_point(radius, c, a, center),
                                           0., tmpl::list<Lapse, Volume>{});
      const auto old = kerr.variables(oblate_point(old_radius, c, a, center),
                                      0., tmpl::list<Lapse, Volume>{});
      CHECK(get(get<Lapse>(vars)) == approx(get(get<Lapse>(old))));
      const double det = derivative * (square(old_radius) + square(a * c)) /
                         (square(radius) + square(a * c));
      CHECK(get(get<Volume>(vars)) == approx(det * get(get<Volume>(old))));
    }
  }
  // A single vectorized call samples all branches of the transition.
  const std::array<double, 4> radii{{mass, 1.7 * mass, 3.2 * mass, 5. * mass}};
  tnsr::I<DataVector, 3> points{radii.size()};
  for (size_t n = 0; n < radii.size(); ++n) {
    const auto point = oblate_point(gsl::at(radii, n), 0.5, a, center);
    for (size_t d = 0; d < 3; ++d) {
      points.get(d)[n] = point.get(d);
    }
  }
  for (const auto& background :
       {solution,
        Solution{mass, spin, center, gap, {{1.7 * mass, 4. * mass}}}}) {
    const auto batch =
        background.variables(points, 0., Solution::tags<DataVector>{});
    for (size_t n = 0; n < radii.size(); ++n) {
      const auto point = oblate_point(gsl::at(radii, n), 0.5, a, center);
      const auto vars =
          background.variables(point, 0., Solution::tags<double>{});
      tmpl::for_each<
          tmpl::range<size_t, 0, tmpl::size<Solution::tags<double>>::value>>(
          [&](auto index) {
            using Single = tmpl::at<Solution::tags<double>,
                                    typename decltype(index)::type>;
            using Batch = tmpl::at<Solution::tags<DataVector>,
                                   typename decltype(index)::type>;
            CHECK_ITERABLE_APPROX(extract_point(get<Batch>(batch), n),
                                  get<Single>(vars));
          });
    }
  }
}

SPECTRE_TEST_CASE(
    "Unit.PointwiseFunctions.AnalyticSolutions.Gr.RadiallyStretchedKerrSchild",
    "[Unit][PointwiseFunctions]") {
  test_surfaces(0.99);
  test_surfaces(0.9999);
  test_polynomial();
  for (const std::array<double, 3>& parameters :
       {std::array<double, 3>{{0.99, 0.5, 1.02}},
        {{0.999, 0.5, 1.02}},
        {{0.9999, 0.5, 1.02}},
        {{0.9999, 0.5, 1.08}},
        {{0.9999, 0.5, 1.09}},
        {{0.9999, 0.08, 1.01}}}) {
    const auto& [chi, gap, excision_radius] = parameters;
    const std::array<double, 3> axial_spin{{0., 0., chi}};
    const double outer_radius = 1. + 0.5 * gap;
    const double excision_equator =
        excision_radius * std::hypot(1., chi / outer_radius);
    CAPTURE(chi, gap, excision_radius);
    for (const auto& background :
         {Solution{1., axial_spin, {}, gap, 2.5, 8.},
          Solution{1., axial_spin, {}, gap, {{2.5, 8.5}}}}) {
      for (size_t i = 0; i <= 32; ++i) {
        const double theta = 0.5 * M_PI * static_cast<double>(i) / 32.;
        CAPTURE(theta);
        // Both constant-R horizons are null. The excision ellipsoid is a
        // scaled copy of the outer horizon and generally has a different
        // normal.
        for (const double radius : {1. - 0.5 * gap, outer_radius}) {
          CHECK(excision_speed(background, radius, std::hypot(radius, chi),
                               theta) == approx(0.).margin(1.e-12));
        }
        CHECK(excision_speed(background, excision_radius, excision_equator,
                             theta) > 0.);
      }
    }
    CHECK(excision_speed(Kerr{1., axial_spin, {}}, excision_radius,
                         excision_equator, 0.5 * M_PI) < 0.);
  }
  const Solution near_extremal{1., {{0., 0., 0.9999}}, {}, 0.5, 2.5, 8.};
  TestHelpers::VerifyGrSolution::verify_time_independent_einstein_solution(
      near_extremal, 8, {{1.58, 0.1, 0.1}}, {{1.60, 0.12, 0.12}}, 3.e-6);
  const std::array<double, 3> spin{{0., 0., 0.99}};
  const std::array<double, 3> center{};
  const Solution stretched{1., spin, center, 0.5, 1.5, 4.};
  test_serialization(stretched);
  test_copy_semantics(stretched);
  const auto automatic = TestHelpers::test_creation<Solution>(
      "Mass: 1.0\nSpin: [0, 0, 0.99]\nCenter: [0, 0, 0]\n"
      "HorizonGap: Auto\nTransitionStart: 1.5\nTransitionEnd: 4.0");
  const Kerr kerr{1., spin, center};
  for (const std::array<double, 3>& lower :
       {std::array<double, 3>{{1.2, 0.3, 0.7}},
        {{2.3, -0.4, 1.0}},
        {{4.5, 0.2, -0.5}}}) {
    const tnsr::I<double, 3> point{lower};
    CHECK(automatic.variables(point, 0., Solution::tags<double>{}) ==
          kerr.variables(point, 0., Solution::tags<double>{}));
    TestHelpers::VerifyGrSolution::verify_consistency(stretched, 0., point,
                                                      1.e-4, 1.e-8);
    const std::array<double, 3> upper{
        {lower[0] + 0.02, lower[1] + 0.02, lower[2] + 0.02}};
    TestHelpers::VerifyGrSolution::verify_time_independent_einstein_solution(
        stretched, 8, lower, upper, 1.e-8);
  }
  CHECK_THROWS_WITH((Solution{1., spin, center, 0.1, 1.5, 4.}),
                    Catch::Matchers::ContainsSubstring("HorizonGap"));
  CHECK_THROWS_WITH((Solution{1., spin, center, 0.5, 1.1, 4.}),
                    Catch::Matchers::ContainsSubstring("TransitionStart"));
  CHECK_THROWS_WITH((Solution{1., {{0., 0., 1.}}, center, 0.5, 1.5, 4.}),
                    Catch::Matchers::ContainsSubstring("Spin"));
}
}  // namespace
