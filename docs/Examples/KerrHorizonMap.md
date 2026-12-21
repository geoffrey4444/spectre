\cond NEVER
Distributed under the MIT License.
See LICENSE.txt for details.
\endcond
# Resolving the Kerr horizon gap on spherical shells {#example_kerr_horizon_map}

Run `EvolveGhSingleBlackHole` with
`tests/InputFiles/GeneralizedHarmonic/KerrHorizonMap.yaml` for an unforced
black hole with \f$M=1\f$ and \f$\chi=0.9999\f$. The initial data and
analytic gauge use ordinary Kerr-Schild coordinates. The radial stretching
is part of the grid map, so the evolution variables retain their inertial
components. The input includes all data needed to initialize the maps.

## Choosing the grid

Let \f$q\f$ be the Euclidean grid radius, \f$q_0\f$ the inner radius,
and \f$q_1\f$ the first radial partition. In the inner shells set

\f{align}
 r_\pm &= M(1\pm\sqrt{1-\chi^2}), &
 x &= \frac{r-r_+}{r_+-r_-}
    = x_0 + (x_1-x_0)\frac{q-q_0}{q_1-q_0}.
\f}

Set `ExcisionX` to \f$-1<x_0<0\f$ and `FirstShellEndX` to
\f$x_1>0\f$. This puts the outer horizon in the first shell. To move
the first partition while retaining the same map, hold
\f$(x_1-x_0)/(q_1-q_0)\f$ fixed. A very thin shell can amplify radial
derivative errors. Check constraint growth when choosing the partition.

Along a unit grid ray with direction cosine \f$\mu\f$ relative to the
spin, the Kerr-Schild ellipsoid has Euclidean radius

\f[
 h(r,\mu) =
 \left(\frac{1-\mu^2}{r^2+M^2\chi^2}+\frac{\mu^2}{r^2}\right)^{-1/2}.
\f]

The equilibrium radius is \f$(1-S)h+Sq\f$. The transition starts at
`TransitionStart` and ends at the outer edge of the shells selected by
`NumberOfRadialShellsWithShapeMap`. In the normalized transition
coordinate \f$u\in[0,1]\f$ the switch is

\f[
 S(u)=u^5(126-420u+540u^2-315u^3+70u^4).
\f]

It joins the constant values 0 and 1 with four continuous derivatives.
Place both ends on shell boundaries. Only the switch is polynomial.
The map checks that the equatorial ellipsoid lies within the grid sphere
at both ends of the taper, which ensures an increasing equilibrium radius.

## Controllers and diagnostics

Shape control tracks a rescaled horizon. Its eccentricity differs from
that of the excision ellipsoid. The map initializes Shape and Size from
the horizon scaled to the excision mean radius, and includes the static
difference in the grid map. The resulting initial surface agrees with the
desired Kerr ellipsoid up to truncation of the harmonics. Subsequent
changes to Shape and Size act through the usual spherical transition.

Keep the mass and spin consistent in the initial data, analytic gauge,
horizon guesses and grid map. When changing the grid inner radius, also
change the grid-frame excision interpolation targets. For a perturbed
hole, monitor the minimum characteristic speed and separation from the
apparent horizon as the control functions change.

The example checks for incoming characteristics at excision and uses the
physical constraint-preserving outer boundary condition at \f$64M\f$.
Compare `ConstraintsFirst` and `ConstraintsInner` with the corresponding
analytic errors. Whole-domain averages can obscure growth in a small
volume near the horizon. With delayed control updates, each update
becomes effective when the preceding function of time expires.
