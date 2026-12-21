\cond NEVER
Distributed under the MIT License.
See LICENSE.txt for details.
\endcond
# Resolving the Kerr horizon gap on spherical shells {#example_kerr_horizon_map}

Run `EvolveGhSingleBlackHole` with the following inputs from
`tests/InputFiles/GeneralizedHarmonic/` in separate run directories.
Each evolves an unforced black hole with \f$M=1\f$ and \f$\chi=0.9999\f$
to \f$t=20M\f$. Both use ordinary Kerr-Schild initial data and analytic
gauge. The evolution variables retain their inertial components.
Neither input needs external initialization data.

## Comparing the two grids

| Input | Map under `SphericalShells.TimeDependentMaps` | Output prefix |
| --- | --- | --- |
| `KerrHorizonMap.yaml` | `KerrHorizonMap` | `KerrHorizon` |
| `KerrSchildControl.yaml` | `ShapeMap` | `KerrSchildControl` |

The map and output prefixes are the only differing options. Both grids
start on the same excision ellipsoid at oblate radius \f$r=M\f$ and
become spherical at grid radius \f$q=2.5M\f$. The control uses the standard
Kerr ellipsoid initializer and `SizeInitialValues: Auto`. Its radial
displacement falls linearly to zero across six shells. The horizon grid
uses a scaled horizon for the control functions and a static correction
to recover the excision ellipsoid. The initial Shape control errors can
therefore differ even though the initial excision surfaces agree.

The first two shells have equal grid widths. On the horizon grid, the
first shell spans \f$-0.5\le x\le 3.34689\f$ at every latitude. On the
control grid, the same outer grid radius \f$q=1.3M\f$ corresponds to
\f$x\approx 9.36\f$ to \f$10.10\f$, depending on latitude. Compare
`ConstraintsInner` and `AnalyticErrorsInner` over the common six-shell
region. The first-shell norms cover different physical volumes.

Both use 17 shells, 15 radial points per shell, \f$L=40\f$, the same
per-block local timestep limits and live Shape and Size control. The
substep filter removes the four highest angular degrees and leaves the
radial modes intact. Set `WallclockHours` to suit the job allocation if
wall-clock checkpointing is needed. Both examples default to `None`.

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
