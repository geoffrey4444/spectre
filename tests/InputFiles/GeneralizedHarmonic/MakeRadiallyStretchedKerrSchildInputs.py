# Distributed under the MIT License.
# See LICENSE.txt for details.

"""Generate the three spin-0.9999 p-refinement inputs for EvolveGhSingleBlackHole.

Run this script with python-spectre and an output directory. Run the executable
in each generated directory with --input-file Input.yaml. The three levels
share the physical parameters, shell boundaries, control systems, horizon
finder resolution, timestep and observation times.
Pass --spherical-polynomial to put both ends of the C4 transition on spherical
shell boundaries, outside the region where the shape map deforms the shells.
Pass --wide-gap to reproduce the experimental 0.5 M setup with a polynomial
transition and local timesteps. This setup can lose outflow at excision
before the requested final time. Both cases use a sharp four-mode angular
cutoff with no radial filtering.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import yaml


def make_inputs(output, *, spherical_polynomial=False, wide_gap=False):
    example = Path(__file__).with_name("RadiallyStretchedKerrSchild.yaml")
    with example.open() as stream:
        _, run = yaml.safe_load_all(stream)

    # The template uses M=1. The horizon has polar radius R_+ and equatorial
    # radius sqrt(R_+^2 + a^2). Initialize the excision to a scaled copy.
    spin = 0.9999
    excision = 1.09 if wide_gap else 1.01
    gap = 0.5 if wide_gap else 0.08
    r_plus = 1.0 + gap / 2.0
    data = run["InitialData"][
        "GeneralizedHarmonic(RadiallyStretchedKerrSchild)"
    ]
    data.update(Spin=[0.0, 0.0, spin], HorizonGap=gap)
    shell = run["DomainCreator"]["SphericalShells"]
    shell.update(InnerRadius=excision, OuterRadius=64.0)
    if wide_gap:
        shell["RadialPartitioning"] = [
            1.56,
            2.3,
            3.0,
            3.5,
            4.1,
            4.8,
            5.7,
            6.8,
            8.0,
            9.5,
            16.0,
            32.0,
        ]
    else:
        shell["RadialPartitioning"] = [
            1.56,
            2.5,
            3.2,
            3.8,
            4.65,
            5.7,
            7.0,
            8.5,
            12.0,
            18.0,
            28.0,
            42.0,
        ]
    if spherical_polynomial or wide_gap:
        # The initial data and the analytic gauge share this YAML mapping.
        del data["TransitionStart"], data["TransitionEnd"]
        data["SphericalPolynomial"] = [3.0, 9.5] if wide_gap else [2.5, 8.5]
    maps = shell["TimeDependentMaps"]
    maps["NumberOfRadialShellsWithShapeMap"] = 2
    shape = maps["ShapeMap"]
    shape.update(
        LMax=32 if wide_gap else 26,
        CoefficientTruncationLimit=1.0e-10 if wide_gap else 1.0e-9,
    )
    shape["InitialValues"].update(Mass=excision / r_plus, Spin=data["Spin"])

    horizons = run["ApparentHorizons"]
    horizons["LMax"] = 40  # Output size, including the excision surface.
    ah = horizons["ApparentHorizon"]
    ah["Criteria"] = []
    guess = ah["InitialGuess"]
    guess["InitialL"] = shape["LMax"]
    guess_mass = (r_plus**2 + spin**2) / (2.0 * r_plus)
    guess["InitialShape"]["KerrSchild"].update(
        Mass=guess_mass, Spin=[0.0, 0.0, spin / guess_mass]
    )
    ah["FastFlow"].update(AbsTol=1.0e-6, Beta=4.0 if wide_gap else 8.0)
    excision_target = run["InterpolationTargets"]["ExcisionBoundary"]
    excision_target["Radius"] = excision
    if wide_gap:
        # One block per shell. Keep the step targets fixed across levels.
        powers = (13, 12, 12, 13, 12, 11, 10, 9, 9, 8, 7, 6, 6)
        sizes = [2.0**-n for n in powers]
        run["Evolution"].update(
            InitialTimeStep=min(sizes),
            InitialSlabSize=0.0625,
            LtsStepChoosers=[
                {"LimitIncrease": {"Factor": 2.0}},
                {"ByBlock": {"Sizes": sizes}},
            ],
        )
    else:
        dt = 2.0**-11
        run["Evolution"].update(
            InitialTimeStep=dt,
            InitialSlabSize=0.125,
            LtsStepChoosers=[{"Constant": dt}],
        )

    events = run["EventsAndTriggersAtSlabs"][0]["Events"]
    for event in list(events):
        if "ObserveNorms" in event:
            inner = deepcopy(event)
            inner["ObserveNorms"]["SubfileName"] += "Inner"
            inner["ObserveNorms"]["BlocksToObserve"] = ["Shell0", "Shell1"]
            events.append(inner)
    # The lower radial face of Shell0 is the actual excision face. Saving the
    # speeds on its native DG mesh permits checking all characteristic families.
    events.append(
        {
            "ObserveFields": {
                "SubfileName": "ExcisionCharacteristics",
                "VariablesToObserve": [
                    "VSpacetimeMetricSpeed",
                    "VZeroSpeed",
                    "VPlusSpeed",
                    "VMinusSpeed",
                ],
                "InterpolateToMesh": "None",
                "ProjectToMesh": "None",
                "CoordinatesFloatingPointType": "Double",
                "FloatingPointTypes": ["Double"],
                "BlocksToObserve": ["Shell0"],
            }
        }
    )
    radial_resolutions = (14, 16, 18) if wide_gap else (11, 13, 15)
    for level, radial_points in enumerate(radial_resolutions):
        angular_l = 32 + 4 * level
        shell.update(
            InitialNumberOfRadialGridPoints=radial_points,
            InitialSphericalHarmonicL=angular_l,
        )
        excision_target["LMax"] = angular_l
        target = output / f"p{level}"
        target.mkdir(parents=True, exist_ok=True)
        with (target / "Input.yaml").open("w") as stream:
            yaml.safe_dump_all(
                [{"Executable": "EvolveGhSingleBlackHole"}, run],
                stream,
                sort_keys=False,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--spherical-polynomial",
        action="store_true",
        help="Use a ninth-degree switch on spherical shell boundaries.",
    )
    parser.add_argument(
        "--wide-gap",
        action="store_true",
        help="Use the experimental 0.5 M gap with a 3 M to 9.5 M switch.",
    )
    args = parser.parse_args()
    make_inputs(
        args.output_directory,
        spherical_polynomial=args.spherical_polynomial,
        wide_gap=args.wide_gap,
    )
