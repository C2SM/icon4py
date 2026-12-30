#!/usr/bin/env python
# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Plot vertical profiles of virtual potential temperature averaged over all cells.

Examples:
    # which output times are available?
    python plot_theta_v_profiles.py OUTPUT_FOLDER --list

    # choose by simulation time (s, min or h) ...
    python plot_theta_v_profiles.py OUTPUT_FOLDER --times 0h 30min 1h 2h 3h

    # ... or by output index (negative counts from the end), up to 2 km
    python plot_theta_v_profiles.py OUTPUT_FOLDER --steps 0 15 30 -1 --zmax 2000

The mean is unweighted, which equals the area mean on a torus grid (all cells have the same area).
"""

from __future__ import annotations

import argparse
import pathlib
import re

import matplotlib as mpl


mpl.use("Agg")

import matplotlib.pyplot as plt
import netCDF4
import numpy as np


VARIABLE = "virtual_potential_temperature"
DEFAULT_TIMES = ["0h", "30min", "1h", "2h", "3h"]
SECONDS_PER_UNIT = {"s": 1.0, "min": 60.0, "h": 3600.0}

INITIAL_COLOR = "#666666"
# Light to dark, so that later times are darker (also in grayscale print).
TIME_COLORMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "time", ["#84b9f3", "#338ced", "#1b64be", "#0b2f63"]
)

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.title_fontsize": 8,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "lines.linewidth": 1.4,
    # Embed TrueType fonts: text stays editable, and journals reject Type 3 fonts.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def parse_time(text: str) -> float:
    """Convert e.g. '90s', '30min' or '1.5h' to seconds."""
    match = re.fullmatch(r"(\d+(?:\.\d*)?|\.\d+)\s*(s|min|h)", text.strip())
    if match is None:
        raise argparse.ArgumentTypeError(f"'{text}' is not a time such as 90s, 30min or 1.5h")
    return float(match[1]) * SECONDS_PER_UNIT[match[2]]


def format_time(seconds: float) -> str:
    if seconds == 0:
        return "0 h"
    for unit in ("h", "min"):
        value = seconds / SECONDS_PER_UNIT[unit]
        if value >= 1 and np.isclose(value * 2, round(value * 2)):
            return f"{value:g} {unit}"
    return f"{seconds:g} s"


def find_data_file(path: pathlib.Path) -> pathlib.Path:
    if path.is_file():
        return path
    files = sorted(path.glob("atmospheric_state_*.nc"))
    if len(files) != 1:
        raise SystemExit(
            f"Expected one atmospheric_state_*.nc in '{path}', found {len(files)}; "
            "pass the path of the file instead."
        )
    return files[0]


def select_by_time(requested: list[float], available: np.ndarray) -> list[int]:
    indices = []
    for seconds in requested:
        index = int(np.abs(available - seconds).argmin())
        if not np.isclose(available[index], seconds, atol=1e-3):
            raise SystemExit(
                f"No output at {seconds:g} s; the nearest is at {available[index]:g} s "
                f"(index {index}). Use --list to see all output times."
            )
        indices.append(index)
    return indices


def select_by_step(requested: list[int], num_steps: int) -> list[int]:
    for step in requested:
        if not -num_steps <= step < num_steps:
            raise SystemExit(f"Output index {step} is out of range: there are {num_steps} outputs.")
    return [step % num_steps for step in requested]


def plot_profiles(
    profiles: dict[float, np.ndarray], height: np.ndarray, zmax: float, width: float, aspect: float
) -> plt.Figure:
    """Plot one line per time; ``profiles`` maps time [s] to the mean profile [K]."""
    fig, ax = plt.subplots(figsize=(width, width * aspect), layout="constrained")

    later_times = [time for time in profiles if time > 0]
    shades = np.linspace(0, 1, len(later_times)) if len(later_times) > 1 else [0.6]
    colors = dict(zip(later_times, TIME_COLORMAP(shades), strict=True))

    for time, profile in profiles.items():
        if time == 0:
            style = {"color": INITIAL_COLOR, "linestyle": (0, (4, 2)), "linewidth": 1.1}
        else:
            style = {"color": colors[time]}
        ax.plot(profile, height / 1000, label=format_time(time), **style)

    # Fit the x-axis to the visible part of the profiles.
    visible = np.concatenate([profile[height <= zmax] for profile in profiles.values()])
    margin = 0.04 * np.ptp(visible)
    ax.set_xlim(visible.min() - margin, visible.max() + margin)
    ax.set_ylim(0, zmax / 1000)
    ax.set_xlabel(r"$\langle\theta_v\rangle$ (K)")
    ax.set_ylabel("Height (km)")
    ax.legend(title="Time", alignment="left", frameon=False, loc="upper left", handlelength=2.2)
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("path", type=pathlib.Path, help="output folder or NetCDF file")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--times",
        nargs="+",
        type=parse_time,
        metavar="T",
        help=f"simulation times with unit s, min or h (default: {' '.join(DEFAULT_TIMES)})",
    )
    selection.add_argument(
        "--steps", nargs="+", type=int, metavar="N", help="output indices, starting from 0"
    )
    selection.add_argument("--list", action="store_true", help="list the output times and exit")
    parser.add_argument(
        "--zmax", type=float, default=1000.0, help="top of the plot in m (default: %(default)g)"
    )
    parser.add_argument("--width", type=float, default=3.5, help="figure width in inches")
    parser.add_argument("--aspect", type=float, default=1.2, help="figure height / width")
    parser.add_argument("--dpi", type=int, default=600, help="resolution of raster formats")
    parser.add_argument(
        "-o",
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("theta_v_profiles"),
        help="output file name without extension (default: %(default)s)",
    )
    parser.add_argument(
        "--formats", nargs="+", default=["pdf", "png"], help="file formats (default: pdf png)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with netCDF4.Dataset(find_data_file(args.path)) as dataset:
        time_units = dataset["time"].units
        if not time_units.startswith("seconds since"):
            raise SystemExit(f"Expected time in seconds, got '{time_units}'.")
        times = np.asarray(dataset["time"][:])

        if args.list:
            for index, seconds in enumerate(times):
                print(f"{index:5d}  {seconds:10g} s  {seconds / 60:8g} min")
            return

        if args.steps is not None:
            indices = select_by_step(args.steps, len(times))
        else:
            requested = args.times or [parse_time(time) for time in DEFAULT_TIMES]
            indices = select_by_time(requested, times)

        # 'height' holds the half levels; theta_v is on the full levels in between.
        half_level_height = np.asarray(dataset["height"][:])
        height = 0.5 * (half_level_height[:-1] + half_level_height[1:])
        profiles = {
            float(times[index]): np.asarray(dataset[VARIABLE][index].mean(axis=-1))
            for index in sorted(set(indices))
        }

    zmax = min(args.zmax, float(half_level_height[0]))
    if zmax <= height.min():
        raise SystemExit(f"--zmax must be above the lowest full level ({height.min():g} m).")

    with plt.rc_context(STYLE):
        fig = plot_profiles(profiles, height, zmax, args.width, args.aspect)
        for file_format in args.formats:
            file = args.output.with_name(f"{args.output.name}.{file_format}")
            fig.savefig(file, dpi=args.dpi)
            print(f"Saved {file}")


if __name__ == "__main__":
    main()
