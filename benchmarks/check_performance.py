#!/usr/bin/env python3
"""Record or check steady-state spline timings on a matching Release build."""

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import tempfile
from pathlib import Path


# Each entry identifies a fixed three-dimensional workload in benchmark_convex_hull_basis.
HULL_CASES = {
    ("degree", 64, degree, 0, 0, operation): f"hull/{degree}/{operation}"
    for degree in (3, 5, 7)
    for operation in ("update", "backward_add")
}
HULL_CASES.update({
    ("kinematics", 32, 7, 2, 1, "joint_update"): "hull/joint/update",
    ("kinematics", 32, 7, 2, 1, "joint_backward_add"): "hull/joint/backward_add",
    ("sparse", 32, 7, 0, 1, "active_backward_add"): "hull/sparse/backward_add",
    ("constraints", 64, 5, 0, 4, "certified_fused_adjoint"): "hull/constraints/fused",
})


def environment(directory):
    """Identify comparable runs without storing machine names or build paths."""
    config = (directory / "benchmark-build-Release.txt").read_text().splitlines()
    cpu = platform.processor()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                cpu = value.strip()
                break
    if not cpu or "build=Release" not in config:
        raise ValueError("A known processor and a Release build are required")
    return {"architecture": platform.machine(), "processor": cpu, "build": config}


def read_rows(directory, name, repeats):
    """Run one CSV-producing benchmark and require finite numerical outputs."""
    output = subprocess.check_output([directory / name, str(repeats)], text=True)
    rows = list(csv.DictReader(output.splitlines()))
    if [int(row["pieces"]) for row in rows] != [2, 8, 32, 128]:
        raise ValueError(f"Unexpected sizes from {name}")
    for row in rows:
        for field in ("cost", "energy", "gradient_checksum"):
            if field in row and not math.isfinite(float(row[field])):
                raise ValueError(f"Nonfinite {field} from {name}")
    return rows


def measure(directory, host):
    """Collect median microseconds per call from the three independent benchmarks."""
    times = {}
    for degree, suffix in ((3, "_cubic"), (5, "_quintic"), (7, "")):
        for row in read_rows(directory, "benchmark_kernel" + suffix, 2000):
            if int(row["degree"]) != degree or int(row["dimension"]) != 3:
                raise ValueError("Unexpected spline specialization")
            if row["pieces"] in ("32", "128"):
                for operation in ("build", "retime", "backward"):
                    key = f"kernel/{degree}/{row['pieces']}/{operation}"
                    times[key] = float(row[operation + "_p50_us"])

    for order, suffix in ((0, "_position"), (3, "")):
        for row in read_rows(directory, "benchmark_optimizer" + suffix, 1500):
            if row["degree"] != "7" or row["backend"] != "structured":
                raise ValueError("Unexpected optimizer specialization")
            if row["pieces"] in ("32", "128"):
                times[f"optimizer/{order}/{row['pieces']}"] = float(row["p50_us"])

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "hull.csv"
        subprocess.run([directory / "benchmark_convex_hull_basis", path], check=True,
                       stdout=subprocess.DEVNULL)
        with path.open() as source:
            for row in csv.DictReader(source):
                case = (row["category"], int(row["segments"]), int(row["degree"]),
                        int(row["derivative"]), int(row["subdivision_depth"]), row["direction"])
                if row["basis"] != "Bezier" or case not in HULL_CASES:
                    continue
                key = HULL_CASES[case]
                if key in times:
                    raise ValueError(f"Duplicate timing for {key}")
                times[key] = float(row["nanoseconds"]) / 1000.0

    missing = set(HULL_CASES.values()) - times.keys()
    if missing:
        raise ValueError(f"Missing hull timings {sorted(missing)}")
    validate(times)
    return {"environment": host, "microseconds": times}


def validate(times):
    """Reject invalid measurements before computing ratios or writing a baseline."""
    if not times or any(not math.isfinite(value) or value <= 0 for value in times.values()):
        raise ValueError("Timings must be positive and finite")


def check_environment(baseline, host):
    if baseline["environment"] != host:
        raise ValueError("CPU or build settings differ from the baseline")


def regressions(baseline, current, percent):
    """Return percentage increases above the limit for identical cases on the same host."""
    if not math.isfinite(percent) or percent < 0:
        raise ValueError("The regression threshold must be finite and nonnegative")
    check_environment(baseline, current["environment"])
    previous = baseline["microseconds"]
    latest = current["microseconds"]
    validate(previous)
    validate(latest)
    if previous.keys() != latest.keys():
        raise ValueError("Benchmark cases differ from the baseline")
    return {key: 100 * (value / previous[key] - 1)
            for key, value in latest.items() if value > previous[key] * (1 + percent / 100)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="CMake Release build directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path, help="write a new local baseline")
    mode.add_argument("--check", type=Path, help="compare against an existing baseline")
    parser.add_argument("--max-regression", type=float, default=10, metavar="PERCENT")
    args = parser.parse_args()
    directory = args.build.resolve() / "benchmarks"
    host = environment(directory)
    if args.record:
        if args.record.exists():
            raise ValueError(f"Baseline already exists at {args.record}")
        report = measure(directory, host)
        with args.record.open("x") as output:
            json.dump(report, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
        print(f"Recorded {len(report['microseconds'])} cases in {args.record}")
        return 0

    baseline = json.loads(args.check.read_text())
    check_environment(baseline, host)
    current = measure(directory, host)
    failures = regressions(baseline, current, args.max_regression)
    for name, change in sorted(failures.items()):
        print(f"{name} increased by {change:.1f}%")
    print(f"{len(failures)} regressions across {len(current['microseconds'])} cases")
    return int(bool(failures))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Benchmark comparison failed. {error}")
