"""Reproduce the pointwise gain correction in Supplementary Section S2.

Run python apply_correction.py for a read-only comparison with the archived
results. Use --output FILE to create a separate CSV. Python 3.9+, standard library.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEY = ("scan", "frequency_Hz")
FIELDS = (*KEY, "gain", "analysis_Re_ohm", "analysis_Im_ohm")
SCANS = [f"{name}{i+1}" for name, n in (("A", 6), ("B", 5), ("Br", 6)) for i in range(n)]


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(name):
    result = {}
    for row in read_csv(name):
        key = row["scan"], float(row["frequency_Hz"])
        require(key not in result, f"Duplicate key in {name}: {key}")
        result[key] = row
    return result


def reversal(points):
    """Largest cumulative qualifying decrease over a descending-frequency run."""
    z = [value for freq, value in points if 3000 <= freq <= 30000]
    largest = 0.0
    for start in range(len(z) - 2):
        for end in range(start + 1, len(z)):
            prev = z[end - 1]
            if prev.real - z[end].real <= max(0.2, 0.0005 * abs(prev)):
                break
            drop = z[start].real - z[end].real
            if end - start >= 2 and drop > max(2.0, 0.005 * abs(z[start])):
                largest = max(largest, drop)
    return largest


def gain_at(z, references):
    current = 0.020 / abs(z)
    q = [(math.log(current / amp) / math.log(1.2)) ** 2
         for amp, log_gain, batch in references]
    shift = min(q)
    weights = [math.exp(-0.5 * (value - shift)) for value in q]
    numerator = math.fsum(w * ref[1] for w, ref in zip(weights, references))
    return math.exp(numerator / math.fsum(weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new CSV without overwriting existing files")
    parser.add_argument("--check-batches", action="store_true",
                        help="Also repeat the gain calculation with each historical batch omitted")
    args = parser.parse_args()
    measured = indexed("measured_impedance.csv")
    flags = indexed("processing_flags.csv")
    metadata = {r["scan"]: r for r in read_csv("spectra.csv")}
    require(set(metadata) == set(SCANS), "Unexpected spectrum identifiers")
    require(len(measured) == 17 * 76 and measured.keys() == flags.keys(), "Point keys disagree")
    history = defaultdict(list)
    ids = set()
    batches = set()
    for row in read_csv("historical_gain_inputs.csv"):
        freq = float(row["frequency_Hz"])
        key = (freq, row["history_id"])
        require(key not in ids, f"Duplicate historical input: {key}")
        ids.add(key)
        batches.add(row["batch_id"])
        history[freq].append((float(row["current_A"]), float(row["log_gain"]), row["batch_id"]))
    require(len(batches) == 6 and len(history) == 22 and all(len(v) == 20 for v in history.values()),
            "Expected 20 historical inputs at each of 22 frequencies in six batches")
    calculated = {}
    changed = 0
    affected = []
    max_shift = 0.0
    for scan in SCANS:
        points = sorted(((f, complex(float(r["measured_Re_ohm"]), float(r["measured_Im_ohm"])))
                         for (sid, f), r in measured.items() if sid == scan), reverse=True)
        require(len(points) == 76 and points[0][0] == 316400 and points[-1][0] == 0.1778,
                f"Unexpected frequency grid for {scan}")
        require({f for f, z in points if 1709 <= f <= 99610} == set(history),
                f"Historical frequencies disagree with {scan}")
        use_gain = reversal(points) > 0
        require(float(metadata[scan]["ac_amplitude_V"]) == 0.020, f"Unexpected excitation for {scan}")
        if use_gain:
            affected.append(scan)
        for f, z in points:
            key = scan, f
            apply = use_gain and 1709 <= f <= 99610
            require(flags[key]["gain_correction"] == str(int(apply)) and
                    flags[key]["include_in_restricted_fit"] == str(int(not apply)),
                    f"Flag mismatch at {key}")
            gain = gain_at(z, history[f]) if apply else 1.0
            value = z / gain
            calculated[key] = gain, value.real, value.imag
            if apply:
                changed += 1
                if args.check_batches:
                    for batch in sorted(batches):
                        subset = [v for v in history[f] if v[2] != batch]
                        ratio = gain / gain_at(z, subset)
                        max_shift = max(max_shift, abs(ratio - 1))
    require(changed == 220 and len(affected) == 10, "Unexpected correction count")
    # The published output is read only after every gain and impedance has been calculated.
    expected = indexed("corrected_impedance.csv")
    require(expected.keys() == calculated.keys(), "Output keys disagree")
    max_error = 0.0
    for key, values in calculated.items():
        for col, val in zip(FIELDS[2:], values):
            target = float(expected[key][col])
            require(math.isclose(val, target, rel_tol=1e-12, abs_tol=1e-12),
                    f"Reference mismatch at {key}: {col}")
            if col != "gain":
                max_error = max(max_error, abs(val - target))
    print("Spectra with a reversal:", ", ".join(affected))
    print(f"PASS: {len(calculated)} points, {changed} corrected, {len(calculated)-changed} unchanged.")
    print(f"Maximum absolute component difference: {max_error:.3g} ohm")
    if args.check_batches:
        print(f"Largest change in corrected modulus on omission of one batch: {100*max_shift:.2f}%")
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(FIELDS)
            for key, values in calculated.items():
                writer.writerow([*key, *values])
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
