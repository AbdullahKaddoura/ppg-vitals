"""Command-line interface: analyse a CSV of PPG samples."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from . import analyse, spo2, synth
from .filters import SignalError

SPARK = "▁▂▃▄▅▆▇█"
DIM, BOLD, GREEN, YELLOW, RED, RESET = (
    "\033[2m", "\033[1m", "\033[38;5;114m", "\033[38;5;179m", "\033[38;5;174m", "\033[0m"
)


def tint(text: str, code: str) -> str:
    return f"{code}{text}{RESET}" if sys.stdout.isatty() else text


def sparkline(values: np.ndarray, width: int = 60) -> str:
    if values.size == 0:
        return ""
    # Average into `width` buckets so the shape survives downsampling.
    buckets = np.array_split(values, min(width, values.size))
    means = np.array([b.mean() for b in buckets])
    lo, hi = means.min(), means.max()
    if hi == lo:
        return SPARK[0] * means.size
    idx = ((means - lo) / (hi - lo) * (len(SPARK) - 1)).round().astype(int)
    return "".join(SPARK[i] for i in idx)


def read_column(path: Path, column: str) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise SystemExit(f"{path}: no header row")
        if column not in reader.fieldnames:
            raise SystemExit(
                f"{path}: no column {column!r}. Found: {', '.join(reader.fieldnames)}"
            )
        values = []
        for n, row in enumerate(reader, start=2):
            raw = (row.get(column) or "").strip()
            if raw == "":
                continue
            try:
                values.append(float(raw))
            except ValueError:
                raise SystemExit(f"{path}:{n}: {raw!r} is not a number")
    if not values:
        raise SystemExit(f"{path}: column {column!r} has no data")
    return np.asarray(values, dtype=float)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ppg-vitals",
        description="Extract vitals from a PPG recording.",
    )
    parser.add_argument("csv", type=Path, nargs="?", help="CSV with a header row")
    parser.add_argument("-f", "--fs", type=float, required=True, help="sample rate (Hz)")
    parser.add_argument("-c", "--column", default="ppg", help="signal column (default: ppg)")
    parser.add_argument("--red", help="red column, enables SpO2")
    parser.add_argument("--ir", help="infrared column, enables SpO2")
    parser.add_argument("--spo2-a", type=float, default=spo2.DEFAULT_A)
    parser.add_argument("--spo2-b", type=float, default=spo2.DEFAULT_B)
    parser.add_argument(
        "--demo", action="store_true",
        help="run on a synthetic signal instead of a file",
    )
    args = parser.parse_args(argv)

    if args.demo:
        signal = synth.ppg(duration=60, fs=args.fs, bpm=72, jitter=0.05,
                           noise=0.01, drift=0.3)
        source = "synthetic demo signal"
    elif args.csv:
        signal = read_column(args.csv, args.column)
        source = args.csv.name
    else:
        parser.error("give a CSV file, or --demo")

    try:
        report = analyse(signal, args.fs)
    except SignalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    q = report.quality
    band = GREEN if q.score >= 0.75 else (YELLOW if q.is_acceptable else RED)

    print()
    print(f"  {source} · {report.duration:.0f}s @ {args.fs:g} Hz")
    print(tint(f"  {sparkline(report.filtered)}", DIM))
    print()
    print(f"  {'signal quality':<18}{tint(f'{q.score:.2f}', band)}  "
          + tint(f"perfusion {q.perfusion:.2f} · regularity {q.regularity:.2f} "
                 f"· template {q.template:.2f}", DIM))

    if not q.is_acceptable:
        print()
        print(tint("  Quality below threshold — vitals withheld.", RED))
        print(tint("  Check sensor contact, keep still, and re-record.", DIM))
        print()
        return 2

    pr = report.pulse_rate
    print(f"  {'pulse rate':<18}{tint(f'{pr.bpm:.0f} bpm', BOLD)}  "
          + tint(f"{pr.beats} beats", DIM))

    v = report.variability
    if v.sdnn_ms is not None:
        print(f"  {'variability':<18}SDNN {v.sdnn_ms:.0f} ms · "
              f"RMSSD {v.rmssd_ms:.0f} ms · pNN50 {v.pnn50:.0%}")
    else:
        print(f"  {'variability':<18}" + tint(f"withheld — {v.beats} beats, need 20", DIM))

    if args.red and args.ir:
        if not args.csv:
            parser.error("--red/--ir need a CSV file")
        red = read_column(args.csv, args.red)
        ir = read_column(args.csv, args.ir)
        result = spo2.estimate(red, ir, args.fs, a=args.spo2_a, b=args.spo2_b)
        if result.is_valid:
            note = "" if result.calibrated else tint("  (uncalibrated — trend only)", YELLOW)
            print(f"  {'spo2':<18}{tint(f'{result.spo2:.1f}%', BOLD)}"
                  + tint(f"  R={result.ratio:.3f}", DIM) + note)
        else:
            print(f"  {'spo2':<18}" + tint("unreliable — withheld", RED))

    if report.beats:
        from .features import summarise
        vector = summarise(report.beats)
        print(f"  {'morphology':<18}" + tint(
            f"upstroke {vector[0]*1000:.0f} ms · AI {vector[5]:.2f} · "
            f"{len(report.beats)} beats analysed", DIM))
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
