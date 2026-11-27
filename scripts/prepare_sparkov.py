#!/usr/bin/env python3
"""Sort the two Sparkov CSVs by event time before any past-only feature work."""
import argparse
import subprocess
import os
from pathlib import Path


def prepare(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        raise FileNotFoundError(source)
    with destination.open("wb") as output, source.open("rb") as original:
        output.write(original.readline())
        output.flush()
        tail = subprocess.Popen(["tail", "-n", "+2", str(source)], stdout=subprocess.PIPE)
        sorter = subprocess.Popen(["sort", "-t,", "-k2,2", "-S", "256M"], stdin=tail.stdout, stdout=output,
                                  env={**os.environ, "LC_ALL": "C"})
        tail.stdout.close()
        if sorter.wait() or tail.wait():
            raise RuntimeError("Sparkov sorting failed")
    print(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed")
    args = parser.parse_args()
    for name in ("fraudTrain", "fraudTest"):
        prepare(Path(args.raw) / f"{name}.csv", Path(args.out) / f"{name}.sorted.csv")


if __name__ == "__main__":
    main()
