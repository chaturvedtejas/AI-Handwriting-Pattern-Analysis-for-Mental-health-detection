"""Time the photo measurement with several people using it at once.

python scripts/speed_test.py [photo] [--users 1 2 4 8] [--each 3]
"""

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hpa import service  # noqa: E402
from hpa.image_features import analyse  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", nargs="?", type=Path, default=ROOT / "data" / "sample.png")
    parser.add_argument("--users", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--each", type=int, default=3, help="photos per person")
    args = parser.parse_args()
    analyse(args.photo)  # the first call also loads the libraries
    print("users  median s  slowest s  turned away")
    for users in args.users:
        gate = service.Gate()

        def person(_, gate=gate) -> list[float | None]:
            times: list[float | None] = []
            for _ in range(args.each):
                start = time.perf_counter()
                try:
                    with gate.measuring("speed_test"):
                        analyse(args.photo)
                    times.append(time.perf_counter() - start)
                except service.Busy:
                    times.append(None)
            return times

        with ThreadPoolExecutor(users) as pool:
            results = [t for person_times in pool.map(person, range(users)) for t in person_times]
        done = [t for t in results if t is not None]
        print(
            f"{users:5}  {statistics.median(done):8.1f}  {max(done):9.1f}"
            f"  {len(results) - len(done):11}"
        )


if __name__ == "__main__":
    main()
