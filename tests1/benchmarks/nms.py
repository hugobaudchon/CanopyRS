"""Measures the time and memory the NMS takes on many detections of a simulated forest:

    python -m tests1.benchmarks.nms iou
    python -m tests1.benchmarks.nms ioa-disambiguate --n-objects 1000000

Run one algorithm at a time: the peak memory is that of the whole process.
"""

import argparse
import resource
import time

import numpy as np
import shapely

from canopyrs1.core.aggregation.nms import nms_iou, nms_ioa_disambiguate
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.tables.objects import Objects

ALGORITHMS = {"iou": nms_iou, "ioa-disambiguate": nms_ioa_disambiguate}

# As with tiles that overlap by 50% to 75%, which see each tree 4 to 16 times.
DETECTIONS_PER_TREE = 8
AREA_PER_TREE = 40  # in m²: the crowns touch their neighbours


def simulate_detections(n_objects: int) -> Objects:
    """Return about ``n_objects`` round masks of 64 points. Each tree has a crown of 2 to 5 m in
    radius, detected several times, with a slightly different position, size and score."""
    rng = np.random.default_rng(0)
    n_trees = n_objects // DETECTIONS_PER_TREE
    forest_size = np.sqrt(n_trees * AREA_PER_TREE)

    # place the trees
    tree_x = rng.uniform(0, forest_size, n_trees)
    tree_y = rng.uniform(0, forest_size, n_trees)
    tree_radius = rng.uniform(2, 5, n_trees)

    # detect each of them several times
    tree_rows = np.repeat(np.arange(n_trees), DETECTIONS_PER_TREE)
    n_detections = len(tree_rows)
    x = tree_x[tree_rows] + rng.normal(0, 0.3, n_detections)
    y = tree_y[tree_rows] + rng.normal(0, 0.3, n_detections)
    radius = tree_radius[tree_rows] * rng.uniform(0.85, 1.15, n_detections)
    return Objects.build(
        geometry=shapely.buffer(shapely.points(x, y), radius, quad_segs=16),
        geom_kind=GeomKind.MASK,
        crs="EPSG:32618",
        columns={Col.AGGREGATOR_SCORE: rng.uniform(0.2, 1, n_detections)},
    )


def get_peak_memory() -> float:
    """Return the most memory this process has used so far, in GB (on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def main():
    parser = argparse.ArgumentParser(description="Measure the time and memory of the NMS.")
    parser.add_argument("algorithm", choices=ALGORITHMS)
    parser.add_argument("--n-objects", type=int, default=1_000_000)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    objects = simulate_detections(args.n_objects)
    memory_before = get_peak_memory()
    print(f"{len(objects):,} objects simulated, peak memory {memory_before:.2f} GB")

    start = time.perf_counter()
    kept = ALGORITHMS[args.algorithm](objects, args.threshold)
    duration = time.perf_counter() - start
    print(f"{args.algorithm}: {len(kept):,} objects kept in {duration:.1f} s")
    print(f"peak memory {get_peak_memory():.2f} GB")


if __name__ == "__main__":
    main()
