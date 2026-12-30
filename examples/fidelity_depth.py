"""Measure registered depth against a checkerboard located independently in color images.

This profile summarizes the TUM RGB-D benchmark by Sturm et al. (2012), CC BY 4.0.
https://cvg.cit.tum.de/data/datasets/rgbd-dataset
https://creativecommons.org/licenses/by/4.0/

The authors describe the Freiburg 3 large checkerboard and camera at
https://webshare.cvg.cit.tum.de/g/rgbd/dataset/#freiburg3_checkerboard_large and
https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats.
"""

import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np

from robodatakit.fidelity_depth import profile

SEQUENCE = "rgbd_dataset_freiburg3_checkerboard_large"
URL = f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/{SEQUENCE}.tgz"
SHA256 = "691f47d849b031e54b96d8503e98f6f2333d0e0c2a192757a4676dadb3ce4f2f"
# The registered Freiburg 3 images are already undistorted and scale corrected.
K = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]])
SQUARE_M = 0.0892
BOARD = np.zeros((63, 3))
BOARD[:, :2] = np.mgrid[-4:5, -3:4].T.reshape(-1, 2) * SQUARE_M
INTERIOR = (np.abs(BOARD[:, :2]) <= 2 * SQUARE_M).all(axis=1)
MAX_RMS_PX = 0.5
MAX_GAP_US = 50000


def pose(image):
    """Solve the RGB pose before consulting the corresponding depth image."""
    import cv2

    found, corners = cv2.findChessboardCorners(image, (9, 7))
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    corners = cv2.cornerSubPix(image, corners, (4, 4), (-1, -1), criteria)
    success, rotation, translation = cv2.solvePnP(BOARD, corners, K, None)
    if not success:
        return None
    predicted = cv2.projectPoints(BOARD, rotation, translation, K, None)[0]
    difference = predicted.reshape(-1, 2) - corners.reshape(-1, 2)
    rms = np.sqrt(np.mean(np.sum(difference**2, axis=1)))
    if not np.isfinite(rms) or rms > MAX_RMS_PX:
        return None
    points = BOARD @ cv2.Rodrigues(rotation)[0].T + translation.ravel()
    if not np.isfinite(points).all() or any(points[:, 2] <= 0):
        return None
    # Match the same physical corners even when OpenCV reverses the grid order.
    if points[0, 0] > points[-1, 0]:
        points = points[::-1]
    return points[INTERIOR]


def interpolate(times, positions, timestamp):
    """Bracket a depth exposure with two consecutive color poses, never crossing a long gap."""
    i = bisect_left(times, timestamp)
    if i == 0 or i == len(times):
        return None
    left, right = times[i - 1 : i + 1]
    a, b = positions[left], positions[right]
    if a is None or b is None or right - left > MAX_GAP_US:
        return None
    return a + (b - a) * ((timestamp - left) / (right - left))


def patches(frame, time, points, depth):
    """Use a local 7 × 7 median. Fewer than 25 valid pixels indicate a missing patch."""
    coords = points @ K.T
    pixels = np.rint(coords[:, :2] / coords[:, 2:]).astype(int)
    for corner, ((u, v), z) in enumerate(zip(pixels, points[:, 2])):
        if not (3 <= u < depth.shape[1] - 3 and 3 <= v < depth.shape[0] - 3):
            continue
        patch = depth[v - 3 : v + 4, u - 3 : u + 4]
        valid = patch[patch > 0] / 5000
        error = (np.median(valid) - z) * 1000 if len(valid) >= 25 else np.nan
        yield frame, time, z, corner, error


def _decode(data, mode):
    import cv2

    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), mode)
    if image is None or image.shape != (480, 640):
        raise ValueError("expected one 640 × 480 image")
    return image


def _read(stream):
    """Read PNG members without extracting files or trusting archive paths."""
    import cv2

    color, depth = {}, {}
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.endswith(".png"):
                continue
            folder, channel, name = entry.name.split("/")
            if folder != SEQUENCE or channel not in ("rgb", "depth"):
                raise ValueError("unexpected image in calibration archive")
            timestamp = int(Path(name).stem.replace(".", ""))
            data = archive.extractfile(entry).read()
            if channel == "rgb":
                color[timestamp] = pose(_decode(data, cv2.IMREAD_GRAYSCALE))
            else:
                depth[timestamp] = data
    return color, depth


def run(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        if h.hexdigest() != SHA256:
            raise ValueError("expected the Freiburg 3 large checkerboard archive")
        import cv2

        cv2.setNumThreads(1)
        stream.seek(0)
        color, depth = _read(stream)
    times = sorted(color)
    measurements = []
    for index, (timestamp, data) in enumerate(sorted(depth.items())):
        points = interpolate(times, color, timestamp)
        if points is None:
            continue
        t = (timestamp - times[0]) / 1_000_000
        measurements.extend(patches(index, t, points, _decode(data, cv2.IMREAD_UNCHANGED)))
    source = dict(
        sequence=SEQUENCE,
        url=URL,
        sha256=SHA256,
        opencv=cv2.__version__,
        intrinsics=K.tolist(),
        square_m=SQUARE_M,
        maximum_rms_px=MAX_RMS_PX,
        maximum_gap_us=MAX_GAP_US,
        color_frames=len(color),
        accepted_poses=sum(p is not None for p in color.values()),
        depth_frames=len(depth),
    )
    return dict(source=source, **profile(measurements))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local TUM Freiburg 3 checkerboard archive (.tgz)")
    parser.add_argument("--output", type=Path, required=True, help="New JSON depth profile")
    args = parser.parse_args()
    record = run(args.archive)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(record["evaluation"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
