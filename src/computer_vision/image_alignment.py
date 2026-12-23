"""Conservative feature-based registration for visual before/after comparison."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.computer_vision.image_preprocessing import resize_for_alignment


@dataclass(frozen=True)
class AlignmentResult:
    """Homography maps after-image coordinates into before-image coordinates."""

    reliable: bool
    homography_after_to_before: np.ndarray | None
    method: str
    tentative_match_count: int
    inlier_count: int
    inlier_ratio: float
    median_reprojection_error: float | None
    reason: str | None


def estimate_alignment(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    *,
    method: str = "ORB",
    minimum_matches: int = 20,
    minimum_inlier_ratio: float = 0.35,
    ransac_threshold: float = 5.0,
) -> AlignmentResult:
    """Estimate a projective alignment; report inconclusive rather than guessing."""
    if method not in {"ORB", "SIFT"}:
        raise ValueError("method must be ORB or SIFT.")
    if minimum_matches < 4 or not 0.0 <= minimum_inlier_ratio <= 1.0:
        raise ValueError("Alignment thresholds are invalid.")
    before = resize_for_alignment(before_rgb)
    after = resize_for_alignment(after_rgb)
    before_scale_x = before.shape[1] / before_rgb.shape[1]
    before_scale_y = before.shape[0] / before_rgb.shape[0]
    after_scale_x = after.shape[1] / after_rgb.shape[1]
    after_scale_y = after.shape[0] / after_rgb.shape[0]
    before_gray = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY)
    after_gray = cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)

    if method == "SIFT":
        if not hasattr(cv2, "SIFT_create"):
            return AlignmentResult(
                False, None, method, 0, 0, 0.0, None, "SIFT is unavailable in this OpenCV build."
            )
        detector = cv2.SIFT_create(nfeatures=3000)
        norm = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=3000)
        norm = cv2.NORM_HAMMING
    before_keypoints, before_descriptors = detector.detectAndCompute(before_gray, None)
    after_keypoints, after_descriptors = detector.detectAndCompute(after_gray, None)
    if (
        before_descriptors is None
        or after_descriptors is None
        or not before_keypoints
        or not after_keypoints
    ):
        return AlignmentResult(
            False, None, method, 0, 0, 0.0, None, "Insufficient image features for alignment."
        )

    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(after_descriptors, before_descriptors, k=2)
    good_matches = [
        first
        for pair in pairs
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < 0.75 * second.distance
    ]
    if len(good_matches) < minimum_matches:
        return AlignmentResult(
            False,
            None,
            method,
            len(good_matches),
            0,
            0.0,
            None,
            "Too few consistent feature matches.",
        )

    after_points = np.float32(
        [after_keypoints[match.queryIdx].pt for match in good_matches]
    ).reshape(-1, 1, 2)
    before_points = np.float32(
        [before_keypoints[match.trainIdx].pt for match in good_matches]
    ).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(
        after_points,
        before_points,
        cv2.RANSAC,
        ransac_threshold,
    )
    if homography is None or mask is None or not np.isfinite(homography).all():
        return AlignmentResult(
            False,
            None,
            method,
            len(good_matches),
            0,
            0.0,
            None,
            "A stable projective transform could not be estimated.",
        )
    inlier_mask = mask.ravel().astype(bool)
    inlier_count = int(np.count_nonzero(inlier_mask))
    inlier_ratio = inlier_count / len(good_matches)
    projected = cv2.perspectiveTransform(after_points, homography)
    errors = np.linalg.norm((projected - before_points).reshape(-1, 2), axis=1)
    median_error = float(np.median(errors[inlier_mask])) if inlier_count else None
    if inlier_count < minimum_matches or inlier_ratio < minimum_inlier_ratio:
        return AlignmentResult(
            False,
            None,
            method,
            len(good_matches),
            inlier_count,
            inlier_ratio,
            median_error,
            "Feature matching was not geometrically consistent enough.",
        )
    if median_error is None or median_error > ransac_threshold:
        return AlignmentResult(
            False,
            None,
            method,
            len(good_matches),
            inlier_count,
            inlier_ratio,
            median_error,
            "Alignment reprojection error is too high.",
        )
    after_to_resized = np.diag([after_scale_x, after_scale_y, 1.0])
    resized_to_before = np.diag([1.0 / before_scale_x, 1.0 / before_scale_y, 1.0])
    homography_original = resized_to_before @ homography @ after_to_resized
    homography_original /= homography_original[2, 2]
    return AlignmentResult(
        True,
        homography_original,
        method,
        len(good_matches),
        inlier_count,
        inlier_ratio,
        median_error,
        None,
    )
