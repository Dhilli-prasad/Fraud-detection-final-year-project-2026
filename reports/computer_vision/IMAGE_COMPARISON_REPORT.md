# Before/after image comparison report

## Result availability

No verified before/after images of the same vehicle are available in the workspace, and no damage-specific model weights exist. **No comparison was performed and no visual findings are reported.** The software returns `comparison_inconclusive` when the detector is unavailable, an input is invalid, or alignment is unreliable.

## Implemented comparison procedure

1. Validate JPEG/PNG/WebP input, byte size, dimensions, pixel count, and decodability.
2. Report heuristic image-quality warnings (small dimensions, blur, very dark, or overexposed images). These thresholds are software safeguards, not validated insurance-image quality limits.
3. Run the same verified damage detector on both images.
4. Estimate an after-to-before homography using ORB (SIFT is optional when present); require at least 20 geometrically consistent matches, at least 0.35 inlier ratio, and a median reprojection error within five pixels.
5. Map after-image boxes to before-image coordinates and match same-class boxes only when intersection-over-union is at least 0.1.
6. Return only visual observations. Every comparison explicitly sets `same_vehicle_identity_verified=false` and `damage_timing_established=false`.

Feature alignment checks whether image regions can be geometrically related; it does not identify a vehicle. Different camera angles, occlusion, lighting, repair, cropping, compression, or model errors can make a feature appear in only one image. A “visible only” observation is not proof the damage appeared, disappeared, or occurred between the photographs.

## Severity

No validated severity labels or model are present. The service reports `severity_unavailable`. Bounding-box area fraction is a descriptive visible-extent measurement only; it is not a Minor/Moderate/Severe score and is not physical repair cost.

## Image privacy and retention

Image bytes are validated before use. Source evidence storage is opt-in, claim IDs are hashed for folder association, filenames are content-derived, and metadata contains no raw claim ID. Retention can be configured in days; expired items are listed for an operator and are not automatically deleted. Keep private images and generated artifacts out of version control.

The visual service always requests human review and leaves `fraud_probability` and `fraud_risk_category` unset. Visual evidence is not combined with the separate tabular fraud-risk probability.
