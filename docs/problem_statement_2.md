# Problem Statement 2 — Location and dimensional verification

## Scope and source

This proposal follows the established Problem Statement 2 description supplied in the Step 13 brief. A search of the workspace, tracked history, local project attachments, and likely local document locations found no original VizExperts assignment wording. No verbatim assignment requirement or manufacturing tolerance is inferred.

The goal is to verify where a component sits and whether its visible dimensions meet CAD specifications, with traceable geometry, units, uncertainty, and engineering limits. The implementation checkpoint is Step 12. Everything that produces or accepts physical measurements in this document is proposed.

| Diagram | Contents |
| --- | --- |
| [System architecture](architecture/ps2_system_architecture.svg) | Acquisition, expected and observed evidence, measurement, and output |
| [Coordinate systems](architecture/ps2_coordinate_systems.svg) | CAD, datum plane, camera, and photo coordinates |
| [Verification workflow](architecture/ps2_verification_workflow.svg) | Parallel location and dimension branches with a shared decision engine |
| [Application integration](architecture/ps2_application_integration.svg) | Existing module reuse and future PS2 boundaries |

## Existing implementation and measurement gaps

| Implemented functionality | Proposed PS2 use | Current limitation |
| --- | --- | --- |
| Dataset validation and image I/O in `dataset.py` and `image_io.py` | Reuse format, alpha, mapping, and asset checks | No camera or traceable scale validation |
| Stencil extraction in `components.py` | Preserve stencil IDs, native masks, connected regions, and CAD pixel geometry | Stencil extents are visible rendered support, with no physical units |
| Global registration and projection in `registration.py` and `projection.py` | Generate expected image coordinates and report alignment quality | Approximate image transform with sparse support, without metric pose |
| Guarded stencil localization in `stencil_centers.py` and local registration in `local_registration.py` | Seed search regions and preserve alternate locations | A CAD-supported center is an initialization. Observed geometry requires camera evidence |
| Structural matching, rim detection, and site descriptors | Propose independent edges, centers, and landmarks for qualification | Tentative cues, incomplete outlines, and unresolved identity or occlusion |
| Reporting, native overlays, Streamlit dashboard, and isolated execution | Reuse artifact discipline, distinct evidence styles, viewing, and orchestration | Existing reports and execution implement the presence workflow. PS2 needs its own contract and commands |

The supplied images and mappings support pixel diagnostics. The local inventory provides no verified intrinsics, scale artefact, metric CAD geometry, nominal physical dimensions, or engineering tolerances. Detection remains unresolved. The manually guided global homographies used four fit landmarks and returned about 14–15 px held-out RMSE. Identity did better on those sparse held-out points. The automatic SIFT and ORB fits never passed the gates. SIFT retained at most two and ORB at most one mutually consistent pair per photo. Use datum points spread across each measured surface and test coverage around the feature. Shared photo variants should stay in one evaluation split. [Saved registration experiments](image_registration.md)

## Input contract and capability gates

Use a versioned input manifest with an inspection ID, immutable asset references and hashes, assembly revision, view IDs, image dimensions, crop and orientation metadata, and the relationship between component IDs, stencils, physical features, and datums. Record camera serial or setup ID, lens settings, acquisition date, and calibration validity scope. Every nominal, tolerance, reference, and measurement has an explicit unit and coordinate frame.

| Capability | Required inputs | Optional inputs and constraints |
| --- | --- | --- |
| Pixel-space verification | CAD render, native photograph, named stencil and mapping tied to that render, valid image support, adequate correspondence, and independently observed feature geometry | Pixel nominal or tolerance only when defined on the same image grid and approved for that use |
| Metric planar verification | Pixel inputs, measured coordinates for a reference on the feature plane, a valid distortion treatment, a known plane-to-datum relationship, and feature-specific CAD nominals and tolerances | A calibrated camera with board pose is preferred. An independently verified direct plane homography can suffice under controlled optics with bounded residual distortion |
| Metric 3D and multi-view verification | Unit-bearing original 3D CAD or equivalent surveyed feature model, controlled camera calibration and poses, metrically resolved views or depth, traceable scale, and enough observed surfaces | Stereo/multi-view frames, depth images or point clouds, capture timing, depth scale and camera-to-depth transform |

Each engineering measurement definition identifies the component and feature, datum and axes, measurement type, endpoints or contour convention, nominal, tolerance bounds, unit, drawing or PMI revision, and authority. Bounds may be asymmetric or one-sided. Missing references disable conformance for the affected measurand. The input validator must flag frame, plane, scale, and revision mismatches before comparison.

## Camera, coordinates, and physical scale

Use a right-handed assembly datum frame with explicit CAD-to-datum transform and length units. Use a camera frame with positive depth in front of the lens. Native photo pixel axes point right and down. Rectified plane axes follow the engineering datum definition. Keep raw, undistorted, and rectified coordinates tagged separately.

- **Intrinsics** $K$ store focal lengths $f_x,f_y$ in pixels and principal point $(c_x,c_y)$. Store image size, lens model and coefficients. Correct radial and tangential distortion or use a validated fisheye model. Adjust intrinsics for a known crop or resize. Recalibrate if focus, zoom, or capture settings leave the validation scope.
- **Extrinsics** $(R,t)$ map datum points into the camera. Compute $X_c=R X_d+t$ with $Z_c>0$. Perspective divides by depth. The homogeneous undistorted image point satisfies $\tilde p_u\sim K X_c$. For raw pixels, apply lens distortion to normalized coordinates $(X_c/Z_c,Y_c/Z_c)$ before applying intrinsics. Compare observations and predictions in the same image domain. [OpenCV camera calibration and 3D reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
- **Plane rectification** uses $s\tilde p_u=H_{I\leftarrow P}[X,Y,1]^T$ for a plane frame with $Z=0$ and known units. If $(R,t)$ maps that plane frame into the camera, $H_{I\leftarrow P}=K[r_1\ r_2\ t]$. Alternatively estimate the homography from at least four well-distributed correspondences in general position, with extra correspondences for independent verification. Apply the inverse and divide by the homogeneous coordinate to recover metric plane coordinates. Reject ill-conditioned inverses, excessive extrapolation and targets on a different plane.
- **Known scale** may come from a surveyed fixture, calibrated scale artefact, checkerboard, or measured ArUco/ChArUco board. Verify physical corner spacing and board flatness. Use several board poses across the image for intrinsic calibration and an in-scene board or fiducials for pose or plane mapping. Register the board axes to the assembly datum. Under an already rectified, uniformly scaled grid, a known distance (D) spanning (d) pixels yields (D/d) length units per rectified pixel. One reference length in an unrectified image cannot establish general projective rectification. [OpenCV ArUco and ChArUco calibration](https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html)

A raw pixel span depends on focal length, viewing angle, lens distortion, and object distance. Scaling scene size and distance together can leave a single image unchanged. A global pixels-to-millimetres ratio is invalid for general uncalibrated perspective, across planes, or at unknown depth. With one calibrated camera, an undistorted pixel defines a ray. A known plane can locate the ray intersection. A general 3D point requires another independent constraint.

## Registration architecture

Use independent assembly landmarks or fiducials to establish pose before measuring the target component. Fitting to the same feature whose displacement is being checked can absorb the defect. Store transform direction, fit IDs, inlier residuals, holdout residuals, spatial support, pose alternatives, uncertainty, and the affected validity region.

| Strategy | Proposed method and applicability | Abstention conditions |
| --- | --- | --- |
| A. CAD render to photograph in 2D | ROI-constrained features or manual landmarks with similarity, affine, or homography according to geometric support. Use ratio and mutual checks where helpful, then robust fitting and independent holdouts. Suitable for expected pixel overlays or controlled same-view diagnostics | Sparse or clustered matches, repeated hardware, poor residuals, degeneracy, cross-plane parallax, or excessive extrapolation |
| B. Planar component registration | Match datum fiducials to measured plane coordinates. Estimate a robust homography on distortion-corrected pixels, refine and verify with distributed holdouts. Use separate maps for distinct surfaces | Scale reference is absent, target is off-plane, registration is unstable, or residuals and propagated uncertainty exceed the validated envelope |
| C. Calibrated 3D CAD to photograph | Match known 3D assembly datums to measured 2D points and use PnP with robust outlier rejection and reprojection refinement. Project model features with calibrated intrinsics and test positive depth and visibility | Weak landmark geometry, unresolved pose alternatives, poor spatial support, invalid intrinsics, or registration at a scale too coarse for the target |
| D. Multi-view or depth | Calibrate views and baseline or sensor depth scale, triangulate independently matched features, and refine jointly. Where appropriate, align scaled point clouds to CAD with coarse datum alignment and robust ICP refinement | Insufficient parallax, inconsistent cross-view matches, depth holes and reflective surfaces, low overlap, or registration that drifts to a symmetric solution |

Use RANSAC or an equivalent robust estimator to reject inconsistent correspondences. Select residual thresholds in the correct image or physical units and refine on accepted matches. A fit still needs independent holdouts and spatial coverage checks. PnP provides assembly pose from known datum geometry. A component pose requires independently associated component features. A global overlap score or optimized point-cloud residual alone cannot qualify the local feature being measured. [OpenCV calibration and pose estimation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

## Component localization

1. Extract each exact stencil and keep its full mask, split connected regions, IDs, contours, and transform provenance. Use dominant regions or guarded clusters to initialize search. Keep detached regions and candidate alternatives when physical assignment is unresolved. A detached silhouette can reflect occlusion, raster fragmentation, or another unresolved feature.
2. Project expected CAD boundaries, mounting centers and axes. Gate validity by the correct surface, field of view, alpha mask, and predicted visibility. Store those as expected geometry, including if no matching part is observed.
3. Extract independently observed photo features inside and around the predicted search region. Candidate methods include edge and contour tracing, robust line or circle fitting in the measurement domain, and future validated segmentation. Fit landmarks, centers and orientation to those observed features. A projected silhouette or a proxy box center cannot fill a missing observation. Retain shape residuals and quantify how much of each edge or circumference was visible.
4. Associate observations by part ID, expected geometry, mounting pattern, neighboring context, declared symmetries, and visibility; keep competing candidates until the ambiguity gate passes. A recess can locate a mounting site while the component remains unconfirmed. Treat glare, shadows, invalid alpha and physical occlusion as separate causes of unavailable evidence. If partial evidence fits several identities, planes, centers or rotations, return an unresolved result.

## Measurement definitions

Use corresponding features in a common frame. Subscript (n) is nominal and (o) observed. An image comparison uses pixels and image axes. A metric plane comparison uses declared engineering axes and length units. Convert all points to the measurement frame before calculating distances or angles. Use the same datum transform and definition for expected and observed geometry, with actual observed points from the image or sensor.

| Location quantity | Definition |
| --- | --- |
| Horizontal and vertical displacement | $\Delta x=x_o-x_n$, $\Delta y=y_o-y_n$. Pixel vertical is positive downward. Engineering vertical follows the declared datum direction |
| Euclidean position deviation | $d=\sqrt{(\Delta x)^2+(\Delta y)^2}$. Treat $d$ as a radial measurand with nominal zero and an explicitly defined one-sided zone |
| In-plane orientation | Let $\delta=\theta_o-\theta_n$ and let $T$ be the feature symmetry period. Then $\Delta\theta=((\delta+T/2)\bmod T)-T/2$. Use $2\pi$ for directed axes and $\pi$ for undirected axes. A circular outline alone has no observable orientation |
| Mounting-hole alignment | Associate hole IDs and retain signed residuals $\mathbf r_i=\mathbf c_{o,i}-\mathbf c_{n,i}$. Use $\max_i\lVert\mathbf r_i\rVert_2$ or RMS if specified. Keep the assembly datum fixed during the check |
| Relative component spacing | $s=\lVert\mathbf p_j-\mathbf p_i\rVert_2$ for the declared pair. Compare $s_o-s_n$, or measure signed separation along a drawing axis |
| Optional 3D pose | For poses in a common assembly frame, $\Delta\mathbf t=\mathbf t_o-\mathbf t_n$ and $R_\Delta=R_n^T R_o$. Rotation magnitude is $\arccos(\operatorname{clip}((\operatorname{tr}R_\Delta-1)/2,-1,1))$. Minimize over equivalent poses only for declared CAD symmetries |

| Dimension | Proposed observation method |
| --- | --- |
| Width and height | Intersect fitted observed edges with drawing-defined measurement lines. For a drawing-defined span of a complete observed contour $B$ along datum unit axis $\mathbf e$, compute $\max_{\mathbf p\in B}(\mathbf e^T\mathbf p)-\min_{\mathbf p\in B}(\mathbf e^T\mathbf p)$. Screen-aligned extents are valid only when the drawing or pixel protocol defines them |
| Diameter | Rectify the physical plane, qualify visible circumference and fit a metric circle to independent samples. $D=2\hat r$. In the raw perspective image a circle generally projects to a conic. An ellipse's pixel axes are not proof of physical diameter |
| Hole spacing | Fit observed hole centers on one valid plane, associate their IDs, then calculate center-to-center distance with uncertainty from both centers and their shared calibration |
| Component boundary dimensions | Extract visible contours and measure drawing-defined profile distances, spans or perimeter in the declared frame. Align by assembly datums. Missing or occluded arcs require qualified alternate views before a full-profile dimension is reported |
| Depth and thickness | Use calibrated depth, sufficient multi-view geometry with both surfaces visible, or a physical instrument. For declared parallel supporting surfaces with unit normal $\mathbf n$, normal separation is $\lvert\mathbf n^T(\mathbf p_2-\mathbf p_1)\rvert$. Hidden surfaces may require a micrometer, a CMM, or another qualified method |

For a scalar measured quantity (m), the signed deviation is (m_o-m_n) and absolute deviation is its magnitude. Vector, radial, and positional tolerance zones need their own drawing-defined tests. A radius error, for instance, must not be compared directly against a diametral zone unless the definition explicitly converts it.

## Tolerance, uncertainty, and decisions

Represent the drawing's allowed set with explicit lower and upper limits, inclusive boundary convention, and a decision rule ID. For nominal (m_n) and signed engineering allowances (a_-,a_+), limits on the observed value are $L=m_n+a_-$ and $U=m_n+a_+$. One missing bound means unbounded only when explicitly specified as one-sided; otherwise the tolerance definition is unavailable.

Propagate sensor, feature fit, distortion, scale artefact, datum registration, repeatability, and model errors. For a differentiable measurement $g(\mathbf x)$, use $u_c^2\approx J_g\Sigma_{\mathbf x}J_g^T$, including common-source correlations. Use calibrated simulation or repeat observations for nonlinear and asymmetric intervals. For a justified symmetric approximation, expanded half-width $U_e=k u_c$. Store $k$, coverage interpretation, method and contributors. Validate residual bias on independent fixtures and account for it in the uncertainty model. Poor holdouts or unresolved ambiguity can invalidate a point estimate. [JCGM measurement uncertainty guidance](https://www.bipm.org/en/doi/10.59161/jcgmgum-1-2023)

Proposed interval rule for a qualified scalar observation and inclusive allowed interval $[L,U]$:

| Outcome | Decision |
| --- | --- |
| `WITHIN_TOLERANCE` | The qualified measurement interval lies entirely inside the allowed set |
| `OUT_OF_TOLERANCE` | The interval and allowed set are disjoint |
| `UNCERTAIN` | The interval overlaps the allowed set and extends outside it, or a material unresolved alternative prevents one qualified decision |
| `NOT_ASSESSABLE` | Prerequisites for the declared test are absent, such as compatible scale, datum, tolerance, visibility, or a qualified observation |

The same set logic can be applied to a coverage region and a radial or positional zone. Agreement risk depends on the uncertainty model and coverage. Agree the production rule and acceptable false-accept and false-reject risks with the engineering authority. Presence status stays in the existing PS1 report. Dimensional and location outcomes apply only to the specific measurand; a visible mount or projected silhouette does not establish component presence. [JCGM conformity assessment guidance](https://www.bipm.org/en/doi/10.59161/JCGM106-2012)

## Proposed report contract

Use a separate PS2 artifact with `schema_version`, `inspection_id`, and a list of measurements. Each row identifies component and feature, measurand, frame, unit, nominal and observed values, deviations, tolerance and rule, uncertainty, outcome, calibration and registration provenance, separate expected and observed geometry, validity and reasons, and limitations. Include drawing revision, asset hashes, view IDs, and existing PS1 report reference where available. The proposed schema examples omit runtime execution fields.

- [Proposed Draft 2020-12 schema](architecture/ps2_measurement_report.schema.json)
- [Four synthetic outcome examples](architecture/ps2_measurement_report.examples.json)

All example values, identifiers, tolerances, and geometry are hypothetical. Runtime validation would also check arithmetic, units and frames, interval ordering and outcome logic. The shape schema alone cannot enforce those relationships.

## Future validation strategy

Acquire independently measured specimens spanning nominal, borderline, and outside limits. Use planar plates with surveyed holes, calibrated step or thickness gauges, and assemblies with adjustable misalignment and repeatable datums. Reference geometry can come from calibrated calipers, a micrometer, optical comparators or CMM, with uncertainty and identification retained. Acquire controlled views with variations in angle, distance, light, focus, glare, occlusion, repeated parts and depth discontinuities. Include deliberate wrong-plane and unknown-scale cases. Split by physical specimen and acquisition session, keep variants together, and freeze algorithms and thresholds before held-out evaluation. Human-initialized trials are a separate diagnostic cohort.

- **Calibration and pose:** held-out reprojection RMSE $\sqrt{\sum_i\lVert\hat p_i-p_i\rVert_2^2/N}$, plus per-view residuals, spatial support, and scale error against an independent artefact. Use points that did not fit calibration or registration.
- **Localization and dimensions:** signed and Euclidean localization errors against independent reference points. Report dimensional absolute error $\lvert m_o-m_{\mathrm{ref}}\rvert$ and MAE $\sum_i\lvert m_{o,i}-m_{\mathrm{ref},i}\rvert/N$, with bias, percentiles, and maximum by feature, frame and unit. Include all denominators and unavailable subsets.
- **Repeatability and uncertainty:** repeat captures with fixed conditions, then vary operator or fixture for reproducibility. Estimate within-condition spread and between-condition variation. Check whether the reported intervals cover reference values at the declared rate, accounting for reference uncertainty.
- **Tolerance decisions:** report decided-only classification accuracy, confusion matrix, false-accept and false-reject rates, and definitive coverage on specimens with credible independent conformity labels. Report uncertain and not-assessable rates separately. Stratify by occlusion, perspective, and distance from tolerance boundaries. Report counts and undefined metrics explicitly.

No PS2 measurement, uncertainty, or accuracy result has been measured on the supplied dataset.

## Implementation roadmap

| Phase | Dependencies and main risk | Proposed acceptance criteria |
| --- | --- | --- |
| 1. Calibrated planar inspection | Stable optics, traceable board and fixture datums. Risk of off-plane targets or weak spatial support | Independent scale and holdout checks meet a preregistered engineering budget across the work area. Known off-plane cases abstain |
| 2. Reliable localization and segmentation | Labeled feature contours and landmarks across viewpoints, repeated parts and occlusion. Risk of copying expected CAD geometry into observations | Held-out localization and boundary errors meet feature-specific budgets, with observable independence and explicit ambiguity coverage |
| 3. Physical dimensional verification | Qualified plane, drawing nominals and limits, reference instruments, uncertainty model. Risk of systematic bias and optimistic conformity | Against traceable gauges, meet approved bias, repeatability, interval-coverage, error and false-accept limits with a reported abstention denominator |
| 4. Calibrated 3D and multi-view | Metric CAD geometry, calibrated camera poses and baseline or depth sensor. Risk of degeneracy, mismatches and hidden surfaces | Independent 3D landmark and dimension errors meet approved budgets. Unsupported depth and ambiguous pose abstain |
| 5. Industrial validation and deployment | Frozen test protocol, production fixtures, gauge studies and operator workflow. Risk of drift and distribution shift | Meet agreed repeatability, risk and throughput gates across independent lots and operators. Log calibration drift, provenance and recovery |

The future app should run PS2 in a separate namespace and with explicit readiness gates for pixel, planar, and 3D measurements. Link shared case and component IDs to PS1. Keep PS1 artifacts immutable and label measurement units, frames, uncertainty, and reasons for abstention in a separate report and dashboard view.
