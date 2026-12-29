"""Default parameters for the NanoTrack tracking pipeline."""

from enum import StrEnum


class TemplateUpdateMode(StrEnum):
    """Control automatic updates to the target appearance template."""

    FIXED = "fixed"
    ADAPTIVE = "adaptive"


# Model files and inference
# Extracts features from template and search crops.
BACKBONE_PATH = "models/nanotrack_backbone_sim.onnx"
# Matches features and predicts candidate boxes.
HEAD_PATH = "models/nanotrack_head_sim.onnx"
# ONNX backend when the caller supplies no providers.
DEFAULT_PROVIDER = "CPUExecutionProvider"
# ONNX intra-op threads per session.
INFERENCE_THREADS = 1

# NanoTrack model geometry (must match the ONNX model)
# Side of the resized template input, in pixels.
TEMPLATE_SIZE = 127
# Side of the resized search input, in pixels.
SEARCH_SIZE = 255
# Number of candidate locations along each score-map axis.
SCORE_SIZE = 15
# Spacing of adjacent candidate centers in model-input pixels.
STRIDE = 16

# Search crops and visual box selection
# Fraction of width + height added to each target dimension for crop context.
CONTEXT = 0.5
# Strength of the penalty for changes in scale or aspect ratio.
PENALTY_K = 0.138
# Weight of the center-favoring Hann window in candidate ranking.
WINDOW_INFLUENCE = 0.455
# Maximum fraction of new dimensions blended into the visual box.
SIZE_LEARNING_RATE = 0.348
# Fraction of width + height used in the candidate scale penalty.
SIZE_SCORE_PADDING = 0.5
# Minimum decoded visual width or height in source pixels.
MIN_BOX_SIDE = 10
# Minimum accepted input frame width or height in pixels.
MIN_FRAME_SIDE = 10

# Visual scoring and template adaptation
# Minimum classifier confidence for a successful visual update.
CONFIDENCE_THRESHOLD = 0.0
# Compare the candidate to the reference and current template.
APPEARANCE_SCORING = True
# Appearance contribution to combined_score; the remainder is classifier
# confidence.
APPEARANCE_WEIGHT = 0.25
# Minimum appearance confidence for a successful visual update.
APPEARANCE_THRESHOLD = 0.5
# Use "adaptive" to allow automatic template updates.
TEMPLATE_UPDATE_MODE = TemplateUpdateMode.ADAPTIVE
# Minimum appearance confidence for automatic adaptation.
TEMPLATE_UPDATE_THRESHOLD = 0.8
# Fraction of candidate embedding incorporated per eligible update.
TEMPLATE_UPDATE_RATE = 0.1
# Pixel-template low-pass cutoff for refresh; zero bypasses filtering.
TEMPLATE_CUTOFF_HZ = 0.0

# Camera motion and homography acceptance
# Optical-flow image scale relative to full resolution.
ESTIMATION_SCALE = 0.5
# Total background feature budget distributed across four quadrants.
MAX_CORNERS = 150
# Minimum corner response relative to the best in its quadrant.
CORNER_QUALITY = 0.01
# Minimum spacing between selected corners in full-resolution pixels.
MIN_CORNER_DISTANCE = 7.0
# Full-resolution pixel tolerance for flow consistency and RANSAC fitting.
RANSAC_THRESHOLD = 3.0
# Minimum number of matching points supporting the homography.
MIN_INLIERS = 8
# Minimum fraction of valid flow matches agreeing with the fit.
MIN_INLIER_FRACTION = 0.5
# Minimum number of quadrants represented among inliers.
MIN_INLIER_QUADRANTS = 3
# Reject a normalized homography with a smaller image-corner or target depth.
MIN_PROJECTIVE_DEPTH = 1e-6
# Reject poorly conditioned full-resolution homographies above this value.
MAX_HOMOGRAPHY_CONDITION = 1e10

# Kalman covariance diagonals in state order [cx, cy, area, ratio, vx, vy, area velocity]
# Initial uncertainty after seeding.
INITIAL_VARIANCES = (10.0, 10.0, 10.0, 10.0, 10_000.0, 10_000.0, 10_000.0)
# Uncertainty added per prediction step.
PROCESS_VARIANCES = (1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001)
# Base measurement noise for [cx, cy, area, ratio].
MEASUREMENT_VARIANCES = (1.0, 1.0, 10.0, 10.0)
# Positive geometry floor and tolerance for projecting a center to infinity.
KALMAN_EPSILON = 1e-6
# Normal multiplicative change allowed in measured area and aspect ratio.
MAX_SIZE_RATIO = 1.25
# Default multiplier on all four measurement variances.
MEASUREMENT_NOISE_MULTIPLIER = 1.0
# Additional area variance multiplier for a standalone Kalman correction.
AREA_NOISE_MULTIPLIER = 1.0

# Stabilized NanoTrack measurement acceptance and fusion
# Minimum raw template cosine similarity for Kalman correction.
TEMPLATE_SIMILARITY_THRESHOLD = 0.5
# Allowed factor of change in either dimension after a missed correction.
REACQUISITION_SIZE_RATIO = 1.75
# Lower bound on combined_score before taking its reciprocal to scale noise.
SCORE_FLOOR = 0.05
# Lower values give the measured NanoTrack area more influence.
VISUAL_AREA_NOISE_MULTIPLIER = 0.25
# Upward area measurement cap relative to prediction while area velocity is
# negative.
RECOVERY_AREA_RATIO = 2.5
