"""The OpenCV COCFARM needs, and a check that it's there.

The Windows release ships a trimmed OpenCV (packaging/opencv_build.py): only
the modules and image formats COCFARM uses. :data:`NAMES` is every ``cv2.``
name COCFARM's code uses (tests/test_opencv_build.py keeps it in step with
the code), and :func:`missing` checks they're there and the parts that a
name alone can't show (image formats, ORB, the affine fit) work. The exe's
self-test runs it, so a release whose OpenCV lacks something fails to build.
"""

from __future__ import annotations

NAMES = (
    "BFMatcher", "BORDER_CONSTANT", "BORDER_REPLICATE", "CC_STAT_AREA", "CC_STAT_HEIGHT", "CC_STAT_LEFT",
    "CC_STAT_TOP", "CC_STAT_WIDTH", "CHAIN_APPROX_NONE", "CHAIN_APPROX_SIMPLE", "COLOR_BGR2GRAY", "COLOR_BGR2HSV",
    "COLOR_GRAY2BGR", "COLOR_RGBA2BGR", "CV_32F", "FONT_HERSHEY_SIMPLEX", "GaussianBlur", "IMREAD_COLOR",
    "IMREAD_GRAYSCALE", "IMREAD_UNCHANGED", "INTER_AREA", "INTER_CUBIC", "INTER_LINEAR",
    "INTER_NEAREST", "MARKER_CROSS", "MARKER_TILTED_CROSS", "MORPH_CLOSE", "MORPH_ELLIPSE", "MORPH_OPEN",
    "MORPH_RECT", "NORM_HAMMING", "ORB_create", "RANSAC", "RETR_CCOMP", "RETR_EXTERNAL", "Sobel",
    "TM_CCOEFF_NORMED", "absdiff", "blur", "boundingRect", "circle", "connectedComponentsWithStats",
    "contourArea", "convertScaleAbs", "convexHull", "copyMakeBorder", "countNonZero", "createCLAHE",
    "createHanningWindow", "cvtColor", "dilate", "drawMarker", "erode", "estimateAffinePartial2D",
    "fillConvexPoly", "fillPoly", "filter2D", "findContours", "findNonZero", "getStructuringElement", "imdecode",
    "imencode", "inRange", "line", "matchTemplate", "max", "medianBlur", "merge", "minMaxLoc",
    "moments", "morphologyEx", "phaseCorrelate", "pointPolygonTest", "putText", "rectangle", "resize", "split",
    "subtract",
    "FONT_HERSHEY_DUPLEX", "LINE_AA", "REDUCE_AVG", "cartToPolar", "getRectSubPix", "getTextSize",
    "meanStdDev", "ocl", "reduce", "setNumThreads",
    # Live tracking, image storage and tactical detection.
    "COLOR_BGR2RGB", "HoughLinesP", "TERM_CRITERIA_COUNT", "TERM_CRITERIA_EPS", "arrowedLine", "boxFilter",
    "calcOpticalFlowPyrLK", "warpAffine", "dnn", "error", "goodFeaturesToTrack", "imread", "imwrite",
)
FORMATS = (".png", ".jpg", ".webp")  # read and written: screenshots, pictures, error shots


def missing() -> list[str]:
    """What COCFARM needs that this OpenCV lacks (empty: all there)."""
    import cv2
    import numpy as np

    gone = [name for name in NAMES if not hasattr(cv2, name)]
    if gone:
        return gone
    rng = np.random.default_rng(1)
    image = (rng.random((96, 96, 3)) * 255).astype(np.uint8)
    for suffix in FORMATS:
        try:
            ok, data = cv2.imencode(suffix, image)
            back = cv2.imdecode(data, cv2.IMREAD_COLOR) if ok else None
        except cv2.error:
            back = None
        if back is None or back.shape != image.shape:
            gone.append(f"{suffix} images")
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found = cv2.matchTemplate(gray, gray[20:40, 20:40], cv2.TM_CCOEFF_NORMED)
        if cv2.minMaxLoc(found)[3] != (20, 20):
            gone.append("matchTemplate")
        cv2.ORB_create(100).detectAndCompute(gray, None)
        points = rng.random((10, 2)).astype(np.float32) * 90
        fit, _ = cv2.estimateAffinePartial2D(points, points + 3, method=cv2.RANSAC)
        if fit is None or not np.allclose(fit[:, 2], 3, atol=.1):
            gone.append("estimateAffinePartial2D")
    except cv2.error as exc:
        gone.append(f"OpenCV failed: {exc}")
    return gone
