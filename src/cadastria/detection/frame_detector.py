# from dataclasses import dataclass
# import cv2
# import numpy as np


# @dataclass
# class FrameDetectionResult:
#     found: bool
#     points: list | None
#     bounding_box: tuple | None
#     confidence: float
#     method: str


# # ---------------------------------------------------------------------------
# # Geometry helpers
# # ---------------------------------------------------------------------------

# def order_points(points: np.ndarray) -> np.ndarray:
#     """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
#     points = np.array(points, dtype=np.float32)
#     s = points.sum(axis=1)
#     diff = np.diff(points, axis=1).reshape(-1)
#     top_left = points[np.argmin(s)]
#     bottom_right = points[np.argmax(s)]
#     top_right = points[np.argmin(diff)]
#     bottom_left = points[np.argmax(diff)]
#     return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


# def _fit_line_cv(points: np.ndarray):
#     if points is None or len(points) < 30:
#         return None
#     points = points.astype(np.float32).reshape(-1, 1, 2)
#     vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
#     norm = float(np.sqrt(vx * vx + vy * vy))
#     if norm == 0:
#         return None
#     return (float(vx / norm), float(vy / norm), float(x0), float(y0))


# def _line_distance(points: np.ndarray, line) -> np.ndarray:
#     vx, vy, x0, y0 = line
#     x = points[:, 0]
#     y = points[:, 1]
#     return np.abs((x - x0) * vy - (y - y0) * vx)


# def _points_from_mask(mask: np.ndarray) -> np.ndarray:
#     ys, xs = np.where(mask > 127)
#     if len(xs) == 0:
#         return np.empty((0, 2), dtype=np.float32)
#     return np.column_stack([xs, ys]).astype(np.float32)


# def _intersect_lines(line_a, line_b):
#     vx1, vy1, x1, y1 = line_a
#     vx2, vy2, x2, y2 = line_b
#     A = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float32)
#     b = np.array([x2 - x1, y2 - y1], dtype=np.float32)
#     det = float(np.linalg.det(A))
#     if abs(det) < 1e-6:
#         return None
#     t, _ = np.linalg.solve(A, b)
#     return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


# # ---------------------------------------------------------------------------
# # Mask building (shared) -- separate horizontal / vertical ink
# # ---------------------------------------------------------------------------

# def _build_line_masks(binary: np.ndarray):
#     """Return (horizontal_lines, vertical_lines) masks of long strokes only."""
#     h, w = binary.shape[:2]
#     inverted = cv2.bitwise_not(binary)

#     horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 8), 1))
#     vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 8)))

#     horizontal_lines = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
#     vertical_lines = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
#     return horizontal_lines, vertical_lines


# # ---------------------------------------------------------------------------
# # Universal corner refinement
# # ---------------------------------------------------------------------------

# def _fit_edge_line_from_band(line_points, p1, p2,
#                              search_width=22, extend=40, inlier_width=3,
#                              outward=None):
#     """
#     Fit one real frame border near an approximate border segment p1->p2.

#     If `outward` (a 2D vector pointing from the frame centre toward the page edge
#     for this side) is given, the fit is biased to the OUTERMOST parallel stroke in
#     the band. This prevents interior ink (coordinate ticks, axis labels, legend
#     boxes that sit just inside the border) from pulling the fitted edge inward.
#     """
#     if line_points is None or len(line_points) < 50:
#         return None

#     p1 = np.array(p1, dtype=np.float32)
#     p2 = np.array(p2, dtype=np.float32)
#     direction = p2 - p1
#     length = float(np.linalg.norm(direction))
#     if length < 50:
#         return None

#     direction = direction / length
#     normal = np.array([-direction[1], direction[0]], dtype=np.float32)

#     # Orient `normal` to point outward if we know which way that is.
#     if outward is not None:
#         outward = np.array(outward, dtype=np.float32)
#         if float(normal @ outward) < 0:
#             normal = -normal

#     rel = line_points - p1
#     along = rel @ direction
#     signed = rel @ normal          # +ve = outward side of the rough edge
#     dist = np.abs(signed)

#     mask = (along >= -extend) & (along <= length + extend) & (dist <= search_width)
#     band_points = line_points[mask]
#     band_signed = signed[mask]
#     if len(band_points) < 50:
#         return None

#     if outward is not None:
#         # Find the outermost dense stroke. Histogram the signed offset; the true
#         # border is the strong cluster with the largest (most outward) offset.
#         lo, hi = float(band_signed.min()), float(band_signed.max())
#         if hi - lo > 2.0:
#             nbins = max(4, int(round(hi - lo)))
#             counts, edges = np.histogram(band_signed, bins=nbins, range=(lo, hi))
#             if counts.max() > 0:
#                 strong = np.where(counts >= 0.30 * counts.max())[0]
#                 if len(strong) > 0:
#                     b = int(strong.max())   # outermost strong bin
#                     centre = 0.5 * (edges[b] + edges[b + 1])
#                     keep = np.abs(band_signed - centre) <= max(inlier_width, 2.5)
#                     if keep.sum() >= 50:
#                         band_points = band_points[keep]

#     line = _fit_line_cv(band_points)
#     if line is None:
#         return None

#     fitted_direction = np.array([line[0], line[1]], dtype=np.float32)
#     if abs(float(fitted_direction @ direction)) < 0.90:
#         return None

#     distances = _line_distance(band_points, line)
#     inliers = band_points[distances <= inlier_width]
#     if len(inliers) >= 50:
#         line = _fit_line_cv(inliers)
#     return line


# def _refine_quad_from_rough(rough_points, horizontal_lines, vertical_lines,
#                             image_shape, search_width=22, extend=40):
#     """
#     Refine ANY rough rectangle (from any method) into a real, possibly-tilted
#     quadrilateral, using long horizontal/vertical ink near each rough edge.
#     Returns refined ordered points, or None.
#     """
#     rough_points = order_points(np.array(rough_points, dtype=np.float32))
#     tl, tr, br, bl = rough_points
#     centre = rough_points.mean(axis=0)

#     hp = _points_from_mask(horizontal_lines)
#     vp = _points_from_mask(vertical_lines)
#     if len(hp) < 100 or len(vp) < 100:
#         return None

#     # Outward direction for each edge = from frame centre toward that edge.
#     top_mid = 0.5 * (tl + tr)
#     bottom_mid = 0.5 * (bl + br)
#     left_mid = 0.5 * (tl + bl)
#     right_mid = 0.5 * (tr + br)

#     top_line = _fit_edge_line_from_band(hp, tl, tr, search_width, extend,
#                                         outward=top_mid - centre)
#     bottom_line = _fit_edge_line_from_band(hp, bl, br, search_width, extend,
#                                            outward=bottom_mid - centre)
#     right_line = _fit_edge_line_from_band(vp, tr, br, search_width, extend,
#                                           outward=right_mid - centre)
#     left_line = _fit_edge_line_from_band(vp, tl, bl, search_width, extend,
#                                          outward=left_mid - centre)

#     if any(l is None for l in [top_line, bottom_line, right_line, left_line]):
#         return None

#     rtl = _intersect_lines(top_line, left_line)
#     rtr = _intersect_lines(top_line, right_line)
#     rbr = _intersect_lines(bottom_line, right_line)
#     rbl = _intersect_lines(bottom_line, left_line)
#     if any(p is None for p in [rtl, rtr, rbr, rbl]):
#         return None

#     refined = order_points(np.array([rtl, rtr, rbr, rbl], dtype=np.float32))
#     if not _validate_refined_points(refined, image_shape):
#         return None
#     return refined


# def _validate_refined_points(refined_points, image_shape) -> bool:
#     """Plausibility check on a refined quad (no shift check vs rough)."""
#     h, w = image_shape[:2]
#     if refined_points is None or refined_points.shape != (4, 2):
#         return False
#     if not np.all(np.isfinite(refined_points)):
#         return False

#     margin = 0.04 * max(w, h)
#     if np.any(refined_points[:, 0] < -margin) or np.any(refined_points[:, 0] > w + margin):
#         return False
#     if np.any(refined_points[:, 1] < -margin) or np.any(refined_points[:, 1] > h + margin):
#         return False

#     area = abs(cv2.contourArea(refined_points.astype(np.float32)))
#     area_ratio = area / (h * w)
#     if area_ratio < 0.20 or area_ratio > 0.99:
#         return False

#     # Side-length sanity: opposite sides should be similar (a real frame).
#     tl, tr, br, bl = refined_points
#     top = np.linalg.norm(tr - tl)
#     bottom = np.linalg.norm(br - bl)
#     left = np.linalg.norm(bl - tl)
#     right = np.linalg.norm(br - tr)
#     if top < 1 or left < 1:
#         return False
#     if abs(top - bottom) / max(top, bottom) > 0.15:
#         return False
#     if abs(left - right) / max(left, right) > 0.15:
#         return False
#     return True


# # ---------------------------------------------------------------------------
# # Inner-border seeking: walk inward from a rough edge to the strongest line
# # ---------------------------------------------------------------------------

# def _seek_inner_borders(rough_points, horizontal_lines, vertical_lines,
#                         image_shape, max_inset_frac=0.12):
#     """
#     The printed sheet often has an OUTER border (e.g. red) plus the true
#     cadastral frame inset a little. Contour/Hough lock onto the outermost
#     rectangle. This nudges each edge inward to the strongest parallel ink line
#     within max_inset_frac of the page, then hands off to corner refinement.
#     """
#     h, w = image_shape[:2]
#     pts = order_points(np.array(rough_points, dtype=np.float32))
#     tl, tr, br, bl = pts

#     x_min, y_min = int(min(tl[0], bl[0])), int(min(tl[1], tr[1]))
#     x_max, y_max = int(max(tr[0], br[0])), int(max(bl[1], br[1]))
#     x_min = max(0, x_min); y_min = max(0, y_min)
#     x_max = min(w - 1, x_max); y_max = min(h - 1, y_max)

#     inset_x = int(max_inset_frac * w)
#     inset_y = int(max_inset_frac * h)

#     # A line is "strong" if it spans most of the opposite dimension.
#     # When an outer (red) border AND an inner frame both fall in the band,
#     # we want the INNERMOST strong line, not merely the strongest.
#     def find_strong_lines(profile, length, min_frac=0.45):
#         thr = min_frac * length
#         idx = np.where(profile >= thr)[0]
#         if len(idx) == 0:
#             return []
#         # group contiguous indices into single lines, keep group centers
#         groups, start = [], idx[0]
#         for k in range(1, len(idx)):
#             if idx[k] != idx[k - 1] + 1:
#                 groups.append((start + idx[k - 1]) // 2)
#                 start = idx[k]
#         groups.append((start + idx[-1]) // 2)
#         return groups

#     def innermost_row(mask, y0, y1, x0, x1, from_top):
#         band = mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
#         if band.size == 0:
#             return None
#         profile = (band > 127).sum(axis=1)
#         lines = find_strong_lines(profile, x1 - x0)
#         if not lines:
#             return None
#         # from_top: inner = largest offset; from bottom: inner = smallest offset
#         pick = max(lines) if from_top else min(lines)
#         return max(0, y0) + int(pick)

#     def innermost_col(mask, x0, x1, y0, y1, from_left):
#         band = mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
#         if band.size == 0:
#             return None
#         profile = (band > 127).sum(axis=0)
#         lines = find_strong_lines(profile, y1 - y0)
#         if not lines:
#             return None
#         pick = max(lines) if from_left else min(lines)
#         return max(0, x0) + int(pick)

#     new_top = innermost_row(horizontal_lines, y_min, y_min + inset_y, x_min, x_max, from_top=True)
#     new_bottom = innermost_row(horizontal_lines, y_max - inset_y, y_max, x_min, x_max, from_top=False)
#     new_left = innermost_col(vertical_lines, x_min, x_min + inset_x, y_min, y_max, from_left=True)
#     new_right = innermost_col(vertical_lines, x_max - inset_x, x_max, y_min, y_max, from_left=False)

#     top = new_top if new_top is not None else y_min
#     bottom = new_bottom if new_bottom is not None else y_max
#     left = new_left if new_left is not None else x_min
#     right = new_right if new_right is not None else x_max

#     if bottom - top < 0.35 * h or right - left < 0.35 * w:
#         return pts  # seeking failed, keep original rough box

#     return order_points(np.array([
#         [left, top], [right, top], [right, bottom], [left, bottom]
#     ], dtype=np.float32))


# # ---------------------------------------------------------------------------
# # Detection methods (rough boxes) -- unchanged logic, kept for fallback
# # ---------------------------------------------------------------------------

# def detect_frame_by_contours(binary: np.ndarray) -> FrameDetectionResult:
#     h, w = binary.shape[:2]
#     inverted = cv2.bitwise_not(binary)
#     kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
#     connected = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel, iterations=2)
#     contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     candidates = []
#     image_area = h * w
#     for contour in contours:
#         area = cv2.contourArea(contour)
#         if area < 0.02 * image_area:
#             continue
#         x, y, bw, bh = cv2.boundingRect(contour)
#         if bw < 0.4 * w or bh < 0.4 * h:
#             continue
#         candidates.append({"bbox": (x, y, bw, bh), "rect_area": bw * bh})

#     if not candidates:
#         return FrameDetectionResult(False, None, None, 0.0, "contours")

#     best = max(candidates, key=lambda c: c["rect_area"])
#     x, y, bw, bh = best["bbox"]
#     points = order_points(np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
#                                    dtype=np.float32))
#     confidence = min(1.0, best["rect_area"] / image_area)
#     return FrameDetectionResult(True, points.tolist(), (x, y, bw, bh),
#                                 float(confidence), "contours")


# def detect_frame_by_hough(binary: np.ndarray) -> FrameDetectionResult:
#     h, w = binary.shape[:2]
#     inverted = cv2.bitwise_not(binary)
#     edges = cv2.Canny(inverted, 50, 150, apertureSize=3)
#     lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 120,
#                             minLineLength=int(min(w, h) * 0.25), maxLineGap=20)
#     if lines is None:
#         return FrameDetectionResult(False, None, None, 0.0, "hough")

#     horizontal_y, vertical_x = [], []
#     for line in lines:
#         x1, y1, x2, y2 = line[0]
#         dx, dy = x2 - x1, y2 - y1
#         angle = abs(np.degrees(np.arctan2(dy, dx)))
#         if np.sqrt(dx * dx + dy * dy) < min(w, h) * 0.2:
#             continue
#         if angle < 10 or angle > 170:
#             horizontal_y.append((y1 + y2) / 2)
#         elif 80 < angle < 100:
#             vertical_x.append((x1 + x2) / 2)

#     if len(horizontal_y) < 2 or len(vertical_x) < 2:
#         return FrameDetectionResult(False, None, None, 0.0, "hough")

#     top, bottom = int(min(horizontal_y)), int(max(horizontal_y))
#     left, right = int(min(vertical_x)), int(max(vertical_x))
#     if right - left < 0.4 * w or bottom - top < 0.4 * h:
#         return FrameDetectionResult(False, None, None, 0.0, "hough")

#     points = order_points(np.array([[left, top], [right, top], [right, bottom], [left, bottom]],
#                                    dtype=np.float32))
#     bbox = (left, top, right - left, bottom - top)
#     confidence = min(1.0, ((right - left) * (bottom - top)) / (w * h))
#     return FrameDetectionResult(True, points.tolist(), bbox, float(confidence), "hough")


# # --- morphological (kept, lightly relaxed thresholds) ----------------------

# def _vertical_support(mask, x, y1, y2, tol=6):
#     h, w = mask.shape[:2]
#     y1, y2 = sorted((int(y1), int(y2)))
#     y1 = max(0, min(h - 1, y1)); y2 = max(0, min(h, y2))
#     x1 = max(0, int(x) - tol); x2 = min(w, int(x) + tol + 1)
#     crop = mask[y1:y2, x1:x2]
#     if crop.size == 0:
#         return 0.0
#     return float(np.mean(np.any(crop > 127, axis=1)))


# def _horizontal_support(mask, y, x1, x2, tol=6):
#     h, w = mask.shape[:2]
#     x1, x2 = sorted((int(x1), int(x2)))
#     x1 = max(0, min(w - 1, x1)); x2 = max(0, min(w, x2))
#     y1 = max(0, int(y) - tol); y2 = min(h, int(y) + tol + 1)
#     crop = mask[y1:y2, x1:x2]
#     if crop.size == 0:
#         return 0.0
#     return float(np.mean(np.any(crop > 127, axis=0)))


# def _interval_overlap_ratio(a1, a2, b1, b2):
#     a1, a2 = sorted((float(a1), float(a2)))
#     b1, b2 = sorted((float(b1), float(b2)))
#     overlap = max(0.0, min(a2, b2) - max(a1, b1))
#     return float(overlap / max(1.0, b2 - b1))


# def detect_frame_by_morphological_lines(binary, horizontal_lines=None,
#                                         vertical_lines=None) -> FrameDetectionResult:
#     h, w = binary.shape[:2]
#     image_area = h * w
#     if horizontal_lines is None or vertical_lines is None:
#         horizontal_lines, vertical_lines = _build_line_masks(binary)

#     num_labels, _, stats, _ = cv2.connectedComponentsWithStats(vertical_lines, connectivity=8)
#     vertical_candidates = []
#     for i in range(1, num_labels):
#         x, y, bw, bh, area = stats[i]
#         if bh > 0.35 * h and bw < 0.06 * w:
#             vertical_candidates.append({"x": x + bw / 2, "y1": y, "y2": y + bh, "height": bh})
#     if len(vertical_candidates) < 2:
#         return FrameDetectionResult(False, None, None, 0.0, "morphological_lines")
#     vertical_candidates = sorted(vertical_candidates, key=lambda v: v["height"], reverse=True)[:20]

#     num_labels, _, stats, _ = cv2.connectedComponentsWithStats(horizontal_lines, connectivity=8)
#     horizontal_candidates = []
#     for i in range(1, num_labels):
#         x, y, bw, bh, area = stats[i]
#         if bw > 0.35 * w and bh < 0.06 * h:
#             horizontal_candidates.append({"y": y + bh / 2, "x1": x, "x2": x + bw, "width": bw})
#     if len(horizontal_candidates) < 2:
#         return FrameDetectionResult(False, None, None, 0.0, "morphological_lines")
#     horizontal_candidates = sorted(horizontal_candidates, key=lambda l: l["width"], reverse=True)[:20]

#     best_candidate, best_score = None, -1.0
#     for i in range(len(vertical_candidates)):
#         for j in range(i + 1, len(vertical_candidates)):
#             v1, v2 = vertical_candidates[i], vertical_candidates[j]
#             left = int(min(v1["x"], v2["x"])); right = int(max(v1["x"], v2["x"]))
#             fw = right - left
#             if fw < 0.35 * w or fw > 0.98 * w:
#                 continue
#             for a in range(len(horizontal_candidates)):
#                 for b in range(a + 1, len(horizontal_candidates)):
#                     h1, h2 = horizontal_candidates[a], horizontal_candidates[b]
#                     top = int(min(h1["y"], h2["y"])); bottom = int(max(h1["y"], h2["y"]))
#                     fh = bottom - top
#                     if fh < 0.35 * h or fh > 0.98 * h:
#                         continue
#                     area_ratio = (fw * fh) / image_area
#                     if area_ratio < 0.20 or area_ratio > 0.95:
#                         continue
#                     span = np.mean([
#                         _interval_overlap_ratio(h1["x1"], h1["x2"], left, right),
#                         _interval_overlap_ratio(h2["x1"], h2["x2"], left, right),
#                         _interval_overlap_ratio(v1["y1"], v1["y2"], top, bottom),
#                         _interval_overlap_ratio(v2["y1"], v2["y2"], top, bottom),
#                     ])
#                     if span < 0.60:
#                         continue
#                     support = np.mean([
#                         _vertical_support(vertical_lines, left, top, bottom),
#                         _vertical_support(vertical_lines, right, top, bottom),
#                         _horizontal_support(horizontal_lines, top, left, right),
#                         _horizontal_support(horizontal_lines, bottom, left, right),
#                     ])
#                     if support < 0.40:
#                         continue
#                     area_score = min(1.0, area_ratio / 0.65)
#                     score = 0.55 * support + 0.30 * span + 0.15 * area_score
#                     if score > best_score:
#                         best_score = score
#                         best_candidate = {"left": left, "right": right,
#                                           "top": top, "bottom": bottom, "score": score}

#     if best_candidate is None:
#         return FrameDetectionResult(False, None, None, 0.0, "morphological_lines")

#     left, right = best_candidate["left"], best_candidate["right"]
#     top, bottom = best_candidate["top"], best_candidate["bottom"]
#     rough = order_points(np.array([[left, top], [right, top], [right, bottom], [left, bottom]],
#                                   dtype=np.float32))
#     bbox = (int(left), int(top), int(right - left), int(bottom - top))
#     confidence = float(max(0.0, min(1.0, best_candidate["score"])))
#     return FrameDetectionResult(True, rough.tolist(), bbox, confidence, "morphological_lines")


# # ---------------------------------------------------------------------------
# # Main entry point -- now ALWAYS seeks inner border + refines to a tilted quad
# # ---------------------------------------------------------------------------

# def _strong_lines_in_band(mask, axis, lo, hi, span_lo, span_hi, min_frac=0.50):
#     """
#     Find centers of strong straight lines within a band.
#     axis='h': scan rows in [lo,hi], measure horizontal coverage over [span_lo,span_hi].
#     axis='v': scan cols in [lo,hi], measure vertical coverage over [span_lo,span_hi].
#     Returns list of line positions (row or col), inner-to-outer order preserved by value.
#     Tolerant of tilt: also accepts lines that are strong over a shifted window.
#     """
#     h, w = mask.shape[:2]
#     lo = max(0, int(lo)); hi = min(h if axis == 'h' else w, int(hi))
#     span_lo = max(0, int(span_lo)); span_hi = min(w if axis == 'h' else h, int(span_hi))
#     if hi <= lo or span_hi <= span_lo:
#         return []
#     if axis == 'h':
#         band = mask[lo:hi, span_lo:span_hi]
#         profile = (band > 127).sum(axis=1)
#         length = span_hi - span_lo
#     else:
#         band = mask[span_lo:span_hi, lo:hi]
#         profile = (band > 127).sum(axis=0)
#         length = span_hi - span_lo
#     thr = min_frac * length
#     idx = np.where(profile >= thr)[0]
#     if len(idx) == 0:
#         # relax for tilted lines: lines fragmented, lower threshold
#         thr = 0.30 * length
#         idx = np.where(profile >= thr)[0]
#         if len(idx) == 0:
#             return []
#     groups, start = [], idx[0]
#     centers = []
#     for k in range(1, len(idx)):
#         if idx[k] != idx[k - 1] + 1:
#             centers.append(lo + (start + idx[k - 1]) // 2)
#             start = idx[k]
#     centers.append(lo + (start + idx[-1]) // 2)
#     return centers


# def _find_inner_frame_box(rough_points, h_lines, v_lines, image_shape,
#                           search_frac=0.18):
#     """
#     Inset-independent inner-border finder. From the rough outer box, look inward
#     on each side for ALL strong parallel lines, then choose the innermost line on
#     each side that still forms a large frame. Handles red-outer / black-inner
#     nesting at any inset. The search band widens if a side yields only one line
#     (so a deeply-inset inner frame is still reached).
#     """
#     h, w = image_shape[:2]
#     pts = order_points(np.array(rough_points, dtype=np.float32))
#     tl, tr, br, bl = pts
#     x0 = int(min(tl[0], bl[0])); x1 = int(max(tr[0], br[0]))
#     y0 = int(min(tl[1], tr[1])); y1 = int(max(bl[1], br[1]))

#     sx0, sx1 = x0 + int(0.20 * (x1 - x0)), x1 - int(0.20 * (x1 - x0))
#     sy0, sy1 = y0 + int(0.20 * (y1 - y0)), y1 - int(0.20 * (y1 - y0))

#     def innermost(side):
#         for frac in (search_frac, 0.28, 0.40):
#             dx = int(frac * w); dy = int(frac * h)
#             if side == 'top':
#                 lines = _strong_lines_in_band(h_lines, 'h', y0, y0 + dy, sx0, sx1)
#                 if lines:
#                     return max(lines)
#             elif side == 'bottom':
#                 lines = _strong_lines_in_band(h_lines, 'h', y1 - dy, y1, sx0, sx1)
#                 if lines:
#                     return min(lines)
#             elif side == 'left':
#                 lines = _strong_lines_in_band(v_lines, 'v', x0, x0 + dx, sy0, sy1)
#                 if lines:
#                     return max(lines)
#             else:
#                 lines = _strong_lines_in_band(v_lines, 'v', x1 - dx, x1, sy0, sy1)
#                 if lines:
#                     return min(lines)
#         return None

#     top = innermost('top')
#     bottom = innermost('bottom')
#     left = innermost('left')
#     right = innermost('right')

#     if None in (top, bottom, left, right):
#         return None
#     if (bottom - top) < 0.30 * h or (right - left) < 0.30 * w:
#         return None

#     return order_points(np.array([
#         [left, top], [right, top], [right, bottom], [left, bottom]
#     ], dtype=np.float32))


# def _largest_rect_min_area(binary, image_shape):
#     """
#     Tilt-robust rough detector. Find the largest near-rectangular closed contour
#     of connected ink and fit a rotated rectangle (cv2.minAreaRect). Works for
#     tilted frames where axis-aligned bounding boxes fail. Returns ordered box or
#     None.
#     """
#     h, w = image_shape[:2]
#     inverted = cv2.bitwise_not(binary)
#     kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
#     connected = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel, iterations=2)
#     contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     image_area = h * w
#     best, best_area = None, 0.0
#     for c in contours:
#         area = cv2.contourArea(c)
#         if area < 0.15 * image_area:
#             continue
#         rect = cv2.minAreaRect(c)
#         (rw, rh) = rect[1]
#         if rw < 0.40 * w and rh < 0.40 * h:
#             continue
#         rect_area = rw * rh
#         if rect_area > best_area:
#             best_area = rect_area
#             best = rect
#     if best is None:
#         return None
#     box = order_points(cv2.boxPoints(best))
#     return box


# def _refine_via_min_area_rect(binary, rough_points, image_shape,
#                               border_band_frac=0.05):
#     """
#     Tilt-robust refinement. Build a mask of long strokes lying in a band around
#     the rough frame perimeter, then fit a rotated rectangle with cv2.minAreaRect.
#     Naturally yields a tilted quad and ignores interior clutter.
#     """
#     h, w = image_shape[:2]
#     inverted = cv2.bitwise_not(binary)
#     pts = order_points(np.array(rough_points, dtype=np.float32))
#     c = pts.mean(axis=0)

#     band = max(8, int(border_band_frac * min(w, h)))
#     outer = (pts + np.sign(pts - c) * band).astype(np.int32)
#     inner = (pts - np.sign(pts - c) * band).astype(np.int32)

#     mask = np.zeros((h, w), np.uint8)
#     cv2.fillPoly(mask, [outer], 255)
#     cv2.fillPoly(mask, [inner], 0)
#     band_ink = cv2.bitwise_and(inverted, inverted, mask=mask)

#     hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 12), 1))
#     vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 12)))
#     lines = cv2.bitwise_or(
#         cv2.morphologyEx(band_ink, cv2.MORPH_OPEN, hk),
#         cv2.morphologyEx(band_ink, cv2.MORPH_OPEN, vk),
#     )

#     ys, xs = np.where(lines > 127)
#     if len(xs) < 200:
#         return None
#     rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
#     box = order_points(cv2.boxPoints(rect))
#     if not _validate_refined_points(box, image_shape):
#         return None
#     return box


# def _perimeter_support(binary, points, band_frac=0.012):
#     """
#     Fraction of the quad's perimeter that has ink underneath it. Works for any
#     orientation, so it can score axis-aligned and rotated candidates fairly.
#     """
#     h, w = binary.shape[:2]
#     inverted = cv2.bitwise_not(binary)
#     pts = order_points(np.array(points, dtype=np.float32))
#     band = max(2, int(band_frac * min(w, h)))

#     total, hit = 0, 0
#     for i in range(4):
#         p1 = pts[i]
#         p2 = pts[(i + 1) % 4]
#         n = int(max(1, np.linalg.norm(p2 - p1) // 4))
#         for t in np.linspace(0, 1, n):
#             x, y = p1 + t * (p2 - p1)
#             xi, yi = int(round(x)), int(round(y))
#             x0, x1 = max(0, xi - band), min(w, xi + band + 1)
#             y0, y1 = max(0, yi - band), min(h, yi + band + 1)
#             patch = inverted[y0:y1, x0:x1]
#             total += 1
#             if patch.size and patch.max() > 127:
#                 hit += 1
#     return hit / max(1, total)


# def detect_frame(binary: np.ndarray) -> FrameDetectionResult:
#     """
#     Tilt-robust cadastral frame detection.

#     Strategy:
#       - Gather several rough candidates (axis-aligned morphological/contour/hough
#         boxes AND a rotated minAreaRect box that survives tilt).
#       - Refine each two ways: robust per-edge line fitting (sub-pixel, axis-ish)
#         and rotated-rectangle band fitting (handles real tilt).
#       - Also try the inset-independent inner-border box to escape an outer
#         printed/red border.
#       - Score every candidate by how much of its perimeter actually sits on ink,
#         and pick the best; ties broken toward the innermost (smallest area) frame.
#     """
#     h_lines, v_lines = _build_line_masks(binary)
#     shape = binary.shape

#     # ---- rough candidates -------------------------------------------------
#     roughs = []
#     r = detect_frame_by_morphological_lines(binary, h_lines, v_lines)
#     base_method = "morphological_lines"
#     if r.found:
#         roughs.append(np.array(r.points, dtype=np.float32))
#     rc = detect_frame_by_contours(binary)
#     if rc.found:
#         roughs.append(np.array(rc.points, dtype=np.float32))
#         if not r.found:
#             base_method = "contours"
#     mar = _largest_rect_min_area(binary, shape)
#     if mar is not None:
#         roughs.append(mar)
#         if not r.found and not rc.found:
#             base_method = "min_area_rect"
#     rh = detect_frame_by_hough(binary)
#     if rh.found:
#         roughs.append(np.array(rh.points, dtype=np.float32))
#         if not roughs[:-1]:
#             base_method = "hough"

#     if not roughs:
#         return FrameDetectionResult(False, None, None, 0.0, "none")

#     # ---- build refined candidate set --------------------------------------
#     # Each candidate is (points, kind). kind 'edge' = outward-biased per-edge fit
#     # (most accurate for these slightly-tilted plans); 'mar' = rotated-rect band
#     # fit (tilt fallback); 'rough'/'inner' = coarse boxes.
#     candidates = []
#     for rough in roughs:
#         candidates.append((order_points(rough), "rough"))

#         inner = _find_inner_frame_box(rough, h_lines, v_lines, shape)
#         if inner is not None:
#             candidates.append((inner, "inner"))
#             seed_for_edge = inner
#         else:
#             seed_for_edge = rough

#         edge_ref = _refine_quad_from_rough(seed_for_edge, h_lines, v_lines, shape,
#                                            search_width=28, extend=45)
#         if edge_ref is not None:
#             candidates.append((edge_ref, "edge"))

#         mar_ref = _refine_via_min_area_rect(binary, rough, shape)
#         if mar_ref is not None:
#             candidates.append((mar_ref, "mar"))
#             mar_ref2 = _refine_via_min_area_rect(binary, mar_ref, shape,
#                                                  border_band_frac=0.03)
#             if mar_ref2 is not None:
#                 candidates.append((mar_ref2, "mar"))

#     # dedupe near-identical candidates (keep the first/strongest kind)
#     uniq = []
#     for c, kind in candidates:
#         c = order_points(c)
#         if not any(np.allclose(c, u, atol=2.0) for u, _ in uniq):
#             uniq.append((c, kind))

#     # ---- score by perimeter ink support -----------------------------------
#     scored = []
#     for c, kind in uniq:
#         sup = _perimeter_support(binary, c)
#         area = abs(cv2.contourArea(c.astype(np.float32)))
#         scored.append((sup, area, c, kind))

#     best_support = max(s for s, _, _, _ in scored)
#     # Among candidates whose perimeter ink support is essentially as good as the
#     # best, choose the most reliable: prefer the outward-biased per-edge fit, then
#     # break ties toward the OUTER (larger) frame -- the true border is the
#     # outermost long stroke, so interior-contaminated fits (smaller) lose.
#     good = [t for t in scored if t[0] >= best_support - 0.04]
#     kind_rank = {"edge": 0, "mar": 1, "inner": 2, "rough": 3}
#     good.sort(key=lambda t: (kind_rank.get(t[3], 9), -t[1]))
#     support, _, chosen, chosen_kind = good[0]

#     points = order_points(chosen)
#     method = base_method + "_refined"
#     confidence = float(min(1.0, max(0.5, support)))

#     x_min = int(np.floor(points[:, 0].min())); y_min = int(np.floor(points[:, 1].min()))
#     x_max = int(np.ceil(points[:, 0].max()));  y_max = int(np.ceil(points[:, 1].max()))
#     bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

#     return FrameDetectionResult(True, points.tolist(), bbox, confidence, method)

from dataclasses import dataclass
import cv2
import numpy as np
import os


@dataclass
class FrameDetectionResult:
    found: bool
    points: list | None
    bounding_box: tuple | None
    confidence: float
    method: str


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def order_points(points: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    points = np.array(points, dtype=np.float32)
    s = points.sum(axis=1)
    diff = np.diff(points, axis=1).reshape(-1)
    top_left = points[np.argmin(s)]
    bottom_right = points[np.argmax(s)]
    top_right = points[np.argmin(diff)]
    bottom_left = points[np.argmax(diff)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def _fit_line_cv(points: np.ndarray):
    if points is None or len(points) < 30:
        return None
    points = points.astype(np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    norm = float(np.sqrt(vx * vx + vy * vy))
    if norm == 0:
        return None
    return (float(vx / norm), float(vy / norm), float(x0), float(y0))


def _line_distance(points: np.ndarray, line) -> np.ndarray:
    vx, vy, x0, y0 = line
    x = points[:, 0]
    y = points[:, 1]
    return np.abs((x - x0) * vy - (y - y0) * vx)


def _points_from_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return np.column_stack([xs, ys]).astype(np.float32)


def _intersect_lines(line_a, line_b):
    vx1, vy1, x1, y1 = line_a
    vx2, vy2, x2, y2 = line_b
    A = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float32)
    b = np.array([x2 - x1, y2 - y1], dtype=np.float32)
    det = float(np.linalg.det(A))
    if abs(det) < 1e-6:
        return None
    t, _ = np.linalg.solve(A, b)
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


# ---------------------------------------------------------------------------
# Mask building (shared) -- separate horizontal / vertical ink
# ---------------------------------------------------------------------------

# def _build_line_masks(binary: np.ndarray):
#     """Return (horizontal_lines, vertical_lines) masks of long strokes only."""
#     h, w = binary.shape[:2]
#     inverted = cv2.bitwise_not(binary)

#     horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 8), 1))
#     vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 8)))

#     horizontal_lines = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
#     vertical_lines = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
#     return horizontal_lines, vertical_lines

def _build_line_masks(binary: np.ndarray):
    h, w = binary.shape[:2]
    inverted = cv2.bitwise_not(binary)
    # smaller kernels: less aggressive
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(80, w // 40), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(80, h // 40)))
    # close first to reconnect broken frame lines
    close_h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    close_v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    h_src = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, close_h_kernel, iterations=1)
    v_src = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, close_v_kernel, iterations=1)
    horizontal_lines = cv2.morphologyEx(h_src, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
    vertical_lines = cv2.morphologyEx(v_src, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
    return horizontal_lines, vertical_lines


# ---------------------------------------------------------------------------
# Universal corner refinement
# ---------------------------------------------------------------------------

def _fit_edge_line_from_band(line_points, p1, p2,
                             search_width=22, extend=40, inlier_width=3,
                             outward=None):
    """
    Fit one real frame border near an approximate border segment p1->p2.

    When several parallel strokes fall inside the search band (the true border
    plus nearby interior ticks/axis labels, or stray marks out in the margin),
    the true border is selected by INK CONTINUITY: the real frame edge is the one
    long, near-unbroken stroke spanning most of the side, whereas ticks and stray
    marks only cover a small fraction of the length. `outward` is used only as a
    tie-breaker between strokes of essentially equal continuity.
    """
    if line_points is None or len(line_points) < 50:
        return None

    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    direction = p2 - p1
    length = float(np.linalg.norm(direction))
    if length < 50:
        return None

    direction = direction / length
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)

    # Orient `normal` so +signed means "outward" (only matters for tie-breaks).
    if outward is not None:
        outward = np.array(outward, dtype=np.float32)
        if float(normal @ outward) < 0:
            normal = -normal

    rel = line_points - p1
    along = rel @ direction
    signed = rel @ normal
    dist = np.abs(signed)

    mask = (along >= -extend) & (along <= length + extend) & (dist <= search_width)
    band_points = line_points[mask]
    band_signed = signed[mask]
    band_along = along[mask]
    if len(band_points) < 50:
        return None

    # --- choose the most CONTINUOUS stroke in the band ---------------------
    # A tilted border drifts across offset bins, so we don't bin raw offsets.
    # Instead: repeatedly fit a robust line to the remaining band points, measure
    # how continuously its inliers span the edge, peel those inliers off, and
    # repeat. The candidate with the highest span-continuity is the real border.
    n_cells = max(20, int(length / 15))

    def continuity_of(pts_subset):
        if len(pts_subset) < 30:
            return 0.0, None
        ln = _fit_line_cv(pts_subset)
        if ln is None:
            return 0.0, None
        fdir = np.array([ln[0], ln[1]], dtype=np.float32)
        if abs(float(fdir @ direction)) < 0.90:
            return 0.0, ln
        d = _line_distance(pts_subset, ln)
        inl = pts_subset[d <= inlier_width]
        if len(inl) < 30:
            return 0.0, ln
        a = (inl - p1) @ direction
        cell = np.clip((a / max(length, 1.0) * n_cells).astype(int), 0, n_cells - 1)
        cont = len(np.unique(cell)) / float(n_cells)
        return cont, ln

    remaining = band_points.copy()
    rem_signed = band_signed.copy()
    best_line, best_cont, best_pos = None, -1.0, 1e18
    for _ in range(4):
        if len(remaining) < 30:
            break
        cont, ln = continuity_of(remaining)
        if ln is None:
            break
        d = _line_distance(remaining, ln)
        inl_mask = d <= inlier_width
        if inl_mask.sum() < 30:
            break
        out_pos = float(np.median(rem_signed[inl_mask]))
        if (cont > best_cont + 0.08) or \
        (abs(cont - best_cont) <= 0.08 and out_pos < best_pos):
            best_line, best_cont, best_pos = ln, cont, out_pos
        remaining = remaining[~inl_mask]
        rem_signed = rem_signed[~inl_mask]

    if best_line is not None and best_cont >= 0.25:
        # refit tightly on the chosen stroke's inliers for sub-pixel accuracy
        d = _line_distance(band_points, best_line)
        keep = band_points[d <= inlier_width]
        if len(keep) >= 50:
            band_points = keep

    line = _fit_line_cv(band_points)
    if line is None:
        return None

    fitted_direction = np.array([line[0], line[1]], dtype=np.float32)
    if abs(float(fitted_direction @ direction)) < 0.90:
        return None

    distances = _line_distance(band_points, line)
    inliers = band_points[distances <= inlier_width]
    if len(inliers) >= 50:
        line = _fit_line_cv(inliers)
    return line


def _refine_quad_from_rough(rough_points, horizontal_lines, vertical_lines,
                            image_shape, search_width=22, extend=40):
    """
    Refine ANY rough rectangle (from any method) into a real, possibly-tilted
    quadrilateral, using long horizontal/vertical ink near each rough edge.
    Returns refined ordered points, or None.
    """
    rough_points = order_points(np.array(rough_points, dtype=np.float32))
    tl, tr, br, bl = rough_points
    centre = rough_points.mean(axis=0)

    hp = _points_from_mask(horizontal_lines)
    vp = _points_from_mask(vertical_lines)
    if len(hp) < 100 or len(vp) < 100:
        return None

    # Outward direction for each edge = from frame centre toward that edge.
    top_mid = 0.5 * (tl + tr)
    bottom_mid = 0.5 * (bl + br)
    left_mid = 0.5 * (tl + bl)
    right_mid = 0.5 * (tr + br)

    top_line = _fit_edge_line_from_band(hp, tl, tr, search_width, extend,
                                        outward=top_mid - centre)
    bottom_line = _fit_edge_line_from_band(hp, bl, br, search_width, extend,
                                           outward=bottom_mid - centre)
    right_line = _fit_edge_line_from_band(vp, tr, br, search_width, extend,
                                          outward=right_mid - centre)
    left_line = _fit_edge_line_from_band(vp, tl, bl, search_width, extend,
                                         outward=left_mid - centre)

    if any(l is None for l in [top_line, bottom_line, right_line, left_line]):
        return None

    rtl = _intersect_lines(top_line, left_line)
    rtr = _intersect_lines(top_line, right_line)
    rbr = _intersect_lines(bottom_line, right_line)
    rbl = _intersect_lines(bottom_line, left_line)
    if any(p is None for p in [rtl, rtr, rbr, rbl]):
        return None

    refined = order_points(np.array([rtl, rtr, rbr, rbl], dtype=np.float32))
    if not _validate_refined_points(refined, image_shape):
        return None
    return refined


def _validate_refined_points(refined_points, image_shape) -> bool:
    """Plausibility check on a refined quad (no shift check vs rough)."""
    h, w = image_shape[:2]
    if refined_points is None or refined_points.shape != (4, 2):
        return False
    if not np.all(np.isfinite(refined_points)):
        return False

    margin = 0.04 * max(w, h)
    if np.any(refined_points[:, 0] < -margin) or np.any(refined_points[:, 0] > w + margin):
        return False
    if np.any(refined_points[:, 1] < -margin) or np.any(refined_points[:, 1] > h + margin):
        return False

    area = abs(cv2.contourArea(refined_points.astype(np.float32)))
    area_ratio = area / (h * w)
    if area_ratio < 0.20 or area_ratio > 0.99:
        return False

    # Side-length sanity: opposite sides should be similar (a real frame).
    tl, tr, br, bl = refined_points
    top = np.linalg.norm(tr - tl)
    bottom = np.linalg.norm(br - bl)
    left = np.linalg.norm(bl - tl)
    right = np.linalg.norm(br - tr)
    if top < 1 or left < 1:
        return False
    if abs(top - bottom) / max(top, bottom) > 0.15:
        return False
    if abs(left - right) / max(left, right) > 0.15:
        return False
    return True

# ---------------------------------------------------------------------------
# Detection methods (rough boxes) -- unchanged logic, kept for fallback
# ---------------------------------------------------------------------------

def detect_frame_by_contours(binary: np.ndarray) -> FrameDetectionResult:
    h, w = binary.shape[:2]
    inverted = cv2.bitwise_not(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    connected = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    image_area = h * w
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.02 * image_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 0.4 * w or bh < 0.4 * h:
            continue
        candidates.append({"bbox": (x, y, bw, bh), "rect_area": bw * bh})

    if not candidates:
        return FrameDetectionResult(False, None, None, 0.0, "contours")

    best = max(candidates, key=lambda c: c["rect_area"])
    x, y, bw, bh = best["bbox"]
    points = order_points(np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
                                   dtype=np.float32))
    confidence = min(1.0, best["rect_area"] / image_area)
    return FrameDetectionResult(True, points.tolist(), (x, y, bw, bh),
                                float(confidence), "contours")


def detect_frame_by_hough(binary: np.ndarray) -> FrameDetectionResult:
    h, w = binary.shape[:2]
    inverted = cv2.bitwise_not(binary)
    edges = cv2.Canny(inverted, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 120,
                            minLineLength=int(min(w, h) * 0.25), maxLineGap=20)
    if lines is None:
        return FrameDetectionResult(False, None, None, 0.0, "hough")

    horizontal_y, vertical_x = [], []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx, dy = x2 - x1, y2 - y1
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        if np.sqrt(dx * dx + dy * dy) < min(w, h) * 0.2:
            continue
        if angle < 10 or angle > 170:
            horizontal_y.append((y1 + y2) / 2)
        elif 80 < angle < 100:
            vertical_x.append((x1 + x2) / 2)

    if len(horizontal_y) < 2 or len(vertical_x) < 2:
        return FrameDetectionResult(False, None, None, 0.0, "hough")

    top, bottom = int(min(horizontal_y)), int(max(horizontal_y))
    left, right = int(min(vertical_x)), int(max(vertical_x))
    if right - left < 0.4 * w or bottom - top < 0.4 * h:
        return FrameDetectionResult(False, None, None, 0.0, "hough")

    points = order_points(np.array([[left, top], [right, top], [right, bottom], [left, bottom]],
                                   dtype=np.float32))
    bbox = (left, top, right - left, bottom - top)
    confidence = min(1.0, ((right - left) * (bottom - top)) / (w * h))
    return FrameDetectionResult(True, points.tolist(), bbox, float(confidence), "hough")


# --- morphological (kept, lightly relaxed thresholds) ----------------------

def _vertical_support(mask, x, y1, y2, tol=6):
    h, w = mask.shape[:2]
    y1, y2 = sorted((int(y1), int(y2)))
    y1 = max(0, min(h - 1, y1)); y2 = max(0, min(h, y2))
    x1 = max(0, int(x) - tol); x2 = min(w, int(x) + tol + 1)
    crop = mask[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    return float(np.mean(np.any(crop > 127, axis=1)))


def _horizontal_support(mask, y, x1, x2, tol=6):
    h, w = mask.shape[:2]
    x1, x2 = sorted((int(x1), int(x2)))
    x1 = max(0, min(w - 1, x1)); x2 = max(0, min(w, x2))
    y1 = max(0, int(y) - tol); y2 = min(h, int(y) + tol + 1)
    crop = mask[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    return float(np.mean(np.any(crop > 127, axis=0)))


def _interval_overlap_ratio(a1, a2, b1, b2):
    a1, a2 = sorted((float(a1), float(a2)))
    b1, b2 = sorted((float(b1), float(b2)))
    overlap = max(0.0, min(a2, b2) - max(a1, b1))
    return float(overlap / max(1.0, b2 - b1))


def detect_frame_by_morphological_lines(binary, horizontal_lines=None,
                                        vertical_lines=None) -> FrameDetectionResult:
    h, w = binary.shape[:2]
    image_area = h * w
    if horizontal_lines is None or vertical_lines is None:
        horizontal_lines, vertical_lines = _build_line_masks(binary)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(vertical_lines, connectivity=8)
    vertical_candidates = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if bh > 0.35 * h and bw < 0.06 * w:
            vertical_candidates.append({"x": x + bw / 2, "y1": y, "y2": y + bh, "height": bh})
    if len(vertical_candidates) < 2:
        return FrameDetectionResult(False, None, None, 0.0, "morphological_lines")
    vertical_candidates = sorted(vertical_candidates, key=lambda v: v["height"], reverse=True)[:20]

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(horizontal_lines, connectivity=8)
    horizontal_candidates = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if bw > 0.35 * w and bh < 0.06 * h:
            horizontal_candidates.append({"y": y + bh / 2, "x1": x, "x2": x + bw, "width": bw})
    if len(horizontal_candidates) < 2:
        return FrameDetectionResult(False, None, None, 0.0, "morphological_lines")
    horizontal_candidates = sorted(horizontal_candidates, key=lambda l: l["width"], reverse=True)[:20]

    best_candidate, best_score = None, -1.0
    for i in range(len(vertical_candidates)):
        for j in range(i + 1, len(vertical_candidates)):
            v1, v2 = vertical_candidates[i], vertical_candidates[j]
            left = int(min(v1["x"], v2["x"])); right = int(max(v1["x"], v2["x"]))
            fw = right - left
            if fw < 0.35 * w or fw > 0.98 * w:
                continue
            for a in range(len(horizontal_candidates)):
                for b in range(a + 1, len(horizontal_candidates)):
                    h1, h2 = horizontal_candidates[a], horizontal_candidates[b]
                    top = int(min(h1["y"], h2["y"])); bottom = int(max(h1["y"], h2["y"]))
                    fh = bottom - top
                    if fh < 0.35 * h or fh > 0.98 * h:
                        continue
                    area_ratio = (fw * fh) / image_area
                    if area_ratio < 0.20 or area_ratio > 0.95:
                        continue
                    span = np.mean([
                        _interval_overlap_ratio(h1["x1"], h1["x2"], left, right),
                        _interval_overlap_ratio(h2["x1"], h2["x2"], left, right),
                        _interval_overlap_ratio(v1["y1"], v1["y2"], top, bottom),
                        _interval_overlap_ratio(v2["y1"], v2["y2"], top, bottom),
                    ])
                    if span < 0.60:
                        continue
                    support = np.mean([
                        _vertical_support(vertical_lines, left, top, bottom),
                        _vertical_support(vertical_lines, right, top, bottom),
                        _horizontal_support(horizontal_lines, top, left, right),
                        _horizontal_support(horizontal_lines, bottom, left, right),
                    ])
                    if support < 0.40:
                        continue
                    area_score = min(1.0, area_ratio / 0.65)
                    score = 0.55 * support + 0.30 * span + 0.15 * area_score
                    if score > best_score:
                        best_score = score
                        best_candidate = {"left": left, "right": right,
                                          "top": top, "bottom": bottom, "score": score}

    if best_candidate is None:
        return FrameDetectionResult(False, None, None, 0.0, "morphological_lines")

    left, right = best_candidate["left"], best_candidate["right"]
    top, bottom = best_candidate["top"], best_candidate["bottom"]
    rough = order_points(np.array([[left, top], [right, top], [right, bottom], [left, bottom]],
                                  dtype=np.float32))
    bbox = (int(left), int(top), int(right - left), int(bottom - top))
    confidence = float(max(0.0, min(1.0, best_candidate["score"])))
    return FrameDetectionResult(True, rough.tolist(), bbox, confidence, "morphological_lines")


# ---------------------------------------------------------------------------
# Main entry point -- now ALWAYS seeks inner border + refines to a tilted quad
# ---------------------------------------------------------------------------

def _strong_lines_in_band(mask, axis, lo, hi, span_lo, span_hi, min_frac=0.50):
    """
    Find centers of strong straight lines within a band.
    axis='h': scan rows in [lo,hi], measure horizontal coverage over [span_lo,span_hi].
    axis='v': scan cols in [lo,hi], measure vertical coverage over [span_lo,span_hi].
    Returns list of line positions (row or col), inner-to-outer order preserved by value.
    Tolerant of tilt: also accepts lines that are strong over a shifted window.
    """
    h, w = mask.shape[:2]
    lo = max(0, int(lo)); hi = min(h if axis == 'h' else w, int(hi))
    span_lo = max(0, int(span_lo)); span_hi = min(w if axis == 'h' else h, int(span_hi))
    if hi <= lo or span_hi <= span_lo:
        return []
    if axis == 'h':
        band = mask[lo:hi, span_lo:span_hi]
        profile = (band > 127).sum(axis=1)
        length = span_hi - span_lo
    else:
        band = mask[span_lo:span_hi, lo:hi]
        profile = (band > 127).sum(axis=0)
        length = span_hi - span_lo
    thr = min_frac * length
    idx = np.where(profile >= thr)[0]
    if len(idx) == 0:
        # relax for tilted lines: lines fragmented, lower threshold
        thr = 0.30 * length
        idx = np.where(profile >= thr)[0]
        if len(idx) == 0:
            return []
    groups, start = [], idx[0]
    centers = []
    for k in range(1, len(idx)):
        if idx[k] != idx[k - 1] + 1:
            centers.append(lo + (start + idx[k - 1]) // 2)
            start = idx[k]
    centers.append(lo + (start + idx[-1]) // 2)
    return centers


def _find_inner_frame_box(rough_points, h_lines, v_lines, image_shape,
                          search_frac=0.18):
    """
    Inset-independent inner-border finder. From the rough outer box, look inward
    on each side for ALL strong parallel lines, then choose the innermost line on
    each side that still forms a large frame. Handles red-outer / black-inner
    nesting at any inset. The search band widens if a side yields only one line
    (so a deeply-inset inner frame is still reached).
    """
    h, w = image_shape[:2]
    pts = order_points(np.array(rough_points, dtype=np.float32))
    tl, tr, br, bl = pts
    x0 = int(min(tl[0], bl[0])); x1 = int(max(tr[0], br[0]))
    y0 = int(min(tl[1], tr[1])); y1 = int(max(bl[1], br[1]))

    sx0, sx1 = x0 + int(0.20 * (x1 - x0)), x1 - int(0.20 * (x1 - x0))
    sy0, sy1 = y0 + int(0.20 * (y1 - y0)), y1 - int(0.20 * (y1 - y0))

    def innermost(side):
        for frac in (search_frac, 0.28, 0.40):
            dx = int(frac * w); dy = int(frac * h)
            if side == 'top':
                lines = _strong_lines_in_band(h_lines, 'h', y0, y0 + dy, sx0, sx1)
                if lines:
                    return max(lines)
            elif side == 'bottom':
                lines = _strong_lines_in_band(h_lines, 'h', y1 - dy, y1, sx0, sx1)
                if lines:
                    return min(lines)
            elif side == 'left':
                lines = _strong_lines_in_band(v_lines, 'v', x0, x0 + dx, sy0, sy1)
                if lines:
                    return max(lines)
            else:
                lines = _strong_lines_in_band(v_lines, 'v', x1 - dx, x1, sy0, sy1)
                if lines:
                    return min(lines)
        return None

    top = innermost('top')
    bottom = innermost('bottom')
    left = innermost('left')
    right = innermost('right')

    if None in (top, bottom, left, right):
        return None
    if (bottom - top) < 0.30 * h or (right - left) < 0.30 * w:
        return None

    return order_points(np.array([
        [left, top], [right, top], [right, bottom], [left, bottom]
    ], dtype=np.float32))


def _largest_rect_min_area(binary, image_shape):
    """
    Tilt-robust rough detector. Find the largest near-rectangular closed contour
    of connected ink and fit a rotated rectangle (cv2.minAreaRect). Works for
    tilted frames where axis-aligned bounding boxes fail. Returns ordered box or
    None.
    """
    h, w = image_shape[:2]
    inverted = cv2.bitwise_not(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    connected = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = h * w
    best, best_area = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.15 * image_area:
            continue
        rect = cv2.minAreaRect(c)
        (rw, rh) = rect[1]
        if rw < 0.40 * w and rh < 0.40 * h:
            continue
        rect_area = rw * rh
        if rect_area > best_area:
            best_area = rect_area
            best = rect
    if best is None:
        return None
    box = order_points(cv2.boxPoints(best))
    return box


def _refine_via_min_area_rect(binary, rough_points, image_shape,
                              border_band_frac=0.05):
    """
    Tilt-robust refinement. Build a mask of long strokes lying in a band around
    the rough frame perimeter, then fit a rotated rectangle with cv2.minAreaRect.
    Naturally yields a tilted quad and ignores interior clutter.
    """
    h, w = image_shape[:2]
    inverted = cv2.bitwise_not(binary)
    pts = order_points(np.array(rough_points, dtype=np.float32))
    c = pts.mean(axis=0)

    band = max(8, int(border_band_frac * min(w, h)))
    outer = (pts + np.sign(pts - c) * band).astype(np.int32)
    inner = (pts - np.sign(pts - c) * band).astype(np.int32)

    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [outer], 255)
    cv2.fillPoly(mask, [inner], 0)
    band_ink = cv2.bitwise_and(inverted, inverted, mask=mask)

    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 12), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 12)))
    lines = cv2.bitwise_or(
        cv2.morphologyEx(band_ink, cv2.MORPH_OPEN, hk),
        cv2.morphologyEx(band_ink, cv2.MORPH_OPEN, vk),
    )

    ys, xs = np.where(lines > 127)
    if len(xs) < 200:
        return None
    rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    box = order_points(cv2.boxPoints(rect))
    if not _validate_refined_points(box, image_shape):
        return None
    return box

def _edge_support(binary, p1, p2, band_frac=0.006):
    """
    Fraction of a single segment p1->p2 that has ink under it. Lets us score
    each of the 4 sides independently, so we can assemble a frame from the
    best-supported top/bottom/left/right rather than trusting one quad whose
    edges may be a mix of inner-frame and outer-border lines.
    """
    h, w = binary.shape[:2]
    inverted = cv2.bitwise_not(binary)
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    band = max(2, int(band_frac * min(w, h)))
    n = int(max(1, np.linalg.norm(p2 - p1) // 4))
    total, hit = 0, 0
    for t in np.linspace(0, 1, n):
        x, y = p1 + t * (p2 - p1)
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - band), min(w, xi + band + 1)
        y0, y1 = max(0, yi - band), min(h, yi + band + 1)
        patch = inverted[y0:y1, x0:x1]
        total += 1
        if patch.size and patch.max() > 127:
            hit += 1
    return hit / max(1, total)

def _perimeter_support(binary, points, band_frac=0.012):
    """
    Fraction of the quad's perimeter that has ink underneath it. Works for any
    orientation, so it can score axis-aligned and rotated candidates fairly.
    """
    h, w = binary.shape[:2]
    inverted = cv2.bitwise_not(binary)
    pts = order_points(np.array(points, dtype=np.float32))
    band = max(2, int(band_frac * min(w, h)))

    total, hit = 0, 0
    for i in range(4):
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        n = int(max(1, np.linalg.norm(p2 - p1) // 4))
        for t in np.linspace(0, 1, n):
            x, y = p1 + t * (p2 - p1)
            xi, yi = int(round(x)), int(round(y))
            x0, x1 = max(0, xi - band), min(w, xi + band + 1)
            y0, y1 = max(0, yi - band), min(h, yi + band + 1)
            patch = inverted[y0:y1, x0:x1]
            total += 1
            if patch.size and patch.max() > 127:
                hit += 1
    return hit / max(1, total)

def estimate_skew_angle(binary, max_abs_deg=8.0):
    """Estimate global skew from long near-axis lines. Returns degrees to
    ROTATE the image by (positive = counter-clockwise) to make the frame
    axis-aligned. Returns 0.0 if no confident estimate."""
    inverted = cv2.bitwise_not(binary)
    edges = cv2.Canny(inverted, 50, 150, apertureSize=3)
    h, w = binary.shape[:2]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 150,
                            minLineLength=int(0.4 * min(h, w)), maxLineGap=15)
    if lines is None:
        return 0.0
    angs = []
    for x1, y1, x2, y2 in lines[:, 0]:
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # near-horizontal: residual from 0; near-vertical: residual from 90
        for ref in (0.0, 90.0, -90.0, 180.0):
            d = a - ref
            if abs(d) <= max_abs_deg:
                angs.append(d)
                break
    if len(angs) < 5:
        return 0.0
    return float(np.median(angs))


def deskew(binary):
    """Return (deskewed_binary, M, inv_M) where M maps original->deskewed."""
    ang = estimate_skew_angle(binary)
    h, w = binary.shape[:2]
    if abs(ang) < 0.2:
        eye = np.eye(2, 3, dtype=np.float32)
        return binary, eye, eye
    c = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(c, ang, 1.0)
    # white background so rotation doesn't introduce black "ink"
    rot = cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_NEAREST,
                         borderValue=255)
    inv = cv2.invertAffineTransform(M)
    return rot, M, inv


def _apply_affine(points, M):
    pts = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.transform(pts, M).reshape(-1, 2)
    return out

def detect_frame(binary: np.ndarray) -> FrameDetectionResult:
    """
    Cadastral frame detection.

    Logic:
    1. Build horizontal and vertical line masks.
    2. Get rough frame candidates (morphological, contours, minAreaRect, Hough).
    3. For each rough candidate: keep it, seek inner border, refine edges, MAR.
    4. Assemble a frame from the best per-edge lines (top/bottom/left/right).
    5. Select: prefer the assembled quad; else best-supported refined quad.

    Debug images are saved in outputs/debug/steps.
    """

    work, M, inv = deskew(binary)
    binary = work

    h_lines, v_lines = _build_line_masks(binary)
    shape = binary.shape

    DEBUG = True
    DEBUG_DIR = "outputs/debug/steps"

    if DEBUG:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(DEBUG_DIR, "00_binary.png"), binary)
        cv2.imwrite(os.path.join(DEBUG_DIR, "01_inverted.png"), cv2.bitwise_not(binary))
        cv2.imwrite(os.path.join(DEBUG_DIR, "02_horizontal_lines.png"), h_lines)
        cv2.imwrite(os.path.join(DEBUG_DIR, "03_vertical_lines.png"), v_lines)
        cv2.imwrite(
            os.path.join(DEBUG_DIR, "04_h_plus_v_lines.png"),
            cv2.bitwise_or(h_lines, v_lines)
        )

    # ------------------------------------------------------------
    # 1. Rough candidates
    # ------------------------------------------------------------
    roughs = []
    base_method = "none"

    r = detect_frame_by_morphological_lines(binary, h_lines, v_lines)
    if r.found:
        roughs.append(np.array(r.points, dtype=np.float32))
        base_method = "morphological_lines"

    rc = detect_frame_by_contours(binary)
    if rc.found:
        roughs.append(np.array(rc.points, dtype=np.float32))
        if base_method == "none":
            base_method = "contours"

    mar = _largest_rect_min_area(binary, shape)
    if mar is not None:
        roughs.append(mar)
        if base_method == "none":
            base_method = "min_area_rect"

    rh = detect_frame_by_hough(binary)
    if rh.found:
        roughs.append(np.array(rh.points, dtype=np.float32))
        if base_method == "none":
            base_method = "hough"

    if not roughs:
        return FrameDetectionResult(False, None, None, 0.0, "none")

    if DEBUG:
        img = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        for i, rough in enumerate(roughs):
            pts = order_points(rough).astype(int)
            cv2.polylines(img, [pts], True, (0, 0, 255), 6)
            cv2.putText(img, f"rough_{i}", tuple(pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        cv2.imwrite(os.path.join(DEBUG_DIR, "05_roughs.png"), img)

    # ------------------------------------------------------------
    # 2. Refined candidates
    # ------------------------------------------------------------
    candidates = []

    for rough in roughs:
        rough = order_points(rough)
        candidates.append((rough, "rough"))

        inner = _find_inner_frame_box(rough, h_lines, v_lines, shape)
        if inner is not None:
            candidates.append((inner, "inner"))
            seed_for_edge = inner
        else:
            seed_for_edge = rough

        edge_ref = _refine_quad_from_rough(
            seed_for_edge, h_lines, v_lines, shape,
            search_width=18, extend=35
        )
        if edge_ref is not None:
            candidates.append((edge_ref, "edge"))

        mar_ref = _refine_via_min_area_rect(binary, rough, shape)
        if mar_ref is not None:
            candidates.append((mar_ref, "mar"))
            mar_ref2 = _refine_via_min_area_rect(
                binary, mar_ref, shape, border_band_frac=0.03
            )
            if mar_ref2 is not None:
                candidates.append((mar_ref2, "mar"))

    # ------------------------------------------------------------
    # 3. Remove duplicate candidates
    # ------------------------------------------------------------
    uniq = []
    for c, kind in candidates:
        c = order_points(c)
        already_exists = any(np.allclose(c, old_c, atol=2.0) for old_c, _ in uniq)
        if not already_exists:
            uniq.append((c, kind))

    # ------------------------------------------------------------
    # 3b. Per-edge assembly
    # The 4 correct frame edges can live in DIFFERENT candidate quads. Pool
    # every candidate's 4 edges, score each independently by ink support, keep
    # only edges that BOTH sit on ink AND span almost the whole side, then take
    # the innermost of those. Span rejects interior strokes; innermost rejects
    # the outer verification border.
    # ------------------------------------------------------------
    def _edges_of(quad):
        tl, tr, br, bl = order_points(quad)
        return {
            "top":    (tl, tr),
            "bottom": (bl, br),
            "left":   (tl, bl),
            "right":  (tr, br),
        }

    h_img, w_img = shape[:2]

    def _span_frac(a, b, horizontal):
        a = np.array(a, dtype=np.float32); b = np.array(b, dtype=np.float32)
        if horizontal:
            return abs(b[0] - a[0]) / max(1.0, w_img)
        return abs(b[1] - a[1]) / max(1.0, h_img)

    pooled = {"top": [], "bottom": [], "left": [], "right": []}
    for c, _kind in uniq:
        for side, (a, b) in _edges_of(c).items():
            s = _edge_support(binary, a, b)
            pooled[side].append((s, a, b))

    assembled = None
    if all(len(pooled[s]) for s in pooled):
        chosen_edge = {}
        for side, cands in pooled.items():
            horizontal = side in ("top", "bottom")
            scored_edges = [
                (s, a, b, _span_frac(a, b, horizontal)) for (s, a, b) in cands
            ]
            max_span = max(sp for _, _, _, sp in scored_edges)
            # near-full span AND well supported
            full = [
                (s, a, b) for (s, a, b, sp) in scored_edges
                if sp >= 0.85 * max_span and s >= 0.80
            ]
            if not full:
                smax = max(s for s, _, _ in cands)
                full = [(s, a, b) for (s, a, b) in cands if s >= smax - 0.05]
            # innermost among full-span, well-supported edges
            if side == "top":
                best = max(full, key=lambda e: 0.5 * (e[1][1] + e[2][1]))
            elif side == "bottom":
                best = min(full, key=lambda e: 0.5 * (e[1][1] + e[2][1]))
            elif side == "left":
                best = max(full, key=lambda e: 0.5 * (e[1][0] + e[2][0]))
            else:  # right
                best = min(full, key=lambda e: 0.5 * (e[1][0] + e[2][0]))
            chosen_edge[side] = best

        def _line(a, b):
            a = np.array(a, dtype=np.float32); b = np.array(b, dtype=np.float32)
            d = b - a
            nrm = float(np.linalg.norm(d))
            if nrm < 1e-3:
                return None
            d /= nrm
            return (float(d[0]), float(d[1]), float(a[0]), float(a[1]))

        tl_line = _line(*chosen_edge["top"][1:])
        bl_line = _line(*chosen_edge["bottom"][1:])
        lf_line = _line(*chosen_edge["left"][1:])
        rt_line = _line(*chosen_edge["right"][1:])

        if all(l is not None for l in (tl_line, bl_line, lf_line, rt_line)):
            corners = [
                _intersect_lines(tl_line, lf_line),
                _intersect_lines(tl_line, rt_line),
                _intersect_lines(bl_line, rt_line),
                _intersect_lines(bl_line, lf_line),
            ]
            if all(p is not None for p in corners):
                cand = order_points(np.array(corners, dtype=np.float32))
                if _validate_refined_points(cand, shape):
                    assembled = cand

    if assembled is not None:
        uniq.append((assembled, "assembled"))

    if DEBUG:
        img = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        for i, (c, kind) in enumerate(uniq):
            pts = order_points(c).astype(int)
            cv2.polylines(img, [pts], True, (0, 0, 255), 4)
            cv2.putText(img, f"{i}_{kind}", tuple(pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.imwrite(os.path.join(DEBUG_DIR, "06_all_candidates.png"), img)

    # ------------------------------------------------------------
    # 4. Score candidates
    # ------------------------------------------------------------
    scored = []
    for c, kind in uniq:
        support = _perimeter_support(binary, c)
        area = abs(cv2.contourArea(c.astype(np.float32)))
        scored.append((support, area, c, kind))

    if not scored:
        return FrameDetectionResult(False, None, None, 0.0, "no_valid_candidate")

    # ------------------------------------------------------------
    # 5. Selection
    # The assembled quad is built from the best ink-backed edge per side, so it
    # is the answer whenever it exists and is reasonably supported. Prefer it
    # OUTRIGHT (not just as an area tie-break). Otherwise fall back to the
    # best-supported refined quad, smaller area breaking near-ties.
    # ------------------------------------------------------------
    best_support = max(s for s, _, _, _ in scored)

    assembled_items = [it for it in scored if it[3] == "assembled"]
    if assembled_items:
        a_support, a_area, a_c, a_kind = assembled_items[0]
        # accept the assembled quad unless its support is much worse than best
        if a_support >= best_support - 0.10:
            support, area, chosen, chosen_kind = a_support, a_area, a_c, a_kind
        else:
            assembled_items = []  # too weak, fall through

    if not assembled_items:
        # Fall back: keep strongly-supported candidates, prefer refined kinds,
        # then smaller area, then higher support.
        SUPPORT_FLOOR = best_support - 0.06
        strong = [it for it in scored if it[0] >= SUPPORT_FLOOR]
        if not strong:
            strong = list(scored)
        kind_rank = {"edge": 0, "mar": 1, "inner": 2, "rough": 3}
        strong.sort(key=lambda t: (kind_rank.get(t[3], 9), t[1], -t[0]))
        support, area, chosen, chosen_kind = strong[0]

    # ------------------------------------------------------------
    # 5b. Debug chosen candidate
    # ------------------------------------------------------------
    if DEBUG:
        img = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        pts = order_points(chosen).astype(int)
        cv2.polylines(img, [pts], True, (0, 0, 255), 8)
        cv2.putText(img, f"CHOSEN_{chosen_kind}_{support:.3f}", tuple(pts[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
        cv2.imwrite(os.path.join(DEBUG_DIR, "08_chosen.png"), img)

    # ------------------------------------------------------------
    # 6. Return
    # ------------------------------------------------------------
    points = order_points(chosen)
    points = _apply_affine(points, inv)        # back to original coordinates
    points = order_points(points)
    x_min = int(np.floor(points[:, 0].min()))
    y_min = int(np.floor(points[:, 1].min()))
    x_max = int(np.ceil(points[:, 0].max()))
    y_max = int(np.ceil(points[:, 1].max()))
    bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

    confidence = float(min(1.0, max(0.5, support)))
    method = (chosen_kind if chosen_kind == "assembled" else base_method) + "_refined"

    return FrameDetectionResult(
        found=True,
        points=points.tolist(),
        bounding_box=bbox,
        confidence=confidence,
        method=method,
    )