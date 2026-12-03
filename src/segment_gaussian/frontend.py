"""Diagnostic monocular frontend. Candidate geometry is never mapping approval."""
from dataclasses import dataclass

import cv2
import numpy as np

from .frontend_geometry import (bootstrap_pair, check_pose, local_bundle_adjust, match_descriptors,
                                pose_from_landmarks, project_visible_landmarks, triangulate)
from .keyframes import GateConfig, KeyframeGate, PoseEvidence, image_quality
from .localization import track_map_points


@dataclass
class Features:
    frame_id: int
    time: float
    uv: np.ndarray
    descriptors: np.ndarray
    ids: np.ndarray
    T: np.ndarray | None = None


def permitted_rows(uv, allowed):
    """Test geometric pixels against the current undistorted exclusion mask."""
    uv = np.asarray(uv)
    finite = np.isfinite(uv).all(axis=1)
    pixels = np.floor(np.where(np.isfinite(uv), uv, -1)).astype(int)
    inside = (finite & (pixels >= 0).all(axis=1)
              & (pixels[:, 0] < allowed.shape[1]) & (pixels[:, 1] < allowed.shape[0]))
    rows = np.flatnonzero(inside)
    inside[rows] &= allowed[pixels[rows, 1], pixels[rows, 0]]
    return inside


def oriented_track_keypoints(gray, uv):
    """Keep measured pixels and compute ORB's base-level centroid orientation."""
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("ORB orientation requires uint8 grayscale")
    uv = np.asarray(uv, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("Tracked pixels must be Nx2")
    # The symmetric discrete radius-15 patch matches ORB's orientation support.
    extent = np.rint(np.sqrt(np.maximum(0, 225-np.arange(17)**2))).astype(int)
    cursor = 0
    for row in range(15, 10, -1):
        while extent[cursor] == extent[cursor+1]:
            cursor += 1
        extent[row] = cursor
        cursor += 1
    yy, xx = np.mgrid[-15:16, -15:16]
    disk = (np.abs(xx) <= extent[np.abs(yy)]).astype(np.uint8)
    keypoints = []
    for index, point in enumerate(uv):
        if not np.isfinite(point).all():
            continue
        pixel = point-.5
        x, y = np.rint(pixel).astype(int)
        if x < 15 or y < 15 or x+15 >= gray.shape[1] or y+15 >= gray.shape[0]:
            continue
        moments = cv2.moments(gray[y-15:y+16, x-15:x+16]*disk)
        angle = cv2.fastAtan2(float(moments["m01"]-15*moments["m00"]),
                             float(moments["m10"]-15*moments["m00"]))
        keypoints.append(cv2.KeyPoint(float(pixel[0]), float(pixel[1]), 31,
                                      angle, 0, 0, index))
    return keypoints


def center(T):
    return -T[:3, :3].T @ T[:3, 3]


def parallax(points, Ta, Tb):
    a, b = points - center(Ta), points - center(Tb)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.divide(np.sum(a * b, axis=1), denominator,
                       out=np.ones(len(points)), where=denominator > 1e-12)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


class PoseFrontend:
    """Bounded ORB/LK/PnP map, one coordinate system, no disconnected restart.

    static_scene_verified remains False: person exclusion and geometric consensus
    are evidence for review, not proof that the remaining scene is stationary.
    Internal geometric keyframes are distinct from gate-approved mapping keyframes.
    """
    max_points = 4000
    max_keyframes = 24

    def __init__(self, K, image_size, model_sha256, *, refine_second_anchor=False,
                 allow_low_baseline_keyframes=False):
        if type(refine_second_anchor) is not bool or type(allow_low_baseline_keyframes) is not bool:
            raise ValueError("Frontend experiment switches must be boolean")
        self.refine_second_anchor = refine_second_anchor
        self.allow_low_baseline_keyframes = allow_low_baseline_keyframes
        self.K = np.asarray(K, dtype=float).copy()
        self.size = tuple(image_size)
        if (self.K.shape != (3, 3) or not np.isfinite(self.K).all()
                or min(self.K[0, 0], self.K[1, 1]) <= 0
                or not np.allclose(self.K[2], [0, 0, 1])
                or not np.allclose([self.K[0, 1], self.K[1, 0]], 0)
                or len(self.size) != 2 or min(self.size) < 32):
            raise ValueError("Expected pinhole K and native (width,height) >=32")
        self.model_sha256 = model_sha256
        self.gate = KeyframeGate("frontend-unverified-target", model_sha256)
        self.orb = cv2.ORB_create(nfeatures=150, edgeThreshold=19)
        self.points = np.empty((0, 3))
        self.keyframes = []
        self.anchor = self.pending = self.pending_gray = None
        self.previous = None
        self.track_uv, self.track_ids = np.empty((0, 2)), np.empty(0, dtype=np.int64)
        self.last_seen = None
        self.ba_events = []
        self.flow_references = []
        self.state = "initializing"

    def _features(self, frame_id, time, gray, allowed):
        # Per-cell extraction prevents a textured foreground region using all slots.
        h, w = gray.shape
        support = cv2.erode(allowed.astype(np.uint8), np.ones((39, 39), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
        keypoints = []
        for y in range(3):
            for x in range(4):
                mask = np.zeros_like(support)
                ys, xs = slice(y*h//3, (y+1)*h//3), slice(x*w//4, (x+1)*w//4)
                mask[ys, xs] = support[ys, xs] * 255
                keypoints.extend(self.orb.detect(gray, mask))
        keypoints, descriptors = self.orb.compute(gray, keypoints)
        keypoints = keypoints or []
        if descriptors is None:
            descriptors = np.empty((0, 32), dtype=np.uint8)
        uv = np.array([p.pt for p in keypoints], dtype=float).reshape(-1, 2) + 0.5
        return Features(frame_id, time, uv, descriptors, np.full(len(uv), -1, np.int64))

    def _descriptor_pose(self, current, minimum=30, pending=None, *, allowed=None):
        sources = self.keyframes if pending is None else pending
        best = (None, np.empty((0, 2)), np.empty(0, dtype=np.int64),
                {"status": "failed", "reason": "No supported descriptor localization"})
        diagnostics = {"keyframes_searched": len(sources), "max_landmark_matches": 0}
        # Bounded exhaustive keyframe retrieval; replace with an index for larger maps.
        for source in reversed(sources):
            matches = match_descriptors(source.descriptors, current.descriptors)
            matches = matches[source.ids[matches[:, 0]] >= 0]
            ids = source.ids[matches[:, 0]]
            _, unique = np.unique(ids, return_index=True)
            matches, ids = matches[unique], ids[unique]
            diagnostics["max_landmark_matches"] = max(diagnostics["max_landmark_matches"], len(ids))
            if len(matches) < minimum:
                continue
            observed = current.uv[matches[:, 1]]
            T, rows, metrics = pose_from_landmarks(
                self.K, self.points[ids], observed, self.size, minimum,
                require_grid=pending is not None)
            tracked_uv, tracked_ids = observed[rows], ids[rows]
            proposal = metrics.get("proposal_world_to_camera")
            if T is None and pending is None and allowed is not None and proposal is not None:
                T, tracked_uv, tracked_ids, expanded = self._local_map_pose(
                    current, allowed, np.asarray(proposal), observed, ids)
                metrics = {**expanded, "proposal_source": "descriptor_pnp",
                           "initial_pose": metrics}
            if T is None and len(ids) >= diagnostics.get("failed_attempt_matches", 0):
                diagnostics.update(failed_attempt_matches=len(ids), failed_pose=metrics)
            if T is not None and len(tracked_ids) > len(best[2]):
                best = T, tracked_uv, tracked_ids, metrics
                # Projection matching can add observations outside the descriptor pair list.
                current_ids = np.full(len(current.ids), -1, np.int64)
                for uv, point in zip(tracked_uv, tracked_ids):
                    candidates = np.flatnonzero(np.linalg.norm(current.uv-uv, axis=1) < 1e-6)
                    if len(candidates):
                        current_ids[candidates[0]] = point
                best_ids = current_ids
        if best[0] is not None:
            current.ids = best_ids
        return (*best[:3], {**best[3], **diagnostics})

    def _reference_pose(self, gray, allowed, current=None):
        best = (None, np.empty((0, 2)), np.empty(0, np.int64), {})
        diagnostics = {"references_searched": len(self.flow_references), "max_tracks": 0}
        for frame_id, _, reference, uv, ids in reversed(self.flow_references):
            observed, tracked = track_map_points(reference, gray, uv, ids)
            keep = permitted_rows(observed, allowed)
            observed, tracked = observed[keep], tracked[keep]
            diagnostics["max_tracks"] = max(diagnostics["max_tracks"], len(tracked))
            T, rows, metrics = pose_from_landmarks(self.K, self.points[tracked], observed, self.size)
            tracked_uv, tracked_ids = observed[rows], tracked[rows]
            proposal = metrics.get("proposal_world_to_camera")
            if T is None and current is not None and proposal is not None:
                T, tracked_uv, tracked_ids, expanded = self._local_map_pose(
                    current, allowed, np.asarray(proposal), observed, tracked)
                metrics = {**expanded, "proposal_source": "reference_lk_pnp",
                           "reference_frame_id": frame_id, "initial_pose": metrics}
            if T is not None and len(tracked_ids) > len(best[2]):
                best = (T, tracked_uv, tracked_ids,
                        {**metrics, "method": metrics.get("method", "reference_lk_pnp"),
                         "reference_frame_id": frame_id})
            elif T is None and len(tracked) >= diagnostics.get("failed_attempt_tracks", 0):
                diagnostics.update(failed_attempt_tracks=len(tracked), failed_pose=metrics)
        if best[0] is None:
            return (*best[:3], {"status": "failed", "reason": "No supported reference-image pose",
                               **diagnostics})
        return (*best[:3], {**best[3], **diagnostics})

    def _remember_reference(self, frame_id, timestamp_s, gray):
        if self.flow_references and timestamp_s-self.flow_references[-1][1] < GateConfig().min_interval_s:
            return
        self.flow_references.append((frame_id, timestamp_s, gray.copy(),
                                     self.track_uv.copy(), self.track_ids.copy()))
        self.flow_references = self.flow_references[-8:]

    def _local_map_pose(self, current, allowed, proposal, uv, ids):
        """Search existing landmarks near projections; a proposal never admits a pose."""
        visible, projected, coverage = project_visible_landmarks(
            self.K, proposal, self.points, self.size, allowed)
        report = {"method": "projection_guided_pnp", "coverage_at_proposal": coverage,
                  "proposal_world_to_camera": proposal.tolist(), "search_radius_px": 12.,
                  "added_matches": 0}
        # Latest measured keyframe descriptor per landmark; no new appearance model.
        bank = {}
        for source in reversed(self.keyframes):
            for row in np.flatnonzero(source.ids >= 0):
                bank.setdefault(int(source.ids[row]), source.descriptors[row])
        original_uv, original_ids = uv, ids
        _, supported, _ = check_pose(self.K, proposal, self.points[ids], uv, self.size, 30)
        uv, ids = uv[supported], ids[supported]
        used = set(map(int, ids))
        eligible = permitted_rows(current.uv, allowed)
        if len(uv):
            # Bound temporary storage even at the 4000-landmark map limit.
            for start in range(0, len(current.uv), 64):
                block = current.uv[start:start+64]
                eligible[start:start+64] &= (np.linalg.norm(
                    block[:, None]-uv[None], axis=2) > 3).all(axis=1)
        feature_rows = np.flatnonzero(eligible)
        candidates = []
        for point, prediction in zip(visible, projected):
            if int(point) in used or int(point) not in bank:
                continue
            local = feature_rows[np.linalg.norm(current.uv[feature_rows]-prediction, axis=1) <= 12.]
            if not len(local):
                continue
            distances = np.unpackbits(np.bitwise_xor(
                current.descriptors[local], bank[int(point)]), axis=1).sum(axis=1)
            order = np.argsort(distances, kind="stable")
            best = int(order[0])
            if distances[best] > 50 or (len(order) > 1 and distances[best] >= .75*distances[order[1]]):
                continue
            candidates.append((int(distances[best]), int(point), int(local[best])))
        # Resolve landmark/feature collisions before fitting; each observation is unique.
        selected, used_features = [], set()
        for distance, point, feature in sorted(candidates):
            if feature not in used_features:
                selected.append((point, feature))
                used_features.add(feature)
        combined_uv, combined_ids = uv.copy(), ids.copy()
        if selected:
            points, features = np.asarray(selected, dtype=np.int64).T
            combined_uv = np.concatenate([combined_uv, current.uv[features]])
            combined_ids = np.concatenate([combined_ids, points])
        report["added_matches"] = len(selected)
        T, rows, metrics = pose_from_landmarks(
            self.K, self.points[combined_ids], combined_uv, self.size)
        report.update(metrics)
        if T is not None:
            _, _, report["coverage_at_refined_pose"] = project_visible_landmarks(
                self.K, T, self.points, self.size, allowed)
            return T, combined_uv[rows], combined_ids[rows], report
        return None, original_uv, original_ids, report

    def _describe_tracks(self, current, gray, uv, ids):
        """Attach descriptors at measured pixels; never substitute detected coordinates."""
        keypoints = oriented_track_keypoints(gray, uv)
        keypoints, descriptors = self.orb.compute(gray, keypoints)
        selected = np.array([point.class_id for point in (keypoints or [])], dtype=np.int64)
        if descriptors is None or not len(selected):
            return
        measured, point_ids = uv[selected], ids[selected]
        novel = ((np.linalg.norm(current.uv[:, None]-measured[None], axis=2) > 3).all(axis=1)
                 & ~np.isin(current.ids, point_ids))
        current.uv = np.concatenate([current.uv[novel], measured])
        current.descriptors = np.concatenate([current.descriptors[novel], descriptors])
        current.ids = np.concatenate([current.ids[novel], point_ids])

    def _pending_flow_pose(self, current, gray, allowed):
        source = self.pending[1]
        assigned = source.ids >= 0
        uv, ids = track_map_points(self.pending_gray, gray, source.uv[assigned], source.ids[assigned])
        keep = permitted_rows(uv, allowed)
        uv, ids = uv[keep], ids[keep]
        T, rows, metrics = pose_from_landmarks(self.K, self.points[ids], uv, self.size, 50, require_grid=True)
        if T is None:
            return T, uv, ids, metrics
        uv, ids = uv[rows], ids[rows]
        # Store descriptors measured in this image, rather than copying stale appearance.
        keypoints = oriented_track_keypoints(gray, uv)
        keypoints, descriptors = self.orb.compute(gray, keypoints)
        selected = np.array([point.class_id for point in (keypoints or [])], dtype=np.int64)
        supported, _, support = check_pose(self.K, T, self.points[ids[selected]],
                                           uv[selected], self.size, 50, require_grid=True)
        if descriptors is None or not supported:
            return None, uv, ids, {**metrics, "status": "failed",
                                    "reason": "Insufficient describable third-view support",
                                    "descriptor_support": support}
        novel = (np.linalg.norm(current.uv[:, None]-uv[selected][None], axis=2) > 3).all(axis=1)
        current.uv = np.concatenate([current.uv[novel], uv[selected]])
        current.descriptors = np.concatenate([current.descriptors[novel], descriptors])
        current.ids = np.concatenate([current.ids[novel], ids[selected]])
        return T, uv, ids, {**metrics, "method": "pending_lk_pnp"}

    def _bootstrap(self, current, gray, allowed):
        if self.anchor is None or (self.pending is None and len(self.anchor.uv) < 50):
            self.anchor = current
            return None, {"reason": "Waiting for translated second view"}
        if self.pending is not None:
            a, b, pair_metrics = self.pending
            T, uv, ids, flow_metrics = self._pending_flow_pose(current, gray, allowed)
            metrics = flow_metrics
            if T is None:
                T, uv, ids, metrics = self._descriptor_pose(current, 50, [a, b])
            metrics = {**metrics, "flow_pose": flow_metrics}
            if T is not None:
                for source in (a, b):
                    assigned = np.isin(source.ids, ids)
                    supported, _, support = check_pose(self.K, source.T, self.points[source.ids[assigned]],
                                                 source.uv[assigned], self.size, 50, require_grid=True)
                    if not supported:
                        metrics = {**metrics, "anchor_support_failure": {
                            "frame_id": source.frame_id, **support}}
                        T = None
                        break
            if T is not None:
                # Only landmarks actually verified in the third view enter the map.
                keep = np.sort(ids)
                remap = np.full(len(self.points), -1, np.int64)
                remap[keep] = np.arange(len(keep))
                for f in (a, b, current):
                    assigned = f.ids >= 0
                    f.ids[assigned] = remap[f.ids[assigned]]
                self.points = self.points[keep]
                current.T = T
                self.keyframes = [a, b, current]
                self.anchor = self.pending = self.pending_gray = None
                self.track_uv, self.track_ids = uv, remap[ids]
                self.state = "tracking"
                return T, {**metrics, "bootstrap": True, "third_view_verified": True,
                           "bootstrap_parallax_deg": pair_metrics["median_parallax_degrees"]}
            if current.time - b.time > 3:
                self.points = np.empty((0, 3))
                self.pending = self.pending_gray = None
                current.ids.fill(-1)
                current.T = None
                self.anchor = current
            return None, {**metrics, "reason": "Third-view confirmation pending"}
        if current.time - self.anchor.time < 0.5:
            return None, {"reason": "Waiting for second-view interval"}
        pairs = match_descriptors(self.anchor.descriptors, current.descriptors)
        T, xyz, valid, metrics = bootstrap_pair(
            self.K, self.anchor.uv[pairs[:, 0]], current.uv[pairs[:, 1]], self.size)
        if T is not None:
            pairs = pairs[valid]
            self.points = xyz[valid]
            self.anchor.T, current.T = np.eye(4), T
            self.anchor.ids[pairs[:, 0]] = np.arange(len(pairs))
            current.ids[pairs[:, 1]] = np.arange(len(pairs))
            self.pending = self.anchor, current, metrics
            self.pending_gray = gray.copy()
        elif current.time - self.anchor.time > 5:
            self.anchor = current
        return None, {**metrics, "reason": "Third view required" if T is not None else metrics["reason"]}

    def _grow(self, current):
        """Insert supported observations, optionally triangulate, then attempt local BA."""
        previous = self.keyframes[-1]
        pairs = match_descriptors(previous.descriptors, current.descriptors)
        # Descriptor matches can associate known landmarks after geometric checking.
        for ia, ib in pairs:
            point = previous.ids[ia]
            if point < 0 or current.ids[ib] >= 0 or point in current.ids:
                continue
            camera = current.T[:3, :3] @ self.points[point] + current.T[:3, 3]
            projected = self.K @ camera
            if camera[2] > 0 and np.linalg.norm(projected[:2]/projected[2] - current.uv[ib]) <= 3:
                current.ids[ib] = point
        assigned = current.ids >= 0
        supported, _, _ = check_pose(self.K, current.T, self.points[current.ids[assigned]],
                                      current.uv[assigned], self.size, 30)
        if not supported:
            return None
        # Observation keyframes need no new points; triangulation keeps its own baseline gates.
        rows = np.empty(0, np.int64)
        triangulation_reference = None
        observed = self.points[current.ids[assigned]]
        depth = np.median(observed @ current.T[:3, :3][2] + current.T[2, 3])
        for source in reversed(self.keyframes):
            baseline = np.linalg.norm(center(current.T)-center(source.T))/depth
            angle = float(np.median(parallax(observed, source.T, current.T)))
            if baseline < .03 or angle < 2 or len(self.points) >= self.max_points:
                continue
            pairs = match_descriptors(source.descriptors, current.descriptors)
            free = pairs[(source.ids[pairs[:, 0]] < 0) & (current.ids[pairs[:, 1]] < 0)]
            if not len(free):
                continue
            xyz, valid, _ = triangulate(self.K, source.T, current.T,
                                        source.uv[free[:, 0]], current.uv[free[:, 1]])
            rows = np.flatnonzero(valid)[:max(0, self.max_points-len(self.points))]
            if not len(rows):
                continue
            ids = np.arange(len(self.points), len(self.points)+len(rows))
            source.ids[free[rows, 0]], current.ids[free[rows, 1]] = ids, ids
            self.points = np.concatenate([self.points, xyz[rows]])
            triangulation_reference = source.frame_id
            break
        self.keyframes.append(current)
        observations = [(c, int(point), f.uv[i]) for c, f in enumerate(self.keyframes)
                        for i, point in enumerate(f.ids) if point >= 0]
        points, poses, metrics = local_bundle_adjust(
            self.K, self.points, [f.T for f in self.keyframes], observations, self.size,
            refine_second_anchor=self.refine_second_anchor)
        self.ba_events.append({"frame_id": current.frame_id, "new_landmarks": len(rows),
                               "triangulation_reference_frame_id": triangulation_reference,
                               "keyframe_observations": int((current.ids >= 0).sum()), **metrics})
        if metrics["accepted"]:
            self.points = points
            for f, T in zip(self.keyframes, poses):
                f.T = T
            # No gate admission is carried across a map correction.
            self.gate = KeyframeGate("frontend-unverified-target", self.model_sha256)
        return len(rows)

    def process(self, frame_id, timestamp_s, image, allowed):
        if (type(frame_id) is not int or frame_id < 0 or not np.isfinite(timestamp_s)
                or timestamp_s < 0 or (self.last_seen is not None
                and (frame_id <= self.last_seen[0] or timestamp_s <= self.last_seen[1]))):
            raise ValueError("Frame IDs and host times must strictly increase")
        if (image.dtype != np.uint8 or image.shape != (self.size[1], self.size[0], 3)
                or allowed.dtype != bool or allowed.shape != image.shape[:2]):
            raise ValueError("Expected native uint8 BGR and boolean allowed mask")
        self.last_seen = frame_id, timestamp_s
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = {"frame_id": frame_id, "timestamp_s": float(timestamp_s),
                  "status": self.state, "world_to_camera": None, "pose": {},
                  "geometric_keyframe": False, "new_landmarks": 0,
                  "static_scene_verified": False, "relocalized": False}
        try:
            quality = image_quality(image, allowed)
        except ValueError:
            quality = {"sharpness": 0.0, "clipped_fraction": 1.0}
        result.update(quality)
        cfg = GateConfig()
        usable = (quality["sharpness"] >= cfg.min_sharpness
                  and quality["clipped_fraction"] <= cfg.max_clipped_fraction)
        result["keyframe_quality_passed"] = bool(usable)
        T, metrics, current = None, {}, None
        if not usable and not self.keyframes:
            result["status"] = "quality_rejected"
            self.track_uv, self.track_ids = np.empty((0, 2)), np.empty(0, np.int64)
        else:
            if not self.keyframes:
                current = self._features(frame_id, timestamp_s, gray, allowed)
                T, metrics = self._bootstrap(current, gray, allowed)
                result["geometric_keyframe"] = T is not None
            else:
                if self.previous is not None and len(self.track_ids):
                    uv, ids = track_map_points(self.previous, gray, self.track_uv, self.track_ids)
                    keep = permitted_rows(uv, allowed)
                    uv, ids = uv[keep], ids[keep]
                    self.track_uv, self.track_ids = uv, ids
                    T, rows, metrics = pose_from_landmarks(self.K, self.points[ids], uv, self.size)
                    result["flow_pose"] = metrics.copy()
                    if T is not None:
                        self.track_uv, self.track_ids = uv[rows], ids[rows]
                    proposal = T if T is not None else metrics.get("proposal_world_to_camera")
                    if proposal is not None:
                        current = self._features(frame_id, timestamp_s, gray, allowed)
                        mapped, observed, tracked, local_metrics = self._local_map_pose(
                            current, allowed, np.asarray(proposal), self.track_uv, self.track_ids)
                        result["local_map_pose"] = local_metrics
                        if mapped is not None:
                            T, metrics = mapped, local_metrics
                            self.track_uv, self.track_ids = observed, tracked
                if T is None:
                    if current is None:
                        current = self._features(frame_id, timestamp_s, gray, allowed)
                    T, uv, ids, reference_metrics = self._reference_pose(gray, allowed, current)
                    result["reference_pose"] = reference_metrics
                    metrics = reference_metrics
                    if T is not None:
                        self.track_uv, self.track_ids = uv, ids
                        result["relocalized"] = True
                if T is None:
                    if current is None:
                        current = self._features(frame_id, timestamp_s, gray, allowed)
                    T, uv, ids, metrics = self._descriptor_pose(current, allowed=allowed)
                    if T is not None:
                        self.track_uv, self.track_ids = uv, ids
                        result["relocalized"] = True
                if T is not None:
                    self.state = "tracking"
                    previous = self.keyframes[-1]
                    points = self.points[self.track_ids]
                    depth = points @ T[:3, :3][2] + T[2, 3]
                    angle = float(np.median(parallax(points, previous.T, T)))
                    baseline = np.linalg.norm(center(T)-center(previous.T))/np.median(depth)
                    insertion_ready = (usable and timestamp_s-previous.time >= .5
                                       and (self.allow_low_baseline_keyframes or baseline >= .03)
                                       and len(self.keyframes) < self.max_keyframes)
                    result["growth_measurements"] = {
                        "elapsed_s": float(timestamp_s-previous.time),
                        "baseline_depth_ratio": float(baseline), "parallax_deg": angle,
                        "keyframe_quality_passed": bool(usable),
                        "keyframe_capacity_available": len(self.keyframes) < self.max_keyframes,
                        "observation_keyframe_eligible": bool(insertion_ready)}
                    if insertion_ready:
                        current = current or self._features(frame_id, timestamp_s, gray, allowed)
                        self._describe_tracks(current, gray, self.track_uv, self.track_ids)
                        current.T = T
                        added = self._grow(current)
                        if added is not None:
                            result["new_landmarks"] = added
                            result["geometric_keyframe"] = True
                            T = current.T
                            metrics = self._refresh_tracks(current)
                        else:
                            result["growth_rejection"] = "Insufficient measured keyframe support"
                else:
                    self.state = "lost"
            result["status"] = self.state if usable or T is not None else "quality_rejected"
        self.previous = gray
        result["tentative_tracks"] = len(self.track_ids) if T is None else 0
        if T is not None and usable:
            self._remember_reference(frame_id, timestamp_s, gray)
        evidence = None
        if T is not None:
            points = self.points[self.track_ids]
            depth = points @ T[:3, :3][2] + T[2, 3]
            angle = float(np.median(parallax(points, self.keyframes[0].T, T)))
            evidence = PoseEvidence(T, int(metrics["correspondences"]), int(metrics["inliers"]),
                                    float(metrics["p95_reprojection_px"]), float(np.median(depth)),
                                    float(metrics.get("bootstrap_parallax_deg", angle)), 0.0,
                                    static_scene_verified=False,
                                    bootstrap=bool(metrics.get("bootstrap", False)),
                                    third_view_verified=bool(metrics.get("third_view_verified", False)))
            result["world_to_camera"] = T.tolist()
        result["pose"] = metrics
        result["gate"] = self.gate.consider(frame_id, timestamp_s, image, pose=evidence,
                                            relocalized=result["relocalized"]).to_dict()
        result["landmarks"] = len(self.points)
        result["keyframes"] = len(self.keyframes)
        return result

    def _refresh_tracks(self, current):
        assigned = current.ids >= 0
        ids, uv = current.ids[assigned], current.uv[assigned]
        accepted, rows, metrics = check_pose(self.K, current.T, self.points[ids], uv, self.size, 30)
        if not accepted:
            raise RuntimeError("Committed keyframe lost fixed-pose support")
        self.track_uv, self.track_ids = uv[rows], ids[rows]
        return {**metrics, "status": "localized"}
