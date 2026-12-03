# Camera calibration

Use `metadata/calibration_usb_20261122_181008.json` for the retained 640×480 reconstructions. It was fitted to the preserved USB checkerboard capture, with a 9×6 inner-corner board detected in 23 of 33 images (1,242 corners).

```text
K = [[364.6215105140544, 0, 335.91806976529415],
     [0, 364.82290135707973, 211.42870137666281],
     [0, 0, 1]]
D = [0.06507361185137213, -0.0750539341960638, 0, 0, 0]
```

The two-radial-term model achieved 0.27411 px fit RMS and 0.28077 px blocked five-fold held-out reprojection RMS. Extra tangential/k3 terms did not improve held-out error. Corner detection, undistortion, coverage and independent validation evidence are retained under `metadata/calibration_review`.

The JSON uses OpenCV integer pixel centers. Preparation adds +0.5 to the geometric principal point after undistortion; do not add this to the JSON. Physical checkerboard square size was not supplied, so calibration board translations are in square units. Reconstruction scale is arbitrary. Unknown focus/zoom changes limit transfer to other camera settings.

The older `metadata/calibration.json` is provisional historical input, not the camera model selected by the current configurations. To calibrate another capture, use `python -m segment_gaussian.tools.calibrate --session PATH --output NEW_PATH --columns 9 --rows 6`, inspect its outputs, then select its calibration in a new reconstruction configuration. Regenerate both prepared RGB and poses when calibration changes.
