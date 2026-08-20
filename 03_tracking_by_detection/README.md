# Tracking-by-Detection with YOLOv8

This module implements a classic **Tracking-by-Detection** system using YOLOv8 person detection, state estimation via a Kalman Filter, IoU-based data association, Hungarian matching, and track lifecycle management.

## Pipeline Architecture

```
Video Input Frame
     │
     ▼
YOLOv8 Person Detection  ──►  Bounding Box Detections [x1, y1, x2, y2]
     │
     ▼
Kalman Filter Predict    ──►  Predicted Track Bounding Boxes
     │
     ▼
IoU Cost Matrix          ──►  Compute 1 - IoU distance between Detections & Predictions
     │
     ▼
Hungarian Matching       ──►  scipy.optimize.linear_sum_assignment
     │
     ▼
Track Lifecycle          ──►  Update Active Tracks / Create Tentative / Purge Lost Tracks
     │
     ▼
Tracked Output Video     ──►  Render Bounding Boxes, Track IDs, and Fading Trajectory Tails
```

## System Components

1. **Object Detection**:
   - Uses Ultralytics `YOLO("yolov8n.pt")` lightweight detection model.
   - Filters detections specifically for `class_id = 0` (person class).
2. **State Estimation (Kalman Filter)**:
   - Implements a custom `ConstantVelocityKalmanFilter`.
   - State Vector: $[x, y, w, h, v_x, v_y]^T$ representing bounding box center, dimensions, and center velocities.
   - Predicts target position in current frame before association.
3. **Data Association**:
   - Computes an Intersection over Union (IoU) matrix between predicted track positions and newly detected bounding boxes.
   - Converts IoU matrix into a cost matrix: $\text{Cost} = 1 - \text{IoU}$.
   - Solves optimal bipartite matching using the Hungarian Algorithm (`scipy.optimize.linear_sum_assignment`).
4. **Track Lifecycle Management**:
   - Tracks transition between states: `tentative` $\rightarrow$ `confirmed` $\rightarrow$ `lost` $\rightarrow$ `deleted`.
   - `n_init` threshold (e.g. 3 consecutive hits) promotes tentative tracks to confirmed tracks.
   - `max_age` threshold (e.g. 30 frames without match) deletes lost tracks.

## Output Video Results & Visualizations

The animated tracking outputs below display bounding box detections, persistent Track IDs, and fading motion trajectory tails:

### 1. Training Video Output (`train_output.gif`)
![Training Video Tracking Output](train_output.gif)
*Download video: [train_output.mp4](train_output.mp4)*

### 2. Test Video Output (`test_output.gif`)
![Test Video Tracking Output](test_output.gif)
*Download video: [test_output.mp4](test_output.mp4)*

---

## Input & Output Data Configuration

- **Input Videos**: `tracking_train.avi`, `tracking_test.avi`
- **Tuned Configuration Parameters**:
  - `conf_threshold`: 0.35 (YOLO detection confidence)
  - `iou_threshold`: 0.20 (Minimum IoU required for valid match)
  - `max_age`: 30 (Frame persistence before track removal)
  - `n_init`: 3 (Hits required for track confirmation)
- **Output Files**:
  - `train_output.gif` / `train_output.mp4` (Animated tracked video on training stream)
  - `test_output.gif` / `test_output.mp4` (Animated tracked video on test stream)
  - `mot_notebook_analysis.png` (Static analytical trajectory & state visualization plots)

## Execution Notes

- Ensure `yolov8n.pt` weights and input video files (`tracking_train.avi`, `tracking_test.avi`) are placed in the working directory before executing the pipeline.
