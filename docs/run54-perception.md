# Run 54 perception architecture

```mermaid
flowchart LR
    subgraph I["Inputs"]
        CAM["Three synchronized RGB cameras<br/>Front + left + right · 1280 × 768 · 5 Hz"]
        MOTION["Timestamp, speed and two front-wheel angles<br/>Ego dimensions and required lookahead"]
        CAL["Side camera intrinsics and mounting transforms"]
        NAV["Optional signal inputs<br/>Route road + lane + stop station<br/>Static signal landmarks + camera pose"]
    end

    CAM --> FRONT["Front image · native BGR"]
    CAM --> SIDES["Left and right images"]
    FRONT --> R3["R3 · YOLOX-S · DirectML<br/>CSPDarknet → PAN-FPN → decoupled heads"]
    R3 --> BOX["Native boxes · class + score + xyxy<br/>CPU box decoding and NMS"]
    BOX --> ALL["Seven classes<br/>Pedestrian, bicycle, car, motorcycle,<br/>bus, truck and traffic light"]
    BOX --> CAR["Car proposals"]
    BOX --> PED["Pedestrian proposals"]
    BOX --> SIGNAL["Traffic-light proposals"]

    SIDES --> STEREO["Grayscale + side rectification<br/>Front-to-side feature and depth matching"]
    CAL --> STEREO
    FRONT --> STEREO
    CAR --> STEREO
    STEREO --> MLP["Vehicle footprint MLP · CPU<br/>30 → 48 → 32 → 5 · SiLU"]
    MLP --> TRACK["Car tracking, stereo range and swept-path overlap"]
    STEREO --> TRACK
    MOTION --> TRACK
    PED --> PPATH["Ground-contact projection and swept-path overlap"]
    MOTION --> PPATH

    NAV --> ASSOC["Map association + pose envelope"]
    SIGNAL --> ASSOC
    ASSOC -->|"Matched head"| COLOR["Native crop → OpenCV lamp color"]
    ASSOC -->|"No match, projected window available"| ROI["Map-guided crop YOLOX-S · one class<br/>Warmed 160 × 128 on DirectML<br/>Other padded sizes on CPU"]
    FRONT --> ROI
    FRONT --> COLOR
    ROI -->|"Matched head"| COLOR
    ROI -->|"Abstains"| LIGHT
    ASSOC -->|"No projected window"| LIGHT
    COLOR --> LIGHT["Signal output<br/>red / yellow / green / unknown<br/>head ID + selection reason"]

    TRACK --> COUT["Car output<br/>clear / uncertain / blocked<br/>per-car boxes, path status and evidence"]
    PPATH --> POUT["Pedestrian output · per detection<br/>outside / uncertain / in_path"]
    COUT --> API["Perception result per camera bundle"]
    POUT --> API
    LIGHT --> API
    API -.-> PPO["Future PPO observation adapter"]
```

The 5 Hz camera bundles are synchronized across a 20 Hz physics loop in CARLA. Camera frame IDs and wall-clock timing are logged by the moving harness. The front camera supplies the one full-frame detector pass. Side cameras contribute stereo geometry for car proposals.

- **R3** emits seven object classes. The tested decision branches consume cars, pedestrians, and traffic lights. Other R3 classes have proposals in the shared detector stage.
- **Footprint model** receives 30 normalized features made from the car box, monocular range hints, and left/right stereo statistics. It estimates an oriented ground footprint through five regression outputs. Tracking and geometry convert that footprint to a path decision.
- **Traffic lights** use the route and static signal landmarks to select the head. The crop CNN predicts a box for one class. OpenCV reads the color from native pixels. When the signal branch is disabled the runtime returns no signal reading. When the branch runs and abstains, it returns `unknown`.
- **PPO boundary** is shown at the bottom. The packaged 65,536-step policy uses the older lane-regression CNN and its own ten-input steering contract.

[Runtime](../perception_pilot/native_perception/run_51_live_native/shared_runtime.py) · [Moving validation](../perception_pilot/native_perception/run_54_native_acceleration/README.md#moving-closed-loop-validation)
