# Architecture

## Directory Layout

```text
scripts/
  train.py                  # Entry point: training
  eval.py                   # Entry point: evaluation
  cfg/
    train.yaml              # Runtime config template (train)
    eval.yaml               # Runtime config template (eval)
  bash/
    {fcos,fasterrcnn,dino}/  # Dataset/model experiment sweeps
    cfg/
      trainer/              # Runtime YAML presets used by bash sweeps
      baseline/             # MissBank-on / Hard-Replay-off baseline overrides
      hr_ratio/             # Hard Replay ratio overrides
  runtime/
    config.py               # Config loading, env-var substitution, validation
    data.py                 # COCO dataset + DataLoader builders
    engine.py               # fit(), evaluate(), train_one_epoch(), checkpointing
    hard_replay.py          # MissBank-guided image replay planner and mixed batch sampler
    metrics.py              # COCOeval and VOC-style detection metrics
    registry.py             # Builds model from YAML (arch dispatch)
    dataset_meta.py         # Infers num_classes from COCO JSON
  utils/
    yolo2coco.py            # YOLO-to-COCO format converter

models/detection/
  cfg/                      # Per-architecture YAML (fcos/fasterrcnn/dino)
  backends/
    idea_dino.py            # IDEA-DINO backend adapter for DINOWrapper
  wrapper/
    _base.py                # Backbone + FPN builder
    fcos.py                 # FCOS wrapper
    fasterrcnn.py           # FasterRCNN wrapper
    dino.py                 # DINO wrapper

modules/
  cfg/                      # Default ReMiss and Hard Replay experiment configs
  nn/                       # ReMiss MissBank and shared helpers

ops/                        # Reserved for custom ops (currently empty)
```

## Tech Stack

| Component | Library |
|---|---|
| Deep learning | PyTorch 2.11+, TorchVision 0.26+ |
| Evaluation | pycocotools (COCOeval), NumPy VOC-style AP |
| Config | PyYAML + python-dotenv |
| Package manager | uv (`uv sync` to install) |
| Python | 3.12+ |

## Data Flow

```text
train.py
  -> load_runtime_config()       # merge YAML + env vars
  -> build_model_from_path()     # registry.py -> wrapper
  -> build_train_dataloaders()   # data.py -> CocoDetectionDataset / optional Hard Replay sampler
  -> fit()                       # engine.py -> training loop + replay refresh hooks
```

When the resolved Hard Replay config is enabled, the train loader uses `MixedReplayBatchSampler` and refreshes from ReMiss MissBank. `engine.fit()` temporarily switches the sampler to base-only iteration during offline MissBank mining passes.

## Supported Architectures

| arch key | Wrapper | Backbone options |
|---|---|---|
| `fcos` | `FCOSWrapper` | ResNet18/50, MobileNetV2/V3 |
| `fasterrcnn` | `FasterRCNN` | ResNet50/101, MobileNetV2/V3 |
| `dino` | `DINOWrapper` | External IDEA-DINO backend |

`arch` is inferred from the model YAML filename, for example `fcos.yaml` -> `fcos`, unless the YAML contains an explicit `arch:` field. ReMiss module config parsing normalizes aliases such as `faster_rcnn` and `faster-rcnn` to `fasterrcnn`.
