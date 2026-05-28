# AGENTS.md

PyTorch object detection training framework supporting FCOS, Faster R-CNN, and DINO with COCO-format datasets. Current research-module work is centered on ReMiss MissBank and MissBank-guided Hard Replay.

## Coding Guidelines

When creating or modifying code, you must follow [docs/codes.md](docs/codes.md).

## Quick Reference

| Task | Docs |
|---|---|
| Project layout, entry points, tech stack | [docs/architecture.md](docs/architecture.md) |
| Training config, engine, checkpointing | [docs/training.md](docs/training.md) |
| Model architectures and wrappers | [docs/models.md](docs/models.md) |
| Research modules (ReMiss) | [docs/modules.md](docs/modules.md) |
| Dataset format, DataLoader, env vars | [docs/data.md](docs/data.md) |
| Coding guidelines | [docs/codes.md](docs/codes.md) |

## Common Commands

Run commands from the `studio/` directory.

```bash
# Install
uv sync

# Train
uv run scripts/train.py --config scripts/cfg/train.yaml --model models/detection/cfg/fcos.yaml --data kitti
uv run scripts/train.py --config scripts/cfg/train.yaml --model models/detection/cfg/fcos.yaml --data kitti --seed 42 --device cuda:0 cuda:1
uv run scripts/train.py --config scripts/cfg/train.yaml --model models/detection/cfg/fcos.yaml --data kitti --remiss-config modules/cfg/remiss.yaml
uv run scripts/train.py --config scripts/cfg/train.yaml --model models/detection/cfg/fcos.yaml --data kitti --hard-replay-config modules/cfg/hard_replay.yaml

# Experiment sweeps: baseline, HR-R0025, HR-R0050, HR-R0075
bash scripts/bash/fcos/bdd100k.bash
bash scripts/bash/fasterrcnn/bdd100k.bash
DATA=kitti DEVICE=cuda:1 bash scripts/bash/dino/kitti.bash

# Evaluate
uv run scripts/eval.py --config scripts/cfg/eval.yaml --model models/detection/cfg/fcos.yaml --data kitti --checkpoint runs/train/checkpoints/best.pt
```

## Documentation Policy

When code changes affect training, model wrappers, modules, data loading, or commands, update the related docs in the same change.

| Change | Update |
|---|---|
| Training/evaluation flow, config schema, checkpointing | [docs/training.md](docs/training.md) |
| Project structure, entry points, dependencies | [docs/architecture.md](docs/architecture.md) |
| Model architecture, wrappers, config fields | [docs/models.md](docs/models.md) |
| Research modules | [docs/modules.md](docs/modules.md) |
| Dataset format, DataLoader, environment variables | [docs/data.md](docs/data.md) |
| Common commands or repository rules | This file |

## Key Conventions

- Config uses `${ENV_VAR}` placeholders resolved from `.env` at runtime.
- `--data kitti` rewrites data placeholders to dataset-specific env vars (`KITTI_*`); omit it when YAML uses direct paths.
- Paths are resolved from the `studio/` project root, except `checkpoint.dir`, which is resolved under `output_dir`.
- The default module configs in `modules/cfg/*.yaml` are enabled experiment configs. Use `scripts/bash/cfg/baseline/hr_off.yaml` to keep MissBank on while disabling Hard Replay.
- ReMiss MissBank and Hard Replay are configured per model through the `models:` blocks in the module YAML files.
