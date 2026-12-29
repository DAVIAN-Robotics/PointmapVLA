# Relationship to starVLA

PointmapVLA is built on [starVLA](https://github.com/starVLA/starVLA), a
modular codebase for developing vision-language-action models. This repository
keeps starVLA's package name, directory layout and extension points so that
PointmapVLA can be contributed back upstream as a new framework.

* Upstream base: commit `2e5f239bc0b1661d7d556bdba5071f3041544cc6` (2026-07-01).
* This repository is a snapshot: it does not include upstream's commit history.
* The files listed in `UPSTREAM_IDENTICAL.txt` are byte-identical to that
  commit; `tools/check_upstream_parity.sh` verifies this.
* These upstream files are changed: the trainer (`starVLA/training/train_starvla.py`:
  full-state resume, gradient accumulation, NaN guard, GPU-count check;
  `trainer_utils/trainer_tools.py`), the LeRobot loader (`starVLA/dataloader/__init__.py` and
  `datasets.py`, `registry.py`, `schema.py`, `video.py` in `gr00t_lerobot/`), the policy
  server, its wrapper and its client (`deployment/model_server/`), and the LIBERO client and
  data config (`model2libero_interface.py`, `data_registry/data_config.py`). The four READMEs
  that exist upstream are replaced, `starVLA/model/modules/action_model/__init__.py` is
  empty because the diffusion code it imported is not included, and an unused class and an unused
  function are removed from `starVLA/model/tools.py`.
* Everything else PointmapVLA adds lives in new files:
  * `starVLA/model/framework/VLM4A/PointmapVLA.py` — the framework
  * `starVLA/model/modules/vlm/QWen3_5_pointmap.py` and
    `starVLA/model/modules/vlm/qwen3_5/` — the pointmap-aware Qwen3.5 interface
  * `starVLA/model/modules/action_model/PointmapVLA_ActionHeader.py` — the
    flow-matching action expert
  * `starVLA/dataloader/gr00t_lerobot/paired_pointmap_dataset.py` and
    `starVLA/dataloader/gr00t_lerobot/transform/pointmap*.py` — pointmap data
  * `examples/simBenchmarks/{Robocasa_kitchen,LIBERO,LIBERO-plus}/` —
    benchmark configs and evaluation clients

Frameworks, benchmarks and modules of upstream starVLA that PointmapVLA does
not use are not included here; please use upstream starVLA for those.
