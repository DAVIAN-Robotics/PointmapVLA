# PointmapVLA on LIBERO

Fine-tuning and evaluation of PointmapVLA on the four LIBERO suites (spatial, object, goal,
10). The same checkpoint is evaluated zero-shot on [LIBERO-Plus](../LIBERO-plus/README.md).

```bash
# install: training / serving environment and the simulator
scripts/install_train_env.sh
scripts/install_sim_libero.sh

# evaluate the released checkpoint
CKPT=DAVIAN-Robotics/PointmapVLA-LIBERO BENCH=libero GPUS=0 scripts/eval/run_eval_libero.sh

# fine-tune from the pretrained checkpoint (4 GPUs)
conda activate pointmapvla
python scripts/download_data.py --bench libero
scripts/train.sh examples/simBenchmarks/LIBERO/train_files/pointmapvla_libero.yaml
```

Details: [`docs/evaluation.md`](../../../docs/evaluation.md) for evaluation,
[`docs/training.md`](../../../docs/training.md) for training.

| Path | What it is |
|---|---|
| `train_files/pointmapvla_libero.yaml`, `pointmapvla_libero_80gb.yaml` | training configs; the second fits 80 GB GPUs |
| `train_files/data_registry/data_config.py` | datasets, camera keys, state and action layout |
| `eval_files/eval_libero_vec.py` | evaluation client; `eval_libero_vec.sbatch` runs it under Slurm |
| `eval_files/libero_pointmap.py` | builds pointmaps from the simulator's depth |
| `eval_files/model2libero_interface.py` | talks to the policy server |
