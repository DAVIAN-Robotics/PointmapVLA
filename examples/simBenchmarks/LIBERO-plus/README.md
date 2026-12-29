# PointmapVLA on LIBERO-Plus

Zero-shot evaluation of the LIBERO checkpoint on the 10,030 perturbed LIBERO-Plus tasks,
one trial each. Nothing is trained on LIBERO-Plus.

```bash
scripts/install_train_env.sh             # env pointmapvla: the policy server
scripts/install_sim_libero.sh --plus     # env libero_plus; downloads the 6.4 GB asset pack

CKPT=DAVIAN-Robotics/PointmapVLA-LIBERO BENCH=libero_plus GPUS=0,1 scripts/eval/run_eval_libero.sh
```

The client is the LIBERO one, `examples/simBenchmarks/LIBERO/eval_files/eval_libero_vec.py`,
run with `--bench libero_plus`. [`docs/evaluation.md`](../../../docs/evaluation.md) covers
the settings, the output files and the per-perturbation results.
