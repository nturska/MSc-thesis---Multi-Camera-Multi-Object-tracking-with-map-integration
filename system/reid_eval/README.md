# Re-ID evaluation pipeline

Moduły Etapu 1 (izolowany) i Etapu 2 (E2E) zgodnie z `configs/reid_benchmark.yaml`.

## Szybki start

```bash
cd system
conda activate mtmc_env

# 0) Wagi
python -m reid_eval.download_weights --models osnet
# FastReID / TransReID / PersonViT: najpierw eksport ONNX (patrz export_to_onnx.py)

# 1) Izolowany benchmark
python -m reid_eval.isolated_benchmark
# lub: python -m reid_eval.isolated_benchmark --models osnet --datasets mot17 wildtrack

# 2) GT WILDTRACK → MOT (automatycznie też w e2e)
python -m reid_eval.wildtrack_to_mot

# 3) End-to-end (YOLO × tracker × Re-ID)
python -m reid_eval.e2e_evaluation --smoke          # szybki test
python -m reid_eval.e2e_evaluation                  # pełny grid

# 4) Podsumowanie pod pracę
python -m reid_eval.summarize_results
```

## Zawężone B (appearance)

- Deep OC-SORT + Hybrid-SORT: wspólny `appearance_thresh` / `proximity_thresh` / `alpha_fixed_emb`
- Ten sam `BaseReIDExtractor` w SCT i GlobalTracker
- ByteTrack: motion-only baseline (`reid.extractor: none`)

## Wyniki

- `results/reid/reid_isolated_benchmark.csv`
- `results/reid/reid_e2e_tracking_results.csv`
- `results/reid/reid_summary.txt`
- `results/reid/embeddings/`, `results/reid/tracks/`, `results/reid/reid_eval.log`
