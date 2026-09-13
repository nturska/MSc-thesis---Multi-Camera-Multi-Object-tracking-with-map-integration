"""Eksport modeli Re-ID do ONNX — uruchamiać w osobnych środowiskach (nie w mtmc_env z YOLO).

## FastReID (env-fastreid)
```bash
conda create -n env-fastreid python=3.8 -y && conda activate env-fastreid
pip install torch torchvision yacs gdown onnx onnxruntime
git clone https://github.com/JDAI-CV/fast-reid.git
# pobierz msmt_sbs_R50-ibn.pth (patrz reid_benchmark.yaml source_url)
# uruchom oficjalny eksport demo / tools — zapisz jako:
#   system/models/reid/fastreid_sbs_r50_ibn_msmt17.onnx
```

## TransReID / PersonViT (env-transreid)
```bash
conda create -n env-transreid python=3.8 -y && conda activate env-transreid
pip install torch==1.13.1 torchvision timm==0.4.12 yacs onnx
# sklonuj damo-cv/TransReID lub hustvl/PersonViT
# załaduj checkpoint (PersonViT: HF lakeAGI/PersonViTReID)
# wyeksportuj forward do ONNX z wejściem [1,3,256,128]
# TransReID → system/models/reid/transreid_vit_base.onnx
# PersonViT → system/models/reid/personvit_msmt_vits.onnx
```

SIE (TransReID): przy eksporcie ustaw cam_label=0 lub wyłącz SIE, aby uniknąć
zależności od liczby kamer Market1501.

Po eksporcie:
```bash
python -m reid_eval.download_weights --models fastreid transreid personvit
# uzupełni sha256 dla .pth; ONNX weryfikuj lokalnie
```
"""

from __future__ import annotations

# Ten plik jest dokumentacją wykonywalną jako moduł pomocy.
if __name__ == "__main__":
    print(__doc__)
