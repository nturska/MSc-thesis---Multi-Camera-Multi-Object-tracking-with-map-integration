# System śledzenia wieloobiektowego i reidentyfikacji w sieci kamer (MTMC)

Implementacja systemu śledzenia wieloobiektowego z wykorzystaniem wielu kamer
(_ang. Multi-Target Multi-Camera Tracking_ -- MTMC), zrealizowana w ramach pracy
dyplomowej. Repozytorium zawiera zarówno docelowy system śledzenia, jak i pełny
zestaw eksperymentów opisanych w pracy: dobór modelu detekcji i trackera
jednokamerowego (SCT), oraz ewaluację modułu reidentyfikacji (Re-ID).

> Wszystkie ustawienia domyślne w tym repozytorium (detektor, tracker SCT, ekstraktor
> Re-ID, progi) odpowiadają dokładnie konfiguracji opisanej jako finalna w pracy.
> Jeśli coś w kodzie i w treści pracy się rozjeżdża -- to błąd, zgłoś go / popraw.

## Spis treści

- [Architektura systemu](#architektura-systemu)
- [Wymagania i instalacja](#wymagania-i-instalacja)
- [Przygotowanie danych](#przygotowanie-danych)
- [Szybki start -- uruchomienie systemu](#szybki-start----uruchomienie-systemu)
- [Odtworzenie eksperymentów z pracy](#odtworzenie-eksperymentów-z-pracy)
  - [Etap 1: dobór detektora i trackera SCT](#etap-1-dobór-detektora-i-trackera-sct-rozdział-3)
  - [Etap 2: dobór i ewaluacja modułu Re-ID](#etap-2-dobór-i-ewaluacja-modułu-re-id-rozdział-3--6)
  - [Ewaluacja TrackEval](#ewaluacja-trackeval)
- [Testy jednostkowe](#testy-jednostkowe)
- [Struktura repozytorium](#struktura-repozytorium)
- [Konfiguracja](#konfiguracja)
- [Znane ograniczenia](#znane-ograniczenia)

## Architektura systemu

Potok przetwarzania jest rozdzielony na proces per kamera (detekcja YOLO → heurystyczna
walidacja detekcji względem maski ruchu MOG2 → lokalny tracker SCT → ekstrakcja cech
Re-ID → rzut na płaszczyznę BEV) oraz proces główny (`GlobalTracker`), łączący dane ze
wszystkich kamer w globalne tożsamości za pomocą macierzy kosztów i algorytmu
węgierskiego. Pełny opis architektury, wzory i uzasadnienie decyzji projektowych
znajdują się w pracy (rozdziały 4-5); ten plik dokumentuje wyłącznie **jak to
uruchomić**.

Kluczowe moduły:

| Moduł                 | Plik                                                       | Rola                                                                                                               |
| --------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Detekcja + walidacja  | `main.py`, `src/pom_fusion.py`                             | YOLO/RT-DETR + heurystyka spójności z maską MOG2                                                                   |
| Tracker lokalny (SCT) | `trackers/adapter.py`, `trackers/hybridsort/`              | Ujednolicony interfejs nad 6 trackerami (ByteTrack, BoT-SORT, Deep OC-SORT, Hybrid-SORT, BoostTrack++, TrackTrack) |
| Re-ID                 | `reid_eval/feature_extraction.py`, `src/reid_extractor.py` | Wspólny interfejs ekstraktora cech (domyślnie OSNet; ViT jako wsteczna kompatybilność)                             |
| Asocjacja globalna    | `src/global_tracker.py`                                    | Macierz kosztów (wygląd + BEV) + algorytm węgierski                                                                |
| Geometria / BEV       | `src/calibration.py`                                       | Kalibracja i macierz homografii (IPM)                                                                              |
| Ewaluacja             | `run_eval.py`, `TrackEval/` (zewnętrzne)                   | Metryki HOTA / MOTA / IDF1 w formacie MOT Challenge                                                                |

## Wymagania i instalacja

- Python 3.10
- GPU z NVIDIA CUDA (zalecane -- system automatycznie wybiera CUDA, gdy dostępne;
  działa też na CPU, znacznie wolniej)
- [Miniforge](https://github.com/conda-forge/miniforge) / conda

### Wariant A: conda (zalecany, odtwarza dokładne wersje pakietów)

```bash
conda env create -f environment.yml
conda activate mtmc_env
```

### Wariant B: pip

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Najpierw torch z odpowiednim buildem CUDA (patrz komentarz w requirements.txt),
# dopiero potem resztę zależności:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### TrackEval (wymagane do ewaluacji metryk)

TrackEval jest zewnętrznym narzędziem, dołączanym jako osobny katalog (nie submoduł
Git ze względu na licencję/rozmiar):

```bash
git clone https://github.com/JonathonLuiten/TrackEval.git
```

Wynikowy katalog `TrackEval/` musi leżeć w katalogu głównym repozytorium (obok
`main.py`). Bez niego działa tracking, ale nie działa `run.py eval` / `grid-search`
(bez `--skip-eval`) / `reid-e2e` (bez `--skip-eval`).

## Przygotowanie danych

```bash
# Wymaga tokenu Hugging Face w pliku .env: HF_TOKEN=hf_...
python run.py download-data
```

Pobiera MOT17 do `data/MOT17/` i WILDTRACK do `data/WILDTRACK/`. Struktura katalogów
jest opisana w `configs/experiment.yaml` (`datasets.mot17`, `datasets.wildtrack`).

Macierze homografii (do rzutowania BEV) są generowane automatycznie jako placeholder
(macierz jednostkowa) przy pierwszym uruchomieniu, jeśli nie istnieją. Do prawdziwej
kalibracji na realnym nagraniu:

```bash
python run.py calibrate   # edytuj ścieżki wejścia/wyjścia w src/calibration.py
```

## Szybki start -- uruchomienie systemu

Domyślna konfiguracja (`configs/experiment.yaml`) odpowiada finalnemu wariantowi
opisanemu w pracy: **YOLOv8m + Hybrid-SORT + OSNet**, próg detekcji `conf=0.05`.

```bash
# Pojedyncza sekwencja MOT17:
python run.py track --dataset mot17 --seq MOT17-02-FRCNN

# Wszystkie kamery WILDTRACK jednocześnie (właściwy scenariusz wielokamerowy):
python run.py track --dataset wildtrack

# Szybki test na pierwszych 30 klatkach (bez czekania na pełną sekwencję):
python run.py track --dataset mot17 --seq MOT17-02-FRCNN --max-frames 30
```

Ekstraktor Re-ID wymaga wcześniejszego pobrania wag (patrz niżej,
`reid-download-weights`) -- bez nich `run.py track` zgłosi czytelny błąd
`FileNotFoundError` ze wskazówką, co uruchomić.

Wyniki (format MOT Challenge) trafiają do `results/{tracker_name}/data/*.txt`, gdzie
`tracker_name` to `experiment.tracker_name` z configu.

## Odtworzenie eksperymentów z pracy

### Etap 1: dobór detektora i trackera SCT (rozdział 3)

Metodologia opisana w pracy: 5 detektorów × 6 trackerów × 2 sekwencje MOT17 × 3 progi
detekcji (`conf ∈ {0.05, 0.10, 0.25}`), z wyborem -- dla każdej pary detektor+tracker
-- progu dającego najwyższe HOTA.

```bash
# Smoke test (1 model, 1 tracker, 30 klatek) -- odpal to najpierw:
python run.py grid-search --smoke

# Pełny grid search dla wszystkich trzech progów (długo, godziny na GPU):
python run.py grid-search --conf-values 0.05 0.10 0.25

# Wyniki per próg lądują w:
#   results-model-tracker/experiments_summary-0.05.csv
#   results-model-tracker/experiments_summary-0.1.csv
#   results-model-tracker/experiments_summary-0.25.csv

# Połączenie trzech progów w tabelę "optymalny próg per kombinacja"
# (dokładnie tabela z rozdziału 3 pracy):
python run.py select-threshold
```

`select-threshold` zapisuje `results-model-tracker/optimal_tracker_detector_hota.csv`
oraz gotowy fragment LaTeX (`.tex`) do wklejenia w pracy.

> **Uwaga metodologiczna** (opisana też w pracy): w samym gridzie Etapu 1 próg jest
> dobierany na MOT17-02 + MOT17-04. Do **uczciwego raportowania** końcowych metryk
> użyj holdoutu poniżej (`mot17-holdout`): parametry zamrażasz na VAL (02/04), a
> HOTA/MOTA/IDF1 liczysz wyłącznie na lokalnym TEST (05/09/10/11/13).

> **Uwaga techniczna**: `experiments_summary-{conf}.csv` są dopisywane (append), nie
> nadpisywane. Przed ponownym uruchomieniem tego samego progu usuń odpowiedni plik,
> inaczej wyniki się zdublują.

### Holdout MOT17 (VAL → freeze → lokalny TEST)

Oficjalny split `MOT17/test` nie ma publicznego GT, więc holdout robimy wewnątrz
`data/MOT17/train`:

| Rola | Sekwencje |
|------|-----------|
| VAL (dobór hiperparametrów, poza skryptem) | `MOT17-02-FRCNN`, `MOT17-04-FRCNN` |
| TEST (raportowane COMBINED) | `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, `MOT17-10-FRCNN`, `MOT17-11-FRCNN`, `MOT17-13-FRCNN` |

Zamrożone domyślnie: `detection.conf=0.05`, `iou_threshold=0.30` (Hybrid-SORT /
BoostTrack++). Skrypt **nie** tunuje nic na TEST.

```bash
# Pełny holdout (tracking 5 sekwencji + jedno TrackEval COMBINED):
python run.py mot17-holdout --tracker Hybrid-SORT --model yolov8m.pt

# Tylko ewaluacja, gdy .txt już leżą w results/holdout__*/data/:
python run.py mot17-holdout --tracker Hybrid-SORT --model yolov8m.pt --skip-track

# Smoke (plan bez uruchamiania):
python run.py mot17-holdout --dry-run
```

Struktura wyników (TrackEval z `--SKIP_SPLIT_FOL True`):

```text
results/holdout__yolov8m__Hybrid-SORT/
  holdout_config.yaml          # kopia YAML z zamrożonymi progami (nie mutuje experiment.yaml)
  holdout_test_summary.csv     # HOTA / MOTA / IDF1 COMBINED
  data/
    MOT17-05-FRCNN.txt
    MOT17-09-FRCNN.txt
    MOT17-10-FRCNN.txt
    MOT17-11-FRCNN.txt
    MOT17-13-FRCNN.txt
  pedestrian_summary.txt       # generuje TrackEval
  pedestrian_detailed.csv
```

GT musi być dostępne pod `data/MOT17/train/{seq}/gt/gt.txt` (ten sam split `train`
co dla VAL). Jedno wywołanie TrackEval obejmuje **wszystkie** pięć sekwencji naraz —
inaczej wiersz COMBINED jest niepoprawny.
### Etap 2: dobór i ewaluacja modułu Re-ID (rozdział 3 / 6)

Na podstawie Etapu 1 do dalszych testów wybrano **Hybrid-SORT** i **Deep OC-SORT**.

**Ablacja Re-ID (Tabela 4 — poprawna metodologia):** porównanie w obrębie tego samego
trackera, z wyłączonym (`--reid none`) vs włączonym (`--reid osnet`) ekstraktorem.
Hiperparametry detektora/trackera są zamrożone; jedyna zmienna to aktywacja Re-ID.
Sekwencje = lokalny TEST holdoutu (05/09/10/11/13), nie VAL używany do strojenia.

```bash
# 1. Wagi ekstraktora (domyślnie tylko OSNet -- jedyny w pełni zautomatyzowany backend;
#    FastReID/TransReID/PersonViT wymagają ręcznego eksportu do ONNX, patrz
#    reid_eval/export_to_onnx.py):
python run.py reid-download-weights --models osnet

# 2. Izolowany benchmark ekstraktora (Rank-1 / mAP, niezależnie od trackera):
python run.py reid-isolated --models osnet --datasets mot17

# 3. Ablacja Re-ID → results/reid_ablation/reid_ablation_results.csv
#    (Hybrid-SORT × none/osnet + Deep_OC-SORT × none/osnet, TrackEval COMBINED):
python run.py reid-ablation
python run.py reid-ablation --smoke          # 1 sekwencja, 30 klatek
python run.py track --dataset mot17 --seq MOT17-05-FRCNN --reid none   # ręcznie
python run.py track --dataset mot17 --seq MOT17-05-FRCNN --reid osnet

# 4. Smoke test starszego e2e (ByteTrack vs Hybrid/Deep+OSNet — NIE jest to ablacja):
python run.py reid-e2e --smoke

# 5. Pełny test end-to-end (legacy porównanie między trackerami):
python run.py reid-e2e

# 6. Czytelna tabela porównawcza z reid-e2e:
python run.py reid-comparison-table
```

Wyniki ablacji:

```text
results/reid_ablation/reid_ablation_results.csv
results/ablation__Hybrid-SORT__none/data/*.txt
results/ablation__Hybrid-SORT__osnet/data/*.txt
results/ablation__Deep_OC-SORT__none/data/*.txt
results/ablation__Deep_OC-SORT__osnet/data/*.txt
```

Przy `--reid none`: SCT bez appearance-gate, `GlobalTracker(motion_only=True)` —
koszt wizualny (Re-ID) jest całkowicie pomijany; asocjacja globalna tylko przestrzenna (BEV).

Zakres testowanych trackerów/ekstraktorów kontroluje `configs/reid_benchmark.yaml`
(`e2e.trackers_with_reid`, `e2e.reid_extractors`, `e2e.baseline`) -- domyślnie
zawężony do konfiguracji faktycznie opisanej w pracy (OSNet, bez FastReID/TransReID/
PersonViT).

`reid-comparison-table` wymaga, żeby ewaluacja TrackEval dla każdej kombinacji objęła
**obie** sekwencje MOT17 naraz (patrz `run.py eval --seq MOT17-02-FRCNN
MOT17-04-FRCNN --tracker-name <folder>`) -- w przeciwnym razie wiersz `COMBINED` w
wynikach odpowiada tylko jednej, ostatnio ewaluowanej sekwencji. `reid-e2e` robi to
poprawnie automatycznie; ręczne odpalanie `run.py eval` per sekwencja wymaga
świadomego przeewaluowania obu naraz na końcu.

### Ewaluacja TrackEval

```bash
python run.py eval --dataset mot17 --seq MOT17-02-FRCNN MOT17-04-FRCNN \
    --tracker-name MGR_Tracker
```

Wymaga uprzednio wygenerowanych wyników trackingu (`run.py track`) dla wskazanego
`tracker-name` i sekwencji.

## Testy jednostkowe

```bash
python run.py test
```

Obejmują m.in. logikę heurystycznej walidacji detekcji względem maski MOG2
(`src/pom_fusion.py`) i integrację z `GlobalTracker`.

## Struktura repozytorium

```
.
├── run.py                        # program wiodący -- pojedynczy punkt wejścia
├── main.py                       # główny potok śledzenia (SCT -> Re-ID -> GlobalTracker)
├── run_eval.py                   # wrapper TrackEval
├── run_grid_experiments.py       # Etap 1: grid search detektor x tracker x conf
├── run_mot17_holdout_eval.py     # Holdout VAL/TEST na MOT17/train + TrackEval COMBINED
├── run_reid_ablation.py          # Ablacja Re-ID (Tabela 4): Hybrid/Deep × none/osnet
├── run_mot_challenge_compat.py   # patch NumPy dla TrackEval
├── summarize_reid_results.py     # tabela porównawcza wyników Re-ID (Etap 2)
├── configs/
│   ├── experiment.yaml           # główny config (detektor, tracker, Re-ID, progi)
│   └── reid_benchmark.yaml       # config Etapu 1 (izolowany) i 2 (e2e) testów Re-ID
├── src/                          # detekcja, kalibracja, walidacja MOG2, GlobalTracker
├── trackers/                     # adapter SCT + lokalne implementacje (Hybrid-SORT, BoostTrack++)
├── reid_eval/                    # benchmark i integracja modeli Re-ID
├── results-model-tracker/        # wyniki Etapu 1 (CSV) + select_optimal_threshold.py
├── results/                      # wyniki trackingu i TrackEval (generowane)
├── data/                         # zbiory danych (generowane, pobierane skryptem)
├── tests/                        # testy jednostkowe (pytest)
└── TrackEval/                    # zewnętrzne narzędzie ewaluacyjne (git clone, patrz wyżej)
```

## Konfiguracja

- **`configs/experiment.yaml`** -- główny config systemu: model detekcji, próg `conf`,
  wybrany tracker SCT (`sct_tracker.name`), progi asocjacji per tracker, ekstraktor
  Re-ID (`reid.extractor`), progi modułu walidacji MOG2 (`motion_validation`), progi
  asocjacji globalnej (`global_tracker`), zbiory danych.
- **`configs/reid_benchmark.yaml`** -- config testów Etapu 1/2 Re-ID: lista modeli,
  ścieżki do wag, zakres testowanych kombinacji tracker×ekstraktor w e2e.

Pełny opis znaczenia poszczególnych parametrów -- patrz komentarze w plikach YAML oraz
rozdziały 3-5 pracy.

## Znane ograniczenia

(Opisane też szczegółowo w pracy -- wymienione tu dla przejrzystości repozytorium.)

- Moduł nazwany w kodzie `pom_fusion.py` **nie jest** pełnym probabilistycznym POM
  (Fleuret i in.) -- to uproszczona, jednokamerowa heurystyka porównania masek
  YOLO/MOG2, wpływająca na `conf` detekcji i koszt wizualny w `GlobalTracker`, nie na
  współrzędne rzutu BEV.
- Grid Etapu 1 nadal tunuje `conf` na MOT17-02/04; do raportowania bez przecieku
  walidacji użyj `run.py mot17-holdout` (lokalny TEST 05/09/10/11/13).
- Tylko backend OSNet jest w pełni zautomatyzowany (natywny PyTorch + pobieranie wag
  z Hugging Face). FastReID / TransReID / PersonViT wymagają ręcznego eksportu do
  ONNX w osobnym środowisku -- patrz `reid_eval/export_to_onnx.py`.
- Ewaluacja TrackEval dla WILDTRACK wymaga konwersji adnotacji do formatu MOT
  (`run.py reid-wildtrack-to-mot`) i nie była tak dokładnie testowana jak ścieżka
  MOT17.

## Licencja

Patrz [LICENSE](LICENSE).

## Powiązana praca

Repozytorium towarzyszy pracy dyplomowej _[tytuł pracy]_, [Uczelnia], [rok].
Wyniki, wzory i uzasadnienie decyzji projektowych -- patrz treść pracy, rozdziały 3-6.
