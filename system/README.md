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
Re-ID → rzut na płaszczyznę BEV) oraz proces główny, który składa klatki ze wszystkich
kamer i łączy tracklety SCT w globalne tożsamości (`src/mtmc_association.py`, macierz
kosztów i algorytm węgierski). Pełny opis architektury, wzory i uzasadnienie decyzji projektowych
znajdują się w pracy (rozdziały 4-5); ten plik dokumentuje wyłącznie **jak to
uruchomić**.

Kluczowe moduły:

| Moduł                 | Plik                                                       | Rola                                                                                                               |
| --------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Detekcja + walidacja  | `main.py`, `src/pom_fusion.py`                             | YOLO/RT-DETR + heurystyka spójności z maską MOG2                                                                   |
| Tracker lokalny (SCT) | `trackers/adapter.py`, `trackers/hybridsort/`              | Ujednolicony interfejs nad 6 trackerami (ByteTrack, BoT-SORT, Deep OC-SORT, Hybrid-SORT, BoostTrack++, TrackTrack) |
| Re-ID                 | `reid_eval/feature_extraction.py`, `src/reid_extractor.py` | Wspólny interfejs ekstraktora cech (domyślnie OSNet; ViT jako wsteczna kompatybilność)                             |
| Asocjacja globalna    | `src/mtmc_association.py`                                  | Tracklety SCT → Global ID; tryby `none` / `reid` / `bev` / `reid_bev`                                              |
| Geometria / BEV       | `src/wildtrack_geometry.py`, `src/calibration.py`          | Homografie obraz → plan terenu z kalibracji WILDTRACK; kalibracja interaktywna                                     |
| Ewaluacja MTMC        | `src/mtmc_eval.py`, `run_mtmc_ablation.py`                 | IDF1/HOTA wielokamerowe, przejścia między kamerami, ablacja Re-ID / BEV                                            |
| Ewaluacja             | `run_eval.py`, `TrackEval/` (zewnętrzne)                   | Metryki HOTA / MOTA / IDF1 w formacie MOT Challenge                                                                |

## Wymagania i instalacja

- Python 3.10
- GPU z NVIDIA CUDA (zalecane -- system automatycznie wybiera CUDA, gdy dostępne;
  działa też na CPU, znacznie wolniej)
- [Miniforge](https://github.com/conda-forge/miniforge) / conda
- Wersje użyte w eksperymentach z pracy: **PyTorch 2.14.0**, **Ultralytics 8.4.145**
  (oraz `torchvision==0.29.0`); te same piny są w `environment.yml` i `requirements.txt`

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
# dopiero potem resztę zależności. Dla CUDA 13.0 (jak w pracy):
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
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
opisanemu w pracy: **YOLOv8m + TrackTrack + OSNet**, próg detekcji `conf=0.05`.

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

Wszystkie eksperymenty MOT17 korzystają wyłącznie ze splitu `train` (oficjalny `test`
nie ma publicznego GT). Podział sekwencji, siatka strojenia i reguła wyboru są zapisane
w jednym miejscu: **`configs/protocol.yaml`**.

| Zbiór | Sekwencje | Do czego |
|-------|-----------|----------|
| strojenie (`tuning`) | MOT17-02, -04, -05, -09 | wybór detektora, trackera, `conf`, ablacja Re-ID |
| ewaluacja końcowa (`final_eval`) | MOT17-10, -11, -13 | jednokrotny pomiar zamrożonej konfiguracji |

Sufiks `-FRCNN` wybiera tylko katalog — publiczne detekcje (`det.txt`) nie są używane;
detekcje pochodzą z wag COCO Ultralytics.

### Przepływ

```text
check-data → tune → reid-ablation → select-config → (git commit) → final-eval
  dane        siatka   ten sam tracker   ranking na       zapis       jednokrotnie,
  kompletne?  na 02-09  none vs OSNet     strojeniu +      stanu       tylko 10/11/13
                                          zamrożenie
```

```bash
# 0. Dane i wagi (pełne 7 sekwencji w data/MOT17/train/, OSNet)
python run.py download-data
python run.py reid-download-weights --models osnet
python run.py check-data                      # musi wypisać "Dane kompletne"

# 1. Strojenie: model × tracker × conf (Re-ID = OSNet; ByteTrack zawsze bez Re-ID)
python run.py tune --dry-run                  # lista konfiguracji
python run.py tune --smoke                    # 1 konfiguracja z Re-ID, 30 klatek MOT17-02
python run.py tune                            # pełna siatka (wznawialna)
python run.py tune --trackers Hybrid-SORT --models yolov8m.pt   # wycinek siatki

# 2. Ablacja Re-ID na zbiorze strojenia: najlepsza konfiguracja danego trackera
#    uruchomiona drugi raz z reid=none (wszystko inne identyczne)
python run.py reid-ablation
python run.py reid-ablation --model yolov8m.pt --conf 0.05      # stała para zamiast najlepszej

# 3. Wybór i zamrożenie (czyta wyłącznie wyniki zbioru strojenia)
python run.py select-config
git add configs/frozen results/tuning && git commit -m "Zamrożenie konfiguracji"

# 4. Ewaluacja końcowa (raz) + bliźniak z przełączonym Re-ID
python run.py final-eval --dry-run
python run.py final-eval --smoke --reid-ablation     # bez blokady, 30 klatek MOT17-10
python run.py final-eval --reid-ablation
```

### Co powstaje

```text
results/tuning/
  per_sequence.csv        # każdy przebieg: wiersz na sekwencję + COMBINED, sha configu,
                          # commit git, czasy det/SCT/Re-ID na klatkę
  tuning_ranking.csv      # ranking wszystkich kompletnych kandydatów (średnia HOTA po sekwencjach)
  tuning_table.tex        # tab:strojenie_detektor_tracker (najlepszy conf per para)
  reid_ablation.csv/.tex  # tab:reid_ablacja_strojenie (none vs OSNet, delta)
results/tune__<model>__<tracker>__conf<c>__reid-<r>__<sha8>/
  run_config.yaml         # dokładna konfiguracja przebiegu
  data/*.txt, timing/*.json, pedestrian_detailed.csv
configs/frozen/frozen_config.yaml   # zwycięzca + pochodzenie (commit, sha protokołu, wersje, wagi)
results/final/<frozen_id>/
  manifest.json           # blokada: status completed => ponowne uruchomienie odmówi
  per_sequence.csv, final_table.tex (tab:wyniki_koncowe)
  reid_ablation.csv/.tex  # tab:reid_ablacja_koncowa (z --reid-ablation)
```

### Zabezpieczenia przed przeciekiem

- `tune` i `reid-ablation` mogą uruchamiać tylko sekwencje zbioru strojenia;
  `final-eval` — tylko zbioru końcowego i tylko z zamrożoną konfiguracją.
- `select-config` odrzuca wyniki zawierające sekwencje spoza strojenia i wybiera
  spośród **wszystkich** kompletnych kandydatów (remis: IDF1, potem niższy `conf`).
- Zamrożenia nie da się nadpisać bez `--force --reason`; ręczna edycja
  `frozen_config.yaml` lub zmiana `protocol.yaml` po zamrożeniu blokuje `final-eval`.
- `final-eval` odmawia przy niezatwierdzonych zmianach w kodzie (`--allow-dirty`
  odnotowuje to w manifeście) i przy powtórzeniu zakończonej ewaluacji.

### ID w wynikach MOT17

MOT17 to jedna kamera, więc do plików wynikowych trafiają ID lokalnego trackera SCT
(`datasets.mot17.output_ids: sct`). Asocjacja globalna jest używana tylko
przy wielu kamerach (`datasets.wildtrack.output_ids: global`). Przy `sct` koszt Re-ID
mieści się w czasie SCT (`sct_ms_per_frame`), a `reid_ms_per_frame` jest bliskie zera.

### Archiwizacja wyników

Skrypty odmówią pracy, jeśli `results/tuning/per_sequence.csv` zawiera przebiegi
policzone w innym trybie ID. Stare wyniki przenieś do archiwum (z katalogu `system/`):

```bash
ARCH=results/archive/2026-10-29_global-ids
mkdir -p "$ARCH"
mv results/tune__* results/final__* results/tuning results/final "$ARCH"/
mv configs/frozen/frozen_config.yaml "$ARCH"/
echo "ID z GlobalTracker zamiast SCT; OSNet nie trafiał do trackerów Ultralytics" > "$ARCH/REASON.txt"
git add -A results configs/frozen && git commit -m "Archiwizacja wyników z ID GlobalTracker"
```

### Ablacja Re-ID

Wpływ Re-ID mierzymy wyłącznie jako różnicę **tego samego** trackera z tymi samymi
parametrami (detektor, `conf`, progi) bez Re-ID i z OSNet. Para jest ważna tylko, gdy
odciski konfiguracji bez sekcji `reid` są identyczne (`config_sha_no_reid`) — skrypty
to sprawdzają. Przy `reid: none` SCT działa bez cech wyglądu. Porównanie różnych trackerów (`reid-e2e`) **nie** jest ablacją.

Uwaga: w Hybrid-SORT progi 0.05 i 0.10 są równoważne (wewnętrzny `track_low_thresh=0.1`).

### Ablacja systemu wielokamerowego (WILDTRACK)

Cel: pokazać utrzymanie Global ID przy przejściu osoby między kamerami i wpływ mapy
(BEV) oraz Re-ID. Detektor, tracker SCT i OSNet pochodzą z `configs/frozen/frozen_config.yaml`
i są takie same we wszystkich wariantach; zmienia się wyłącznie asocjacja globalna:

| Wariant    | Koszt asocjacji trackletów                          |
| ---------- | --------------------------------------------------- |
| `none`     | brak — każdy tracklet SCT dostaje nowe Global ID    |
| `reid`     | odległość kosinusowa cech OSNet (bez położenia)     |
| `bev`      | odległość na planie terenu [cm] (bez wyglądu)       |
| `reid_bev` | wygląd, dopuszczalne tylko pary blisko na planie    |

```bash
python run.py wildtrack-calibrate          # homografie z oficjalnej kalibracji + błąd rzutu GT
python run.py mtmc-ablation all --smoke 6  # szybki test całego przepływu (results/mtmc/smoke)
python run.py mtmc-ablation extract        # GPU: detekcja + SCT + cechy dla klatek 1-200 i 201-400
python run.py mtmc-ablation tune           # siatka progów na klatkach 1-200 → tuning/selected.yaml
python run.py mtmc-ablation final-eval     # jednokrotnie na klatkach 201-400 → final/results.csv
```

`extract` zapisuje strumień trackletów (`results/mtmc/cache/<zakres>/observations.pkl`,
skrót SHA-256 w `manifest.json`); `tune` i `final-eval` tylko go odtwarzają, więc
wszystkie warianty mają identyczne wejście. Metryki: `MTMC_*` — TrackEval na wszystkich
kamerach złożonych w jedną sekwencję (jedno przypisanie ID dla całego systemu);
`SCT_*` — per kamera; `handover_acc` — odsetek wejść osoby do kolejnej kamery z tym
samym Global ID; `cross_cam_consistency` — zgodność Global ID tej samej osoby
widzianej jednocześnie w dwóch kamerach; `ids_per_person` — średnia liczba Global ID
na osobę (ideał 1). Ramki, których rzut wypada poza obszarem adnotacji WILDTRACK,
są odrzucane we wszystkich wariantach. Powtórzenie `final-eval` wymaga `--force --reason`.

### Narzędzia archiwalne

`grid-search`, `select-threshold`, `reid-e2e`, `reid-comparison-table` pochodzą ze
starszego protokołu (wybór i raportowanie na MOT17-02/04). Ich wyniki nie są wynikami
końcowymi. Izolowany benchmark ekstraktora (`reid-isolated`, Rank-1/mAP) pozostaje
aktualny.

### Ewaluacja TrackEval

```bash
python run.py eval --dataset mot17 --seq MOT17-02-FRCNN MOT17-04-FRCNN \
    --tracker-name MGR_Tracker
```

Wymaga uprzednio wygenerowanych wyników trackingu (`run.py track`) dla wskazanego
`tracker-name` i sekwencji.

## Testy jednostkowe

```bash
python run.py test                              # wszystkie (bez GPU i bez danych)
python run.py test -k "protocol or selection or freeze or experiment_runner"
```

Obejmują m.in. logikę heurystycznej walidacji detekcji względem maski MOG2
(`src/pom_fusion.py`), asocjację globalną i miary MTMC (`tests/test_mtmc.py`) oraz protokół eksperymentów:
rozłączność zbiorów, blokadę sekwencji spoza zbioru, regułę wyboru i remisy,
parowanie ablacji Re-ID, integralność zamrożenia i blokadę ewaluacji końcowej.

## Struktura repozytorium

```
.
├── run.py                        # program wiodący -- pojedynczy punkt wejścia
├── main.py                       # główny potok śledzenia (SCT -> Re-ID -> asocjacja globalna)
├── run_eval.py                   # wrapper TrackEval
├── run_tuning.py                 # strojenie: model x tracker x conf (zbiór strojenia)
├── run_reid_ablation.py          # ablacja Re-ID: ten sam tracker, none vs OSNet
├── select_config.py              # ranking na zbiorze strojenia + zamrożenie
├── run_final_eval.py             # jednokrotna ewaluacja zamrożonej konfiguracji
├── run_mtmc_ablation.py          # ablacja systemu wielokamerowego (WILDTRACK)
├── run_grid_experiments.py       # archiwalny grid na MOT17-02/04
├── run_mot_challenge_compat.py   # patch NumPy dla TrackEval
├── summarize_reid_results.py     # tabela porównawcza wyników Re-ID (Etap 2)
├── configs/
│   ├── experiment.yaml           # główny config (detektor, tracker, Re-ID, progi)
│   ├── protocol.yaml             # podział sekwencji, siatka strojenia, reguła wyboru
│   ├── mtmc_protocol.yaml        # ablacja MTMC: zakresy klatek, ROI, siatka progów
│   ├── frozen/                   # zamrożona konfiguracja (generowana przez select-config)
│   └── reid_benchmark.yaml       # config Etapu 1 (izolowany) i 2 (e2e) testów Re-ID
├── src/                          # detekcja, kalibracja, walidacja MOG2, asocjacja i ewaluacja MTMC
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
  Re-ID (`reid.extractor`), progi modułu walidacji MOG2 (`motion_validation`), zbiory
  danych. Sekcja `global_tracker` nie jest już używana (pozostawiona, by nie zmieniać
  odcisków konfiguracji MOT17); asocjację globalną konfiguruje sekcja `mtmc`
  (`association`, `params`), którą dla ablacji wypełnia `run_mtmc_ablation.py`.
- **`configs/mtmc_protocol.yaml`** -- protokół ablacji MTMC.
- **`configs/reid_benchmark.yaml`** -- config testów Etapu 1/2 Re-ID: lista modeli,
  ścieżki do wag, zakres testowanych kombinacji tracker×ekstraktor w e2e.

Pełny opis znaczenia poszczególnych parametrów -- patrz komentarze w plikach YAML oraz
rozdziały 3-5 pracy.

## Znane ograniczenia

(Opisane też szczegółowo w pracy -- wymienione tu dla przejrzystości repozytorium.)

- Moduł nazwany w kodzie `pom_fusion.py` **nie jest** pełnym probabilistycznym POM
  (Fleuret i in.) -- to uproszczona, jednokamerowa heurystyka porównania masek
  YOLO/MOG2, wpływająca na `conf` detekcji (opcjonalnie też na koszt wyglądu w asocjacji
  globalnej, `use_motion_penalty`; w ablacji MTMC wyłączone), nie na
  współrzędne rzutu BEV.
- Archiwalny `grid-search` tunuje `conf` na MOT17-02/04; wyniki do pracy pochodzą z
  protokołu `tune → select-config → final-eval` (`configs/protocol.yaml`).
- Zbiór końcowy to tylko 3 sekwencje MOT17 — wynik jest szacunkiem na tej próbie,
  nie wynikiem oficjalnego benchmarku MOTChallenge.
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
