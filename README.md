# BR-RoadDefects-GoPro: code

Code for two papers on automatic pavement condition scoring from action-camera
video on Brazilian highways:

- **Dataset descriptor** (submitted to *Scientific Data*): *A dataset of annotated
  action-camera images of potholes, patches and cracking on Brazilian highways.*
- **Method paper** (submitted to *Transportation Research Record*): *How Much
  Annotation Does Automatic Road Condition Scoring Need? A Compact Action-Camera
  Dataset and Kilometer-Level Validation of the Brazilian Maintenance Condition Index.*

The dataset itself (8,000 training images, 1,000 validation images and the
6,907-image test set, with COCO and YOLO annotations) is published on Zenodo
under CC BY 4.0. This repository contains the code used to build it, train and
evaluate the models, and compute the Maintenance Condition Index (ICM, DNIT
Resolution 6/2025-DIR) per kilometer. It is research code by the authors and
is not the software operated by the highway concession.

Code comments and docstrings are in Portuguese.

## Layout

| Path | Contents |
|---|---|
| `icm/index.py` | ICM / pavement index (IP) per 1-km segment, following Resolution 6/2025-DIR, Annex I |
| `icm/faixa.py` | Counting band: flat-road geometry that counts each object in exactly one frame (frames every 5 m) |
| `icm/ensemble_det.py` | Detector ensemble: YOLO26 s + YOLO26 m + RF-DETR Medium, horizontal-flip TTA, weighted box fusion |
| `icm/avalia_det.py` | Framework-independent detection evaluation (AP50, F1) |
| `icm/gopro.py` | Reads the GPS track (GPMF telemetry) embedded in GoPro MP4 files |
| `dataset_tools/evaluate.py` | Official evaluation script of the dataset (NumPy only) |
| `configs/` | Classes, ICM thresholds, counting-band and lane-mask settings |
| `tests/` | Tests of the ICM computation against the resolution |

### Scripts, by paper section

**Dataset construction (Scientific Data)**
- `build_dataset_paper.py`: split by recording (75/10/15), nested training subsets
- `checa_sobreposicao.py`: near-duplicate removal (difference hash)
- `exporta_dataset_dib.py`, `finaliza_dib.py`: export of the public package (COCO + YOLO)
- `anonimiza_dib.py`: face and licence-plate blurring
- `classifica_urbano_dib.py`: urban / night frame flags (CLIP zero-shot)
- `fig_dib.py`, `baseline_dib.py`, `baseline_trinca_dib.py`: figures and baselines on the public package
- `amostra_concordancia.py`, `concordancia.py`, `concordancia_modelo.py`: blind re-annotation sample and inter-annotator agreement (kappa, PABAK, object-level F1, cluster bootstrap)

**Learning curve and ensemble (TRR)**
- `curva_aprendizado.py`, `fig_curva.py`: learning curve on nested subsets
- `prepara_rfdetr.py`, `train_rfdetr.py`: RF-DETR training
- `prediz.py`, `ensemble.py`, `tabela_ensemble.py`, `bootstrap_ensemble.py`: cached predictions, WBF fusion, ensemble table and bootstrap CI

**Kilometer-level validation (TRR)**
- `prediz_validacao.py`, `prediz_trinca_seg.py`, `preds_validacao_paper.py`: predictions on the kilometer-level test frames
- `piso_trinca.py`: crack-area noise floor from crack-free frames
- `avalia_icm_validacao.py`, `metricas_artigo.py`: per-km index, bootstrap over recordings, figures

**Video processing**
- `run_icm.py`, `video_ensemble.py`: ICM per kilometer from GoPro video with GPS

Some scripts read the internal (non-public) annotation exports and are
included to document how the released data were produced; the evaluation and
baseline scripts run on the public package alone.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests   # optional, needs pytest
```

Scripts expect the dataset under `data/dib/BR-RoadDefects-GoPro-v1/` and write
results to `runs/`.

## Evaluating your own detector on the dataset

```bash
python dataset_tools/evaluate.py --labels data/dib/BR-RoadDefects-GoPro-v1/labels/test \
    --preds my_predictions/ \
    [--val-labels .../labels/val --val-preds my_val_predictions/]
```

## License

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0 (see the Zenodo record).
