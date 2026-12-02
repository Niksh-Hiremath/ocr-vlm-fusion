# Indic OCR–VLM Fusion

This repository contains the code for a source-image-disjoint OCR fusion
experiment on multilingual Bharat Scene Text Dataset word crops. It compares
three OCR readers, prediction-level voting, learned OCR-candidate selection,
and selective Qwen3-VL correction.

## Results

The completed evaluation used 12 languages. Text was normalized with Unicode
NFC and whitespace normalization before scoring.

| System | Exact word match | Pooled CRR | Qwen call rate |
| --- | ---: | ---: | ---: |
| IndicPhotoOCR | 51.67% | 70.73% | 0% |
| Qwen3-VL, image only | 46.67% | 67.69% | 100% |
| Four-reader edit consensus | 55.17% | 73.30% | 100% |
| Logistic OCR selector | 53.33% | 71.87% | 0% |
| Rich OCR context, frozen 25% policy | 56.17% | 76.89% | 31.83% |
| Rich OCR context, frozen 50% policy | 58.50% | 78.22% | 80.67% |

The complete compact summary, including the other voting methods and language
coverage, is in [`results/final_results.json`](results/final_results.json).

## Repository layout

```text
src/
  prepare_bstd.py                Build source-disjoint BSTD manifests
  run_indicphotoocr.py           Cache IndicPhotoOCR predictions
  run_tesseract_scene.py         Cache Tesseract predictions
  run_easyocr_scene.py           Cache EasyOCR predictions
  run_qwen_scene.py              Run image-only or OCR-assisted Qwen
  run_qwen_rich_context.py       Run multi-OCR Qwen arbitration
  ensemble_voting.py             Evaluate fixed prediction-level voting
  train_stage2_selectors.py      Train logistic or boosted OCR selectors
  run_gemma_embedding_voters.py  Run Gemma embedding ablations
  train_ocr_confidence.py        Train OCR correctness features
  train_vlm_gain_gate.py         Train a selective VLM gate
  evaluate_frozen_router.py      Evaluate a frozen OCR/VLM policy
  evaluate_stage3b.py            Evaluate frozen rich-context policies
  score.py                       Score cached predictions
  select_router_*.py             Freeze balanced router subsets
results/
  final_results.json             Completed holdout summary
requirements.txt
README.md
```

## Setup

Create an environment and install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The runners also require external components that are not vendored here:

- the BSTD Recognition images and annotations;
- the official `IndicPhotoOCR` package and its downloaded recognition weights;
- a system Tesseract installation with the required Indic language data;
- EasyOCR and Hugging Face model access for the EasyOCR, Gemma, and Qwen runs.

Keep all downloaded weights and generated outputs outside the repository.

## Reproduce the pipeline

Build manifests from a local BSTD Recognition directory. This writes four
JSONL manifests and preserves source-scene separation:

```bash
python src/prepare_bstd.py \
  --recognition-root /path/to/Recognition \
  --out-dir /path/to/manifests
```

Run the OCR readers and Qwen against the generated manifests, then pass their
JSONL outputs to the evaluation scripts. Every runner documents its arguments
with `--help`; the main order is:

1. Generate manifests with `prepare_bstd.py`.
2. Cache OCR and Qwen predictions with the `run_*.py` scripts.
3. Evaluate fixed voting with `ensemble_voting.py`.
4. Train OCR selectors with `train_stage2_selectors.py`.
5. Run `run_qwen_rich_context.py` and evaluate its frozen policies with
   `evaluate_stage3b.py`.
6. Score any individual prediction cache with `score.py`.

Example scoring command:

```bash
python src/score.py \
  --manifest /path/to/manifests/fusion_test.jsonl \
  --predictions /path/to/predictions.jsonl
```

References are used for training labels and evaluation only. Inference-time
selectors use OCR strings, confidence metadata, image properties, and model
agreement—not the reference transcription.

## Scope

This is the scene-word OCR fusion submission. MLPR material, document OCR
pilots, exploratory analyses, generated reports, caches, and model artifacts
were deliberately left out of the GitHub repository.
