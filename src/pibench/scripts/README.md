# Getting all models onto the Pi

There are 23 base models (16 TFLite, 7 Ollama), 46 files/tags in `models/manifest.json`.
Most TFLite models do not exist as ready downloads, so they are exported once and hosted, then the Pi pulls them.

## 1. One time, on a laptop or Colab (not the Pi)

    python3 -m venv exportenv && source exportenv/bin/activate
    pip install -r scripts/requirements_export.txt
    python3 scripts/export_models.py

- Writes `models/*_fp32.tflite` and `models/*_int8.tflite` and fills `sha256` in the manifest.
- `--only mobilenet_v3_large,convnext_tiny` exports a subset. `--random-weights` skips pretrained weights (fine for efficiency testing).
- YOLO models: use a separate virtualenv with `pip install ultralytics`, then `python3 scripts/export_models.py --only yolo11n,yolo11s,yolov8n,yolov10n`.
- Not exported by the script: `swin_tiny` and `modernbert_base` (no working automated recipe) and `efficientdet_lite0` (downloaded directly from its URL).

## 2. Host the files

1. Create a GitHub Release in this repo and upload every `models/*.tflite` as an asset (the `.tflite` files are gitignored, do not commit them).
2. In `models/manifest.json` set `"release_base_url"` to `https://github.com/<user>/<repo>/releases/download/<tag>`.
3. Commit the manifest (it now holds the checksums).

## 3. On the Pi

    git clone <repo> && cd <repo>
    pip install -r scripts/requirements_pi.txt
    curl -fsSL https://ollama.com/install.sh | sh
    python3 scripts/pull_models.py
    python3 scripts/check_models.py

- `pull_models.py` prints free disk space first. Check it before starting, the 14 Ollama tags plus 32 TFLite files are several GB to a few tens of GB (my rough estimate, not measured).
- Both scripts accept `--group image_classifier|text_encoder|object_detector|llm`, `--skip-tflite`, `--skip-ollama`. Re-running `pull_models.py` skips what is already there and verified.
- `check_models.py` ends with `READY` (exit 0) or `NOT READY` (exit 1).
  Models marked `optional` only warn. A failed `swin_tiny` is a warning while its fallback `efficientnet_v2_s` works.

## Known problems

- Swin-Tiny: the TF/Keras port does not convert with builtin ops (`tf.Roll`), tested. `efficientnet_v2_s` is the fallback.
- Ollama tags other than the `llama3.2` ones were not verified to exist. A wrong tag shows up as a failed pull.
- The EfficientDet-Lite0 URLs and the Ultralytics export were not tested.
