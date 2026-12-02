"""Cache EasyOCR on word crops using only IndicPhotoOCR's predicted route.

EasyOCR supports eight of our twelve languages. Unsupported predicted routes
are skipped, rather than silently substituting a different language model.
The route is an inference-time OCR output, never the reference language.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


GROUPS = {
    "assamese": ("as", "bn", "en"),
    "bengali": ("as", "bn", "en"),
    "english": ("en",),
    "hindi": ("hi", "mr", "en"),
    "marathi": ("hi", "mr", "en"),
    "kannada": ("kn", "en"),
    "tamil": ("ta", "en"),
    "telugu": ("te", "en"),
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--route-ocr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    # EasyOCR 1.6.x still references the Pillow 9-era alias. Keep the
    # compatibility shim local to this runner so the released package is not
    # modified in place.
    from PIL import Image
    if not hasattr(Image, "ANTIALIAS"):
        Image.ANTIALIAS = Image.Resampling.LANCZOS
    import easyocr

    records = list(read_jsonl(args.manifest))
    if args.limit:
        records = records[:args.limit]
    routes = {row["id"]: str(row.get("predicted_language", "")).lower()
              for row in read_jsonl(args.route_ocr)}
    completed = {row["id"] for row in read_jsonl(args.out)} if args.out.exists() else set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    readers = {}
    skipped = 0
    with args.out.open("a", encoding="utf-8") as stream:
        for index, row in enumerate(records, 1):
            if row["id"] in completed:
                continue
            route = routes.get(row["id"], "")
            languages = GROUPS.get(route)
            if not languages:
                skipped += 1
                result = {
                    "id": row["id"], "prediction": "", "engine": "easyocr",
                    "route_source": "indicphotoocr_predicted_language",
                    "route": route, "easyocr_languages": [],
                    "error_type": "unsupported_route",
                    "error_message": f"EasyOCR has no configured language group for route {route!r}",
                    "seconds": 0.0,
                }
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                continue
            start = time.perf_counter()
            result = {"id": row["id"], "prediction": "", "engine": "easyocr",
                      "route_source": "indicphotoocr_predicted_language",
                      "route": route, "easyocr_languages": list(languages)}
            try:
                if languages not in readers:
                    readers[languages] = easyocr.Reader(list(languages),
                                                         gpu=args.gpu, detector=False,
                                                         recognizer=True, verbose=False)
                with Image.open(row["path"]) as source:
                    image = np.asarray(source.convert("RGB"))
                height, width = image.shape[:2]
                outputs = readers[languages].recognize(
                    image, horizontal_list=[[0, width, 0, height]],
                    free_list=[], detail=1, paragraph=False)
                if outputs:
                    best = max(outputs, key=lambda entry: float(entry[2]))
                    result["prediction"] = str(best[1])
                    result["confidence"] = float(best[2])
                    result["segments"] = len(outputs)
            except Exception as exc:
                result["error_type"] = type(exc).__name__
                result["error_message"] = str(exc)[:250]
            result["seconds"] = time.perf_counter() - start
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            if index % 20 == 0:
                print(f"{index}/{len(records)}, skipped={skipped}", flush=True)
    print(f"Completed {len(records)} candidates, unsupported route skips={skipped}", flush=True)


if __name__ == "__main__":
    main()
