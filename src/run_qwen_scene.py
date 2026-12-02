"""Paired Qwen image-only and OCR-assisted transcription of scene-word crops."""

import argparse
import json
import time
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from score import read_jsonl


IMAGE_PROMPT = "Transcribe the text visible in this cropped image exactly. Output only the transcription."
CORRECT_PROMPT = (
    "Transcribe the text visible in this cropped image exactly. "
    "A separate OCR system proposed: {draft}. Use the image to correct any mistakes. "
    "Output only the final transcription."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ocr", type=Path, required=True)
    parser.add_argument("--out-image", type=Path, required=True)
    parser.add_argument("--out-corrected", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=["image_only", "ocr_assisted"],
                        default=["image_only", "ocr_assisted"],
                        help="Run only the requested inference modes")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--revision", help="Pin the Hugging Face model revision")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--min-height", type=int, default=0,
                        help="Upscale shorter crops to this height before VLM processing")
    args = parser.parse_args()
    rows = list(read_jsonl(args.manifest))
    ocr = {row["id"]: row for row in read_jsonl(args.ocr)}
    if any(row["id"] not in ocr for row in rows):
        raise SystemExit("OCR prediction missing for selected scene word")
    all_outputs = {"image_only": args.out_image, "ocr_assisted": args.out_corrected}
    outputs = {mode: all_outputs[mode] for mode in args.modes}
    completed = {}
    for mode, path in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        completed[mode] = {row["id"] for row in read_jsonl(path)} if path.exists() else set()

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, device_map="auto", dtype=torch.bfloat16
    ).eval()
    print(f"Loaded {args.model} on {torch.cuda.get_device_name(0)}", flush=True)
    from contextlib import ExitStack
    with ExitStack() as stack:
        streams = {mode: stack.enter_context(path.open("a", encoding="utf-8"))
                   for mode, path in outputs.items()}
        for index, row in enumerate(rows, 1):
            for mode in outputs:
                if row["id"] in completed[mode]:
                    continue
                start = time.perf_counter()
                result = {"id": row["id"], "prediction": "", "model": args.model,
                          "mode": mode, "max_new_tokens": args.max_new_tokens,
                          "min_height": args.min_height,
                          "transformers_version": transformers.__version__,
                          "model_revision": args.revision or getattr(model.config, "_commit_hash", None)}
                try:
                    prompt = (IMAGE_PROMPT if mode == "image_only" else
                              CORRECT_PROMPT.format(draft=json.dumps(ocr[row["id"]]["prediction"], ensure_ascii=False)))
                    with Image.open(row["path"]) as source:
                        image = source.convert("RGB")
                    source_size = image.size
                    if args.min_height and image.height < args.min_height:
                        width = round(image.width * args.min_height / image.height)
                        image = image.resize((width, args.min_height), Image.Resampling.LANCZOS)
                    messages = [{"role": "user", "content": [
                        {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
                    inputs = processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=True,
                        return_dict=True, return_tensors="pt"
                    ).to(model.device)
                    with torch.inference_mode():
                        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                                   do_sample=False)
                    continuation = generated[:, inputs["input_ids"].shape[-1]:]
                    result["prediction"] = processor.batch_decode(
                        continuation, skip_special_tokens=True,
                        clean_up_tokenization_spaces=False
                    )[0].strip()
                    result["input_tokens"] = int(inputs["input_ids"].shape[-1])
                    result["output_tokens"] = int(continuation.shape[-1])
                    result["image_size"] = image.size
                    result["source_size"] = source_size
                except Exception as error:
                    result["error_type"] = type(error).__name__
                    result["error_message"] = str(error)[:300]
                result["seconds"] = time.perf_counter() - start
                streams[mode].write(json.dumps(result, ensure_ascii=False) + "\n")
                streams[mode].flush()
                print(f"{index}/{len(rows)} {mode} {row['id']}: "
                      f"{'ok' if result['prediction'] else result.get('error_type', 'empty')}", flush=True)


if __name__ == "__main__":
    main()
