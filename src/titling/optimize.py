"""Export a fine-tuned encoder to ONNX, quantize it, and measure the trade.

    python -m titling.optimize --model artifacts/models/<encoder run>

Produces two servable artifacts next to the source model, `<name>-onnx-fp32`
and `<name>-onnx-int8`, and prints quality, size and CPU latency for each.
Quantization is only worth shipping if the quality columns hold, so this re-runs
the full evaluation on each variant instead of assuming they do.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from .classifiers.base import load_classifier, read_meta, write_meta
from .classifiers.encoder import EncoderClassifier
from .data.synthetic import load
from .evaluate import evaluate, flatten
from .pipeline import Assessor

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt")


class _Export(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids, attention_mask)


def export(source: Path, target: Path, quantize: bool) -> Path:
    classifier = EncoderClassifier.load(source, device="cpu")
    meta = read_meta(source)
    target.mkdir(parents=True, exist_ok=True)
    fp32 = target / ("model.fp32.onnx" if quantize else "model.onnx")
    sample = classifier.encode([("programming", "I write code."), ("system_design", "I design services for my team.")])
    torch.onnx.export(
        _Export(classifier.model),
        (sample["input_ids"], sample["attention_mask"]),
        str(fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["level_logits", "sufficiency_logit"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "tokens"},
            "attention_mask": {0: "batch", 1: "tokens"},
            "level_logits": {0: "batch"},
            "sufficiency_logit": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    if quantize:
        # Dynamic quantization: weights stored as INT8, activations quantized
        # on the fly. No calibration data needed.
        #
        # The two output heads stay in float. They are a few thousand
        # parameters, so there is nothing to gain, and the quantizer mishandles
        # the ordinal head: it folds the three cutpoints into the one-output
        # projection as a bias and the fused node then fails at run time.
        heads = [
            node.name
            for node in onnx.load(str(fp32), load_external_data=False).graph.node
            if "/level/" in node.name or "/sufficiency/" in node.name
        ]
        quantize_dynamic(
            str(fp32), str(target / "model.onnx"), weight_type=QuantType.QInt8, nodes_to_exclude=heads
        )
        fp32.unlink()
    for name in (*TOKENIZER_FILES, "encoder.json"):
        if (source / name).exists():
            shutil.copy(source / name, target / name)
    blob = json.loads((target / "encoder.json").read_text(encoding="utf-8"))
    blob["version"] = f"{meta['version']}-onnx-{'int8' if quantize else 'fp32'}"
    (target / "encoder.json").write_text(json.dumps(blob, indent=2), encoding="utf-8")
    write_meta(
        target,
        kind="onnx",
        version=blob["version"],
        temperature=meta["temperature"],
        taxonomy_version=meta.get("taxonomy_version"),
        source=meta["version"],
    )
    return target


def latency(classifier, requests: list[list], repeats: int = 3) -> dict[str, float]:
    """Wall-clock time to rate one person's narratives, in milliseconds."""
    classifier.predict(requests[0])  # warm up
    timings = []
    for _ in range(repeats):
        for request in requests:
            started = time.perf_counter()
            classifier.predict(request)
            timings.append((time.perf_counter() - started) * 1000)
    return {"p50_ms": float(np.percentile(timings, 50)), "p95_ms": float(np.percentile(timings, 95))}


def size_mb(directory: Path) -> float:
    weights = [p for p in directory.iterdir() if p.suffix in (".onnx", ".pt", ".joblib")]
    return sum(p.stat().st_size for p in weights) / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="a fine-tuned encoder artifact")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--narratives", type=int, default=40, help="narratives per simulated request")
    args = parser.parse_args()

    if read_meta(args.model)["kind"] != "encoder":
        raise SystemExit(f"{args.model} is not a fine-tuned encoder")
    test = load("test", args.data)
    items = [(s.skill_id, s.text) for s in test]
    requests = [items[i : i + args.narratives] for i in range(0, 10 * args.narratives, args.narratives)]

    name = read_meta(args.model)["version"]
    variants = {
        "pytorch fp32, cpu": args.model,
        "onnx fp32, cpu": export(args.model, args.model.parent / f"{name}-onnx-fp32", quantize=False),
        "onnx int8, cpu": export(args.model, args.model.parent / f"{name}-onnx-int8", quantize=True),
    }
    rows = []
    for label, directory in variants.items():
        if label.startswith("pytorch"):
            classifier = EncoderClassifier.load(directory, device="cpu")
            calibrator = load_classifier(directory)[1]
        else:
            classifier, calibrator, _ = load_classifier(directory)
        metrics = flatten(evaluate(Assessor(classifier=classifier, calibrator=calibrator), test))
        row = {
            "variant": label,
            "size_mb": size_mb(directory),
            **latency(classifier, requests),
            **{k: metrics[k] for k in ("qwk", "severe_error_rate", "ece", "auto_title_accuracy")},
        }
        rows.append(row)
        if not label.startswith("pytorch"):
            meta = read_meta(directory)
            write_meta(directory, **{**meta, "metrics": metrics, "benchmark": row})

    if torch.cuda.is_available():
        gpu = EncoderClassifier.load(args.model, device="cuda")
        rows.append({"variant": "pytorch amp, gpu", "size_mb": size_mb(args.model), **latency(gpu, requests)})

    (args.model.parent / f"{name}-optimize.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n{'variant':20s} {'size MB':>8s} {'p50 ms':>8s} {'p95 ms':>8s} {'QWK':>7s} {'ECE':>7s} {'auto title acc':>15s}")
    for r in rows:
        quality = (
            f"{r['qwk']:7.4f} {r['ece']:7.4f} {r['auto_title_accuracy']:15.4f}" if "qwk" in r else f"{'same weights as pytorch fp32':>31s}"
        )
        print(f"{r['variant']:20s} {r['size_mb']:8.1f} {r['p50_ms']:8.1f} {r['p95_ms']:8.1f} {quality}")
    print(f"\n(latency is for one request of {args.narratives} narratives)")


if __name__ == "__main__":
    main()
