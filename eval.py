import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from tqdm import tqdm

from VISTA3D import build_vista3d_model
from dataset import (
    DEFAULT_DATASET_ROOT, ensure_exists, load_validation_cases, normalize_intensity_np,
    summarize_orientation_consistency,
)
from metrics import case_metrics
from PriorNet import priornet
from train import parse_gpu_index, stage_one_prediction


def load_checkpoint(path: str) -> Dict[str, object]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def choose_device(gpu_arg: Optional[str]) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    gpu_value = "0" if gpu_arg is None else str(gpu_arg)
    gpu_idx = parse_gpu_index(gpu_value)
    gpu_count = torch.cuda.device_count()
    if gpu_idx >= gpu_count:
        raise ValueError(f"--gpu={gpu_value} is out of range. Available GPU indices: 0..{gpu_count - 1}")
    torch.cuda.set_device(gpu_idx)
    return torch.device(f"cuda:{gpu_idx}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an APRNet checkpoint on complete volumes")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset-root", type=str, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--split-json", type=str, default=None, help="Default: <dataset-root>/splits.json")
    parser.add_argument("--split-ratio", type=str, required=True)
    parser.add_argument("--eval-key", type=str, default="test")
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--roi-size", type=int, nargs=3, default=None)
    parser.add_argument("--sw-batch", type=int, default=None)
    parser.add_argument("--norm-p-low", type=float, default=None)
    parser.add_argument("--norm-p-high", type=float, default=None)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--prediction-dir", type=Path, help="Save predicted masks as NIfTI volumes")
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    checkpoint_path = ensure_exists(os.path.abspath(args.checkpoint), "checkpoint")
    dataset_root = os.path.abspath(args.dataset_root)
    split_json = args.split_json or os.path.join(dataset_root, "splits.json")
    split_json = ensure_exists(split_json, "split json")
    device = choose_device(args.gpu)
    use_amp = bool(args.amp and device.type == "cuda")

    ckpt = load_checkpoint(checkpoint_path)
    ckpt_args = ckpt.get("args", {})
    eval_cases = load_validation_cases(dataset_root, split_json, args.split_ratio, args.eval_key)
    if len(eval_cases) == 0:
        raise RuntimeError(f"No cases found for eval_key={args.eval_key!r}")
    stage_one = ckpt_args.get("stage") == "unsup"
    if stage_one:
        orientation = summarize_orientation_consistency(eval_cases, lateral_axis=-1)
        class1_is_high_x = orientation["increasing_toward"] == "left"

    model = build_vista3d_model(in_channels=1, class_ids=(1, 2))
    model.load_state_dict(ckpt.pop("model_state"), strict=True)
    model.to(device).eval()

    roi = args.roi_size or ckpt_args.get("roi_size", (96, 96, 96))
    sw_batch = args.sw_batch or ckpt_args.get("sw_batch", 1)
    low = args.norm_p_low if args.norm_p_low is not None else ckpt_args.get("norm_p_low", 1.0)
    high = args.norm_p_high if args.norm_p_high is not None else ckpt_args.get("norm_p_high", 99.0)
    cases = {}
    for case in tqdm(eval_cases, desc="Evaluation"):
        image, meta = priornet.load_volume(case.image)
        volume = torch.from_numpy(normalize_intensity_np(image, low, high))[None, None]
        with torch.autocast("cuda", enabled=use_amp):
            logits = sliding_window_inference(volume, roi, sw_batch, model, sw_device=device, device="cpu")
        if stage_one:
            pred = stage_one_prediction(logits, class1_is_high_x)
        else:
            pred = logits.argmax(dim=1)[0].numpy().astype(np.uint8)
        del logits
        truth, label_meta = priornet.load_volume(case.label)
        if case.case_id in cases:
            raise ValueError(f"Duplicate case ID: {case.case_id}")
        cases[case.case_id] = case_metrics(
            pred, truth, priornet.get_spacing_mm(label_meta), score_bscr=not stage_one
        )
        if args.prediction_dir:
            priornet.save_volume(str(args.prediction_dir / f"{case.case_id}.nii.gz"), pred, meta)

    means = {k: float(np.mean([row[k] for row in cases.values()])) for k in next(iter(cases.values()))}
    payload = {
        "checkpoint": checkpoint_path,
        "split_ratio": str(args.split_ratio),
        "eval_split": args.eval_key,
        "prediction": "stage_one_spatial" if stage_one else "argmax",
        "device": str(device),
        "epoch": int(ckpt.get("epoch", 0)),
        "num_cases": len(cases),
        "dice_cls1": means["dice_left"],
        "dice_cls2": means["dice_right"],
        **means,
        "cases": cases,
    }
    result = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
