import argparse
import json
import os
import random
from itertools import islice
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from monai.losses import DiceCELoss
from scipy import ndimage as ndi
from torch.optim import AdamW
from tqdm import tqdm

from dataset import (
    DEFAULT_DATASET_ROOT,
    build_array_train_transform,
    build_array_guided_crop_transform,
    build_loader,
    build_train_transform,
    ensure_exists,
    load_split_cases,
    normalize_intensity_np,
    patch_monai_max_seed,
    summarize_orientation_consistency,
)
from loss import SideAwareDiceCELoss
from PriorNet import PriorNet, PriorNetConfig, priornet
from VISTA3D import build_vista3d_model

try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import create_pairwise_bilateral, create_pairwise_gaussian, unary_from_softmax
except ImportError:
    dcrf = None
    create_pairwise_bilateral = None
    create_pairwise_gaussian = None
    unary_from_softmax = None

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
DEFAULT_OUTPUT_ROOT = os.path.join(os.path.dirname(__file__), "outputs")
HAS_TORCH_AMP_GRADSCALER = hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
DETERMINISTIC_LOSS_FALLBACK_WARNED = False


def make_cuda_grad_scaler(enabled: bool):
    if HAS_TORCH_AMP_GRADSCALER:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def cuda_autocast(enabled: bool):
    if HAS_TORCH_AMP_GRADSCALER:
        return torch.amp.autocast(device_type="cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def set_seed(seed: int) -> None:
    patch_monai_max_seed()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_torch_deterministic_algorithms(enabled: bool, warn_only: Optional[bool] = None) -> None:
    try:
        if warn_only is None:
            torch.use_deterministic_algorithms(enabled)
        else:
            torch.use_deterministic_algorithms(enabled, warn_only=bool(warn_only))
    except TypeError:
        torch.use_deterministic_algorithms(enabled)


def are_torch_deterministic_algorithms_enabled() -> bool:
    fn = getattr(torch, "are_deterministic_algorithms_enabled", None)
    return bool(fn()) if callable(fn) else False


def is_torch_deterministic_warn_only_enabled() -> bool:
    fn = getattr(torch, "is_deterministic_algorithms_warn_only_enabled", None)
    return bool(fn()) if callable(fn) else False


@contextmanager
def temporary_torch_deterministic_algorithms(enabled: bool, warn_only: Optional[bool] = None):
    prev_enabled = are_torch_deterministic_algorithms_enabled()
    prev_warn_only = is_torch_deterministic_warn_only_enabled()
    target_warn_only = prev_warn_only if warn_only is None else bool(warn_only)
    set_torch_deterministic_algorithms(enabled, warn_only=target_warn_only)
    try:
        yield
    finally:
        set_torch_deterministic_algorithms(prev_enabled, warn_only=prev_warn_only)


def configure_torch_runtime(deterministic: bool) -> None:
    deterministic = bool(deterministic)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    set_torch_deterministic_algorithms(deterministic, warn_only=False)


def compute_corefined_loss(
    criterion: DiceCELoss,
    multiclass_logits: torch.Tensor,
    target: torch.Tensor,
    context: str,
) -> torch.Tensor:
    global DETERMINISTIC_LOSS_FALLBACK_WARNED
    if multiclass_logits.is_cuda and are_torch_deterministic_algorithms_enabled():
        if not DETERMINISTIC_LOSS_FALLBACK_WARNED:
            print(
                "Deterministic mode note: temporarily disabling torch deterministic algorithms "
                f"for DiceCELoss CE/NLL on CUDA during {context}."
            )
            DETERMINISTIC_LOSS_FALLBACK_WARNED = True
        with temporary_torch_deterministic_algorithms(enabled=False, warn_only=False):
            return criterion(multiclass_logits, target)
    return criterion(multiclass_logits, target)


def parse_gpu_index(gpu_arg) -> int:
    s = str(gpu_arg).strip()
    if s.lower().startswith("cuda:"):
        s = s.split(":", 1)[1].strip()
    if s == "":
        raise ValueError("Empty --gpu value")
    try:
        idx = int(s)
    except ValueError as exc:
        raise ValueError(f"Invalid --gpu value {gpu_arg!r}. Use integer index like 0/1 or cuda:0/cuda:1.") from exc
    if idx < 0:
        raise ValueError(f"Invalid --gpu value {gpu_arg!r}. GPU index must be >= 0.")
    return idx


def split_ratio_to_tag(split_ratio: str) -> str:
    return str(split_ratio).strip().replace("%", "pct").replace(os.sep, "_").replace("/", "_")


def clamp_prob_np(prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(prob, dtype=np.float32), eps, 1.0 - eps)


def logit_np(prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = clamp_prob_np(prob, eps=eps)
    return np.log(p) - np.log1p(-p)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def binary_dice(a: np.ndarray, b: np.ndarray) -> float:
    a_bool = np.asarray(a, dtype=bool)
    b_bool = np.asarray(b, dtype=bool)
    inter = int(np.logical_and(a_bool, b_bool).sum())
    den = int(a_bool.sum() + b_bool.sum())
    if den == 0:
        return 1.0
    return float((2.0 * inter) / (den + 1e-8))


def clone_label_tensor(x: object) -> torch.Tensor:
    return torch.as_tensor(x).clone().long()


def ensure_sample_list(samples: object) -> List[Dict[str, object]]:
    if isinstance(samples, list):
        return list(samples)
    return [samples]


def squeeze_single_channel_array(x: object, dtype: Optional[np.dtype] = None) -> np.ndarray:
    arr = np.asarray(x, dtype=dtype)
    if arr.ndim >= 1 and int(arr.shape[0]) == 1:
        return np.asarray(arr[0], dtype=dtype)
    return np.asarray(arr, dtype=dtype)


def build_global_x_coord_map(shape: Sequence[int]) -> np.ndarray:
    shape = tuple(int(v) for v in shape)
    x_dim = int(shape[-1])
    x_rel = np.arange(x_dim, dtype=np.float32).reshape((1,) * (len(shape) - 1) + (x_dim,))
    x_rel = x_rel / max(x_dim - 1, 1)
    return np.broadcast_to(x_rel, shape).copy()


def infer_vista_patch_probs(
    model: torch.nn.Module,
    image_patch: object,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    image_t = torch.as_tensor(image_patch).unsqueeze(0).to(device).float()
    amp_ctx = cuda_autocast(enabled=True) if use_amp else nullcontext()
    with torch.no_grad():
        with amp_ctx:
            logits = model(image_t)
    return logits.float().softmax(dim=1)[0].cpu().numpy()


def generate_patch_pseudo_label(
    model: torch.nn.Module,
    image_patch: object,
    prior_prob_patch: np.ndarray,
    global_x_patch: Optional[np.ndarray],
    args,
    device: torch.device,
    epoch_idx: int,
    use_amp: bool,
    prior_support: np.ndarray,
) -> np.ndarray:
    vista_v_probs = infer_vista_patch_probs(
        model=model,
        image_patch=image_patch,
        device=device,
        use_amp=use_amp,
    )
    guided_fg_prob, vista_fg_prob, fg_seed, bg_seed, guidance_fg = compute_guided_prior_prob(
        prior_support=prior_support, prior_prob=prior_prob_patch,
        vista_probs=vista_v_probs,
        args=args,
        epoch_idx=epoch_idx,
    )

    coarse_thr, _ = scan_best_threshold(
        prior_prob=guided_fg_prob,
        guidance_fg=guidance_fg,
        sweep_start=float(args.sweep_start),
        sweep_end=float(args.sweep_end),
        sweep_step=float(args.sweep_step),
        fallback_thr=float(args.default_prob_thr),
    )
    coarse_fg = guided_fg_prob >= float(coarse_thr)
    roi_mask = np.asarray(
        coarse_fg | fg_seed | (guided_fg_prob >= 0.5 * coarse_thr),
        dtype=bool,
    )
    if roi_mask.any():
        roi_mask = ndi.binary_dilation(
            roi_mask,
            structure=ndi.generate_binary_structure(roi_mask.ndim, 1),
            iterations=1,
        )

    refined_prob = run_densecrf_on_roi(
        guided_fg_prob=guided_fg_prob,
        vista_probs=vista_v_probs,
        image_norm=squeeze_single_channel_array(image_patch, dtype=np.float32),
        roi_mask=roi_mask,
        args=args,
    )
    best_thr, _ = scan_best_threshold(
        prior_prob=refined_prob,
        guidance_fg=guidance_fg,
        sweep_start=float(args.sweep_start),
        sweep_end=float(args.sweep_end),
        sweep_step=float(args.sweep_step),
        fallback_thr=float(coarse_thr),
    )

    refined_fg = refined_prob >= float(best_thr)
    refined_fg &= roi_mask
    refined_fg = select_structured_components(
        fg_mask=refined_fg,
        refined_prob=refined_prob,
        vista_probs=vista_v_probs,
        vista_fg_prob=vista_fg_prob,
        fg_seed=fg_seed,
        bg_seed=bg_seed,
        global_x_map=global_x_patch,
        args=args,
        epoch_idx=epoch_idx,
    )
    return assign_pseudo_classes_from_vista(
        refined_fg=refined_fg,
        vista_probs=vista_v_probs,
        global_x_map=global_x_patch,
        args=args,
        epoch_idx=epoch_idx,
    ).astype(np.int16, copy=False)


def training_patches(cases, labeled, model, prior, crop, args, device, epoch, use_amp):
    while cases:
        random.shuffle(cases)
        accepted = 0
        for case in cases:
            vol, meta = priornet.load_volume(case.image)
            image = normalize_intensity_np(vol, args.norm_p_low, args.norm_p_high)
            if labeled:
                label, _ = priornet.load_volume(case.label)
                patches = crop({"image": image, "prior_mask": label})
            else:
                prob, support = prior.anatomy_prior(vol, meta)
                patches = crop({"image": image, "prior_mask": support.astype(np.float32),
                                "prior_prob": prob, "global_x": build_global_x_coord_map(vol.shape)})
            for patch in ensure_sample_list(patches):
                if labeled:
                    target = torch.as_tensor(patch["prior_mask"]).long()
                else:
                    model.eval()
                    mask = generate_patch_pseudo_label(
                        model, patch["image"], squeeze_single_channel_array(patch["prior_prob"]),
                        squeeze_single_channel_array(patch["global_x"]), args, device, epoch, use_amp,
                        prior_support=squeeze_single_channel_array(patch["prior_mask"], dtype=bool),
                    )
                    if np.count_nonzero(mask) < args.pseudo_train_min_vox:
                        continue
                    target = torch.from_numpy(mask).unsqueeze(0).long()
                accepted += 1
                yield {"image": patch["image"], "label": target}
        if not accepted or not labeled:
            return


def vista_fg_prob_from_probs(vista_probs: np.ndarray) -> np.ndarray:
    return clamp_prob_np(vista_probs[1] + vista_probs[2])


def build_thresholds(start: float, end: float, step: float) -> np.ndarray:
    s = float(start)
    e = float(end)
    st = float(step)
    if st <= 0:
        raise ValueError("sweep_step must be > 0")
    if e < s:
        s, e = e, s
    n = int(np.floor((e - s) / st + 1e-8)) + 1
    vals = s + np.arange(n, dtype=np.float32) * st
    vals = vals[(vals >= s - 1e-6) & (vals <= e + 1e-6)]
    if vals.size == 0:
        vals = np.asarray([s], dtype=np.float32)
    return vals.astype(np.float32)


def scan_best_threshold(
    prior_prob: np.ndarray,
    guidance_fg: np.ndarray,
    sweep_start: float,
    sweep_end: float,
    sweep_step: float,
    fallback_thr: float,
) -> Tuple[float, float]:
    guidance_fg = np.asarray(guidance_fg, dtype=bool)
    if not guidance_fg.any():
        return float(fallback_thr), float("nan")

    thresholds = build_thresholds(sweep_start, sweep_end, sweep_step)
    best_thr = float(fallback_thr)
    best_score = -1.0

    for thr in thresholds:
        pred_fg = np.asarray(prior_prob >= float(thr), dtype=bool)
        score = binary_dice(pred_fg, guidance_fg)
        if (score > best_score + 1e-8) or (abs(score - best_score) <= 1e-8 and thr < best_thr):
            best_score = float(score)
            best_thr = float(thr)

    return float(best_thr), float(best_score)


def ensure_densecrf_available() -> None:
    if dcrf is None or create_pairwise_bilateral is None or create_pairwise_gaussian is None or unary_from_softmax is None:
        raise ImportError(
            "pydensecrf is not available in the current Python environment. "
            "Install pydensecrf2 from requirements.txt."
        )


def get_pseudo_fg_reliance(epoch: int, args) -> float:
    start_epoch = max(1, int(args.pseudo_start_epoch))
    anneal_epochs = max(1, int(args.pseudo_fg_anneal_epochs))
    if epoch <= start_epoch:
        progress = 0.0
    else:
        progress = min(1.0, float(epoch - start_epoch) / float(anneal_epochs))
    alpha = float(args.pseudo_fg_vista_reliance_start) + progress * (
        float(args.pseudo_fg_vista_reliance_end) - float(args.pseudo_fg_vista_reliance_start)
    )
    return float(np.clip(alpha, 0.0, 1.0))


def compute_guided_prior_prob(
    prior_prob: np.ndarray,
    vista_probs: np.ndarray,
    args,
    epoch_idx: int,
    prior_support: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    prior_prob = clamp_prob_np(prior_prob)
    vista_fg_prob = vista_fg_prob_from_probs(vista_probs)
    vista_bg_prob = clamp_prob_np(vista_probs[0])
    fg_reliance = get_pseudo_fg_reliance(epoch_idx, args)

    fg_seed_thr = min(0.995, float(args.vista_fg_seed_thr) + (1.0 - fg_reliance) * float(args.pseudo_fg_seed_thr_bonus))
    bg_seed_thr = min(0.999, float(args.vista_bg_seed_thr) + (1.0 - fg_reliance) * float(args.pseudo_bg_seed_thr_bonus))
    fg_seed = vista_fg_prob >= fg_seed_thr
    bg_seed = vista_bg_prob >= bg_seed_thr
    guidance_fg = fg_seed
    if int(fg_seed.sum()) < int(args.guidance_min_vox):
        guidance_fg = prior_support if fg_reliance < 0.5 else vista_probs.argmax(axis=0) > 0

    fusion = min(1.0, max(0, epoch_idx - 1) / max(1, args.fusion_epochs))
    guided_logit = (1.0 - fusion) * logit_np(prior_prob) + fusion * logit_np(vista_fg_prob)
    guided_logit[fg_seed] += fg_reliance * float(args.vista_seed_boost)
    guided_logit[bg_seed] -= fg_reliance * float(args.vista_seed_boost)

    guided_fg_prob = clamp_prob_np(sigmoid_np(guided_logit))
    return guided_fg_prob, vista_fg_prob, fg_seed, bg_seed, guidance_fg


def compute_roi_bbox(mask: np.ndarray, margin: int) -> Optional[Tuple[slice, ...]]:
    coords = np.argwhere(np.asarray(mask, dtype=bool))
    if coords.size == 0:
        return None

    bbox: List[slice] = []
    for dim in range(coords.shape[1]):
        lo = max(0, int(coords[:, dim].min()) - int(margin))
        hi = min(mask.shape[dim], int(coords[:, dim].max()) + 1 + int(margin))
        bbox.append(slice(lo, hi))
    return tuple(bbox)


def run_densecrf_on_roi(
    guided_fg_prob: np.ndarray,
    vista_probs: np.ndarray,
    image_norm: np.ndarray,
    roi_mask: np.ndarray,
    args,
) -> np.ndarray:
    ensure_densecrf_available()

    bbox = compute_roi_bbox(roi_mask, margin=int(args.crf_roi_margin))
    if bbox is None:
        return np.zeros_like(guided_fg_prob, dtype=np.float32)

    guided_crop = clamp_prob_np(guided_fg_prob[bbox].astype(np.float32))
    roi_crop = np.asarray(roi_mask[bbox], dtype=bool)
    ref_crop = np.stack(
        [
            np.asarray(image_norm[bbox], dtype=np.float32),
            np.asarray(vista_fg_prob_from_probs(vista_probs)[bbox], dtype=np.float32),
            np.asarray(vista_probs[1][bbox], dtype=np.float32),
            np.asarray(vista_probs[2][bbox], dtype=np.float32),
        ],
        axis=-1,
    ).astype(np.float32)

    guided_crop[~roi_crop] = 1e-5
    unary_prob = np.stack([1.0 - guided_crop, guided_crop], axis=0).astype(np.float32)
    unary = unary_from_softmax(unary_prob)

    crf = dcrf.DenseCRF(int(np.prod(guided_crop.shape)), 2)
    crf.setUnaryEnergy(unary)

    spatial_sigmas = tuple(float(args.crf_gaussian_spatial_sigma) for _ in guided_crop.shape)
    bilateral_spatial_sigmas = tuple(float(args.crf_bilateral_spatial_sigma) for _ in guided_crop.shape)
    bilateral_color_sigmas = tuple(float(args.crf_bilateral_color_sigma) for _ in range(ref_crop.shape[-1]))

    gaussian_feats = create_pairwise_gaussian(sdims=spatial_sigmas, shape=guided_crop.shape)
    bilateral_feats = create_pairwise_bilateral(
        sdims=bilateral_spatial_sigmas,
        schan=bilateral_color_sigmas,
        img=ref_crop,
        chdim=ref_crop.ndim - 1,
    )

    crf.addPairwiseEnergy(gaussian_feats, compat=float(args.crf_gaussian_weight))
    crf.addPairwiseEnergy(bilateral_feats, compat=float(args.crf_bilateral_weight))

    q = np.array(crf.inference(int(args.crf_iters)), dtype=np.float32).reshape((2,) + guided_crop.shape)
    refined_crop = clamp_prob_np(q[1])
    refined_crop[~roi_crop] = 0.0

    refined_full = np.zeros_like(guided_fg_prob, dtype=np.float32)
    refined_full[bbox] = refined_crop
    return refined_full


def build_lateral_masks(
    shape: Sequence[int],
    left_cut: float,
    right_cut: float,
    x_rel_map: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if x_rel_map is None:
        x_dim = int(shape[-1])
        x_rel = np.arange(x_dim, dtype=np.float32).reshape((1,) * (len(shape) - 1) + (x_dim,))
        x_rel = x_rel / max(x_dim - 1, 1)
        x_rel_map = np.broadcast_to(x_rel, shape)
    else:
        x_rel_map = np.asarray(x_rel_map, dtype=np.float32)
        if x_rel_map.shape != tuple(int(v) for v in shape):
            raise ValueError(f"x_rel_map shape mismatch: expected {tuple(shape)}, got {x_rel_map.shape}")
    left_mask = np.asarray(x_rel_map > float(right_cut), dtype=bool)
    right_mask = np.asarray(x_rel_map < float(left_cut), dtype=bool)
    center_mask = ~(left_mask | right_mask)
    return left_mask, center_mask, right_mask


def get_pseudo_class_reliance(epoch: int, args) -> float:
    start_epoch = max(1, int(args.pseudo_start_epoch))
    anneal_epochs = max(1, int(args.pseudo_class_anneal_epochs))
    if epoch <= start_epoch:
        progress = 0.0
    else:
        progress = min(1.0, float(epoch - start_epoch) / float(anneal_epochs))
    alpha = float(args.pseudo_vista_reliance_start) + progress * (
        float(args.pseudo_vista_reliance_end) - float(args.pseudo_vista_reliance_start)
    )
    return float(np.clip(alpha, 0.0, 1.0))


def select_structured_components(
    fg_mask: np.ndarray,
    refined_prob: np.ndarray,
    vista_probs: np.ndarray,
    vista_fg_prob: np.ndarray,
    fg_seed: np.ndarray,
    bg_seed: np.ndarray,
    global_x_map: Optional[np.ndarray],
    args,
    epoch_idx: int,
) -> np.ndarray:
    fg_mask = np.asarray(fg_mask, dtype=bool)
    if not fg_mask.any():
        return fg_mask

    conn = ndi.generate_binary_structure(fg_mask.ndim, 1)
    comp_arr, n_cc = ndi.label(fg_mask, structure=conn)
    if n_cc <= 0:
        return np.zeros_like(fg_mask, dtype=bool)

    cls_seed_1 = vista_probs[1] >= float(args.vista_cls_seed_thr)
    cls_seed_2 = vista_probs[2] >= float(args.vista_cls_seed_thr)
    left_mask, center_mask, right_mask = build_lateral_masks(
        fg_mask.shape,
        left_cut=float(args.pseudo_midline_low),
        right_cut=float(args.pseudo_midline_high),
        x_rel_map=global_x_map,
    )

    kept_ids: List[int] = []
    best_side_ids: Dict[str, int] = {"left": 0, "right": 0}
    best_side_scores: Dict[str, float] = {"left": float("-inf"), "right": float("-inf")}
    component_side: Dict[int, str] = {}
    fg_reliance = get_pseudo_fg_reliance(epoch_idx, args)
    class_reliance = get_pseudo_class_reliance(epoch_idx, args)
    cls_support_weight = 0.15 * class_reliance
    vista_support_weight = 0.25 * fg_reliance
    fg_seed_weight = 0.20 * fg_reliance
    bg_conflict_weight = 0.20 * fg_reliance

    for cc_id in range(1, n_cc + 1):
        comp_mask = comp_arr == cc_id
        comp_size = int(comp_mask.sum())
        if comp_size <= 0:
            continue

        mean_prob = float(np.mean(refined_prob[comp_mask]))
        vista_support = float(np.mean(vista_fg_prob[comp_mask]))
        fg_seed_ratio = float(np.mean(fg_seed[comp_mask]))
        bg_conflict = float(np.mean(bg_seed[comp_mask]))
        cls_support = float(max(np.mean(cls_seed_1[comp_mask]), np.mean(cls_seed_2[comp_mask])))
        left_frac = float(np.mean(left_mask[comp_mask]))
        right_frac = float(np.mean(right_mask[comp_mask]))
        center_frac = float(np.mean(center_mask[comp_mask]))
        dominant_side = "left" if left_frac >= right_frac else "right"
        component_side[int(cc_id)] = dominant_side

        score = (
            0.40 * mean_prob
            + vista_support_weight * vista_support
            + fg_seed_weight * fg_seed_ratio
            + cls_support_weight * cls_support
            - bg_conflict_weight * bg_conflict
            - 0.10 * center_frac
        )

        if score > best_side_scores[dominant_side]:
            best_side_scores[dominant_side] = score
            best_side_ids[dominant_side] = int(cc_id)

        keep = False
        if comp_size >= int(args.pseudo_min_component):
            if score >= float(args.pseudo_structure_score_thr):
                keep = True
            if fg_seed_ratio > 0.0 and vista_support >= float(args.vista_fg_seed_thr) * 0.5:
                keep = True
        elif fg_seed_ratio >= 0.25 and comp_size >= max(16, int(args.pseudo_min_component) // 2):
            keep = True

        if keep:
            kept_ids.append(int(cc_id))

    kept_set = set(kept_ids)
    for side in ("left", "right"):
        has_side = any(component_side.get(cc_id) == side for cc_id in kept_set)
        side_best_id = int(best_side_ids[side])
        side_best_score = float(best_side_scores[side])
        if (not has_side) and side_best_id > 0:
            relaxed_thr = min(float(args.pseudo_structure_score_thr), float(args.pseudo_side_relaxed_score_thr))
            if side_best_score >= relaxed_thr:
                kept_set.add(side_best_id)

    kept_ids = sorted(kept_set)
    return np.isin(comp_arr, kept_ids)


def assign_pseudo_classes_from_vista(
    refined_fg: np.ndarray,
    vista_probs: np.ndarray,
    global_x_map: Optional[np.ndarray],
    args,
    epoch_idx: int,
) -> np.ndarray:
    out = np.zeros(refined_fg.shape, dtype=np.int16)
    if not np.any(refined_fg):
        return out

    comp_arr, n_cc = ndi.label(np.asarray(refined_fg, dtype=bool))
    cls_prob = vista_probs[1:3]
    cls_seed_1 = cls_prob[0] >= float(args.vista_cls_seed_thr)
    cls_seed_2 = cls_prob[1] >= float(args.vista_cls_seed_thr)

    x = build_global_x_coord_map(refined_fg.shape) if global_x_map is None else global_x_map
    left = (x >= 0.5) if args.class1_is_high_x else (x < 0.5)
    kappa = get_pseudo_class_reliance(epoch_idx, args)
    for cc_id in range(1, n_cc + 1):
        component = comp_arr == cc_id
        for support in (left, ~left):
            part = component & support
            if not part.any():
                continue
            mu = left[part].mean()
            score1 = (1 - kappa) * mu + kappa * (cls_prob[0][part].mean() + 0.5 * cls_seed_1[part].mean())
            score2 = (1 - kappa) * (1 - mu) + kappa * (cls_prob[1][part].mean() + 0.5 * cls_seed_2[part].mean())
            out[part] = 1 if score1 >= score2 else 2
    return out


def get_current_lr(epoch: int, args) -> float:
    base_lr = float(args.lr)
    warmup_epochs = max(0, int(args.lr_warmup_epochs))
    max_epochs = max(1, int(args.max_epochs))

    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return base_lr * (float(epoch) / float(warmup_epochs))

    if max_epochs <= warmup_epochs:
        return base_lr

    cosine_total = max(1, max_epochs - warmup_epochs)
    cosine_progress = min(1.0, max(0.0, float(epoch - warmup_epochs) / float(cosine_total)))
    cosine_scale = 0.5 * (1.0 + float(np.cos(np.pi * cosine_progress)))
    return args.min_lr + (base_lr - args.min_lr) * cosine_scale


def collate_patch_samples(samples: List[Dict[str, object]], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    images = torch.stack([torch.as_tensor(sample["image"]).float() for sample in samples], dim=0).to(device)
    labels = torch.stack([torch.as_tensor(sample["label"]).long() for sample in samples], dim=0).to(device)
    if labels.ndim == 4:
        labels = labels.unsqueeze(1)
    return images, labels


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    args,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "loss": float(loss),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "args": vars(args),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def write_json(path: str, payload: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_pretrained_weights(model: torch.nn.Module, checkpoint_path: str) -> Dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_state = checkpoint.get("model_state", None)
    if model_state is None:
        raise KeyError(f"Checkpoint missing `model_state`: {checkpoint_path}")
    model.load_state_dict(model_state, strict=True)
    return {key: checkpoint.get(key) for key in ("epoch", "args")}


def save_if_best(path, model, optimizer, epoch, args, loss, best_loss, metric="training_loss"):
    if not np.isfinite(loss):
        raise ValueError(f"Non-finite {metric} at epoch {epoch}")
    if loss < best_loss:
        selection = {"selection_metric": metric, "selection_split": "train"}
        save_checkpoint(path, model, optimizer, epoch, loss, args, extra=selection)
        write_json(os.path.join(os.path.dirname(path), "best_train_metrics.json"),
                   {"epoch": epoch, "loss": loss, **selection})
        return loss
    return best_loss


def train_corefined_stage(args) -> None:
    configure_torch_runtime(bool(args.deterministic))
    set_seed(int(args.seed))
    patch_monai_max_seed()
    print(
        "Runtime determinism: "
        f"{'enabled' if bool(args.deterministic) else 'disabled'} "
        f"(cudnn_benchmark={torch.backends.cudnn.benchmark}, "
        f"cudnn_deterministic={torch.backends.cudnn.deterministic})"
    )

    dataset_root = os.path.abspath(args.dataset_root)
    split_json = args.split_json or os.path.join(dataset_root, "splits.json")
    labeled_cases, unlabeled_cases = load_split_cases(dataset_root, split_json, args.split_ratio)
    if not labeled_cases:
        raise ValueError("Stage III requires labeled training cases.")
    orientation_cases = labeled_cases + unlabeled_cases
    orientation_summary = summarize_orientation_consistency(orientation_cases, lateral_axis=-1)
    args.class1_is_high_x = bool(orientation_summary["increasing_toward"] == "left")
    print(
        "Orientation check: "
        f"cases={int(orientation_summary['num_cases'])}, "
        f"array_axis={int(orientation_summary['array_axis'])}, "
        f"image_axis={int(orientation_summary['image_axis'])}, "
        f"increasing_toward={orientation_summary['increasing_toward']}, "
        f"class1_is_high_x={bool(args.class1_is_high_x)}, "
        f"direction={orientation_summary['direction']}"
    )

    run_name = build_output_prefix(args.split_ratio, args.run_name, "corefined")
    run_dir = os.path.join(os.path.abspath(args.output_dir), run_name)
    os.makedirs(run_dir, exist_ok=True)

    best_ckpt = os.path.join(run_dir, "best_model.pth")
    if torch.cuda.is_available():
        gpu_idx = parse_gpu_index(args.gpu)
        gpu_count = torch.cuda.device_count()
        if gpu_idx >= gpu_count:
            raise ValueError(f"--gpu={args.gpu} is out of range. Available GPU indices: 0..{gpu_count - 1}")
        torch.cuda.set_device(gpu_idx)
        device = torch.device(f"cuda:{gpu_idx}")
        print(f"Using device: cuda:{gpu_idx}")
    else:
        device = torch.device("cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    model = build_vista3d_model(in_channels=1, class_ids=(1, 2)).to(device)
    prior_eval_model = PriorNet(PriorNetConfig(quantile_weight=args.otsu_alpha))
    if not args.init_checkpoint:
        raise ValueError("--init-checkpoint is required for --stage corefined.")
    pretrained_ckpt = ensure_exists(os.path.abspath(args.init_checkpoint), "init checkpoint")
    pretrained_meta = load_pretrained_weights(model, pretrained_ckpt)
    print(
        f"Loaded supervised pretrained weights: {pretrained_ckpt} "
        f"(epoch={int(pretrained_meta.get('epoch', -1))}, "
        f"split_ratio={pretrained_meta.get('args', {}).get('split_ratio', 'unknown')})"
    )
    optimizer = AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = make_cuda_grad_scaler(enabled=use_amp)

    corefined_criterion = DiceCELoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)


    labeled_crop = build_array_guided_crop_transform(args.roi_size, args.num_samples)
    unlabeled_crop = build_array_guided_crop_transform(
        args.roi_size, args.num_samples, extra_keys=("prior_prob", "global_x")
    )
    labeled_crop.set_random_state(seed=args.seed)
    unlabeled_crop.set_random_state(seed=args.seed + 1)
    write_json(os.path.join(run_dir, "train_config.json"), vars(args))
    best_loss = float("inf")
    history = []
    for epoch in range(1, args.max_epochs + 1):
        lr = get_current_lr(epoch, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        eta = args.unlabeled_loss_weight if epoch >= args.unlabeled_start_epoch and not args.gt_only else 0.0
        common = (args, device, epoch, use_amp)
        labeled = training_patches(labeled_cases, True, model, prior_eval_model, labeled_crop, *common)
        unlabeled = training_patches(unlabeled_cases, False, model, prior_eval_model, unlabeled_crop, *common)
        mixed = bool(unlabeled_cases and eta > 0)
        n_u = max(1, args.batchsize // 2)
        n_l = max(1, args.batchsize - n_u) if mixed else args.batchsize
        steps = mixed_steps = 0
        labeled_sum = total_sum = 0.0
        remaining = len(labeled_cases) * args.num_samples
        while True:
            u = list(islice(unlabeled, n_u)) if mixed else []
            if mixed and not u:
                if steps:
                    break
                mixed, n_l = False, args.batchsize
            if not mixed and remaining <= 0:
                break
            l = list(islice(labeled, n_l if mixed else min(n_l, remaining)))
            remaining -= len(l)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for samples, weight in ((l, 1.0), (u, eta)):
                if not samples:
                    continue
                images, labels = collate_patch_samples(samples, device)
                with cuda_autocast(True) if use_amp else nullcontext():
                    logits = model(images)[:, :3]
                    loss = compute_corefined_loss(corefined_criterion, logits, labels, "Stage III")
                scaler.scale(weight * loss).backward()
                value = loss.detach().item()
                total_sum += weight * value
                if samples is l:
                    labeled_sum += value
            scaler.step(optimizer)
            scaler.update()
            steps += 1
            mixed_steps += int(bool(u))
        labeled_mean = labeled_sum / steps
        best_loss = save_if_best(best_ckpt, model, optimizer, epoch, args,
                                 labeled_mean, best_loss, "labeled_training_loss")
        record = dict(epoch=epoch, lr=lr, steps=steps, mixed_steps=mixed_steps, eta=eta, loss=total_sum / steps,
                      labeled_loss=labeled_mean, best_labeled_loss=best_loss)
        history.append(record)
        write_json(os.path.join(run_dir, "train_history.json"), history)
        print(record)


def sanitize_run_name(name: Optional[str], default_name: str) -> str:
    run_name = str(name).strip() if name is not None else ""
    if run_name == "":
        return default_name
    return run_name.replace("%", "pct").replace(os.sep, "_").replace("/", "_")


def build_output_prefix(split_ratio: str, run_name: Optional[str], default_name: str) -> str:
    split_tag = split_ratio_to_tag(split_ratio)
    run_tag = sanitize_run_name(run_name, default_name)
    return run_tag if split_tag in run_tag.split("_") else f"{run_tag}_{split_tag}"


def get_current_unsup_weight(epoch: int, args) -> float:
    pseudo_start_epoch = max(1, int(args.pseudo_start_epoch))
    if epoch < pseudo_start_epoch:
        return 0.0
    return float(args.unsup_weight)


def stage_one_logits(logits: torch.Tensor) -> torch.Tensor:
    foreground = torch.logsumexp(logits[:, 1:3], dim=1, keepdim=True)
    return torch.cat((logits[:, :1], foreground), dim=1)


def stage_one_prediction(logits: torch.Tensor, class1_is_high_x: bool) -> np.ndarray:
    fg = stage_one_logits(logits).argmax(dim=1)[0].detach().cpu().numpy()
    high_x = np.arange(fg.shape[-1]) >= (fg.shape[-1] - 1) / 2
    sides = np.where(high_x == class1_is_high_x, 1, 2)
    return (fg * sides).astype(np.int16)


def backward_unsup_chunk(
    model: torch.nn.Module,
    samples: List[Dict[str, object]],
    unsup_criterion: DiceCELoss,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    current_unsup_weight: float,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.train()
    img_u, lbl_u = collate_patch_samples(samples, device)
    amp_ctx = cuda_autocast(enabled=True) if use_amp else nullcontext()
    with amp_ctx:
        binary_logits = stage_one_logits(model(img_u))
        loss_value = unsup_criterion(binary_logits, lbl_u)
        loss = float(current_unsup_weight) * loss_value
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return float(current_unsup_weight * float(loss_value.item()))


def train_unsup_stage(args) -> None:
    configure_torch_runtime(bool(args.deterministic))
    set_seed(int(args.seed))
    patch_monai_max_seed()

    dataset_root = os.path.abspath(args.dataset_root)
    split_json = args.split_json or os.path.join(dataset_root, "splits.json")
    unlabeled_labeled, unlabeled_cases = load_split_cases(dataset_root, split_json, args.split_ratio)
    if len(unlabeled_labeled) > 0:
        print(f"[unsup] ignoring {len(unlabeled_labeled)} labeled cases and training only on unlabeled data.")

    prefix = build_output_prefix(args.split_ratio, args.run_name, "unsup")
    run_dir = os.path.join(os.path.abspath(args.output_dir), prefix)
    os.makedirs(run_dir, exist_ok=True)
    best_ckpt = os.path.join(run_dir, "best_model.pth")

    if torch.cuda.is_available():
        gpu_idx = parse_gpu_index(args.gpu)
        if gpu_idx >= torch.cuda.device_count():
            raise ValueError(f"--gpu={args.gpu} is out of range. Available GPU indices: 0..{torch.cuda.device_count() - 1}")
        torch.cuda.set_device(gpu_idx)
        device = torch.device(f"cuda:{gpu_idx}")
    else:
        device = torch.device("cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    model = build_vista3d_model(in_channels=1, class_ids=(1, 2)).to(device)
    prior_eval_model = PriorNet(PriorNetConfig(quantile_weight=args.otsu_alpha))
    optimizer = AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = make_cuda_grad_scaler(enabled=use_amp)
    unsup_criterion = DiceCELoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)
    unsup_tf = build_array_train_transform(roi_size=args.roi_size, num_samples=int(args.num_samples))
    unsup_tf.set_random_state(seed=args.seed)
    best_loss = float("inf")
    unsup_micro_batch = max(1, int(args.batchsize))

    for epoch in range(1, int(args.max_epochs) + 1):
        current_lr = get_current_lr(epoch, args)
        for param_group in optimizer.param_groups:
            param_group["lr"] = float(current_lr)
        current_unsup_weight = get_current_unsup_weight(epoch, args)
        patch_buffer: List[Dict[str, object]] = []
        epoch_unsup_loss = 0.0
        unsup_train_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for case in tqdm(unlabeled_cases, desc=f"Unsup E{epoch}/{args.max_epochs}", leave=True, dynamic_ncols=True, mininterval=1.5):
            vol, meta = priornet.load_volume(case.image)
            _, foreground = prior_eval_model.anatomy_prior(vol, meta)
            if foreground.any() and current_unsup_weight > 0.0:
                aug_samples = ensure_sample_list(
                    unsup_tf(
                        {
                            "image": normalize_intensity_np(vol, args.norm_p_low, args.norm_p_high),
                            "label": foreground.astype(np.float32),
                        }
                    )
                )
                for sample in aug_samples:
                    patch_buffer.append(
                        {
                            "image": torch.as_tensor(sample["image"]).clone().float(),
                            "label": clone_label_tensor(sample["label"]),
                        }
                    )
                while len(patch_buffer) >= unsup_micro_batch:
                    chunk = patch_buffer[:unsup_micro_batch]
                    del patch_buffer[:unsup_micro_batch]
                    unsup_train_steps += 1
                    epoch_unsup_loss += backward_unsup_chunk(
                        model=model,
                        samples=chunk,
                        unsup_criterion=unsup_criterion,
                        optimizer=optimizer,
                        scaler=scaler,
                        current_unsup_weight=current_unsup_weight,
                        device=device,
                        use_amp=use_amp,
                    )

        if len(patch_buffer) > 0 and current_unsup_weight > 0.0:
            unsup_train_steps += 1
            epoch_unsup_loss += backward_unsup_chunk(
                model=model,
                samples=patch_buffer,
                unsup_criterion=unsup_criterion,
                optimizer=optimizer,
                scaler=scaler,
                current_unsup_weight=current_unsup_weight,
                device=device,
                use_amp=use_amp,
            )
        if unsup_train_steps:
            epoch_unsup_loss /= float(unsup_train_steps)
            best_loss = save_if_best(best_ckpt, model, optimizer, epoch, args, epoch_unsup_loss, best_loss)
        print(f"Epoch {epoch:03d} | unsup={epoch_unsup_loss:.4f} lr={current_lr:.2e}")
    if not np.isfinite(best_loss):
        raise RuntimeError("No Stage I training patches were processed.")


def train_sup_stage(args) -> None:
    configure_torch_runtime(bool(args.deterministic))
    set_seed(int(args.seed))
    patch_monai_max_seed()
    if not args.init_checkpoint:
        raise ValueError("--init-checkpoint is required for --stage sup.")

    dataset_root = os.path.abspath(args.dataset_root)
    split_json = args.split_json or os.path.join(dataset_root, "splits.json")
    labeled_cases, _ = load_split_cases(dataset_root, split_json, args.split_ratio)
    orientation_summary = summarize_orientation_consistency(labeled_cases, lateral_axis=int(args.lateral_axis))
    args.class1_is_high_x = bool(orientation_summary["increasing_toward"] == "left")

    prefix = build_output_prefix(args.split_ratio, args.run_name, "sup")
    run_dir = os.path.join(os.path.abspath(args.output_dir), prefix)
    os.makedirs(run_dir, exist_ok=True)
    best_ckpt = os.path.join(run_dir, "best_model.pth")

    if torch.cuda.is_available():
        gpu_idx = parse_gpu_index(args.gpu)
        if gpu_idx >= torch.cuda.device_count():
            raise ValueError(f"--gpu={args.gpu} is out of range. Available GPU indices: 0..{torch.cuda.device_count() - 1}")
        torch.cuda.set_device(gpu_idx)
        device = torch.device(f"cuda:{gpu_idx}")
    else:
        device = torch.device("cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    model = build_vista3d_model(in_channels=1, class_ids=(1, 2)).to(device)
    pretrained_ckpt = ensure_exists(os.path.abspath(args.init_checkpoint), "init checkpoint")
    pretrained_meta = load_pretrained_weights(model, pretrained_ckpt)
    print(
        f"Loaded checkpoint: {pretrained_ckpt} "
        f"(epoch={int(pretrained_meta.get('epoch', -1))}, split_ratio={pretrained_meta.get('args', {}).get('split_ratio', 'unknown')})"
    )
    optimizer = AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = make_cuda_grad_scaler(enabled=use_amp)
    sup_criterion = SideAwareDiceCELoss(
        lambda_dice=1.0,
        lambda_ce=1.0,
        lambda_swap=float(args.swap_loss_weight),
        lambda_centroid=float(args.centroid_loss_weight),
        centroid_margin=float(args.centroid_margin),
        lateral_axis=int(args.lateral_axis),
    )
    train_tf = build_train_transform(
        roi_size=args.roi_size,
        p_low=float(args.norm_p_low),
        p_high=float(args.norm_p_high),
        num_samples=int(args.num_samples),
    )
    train_tf.set_random_state(seed=args.seed)
    labeled_data = [{"image": c.image, "label": c.label} for c in labeled_cases]
    if labeled_data and len(labeled_data) < args.batchsize:
        labeled_data = [labeled_data[i % len(labeled_data)] for i in range(args.batchsize)]
    labeled_loader = build_loader(
        data=labeled_data,
        transform=train_tf,
        batch_size=max(1, int(args.batchsize)),
        workers=max(0, int(args.workers)),
        drop_last=False,
    )
    if labeled_loader is None:
        raise RuntimeError("No labeled cases found for supervised training.")

    best_loss = float("inf")
    for epoch in range(1, int(args.max_epochs) + 1):
        current_lr = get_current_lr(epoch, args)
        for param_group in optimizer.param_groups:
            param_group["lr"] = float(current_lr)
        model.train()
        epoch_sup_loss = 0.0
        sup_steps = len(labeled_loader)
        optimizer.zero_grad(set_to_none=True)
        for batch_l in tqdm(labeled_loader, desc=f"Sup E{epoch}/{args.max_epochs}", leave=True, dynamic_ncols=True, mininterval=1.5):
            img_l = batch_l["image"].to(device=device, dtype=torch.float32)
            lbl_l = batch_l["label"].to(device=device, dtype=torch.long)
            amp_ctx = cuda_autocast(enabled=True) if use_amp else nullcontext()
            with amp_ctx:
                logit_l = model(img_l)
                loss_sup = sup_criterion(logit_l, lbl_l)
            scaler.scale(loss_sup).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            epoch_sup_loss += float(loss_sup.item())
        epoch_sup_loss /= max(1, sup_steps)

        best_loss = save_if_best(best_ckpt, model, optimizer, epoch, args, epoch_sup_loss, best_loss)
        print(f"Epoch {epoch:03d} | sup={epoch_sup_loss:.4f} lr={current_lr:.2e}")


def apply_stage_defaults(args) -> None:
    toothfairy = args.dataset == "toothfairy3"
    if args.dataset_root is None:
        args.dataset_root = "data/ToothFairy3" if toothfairy else DEFAULT_DATASET_ROOT
    if args.max_epochs is None:
        args.max_epochs = 150 if toothfairy or args.stage == "corefined" else 50
    if args.batchsize is None:
        args.batchsize = 16 if toothfairy else 4


def train(args) -> None:
    apply_stage_defaults(args)
    if str(args.stage) == "unsup":
        train_unsup_stage(args)
    elif str(args.stage) == "sup":
        train_sup_stage(args)
    elif str(args.stage) == "corefined":
        train_corefined_stage(args)
    else:
        raise ValueError(f"Unsupported stage: {args.stage}")


def parse_train_args():
    parser = argparse.ArgumentParser(description="APRNet unified training entry")
    parser.add_argument("--stage", type=str, required=True, choices=["unsup", "sup", "corefined"])
    parser.add_argument("--dataset", type=str.lower, choices=["nasalseg", "toothfairy3"], default="nasalseg")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--split-json", type=str, default=None, help="Default: <dataset-root>/splits.json")
    parser.add_argument("--split-ratio", required=True, help="Training subset key in splits.json")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--batchsize", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=1, help="RandCropByPosNegLabeld num_samples")
    parser.add_argument("--roi-size", type=int, nargs=3, default=[96, 96, 96])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sw-batch", type=int, default=1)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--lr-warmup-epochs", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--unsup-weight", type=float, default=1.0)
    parser.add_argument("--swap-loss-weight", type=float, default=0.5)
    parser.add_argument("--centroid-loss-weight", type=float, default=0.2)
    parser.add_argument("--centroid-margin", type=float, default=0.05)
    parser.add_argument("--lateral-axis", type=int, default=-1)
    parser.add_argument(
        "--unlabeled-loss-weight",
        type=float,
        default=0.25,
        help="Relative loss weight applied to pseudo-labeled unlabeled co-refined patches.",
    )
    parser.add_argument(
        "--unlabeled-start-epoch",
        type=int,
        default=11,
        help="First epoch that allows unlabeled pseudo-guided co-refinement patches to enter training.",
    )
    parser.add_argument(
        "--gt-only",
        action="store_true",
        help="Disable unlabeled co-refined training and keep only GT-guided labeled patches.",
    )
    parser.add_argument("--otsu-alpha", type=float, default=0.30, help="Quantile weight in the air threshold mixture.")
    parser.add_argument("--norm-p-low", type=float, default=1.0)
    parser.add_argument("--norm-p-high", type=float, default=99.0)

    parser.add_argument("--pseudo-start-epoch", type=int, default=1)
    parser.add_argument("--pseudo-min-component", type=int, default=150)
    parser.add_argument(
        "--pseudo-train-min-vox",
        type=int,
        default=1000,
        help="Reject unlabeled pseudo patches whose foreground voxels are below this size.",
    )
    parser.add_argument("--pseudo-fg-anneal-epochs", type=int, default=30)
    parser.add_argument("--pseudo-fg-vista-reliance-start", type=float, default=0.0)
    parser.add_argument("--pseudo-fg-vista-reliance-end", type=float, default=1.0)
    parser.add_argument("--pseudo-fg-seed-thr-bonus", type=float, default=0.15)
    parser.add_argument("--pseudo-bg-seed-thr-bonus", type=float, default=0.05)
    parser.add_argument("--pseudo-structure-score-thr", type=float, default=0.30)
    parser.add_argument("--pseudo-side-relaxed-score-thr", type=float, default=0.18)
    parser.add_argument("--pseudo-class-anneal-epochs", type=int, default=30)
    parser.add_argument("--pseudo-vista-reliance-start", type=float, default=0.10)
    parser.add_argument("--pseudo-vista-reliance-end", type=float, default=0.95)
    parser.add_argument("--pseudo-midline-low", type=float, default=0.45)
    parser.add_argument("--pseudo-midline-high", type=float, default=0.55)

    parser.add_argument("--vista-fg-seed-thr", type=float, default=0.75)
    parser.add_argument("--vista-bg-seed-thr", type=float, default=0.90)
    parser.add_argument("--vista-cls-seed-thr", type=float, default=0.60)
    parser.add_argument("--fusion-epochs", type=int, default=30)
    parser.add_argument("--vista-seed-boost", type=float, default=2.0)

    parser.add_argument("--crf-iters", type=int, default=5)
    parser.add_argument("--crf-bilateral-weight", type=float, default=1.0)
    parser.add_argument("--crf-gaussian-weight", type=float, default=1.0)
    parser.add_argument("--crf-bilateral-spatial-sigma", type=float, default=5.0)
    parser.add_argument("--crf-bilateral-color-sigma", type=float, default=0.5)
    parser.add_argument("--crf-gaussian-spatial-sigma", type=float, default=5.0)
    parser.add_argument("--crf-roi-margin", type=int, default=6)

    parser.add_argument("--default-prob-thr", type=float, default=0.15)
    parser.add_argument("--sweep-start", type=float, default=0.05)
    parser.add_argument("--sweep-end", type=float, default=0.55)
    parser.add_argument("--sweep-step", type=float, default=0.02)
    parser.add_argument("--guidance-min-vox", type=int, default=128)



    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Required for stage sup/corefined.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--gpu", type=str, default="0", help="GPU index, e.g. 0 or cuda:0")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic PyTorch and cuDNN settings.",
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_train_args()
    train(args)
