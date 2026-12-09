from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.special import expit


@dataclass
class PriorNetConfig:
    tissue_hu_threshold: float = -300.0
    head_closing_mm: float = 7.0
    air_quantile: float = 0.08
    air_threshold_min_hu: float = -1024.0
    air_threshold_max_hu: float = -350.0
    quantile_weight: float = 0.30
    air_cut_min_hu: float = -900.0
    air_cut_max_hu: float = -550.0
    probability_reference_threshold: float = 0.10
    probability_sharpness_hu: float = 120.0


class PriorNet:
    def __init__(self, cfg: PriorNetConfig | None = None):
        self.cfg = cfg or PriorNetConfig()

    @staticmethod
    def load_volume(path: str) -> tuple[np.ndarray, dict]:
        image = sitk.ReadImage(path, sitk.sitkFloat32)
        return sitk.GetArrayFromImage(image), {"sitk_image": image}

    @staticmethod
    def save_volume(path: str, vol: np.ndarray, meta: dict) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(vol)
        image.CopyInformation(meta["sitk_image"])
        sitk.WriteImage(image, str(path))

    @staticmethod
    def get_spacing_mm(meta: dict) -> tuple[float, float, float]:
        return tuple(reversed(meta["sitk_image"].GetSpacing()))

    def _head_mask(self, image: sitk.Image) -> sitk.Image:
        tissue = image > self.cfg.tissue_hu_threshold
        components = sitk.ConnectedComponent(tissue, False)
        head = sitk.RelabelComponent(components, sortByObjectSize=True) == 1
        radius = [max(1, round(self.cfg.head_closing_mm / s)) for s in image.GetSpacing()]
        return sitk.BinaryFillhole(sitk.BinaryMorphologicalClosing(head, radius))

    def anatomy_prior(self, vol: np.ndarray, meta: dict) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        image = meta["sitk_image"]
        mask = self._head_mask(image)
        head = sitk.GetArrayFromImage(mask).astype(bool)
        if not head.any():
            raise ValueError("No head tissue found. Check the raw intensity scale.")

        otsu = sitk.OtsuThresholdImageFilter()
        otsu.SetMaskValue(1)
        otsu.Execute(image, mask)
        tq = np.clip(
            np.quantile(vol[head], cfg.air_quantile),
            cfg.air_threshold_min_hu,
            cfg.air_threshold_max_hu,
        )
        alpha = cfg.quantile_weight
        cut = np.clip(
            alpha * tq + (1 - alpha) * otsu.GetThreshold(),
            cfg.air_cut_min_hu,
            cfg.air_cut_max_hu,
        )
        tau = cfg.probability_reference_threshold
        center = cut + cfg.probability_sharpness_hu * np.log(tau / (1 - tau))
        evidence = expit((np.float32(center) - vol) / cfg.probability_sharpness_hu)

        air = head & (vol < cut)
        exterior = ndi.binary_propagation(np.zeros_like(air), mask=air, border_value=1)
        foreground = ndi.binary_fill_holes(air & ~exterior)
        return evidence.astype(np.float32, copy=False), foreground


priornet = PriorNet()
