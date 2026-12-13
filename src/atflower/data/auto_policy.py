"""
Auto-Adaptive Augmentation Policy Calculator for ATFlower (Rule 8).

Inspects real `train` split class counts (`n_min`, `n_max`, `imbalance_ratio`) and
deterministically calculates:
  1. Whether Layer 2 (Train-Only Offline Class Balancing) should run and its exact
     `target_min_per_class` (capped to avoid overfitting any minority class).
  2. Which Layer 1 (Quality-Safe Online YOLO Augmentation) preset is optimal
     (`flower_strong_safe` | `flower_balanced` | `minimal`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from atflower.config import ONLINE_AUGMENT_PRESETS, OfflineAugmentConfig


@dataclass(frozen=True)
class AutoAugmentationDecision:
    offline_mode_requested: str
    offline_enabled: bool
    target_min_per_class: int
    max_aug_per_image: int
    online_preset_requested: str
    recommended_online_preset: str
    online_params: dict[str, float | int]
    train_total_original: int
    min_class_count: int
    max_class_count: int
    imbalance_ratio: float
    rationale: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "offline_mode_requested": self.offline_mode_requested,
            "offline_enabled": self.offline_enabled,
            "target_min_per_class": self.target_min_per_class,
            "max_aug_per_image": self.max_aug_per_image,
            "online_preset_requested": self.online_preset_requested,
            "recommended_online_preset": self.recommended_online_preset,
            "online_params": dict(self.online_params),
            "train_total_original": self.train_total_original,
            "min_class_count": self.min_class_count,
            "max_class_count": self.max_class_count,
            "imbalance_ratio": round(self.imbalance_ratio, 3),
            "rationale": list(self.rationale),
        }


def _ceil_to_10(value: float) -> int:
    return int(math.ceil(value / 10.0) * 10)


def compute_auto_augmentation_policy(
    train_class_image_counts: dict[int, int],
    offline_cfg: OfflineAugmentConfig,
    online_preset_requested: str = "auto",
) -> AutoAugmentationDecision:
    """
    Deterministically compute optimal Layer 1 & Layer 2 augmentation policy from real `train` stats.
    """
    non_zero_counts = [cnt for cid, cnt in train_class_image_counts.items() if cid >= 0 and cnt > 0]
    total_train = sum(non_zero_counts)
    n_min = min(non_zero_counts) if non_zero_counts else 0
    n_max = max(non_zero_counts) if non_zero_counts else 0
    imbalance = (n_max / n_min) if n_min > 0 else 1.0

    rationale: list[str] = [
        f"Train split stats: total={total_train} imgs, min_class={n_min}, max_class={n_max}, imbalance={imbalance:.2f}x"
    ]

    # --- Layer 2: Offline Class-Balanced Oversampling Decision ---
    max_aug = offline_cfg.max_aug_per_image
    if offline_cfg.mode == "off" or n_min == 0:
        offline_enabled = False
        target = 0
        rationale.append("Layer 2 Offline Balancing disabled (mode='off' or empty train split).")
    elif offline_cfg.mode == "custom":
        target = int(offline_cfg.custom_target_per_class)
        offline_enabled = target > 0
        rationale.append(
            f"Layer 2 Offline Balancing set manually (mode='custom'): target_min_per_class={target}."
        )
    else:  # mode == "auto"
        if n_min >= 300 and imbalance <= 1.3:
            offline_enabled = False
            target = 0
            rationale.append(
                "Auto-decision: dataset is already large and balanced (n_min >= 300, R <= 1.3) -> "
                "disabled offline oversampling to save Colab I/O & storage."
            )
        else:
            raw_target = max(150.0, 1.5 * n_max)
            clamped = max(120, min(300, _ceil_to_10(raw_target)))
            anti_overfit_cap = n_min * (1 + max_aug)
            target = min(clamped, anti_overfit_cap)
            offline_enabled = target > n_min
            rationale.append(
                f"Auto-decision: small/imbalanced train set (n_min={n_min}, n_max={n_max}, R={imbalance:.2f}x) -> "
                f"enabled Layer 2 offline balancing with target_min_per_class={target} "
                f"(cap <= {1 + max_aug}x per original image)."
            )

    # --- Layer 1: Quality-Safe Online YOLO Augmentation Decision ---
    if online_preset_requested == "auto":
        if n_min < 50 or total_train < 500:
            chosen_preset = "flower_strong_safe"
            rationale.append(
                f"Auto-decision: very small minority class (n_min={n_min} < 50) -> "
                "selected 'flower_strong_safe' (strong geometry + strict hsv_h=0.008 for Good/Bad safety)."
            )
        elif n_min < 200:
            chosen_preset = "flower_balanced"
            rationale.append(
                f"Auto-decision: medium-small train set (50 <= n_min={n_min} < 200) -> "
                "selected 'flower_balanced' (balanced geometry + strict hsv_h=0.008)."
            )
        else:
            chosen_preset = "minimal"
            rationale.append(
                f"Auto-decision: large train set (n_min={n_min} >= 200) -> "
                "selected 'minimal' light augmentation."
            )
    else:
        chosen_preset = online_preset_requested
        rationale.append(f"Online YOLO preset set explicitly to '{chosen_preset}'.")

    online_params = dict(ONLINE_AUGMENT_PRESETS.get(chosen_preset, ONLINE_AUGMENT_PRESETS["flower_balanced"]))

    return AutoAugmentationDecision(
        offline_mode_requested=offline_cfg.mode,
        offline_enabled=offline_enabled,
        target_min_per_class=target,
        max_aug_per_image=max_aug,
        online_preset_requested=online_preset_requested,
        recommended_online_preset=chosen_preset,
        online_params=online_params,
        train_total_original=total_train,
        min_class_count=n_min,
        max_class_count=n_max,
        imbalance_ratio=imbalance,
        rationale=rationale,
    )
