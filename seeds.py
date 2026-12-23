"""One seed per random component, derived from BASE_SEED, the fold and the model seed (formulas of the reported runs)."""
import random

import numpy as np
import torch

import config

_CROSS_FIT_SEED_STREAM = 2026       # second word of the cross-fitting generator's seed
_VERSION_DRAW_SEED_STREAM = 2027    # second word of the per-epoch version generator's seed
_STRUCTURED_MASK_SEED_STREAM = 2028 # second word of the structured VGAE mask generator's seed
_PERIODIC_VALIDATION_SEED_STREAM = 2029  # second word of the periodic-encoding validation hold-out generator's seed
_CASE_STUDY_NEGATIVE_SEED_STREAM = 2030  # second word of the case study's uniform training negative generator's seed
QUANTILE_TRANSFORM_SEED = 0


def seed_global_generators(seed):
    """Seed Python's, NumPy's and torch's global generators (torch's draws the classifier's initial weights, its
    dropout masks and its batch order)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_vgae_seed(fold_index, seed_index):
    return config.BASE_SEED + 100 * fold_index + 1 + 10000 * seed_index


def compute_graphmae_seed(fold_index, seed_index):
    return config.BASE_SEED + 100 * fold_index + 2 + 10000 * seed_index


def compute_pair_classifier_seed(fold_index, seed_index):
    return config.BASE_SEED + fold_index + 10000 * seed_index


def compute_cross_fit_seed(fold_index, seed_index):
    return [config.BASE_SEED + 7 * fold_index + 1000 * seed_index, _CROSS_FIT_SEED_STREAM]


def compute_version_draw_seed(fold_index, seed_index):
    return [config.BASE_SEED + 7 * fold_index + 1000 * seed_index, _VERSION_DRAW_SEED_STREAM]


def compute_validation_split_seed(fold_index):
    return config.BASE_SEED + fold_index


def compute_periodic_validation_split_seed(fold_index, seed_index):
    """Seed of the validation hold-out on which the periodic encoding settings are chosen."""
    return [config.BASE_SEED + 7 * fold_index + 1000 * seed_index, _PERIODIC_VALIDATION_SEED_STREAM]


def compute_mixed_negative_seed(fold_index):
    return 1000 + fold_index


def compute_degree_matched_negative_seed():
    return config.BASE_SEED


def compute_case_study_negative_seed(seed_index):
    """Seed of the uniform training negatives the case study draws on the full graph (run_case_study.py)."""
    return [config.BASE_SEED + 1000 * seed_index, _CASE_STUDY_NEGATIVE_SEED_STREAM]


def compute_structured_mask_seed(vgae_seed, epoch_index):
    """Seed of the units the structured-mask VGAE hides in one epoch (drawn anew every epoch)."""
    return [vgae_seed, _STRUCTURED_MASK_SEED_STREAM, epoch_index]
