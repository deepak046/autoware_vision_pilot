# dataloader/augmentations/factory.py

from Models.data_utils.lite_models.augmentation.lanes import LanesAugmentation


def build_aug(data_type: str, cfg: dict, mode: str, pseudo_labeling: bool = False):
    data_type = data_type.upper()

    if data_type == "LANE_DETECTION":
        return LanesAugmentation(mode, cfg)
    else:
        raise ValueError(f"Unsupported data_type: {data_type}")
