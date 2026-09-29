# dataloader/augmentations/lanes.py
import albumentations as A
from Models.data_utils.lite_models.augmentation.BaseAugmentation import BaseAugmentation
import cv2

class LanesAugmentation(BaseAugmentation):
    def _build_native_random_crop_transforms(
        self,
        crop_h: int,
        crop_w: int,
        scale_min: float,
        scale_max: float,
        mask_pad_value: int,
    ):
        """Native albumentations multi-scale + pad + random crop."""
        scale_limit = (float(scale_min) - 1.0, float(scale_max) - 1.0)
        return [
            A.RandomScale(
                scale_limit=scale_limit,
                interpolation=cv2.INTER_LINEAR,
                p=1.0,
            ),
            A.PadIfNeeded(
                min_height=crop_h,
                min_width=crop_w,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                mask_value=mask_pad_value,
            ),
            A.RandomCrop(height=crop_h, width=crop_w),
        ]

    def _build_color_transforms(self):
        """Build image-only color transforms from cfg.color_aug."""
        color_cfg = self.cfg.get("color_aug", {}) or {}
        if not bool(color_cfg.get("enabled", False)):
            return []

        tfs = []

        cj = color_cfg.get("color_jitter", [0.2, 0.2, 0.2, 0.1])
        if isinstance(cj, (list, tuple)) and len(cj) == 4:
            tfs.append(
                A.ColorJitter(
                    brightness=float(cj[0]),
                    contrast=float(cj[1]),
                    saturation=float(cj[2]),
                    hue=float(cj[3]),
                    p=float(color_cfg.get("p_color_jitter", 0.0)),
                )
            )

        hsv = color_cfg.get("hsv_shift_limit", [10, 20, 20])
        if isinstance(hsv, (list, tuple)) and len(hsv) == 3:
            tfs.append(
                A.HueSaturationValue(
                    hue_shift_limit=int(hsv[0]),
                    sat_shift_limit=int(hsv[1]),
                    val_shift_limit=int(hsv[2]),
                    p=float(color_cfg.get("p_hsv", 0.0)),
                )
            )

        gamma_limit = color_cfg.get("random_gamma_limit", [80, 120])
        if isinstance(gamma_limit, (list, tuple)) and len(gamma_limit) == 2:
            tfs.append(
                A.RandomGamma(
                    gamma_limit=(int(gamma_limit[0]), int(gamma_limit[1])),
                    p=float(color_cfg.get("p_gamma", 0.0)),
                )
            )

        clahe_limit = color_cfg.get("clahe_clip_limit", [1.0, 4.0])
        clahe_grid = color_cfg.get("clahe_tile_grid_size", [8, 8])
        if (
            isinstance(clahe_limit, (list, tuple))
            and len(clahe_limit) == 2
            and isinstance(clahe_grid, (list, tuple))
            and len(clahe_grid) == 2
        ):
            tfs.append(
                A.CLAHE(
                    clip_limit=(float(clahe_limit[0]), float(clahe_limit[1])),
                    tile_grid_size=(int(clahe_grid[0]), int(clahe_grid[1])),
                    p=float(color_cfg.get("p_clahe", 0.0)),
                )
            )

        tfs.append(
            A.ToGray(
                num_output_channels=3,
                p=float(color_cfg.get("to_gray_prob", 0.0)),
            )
        )
        tfs.append(
            A.ChannelShuffle(
                p=float(color_cfg.get("p_channel_shuffle", 0.0)),
            )
        )

        return tfs

    def _build_weather_blur_compression_transforms(self):
        tfs = []

        weather_cfg = self.cfg.get("weather_aug", {}) or {}
        if bool(weather_cfg.get("enabled", False)):
            weather_p = float(weather_cfg.get("prob", 0.0))
            if weather_p > 0:
                tfs.append(
                    A.OneOf(
                        [
                            A.RandomFog(p=1.0),
                            A.RandomRain(p=1.0),
                            A.RandomSunFlare(p=1.0),
                            A.RandomShadow(p=1.0),
                        ],
                        p=weather_p,
                    )
                )

        blur_cfg = self.cfg.get("blur_aug", {}) or {}
        if bool(blur_cfg.get("enabled", False)):
            blur_p = float(blur_cfg.get("prob", 0.0))
            if blur_p > 0:
                tfs.append(
                    A.OneOf(
                        [
                            A.MotionBlur(p=1.0),
                            A.GaussianBlur(p=1.0),
                            A.GaussNoise(p=1.0),
                        ],
                        p=blur_p,
                    )
                )

        compression_cfg = self.cfg.get("compression_aug", {}) or {}
        if bool(compression_cfg.get("enabled", False)):
            tfs.append(
                A.ImageCompression(
                    p=float(compression_cfg.get("prob", 0.0)),
                )
            )

        return tfs

    def _build(self):
        tfs = []
        mode = self.cfg.get("rescaling", {}).get("mode", "fixed_resize")


        #Albumentations Resize interpolation. Default is cv2.INTER_LINEAR for images and cv2.INTER_NEAREST for masks
        if self.mode == "train":
            if mode == "fixed_resize":
                tfs.append(
                    A.Resize(
                        height=int(self.cfg["rescaling"]["height"]),
                        width=int(self.cfg["rescaling"]["width"]),
                    )
                )

            elif mode == "random_crop":
                crop_h = int(self.cfg["rescaling"]["height"])
                crop_w = int(self.cfg["rescaling"]["width"])
                scale_min, scale_max = self.cfg["rescaling"]["scale_range"]
                tfs.extend(
                    self._build_native_random_crop_transforms(
                        crop_h=crop_h,
                        crop_w=crop_w,
                        scale_min=float(scale_min),
                        scale_max=float(scale_max),
                        mask_pad_value=0,
                    )
                )

            else:
                raise ValueError(f"Unknown lane detection mode: {mode}")

            # Faster native geometric transforms
            tfs.extend(
                [
                    A.HorizontalFlip(p=0.5),
                    A.ShiftScaleRotate(
                        shift_limit=0.05,
                        scale_limit=0.15,
                        rotate_limit=3,
                        border_mode=0,
                        p=0.4,
                    ),
                    A.Perspective(
                        scale=(0.02, 0.06),
                        p=0.3,
                    ),
                ]
            )

            # image-only color/lighting/weather/blur/compression
            tfs.extend(self._build_color_transforms())
            tfs.extend(self._build_weather_blur_compression_transforms())

        else:
            # validation / test
            if mode == "fixed_resize":
                # explicit fixed-res validation (if you really want it)
                tfs.append(
                    A.Resize(
                        height=int(self.cfg["rescaling"]["height"]),
                        width=int(self.cfg["rescaling"]["width"]),
                    )
                )

            else:
                # NO crop, NO resize
                # only pad to make H,W divisible by output stride (e.g. 16)
                output_stride = 16      #used by deeplabv3plus

                tfs.append(
                    A.PadIfNeeded(
                        min_height=None,
                        min_width=None,
                        pad_height_divisor=output_stride,
                        pad_width_divisor=output_stride,
                        border_mode=cv2.BORDER_CONSTANT,
                        value=0,          # image padding
                        mask_value=0,     # keep padded mask pixels black/background
                    )
                )

        self.transform = A.ReplayCompose(tfs)

    def apply_augmentation(self, image, label, dataset_name=None):
        # 1) remove car hood
        image, label = self._remove_car_hood(image, label, dataset_name)

        # 2) geometry (image+label)
        out = self.transform(image=image, mask=label)
        image, label = out["image"], out["mask"]

        # #check if flip has been applied. if so, swap the lane labels for class0 and class1 (left -> right, right --> left)
        # # --------------------------------------------------
        # # Check if HorizontalFlip was applied
        # # --------------------------------------------------
        # # TODO: Deepak | If class labels are provided, they have to be flipped too
        # flip_applied = False
        # for t in out["replay"]["transforms"]:
        #     if t["__class_fullname__"].endswith("HorizontalFlip") and t["applied"]:
        #         flip_applied = True
        #         break

        # # --------------------------------------------------
        # # If flipped → swap left/right channels
        # # --------------------------------------------------
        # if flip_applied:
        #     # label shape is [H, W, 3] at this stage
        #     label = label.copy()
        #     label[..., [0, 1]] = label[..., [1, 0]]
        #     # print("[LanesAugmentation] Applied HorizontalFlip, swapped left/right lane channels.")


        # 3) noise + normalize (image only)
        image = self._apply_noise_img(image)
        image = self._apply_normalize(image)

        return image, label
