"""Face liveness / anti-spoofing using Silent-Face-Anti-Spoofing."""

from __future__ import annotations

from collections import OrderedDict
import logging
from pathlib import Path
import threading

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import settings
from detector import detect_faces

logger = logging.getLogger("facewatch.liveness")

DEFAULT_MODEL_DIR = Path("models/anti_spoof")
_DEFAULT_WEIGHT_URLS: dict[str, str] = {
    "2.7_80x80_MiniFASNetV2.pth": (
        "https://raw.githubusercontent.com/minivision-ai/"
        "Silent-Face-Anti-Spoofing/master/resources/anti_spoof_models/"
        "2.7_80x80_MiniFASNetV2.pth"
    ),
    "4_0_0_80x80_MiniFASNetV1SE.pth": (
        "https://raw.githubusercontent.com/minivision-ai/"
        "Silent-Face-Anti-Spoofing/master/resources/anti_spoof_models/"
        "4_0_0_80x80_MiniFASNetV1SE.pth"
    ),
}

_MODEL_LOCK = threading.Lock()
_cached_models: list[tuple[nn.Module, int, int, float | None]] | None = None
_cached_model_dir: Path | None = None


class _Flatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class _ConvBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel: tuple[int, int] = (1, 1),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_c,
            out_c,
            kernel_size=kernel,
            groups=groups,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_c)
        self.prelu = nn.PReLU(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prelu(self.bn(self.conv(x)))


class _LinearBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel: tuple[int, int] = (1, 1),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_c,
            out_channels=out_c,
            kernel_size=kernel,
            groups=groups,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class _DepthWise(nn.Module):
    def __init__(
        self,
        c1: tuple[int, int],
        c2: tuple[int, int],
        c3: tuple[int, int],
        residual: bool = False,
        kernel: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (2, 2),
        padding: tuple[int, int] = (1, 1),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = _ConvBlock(
            c1[0], out_c=c1[1], kernel=(1, 1), padding=(0, 0), stride=(1, 1)
        )
        self.conv_dw = _ConvBlock(
            c2[0],
            c2[1],
            groups=c2[0],
            kernel=kernel,
            padding=padding,
            stride=stride,
        )
        self.project = _LinearBlock(
            c3[0], c3[1], kernel=(1, 1), padding=(0, 0), stride=(1, 1)
        )
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.project(self.conv_dw(self.conv(x)))
        return x + out if self.residual else out


class _SEModule(nn.Module):
    def __init__(self, channels: int, reduction: int) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(
            channels,
            channels // reduction,
            kernel_size=1,
            padding=0,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(
            channels // reduction,
            channels,
            kernel_size=1,
            padding=0,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.sigmoid(
            self.bn2(self.fc2(self.relu(self.bn1(self.fc1(self.avg_pool(x))))))
        )
        return x * scale


class _DepthWiseSE(nn.Module):
    def __init__(
        self,
        c1: tuple[int, int],
        c2: tuple[int, int],
        c3: tuple[int, int],
        residual: bool = False,
        kernel: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (2, 2),
        padding: tuple[int, int] = (1, 1),
        groups: int = 1,
        se_reduct: int = 8,
    ) -> None:
        super().__init__()
        self.conv = _ConvBlock(
            c1[0], out_c=c1[1], kernel=(1, 1), padding=(0, 0), stride=(1, 1)
        )
        self.conv_dw = _ConvBlock(
            c2[0],
            c2[1],
            groups=c2[0],
            kernel=kernel,
            padding=padding,
            stride=stride,
        )
        self.project = _LinearBlock(
            c3[0], c3[1], kernel=(1, 1), padding=(0, 0), stride=(1, 1)
        )
        self.residual = residual
        self.se_module = _SEModule(c3[1], se_reduct)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.project(self.conv_dw(self.conv(x)))
        if self.residual:
            return x + self.se_module(out)
        return out


class _Residual(nn.Module):
    def __init__(
        self,
        c1: list[tuple[int, int]],
        c2: list[tuple[int, int]],
        c3: list[tuple[int, int]],
        num_block: int,
        groups: int,
        kernel: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        modules = [
            _DepthWise(
                c1[i],
                c2[i],
                c3[i],
                residual=True,
                kernel=kernel,
                padding=padding,
                stride=stride,
                groups=groups,
            )
            for i in range(num_block)
        ]
        self.model = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _ResidualSE(nn.Module):
    def __init__(
        self,
        c1: list[tuple[int, int]],
        c2: list[tuple[int, int]],
        c3: list[tuple[int, int]],
        num_block: int,
        groups: int,
        kernel: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (1, 1),
        se_reduct: int = 4,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        for i in range(num_block):
            if i == num_block - 1:
                modules.append(
                    _DepthWiseSE(
                        c1[i],
                        c2[i],
                        c3[i],
                        residual=True,
                        kernel=kernel,
                        padding=padding,
                        stride=stride,
                        groups=groups,
                        se_reduct=se_reduct,
                    )
                )
            else:
                modules.append(
                    _DepthWise(
                        c1[i],
                        c2[i],
                        c3[i],
                        residual=True,
                        kernel=kernel,
                        padding=padding,
                        stride=stride,
                        groups=groups,
                    )
                )
        self.model = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


PairList = list[tuple[int, int]]


def _triple_tuples(
    keep: list[int], start: int, count: int
) -> tuple[PairList, PairList, PairList]:
    c1 = [(keep[start + 3 * i], keep[start + 3 * i + 1]) for i in range(count)]
    c2 = [
        (keep[start + 3 * i + 1], keep[start + 3 * i + 2])
        for i in range(count)
    ]
    c3 = [
        (keep[start + 3 * i + 2], keep[start + 3 * i + 3])
        for i in range(count)
    ]
    return c1, c2, c3


class MiniFASNet(nn.Module):
    """Silent-Face-Anti-Spoofing MiniFASNet architecture."""

    def __init__(
        self,
        keep: list[int],
        embedding_size: int = 128,
        conv6_kernel: tuple[int, int] = (7, 7),
        drop_p: float = 0.0,
        num_classes: int = 3,
        img_channel: int = 3,
    ) -> None:
        super().__init__()
        self.embedding_size = embedding_size
        self.conv1 = _ConvBlock(
            img_channel, keep[0], kernel=(3, 3), stride=(2, 2), padding=(1, 1)
        )
        self.conv2_dw = _ConvBlock(
            keep[0],
            keep[1],
            kernel=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            groups=keep[1],
        )
        self.conv_23 = _DepthWise(
            (keep[1], keep[2]),
            (keep[2], keep[3]),
            (keep[3], keep[4]),
            kernel=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            groups=keep[3],
        )
        c1, c2, c3 = _triple_tuples(keep, 4, 4)
        self.conv_3 = _Residual(
            c1,
            c2,
            c3,
            num_block=4,
            groups=keep[4],
            kernel=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
        )
        self.conv_34 = _DepthWise(
            (keep[16], keep[17]),
            (keep[17], keep[18]),
            (keep[18], keep[19]),
            kernel=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            groups=keep[19],
        )
        c1, c2, c3 = _triple_tuples(keep, 19, 6)
        self.conv_4 = _Residual(
            c1,
            c2,
            c3,
            num_block=6,
            groups=keep[19],
            kernel=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
        )
        self.conv_45 = _DepthWise(
            (keep[37], keep[38]),
            (keep[38], keep[39]),
            (keep[39], keep[40]),
            kernel=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
            groups=keep[40],
        )
        c1, c2, c3 = _triple_tuples(keep, 40, 2)
        self.conv_5 = _Residual(
            c1,
            c2,
            c3,
            num_block=2,
            groups=keep[40],
            kernel=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
        )
        self.conv_6_sep = _ConvBlock(
            keep[46], keep[47], kernel=(1, 1), stride=(1, 1), padding=(0, 0)
        )
        self.conv_6_dw = _LinearBlock(
            keep[47],
            keep[48],
            groups=keep[48],
            kernel=conv6_kernel,
            stride=(1, 1),
            padding=(0, 0),
        )
        self.conv_6_flatten = _Flatten()
        self.linear = nn.Linear(512, embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size)
        self.drop = nn.Dropout(p=drop_p)
        self.prob = nn.Linear(embedding_size, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2_dw(out)
        out = self.conv_23(out)
        out = self.conv_3(out)
        out = self.conv_34(out)
        out = self.conv_4(out)
        out = self.conv_45(out)
        out = self.conv_5(out)
        out = self.conv_6_sep(out)
        out = self.conv_6_dw(out)
        out = self.conv_6_flatten(out)
        if self.embedding_size != 512:
            out = self.linear(out)
        out = self.bn(out)
        out = self.drop(out)
        return self.prob(out)


class MiniFASNetSE(MiniFASNet):
    """Squeeze-and-Excitation variant of MiniFASNet."""

    def __init__(
        self,
        keep: list[int],
        embedding_size: int = 128,
        conv6_kernel: tuple[int, int] = (7, 7),
        drop_p: float = 0.75,
        num_classes: int = 3,
        img_channel: int = 3,
    ) -> None:
        super().__init__(
            keep=keep,
            embedding_size=embedding_size,
            conv6_kernel=conv6_kernel,
            drop_p=drop_p,
            num_classes=num_classes,
            img_channel=img_channel,
        )
        c1, c2, c3 = _triple_tuples(keep, 4, 4)
        self.conv_3 = _ResidualSE(
            c1,
            c2,
            c3,
            num_block=4,
            groups=keep[4],
            kernel=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
        )
        c1, c2, c3 = _triple_tuples(keep, 19, 6)
        self.conv_4 = _ResidualSE(
            c1,
            c2,
            c3,
            num_block=6,
            groups=keep[19],
            kernel=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
        )
        c1, c2, c3 = _triple_tuples(keep, 40, 2)
        self.conv_5 = _ResidualSE(
            c1,
            c2,
            c3,
            num_block=2,
            groups=keep[40],
            kernel=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
        )


_KEEP_DICT: dict[str, list[int]] = {
    "1.8M": [
        32, 32, 103, 103, 64, 13, 13, 64, 26, 26,
        64, 13, 13, 64, 52, 52, 64, 231, 231, 128,
        154, 154, 128, 52, 52, 128, 26, 26, 128, 52,
        52, 128, 26, 26, 128, 26, 26, 128, 308, 308,
        128, 26, 26, 128, 26, 26, 128, 512, 512,
    ],
    "1.8M_": [
        32, 32, 103, 103, 64, 13, 13, 64, 13, 13, 64, 13,
        13, 64, 13, 13, 64, 231, 231, 128, 231, 231, 128, 52,
        52, 128, 26, 26, 128, 77, 77, 128, 26, 26, 128, 26, 26,
        128, 308, 308, 128, 26, 26, 128, 26, 26, 128, 512, 512,
    ],
}


def _build_minifasnet(
    model_type: str, kernel_size: tuple[int, int]
) -> nn.Module:
    if model_type == "MiniFASNetV1":
        return MiniFASNet(
            _KEEP_DICT["1.8M"],
            embedding_size=128,
            conv6_kernel=kernel_size,
            drop_p=0.2,
            num_classes=3,
        )
    if model_type == "MiniFASNetV2":
        return MiniFASNet(
            _KEEP_DICT["1.8M_"],
            embedding_size=128,
            conv6_kernel=kernel_size,
            drop_p=0.2,
            num_classes=3,
        )
    if model_type == "MiniFASNetV1SE":
        return MiniFASNetSE(
            _KEEP_DICT["1.8M"],
            embedding_size=128,
            conv6_kernel=kernel_size,
            drop_p=0.75,
            num_classes=3,
        )
    if model_type == "MiniFASNetV2SE":
        return MiniFASNetSE(
            _KEEP_DICT["1.8M_"],
            embedding_size=128,
            conv6_kernel=kernel_size,
            drop_p=0.75,
            num_classes=4,
        )
    raise ValueError(f"Unsupported Silent-Face model type: {model_type!r}")


def parse_model_name(model_name: str) -> tuple[int, int, str, float | None]:
    """Parse `<scale>_<H>x<W>_<ModelType>.pth` into model metadata."""
    info = model_name.split("_")[:-1]
    h_input, w_input = info[-1].split("x")
    model_type = model_name.split(".pth")[0].split("_")[-1]
    scale = None if info[0] == "org" else float(info[0])
    return int(h_input), int(w_input), model_type, scale


def _get_new_box(
    src_w: int,
    src_h: int,
    bbox: tuple[int, int, int, int],
    scale: float,
) -> tuple[int, int, int, int]:
    """Expand `(x, y, w, h)` face box by `scale` clamped to image bounds."""
    x, y, box_w, box_h = bbox
    box_w = max(1, box_w)
    box_h = max(1, box_h)
    eff_scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))
    eff_scale = max(1.0, eff_scale)

    new_width = box_w * eff_scale
    new_height = box_h * eff_scale
    center_x = box_w / 2.0 + x
    center_y = box_h / 2.0 + y

    left_top_x = center_x - new_width / 2.0
    left_top_y = center_y - new_height / 2.0
    right_bottom_x = center_x + new_width / 2.0
    right_bottom_y = center_y + new_height / 2.0

    if left_top_x < 0:
        right_bottom_x -= left_top_x
        left_top_x = 0
    if left_top_y < 0:
        right_bottom_y -= left_top_y
        left_top_y = 0
    if right_bottom_x > src_w - 1:
        left_top_x = max(0.0, left_top_x - (right_bottom_x - src_w + 1))
        right_bottom_x = src_w - 1
    if right_bottom_y > src_h - 1:
        left_top_y = max(0.0, left_top_y - (right_bottom_y - src_h + 1))
        right_bottom_y = src_h - 1

    return (
        int(left_top_x),
        int(left_top_y),
        int(right_bottom_x),
        int(right_bottom_y),
    )


def crop_with_margin(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    scale: float | None,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Crop `(x, y, w, h)` using Silent-Face margin scaling and resize."""
    if scale is None:
        return cv2.resize(image, (out_w, out_h))
    src_h, src_w = image.shape[:2]
    x1, y1, x2, y2 = _get_new_box(src_w, src_h, bbox, scale)
    y_end = y2 + 1
    x_end = x2 + 1
    patch = image[y1:y_end, x1:x_end]
    if patch.size == 0:
        patch = image
    return cv2.resize(patch, (out_w, out_h))


def _ensure_model_weights(model_dir: Path) -> list[Path]:
    """Locate `.pth` model weights in `model_dir`, downloading if absent."""
    model_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(model_dir.glob("*.pth"))
    if existing:
        return existing

    import requests

    downloaded: list[Path] = []
    for filename, url in _DEFAULT_WEIGHT_URLS.items():
        target = model_dir / filename
        logger.info("Downloading Silent-Face weights: %s", filename)
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        target.write_bytes(resp.content)
        downloaded.append(target)
    return downloaded


def _load_single_model(
    weight_path: Path,
) -> tuple[nn.Module, int, int, float | None]:
    h_in, w_in, model_type, scale = parse_model_name(weight_path.name)
    kernel_size = ((h_in + 15) // 16, (w_in + 15) // 16)
    model = _build_minifasnet(model_type, kernel_size)

    state_dict = torch.load(
        str(weight_path), map_location="cpu", weights_only=True
    )
    first_key = next(iter(state_dict), "")
    if first_key.startswith("module."):
        cleaned = OrderedDict(
            (key[7:], value) for key, value in state_dict.items()
        )
        model.load_state_dict(cleaned)
    else:
        model.load_state_dict(state_dict)

    model.eval()
    return model, h_in, w_in, scale


def _get_models(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> list[tuple[nn.Module, int, int, float | None]]:
    """Load and cache Silent-Face-Anti-Spoofing models once (singleton)."""
    global _cached_models, _cached_model_dir
    resolved = Path(model_dir).resolve()
    with _MODEL_LOCK:
        if _cached_models is not None and _cached_model_dir == resolved:
            return _cached_models
        weight_paths = _ensure_model_weights(Path(model_dir))
        if not weight_paths:
            raise FileNotFoundError(
                f"No Silent-Face .pth weights found in {model_dir}."
            )
        loaded: list[tuple[nn.Module, int, int, float | None]] = []
        for weight_path in weight_paths:
            logger.info("Loading liveness model: %s", weight_path.name)
            loaded.append(_load_single_model(weight_path))
        _cached_models = loaded
        _cached_model_dir = resolved
        return _cached_models


def reset_models() -> None:
    """Clear cached liveness models (intended for unit tests)."""
    global _cached_models, _cached_model_dir
    with _MODEL_LOCK:
        _cached_models = None
        _cached_model_dir = None


def _resolve_face_bbox(
    image: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return `(working_image, (x, y, w, h))` with margin context."""
    height, width = image.shape[:2]
    if face_box is not None:
        x1, y1, x2, y2 = face_box
        return image, (x1, y1, max(1, x2 - x1), max(1, y2 - y1))

    detected = detect_faces(image)
    if detected:
        bx1, by1, bx2, by2, _ = max(
            detected, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])
        )
        return image, (bx1, by1, max(1, bx2 - bx1), max(1, by2 - by1))

    # Tight face crop fallback: add border padding so scale=2.7 preserves
    # surrounding boundary context rather than collapsing to scale=1.0.
    pad_x = max(16, int(round(width * 0.85)))
    pad_y = max(16, int(round(height * 0.85)))
    padded = cv2.copyMakeBorder(
        image, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE
    )
    return padded, (pad_x, pad_y, width, height)


def _to_silent_face_tensor(patch: np.ndarray) -> torch.Tensor:
    """Convert BGR uint8 patch to Silent-Face float32 CHW tensor [0..255]."""
    chw = np.ascontiguousarray(patch.transpose((2, 0, 1)), dtype=np.float32)
    return torch.from_numpy(chw).unsqueeze(0)


def predict_liveness(
    face_img: np.ndarray,
    *,
    face_box: tuple[int, int, int, int] | None = None,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    threshold: float = 0.5,
) -> tuple[bool, float]:
    """Run Silent-Face anti-spoofing and return `(is_live, live_score)`."""
    if not settings.liveness_enabled:
        return True, 1.0

    if (
        face_img is None
        or not isinstance(face_img, np.ndarray)
        or face_img.size == 0
        or face_img.ndim != 3
        or face_img.shape[2] != 3
    ):
        raise ValueError("face_img must be a non-empty HxWx3 BGR image.")

    models = _get_models(model_dir)
    work_img, bbox = _resolve_face_bbox(face_img, face_box)

    probs_sum = np.zeros(3, dtype=np.float64)
    with torch.no_grad():
        for model, h_in, w_in, scale in models:
            patch = crop_with_margin(work_img, bbox, scale, w_in, h_in)
            tensor = _to_silent_face_tensor(patch)
            logits = model(tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            probs_sum += probs[:3]

    avg_probs = probs_sum / float(len(models))
    label = int(np.argmax(avg_probs))
    live_score = float(avg_probs[1])
    live = label == 1 and live_score >= threshold

    if not live:
        logger.warning(
            "Spoof attempt detected (label=%d, live_score=%.4f, probs=%s).",
            label,
            live_score,
            np.round(avg_probs, 4).tolist(),
        )
    return live, live_score


def is_live(
    face_img: np.ndarray,
    *,
    face_box: tuple[int, int, int, int] | None = None,
) -> bool:
    """Return True if `face_img` appears to be a live face, False for spoof."""
    live, _ = predict_liveness(face_img, face_box=face_box)
    return live
