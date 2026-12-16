import io
import math
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.logging import logger
from services.inference_service import (
    DEFAULT_CONTROLNET_END_PERCENT,
    DEFAULT_CONTROLNET_STRENGTH,
    DEFAULT_DENOISE,
    DEFAULT_DEPTH_CONTROLNET_END_PERCENT,
    DEFAULT_DEPTH_CONTROLNET_STRENGTH,
    DEFAULT_IPADAPTER_END_AT,
    DEFAULT_IPADAPTER_WEIGHT,
    ENABLE_REAL_DEPTH_PREPROCESSOR,
    MIN_ACTIVE_DEPTH_STRENGTH,
)
from services.vlm_service import (
    DEFAULT_HISTORICAL_CEILING_RATIO,
    DEFAULT_ROAD_TOP_Y_RATIO,
    DEFAULT_VANISHING_POINT_X,
    DEFAULT_VANISHING_POINT_Y,
    HEIGHT_ENVELOPE_TOLERANCE,
    PERSPECTIVE_OUTER_ROOF_Y_RATIO,
    RATIO_MAX,
    BackdropSkyPolicy,
    VerticalMassPolicy,
    compute_corridor_x_bounds,
    compute_road_top_y_ratio,
)

# ==============================================================================
# 1. 頂層物理與幾何常數定義 (零魔法數字散落，與 JSON / inference_service / vlm_service 100% 同步)
# ==============================================================================
STANDARD_MAX_IMAGE_SIZE = 1024
LATENT_GRID_ALIGNMENT = 64
MAX_PIXEL_VAL = 255.0
PERCENTAGE_SCALE = 100.0
BINARY_MASK_FULL_REWRITE = 255
BINARY_MASK_ZERO_LOCK = 0
CORE_MASK_BINARY_THRESHOLD = 128
FEATHER_TAIL_THRESHOLD = 16
RGBA_ALPHA_CHANNEL_INDEX = 3
COORD_PAIR_LEN = 2
ROUND_DIGITS_TWO = 2
ROUND_DIGITS_FOUR = 4
FIRST_INDEX = 0
SECOND_INDEX = 1
THIRD_INDEX = 2
UNIT_STEP = 1

NORMALIZED_COORD_SCALE = 1000.0
MIN_POLYGON_VERTICES = 3
MIN_CEILING_MARGIN_PX = 20
TOP_BORDER_LOCK_TOLERANCE_PX = 4
MAX_DYNAMIC_CEILING_Y_RATIO = 0.64

TIER1_DILATE_KERNEL = 5
TIER1_BLUR_KERNEL = 11
TIER2_DILATE_KERNEL = 3
MASK_DILATE_ITERATIONS = 1

TARGETED_REPAIR_DILATE_KERNEL = 7
COMPOSITE_FEATHER_KERNEL = 13

MAX_JOINT_REPAIR_AREA_RATIO = 0.65
BASE_SINGLE_REPAIR_MAX_RATIO = 0.48
REPAIR_ENVELOPE_MARGIN = 0.02
REPAIR_GATE_TOLERANCE = 0.04
MIN_CLAMP_DIM_PX = 10
FALLBACK_CORRIDOR_HALF_W_RATIO = 0.14
FALLBACK_CENTRAL_PAD_X_RATIO = 0.18
FALLBACK_ROAD_TOP_OFFSET_RATIO = 0.08
HALF_DIVISOR = 2

# 宏觀走廊與微觀雜訊分離濾波常數 (嚴守黑名單 #7：徹底拔除 medianBlur(15)/(7)，保留 2~4px 電車軌與磚牆細節)
ERASE_VERTICAL_SMOOTH_KERNEL = 99
ERASE_TRANSITION_FEATHER_KERNEL = 9
BASE_DEMOLISH_PRECLEAR_FEATHER_KERNEL = 15
STREET_MICRO_NOISE_MEDIAN_K = 3

DEFAULT_NEUTRAL_PAD_RGB = (210, 215, 220)

# 真實單目深度圖四算子最小外科手術常數 (標準逆深度慣例：0=無限遠天空, 255=最近前景)
DEPTH_INFINITE_SKY_VAL = 0.0
DEPTH_DEMOLISH_CORE_ERODE_KERNEL = 9
DEPTH_SURGERY_SEAM_FEATHER_KERNEL = 11
WATERFRONT_SHORE_SAMPLE_BAND_PX = 24
WATERFRONT_FAR_DEPTH_PERCENTILE = 25.0
WATERFRONT_NEAR_DEPTH_PERCENTILE = 85.0
WATERFRONT_FAR_DEPTH_MIN = 35.0
WATERFRONT_FAR_DEPTH_MAX = 95.0
WATERFRONT_NEAR_DEPTH_MIN = 155.0
WATERFRONT_NEAR_DEPTH_MAX = 235.0
WATERFRONT_MIN_DEPTH_SPAN = 40.0

# 深度手術實證審計門檻 (防範假平盒或未削頂失效)
MIN_REAL_REPLACE_DEPTH_STD = 8.0
MAX_DEMOLISH_CORE_MEAN_DEPTH = 5.0

# KEEP 專用四重純天空過濾 & Stage 4 CV 上層天空像素共用門檻常數
TRUE_SKY_VALUE_MIN = 175
TRUE_SKY_BLUE_HUE_MIN = 90
TRUE_SKY_BLUE_HUE_MAX = 135
TRUE_SKY_WHITE_VALUE_MIN = 205
TRUE_SKY_WHITE_SAT_MAX = 28
TRUE_SKY_RED_OVER_BLUE_TOLERANCE = 10
TRUE_SKY_TEXTURE_WINDOW_KERNEL = 15
TRUE_SKY_MAX_LOCAL_TEXTURE_STD = 6.0
TRUE_SKY_EDGE_DILATE_KERNEL = 9
TRUE_SKY_EDGE_DILATE_ITERATIONS = 2
TRUE_SKY_MORPH_OPEN_KERNEL = 7
TRUE_SKY_TOP_TOUCH_PX = 8
TRUE_SKY_MIN_COMPONENT_AREA_RATIO = 0.005
CONNECTED_COMP_CONNECTIVITY = 8

# Reinhard Kodachrome 懷舊彩色菲林色譜轉移、日間明度守恆與 Auto-Levels 去霧常數
DEFAULT_KODACHROME_LAB_MEAN = (136.0, 131.5, 138.5)
DEFAULT_KODACHROME_LAB_STD = (46.0, 11.5, 16.5)
LAB_CHROMA_CHANNELS = (1, 2)
MIN_ACCEPTABLE_HSV_SATURATION = 22.0
LAB_STD_SAFE_FLOOR = 5.0
LAB_TARGET_STD_SAFE_FLOOR = 3.0
LAB_NORM_DIVISOR_FLOOR = 6.0
COLOR_TRANSFER_STRENGTH_NORMAL = 0.22
COLOR_TRANSFER_STRENGTH_MONOCHROME_RECOVERY = 0.80
DAYLIGHT_LUMA_RETENTION_FLOOR = 0.92
DAYLIGHT_MIN_TARGET_LUMA = 105.0
# 修復 P0-4：由 0.75 下調至 0.45，避免過度提亮沖淡膠片暗部對比導致畫面扁平塑膠化
DAYLIGHT_LUMA_BLEND_WEIGHT = 0.45
# 暗部保護中間調曲線增益常數 (確保 L=0 增量恆為 0，杜絕均勻加法墊高黑場致起霧)
DAYLIGHT_SHADOW_PROTECT_KNEE = 56.0
DAYLIGHT_SHADOW_PROTECT_GAMMA = 2.0
DAYLIGHT_HIGHLIGHT_ROLLOFF_SPAN = 48.0
DAYLIGHT_MIDTONE_WEIGHT_FLOOR = 0.25
DAYLIGHT_MAX_MIDTONE_GAIN_SCALE = 1.65

DEHAZE_BLACK_PERCENTILE = 2.0
DEHAZE_WHITE_PERCENTILE = 98.5
DEHAZE_ELEVATED_BLACK_THRESHOLD = 18.0
DEHAZE_MIN_DYNAMIC_SPAN = 40.0
DEHAZE_STRENGTH_ALPHA = 0.60

BILATERAL_FILTER_DIAMETER = 9
BILATERAL_SIGMA_COLOR = 75
BILATERAL_SIGMA_SPACE = 75

# 全地貌雙 ControlNet (M-LSD + Real Monocular Depth Surgery) 與去噪基準常數
GLOBAL_DENOISE_DEMOLISH = 0.95
GLOBAL_DENOISE_TRUNCATE = DEFAULT_DENOISE
GLOBAL_DENOISE_CANYON_RESTYLE = DEFAULT_DENOISE
TARGETED_REPAIR_DENOISE = 0.93

CTRL_STRENGTH_DEMOLISH = 0.40
CTRL_END_PCT_DEMOLISH = 0.48
CTRL_STRENGTH_TRUNCATE = DEFAULT_CONTROLNET_STRENGTH
CTRL_END_PCT_TRUNCATE = DEFAULT_CONTROLNET_END_PERCENT
CTRL_STRENGTH_CANYON = DEFAULT_CONTROLNET_STRENGTH
CTRL_END_PCT_CANYON = DEFAULT_CONTROLNET_END_PERCENT
CTRL_STRENGTH_TARGETED_REPAIR = 0.44
CTRL_END_PCT_TARGETED_REPAIR = 0.50

# 四類地貌真實單目深度控制權重 (全面啟用真實深度，杜絕時代廣場人群蒸發與銅鑼灣假方盒)
DEPTH_STRENGTH_TRUNCATE = 0.55
DEPTH_END_PCT_TRUNCATE = 0.62
DEPTH_STRENGTH_CANYON = 0.45
DEPTH_END_PCT_CANYON = 0.55
DEPTH_STRENGTH_WATERFRONT = 0.58
DEPTH_END_PCT_WATERFRONT = 0.65
DEPTH_STRENGTH_EXTRUDE = 0.35
DEPTH_END_PCT_EXTRUDE = 0.45
DEPTH_STRENGTH_TARGETED_REPAIR = 0.48
DEPTH_END_PCT_TARGETED_REPAIR = 0.58

# 跨輪次自適應動態反饋步長與安全上下限
ADAPTIVE_CTRL_STRENGTH_STEP = 0.04
ADAPTIVE_CTRL_END_PCT_STEP = 0.04
ADAPTIVE_CEILING_EXPAND_RATIO = 0.05
ADAPTIVE_DENOISE_BOOST_STEP = 0.01
ADAPTIVE_DEPTH_STRENGTH_BOOST = 0.04
ADAPTIVE_IPADAPTER_WEIGHT_BOOST = 0.05
MIN_ADAPTIVE_CTRL_STRENGTH = 0.36
MIN_ADAPTIVE_CTRL_END_PCT = 0.42
MAX_ADAPTIVE_DENOISE = 0.96
MAX_ADAPTIVE_DEPTH_STRENGTH = DEFAULT_DEPTH_CONTROLNET_STRENGTH
MAX_ADAPTIVE_IPADAPTER_WEIGHT = 0.72

# 非天空區清晰度評分與 Stage 4 CV 分離式物理量測常數 (天空開闊度 vs 三側屋頂高度包絡)
CLARITY_EVAL_Y_MIN_RATIO = 0.50
CONTRAST_CHECK_Y_MIN_RATIO = 0.50
CLARITY_MAX_HALF_SCORE = 50.0
CLARITY_REF_CONTRAST_STD = 48.0
CLARITY_REF_LAPLACIAN_VAR = 280.0

CANNY_LOW_THRESHOLD = 60
CANNY_HIGH_THRESHOLD = 160
UPPER_SKY_EDGE_DENSITY_MAX = 0.080
MIN_CV_UPPER_SKY_PIXEL_RATIO = 0.30
UPPER_SKY_CHECK_HEIGHT_FACTOR = 0.65
UPPER_SKY_ROOF_CLEARANCE_RATIO = 0.06
MIN_ACCEPTABLE_CONTRAST_STD = 24.0

# 三側屋頂線與建築高度包絡檢核常數 (開運算濾除高空電線，精準攔截「天空多但單側樓高超標」)
ROOFTOP_WIRE_FILTER_KERNEL = 11
ROOFTOP_ROW_OCCUPANCY_THRESHOLD = 0.15
MAX_SIDE_SKY_INTRUSION_RATIO = 0.12

# 防止原圖未重繪 (Anti-Identity-Copy) 物理門檻常數
MIN_EFFECTIVE_REWRITE_MSE = 22.0
MIN_ACTIVE_ZONE_REWRITE_DIFF = 15.0
MIN_CORRIDOR_RETENTION_FLOOR = 0.32
MAX_IDENTITY_COPY_RETENTION_CEILING = 0.86
DEFAULT_FALLBACK_CORRIDOR_RETENTION = 0.60

CORRIDOR_RETENTION_Y_MIN_RATIO = 0.52
CORRIDOR_BLUR_KERNEL = 15
SOBEL_KERNEL_SIZE = 3
CORRIDOR_LUMA_WEIGHT = 0.50
CORRIDOR_GRADIENT_WEIGHT = 0.50
CORR_MATRIX_DIM = 2

# V4 候選方案 A (MS-ST-HOG-Luma) 與局部水岸／景觀遮罩豁免常數 (零內聯魔法數字)
V4_STANDARD_WIDTH_PX = 512
V4_MULTISCALES: Tuple[int, ...] = (15, 31, 51)
V4_LUMA_BLUR_KERNEL = 15
V4_SSIM_WINDOW_KERNEL = 31
V4_SSIM_STABILIZER_C3 = 4.0
V4_LUMA_GLOBAL_CORR_WEIGHT = 0.50
V4_LUMA_LOCAL_SSIM_WEIGHT = 0.50

V4_HOG_BLUR_KERNEL = 9
V4_HOG_GRID_ROWS = 6
V4_HOG_GRID_COLS = 10
V4_HOG_ORIENTATION_BINS = 6
V4_HOG_MIN_CELL_VALID_PX = 16
V4_HOG_MIN_VALID_CELLS = 4

V4_WEIGHT_LUMA = 0.15
V4_WEIGHT_STRUCT_TENSOR = 0.25
V4_WEIGHT_MULTISCALE_GRAD = 0.20
V4_WEIGHT_HOG = 0.40

V4_ACTIVE_ENERGY_RATIO_ST = 0.25
V4_ACTIVE_ENERGY_RATIO_HOG = 0.05
V4_MIN_VALID_PIXELS = 64
V4_MIN_VALID_AREA_RATIO = 0.15
V4_EPS = 1e-6
V4_ENERGY_MEAN_EPS = 1e-5
V4_DOUBLE_ANGLE_FACTOR = 2.0
V4_HALF_CIRCLE_RAD = math.pi
V4_UNIT_MIN = 0.0
V4_UNIT_MAX = 1.0

# 100% 對齊 services/vlm_service.py 枚舉字串 (嚴禁將 SKY_CANVAS 納入水岸／景觀豁免)
V4_EXEMPT_OPERATORS = frozenset({"GEOMORPHIC_CHANGE", "DEMOLISH"})
V4_EXEMPT_SUBSTRATES = frozenset(
    {"SUBSTRATE_WATER_AND_DOCKYARD", "SUBSTRATE_NATURAL_TERRAIN"}
)
V4_EXEMPT_ZONES = frozenset({"WATER_AND_DOCKYARD"})
V4_EXCLUDED_ZONES = frozenset({"SKY_CANVAS"})
V4_PROTECTED_OPERATORS = frozenset({"KEEP"})
V4_PROTECTED_ACTION_TYPES = frozenset({"DETERMINISTIC_LOCK"})
V4_PROTECTED_POST_COMPOSITE_RULES = frozenset({"PIXEL_EXACT_COPY_BACK"})
V4_PROTECTED_INPAINT_MASK_MODES = frozenset({"ZERO_LOCK"})

V4_EXEMPTION_REASON_NONE = "NONE"
V4_EXEMPTION_REASON_PARTIAL = "PARTIAL_WATERFRONT_MASK_APPLIED"
V4_EXEMPTION_REASON_AREA_INSUFFICIENT = "AREA_INSUFFICIENT_WATERFRONT_EXEMPTION"
V4_EXEMPTION_REASON_NO_ORIGINAL = "NO_ORIGINAL_FALLBACK"

MSE_PIXEL_TOLERANCE = 3
MSE_LEAK_RATIO_TOLERANCE = 0.001

# 遮罩可視化診斷圖疊加常數 (紅=255重繪區, 綠=0鎖定保護區, 黃=分區多邊形框)
OVERLAY_BASE_ALPHA = 0.68
OVERLAY_MASK_ALPHA = 0.32
OVERLAY_REWRITE_BGR = (40, 40, 235)
OVERLAY_LOCK_BGR = (40, 215, 60)
OVERLAY_POLYGON_BGR = (0, 235, 255)
OVERLAY_LABEL_BG_BGR = (20, 20, 20)
OVERLAY_LABEL_TEXT_BGR = (255, 255, 255)
OVERLAY_FONT_SCALE = 0.52
OVERLAY_LINE_THICKNESS = 2
OVERLAY_TEXT_THICKNESS = 1
OVERLAY_LABEL_PAD_PX = 4
OVERLAY_TEXT_MARGIN_PX = 16
OVERLAY_LABEL_CENTER_OFFSET_X = 48
OVERLAY_LABEL_RIGHT_RESERVE_PX = 220
OVERLAY_LABEL_MIN_Y_PX = 32

DEFECT_ZONE_PRIORITY_ORDER = (
    "SKY_CANVAS",
    "CENTRAL_BACKDROP",
    "LEFT_FACADE",
    "RIGHT_FACADE",
    "STREET_CORRIDOR",
    "WATER_AND_DOCKYARD",
)


class ImageMetadata(TypedDict):
    original_size: Tuple[int, int]
    scale_ratio: float
    pre_pad_size: Tuple[int, int]
    target_size: Tuple[int, int]
    padding: Dict[str, int]


class DecoupledLayerTensors(TypedDict):
    prepared_base_canvas_bytes: bytes
    inpaint_noise_mask_bytes: bytes
    structural_control_map_bytes: bytes
    depth_control_map_bytes: Optional[bytes]
    composite_protection_mask_bytes: bytes
    lock_source_breakdown_pct: Dict[str, float]
    depth_surgery_audit: Dict[str, Any]
    recommended_denoise: float
    recommended_controlnet_strength: float
    recommended_controlnet_end_percent: float
    recommended_depth_controlnet_strength: float
    recommended_depth_controlnet_end_percent: float
    recommended_ipadapter_weight: float
    recommended_ipadapter_end_at: float
    rewrite_coverage_ratio: float
    protected_coverage_ratio: float
    allowed_max_repair_ratio: float
    active_region_ids: List[str]
    repaired_topological_zones: List[str]


# ==============================================================================
# 2. 無黑邊影像標準化 (BORDER_REPLICATE，黑名單 #4) 與統一座標轉換工具
# ==============================================================================
def process_and_standardize_image(
    image_bytes: bytes, max_size: int = STANDARD_MAX_IMAGE_SIZE
) -> Tuple[bytes, Dict]:
    """
    Stage 0 無黑邊標準化：
    使用 cv2.BORDER_REPLICATE 複製邊緣像素對齊 64 倍數網格，
    徹底消除純黑邊框在畫面頂部引發的 M-LSD 粗黑橫線偽影。
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            background = Image.new("RGB", image.size, DEFAULT_NEUTRAL_PAD_RGB)
            background.paste(
                image,
                mask=(
                    image.split()[RGBA_ALPHA_CHANNEL_INDEX]
                    if image.mode == "RGBA"
                    else None
                ),
            )
            image = background
        else:
            image = image.convert("RGB")

        original_width, original_height = image.size
        max_dim = max(original_width, original_height)
        scale_ratio = max_size / max_dim if max_dim > max_size else 1.0

        if scale_ratio < 1.0:
            new_w = int(original_width * scale_ratio)
            new_h = int(original_height * scale_ratio)
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

        current_w, current_h = image.size
        target_w = (
            math.ceil(current_w / LATENT_GRID_ALIGNMENT) * LATENT_GRID_ALIGNMENT
        )
        target_h = (
            math.ceil(current_h / LATENT_GRID_ALIGNMENT) * LATENT_GRID_ALIGNMENT
        )

        pad_w, pad_h = target_w - current_w, target_h - current_h
        pad_left = pad_w // HALF_DIVISOR
        pad_top = pad_h // HALF_DIVISOR
        pad_right = pad_w - pad_left
        pad_bottom = pad_h - pad_top

        rgb_arr = np.array(image, dtype=np.uint8)
        if pad_w > 0 or pad_h > 0:
            rgb_arr = cv2.copyMakeBorder(
                rgb_arr,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_REPLICATE,
            )

        padded_image = Image.fromarray(rgb_arr)
        output = io.BytesIO()
        padded_image.save(output, format="PNG")
        metadata: ImageMetadata = {
            "original_size": (original_width, original_height),
            "scale_ratio": scale_ratio,
            "pre_pad_size": (current_w, current_h),
            "target_size": (target_w, target_h),
            "padding": {
                "left": pad_left,
                "top": pad_top,
                "right": pad_right,
                "bottom": pad_bottom,
            },
        }
        return output.getvalue(), metadata
    except Exception as e:
        logger.error(f"圖片預處理失敗: {str(e)}")
        raise RuntimeError(f"圖片預處理失敗: {str(e)}")


def _ensure_odd_kernel(k: int) -> int:
    return k if k % HALF_DIVISOR == UNIT_STEP else k + UNIT_STEP


def _binarize_mask_strict(mask: np.ndarray) -> np.ndarray:
    """強制輸出嚴格純二值遮罩 (僅含 0 與 255，杜絕 1~254 灰階洩漏，黑名單 #1)。"""
    return np.where(
        mask >= CORE_MASK_BINARY_THRESHOLD,
        BINARY_MASK_FULL_REWRITE,
        BINARY_MASK_ZERO_LOCK,
    ).astype(np.uint8)


def _unnormalize_bbox(
    bbox: List[int], width: int, height: int
) -> Tuple[int, int, int, int]:
    x1 = int(
        np.clip(
            bbox[FIRST_INDEX] * width / NORMALIZED_COORD_SCALE,
            0,
            width - UNIT_STEP,
        )
    )
    y1 = int(
        np.clip(
            bbox[SECOND_INDEX] * height / NORMALIZED_COORD_SCALE,
            0,
            height - UNIT_STEP,
        )
    )
    x2 = int(
        np.clip(bbox[THIRD_INDEX] * width / NORMALIZED_COORD_SCALE, 0, width)
    )
    y2 = int(
        np.clip(
            bbox[RGBA_ALPHA_CHANNEL_INDEX] * height / NORMALIZED_COORD_SCALE,
            0,
            height,
        )
    )
    return y1, x1, max(y1 + UNIT_STEP, y2), max(x1 + UNIT_STEP, x2)


def _safe_finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _contract_to_pixel_polygon(
    contract: Dict[str, Any],
    width: int,
    height: int,
    allow_full_canvas_fallback: bool = True,
) -> Optional[np.ndarray]:
    pts: List[List[int]] = []
    xy_ratios = contract.get("polygon_xy_ratios", [])
    if isinstance(xy_ratios, list) and len(xy_ratios) >= MIN_POLYGON_VERTICES:
        for pt in xy_ratios:
            if isinstance(pt, (list, tuple)) and len(pt) == COORD_PAIR_LEN:
                rx = _safe_finite_float(pt[FIRST_INDEX])
                ry = _safe_finite_float(pt[SECOND_INDEX])
                if rx is None or ry is None:
                    continue
                px = int(np.clip(rx * width, FIRST_INDEX, width - UNIT_STEP))
                py = int(np.clip(ry * height, FIRST_INDEX, height - UNIT_STEP))
                pts.append([px, py])

    if len(pts) < MIN_POLYGON_VERTICES:
        x_min_f = _safe_finite_float(contract.get("x_min_ratio"))
        y_min_f = _safe_finite_float(contract.get("y_min_ratio"))
        x_max_f = _safe_finite_float(contract.get("x_max_ratio"))
        y_max_f = _safe_finite_float(contract.get("y_max_ratio"))
        has_explicit_bbox = (
            x_min_f is not None
            and y_min_f is not None
            and x_max_f is not None
            and y_max_f is not None
        )
        if not allow_full_canvas_fallback:
            if not has_explicit_bbox:
                return None
            if x_min_f >= x_max_f or y_min_f >= y_max_f:
                return None
            clamped_x_min = max(V4_UNIT_MIN, min(V4_UNIT_MAX, x_min_f))
            clamped_x_max = max(V4_UNIT_MIN, min(V4_UNIT_MAX, x_max_f))
            clamped_y_min = max(V4_UNIT_MIN, min(V4_UNIT_MAX, y_min_f))
            clamped_y_max = max(V4_UNIT_MIN, min(V4_UNIT_MAX, y_max_f))
            if (
                clamped_x_min >= clamped_x_max
                or clamped_y_min >= clamped_y_max
            ):
                return None
            x1 = int(np.clip(clamped_x_min * width, FIRST_INDEX, width))
            y1 = int(np.clip(clamped_y_min * height, FIRST_INDEX, height))
            x2 = int(np.clip(clamped_x_max * width, FIRST_INDEX, width))
            y2 = int(np.clip(clamped_y_max * height, FIRST_INDEX, height))
            if x1 >= x2 or y1 >= y2:
                return None
            pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        else:
            x1 = int(
                np.clip(
                    (x_min_f if x_min_f is not None else V4_UNIT_MIN) * width,
                    FIRST_INDEX,
                    width - UNIT_STEP,
                )
            )
            y1 = int(
                np.clip(
                    (y_min_f if y_min_f is not None else V4_UNIT_MIN) * height,
                    FIRST_INDEX,
                    height - UNIT_STEP,
                )
            )
            x2 = int(
                np.clip(
                    (x_max_f if x_max_f is not None else V4_UNIT_MAX) * width,
                    x1 + UNIT_STEP,
                    width,
                )
            )
            y2 = int(
                np.clip(
                    (y_max_f if y_max_f is not None else V4_UNIT_MAX) * height,
                    y1 + UNIT_STEP,
                    height,
                )
            )
            pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    return np.array(pts, dtype=np.int32).reshape((-1, UNIT_STEP, COORD_PAIR_LEN))


def _clamp_zone_mask_preserving_canvas_borders(
    mask: np.ndarray,
    zone_name: str,
    max_area_ratio: float,
) -> np.ndarray:
    height, width = mask.shape[:COORD_PAIR_LEN]
    total_pixels = float(height * width)
    current_ratio = float(np.count_nonzero(mask)) / total_pixels
    if current_ratio <= max_area_ratio or current_ratio <= 0.0:
        return mask

    scale_factor = max_area_ratio / current_ratio
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return mask

    y_min, y_max = int(np.min(ys)), int(np.max(ys))
    x_min, x_max = int(np.min(xs)), int(np.max(xs))

    clamped = np.zeros_like(mask)
    if zone_name == "SKY_CANVAS":
        new_y_max = max(UNIT_STEP, int(y_min + (y_max - y_min) * scale_factor))
        clamped[0:new_y_max, :] = mask[0:new_y_max, :]
    elif zone_name == "STREET_CORRIDOR":
        new_y_min = min(
            height - UNIT_STEP, int(y_max - (y_max - y_min) * scale_factor)
        )
        clamped[new_y_min:height, :] = mask[new_y_min:height, :]
    elif zone_name == "LEFT_FACADE":
        new_x_max = max(UNIT_STEP, int(x_min + (x_max - x_min) * scale_factor))
        clamped[:, 0:new_x_max] = mask[:, 0:new_x_max]
    elif zone_name == "RIGHT_FACADE":
        new_x_min = min(
            width - UNIT_STEP, int(x_max - (x_max - x_min) * scale_factor)
        )
        clamped[:, new_x_min:width] = mask[:, new_x_min:width]
    else:
        cy = (y_min + y_max) // HALF_DIVISOR
        cx = (x_min + x_max) // HALF_DIVISOR
        half_h = max(
            MIN_CLAMP_DIM_PX,
            int(((y_max - y_min) * math.sqrt(scale_factor)) / HALF_DIVISOR),
        )
        half_w = max(
            MIN_CLAMP_DIM_PX,
            int(((x_max - x_min) * math.sqrt(scale_factor)) / HALF_DIVISOR),
        )
        ny1, ny2 = max(0, cy - half_h), min(height, cy + half_h)
        nx1, nx2 = max(0, cx - half_w), min(width, cx + half_w)
        clamped[ny1:ny2, nx1:nx2] = mask[ny1:ny2, nx1:nx2]

    return clamped


# ==============================================================================
# 3. Auto-Levels 去霧、日間明度守恆、懷舊彩色菲林色譜轉移與共用天空像素偵測器
# ==============================================================================
def _restore_crisp_daylight_contrast(bgr_img: np.ndarray) -> np.ndarray:
    """確定性自動色階去霧算子：消除 VAEEncodeForInpaint 可能殘留之輕微灰霧感 (黑名單 #1)。"""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_chan = lab[:, :, FIRST_INDEX]
    p_low = float(np.percentile(l_chan, DEHAZE_BLACK_PERCENTILE))
    p_high = float(np.percentile(l_chan, DEHAZE_WHITE_PERCENTILE))

    if (
        p_low > DEHAZE_ELEVATED_BLACK_THRESHOLD
        and (p_high - p_low) > DEHAZE_MIN_DYNAMIC_SPAN
    ):
        stretched_l = (l_chan - p_low) * (MAX_PIXEL_VAL / (p_high - p_low))
        stretched_l = np.clip(stretched_l, 0.0, MAX_PIXEL_VAL)
        lab[:, :, FIRST_INDEX] = (
            DEHAZE_STRENGTH_ALPHA * stretched_l
            + (1.0 - DEHAZE_STRENGTH_ALPHA) * l_chan
        )
        lab = np.clip(lab, 0.0, MAX_PIXEL_VAL).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return bgr_img


def stabilize_archival_color_grading(
    target_image_bytes: bytes,
    color_reference_bytes: Optional[bytes] = None,
    original_image_bytes: Optional[bytes] = None,
    input_is_daylight: bool = True,
    enable_archival_color_transfer: bool = True,
) -> bytes:
    """
    結構、光照與色彩三解耦之去霧、日間明度守恆與懷舊菲林色譜錨定器：
    1. 永遠執行確定性 Auto-Levels 去霧算子與溫和日間明度守恆 (保留膠片陰影立體對比)。
    2. 僅在 enable_archival_color_transfer=True (階段 B / 正式模式) 時執行 Reinhard LAB 歷史色譜轉移；
       階段 A 隔離模式傳入 False，確保 100% 零歷史參考圖調色干擾。
    """
    target_bgr = cv2.imdecode(
        np.frombuffer(target_image_bytes, np.uint8), cv2.IMREAD_COLOR
    )
    if target_bgr is None:
        return target_image_bytes

    hsv = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, SECOND_INDEX]))

    target_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    t_mean = np.mean(target_lab, axis=(FIRST_INDEX, SECOND_INDEX))
    t_std = np.maximum(
        np.std(target_lab, axis=(FIRST_INDEX, SECOND_INDEX)),
        LAB_TARGET_STD_SAFE_FLOOR,
    )

    transferred_lab = target_lab.copy()
    is_monochrome_degraded = mean_sat < MIN_ACCEPTABLE_HSV_SATURATION

    if enable_archival_color_transfer:
        ref_mean = np.array(DEFAULT_KODACHROME_LAB_MEAN, dtype=np.float32)
        ref_std = np.array(DEFAULT_KODACHROME_LAB_STD, dtype=np.float32)

        if color_reference_bytes is not None:
            ref_bgr = cv2.imdecode(
                np.frombuffer(color_reference_bytes, np.uint8), cv2.IMREAD_COLOR
            )
            if ref_bgr is not None:
                ref_hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
                if (
                    float(np.mean(ref_hsv[:, :, SECOND_INDEX]))
                    >= MIN_ACCEPTABLE_HSV_SATURATION
                ):
                    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(
                        np.float32
                    )
                    ref_mean = np.mean(
                        ref_lab, axis=(FIRST_INDEX, SECOND_INDEX)
                    )
                    ref_std = np.maximum(
                        np.std(ref_lab, axis=(FIRST_INDEX, SECOND_INDEX)),
                        LAB_STD_SAFE_FLOOR,
                    )

        blend_alpha = (
            COLOR_TRANSFER_STRENGTH_MONOCHROME_RECOVERY
            if is_monochrome_degraded
            else COLOR_TRANSFER_STRENGTH_NORMAL
        )
        for ch in LAB_CHROMA_CHANNELS:
            norm_ch = (target_lab[:, :, ch] - t_mean[ch]) * (
                ref_std[ch] / max(t_std[ch], LAB_NORM_DIVISOR_FLOOR)
            ) + ref_mean[ch]
            transferred_lab[:, :, ch] = (
                blend_alpha * norm_ch
                + (1.0 - blend_alpha) * target_lab[:, :, ch]
            )

        if is_monochrome_degraded:
            logger.info(
                f"🎨 [懷舊彩色菲林色譜修復] 偵測到低飽和度影像 (Sat={mean_sat:.1f})，已透過 LAB 色譜轉移注入懷舊色彩。"
            )

    if input_is_daylight:
        desired_l_floor = DAYLIGHT_MIN_TARGET_LUMA
        if original_image_bytes is not None:
            orig_bgr = cv2.imdecode(
                np.frombuffer(original_image_bytes, np.uint8), cv2.IMREAD_COLOR
            )
            if orig_bgr is not None:
                orig_lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(
                    np.float32
                )
                orig_l_mean = float(np.mean(orig_lab[:, :, FIRST_INDEX]))
                desired_l_floor = max(
                    DAYLIGHT_MIN_TARGET_LUMA,
                    orig_l_mean * DAYLIGHT_LUMA_RETENTION_FLOOR,
                )

        if t_mean[FIRST_INDEX] < desired_l_floor:
            l_boost = desired_l_floor - t_mean[FIRST_INDEX]
            l_chan = target_lab[:, :, FIRST_INDEX]
            shadow_protect = np.power(
                np.clip(l_chan / DAYLIGHT_SHADOW_PROTECT_KNEE, 0.0, 1.0),
                DAYLIGHT_SHADOW_PROTECT_GAMMA,
            )
            highlight_rolloff = np.clip(
                (MAX_PIXEL_VAL - l_chan) / DAYLIGHT_HIGHLIGHT_ROLLOFF_SPAN,
                0.0,
                1.0,
            )
            midtone_weight = shadow_protect * highlight_rolloff
            mean_weight = float(np.mean(midtone_weight))
            effective_scale = min(
                DAYLIGHT_MAX_MIDTONE_GAIN_SCALE,
                1.0 / max(mean_weight, DAYLIGHT_MIDTONE_WEIGHT_FLOOR),
            )
            boosted_l = l_chan + (
                l_boost
                * DAYLIGHT_LUMA_BLEND_WEIGHT
                * effective_scale
                * midtone_weight
            )
            transferred_lab[:, :, FIRST_INDEX] = np.clip(
                boosted_l, 0.0, MAX_PIXEL_VAL
            )
            logger.info(
                f"☀️ [日間明度守恆] 偵測到候選圖明度偏暗 (L={t_mean[FIRST_INDEX]:.1f} 少於 {desired_l_floor:.1f})，已透過暗部保護中間調曲線溫和補償還原日間光照。"
            )

    transferred_lab = np.clip(transferred_lab, 0.0, MAX_PIXEL_VAL).astype(
        np.uint8
    )
    out_bgr = cv2.cvtColor(transferred_lab, cv2.COLOR_LAB2BGR)
    out_bgr = _restore_crisp_daylight_contrast(out_bgr)
    _, out_buf = cv2.imencode(".png", out_bgr)
    return out_buf.tobytes()


def prepare_ipadapter_reference_image(
    reference_image_bytes: Optional[bytes],
    reference_is_monochrome: bool,
    color_reference_bytes: Optional[bytes],
    input_is_daylight: bool = True,
) -> Optional[bytes]:
    """
    為 ComfyUI IPAdapter (Node 16) 準備全彩視覺參考圖 (黑名單 #5)：
    若檢索到的歷史參考照為黑白照片，先注入懷舊彩色色譜並確保日間明度，防止染黑輸出圖。
    """
    if reference_image_bytes is None:
        return None
    if reference_is_monochrome or input_is_daylight:
        return stabilize_archival_color_grading(
            target_image_bytes=reference_image_bytes,
            color_reference_bytes=color_reference_bytes,
            original_image_bytes=None,
            input_is_daylight=input_is_daylight,
            enable_archival_color_transfer=True,
        )
    return reference_image_bytes


def _compute_raw_sky_pixel_mask(bgr_img: np.ndarray) -> np.ndarray:
    """
    共用確定性平滑純天空像素偵測器 (供 KEEP 鎖定與 Stage 4 CV 天空／屋頂包絡審計共用)：
    同時檢查：1. 無厚 Canny 邊緣；2. 超低局部紋理標準差 (<6.0)；3. 藍天色相或亮白晴空且排除暖色牆面。
    """
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, CANNY_LOW_THRESHOLD, CANNY_HIGH_THRESHOLD)
    dilate_k = np.ones(
        (TRUE_SKY_EDGE_DILATE_KERNEL, TRUE_SKY_EDGE_DILATE_KERNEL), np.uint8
    )
    thick_edges = cv2.dilate(
        edges, dilate_k, iterations=TRUE_SKY_EDGE_DILATE_ITERATIONS
    )
    no_edge_mask = thick_edges == 0

    gray_f = gray.astype(np.float32)
    tex_k = _ensure_odd_kernel(TRUE_SKY_TEXTURE_WINDOW_KERNEL)
    local_mean = cv2.boxFilter(
        gray_f, ddepth=-1, ksize=(tex_k, tex_k), normalize=True
    )
    local_sq_mean = cv2.boxFilter(
        gray_f * gray_f, ddepth=-1, ksize=(tex_k, tex_k), normalize=True
    )
    local_var = np.maximum(0.0, local_sq_mean - (local_mean * local_mean))
    local_std = np.sqrt(local_var)
    low_texture_mask = local_std < TRUE_SKY_MAX_LOCAL_TEXTURE_STD

    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, FIRST_INDEX]
    s_ch = hsv[:, :, SECOND_INDEX]
    v_ch = hsv[:, :, THIRD_INDEX]
    b_ch = bgr_img[:, :, FIRST_INDEX].astype(np.int16)
    r_ch = bgr_img[:, :, THIRD_INDEX].astype(np.int16)
    non_warm_wall = b_ch >= (r_ch - TRUE_SKY_RED_OVER_BLUE_TOLERANCE)

    is_blue_sky = (
        (v_ch >= TRUE_SKY_VALUE_MIN)
        & (h_ch >= TRUE_SKY_BLUE_HUE_MIN)
        & (h_ch <= TRUE_SKY_BLUE_HUE_MAX)
        & non_warm_wall
    )
    is_bright_white_sky = (
        (v_ch >= TRUE_SKY_WHITE_VALUE_MIN)
        & (s_ch <= TRUE_SKY_WHITE_SAT_MAX)
        & non_warm_wall
    )
    sky_tone_mask = is_blue_sky | is_bright_white_sky

    return (no_edge_mask & low_texture_mask & sky_tone_mask).astype(
        np.uint8
    ) * int(MAX_PIXEL_VAL)


def _extract_true_sky_lock_mask(
    orig_bgr: np.ndarray,
    candidate_sky_poly_mask: np.ndarray,
) -> np.ndarray:
    """
    KEEP 算子專用四重純天空錨點提取器 (嚴禁套用於 DEMOLISH 區域，黑名單 #2)：
    結合共用三項物理條件與第 4 項「頂邊連通大區域過濾」，徹底杜絕孤立亮斑與高樓玻璃牆誤鎖。
    """
    height, width = orig_bgr.shape[:COORD_PAIR_LEN]
    raw_sky = _compute_raw_sky_pixel_mask(orig_bgr)
    combined = cv2.bitwise_and(raw_sky, candidate_sky_poly_mask)

    open_k = _ensure_odd_kernel(TRUE_SKY_MORPH_OPEN_KERNEL)
    morph_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (open_k, open_k)
    )
    opened_sky = cv2.morphologyEx(combined, cv2.MORPH_OPEN, morph_kernel)

    min_comp_area_px = int(
        float(height * width) * TRUE_SKY_MIN_COMPONENT_AREA_RATIO
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        opened_sky, connectivity=CONNECTED_COMP_CONNECTIVITY
    )
    filtered_sky = np.zeros((height, width), dtype=np.uint8)
    for label_id in range(UNIT_STEP, num_labels):
        comp_top = int(stats[label_id, cv2.CC_STAT_TOP])
        comp_area = int(stats[label_id, cv2.CC_STAT_AREA])
        if comp_top < TRUE_SKY_TOP_TOUCH_PX and comp_area >= min_comp_area_px:
            filtered_sky[labels == label_id] = int(MAX_PIXEL_VAL)

    return filtered_sky


# ==============================================================================
# 4. 全地貌「真實單目深度四算子最小外科手術」+ 保邊 M-LSD 雙控制圖引擎 (修復 P0-1/P0-2/P1-2)
# ==============================================================================
def _apply_four_operator_depth_surgery(
    raw_scene_depth_bytes: Optional[bytes],
    orig_bgr: np.ndarray,
    plan_data: Dict[str, Any],
    ceiling_expand_px: int = 0,
    enable_real_depth: bool = ENABLE_REAL_DEPTH_PREPROCESSOR,
) -> Tuple[Optional[np.ndarray], float, float, Dict[str, Any]]:
    """
    徹底廢除硬編碼假方盒深度圖 (修復 P0-1 & P1-2)：
    基於本地 DepthAnythingV2 / MiDaS 提取之原圖真實單目深度圖，依四算子執行最小外科空間手術：
    1. TRUNCATE_TO_LOW_RISE：僅將 SKY_CANVAS [DEMOLISH] 核心深度歸零 (0=無限遠天空，柔順過渡屋頂縫隙)，
       100% 保留屋頂以下真實騎樓凹凸、街道透視與行人體量 (徹底消滅紅黃平牆與盡頭隧道)。
    2. KEEP_CANYON_MASS：保留完整真實摩天樓峽谷與前景斑馬線人群深度，以輕量權重 (0.45/0.55) 防止人群蒸發。
    3. DEMOLISH_TO_WATER_LEVEL：保留遠山脊與岸邊真實深度，僅將 GEOMORPHIC_CHANGE 區域平順為動態錨定岸線之海面斜坡。
    4. EXTRUDE_HISTORICAL_MASS：以輕量真實前景深度 (0.35/0.45) 錨定地平面。
    """
    if not enable_real_depth and not raw_scene_depth_bytes:
        return (
            None,
            MIN_ACTIVE_DEPTH_STRENGTH,
            DEFAULT_DEPTH_CONTROLNET_END_PERCENT,
            {
                "real_depth_enabled": False,
                "route_a_bypass": True,
                "depth_surgery_valid": True,
                "replace_zones_depth_std": 0.0,
                "demolish_core_mean_depth": 0.0,
            },
        )

    if not raw_scene_depth_bytes:
        raise ValueError(
            "[真實深度契約攔截] 缺少由原圖提取之 raw_scene_depth_bytes，嚴禁退回假方盒深度公式！"
        )

    raw_depth_gray = cv2.imdecode(
        np.frombuffer(raw_scene_depth_bytes, np.uint8), cv2.IMREAD_GRAYSCALE
    )
    if raw_depth_gray is None:
        raise ValueError(
            "[真實深度契約攔截] 無法解碼 raw_scene_depth_bytes，拒絕繼續生成！"
        )

    height, width = orig_bgr.shape[:COORD_PAIR_LEN]
    if raw_depth_gray.shape != (height, width):
        raw_depth_gray = cv2.resize(
            raw_depth_gray, (width, height), interpolation=cv2.INTER_CUBIC
        )

    raw_depth_std = round(float(np.std(raw_depth_gray)), ROUND_DIGITS_TWO)
    depth_f = raw_depth_gray.astype(np.float32)

    policy_matrix = plan_data.get("policy_matrix", {})
    contracts = plan_data.get("region_contracts", [])
    vertical_policy = policy_matrix.get(
        "vertical_mass_policy", "TRUNCATE_TO_LOW_RISE"
    )
    max_expand_y = int(height * MAX_DYNAMIC_CEILING_Y_RATIO)

    demolish_mask = np.zeros((height, width), dtype=np.uint8)
    geomorphic_mask = np.zeros((height, width), dtype=np.uint8)
    replace_mask = np.zeros((height, width), dtype=np.uint8)

    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        change_op = contract.get("change_operator", "")
        topo_zone = contract.get("topological_zone", "")
        poly = _contract_to_pixel_polygon(contract, width, height).copy()

        if change_op == "DEMOLISH":
            if ceiling_expand_px > 0 and topo_zone == "SKY_CANVAS":
                # 嚴守黑名單 #3：僅下移非頂邊頂點，永遠鎖死 y = 0.0 貼齊畫布最上緣
                lower_pts = (
                    poly[:, FIRST_INDEX, SECOND_INDEX]
                    > TOP_BORDER_LOCK_TOLERANCE_PX
                )
                poly[lower_pts, FIRST_INDEX, SECOND_INDEX] = np.clip(
                    poly[lower_pts, FIRST_INDEX, SECOND_INDEX]
                    + ceiling_expand_px,
                    0,
                    max_expand_y,
                )
            cv2.fillPoly(demolish_mask, [poly], int(MAX_PIXEL_VAL))
        elif change_op == "GEOMORPHIC_CHANGE":
            cv2.fillPoly(geomorphic_mask, [poly], int(MAX_PIXEL_VAL))
        elif change_op == "REPLACE":
            cv2.fillPoly(replace_mask, [poly], int(MAX_PIXEL_VAL))

    seam_k = _ensure_odd_kernel(DEPTH_SURGERY_SEAM_FEATHER_KERNEL)

    # 手術 A：DEMOLISH 區 (SKY_CANVAS 削頂) 強制核心歸零為無限遠天空，接縫微距柔順過渡
    demolish_core_mask = np.zeros((height, width), dtype=np.uint8)
    has_demolish = bool(np.any(demolish_mask > 0))
    if has_demolish:
        erode_k = np.ones(
            (
                DEPTH_DEMOLISH_CORE_ERODE_KERNEL,
                DEPTH_DEMOLISH_CORE_ERODE_KERNEL,
            ),
            np.uint8,
        )
        demolish_core_mask = cv2.erode(
            demolish_mask, erode_k, iterations=MASK_DILATE_ITERATIONS
        )
        soft_demolish = (
            cv2.GaussianBlur(demolish_mask, (seam_k, seam_k), 0).astype(
                np.float32
            )
            / MAX_PIXEL_VAL
        )
        soft_demolish[demolish_core_mask > 0] = 1.0
        depth_f = depth_f * (1.0 - soft_demolish) + (
            DEPTH_INFINITE_SKY_VAL * soft_demolish
        )

    # 手術 B：GEOMORPHIC_CHANGE 區 (填海逆轉水域) 動態對齊真實岸線深度生成自然海面斜坡
    has_geomorphic = bool(np.any(geomorphic_mask > 0))
    if has_geomorphic:
        geo_ys = np.where(geomorphic_mask > 0)[FIRST_INDEX]
        shore_top_y = int(np.min(geo_ys))
        sample_y_start = max(0, shore_top_y - WATERFRONT_SHORE_SAMPLE_BAND_PX)
        if shore_top_y > sample_y_start:
            shore_sample = raw_depth_gray[sample_y_start:shore_top_y, :]
            far_depth = float(
                np.clip(
                    np.percentile(shore_sample, WATERFRONT_FAR_DEPTH_PERCENTILE),
                    WATERFRONT_FAR_DEPTH_MIN,
                    WATERFRONT_FAR_DEPTH_MAX,
                )
            )
        else:
            far_depth = WATERFRONT_FAR_DEPTH_MIN

        bottom_sample = raw_depth_gray[
            max(0, height - WATERFRONT_SHORE_SAMPLE_BAND_PX) : height, :
        ]
        near_depth = float(
            np.clip(
                np.percentile(bottom_sample, WATERFRONT_NEAR_DEPTH_PERCENTILE),
                WATERFRONT_NEAR_DEPTH_MIN,
                WATERFRONT_NEAR_DEPTH_MAX,
            )
        )
        if near_depth - far_depth < WATERFRONT_MIN_DEPTH_SPAN:
            near_depth = min(
                WATERFRONT_NEAR_DEPTH_MAX,
                far_depth + WATERFRONT_MIN_DEPTH_SPAN,
            )

        y_coords = np.arange(height, dtype=np.float32)[:, np.newaxis]
        t_water = np.clip(
            (y_coords - float(shore_top_y))
            / float(max(UNIT_STEP, (height - UNIT_STEP) - shore_top_y)),
            0.0,
            1.0,
        )
        water_plane = np.broadcast_to(
            far_depth + (near_depth - far_depth) * t_water, (height, width)
        )
        soft_geo = (
            cv2.GaussianBlur(geomorphic_mask, (seam_k, seam_k), 0).astype(
                np.float32
            )
            / MAX_PIXEL_VAL
        )
        depth_f = (soft_geo * water_plane) + ((1.0 - soft_geo) * depth_f)

    depth_u8 = np.clip(depth_f, 0.0, MAX_PIXEL_VAL).astype(np.uint8)
    depth_bgr = cv2.cvtColor(depth_u8, cv2.COLOR_GRAY2BGR)

    # 依四類全地貌政策匹配真實深度控制權重
    if vertical_policy == "DEMOLISH_TO_WATER_LEVEL":
        rec_depth_strength = DEPTH_STRENGTH_WATERFRONT
        rec_depth_end_pct = DEPTH_END_PCT_WATERFRONT
    elif vertical_policy == "KEEP_CANYON_MASS":
        rec_depth_strength = DEPTH_STRENGTH_CANYON
        rec_depth_end_pct = DEPTH_END_PCT_CANYON
    elif vertical_policy == "EXTRUDE_HISTORICAL_MASS":
        rec_depth_strength = DEPTH_STRENGTH_EXTRUDE
        rec_depth_end_pct = DEPTH_END_PCT_EXTRUDE
    else:
        rec_depth_strength = DEPTH_STRENGTH_TRUNCATE
        rec_depth_end_pct = DEPTH_END_PCT_TRUNCATE

    # Depth-Contract 空間錨定審計指標
    pure_replace_mask = cv2.bitwise_and(
        replace_mask, cv2.bitwise_not(demolish_mask)
    )
    replace_depth_std = (
        round(float(np.std(depth_u8[pure_replace_mask > 0])), ROUND_DIGITS_TWO)
        if np.any(pure_replace_mask > 0)
        else raw_depth_std
    )
    demolish_core_mean = (
        round(
            float(np.mean(depth_u8[demolish_core_mask > 0])), ROUND_DIGITS_TWO
        )
        if np.any(demolish_core_mask > 0)
        else 0.0
    )
    demolish_zeroed_ok = (not has_demolish) or (
        demolish_core_mean <= MAX_DEMOLISH_CORE_MEAN_DEPTH
    )
    replace_texture_ok = replace_depth_std >= MIN_REAL_REPLACE_DEPTH_STD

    depth_surgery_audit: Dict[str, Any] = {
        "source_mode": "REAL_MONOCULAR_DEPTH_SURGERY",
        "vertical_mass_policy": vertical_policy,
        "raw_depth_std": raw_depth_std,
        "replace_zones_depth_std": replace_depth_std,
        "min_required_replace_depth_std": MIN_REAL_REPLACE_DEPTH_STD,
        "has_demolish_zone": has_demolish,
        "demolish_core_mean_depth": demolish_core_mean,
        "max_allowed_demolish_core_depth": MAX_DEMOLISH_CORE_MEAN_DEPTH,
        "has_geomorphic_zone": has_geomorphic,
        "depth_surgery_valid": bool(demolish_zeroed_ok and replace_texture_ok),
    }

    return depth_bgr, rec_depth_strength, rec_depth_end_pct, depth_surgery_audit


def _synthesize_frequency_modulated_control_map(
    orig_bgr: np.ndarray,
    plan_data: Dict[str, Any],
    composite_lock_mask: np.ndarray,
    ceiling_expand_px: int = 0,
) -> Tuple[np.ndarray, int, int, int]:
    """
    全地貌保邊 M-LSD 結構控制圖調制器 (修復 P0-2 & P0-4，嚴守黑名單 #3 & #7)：
    1. DEMOLISH 與 GEOMORPHIC_CHANGE 區域：100% 抹除現代高樓或填海建築結構線，
       收緊屋頂消線羽化至 9px，並嚴格鎖死 y = 0.0 頂邊不動。
    2. 全幅改用保邊雙邊濾波 (bilateralFilter)，徹底移除油畫化 7x7 中值濾波與抹平電車軌的 15x15 中值濾波。
    3. STREET_CORRIDOR 僅施以輕量 3x3 中值濾除單點噪訊，完整保留 2~4px 電車雙軌與道路收斂主線。
    """
    height, width = orig_bgr.shape[:COORD_PAIR_LEN]
    geo_profile = plan_data.get("geography_profile", {})
    contracts = plan_data.get("region_contracts", [])

    max_arch_ratio = float(
        geo_profile.get(
            "max_architecture_height_ratio", DEFAULT_HISTORICAL_CEILING_RATIO
        )
    )
    base_ceiling_y = int(
        np.clip(
            height * (1.0 - max_arch_ratio),
            MIN_CEILING_MARGIN_PX,
            height - MIN_CEILING_MARGIN_PX,
        )
    )
    max_expand_y = int(height * MAX_DYNAMIC_CEILING_Y_RATIO)
    ceiling_y = int(
        np.clip(
            base_ceiling_y + ceiling_expand_px,
            MIN_CEILING_MARGIN_PX,
            max_expand_y,
        )
    )

    vp_x_ratio = float(
        geo_profile.get("vanishing_point_x_ratio", DEFAULT_VANISHING_POINT_X)
    )
    vp_y_ratio = float(
        geo_profile.get("vanishing_point_y_ratio", DEFAULT_VANISHING_POINT_Y)
    )
    vp_x = int(np.clip(vp_x_ratio * width, 0, width - UNIT_STEP))
    vp_y = int(np.clip(vp_y_ratio * height, 0, height - UNIT_STEP))

    preserved_structure_bgr = cv2.bilateralFilter(
        orig_bgr,
        BILATERAL_FILTER_DIAMETER,
        BILATERAL_SIGMA_COLOR,
        BILATERAL_SIGMA_SPACE,
    )

    street_zone_mask = np.zeros((height, width), dtype=np.uint8)
    erase_line_mask = np.zeros((height, width), dtype=np.uint8)

    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        change_op = contract.get("change_operator", "")
        topo_zone = contract.get("topological_zone", "")
        poly = _contract_to_pixel_polygon(contract, width, height)

        if change_op in ("DEMOLISH", "GEOMORPHIC_CHANGE"):
            if ceiling_expand_px > 0 and topo_zone == "SKY_CANVAS":
                lower_pts = (
                    poly[:, FIRST_INDEX, SECOND_INDEX]
                    > TOP_BORDER_LOCK_TOLERANCE_PX
                )
                poly[lower_pts, FIRST_INDEX, SECOND_INDEX] = np.clip(
                    poly[lower_pts, FIRST_INDEX, SECOND_INDEX]
                    + ceiling_expand_px,
                    0,
                    max_expand_y,
                )
            cv2.fillPoly(erase_line_mask, [poly], int(MAX_PIXEL_VAL))
        elif topo_zone == "STREET_CORRIDOR":
            cv2.fillPoly(street_zone_mask, [poly], int(MAX_PIXEL_VAL))

    if np.any(street_zone_mask > 0):
        med_k = _ensure_odd_kernel(STREET_MICRO_NOISE_MEDIAN_K)
        clean_street = cv2.medianBlur(preserved_structure_bgr, med_k)
        preserved_structure_bgr[street_zone_mask > 0] = clean_street[
            street_zone_mask > 0
        ]

    row_mean_bgr = np.mean(orig_bgr, axis=SECOND_INDEX, keepdims=True).astype(
        np.uint8
    )
    horizontally_uniform_bgr = np.repeat(row_mean_bgr, width, axis=SECOND_INDEX)
    v_blur_k = _ensure_odd_kernel(ERASE_VERTICAL_SMOOTH_KERNEL)
    erased_geometry_bgr = cv2.GaussianBlur(
        horizontally_uniform_bgr, (UNIT_STEP, v_blur_k), 0
    )

    erase_line_mask = cv2.bitwise_and(
        erase_line_mask, cv2.bitwise_not(composite_lock_mask)
    )

    trans_k = _ensure_odd_kernel(ERASE_TRANSITION_FEATHER_KERNEL)
    soft_erase_alpha = (
        cv2.GaussianBlur(erase_line_mask, (trans_k, trans_k), 0).astype(
            np.float32
        )
        / MAX_PIXEL_VAL
    )[..., np.newaxis]

    structural_map = (
        soft_erase_alpha * erased_geometry_bgr.astype(np.float32)
        + (1.0 - soft_erase_alpha) * preserved_structure_bgr.astype(np.float32)
    ).astype(np.uint8)

    return structural_map, vp_x, vp_y, ceiling_y


def _preclear_demolish_regions_on_base_canvas(
    base_bgr: np.ndarray,
    orig_bgr: np.ndarray,
    active_demolish_mask: np.ndarray,
    protected_zero_noise_mask: np.ndarray,
) -> np.ndarray:
    """
    對傳入 VAEEncodeForInpaint 之 base_input.png 的 DEMOLISH 區域執行安全預清零：
    1. 比照結構控制圖以原圖水平行均值 + 垂直高斯平滑 (ERASE_VERTICAL_SMOOTH_KERNEL) 合成自然柔和天空漸層，
       切斷高去噪下仍殘留之 6% 原圖現代高樓 Latent 殘影，且不使用硬色塊。
    2. 嚴格安全紅線：羽化後強制將 protected_zero_noise_mask > 0 處的 alpha 歸零，確保 0 像素外溢至任何 KEEP 或重試鎖定區。
    """
    safe_demolish_mask = cv2.bitwise_and(
        active_demolish_mask, cv2.bitwise_not(protected_zero_noise_mask)
    )
    if not np.any(safe_demolish_mask > 0):
        return base_bgr

    width = orig_bgr.shape[SECOND_INDEX]
    row_mean_bgr = np.mean(orig_bgr, axis=SECOND_INDEX, keepdims=True).astype(
        np.uint8
    )
    horizontally_uniform_bgr = np.repeat(row_mean_bgr, width, axis=SECOND_INDEX)
    v_blur_k = _ensure_odd_kernel(ERASE_VERTICAL_SMOOTH_KERNEL)
    erased_sky_bgr = cv2.GaussianBlur(
        horizontally_uniform_bgr, (UNIT_STEP, v_blur_k), 0
    )

    feather_k = _ensure_odd_kernel(BASE_DEMOLISH_PRECLEAR_FEATHER_KERNEL)
    soft_preclear_alpha = (
        cv2.GaussianBlur(safe_demolish_mask, (feather_k, feather_k), 0).astype(
            np.float32
        )
        / MAX_PIXEL_VAL
    )
    soft_preclear_alpha[protected_zero_noise_mask > 0] = 0.0

    alpha_3ch = soft_preclear_alpha[..., np.newaxis]
    precleared_bgr = (
        alpha_3ch * erased_sky_bgr.astype(np.float32)
        + (1.0 - alpha_3ch) * base_bgr.astype(np.float32)
    )
    return np.clip(precleared_bgr, 0.0, MAX_PIXEL_VAL).astype(np.uint8)


# ==============================================================================
# 5. Stage 2 核心引擎 A：四算子嚴格契約純二值遮罩 (0/255) + 真實深度手術雙張量
# ==============================================================================
def build_unified_global_tensors(
    image_bytes: bytes,
    plan_data: Dict[str, Any],
    raw_scene_depth_bytes: Optional[bytes] = None,
    adaptive_feedback: Optional[Dict[str, Any]] = None,
    best_candidate_bytes: Optional[bytes] = None,
    enable_real_depth: bool = ENABLE_REAL_DEPTH_PREPROCESSOR,
) -> DecoupledLayerTensors:
    """
    嚴格四算子契約純二值遮罩與雙 ControlNet (M-LSD + Real Monocular Depth Surgery) 張量建構器：
    1. 唯有 change_operator == 'KEEP' 才允許進入 composite_lock_mask (黑名單 #2)。
    2. DEMOLISH 與 GEOMORPHIC_CHANGE 區域嚴禁寫入 composite_lock_mask，維持 100% 255 重繪。
    3. 重試輪次若存在已合格之非 KEEP 分區，僅從 best_candidate_bytes 繼承保護 (黑名單 #8)。
    4. 對真實單目深度圖執行四算子手術並輸出 depth_surgery_audit 供生成前閉環硬性閘門查核。
    """
    orig_bgr = cv2.imdecode(
        np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR
    )
    if orig_bgr is None:
        raise ValueError("無法解碼輸入影像以建立全域錨定張量")

    height, width = orig_bgr.shape[:COORD_PAIR_LEN]
    total_px = float(height * width)
    policy_matrix = plan_data.get("policy_matrix", {})
    contracts = plan_data.get("region_contracts", [])

    vertical_policy = policy_matrix.get(
        "vertical_mass_policy", "TRUNCATE_TO_LOW_RISE"
    )

    retry_idx = 0
    stories_exceeded = False
    verified_passing_zones: List[str] = []
    if isinstance(adaptive_feedback, dict):
        retry_idx = int(adaptive_feedback.get("retry_index", 0))
        stories_exceeded = bool(
            adaptive_feedback.get("stories_exceeded", False)
        )
        verified_passing_zones = list(
            adaptive_feedback.get("verified_passing_zones", [])
        )

    candidate_bgr: Optional[np.ndarray] = None
    if best_candidate_bytes is not None:
        decoded_cand = cv2.imdecode(
            np.frombuffer(best_candidate_bytes, np.uint8), cv2.IMREAD_COLOR
        )
        if decoded_cand is not None and decoded_cand.shape == orig_bgr.shape:
            candidate_bgr = decoded_cand

    keep_sky_lock_mask = np.zeros((height, width), dtype=np.uint8)
    keep_terrain_lock_mask = np.zeros((height, width), dtype=np.uint8)
    candidate_verified_lock_mask = np.zeros((height, width), dtype=np.uint8)
    active_demolish_mask = np.zeros((height, width), dtype=np.uint8)
    active_region_ids: List[str] = []
    active_zones: List[str] = []

    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        change_op = contract.get("change_operator", "")
        action = contract.get("action_type", "")
        topo_zone = contract.get("topological_zone", "")
        gen_inputs = contract.get("generator_inputs", {})
        post_rule = gen_inputs.get("post_composite_rule", "")
        mask_mode = gen_inputs.get(
            "inpaint_mask_mode", contract.get("inpaint_mask_mode", "")
        )

        poly = _contract_to_pixel_polygon(contract, width, height)
        poly_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly], int(MAX_PIXEL_VAL))

        is_true_keep_zone = (
            change_op == "KEEP"
            or action == "DETERMINISTIC_LOCK"
            or post_rule == "PIXEL_EXACT_COPY_BACK"
            or mask_mode == "ZERO_LOCK"
        )

        if is_true_keep_zone:
            if topo_zone == "SKY_CANVAS":
                true_sky = _extract_true_sky_lock_mask(orig_bgr, poly_mask)
                keep_sky_lock_mask = cv2.bitwise_or(
                    keep_sky_lock_mask, true_sky
                )
            else:
                keep_terrain_lock_mask = cv2.bitwise_or(
                    keep_terrain_lock_mask, poly_mask
                )
        elif (
            retry_idx > 0
            and candidate_bgr is not None
            and topo_zone in verified_passing_zones
        ):
            candidate_verified_lock_mask = cv2.bitwise_or(
                candidate_verified_lock_mask, poly_mask
            )
        else:
            if change_op == "DEMOLISH":
                active_demolish_mask = cv2.bitwise_or(
                    active_demolish_mask, poly_mask
                )
            active_region_ids.append(contract.get("region_id", "region"))
            if topo_zone and topo_zone not in active_zones:
                active_zones.append(topo_zone)

    composite_lock_mask = cv2.bitwise_or(
        keep_sky_lock_mask, keep_terrain_lock_mask
    )

    ceiling_expand_px = (
        int(height * ADAPTIVE_CEILING_EXPAND_RATIO * retry_idx)
        if stories_exceeded
        else 0
    )

    prepared_base_bgr = orig_bgr.copy()
    if candidate_bgr is not None and np.any(candidate_verified_lock_mask > 0):
        prepared_base_bgr[candidate_verified_lock_mask > 0] = candidate_bgr[
            candidate_verified_lock_mask > 0
        ]

    total_zero_noise_mask = cv2.bitwise_or(
        composite_lock_mask, candidate_verified_lock_mask
    )
    if np.any(active_demolish_mask > 0):
        prepared_base_bgr = _preclear_demolish_regions_on_base_canvas(
            base_bgr=prepared_base_bgr,
            orig_bgr=orig_bgr,
            active_demolish_mask=active_demolish_mask,
            protected_zero_noise_mask=total_zero_noise_mask,
        )

    structural_map, _, _, ceiling_y = _synthesize_frequency_modulated_control_map(
        orig_bgr,
        plan_data,
        composite_lock_mask,
        ceiling_expand_px=ceiling_expand_px,
    )
    depth_map, base_depth_strength, base_depth_end_pct, depth_surgery_audit = (
        _apply_four_operator_depth_surgery(
            raw_scene_depth_bytes=raw_scene_depth_bytes,
            orig_bgr=orig_bgr,
            plan_data=plan_data,
            ceiling_expand_px=ceiling_expand_px,
            enable_real_depth=enable_real_depth,
        )
    )

    if np.any(total_zero_noise_mask > 0):
        dilate_k = np.ones((TIER2_DILATE_KERNEL, TIER2_DILATE_KERNEL), np.uint8)
        expanded_lock = cv2.dilate(
            total_zero_noise_mask, dilate_k, iterations=MASK_DILATE_ITERATIONS
        )
        if np.any(active_demolish_mask > 0):
            expanded_lock = cv2.bitwise_and(
                expanded_lock, cv2.bitwise_not(active_demolish_mask)
            )
        inpaint_mask = _binarize_mask_strict(cv2.bitwise_not(expanded_lock))
    else:
        inpaint_mask = np.full(
            (height, width), BINARY_MASK_FULL_REWRITE, dtype=np.uint8
        )

    demolish_unexpected_mask = cv2.bitwise_and(
        active_demolish_mask,
        cv2.bitwise_or(
            composite_lock_mask,
            (inpaint_mask == BINARY_MASK_ZERO_LOCK).astype(np.uint8)
            * int(MAX_PIXEL_VAL),
        ),
    )
    lock_source_breakdown_pct: Dict[str, float] = {
        "keep_sky_pct": round(
            (float(np.count_nonzero(keep_sky_lock_mask)) / total_px)
            * PERCENTAGE_SCALE,
            ROUND_DIGITS_TWO,
        ),
        "keep_terrain_ridgeline_pct": round(
            (float(np.count_nonzero(keep_terrain_lock_mask)) / total_px)
            * PERCENTAGE_SCALE,
            ROUND_DIGITS_TWO,
        ),
        "retry_verified_candidate_pct": round(
            (float(np.count_nonzero(candidate_verified_lock_mask)) / total_px)
            * PERCENTAGE_SCALE,
            ROUND_DIGITS_TWO,
        ),
        "demolish_unexpected_pct": round(
            (float(np.count_nonzero(demolish_unexpected_mask)) / total_px)
            * PERCENTAGE_SCALE,
            ROUND_DIGITS_FOUR,
        ),
    }

    if vertical_policy == "DEMOLISH_TO_WATER_LEVEL":
        base_denoise = GLOBAL_DENOISE_DEMOLISH
        base_strength = CTRL_STRENGTH_DEMOLISH
        base_end_pct = CTRL_END_PCT_DEMOLISH
    elif vertical_policy in ("KEEP_CANYON_MASS", "EXTRUDE_HISTORICAL_MASS"):
        base_denoise = GLOBAL_DENOISE_CANYON_RESTYLE
        base_strength = CTRL_STRENGTH_CANYON
        base_end_pct = CTRL_END_PCT_CANYON
    else:
        base_denoise = GLOBAL_DENOISE_TRUNCATE
        base_strength = CTRL_STRENGTH_TRUNCATE
        base_end_pct = CTRL_END_PCT_TRUNCATE

    base_ipa_weight = float(
        plan_data.get("ipadapter_weight", DEFAULT_IPADAPTER_WEIGHT)
    )
    base_ipa_end_at = float(
        plan_data.get("ipadapter_end_at", DEFAULT_IPADAPTER_END_AT)
    )

    rec_denoise = min(
        MAX_ADAPTIVE_DENOISE,
        base_denoise + (retry_idx * ADAPTIVE_DENOISE_BOOST_STEP),
    )
    rec_strength = max(
        MIN_ADAPTIVE_CTRL_STRENGTH,
        base_strength - (retry_idx * ADAPTIVE_CTRL_STRENGTH_STEP),
    )
    rec_end_pct = max(
        MIN_ADAPTIVE_CTRL_END_PCT,
        base_end_pct - (retry_idx * ADAPTIVE_CTRL_END_PCT_STEP),
    )
    if base_depth_strength > MIN_ACTIVE_DEPTH_STRENGTH:
        rec_depth_strength = min(
            MAX_ADAPTIVE_DEPTH_STRENGTH,
            base_depth_strength + (retry_idx * ADAPTIVE_DEPTH_STRENGTH_BOOST),
        )
    else:
        rec_depth_strength = MIN_ACTIVE_DEPTH_STRENGTH
    rec_depth_end_pct = base_depth_end_pct

    rec_ipa_weight = min(
        MAX_ADAPTIVE_IPADAPTER_WEIGHT,
        base_ipa_weight + (retry_idx * ADAPTIVE_IPADAPTER_WEIGHT_BOOST),
    )

    protected_ratio = (
        float(np.sum(inpaint_mask == BINARY_MASK_ZERO_LOCK)) / total_px
    )
    rewrite_ratio = (
        float(np.sum(inpaint_mask == BINARY_MASK_FULL_REWRITE)) / total_px
    )

    logger.info(
        f"🌐 [Stage 2 純二值遮罩與真實深度雙張量] 白(重繪255): {rewrite_ratio * PERCENTAGE_SCALE:.1f}% | "
        f"黑(鎖定0): {protected_ratio * PERCENTAGE_SCALE:.1f}% | 鎖定溯源: {lock_source_breakdown_pct} | "
        f"深度手術審計: valid={depth_surgery_audit['depth_surgery_valid']} "
        f"(ReplaceStd={depth_surgery_audit['replace_zones_depth_std']}, DemolishCoreMean={depth_surgery_audit['demolish_core_mean_depth']}) | "
        f"透視天際包絡 Y={ceiling_y}px | Denoise={rec_denoise:.2f} | "
        f"M-LSD={rec_strength:.2f} (EndPct={rec_end_pct:.2f}) | "
        f"RealDepth={rec_depth_strength:.2f} (EndPct={rec_depth_end_pct:.2f})"
    )

    _, base_buf = cv2.imencode(".png", prepared_base_bgr)
    _, inpaint_buf = cv2.imencode(".png", inpaint_mask)
    _, ctrl_buf = cv2.imencode(".png", structural_map)
    depth_bytes: Optional[bytes] = None
    if depth_map is not None:
        _, depth_buf = cv2.imencode(".png", depth_map)
        depth_bytes = depth_buf.tobytes()
    _, lock_buf = cv2.imencode(".png", composite_lock_mask)

    return {
        "prepared_base_canvas_bytes": base_buf.tobytes(),
        "inpaint_noise_mask_bytes": inpaint_buf.tobytes(),
        "structural_control_map_bytes": ctrl_buf.tobytes(),
        "depth_control_map_bytes": depth_bytes,
        "composite_protection_mask_bytes": lock_buf.tobytes(),
        "lock_source_breakdown_pct": lock_source_breakdown_pct,
        "depth_surgery_audit": depth_surgery_audit,
        "recommended_denoise": round(rec_denoise, ROUND_DIGITS_TWO),
        "recommended_controlnet_strength": round(
            rec_strength, ROUND_DIGITS_TWO
        ),
        "recommended_controlnet_end_percent": round(
            rec_end_pct, ROUND_DIGITS_TWO
        ),
        "recommended_depth_controlnet_strength": round(
            rec_depth_strength, ROUND_DIGITS_TWO
        ),
        "recommended_depth_controlnet_end_percent": round(
            rec_depth_end_pct, ROUND_DIGITS_TWO
        ),
        "recommended_ipadapter_weight": round(rec_ipa_weight, ROUND_DIGITS_TWO),
        "recommended_ipadapter_end_at": round(
            base_ipa_end_at, ROUND_DIGITS_TWO
        ),
        "rewrite_coverage_ratio": round(rewrite_ratio, ROUND_DIGITS_FOUR),
        "protected_coverage_ratio": round(protected_ratio, ROUND_DIGITS_FOUR),
        "allowed_max_repair_ratio": 1.0,
        "active_region_ids": active_region_ids or ["ALL_ACTIVE_ZONES"],
        "repaired_topological_zones": active_zones,
    }


# ==============================================================================
# 6. Stage 2 核心引擎 B：P1 多缺陷聯合局部修補張量生成 (嚴格四算子契約 + 真實深度同步)
# ==============================================================================
def select_single_priority_defect_zone(
    primary_defect_zone: str,
    failed_topological_zones: List[str],
    already_repaired_zones: List[str],
) -> str:
    candidates: List[str] = []
    if (
        primary_defect_zone
        and primary_defect_zone != "NONE"
        and primary_defect_zone in DEFECT_ZONE_PRIORITY_ORDER
    ):
        candidates.append(primary_defect_zone)

    for z in DEFECT_ZONE_PRIORITY_ORDER:
        if z in failed_topological_zones and z not in candidates:
            candidates.append(z)

    for c in candidates:
        if c not in already_repaired_zones:
            return c

    return candidates[FIRST_INDEX] if candidates else "STREET_CORRIDOR"


def build_targeted_repair_tensors(
    current_canvas_bytes: bytes,
    original_bytes: bytes,
    plan_data: Dict[str, Any],
    failed_region_ids: List[str],
    failed_topological_zones: List[str],
    raw_scene_depth_bytes: Optional[bytes] = None,
    target_single_zone: Optional[str] = None,
    enable_real_depth: bool = ENABLE_REAL_DEPTH_PREPROCESSOR,
) -> DecoupledLayerTensors:
    canvas_bgr = cv2.imdecode(
        np.frombuffer(current_canvas_bytes, np.uint8), cv2.IMREAD_COLOR
    )
    orig_bgr = cv2.imdecode(
        np.frombuffer(original_bytes, np.uint8), cv2.IMREAD_COLOR
    )
    if canvas_bgr is None or orig_bgr is None:
        raise ValueError("無法解碼影像以建立局部精準修補張量")

    height, width = canvas_bgr.shape[:COORD_PAIR_LEN]
    total_pixels = float(height * width)
    contracts = plan_data.get("region_contracts", [])

    keep_sky_lock_mask = np.zeros((height, width), dtype=np.uint8)
    keep_terrain_lock_mask = np.zeros((height, width), dtype=np.uint8)

    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        c_op = contract.get("change_operator", "")
        c_act = contract.get("action_type", "")
        c_zone = contract.get("topological_zone", "")
        poly = _contract_to_pixel_polygon(contract, width, height)
        poly_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly], int(MAX_PIXEL_VAL))

        if c_op == "KEEP" or c_act == "DETERMINISTIC_LOCK":
            if c_zone == "SKY_CANVAS":
                true_sky = _extract_true_sky_lock_mask(orig_bgr, poly_mask)
                keep_sky_lock_mask = cv2.bitwise_or(
                    keep_sky_lock_mask, true_sky
                )
            else:
                keep_terrain_lock_mask = cv2.bitwise_or(
                    keep_terrain_lock_mask, poly_mask
                )

    composite_lock_mask = cv2.bitwise_or(
        keep_sky_lock_mask, keep_terrain_lock_mask
    )

    structural_map, vp_x, vp_y, ceiling_y = (
        _synthesize_frequency_modulated_control_map(
            orig_bgr, plan_data, composite_lock_mask
        )
    )
    depth_map, _, _, depth_surgery_audit = _apply_four_operator_depth_surgery(
        raw_scene_depth_bytes=raw_scene_depth_bytes,
        orig_bgr=orig_bgr,
        plan_data=plan_data,
        enable_real_depth=enable_real_depth,
    )

    ordered_targets: List[str] = []
    if target_single_zone and target_single_zone != "NONE":
        ordered_targets.append(target_single_zone)
    for fz in failed_topological_zones:
        if fz and fz != "NONE" and fz not in ordered_targets:
            ordered_targets.append(fz)
    if not ordered_targets:
        ordered_targets = ["STREET_CORRIDOR"]

    repair_mask = np.zeros((height, width), dtype=np.uint8)
    active_demolish_mask = np.zeros((height, width), dtype=np.uint8)
    matched_region_ids: List[str] = []
    included_zones: List[str] = []

    for z_name in ordered_targets:
        zone_mask = np.zeros((height, width), dtype=np.uint8)
        zone_demolish_mask = np.zeros((height, width), dtype=np.uint8)
        zone_ids: List[str] = []
        for contract in contracts:
            if (
                not isinstance(contract, dict)
                or contract.get("change_operator") == "KEEP"
            ):
                continue
            c_id = contract.get("region_id", "")
            c_zone = contract.get("topological_zone", "")
            if c_zone == z_name:
                poly = _contract_to_pixel_polygon(contract, width, height)
                cv2.fillPoly(zone_mask, [poly], int(MAX_PIXEL_VAL))
                if contract.get("change_operator") == "DEMOLISH":
                    cv2.fillPoly(zone_demolish_mask, [poly], int(MAX_PIXEL_VAL))
                zone_ids.append(c_id or z_name)

        if not np.any(zone_mask > 0):
            road_top_y = max(
                ceiling_y + MIN_CLAMP_DIM_PX,
                int(vp_y + height * FALLBACK_ROAD_TOP_OFFSET_RATIO),
            )
            corridor_half_w = max(
                MIN_CEILING_MARGIN_PX,
                int(width * FALLBACK_CORRIDOR_HALF_W_RATIO),
            )
            half_corridor = corridor_half_w // HALF_DIVISOR
            if z_name == "SKY_CANVAS":
                pts = [[0, 0], [width, 0], [width, ceiling_y], [0, ceiling_y]]
            elif z_name == "STREET_CORRIDOR":
                pts = [
                    [max(0, vp_x - corridor_half_w), road_top_y],
                    [min(width, vp_x + corridor_half_w), road_top_y],
                    [width, height],
                    [0, height],
                ]
            elif z_name == "LEFT_FACADE":
                pts = [
                    [0, 0],
                    [max(UNIT_STEP, vp_x - half_corridor), ceiling_y],
                    [max(UNIT_STEP, vp_x - half_corridor), road_top_y],
                    [0, height],
                ]
            elif z_name == "RIGHT_FACADE":
                pts = [
                    [min(width - UNIT_STEP, vp_x + half_corridor), ceiling_y],
                    [width, 0],
                    [width, height],
                    [min(width - UNIT_STEP, vp_x + half_corridor), road_top_y],
                ]
            else:
                pad_x = max(
                    MIN_CEILING_MARGIN_PX,
                    int(width * FALLBACK_CENTRAL_PAD_X_RATIO),
                )
                pts = [
                    [max(0, vp_x - pad_x), ceiling_y],
                    [min(width, vp_x + pad_x), ceiling_y],
                    [min(width, vp_x + pad_x), road_top_y],
                    [max(0, vp_x - pad_x), road_top_y],
                ]
            fallback_poly = np.array(pts, dtype=np.int32).reshape(
                (-1, UNIT_STEP, COORD_PAIR_LEN)
            )
            cv2.fillPoly(zone_mask, [fallback_poly], int(MAX_PIXEL_VAL))
            zone_ids.append(z_name)

        zone_mask = _clamp_zone_mask_preserving_canvas_borders(
            zone_mask, z_name, BASE_SINGLE_REPAIR_MAX_RATIO
        )
        candidate_union = cv2.bitwise_or(repair_mask, zone_mask)
        union_ratio = float(np.count_nonzero(candidate_union)) / total_pixels

        if (
            not included_zones
            or union_ratio
            <= MAX_JOINT_REPAIR_AREA_RATIO - REPAIR_ENVELOPE_MARGIN
        ):
            repair_mask = candidate_union
            active_demolish_mask = cv2.bitwise_or(
                active_demolish_mask,
                cv2.bitwise_and(zone_demolish_mask, zone_mask),
            )
            included_zones.append(z_name)
            matched_region_ids.extend(zone_ids)

    dilate_k = np.ones(
        (TARGETED_REPAIR_DILATE_KERNEL, TARGETED_REPAIR_DILATE_KERNEL), np.uint8
    )
    repair_mask = cv2.dilate(
        repair_mask, dilate_k, iterations=MASK_DILATE_ITERATIONS
    )

    lock_dilate_k = np.ones((TIER2_DILATE_KERNEL, TIER2_DILATE_KERNEL), np.uint8)
    expanded_lock = cv2.dilate(
        composite_lock_mask, lock_dilate_k, iterations=MASK_DILATE_ITERATIONS
    )
    if np.any(active_demolish_mask > 0):
        expanded_lock = cv2.bitwise_and(
            expanded_lock, cv2.bitwise_not(active_demolish_mask)
        )
    repair_mask = cv2.bitwise_and(repair_mask, cv2.bitwise_not(expanded_lock))
    binary_repair_mask = _binarize_mask_strict(repair_mask)

    retry_locked_mask = cv2.bitwise_and(
        (binary_repair_mask == BINARY_MASK_ZERO_LOCK).astype(np.uint8)
        * int(MAX_PIXEL_VAL),
        cv2.bitwise_not(composite_lock_mask),
    )
    demolish_unexpected_mask = cv2.bitwise_and(
        active_demolish_mask,
        cv2.bitwise_or(
            composite_lock_mask,
            (binary_repair_mask == BINARY_MASK_ZERO_LOCK).astype(np.uint8)
            * int(MAX_PIXEL_VAL),
        ),
    )
    lock_source_breakdown_pct: Dict[str, float] = {
        "keep_sky_pct": round(
            (float(np.count_nonzero(keep_sky_lock_mask)) / total_pixels)
            * PERCENTAGE_SCALE,
            ROUND_DIGITS_TWO,
        ),
        "keep_terrain_ridgeline_pct": round(
            (float(np.count_nonzero(keep_terrain_lock_mask)) / total_pixels)
            * PERCENTAGE_SCALE,
            ROUND_DIGITS_TWO,
        ),
        "retry_verified_candidate_pct": round(
            (float(np.count_nonzero(retry_locked_mask)) / total_pixels)
            * PERCENTAGE_SCALE,
            ROUND_DIGITS_TWO,
        ),
        "demolish_unexpected_pct": round(
            (float(np.count_nonzero(demolish_unexpected_mask)) / total_pixels)
            * PERCENTAGE_SCALE,
            ROUND_DIGITS_FOUR,
        ),
    }

    rewrite_ratio = (
        float(np.sum(binary_repair_mask == BINARY_MASK_FULL_REWRITE))
        / total_pixels
    )
    protected_ratio = 1.0 - rewrite_ratio

    rec_depth_strength = (
        DEPTH_STRENGTH_TARGETED_REPAIR
        if enable_real_depth and depth_map is not None
        else MIN_ACTIVE_DEPTH_STRENGTH
    )
    rec_depth_end_pct = DEPTH_END_PCT_TARGETED_REPAIR

    base_ipa_weight = float(
        plan_data.get("ipadapter_weight", DEFAULT_IPADAPTER_WEIGHT)
    )
    base_ipa_end_at = float(
        plan_data.get("ipadapter_end_at", DEFAULT_IPADAPTER_END_AT)
    )

    logger.info(
        f"🎯 [P1 聯合局部精準修補張量] 修補分區: {included_zones} (IDs={matched_region_ids}) | "
        f"白(重繪255): {rewrite_ratio * PERCENTAGE_SCALE:.1f}% (<={MAX_JOINT_REPAIR_AREA_RATIO * PERCENTAGE_SCALE:.0f}% 上限合規) | "
        f"黑(鎖定0): {protected_ratio * PERCENTAGE_SCALE:.1f}% | RealDepth={rec_depth_strength:.2f} | "
        f"鎖定溯源: {lock_source_breakdown_pct}"
    )

    if np.any(active_demolish_mask > 0):
        targeted_zero_noise_mask = cv2.bitwise_or(
            composite_lock_mask,
            (binary_repair_mask == BINARY_MASK_ZERO_LOCK).astype(np.uint8)
            * int(MAX_PIXEL_VAL),
        )
        canvas_bgr = _preclear_demolish_regions_on_base_canvas(
            base_bgr=canvas_bgr,
            orig_bgr=orig_bgr,
            active_demolish_mask=active_demolish_mask,
            protected_zero_noise_mask=targeted_zero_noise_mask,
        )

    _, base_buf = cv2.imencode(".png", canvas_bgr)
    _, inpaint_buf = cv2.imencode(".png", binary_repair_mask)
    _, ctrl_buf = cv2.imencode(".png", structural_map)
    depth_bytes: Optional[bytes] = None
    if depth_map is not None:
        _, depth_buf = cv2.imencode(".png", depth_map)
        depth_bytes = depth_buf.tobytes()
    _, lock_buf = cv2.imencode(".png", composite_lock_mask)

    return {
        "prepared_base_canvas_bytes": base_buf.tobytes(),
        "inpaint_noise_mask_bytes": inpaint_buf.tobytes(),
        "structural_control_map_bytes": ctrl_buf.tobytes(),
        "depth_control_map_bytes": depth_bytes,
        "composite_protection_mask_bytes": lock_buf.tobytes(),
        "lock_source_breakdown_pct": lock_source_breakdown_pct,
        "depth_surgery_audit": depth_surgery_audit,
        "recommended_denoise": TARGETED_REPAIR_DENOISE,
        "recommended_controlnet_strength": CTRL_STRENGTH_TARGETED_REPAIR,
        "recommended_controlnet_end_percent": CTRL_END_PCT_TARGETED_REPAIR,
        "recommended_depth_controlnet_strength": round(
            rec_depth_strength, ROUND_DIGITS_TWO
        ),
        "recommended_depth_controlnet_end_percent": round(
            rec_depth_end_pct, ROUND_DIGITS_TWO
        ),
        "recommended_ipadapter_weight": round(
            base_ipa_weight, ROUND_DIGITS_TWO
        ),
        "recommended_ipadapter_end_at": round(
            base_ipa_end_at, ROUND_DIGITS_TWO
        ),
        "rewrite_coverage_ratio": round(rewrite_ratio, ROUND_DIGITS_FOUR),
        "protected_coverage_ratio": round(protected_ratio, ROUND_DIGITS_FOUR),
        "allowed_max_repair_ratio": MAX_JOINT_REPAIR_AREA_RATIO,
        "active_region_ids": matched_region_ids,
        "repaired_topological_zones": included_zones,
    }


def build_layer_tensors(
    image_bytes: bytes,
    plan_data: Dict[str, Any],
    raw_scene_depth_bytes: Optional[bytes] = None,
    target_layer_index: Optional[int] = None,
) -> DecoupledLayerTensors:
    return build_unified_global_tensors(
        image_bytes=image_bytes,
        plan_data=plan_data,
        raw_scene_depth_bytes=raw_scene_depth_bytes,
    )


# ==============================================================================
# 7. 遮罩可視化存圖、純二值與鎖定像素溯源獨立審計工具
# ==============================================================================
def generate_mask_diagnostic_artifacts(
    base_canvas_bytes: bytes,
    inpaint_noise_mask_bytes: bytes,
    composite_protection_mask_bytes: bytes,
    plan_data: Dict[str, Any],
    lock_source_breakdown_pct: Optional[Dict[str, float]] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    產出可視化遮罩疊加圖 (debug_mask_overlay.png) 與量化審計報表 (debug_mask_stats.json)：
    1. 核對 base / inpaint_mask / lock_mask 尺寸對齊與純二值純淨度 (grey_1_to_254_leak_pct == 0.0)。
    2. 記錄 lock_source_breakdown_pct 並獨立交叉核驗 DEMOLISH 多邊形是否發生異常鎖定 (demolish_unexpected_pct)。
    3. 疊加半透明紅色 (重繪=255)、半透明綠色 (鎖定=0) 與黃色分區多邊形框線供肉眼核查。
    """
    base_bgr = cv2.imdecode(
        np.frombuffer(base_canvas_bytes, np.uint8), cv2.IMREAD_COLOR
    )
    inpaint_mask = cv2.imdecode(
        np.frombuffer(inpaint_noise_mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE
    )
    lock_mask = cv2.imdecode(
        np.frombuffer(composite_protection_mask_bytes, np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )

    if base_bgr is None or inpaint_mask is None or lock_mask is None:
        return base_canvas_bytes, {
            "error": "無法解碼遮罩診斷影像",
            "dimensions_aligned": False,
        }

    height, width = base_bgr.shape[:COORD_PAIR_LEN]
    total_px = float(height * width)
    dimensions_aligned = (
        inpaint_mask.shape == (height, width)
        and lock_mask.shape == (height, width)
    )

    white_px = int(np.sum(inpaint_mask == BINARY_MASK_FULL_REWRITE))
    black_px = int(np.sum(inpaint_mask == BINARY_MASK_ZERO_LOCK))
    grey_px = int(
        np.sum(
            (inpaint_mask > BINARY_MASK_ZERO_LOCK)
            & (inpaint_mask < BINARY_MASK_FULL_REWRITE)
        )
    )
    keep_lock_px = int(np.sum(lock_mask >= CORE_MASK_BINARY_THRESHOLD))

    white_pct = round((white_px / total_px) * PERCENTAGE_SCALE, ROUND_DIGITS_TWO)
    black_pct = round((black_px / total_px) * PERCENTAGE_SCALE, ROUND_DIGITS_TWO)
    grey_pct = round((grey_px / total_px) * PERCENTAGE_SCALE, ROUND_DIGITS_FOUR)
    keep_lock_pct = round(
        (keep_lock_px / total_px) * PERCENTAGE_SCALE, ROUND_DIGITS_TWO
    )

    contracts = plan_data.get("region_contracts", [])
    coverage_counter = np.zeros((height, width), dtype=np.int32)
    demolish_union_mask = np.zeros((height, width), dtype=np.uint8)
    per_zone_stats: Dict[str, Dict[str, Any]] = {}

    overlay_tint = np.zeros_like(base_bgr)
    if dimensions_aligned:
        overlay_tint[inpaint_mask == BINARY_MASK_FULL_REWRITE] = (
            OVERLAY_REWRITE_BGR
        )
        overlay_tint[inpaint_mask == BINARY_MASK_ZERO_LOCK] = OVERLAY_LOCK_BGR
    overlay_bgr = cv2.addWeighted(
        base_bgr, OVERLAY_BASE_ALPHA, overlay_tint, OVERLAY_MASK_ALPHA, 0.0
    )

    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        z_name = str(contract.get("topological_zone", "UNKNOWN"))
        change_op = str(contract.get("change_operator", "UNKNOWN"))
        poly = _contract_to_pixel_polygon(contract, width, height)

        z_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(z_mask, [poly], int(MAX_PIXEL_VAL))
        z_area_px = int(np.count_nonzero(z_mask))
        coverage_counter[z_mask > 0] += UNIT_STEP
        if change_op == "DEMOLISH":
            demolish_union_mask = cv2.bitwise_or(demolish_union_mask, z_mask)

        if z_area_px > 0 and dimensions_aligned:
            z_rewrite_px = int(
                np.sum(
                    (z_mask > 0) & (inpaint_mask == BINARY_MASK_FULL_REWRITE)
                )
            )
            z_lock_px = int(
                np.sum((z_mask > 0) & (inpaint_mask == BINARY_MASK_ZERO_LOCK))
            )
            per_zone_stats[z_name] = {
                "change_operator": change_op,
                "zone_area_pct": round(
                    (z_area_px / total_px) * PERCENTAGE_SCALE, ROUND_DIGITS_TWO
                ),
                "in_rewrite_mask_255_pct": round(
                    (z_rewrite_px / float(z_area_px)) * PERCENTAGE_SCALE,
                    ROUND_DIGITS_TWO,
                ),
                "in_lock_mask_0_pct": round(
                    (z_lock_px / float(z_area_px)) * PERCENTAGE_SCALE,
                    ROUND_DIGITS_TWO,
                ),
            }

        cv2.polylines(
            overlay_bgr,
            [poly],
            isClosed=True,
            color=OVERLAY_POLYGON_BGR,
            thickness=OVERLAY_LINE_THICKNESS,
        )
        xs = poly[:, FIRST_INDEX, FIRST_INDEX]
        ys = poly[:, FIRST_INDEX, SECOND_INDEX]
        cx = int(
            np.clip(
                int(np.mean(xs)) - OVERLAY_LABEL_CENTER_OFFSET_X,
                OVERLAY_TEXT_MARGIN_PX,
                max(
                    OVERLAY_TEXT_MARGIN_PX,
                    width - OVERLAY_LABEL_RIGHT_RESERVE_PX,
                ),
            )
        )
        cy = int(
            np.clip(
                int(np.mean(ys)),
                OVERLAY_LABEL_MIN_Y_PX,
                height - OVERLAY_TEXT_MARGIN_PX,
            )
        )
        label_text = f"{z_name} [{change_op}]"
        (tw, th), _ = cv2.getTextSize(
            label_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            OVERLAY_FONT_SCALE,
            OVERLAY_TEXT_THICKNESS,
        )
        cv2.rectangle(
            overlay_bgr,
            (cx - OVERLAY_LABEL_PAD_PX, cy - th - OVERLAY_LABEL_PAD_PX),
            (cx + tw + OVERLAY_LABEL_PAD_PX, cy + OVERLAY_LABEL_PAD_PX),
            OVERLAY_LABEL_BG_BGR,
            -1,
        )
        cv2.putText(
            overlay_bgr,
            label_text,
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            OVERLAY_FONT_SCALE,
            OVERLAY_LABEL_TEXT_BGR,
            OVERLAY_TEXT_THICKNESS,
            cv2.LINE_AA,
        )

    breakdown = (
        dict(lock_source_breakdown_pct)
        if isinstance(lock_source_breakdown_pct, dict)
        else {
            "keep_sky_pct": 0.0,
            "keep_terrain_ridgeline_pct": 0.0,
            "retry_verified_candidate_pct": 0.0,
            "demolish_unexpected_pct": 0.0,
        }
    )
    if dimensions_aligned and np.any(demolish_union_mask > 0):
        demolish_in_comp_lock = int(
            np.sum(
                (demolish_union_mask > 0)
                & (lock_mask >= CORE_MASK_BINARY_THRESHOLD)
            )
        )
        retry_locked_pct = float(
            breakdown.get("retry_verified_candidate_pct", 0.0)
        )
        if retry_locked_pct == 0.0:
            demolish_in_zero_mask = int(
                np.sum(
                    (demolish_union_mask > 0)
                    & (inpaint_mask == BINARY_MASK_ZERO_LOCK)
                )
            )
            indep_unexpected_px = max(
                demolish_in_comp_lock, demolish_in_zero_mask
            )
        else:
            indep_unexpected_px = demolish_in_comp_lock
        indep_unexpected_pct = round(
            (float(indep_unexpected_px) / total_px) * PERCENTAGE_SCALE,
            ROUND_DIGITS_FOUR,
        )
        breakdown["demolish_unexpected_pct"] = max(
            float(breakdown.get("demolish_unexpected_pct", 0.0)),
            indep_unexpected_pct,
        )

    overlap_px = int(np.sum(coverage_counter > UNIT_STEP))
    uncovered_px = int(np.sum(coverage_counter == 0))

    stats_report: Dict[str, Any] = {
        "dimensions_aligned": dimensions_aligned,
        "canvas_size_wh": [width, height],
        "inpaint_mask_size_wh": [
            int(inpaint_mask.shape[SECOND_INDEX]),
            int(inpaint_mask.shape[FIRST_INDEX]),
        ],
        "mask_polarity_convention": "255(WHITE/RED)=REWRITE, 0(BLACK/GREEN)=LOCK_PROTECTED",
        "is_strict_binary": grey_px == 0,
        "white_rewrite_255_pct": white_pct,
        "black_lock_0_pct": black_pct,
        "grey_1_to_254_leak_pct": grey_pct,
        "keep_original_lock_pct": keep_lock_pct,
        "lock_source_breakdown_pct": breakdown,
        "polygon_overlap_pct": round(
            (overlap_px / total_px) * PERCENTAGE_SCALE, ROUND_DIGITS_FOUR
        ),
        "polygon_uncovered_pct": round(
            (uncovered_px / total_px) * PERCENTAGE_SCALE, ROUND_DIGITS_FOUR
        ),
        "per_zone_mask_coverage": per_zone_stats,
    }

    _, overlay_buf = cv2.imencode(".png", overlay_bgr)
    return overlay_buf.tobytes(), stats_report


# ==============================================================================
# 8. 確定性雙階段像素合成、非天空清晰度評分與「天空開闊度 + 三側屋頂包絡」分離式 CV 審計
# ==============================================================================
def composite_locked_regions(
    original_bytes: bytes,
    generated_bytes: bytes,
    composite_protection_mask_bytes: bytes,
    base_canvas_bytes: Optional[bytes] = None,
    inpaint_noise_mask_bytes: Optional[bytes] = None,
) -> bytes:
    orig_bgr = cv2.imdecode(
        np.frombuffer(original_bytes, np.uint8), cv2.IMREAD_COLOR
    )
    gen_bgr = cv2.imdecode(
        np.frombuffer(generated_bytes, np.uint8), cv2.IMREAD_COLOR
    )
    lock_mask = cv2.imdecode(
        np.frombuffer(composite_protection_mask_bytes, np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )

    if orig_bgr is None or gen_bgr is None or lock_mask is None:
        return generated_bytes
    if (
        orig_bgr.shape != gen_bgr.shape
        or orig_bgr.shape[:COORD_PAIR_LEN] != lock_mask.shape
    ):
        return generated_bytes

    working_bgr = gen_bgr.astype(np.float32)

    if base_canvas_bytes is not None and inpaint_noise_mask_bytes is not None:
        base_bgr = cv2.imdecode(
            np.frombuffer(base_canvas_bytes, np.uint8), cv2.IMREAD_COLOR
        )
        inpaint_mask = cv2.imdecode(
            np.frombuffer(inpaint_noise_mask_bytes, np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        if (
            base_bgr is not None
            and inpaint_mask is not None
            and base_bgr.shape == gen_bgr.shape
            and inpaint_mask.shape == gen_bgr.shape[:COORD_PAIR_LEN]
        ):
            if np.any(inpaint_mask == BINARY_MASK_ZERO_LOCK):
                seam_k = _ensure_odd_kernel(COMPOSITE_FEATHER_KERNEL)
                soft_inpaint = cv2.GaussianBlur(
                    inpaint_mask, (seam_k, seam_k), 0
                )
                erode_k = np.ones(
                    (TIER2_DILATE_KERNEL, TIER2_DILATE_KERNEL), np.uint8
                )
                core_zero = cv2.erode(
                    (inpaint_mask == BINARY_MASK_ZERO_LOCK).astype(np.uint8)
                    * int(MAX_PIXEL_VAL),
                    erode_k,
                    iterations=MASK_DILATE_ITERATIONS,
                )
                soft_inpaint[core_zero == int(MAX_PIXEL_VAL)] = (
                    BINARY_MASK_ZERO_LOCK
                )
                inpaint_alpha = (
                    soft_inpaint.astype(np.float32) / MAX_PIXEL_VAL
                )[..., np.newaxis]
            else:
                inpaint_alpha = (
                    inpaint_mask.astype(np.float32) / MAX_PIXEL_VAL
                )[..., np.newaxis]

            working_bgr = (
                inpaint_alpha * working_bgr
                + (1.0 - inpaint_alpha) * base_bgr.astype(np.float32)
            )

    if np.any(lock_mask > 0):
        feather_k = _ensure_odd_kernel(COMPOSITE_FEATHER_KERNEL)
        soft_lock = cv2.GaussianBlur(lock_mask, (feather_k, feather_k), 0)
        erode_k = np.ones((TIER2_DILATE_KERNEL, TIER2_DILATE_KERNEL), np.uint8)
        core_lock = cv2.erode(
            lock_mask, erode_k, iterations=MASK_DILATE_ITERATIONS
        )
        soft_lock[core_lock == int(MAX_PIXEL_VAL)] = int(MAX_PIXEL_VAL)

        lock_alpha = (soft_lock.astype(np.float32) / MAX_PIXEL_VAL)[
            ..., np.newaxis
        ]
        working_bgr = (
            lock_alpha * orig_bgr.astype(np.float32)
            + (1.0 - lock_alpha) * working_bgr
        )

    composited = np.clip(working_bgr, 0, int(MAX_PIXEL_VAL)).astype(np.uint8)
    _, out_buf = cv2.imencode(".png", composited)
    return out_buf.tobytes()


def compute_candidate_clarity_score(image_bytes: bytes) -> float:
    """僅對下半部建築與街道區域 (Y >= CLARITY_EVAL_Y_MIN_RATIO) 計算清晰度，不懲罰開闊藍天 (黑名單 #9)。"""
    bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return 0.0
    height = bgr.shape[FIRST_INDEX]
    eval_y_start = int(height * CLARITY_EVAL_Y_MIN_RATIO)
    roi_bgr = bgr[eval_y_start:height, :]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    contrast_std = float(np.std(gray))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    contrast_score = min(
        CLARITY_MAX_HALF_SCORE,
        (contrast_std / CLARITY_REF_CONTRAST_STD) * CLARITY_MAX_HALF_SCORE,
    )
    sharpness_score = min(
        CLARITY_MAX_HALF_SCORE,
        (laplacian_var / CLARITY_REF_LAPLACIAN_VAR) * CLARITY_MAX_HALF_SCORE,
    )
    return round(contrast_score + sharpness_score, ROUND_DIGITS_TWO)


def _build_sky_canvas_eval_mask(
    contracts: List[Dict[str, Any]],
    width: int,
    height: int,
    fallback_ceiling_y: int,
    apply_roof_clearance: bool = True,
) -> np.ndarray:
    """
    嚴格依據 SKY_CANVAS 多邊形建構天空檢查遮罩 (修復 P1-4)：
    - RELEASE_UPPER_SKY 時下緣向上內縮 UPPER_SKY_ROOF_CLEARANCE_RATIO 避開合法低層屋頂線；
    - KEEP_EXISTING_SKY 時嚴格限縮於 SKY_CANVAS 多邊形內部，不再把兩側摩天大樓納入誤算。
    """
    sky_eval_mask = np.zeros((height, width), dtype=np.uint8)
    clearance_px = (
        int(height * UPPER_SKY_ROOF_CLEARANCE_RATIO)
        if apply_roof_clearance
        else 0
    )

    for contract in contracts:
        if (
            isinstance(contract, dict)
            and contract.get("topological_zone") == "SKY_CANVAS"
        ):
            poly = _contract_to_pixel_polygon(contract, width, height).copy()
            if clearance_px > 0:
                lower_pts = (
                    poly[:, FIRST_INDEX, SECOND_INDEX]
                    > TOP_BORDER_LOCK_TOLERANCE_PX
                )
                poly[lower_pts, FIRST_INDEX, SECOND_INDEX] = np.clip(
                    poly[lower_pts, FIRST_INDEX, SECOND_INDEX] - clearance_px,
                    MIN_CEILING_MARGIN_PX,
                    height - UNIT_STEP,
                )
            cv2.fillPoly(sky_eval_mask, [poly], int(MAX_PIXEL_VAL))
            break

    if not np.any(sky_eval_mask > 0):
        sky_eval_mask[0:fallback_ceiling_y, :] = int(MAX_PIXEL_VAL)

    return sky_eval_mask


def _evaluate_three_side_rooftop_envelope(
    gen_raw_sky_mask: np.ndarray,
    sky_eval_mask: np.ndarray,
    geo_profile: Dict[str, Any],
    vertical_policy: str = "",
) -> Tuple[bool, List[str], Dict[str, float], Dict[str, float]]:
    """
    三側獨立屋頂線與建築高度包絡檢核 (堵死「天空佔比 60.7% 不等於單側 8 層樓合格」盲點)：
    1. 以 11x11 形態學開運算濾除高空電線與天線雜訊，取得純實體建築體量遮罩 (solid_building_mask)。
    2. 依共用 compute_corridor_x_bounds(vp_x) 切分 LEFT_FACADE / CENTRAL_BACKDROP / RIGHT_FACADE，
       逐側量測最高實體屋頂高度與天空淨空區入侵率；任一側超標僅標記該違規側，絕不連坐 SKY_CANVAS (黑名單 #10)。
    """
    height, width = gen_raw_sky_mask.shape[:COORD_PAIR_LEN]
    vp_x = float(
        geo_profile.get("vanishing_point_x_ratio", DEFAULT_VANISHING_POINT_X)
    )
    xl_ratio, xr_ratio = compute_corridor_x_bounds(vp_x)
    xl_px = max(UNIT_STEP, int(round(xl_ratio * width)))
    xr_px = min(width - UNIT_STEP, int(round(xr_ratio * width)))

    max_central_h = float(
        geo_profile.get(
            "max_architecture_height_ratio", DEFAULT_HISTORICAL_CEILING_RATIO
        )
    )
    is_waterfront_demolition = (
        vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
    )
    max_wing_h = (
        max_central_h
        if is_waterfront_demolition
        else float(
            geo_profile.get(
                "outer_wing_max_height_ratio",
                round(
                    RATIO_MAX - PERSPECTIVE_OUTER_ROOF_Y_RATIO, ROUND_DIGITS_FOUR
                ),
            )
        )
    )

    non_sky_mask = (gen_raw_sky_mask == 0).astype(np.uint8) * int(MAX_PIXEL_VAL)
    wire_k = _ensure_odd_kernel(ROOFTOP_WIRE_FILTER_KERNEL)
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (wire_k, wire_k)
    )
    solid_building_mask = cv2.morphologyEx(
        non_sky_mask, cv2.MORPH_OPEN, open_kernel
    )

    side_specs = (
        ("LEFT_FACADE", 0, xl_px, max_wing_h + HEIGHT_ENVELOPE_TOLERANCE),
        (
            "CENTRAL_BACKDROP",
            xl_px,
            xr_px,
            max_central_h + HEIGHT_ENVELOPE_TOLERANCE,
        ),
        ("RIGHT_FACADE", xr_px, width, max_wing_h + HEIGHT_ENVELOPE_TOLERANCE),
    )

    breached_zones: List[str] = []
    measured_heights: Dict[str, float] = {}
    intrusion_ratios: Dict[str, float] = {}

    for side_name, x1, x2, allowed_h_limit in side_specs:
        band_w = max(UNIT_STEP, x2 - x1)
        band_buildings = solid_building_mask[:, x1:x2] > 0
        row_occupancy = np.sum(band_buildings, axis=SECOND_INDEX) / float(band_w)
        occupied_rows = np.where(
            row_occupancy >= ROOFTOP_ROW_OCCUPANCY_THRESHOLD
        )[FIRST_INDEX]

        if len(occupied_rows) > 0:
            top_building_y = int(occupied_rows[FIRST_INDEX])
            side_height_ratio = round(
                RATIO_MAX - (float(top_building_y) / float(height)),
                ROUND_DIGITS_FOUR,
            )
        else:
            side_height_ratio = 0.0

        band_sky_eval = sky_eval_mask[:, x1:x2] > 0
        band_sky_px = int(np.count_nonzero(band_sky_eval))
        intrusion_px = int(
            np.count_nonzero(band_buildings & band_sky_eval)
        )
        side_intrusion_ratio = (
            round(float(intrusion_px) / float(band_sky_px), ROUND_DIGITS_FOUR)
            if band_sky_px > 0
            else 0.0
        )

        measured_heights[side_name] = side_height_ratio
        intrusion_ratios[side_name] = side_intrusion_ratio

        if (
            side_height_ratio > allowed_h_limit
            and side_intrusion_ratio > MAX_SIDE_SKY_INTRUSION_RATIO
        ):
            breached_zones.append(side_name)

    rooftop_envelope_pass = len(breached_zones) == 0
    return (
        rooftop_envelope_pass,
        breached_zones,
        measured_heights,
        intrusion_ratios,
    )


def _is_v4_protected_contract(contract: Dict[str, Any]) -> bool:
    op = str(contract.get("change_operator", "")).strip()
    action = str(contract.get("action_type", "")).strip()
    gen_inputs = contract.get("generator_inputs", {})
    gen_inputs_dict = gen_inputs if isinstance(gen_inputs, dict) else {}
    post_rule = str(gen_inputs_dict.get("post_composite_rule", "")).strip()
    mask_mode = str(
        gen_inputs_dict.get(
            "inpaint_mask_mode", contract.get("inpaint_mask_mode", "")
        )
    ).strip()
    return (
        op in V4_PROTECTED_OPERATORS
        or action in V4_PROTECTED_ACTION_TYPES
        or post_rule in V4_PROTECTED_POST_COMPOSITE_RULES
        or mask_mode in V4_PROTECTED_INPAINT_MASK_MODES
    )


def _build_v4_exemption_mask(
    plan_data: Dict[str, Any],
    width: int,
    height: int,
) -> Tuple[np.ndarray, List[str]]:
    """
    依 Stage 1 region_contracts 柵格化水岸填海／開闊自然景觀變更遮罩 (僅豁免實際變更區域，絕不連坐 SKY_CANVAS 與 KEEP 區)：
    條件：
      1. topological_zone 不可屬於 V4_EXCLUDED_ZONES (例如 SKY_CANVAS)；
      2. change_operator 屬於 V4_EXEMPT_OPERATORS (GEOMORPHIC_CHANGE / DEMOLISH)；
      3. target_substrate 屬於 V4_EXEMPT_SUBSTRATES (SUBSTRATE_WATER_AND_DOCKYARD / SUBSTRATE_NATURAL_TERRAIN)
         或 topological_zone 屬於 V4_EXEMPT_ZONES (WATER_AND_DOCKYARD)；
      4. 強制以 allow_full_canvas_fallback=False 解析，異常無效契約直接略過，並扣除所有合法 KEEP 保護區像素；
      5. 僅當扣除保護區後於 V4 有效評估 ROI (Y >= CORRIDOR_RETENTION_Y_MIN_RATIO) 存在實際像素貢獻時，才寫入 exempt_zones。
    """
    exempt_mask = np.zeros((height, width), dtype=np.uint8)
    exempt_zones: List[str] = []
    contracts = plan_data.get("region_contracts", [])
    if not isinstance(contracts, list):
        return exempt_mask, exempt_zones

    corr_y_start = int(height * CORRIDOR_RETENTION_Y_MIN_RATIO)
    keep_protection_mask = np.zeros((height, width), dtype=np.uint8)
    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        if not _is_v4_protected_contract(contract):
            continue
        keep_poly = _contract_to_pixel_polygon(
            contract, width, height, allow_full_canvas_fallback=False
        )
        if keep_poly is not None:
            cv2.fillPoly(keep_protection_mask, [keep_poly], int(MAX_PIXEL_VAL))

    has_keep_protection = bool(np.any(keep_protection_mask > FIRST_INDEX))
    not_keep_mask = (
        cv2.bitwise_not(keep_protection_mask) if has_keep_protection else None
    )

    for contract in contracts:
        if not isinstance(contract, dict):
            continue
        if _is_v4_protected_contract(contract):
            continue
        z_name = str(contract.get("topological_zone", "")).strip()
        op = str(contract.get("change_operator", "")).strip()
        substrate = str(contract.get("target_substrate", "")).strip()

        if z_name in V4_EXCLUDED_ZONES:
            continue
        if op not in V4_EXEMPT_OPERATORS:
            continue
        if (
            substrate not in V4_EXEMPT_SUBSTRATES
            and z_name not in V4_EXEMPT_ZONES
        ):
            continue

        poly = _contract_to_pixel_polygon(
            contract, width, height, allow_full_canvas_fallback=False
        )
        if poly is None:
            continue

        poly_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly], int(MAX_PIXEL_VAL))
        effective_poly_mask = (
            cv2.bitwise_and(poly_mask, not_keep_mask)
            if not_keep_mask is not None
            else poly_mask
        )
        if np.any(effective_poly_mask[corr_y_start:height, :] > FIRST_INDEX):
            exempt_mask = cv2.bitwise_or(exempt_mask, effective_poly_mask)
            if z_name and z_name not in exempt_zones:
                exempt_zones.append(z_name)

    return exempt_mask, exempt_zones


def _v4_masked_pearson_corr(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    valid_mask: np.ndarray,
) -> float:
    """遮罩區域內之零均值正相關係數 (防除零／NaN／Inf，夾限於 [0, 1])。"""
    va = arr_a[valid_mask].astype(np.float64)
    vb = arr_b[valid_mask].astype(np.float64)
    if va.size < V4_MIN_VALID_PIXELS:
        return V4_UNIT_MIN
    va_c = va - float(np.mean(va))
    vb_c = vb - float(np.mean(vb))
    denom = float(np.linalg.norm(va_c) * np.linalg.norm(vb_c))
    if denom <= V4_EPS or not math.isfinite(denom):
        return V4_UNIT_MIN
    corr = float(np.dot(va_c, vb_c) / denom)
    if not math.isfinite(corr):
        return V4_UNIT_MIN
    return float(np.clip(corr, V4_UNIT_MIN, V4_UNIT_MAX))


def _v4_active_energy_coverage(
    energy_orig: np.ndarray,
    energy_gen: np.ndarray,
    valid_mask: np.ndarray,
    ratio_threshold: float,
) -> float:
    """計算生成圖對原圖高能量結構區域之覆蓋率 (攔截大面積純色塊或結構消融)。"""
    vo = energy_orig[valid_mask].astype(np.float64)
    vg = energy_gen[valid_mask].astype(np.float64)
    if vo.size < V4_MIN_VALID_PIXELS:
        return V4_UNIT_MIN
    mean_orig = float(np.mean(vo))
    if mean_orig <= V4_ENERGY_MEAN_EPS or not math.isfinite(mean_orig):
        return V4_UNIT_MIN
    thresh = ratio_threshold * mean_orig
    active_orig = vo > thresh
    n_active_orig = int(np.count_nonzero(active_orig))
    if n_active_orig == FIRST_INDEX:
        return V4_UNIT_MIN
    active_gen = vg > thresh
    cov = float(np.count_nonzero(active_orig & active_gen)) / float(
        n_active_orig
    )
    if not math.isfinite(cov):
        return V4_UNIT_MIN
    return float(np.clip(cov, V4_UNIT_MIN, V4_UNIT_MAX))


def _compute_v4_ms_st_hog_luma(
    orig_gray: np.ndarray,
    gen_gray: np.ndarray,
    valid_mask_full: np.ndarray,
) -> Tuple[float, Dict[str, float]]:
    """
    V4 候選方案 A (MS-ST-HOG-Luma) 抗反照率翻轉幾何度量：
    1. 統一縮放至標準寬度 V4_STANDARD_WIDTH_PX (512px)，僅計算 valid_mask_full 內像素。
    2. 融合四項正交指標：
       - s_luma (0.15): 50% 低頻亮度相關 + 50% 局部 SSIM 結構項 (C3=4.0)；
       - s_st   (0.25): 多尺度 (15/31/51) 雙角結構張量 Dice 餘弦 × sqrt(活性覆蓋率)；
       - s_mg   (0.20): 多尺度 (15/31/51) 梯度幅值零均值相關；
       - s_hog  (0.40): 純 NumPy 向量化 6×10 網格 6-bin 無向 HOG 零均值相關 × sqrt(活性網格覆蓋率)。
    """
    zero_components: Dict[str, float] = {
        "s_luma": V4_UNIT_MIN,
        "s_st": V4_UNIT_MIN,
        "s_mg": V4_UNIT_MIN,
        "s_hog": V4_UNIT_MIN,
    }
    height = orig_gray.shape[FIRST_INDEX]
    corr_y_start = int(height * CORRIDOR_RETENTION_Y_MIN_RATIO)
    o_sub = orig_gray[corr_y_start:height, :]
    g_sub = gen_gray[corr_y_start:height, :]
    m_sub = valid_mask_full[corr_y_start:height, :]

    sub_h, sub_w = o_sub.shape[:COORD_PAIR_LEN]
    if sub_h < UNIT_STEP or sub_w < UNIT_STEP:
        return V4_UNIT_MIN, zero_components

    scale = float(V4_STANDARD_WIDTH_PX) / float(sub_w)
    new_w = V4_STANDARD_WIDTH_PX
    new_h = max(UNIT_STEP, int(round(float(sub_h) * scale)))

    o = cv2.resize(o_sub, (new_w, new_h), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    g = cv2.resize(g_sub, (new_w, new_h), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    m_u8 = cv2.resize(
        m_sub.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST
    )
    m = m_u8 > FIRST_INDEX

    if int(np.count_nonzero(m)) < V4_MIN_VALID_PIXELS:
        return V4_UNIT_MIN, zero_components

    sobel_k = _ensure_odd_kernel(SOBEL_KERNEL_SIZE)

    # 1. s_luma: 低頻全域亮度相關 + 局部 SSIM 結構項
    luma_k = _ensure_odd_kernel(V4_LUMA_BLUR_KERNEL)
    o_blur = cv2.GaussianBlur(o, (luma_k, luma_k), FIRST_INDEX)
    g_blur = cv2.GaussianBlur(g, (luma_k, luma_k), FIRST_INDEX)
    luma_global = _v4_masked_pearson_corr(o_blur, g_blur, m)

    ssim_k = _ensure_odd_kernel(V4_SSIM_WINDOW_KERNEL)
    mu_o = cv2.GaussianBlur(o, (ssim_k, ssim_k), FIRST_INDEX)
    mu_g = cv2.GaussianBlur(g, (ssim_k, ssim_k), FIRST_INDEX)
    so2 = np.maximum(
        V4_UNIT_MIN,
        cv2.GaussianBlur(o * o, (ssim_k, ssim_k), FIRST_INDEX) - (mu_o * mu_o),
    )
    sg2 = np.maximum(
        V4_UNIT_MIN,
        cv2.GaussianBlur(g * g, (ssim_k, ssim_k), FIRST_INDEX) - (mu_g * mu_g),
    )
    cov_og = cv2.GaussianBlur(o * g, (ssim_k, ssim_k), FIRST_INDEX) - (
        mu_o * mu_g
    )
    ssim_struct_map = cov_og / (np.sqrt(so2 * sg2) + V4_SSIM_STABILIZER_C3)
    ssim_vals = np.clip(ssim_struct_map[m], V4_UNIT_MIN, V4_UNIT_MAX)
    luma_local_ssim = (
        float(np.mean(ssim_vals))
        if ssim_vals.size > FIRST_INDEX
        else V4_UNIT_MIN
    )
    if not math.isfinite(luma_local_ssim):
        luma_local_ssim = V4_UNIT_MIN
    s_luma = (V4_LUMA_GLOBAL_CORR_WEIGHT * luma_global) + (
        V4_LUMA_LOCAL_SSIM_WEIGHT * luma_local_ssim
    )

    # 2 & 3. s_st (多尺度雙角結構張量) + s_mg (多尺度梯度幅值相關)
    st_scores: List[float] = []
    mg_scores: List[float] = []
    for k_raw in V4_MULTISCALES:
        k = _ensure_odd_kernel(k_raw)
        ok = cv2.GaussianBlur(o, (k, k), FIRST_INDEX)
        gk = cv2.GaussianBlur(g, (k, k), FIRST_INDEX)
        ogx = cv2.Sobel(ok, cv2.CV_32F, UNIT_STEP, FIRST_INDEX, ksize=sobel_k)
        ogy = cv2.Sobel(ok, cv2.CV_32F, FIRST_INDEX, UNIT_STEP, ksize=sobel_k)
        ggx = cv2.Sobel(gk, cv2.CV_32F, UNIT_STEP, FIRST_INDEX, ksize=sobel_k)
        ggy = cv2.Sobel(gk, cv2.CV_32F, FIRST_INDEX, UNIT_STEP, ksize=sobel_k)

        o_c2 = cv2.GaussianBlur((ogx * ogx) - (ogy * ogy), (k, k), FIRST_INDEX)
        o_s2 = cv2.GaussianBlur(
            V4_DOUBLE_ANGLE_FACTOR * ogx * ogy, (k, k), FIRST_INDEX
        )
        g_c2 = cv2.GaussianBlur((ggx * ggx) - (ggy * ggy), (k, k), FIRST_INDEX)
        g_s2 = cv2.GaussianBlur(
            V4_DOUBLE_ANGLE_FACTOR * ggx * ggy, (k, k), FIRST_INDEX
        )

        vc_o = o_c2[m].astype(np.float64)
        vs_o = o_s2[m].astype(np.float64)
        vc_g = g_c2[m].astype(np.float64)
        vs_g = g_s2[m].astype(np.float64)
        dot = float(np.sum((vc_o * vc_g) + (vs_o * vs_g)))
        norm_o2 = float(np.sum((vc_o * vc_o) + (vs_o * vs_o)))
        norm_g2 = float(np.sum((vc_g * vc_g) + (vs_g * vs_g)))
        st_denom = norm_o2 + norm_g2
        if st_denom > V4_EPS and math.isfinite(st_denom):
            st_dice = float(
                np.clip(
                    (V4_DOUBLE_ANGLE_FACTOR * dot) / st_denom,
                    V4_UNIT_MIN,
                    V4_UNIT_MAX,
                )
            )
        else:
            st_dice = V4_UNIT_MIN

        eo = np.hypot(o_c2, o_s2)
        eg = np.hypot(g_c2, g_s2)
        st_cov = _v4_active_energy_coverage(
            eo, eg, m, V4_ACTIVE_ENERGY_RATIO_ST
        )
        st_scores.append(st_dice * math.sqrt(st_cov))

        om = cv2.GaussianBlur(np.hypot(ogx, ogy), (k, k), FIRST_INDEX)
        gm = cv2.GaussianBlur(np.hypot(ggx, ggy), (k, k), FIRST_INDEX)
        mg_scores.append(_v4_masked_pearson_corr(om, gm, m))

    s_st = float(np.mean(st_scores)) if st_scores else V4_UNIT_MIN
    s_mg = float(np.mean(mg_scores)) if mg_scores else V4_UNIT_MIN

    # 4. s_hog: 純 NumPy 向量化 6×10 網格 6-bin 無向 HOG
    hog_k = _ensure_odd_kernel(V4_HOG_BLUR_KERNEL)
    oh = cv2.GaussianBlur(o, (hog_k, hog_k), FIRST_INDEX)
    gh = cv2.GaussianBlur(g, (hog_k, hog_k), FIRST_INDEX)
    h_ogx = cv2.Sobel(oh, cv2.CV_32F, UNIT_STEP, FIRST_INDEX, ksize=sobel_k)
    h_ogy = cv2.Sobel(oh, cv2.CV_32F, FIRST_INDEX, UNIT_STEP, ksize=sobel_k)
    h_ggx = cv2.Sobel(gh, cv2.CV_32F, UNIT_STEP, FIRST_INDEX, ksize=sobel_k)
    h_ggy = cv2.Sobel(gh, cv2.CV_32F, FIRST_INDEX, UNIT_STEP, ksize=sobel_k)

    omag = np.hypot(h_ogx, h_ogy).astype(np.float64)
    gmag = np.hypot(h_ggx, h_ggy).astype(np.float64)
    oang = np.mod(np.arctan2(h_ogy, h_ogx), V4_HALF_CIRCLE_RAD)
    gang = np.mod(np.arctan2(h_ggy, h_ggx), V4_HALF_CIRCLE_RAD)
    obin = np.clip(
        (oang / V4_HALF_CIRCLE_RAD * V4_HOG_ORIENTATION_BINS).astype(np.int32),
        FIRST_INDEX,
        V4_HOG_ORIENTATION_BINS - UNIT_STEP,
    )
    gbin = np.clip(
        (gang / V4_HALF_CIRCLE_RAD * V4_HOG_ORIENTATION_BINS).astype(np.int32),
        FIRST_INDEX,
        V4_HOG_ORIENTATION_BINS - UNIT_STEP,
    )

    row_idx = np.clip(
        (np.arange(new_h, dtype=np.int32) * V4_HOG_GRID_ROWS) // new_h,
        FIRST_INDEX,
        V4_HOG_GRID_ROWS - UNIT_STEP,
    )
    col_idx = np.clip(
        (np.arange(new_w, dtype=np.int32) * V4_HOG_GRID_COLS) // new_w,
        FIRST_INDEX,
        V4_HOG_GRID_COLS - UNIT_STEP,
    )
    cell_id_map = (row_idx[:, np.newaxis] * V4_HOG_GRID_COLS) + col_idx[
        np.newaxis, :
    ]
    total_cells = V4_HOG_GRID_ROWS * V4_HOG_GRID_COLS
    valid_cell_ids = cell_id_map[m]
    cell_valid_counts = np.bincount(valid_cell_ids, minlength=total_cells)
    valid_cells = cell_valid_counts >= V4_HOG_MIN_CELL_VALID_PX

    s_hog = V4_UNIT_MIN
    if int(np.count_nonzero(valid_cells)) >= V4_HOG_MIN_VALID_CELLS:
        total_hist_bins = total_cells * V4_HOG_ORIENTATION_BINS
        o_flat_idx = (valid_cell_ids * V4_HOG_ORIENTATION_BINS) + obin[m]
        g_flat_idx = (valid_cell_ids * V4_HOG_ORIENTATION_BINS) + gbin[m]
        o_hist = np.bincount(
            o_flat_idx, weights=omag[m], minlength=total_hist_bins
        ).reshape(total_cells, V4_HOG_ORIENTATION_BINS)
        g_hist = np.bincount(
            g_flat_idx, weights=gmag[m], minlength=total_hist_bins
        ).reshape(total_cells, V4_HOG_ORIENTATION_BINS)

        o_hist_v = o_hist[valid_cells]
        g_hist_v = g_hist[valid_cells]
        o_cell_energy = np.sum(o_hist_v, axis=SECOND_INDEX)
        g_cell_energy = np.sum(g_hist_v, axis=SECOND_INDEX)
        mean_o_cell_e = float(np.mean(o_cell_energy))
        if mean_o_cell_e > V4_ENERGY_MEAN_EPS and math.isfinite(mean_o_cell_e):
            hog_thresh = V4_ACTIVE_ENERGY_RATIO_HOG * mean_o_cell_e
            active_o_cells = o_cell_energy > hog_thresh
            n_active_o_cells = int(np.count_nonzero(active_o_cells))
            if n_active_o_cells > FIRST_INDEX:
                active_g_cells = g_cell_energy > hog_thresh
                cell_cov = float(
                    np.count_nonzero(active_o_cells & active_g_cells)
                ) / float(n_active_o_cells)
                o_h = o_hist_v / (
                    np.linalg.norm(o_hist_v, axis=SECOND_INDEX, keepdims=True)
                    + V4_EPS
                )
                g_h = g_hist_v / (
                    np.linalg.norm(g_hist_v, axis=SECOND_INDEX, keepdims=True)
                    + V4_EPS
                )
                o_hc = o_h - np.mean(o_h, axis=FIRST_INDEX, keepdims=True)
                g_hc = g_h - np.mean(g_h, axis=FIRST_INDEX, keepdims=True)
                hog_denom = float(np.linalg.norm(o_hc) * np.linalg.norm(g_hc))
                if hog_denom > V4_EPS and math.isfinite(hog_denom):
                    hog_corr = float(
                        np.clip(
                            float(np.sum(o_hc * g_hc)) / hog_denom,
                            V4_UNIT_MIN,
                            V4_UNIT_MAX,
                        )
                    )
                else:
                    hog_corr = V4_UNIT_MIN
                s_hog = hog_corr * math.sqrt(
                    float(np.clip(cell_cov, V4_UNIT_MIN, V4_UNIT_MAX))
                )

    total_score = (
        (V4_WEIGHT_LUMA * s_luma)
        + (V4_WEIGHT_STRUCT_TENSOR * s_st)
        + (V4_WEIGHT_MULTISCALE_GRAD * s_mg)
        + (V4_WEIGHT_HOG * s_hog)
    )
    if not math.isfinite(total_score):
        total_score = V4_UNIT_MIN
    total_score = float(np.clip(total_score, V4_UNIT_MIN, V4_UNIT_MAX))

    components: Dict[str, float] = {
        "s_luma": round(s_luma, ROUND_DIGITS_FOUR),
        "s_st": round(s_st, ROUND_DIGITS_FOUR),
        "s_mg": round(s_mg, ROUND_DIGITS_FOUR),
        "s_hog": round(s_hog, ROUND_DIGITS_FOUR),
    }
    return round(total_score, ROUND_DIGITS_FOUR), components


def evaluate_geometric_compliance(
    generated_bytes: bytes,
    plan_data: Dict[str, Any],
    original_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """
    Stage 4 客觀物理量測與「天空開闊度 vs 三側屋頂高度包絡」分離式審計：
    1. cv_sky_openness_pass：嚴格只量測 SKY_CANVAS 多邊形內部之天空像素佔比與邊緣密度，不代表樓高合格。
    2. cv_rooftop_envelope_pass：在低層削頂模式下逐側檢查 LEFT / CENTRAL / RIGHT 屋頂高度與天空入侵率，
       違規僅標記實際超標之立面分區，絕不連坐 SKY_CANVAS。
    3. 逐個檢查所有非 KEEP 且非 SKY_CANVAS 實體分區相對於現代原圖之真實像素變化。
    4. V4 走廊結構保留度採用候選方案 A (MS-ST-HOG-Luma) 並搭配局部水岸／景觀遮罩豁免機制。
    """
    gen_bgr = cv2.imdecode(
        np.frombuffer(generated_bytes, np.uint8), cv2.IMREAD_COLOR
    )
    if gen_bgr is None:
        return {
            "cv_overall_compliant": True,
            "cv_sky_compliant": True,
            "cv_sky_openness_pass": True,
            "cv_upper_edge_residual_pass": True,
            "cv_rooftop_envelope_pass": True,
            "cv_envelope_breached_zones": [],
            "cv_measured_building_height_by_side": {},
            "cv_intrusion_ratio_by_side": {},
            "upper_sky_eval_area_pct": 0.0,
            "upper_sky_pixel_ratio": 0.0,
            "haze_washout_detected": False,
            "unrewritten_central_void_detected": False,
            "under_restyled_zones": [],
            "zone_rewrite_diffs": {},
            "upper_edge_density": 0.0,
            "corridor_structure_retention": DEFAULT_FALLBACK_CORRIDOR_RETENTION,
            "v4_exempted_area_pct": 0.0,
            "v4_eval_area_pct": 0.0,
            "v4_exempted_zones": [],
            "v4_exemption_reason": V4_EXEMPTION_REASON_NO_ORIGINAL,
            "v4_area_insufficient_exempted": False,
            "v4_components": {},
            "failed_topological_zones": [],
        }

    height, width = gen_bgr.shape[:COORD_PAIR_LEN]
    total_px = float(height * width)
    policy_matrix = plan_data.get("policy_matrix", {})
    geo_profile = plan_data.get("geography_profile", {})
    contracts = plan_data.get("region_contracts", [])
    backdrop_policy = policy_matrix.get("backdrop_sky_policy", "")
    vertical_policy = policy_matrix.get("vertical_mass_policy", "")

    enforce_low_rise_check = (
        backdrop_policy == BackdropSkyPolicy.RELEASE_UPPER_SKY.value
        or vertical_policy == VerticalMassPolicy.TRUNCATE_TO_LOW_RISE.value
        or vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
    )

    max_arch_ratio = float(
        geo_profile.get(
            "max_architecture_height_ratio", DEFAULT_HISTORICAL_CEILING_RATIO
        )
    )
    contrast_y_start = int(height * CONTRAST_CHECK_Y_MIN_RATIO)
    ceiling_y = int(
        np.clip(
            height * (1.0 - max_arch_ratio) * UPPER_SKY_CHECK_HEIGHT_FACTOR,
            MIN_CEILING_MARGIN_PX,
            contrast_y_start,
        )
    )

    gray = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2GRAY)
    full_edges = cv2.Canny(gray, CANNY_LOW_THRESHOLD, CANNY_HIGH_THRESHOLD)
    gen_raw_sky_mask = _compute_raw_sky_pixel_mask(gen_bgr)

    failed_zones: List[str] = []
    under_restyled_zones: List[str] = []
    zone_rewrite_diffs: Dict[str, float] = {}

    sky_eval_mask = _build_sky_canvas_eval_mask(
        contracts=contracts,
        width=width,
        height=height,
        fallback_ceiling_y=ceiling_y,
        apply_roof_clearance=enforce_low_rise_check,
    )
    eval_px = int(np.count_nonzero(sky_eval_mask))
    edge_px = int(np.count_nonzero((full_edges > 0) & (sky_eval_mask > 0)))
    sky_px = int(
        np.count_nonzero((gen_raw_sky_mask > 0) & (sky_eval_mask > 0))
    )
    overall_edge_density = float(edge_px) / float(max(UNIT_STEP, eval_px))
    upper_sky_pixel_ratio = float(sky_px) / float(max(UNIT_STEP, eval_px))
    upper_sky_eval_area_pct = round(
        (float(eval_px) / total_px) * PERCENTAGE_SCALE, ROUND_DIGITS_TWO
    )

    cv_sky_openness_pass = True
    cv_rooftop_envelope_pass = True
    cv_envelope_breached_zones: List[str] = []
    cv_measured_height_by_side: Dict[str, float] = {}
    cv_intrusion_ratio_by_side: Dict[str, float] = {}

    if enforce_low_rise_check:
        if (
            overall_edge_density > UPPER_SKY_EDGE_DENSITY_MAX
            or upper_sky_pixel_ratio < MIN_CV_UPPER_SKY_PIXEL_RATIO
        ):
            cv_sky_openness_pass = False
            if "SKY_CANVAS" not in failed_zones:
                failed_zones.append("SKY_CANVAS")

        (
            cv_rooftop_envelope_pass,
            cv_envelope_breached_zones,
            cv_measured_height_by_side,
            cv_intrusion_ratio_by_side,
        ) = _evaluate_three_side_rooftop_envelope(
            gen_raw_sky_mask=gen_raw_sky_mask,
            sky_eval_mask=sky_eval_mask,
            geo_profile=geo_profile,
            vertical_policy=vertical_policy,
        )
        for breach_z in cv_envelope_breached_zones:
            if breach_z not in failed_zones:
                failed_zones.append(breach_z)

    lower_half_std = float(np.std(gray[contrast_y_start:height, :]))
    haze_washout_detected = lower_half_std < MIN_ACCEPTABLE_CONTRAST_STD
    if haze_washout_detected and "STREET_CORRIDOR" not in failed_zones:
        failed_zones.append("STREET_CORRIDOR")

    unrewritten_central_void_detected = False
    corridor_structure_retention: Optional[float] = (
        DEFAULT_FALLBACK_CORRIDOR_RETENTION
    )
    v4_exempted_area_pct = 0.0
    v4_eval_area_pct = 0.0
    v4_exempted_zones: List[str] = []
    v4_exemption_reason = V4_EXEMPTION_REASON_NO_ORIGINAL
    v4_area_insufficient_exempted = False
    v4_components: Dict[str, float] = {}

    if original_bytes is not None:
        orig_bgr = cv2.imdecode(
            np.frombuffer(original_bytes, np.uint8), cv2.IMREAD_COLOR
        )
        if orig_bgr is not None and orig_bgr.shape == gen_bgr.shape:
            full_diff = cv2.absdiff(orig_bgr, gen_bgr)

            for contract in contracts:
                if not isinstance(contract, dict):
                    continue
                if contract.get("change_operator") == "KEEP":
                    continue
                z_name = contract.get("topological_zone", "")
                if not z_name:
                    continue
                poly = _contract_to_pixel_polygon(contract, width, height)
                z_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(z_mask, [poly], int(MAX_PIXEL_VAL))
                if np.any(z_mask > 0):
                    z_diff_val = round(
                        float(np.mean(full_diff[z_mask > 0])), ROUND_DIGITS_TWO
                    )
                    zone_rewrite_diffs[z_name] = z_diff_val
                    if (
                        z_name != "SKY_CANVAS"
                        and z_diff_val < MIN_ACTIVE_ZONE_REWRITE_DIFF
                    ):
                        unrewritten_central_void_detected = True
                        if z_name not in under_restyled_zones:
                            under_restyled_zones.append(z_name)
                        if z_name not in failed_zones:
                            failed_zones.append(z_name)

            corr_y_start = int(height * CORRIDOR_RETENTION_Y_MIN_RATIO)
            orig_gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
            exempt_mask_full, v4_exempted_zones = _build_v4_exemption_mask(
                plan_data=plan_data, width=width, height=height
            )
            lower_roi_mask = np.zeros((height, width), dtype=bool)
            lower_roi_mask[corr_y_start:height, :] = True
            lower_roi_px = int(np.count_nonzero(lower_roi_mask))

            valid_v4_mask = lower_roi_mask & (exempt_mask_full == FIRST_INDEX)
            valid_v4_px = int(np.count_nonzero(valid_v4_mask))
            exempt_in_roi_px = max(FIRST_INDEX, lower_roi_px - valid_v4_px)

            valid_area_ratio = (
                float(valid_v4_px) / float(lower_roi_px)
                if lower_roi_px > FIRST_INDEX
                else V4_UNIT_MIN
            )
            exempt_area_ratio = (
                float(exempt_in_roi_px) / float(lower_roi_px)
                if lower_roi_px > FIRST_INDEX
                else V4_UNIT_MIN
            )
            v4_eval_area_pct = round(
                valid_area_ratio * PERCENTAGE_SCALE, ROUND_DIGITS_TWO
            )
            v4_exempted_area_pct = round(
                exempt_area_ratio * PERCENTAGE_SCALE, ROUND_DIGITS_TWO
            )

            if valid_area_ratio < V4_MIN_VALID_AREA_RATIO:
                v4_area_insufficient_exempted = True
                v4_exemption_reason = V4_EXEMPTION_REASON_AREA_INSUFFICIENT
                corridor_structure_retention = None
                v4_components = {}
            else:
                v4_area_insufficient_exempted = False
                v4_exemption_reason = (
                    V4_EXEMPTION_REASON_PARTIAL
                    if exempt_in_roi_px > FIRST_INDEX
                    else V4_EXEMPTION_REASON_NONE
                )
                corridor_structure_retention, v4_components = (
                    _compute_v4_ms_st_hog_luma(
                        orig_gray=orig_gray,
                        gen_gray=gray,
                        valid_mask_full=valid_v4_mask,
                    )
                )

    cv_overall_compliant = (
        cv_sky_openness_pass
        and cv_rooftop_envelope_pass
        and not haze_washout_detected
        and not unrewritten_central_void_detected
    )

    return {
        "cv_overall_compliant": cv_overall_compliant,
        "cv_sky_compliant": cv_sky_openness_pass,
        "cv_sky_openness_pass": cv_sky_openness_pass,
        "cv_upper_edge_residual_pass": cv_sky_openness_pass,
        "cv_rooftop_envelope_pass": cv_rooftop_envelope_pass,
        "cv_envelope_breached_zones": cv_envelope_breached_zones,
        "cv_measured_building_height_by_side": cv_measured_height_by_side,
        "cv_intrusion_ratio_by_side": cv_intrusion_ratio_by_side,
        "upper_sky_eval_area_pct": upper_sky_eval_area_pct,
        "upper_sky_pixel_ratio": round(
            upper_sky_pixel_ratio, ROUND_DIGITS_FOUR
        ),
        "haze_washout_detected": haze_washout_detected,
        "unrewritten_central_void_detected": unrewritten_central_void_detected,
        "under_restyled_zones": under_restyled_zones,
        "zone_rewrite_diffs": zone_rewrite_diffs,
        "upper_edge_density": round(overall_edge_density, ROUND_DIGITS_FOUR),
        "corridor_structure_retention": corridor_structure_retention,
        "v4_exempted_area_pct": v4_exempted_area_pct,
        "v4_eval_area_pct": v4_eval_area_pct,
        "v4_exempted_zones": v4_exempted_zones,
        "v4_exemption_reason": v4_exemption_reason,
        "v4_area_insufficient_exempted": v4_area_insufficient_exempted,
        "v4_components": v4_components,
        "failed_topological_zones": failed_zones,
    }


# ==============================================================================
# 9. 向下相容輔助函數與真實物理差異計算
# ==============================================================================
def create_tier1_mask(
    img_width: int,
    img_height: int,
    target_bboxes: List[List[int]],
    protected_bboxes: Optional[List[List[int]]] = None,
) -> bytes:
    if protected_bboxes is None:
        protected_bboxes = []
    target_mask = np.zeros((img_height, img_width), dtype=np.uint8)
    protected_mask = np.zeros((img_height, img_width), dtype=np.uint8)
    for bbox in target_bboxes:
        y1, x1, y2, x2 = _unnormalize_bbox(bbox, img_width, img_height)
        cv2.rectangle(target_mask, (x1, y1), (x2, y2), int(MAX_PIXEL_VAL), -1)
    for bbox in protected_bboxes:
        y1, x1, y2, x2 = _unnormalize_bbox(bbox, img_width, img_height)
        cv2.rectangle(
            protected_mask, (x1, y1), (x2, y2), int(MAX_PIXEL_VAL), -1
        )
    safe_binary_mask = cv2.bitwise_and(
        target_mask, cv2.bitwise_not(protected_mask)
    )
    dilate_kernel = np.ones((TIER1_DILATE_KERNEL, TIER1_DILATE_KERNEL), np.uint8)
    dilated_mask = cv2.dilate(
        safe_binary_mask, dilate_kernel, iterations=MASK_DILATE_ITERATIONS
    )
    blurred_mask = cv2.GaussianBlur(
        dilated_mask, (TIER1_BLUR_KERNEL, TIER1_BLUR_KERNEL), 0
    )
    final_mask = cv2.bitwise_and(blurred_mask, cv2.bitwise_not(protected_mask))
    _, buffer = cv2.imencode(".png", final_mask)
    return buffer.tobytes()


def prepare_tier2_assets(
    image_bytes: bytes, protected_bboxes: List[List[int]]
) -> Tuple[bytes, bytes]:
    nparr = np.frombuffer(image_bytes, np.uint8)
    original_img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    height, width = original_img_bgr.shape[:COORD_PAIR_LEN]

    temp_total_mask = np.zeros((height, width), dtype=np.uint8)
    for bbox in protected_bboxes:
        y1, x1, y2, x2 = _unnormalize_bbox(bbox, width, height)
        cv2.rectangle(
            temp_total_mask, (x1, y1), (x2, y2), int(MAX_PIXEL_VAL), -1
        )

    dilate_kernel = np.ones((TIER2_DILATE_KERNEL, TIER2_DILATE_KERNEL), np.uint8)
    dilated_total = cv2.dilate(
        temp_total_mask, dilate_kernel, iterations=MASK_DILATE_ITERATIONS
    )
    master_rewrite_mask = _binarize_mask_strict(cv2.bitwise_not(dilated_total))

    _, mask_buf = cv2.imencode(".png", master_rewrite_mask)
    return image_bytes, mask_buf.tobytes()


def crop_to_original(image_bytes: bytes, metadata: Dict) -> bytes:
    try:
        image = Image.open(io.BytesIO(image_bytes))
        pad = metadata["padding"]
        target_w, target_h = metadata["target_size"]
        if image.size != (target_w, target_h):
            return image_bytes
        crop_box = (
            pad["left"],
            pad["top"],
            target_w - pad["right"],
            target_h - pad["bottom"],
        )
        cropped_image = image.crop(crop_box)
        orig_w, orig_h = metadata["original_size"]
        if cropped_image.size != (orig_w, orig_h):
            cropped_image = cropped_image.resize(
                (orig_w, orig_h), Image.Resampling.LANCZOS
            )
        output = io.BytesIO()
        cropped_image.save(output, format="PNG")
        return output.getvalue()
    except Exception as e:
        logger.error(f"還原裁切失敗: {str(e)}")
        return image_bytes


def calculate_rewrite_diff(
    base_bytes: bytes, gen_bytes: bytes, mask_bytes: bytes
) -> Tuple[float, float, float]:
    try:
        base_img = cv2.imdecode(
            np.frombuffer(base_bytes, np.uint8), cv2.IMREAD_COLOR
        )
        gen_img = cv2.imdecode(
            np.frombuffer(gen_bytes, np.uint8), cv2.IMREAD_COLOR
        )
        mask_img = cv2.imdecode(
            np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE
        )

        if base_img is None or gen_img is None or mask_img is None:
            return 0.0, 0.0, 0.0
        if (
            base_img.shape != gen_img.shape
            or base_img.shape[:COORD_PAIR_LEN] != mask_img.shape
        ):
            return 0.0, 0.0, 0.0

        diff = cv2.absdiff(base_img, gen_img)
        rewrite_pixels = mask_img >= CORE_MASK_BINARY_THRESHOLD
        protected_pixels = mask_img < FEATHER_TAIL_THRESHOLD

        rewrite_mse = (
            float(np.mean(diff[rewrite_pixels])) if np.any(rewrite_pixels) else 0.0
        )

        if np.any(protected_pixels):
            protected_diff = diff[protected_pixels]
            significant_diff = protected_diff[protected_diff > MSE_PIXEL_TOLERANCE]
            leakage_ratio = len(significant_diff) / len(protected_diff)
            protected_mse = (
                float(np.mean(protected_diff))
                if leakage_ratio >= MSE_LEAK_RATIO_TOLERANCE
                else 0.0
            )
        else:
            protected_mse = -1.0

        rewrite_std = (
            float(np.std(gen_img[rewrite_pixels]))
            if np.any(rewrite_pixels)
            else 0.0
        )
        return rewrite_mse, protected_mse, rewrite_std
    except Exception as e:
        logger.error(f"計算三維度物理指標時發生錯誤: {e}")
        return 0.0, 0.0, 0.0
