import asyncio
import hashlib
import io
import json
import os
import re
import threading
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from dotenv import load_dotenv
from fastapi import HTTPException
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from core.logging import logger
from services.inference_service import (
    DEFAULT_IPADAPTER_END_AT,
    DEFAULT_IPADAPTER_WEIGHT,
    HTTP_STATUS_SERVICE_UNAVAILABLE,
    HTTP_STATUS_UNPROCESSABLE_ENTITY,
    PIPELINE_VERSION_TAG,
    _sanitize_sensitive_log_text,
)

load_dotenv()

# ==============================================================================
# 1. 系統常數、單一來源版本標籤與 main.py 啟動自檢相容全域變數 (零硬數值散落)
# ==============================================================================
VLM_PLANNER_TEMPERATURE = 0.1
VLM_AUDITOR_TEMPERATURE = 0.05

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(BASE_DIR, "configs")
EVIDENCE_REGISTRY_VERSION = f"{PIPELINE_VERSION_TAG}_phase1_structured_entities"
COT_SCHEMA_VERSION = f"{PIPELINE_VERSION_TAG}_cot_geometric"
PLAN_SCHEMA_VERSION = f"{PIPELINE_VERSION_TAG}_scene_change_graph"
QA_SCHEMA_VERSION = f"{PIPELINE_VERSION_TAG}_tri_modal_auditor"

DEFAULT_EVIDENCE_SAMPLE_DIR = os.path.join(BASE_DIR, "samples")
EVIDENCE_REGISTRY_JSON_PATH = os.path.join(
    CONFIG_DIR, "evidence_registry.json"
)
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
WEBP_HEADER_START_IDX = 8
WEBP_HEADER_END_IDX = 12

HISTORICAL_FILENAME_MARKERS = (
    "1940",
    "1950",
    "1960",
    "1970",
    "1972",
    "1980",
    "1990",
    "四十年代",
    "五十年代",
    "六十年代",
    "七十年代",
    "八十年代",
    "九十年代",
    "old",
    "hist",
    "ref",
    "archive",
    "vintage",
    "舊",
    "歷史",
    "昔日",
)
MODERN_YEAR_REGEX_PATTERN = r"(?<!\d)20\d{2}(?!\d)"
MODERN_FILENAME_EXCLUSIONS = (
    "modern",
    "now",
    "temp_input",
    "現在",
    "今日",
)

# 年代精準檢索與評分常數
CENTURY_1900_BASE = 1900
DECADE_SPAN_YEARS = 10
PROXY_LOCATION_PREFIX_LEN = 8
PROXY_YEAR_PREFIX_LEN = 4
PLAN_ID_HEX_LEN = 8
AUDIT_ID_HEX_LEN = 6
DECADE_TEXT_ALIASES: Dict[int, Tuple[str, ...]] = {
    1940: ("1940", "40s", "四十年代", "40年代"),
    1950: ("1950", "50s", "五十年代", "50年代"),
    1960: ("1960", "60s", "六十年代", "60年代"),
    1970: ("1970", "70s", "七十年代", "70年代"),
    1980: ("1980", "80s", "八十年代", "80年代"),
    1990: ("1990", "90s", "九十年代", "90年代"),
}
YEAR_FOUR_DIGIT_PATTERN = r"(?:18|19|20)\d{2}"
DECADE_TWO_DIGIT_PATTERN = r"\b([4-9])0s\b"
CARD_SCORE_LOCATION_MATCH = 100
CARD_SCORE_ERA_MATCH = 50
REF_SCORE_LOCATION_MATCH = 50
REF_SCORE_DECADE_MATCH = 100
REF_SCORE_EXACT_YEAR_BONUS = 20
REF_SCORE_FULL_COLOR_BONUS = 10

HSV_SATURATION_CHANNEL_INDEX = 1
MONOCHROME_SATURATION_THRESHOLD = 18.0
DAYLIGHT_LUMINANCE_THRESHOLD = 92.0
NIGHT_OVEREXPOSED_LUMA_THRESHOLD = 155.0
DEFAULT_NEUTRAL_LUMA = 128.0
LUMA_ROUND_DIGITS = 1
SCORE_ROUND_DIGITS = 2
RATIO_ROUND_DIGITS = 4

DEFAULT_PRIMARY_ENV_MODEL = "gemini-flash-latest"
FALLBACK_GEMINI_MODELS = ("gemini-flash-latest", "gemini-flash-lite-latest")
MODEL_PRIORITY_PRIMARY = 0
MODEL_PRIORITY_LITE = 1
GEMINI_REQUEST_TIMEOUT_SEC = 60.0
GEMINI_MODELS_LIST_TIMEOUT_SEC = 15.0

ACTIVE_MODEL: Optional[str] = None
CANDIDATE_MODELS_QUEUE: List[str] = []
DEAD_MODELS_BLACKLIST: Set[str] = {
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-exp",
}
_MODEL_QUEUE_LOCK = threading.Lock()
_EVIDENCE_REGISTRY_LOCK = threading.Lock()
_EVIDENCE_REGISTRY_INITIALIZED: bool = False
_EVIDENCE_REGISTRY_CACHE: Optional[List[Dict[str, Any]]] = None

RATIO_MIN = 0.0
RATIO_MAX = 1.0
MIDPOINT_FACTOR = 0.5
CORRIDOR_FULL_SPAN_FACTOR = 2.0
MIN_RATIO_SPAN = 0.04
LEGACY_COORD_SCALE = 1000
MIN_POLICY_MATRIX_KEYS = 4
MIN_BBOX_COORDS = 4
FIRST_ITEM_INDEX = 0
SECOND_ITEM_INDEX = 1
LAST_ITEM_INDEX = -1
ZERO_COUNT = 0

# 放寬 VP_Y_MAX_CLAMP 至 0.85 貼合香港／紐約仰拍廣角街景真實消失點 (修復 P1-1 / P2-1)
VP_X_MIN_CLAMP = 0.28
VP_X_MAX_CLAMP = 0.72
VP_Y_MIN_CLAMP = 0.35
VP_Y_MAX_CLAMP = 0.85

LOW_RISE_MAX_HEIGHT_CAP = 0.44
DEFAULT_LOW_RISE_MAX_STORIES = 7
CWB_HISTORICAL_MAX_STORIES = 6
WATERFRONT_HISTORICAL_MAX_STORIES = 6
DEFAULT_CANYON_MAX_STORIES = 45
CENTRAL_PARK_MAX_STORIES = 55
DEFAULT_ESTIMATED_STORIES = 5
DEFAULT_FALLBACK_HEIGHT_RATIO = 0.50
CWB_HEIGHT_TO_STREET_RATIO = 0.44
CANYON_HEIGHT_TO_STREET_RATIO = 0.85
WATERFRONT_HEIGHT_TO_STREET_RATIO = 0.42
DEFAULT_TALLEST_BUILDING_BBOX = (0.0, 0.5, 1.0, 0.9)

# 單點透視動態對稱走廊與動態路緣線常數 (由 compute_corridor_x_bounds / compute_road_top_y_ratio 跨模組共用)
PERSPECTIVE_OUTER_ROOF_Y_RATIO = 0.42
CORRIDOR_HALF_SPAN_X = 0.14
MIN_CORRIDOR_X_LEFT_BOUND = 0.20
MAX_CORRIDOR_X_LEFT_BOUND = 0.52
MAX_CORRIDOR_X_RIGHT_BOUND = 0.80

MIN_SKY_CUTOFF_Y_RATIO = 0.56
PERSPECTIVE_SKY_AREA_DISCOUNT = 0.40
DEFAULT_ROAD_TOP_Y_RATIO = 0.72
ROAD_TOP_Y_MIN_CLAMP = 0.70
ROAD_TOP_Y_MAX_CLAMP = 0.76
VP_TO_ROAD_Y_OFFSET = 0.06
MIN_FACADE_VERTICAL_SPAN = 0.14

# 都會峽谷、開闊公園天際線與空地建築還原模式無重疊互補幾何常數
CANYON_SKY_SIDE_Y_BOTTOM = 0.42
CANYON_CENTRAL_Y_TOP = 0.16
CANYON_TOWER_HALF_SPAN_X = 0.06
CANYON_MIN_ARCH_HEIGHT_RATIO = 0.85
CANYON_MIN_SKY_VISIBILITY_RATIO = 0.10
EXTRUDE_ROOF_MIN_Y_RATIO = 0.28
OPEN_SKYLINE_MIN_TOP_Y_RATIO = 0.22

# 填海/水岸船塢模式 (DEMOLISH_TO_WATER_LEVEL) 無重疊分層常數
WATERFRONT_SKY_Y_BOTTOM = 0.24
WATERFRONT_WATER_Y_TOP = 0.52
WATERFRONT_RIDGE_VERTICAL_SPAN = 0.16
WATERFRONT_SKY_MIN_Y_BOTTOM = 0.14
WATERFRONT_RIDGELINE_BAND_SPAN = 0.12

DEFAULT_VANISHING_POINT_X = 0.48
DEFAULT_VANISHING_POINT_Y = 0.64
DEFAULT_HISTORICAL_CEILING_RATIO = 0.44
MIN_SKY_VISIBILITY_RATIO = 0.16
MAX_REQUIRED_SKY_VISIBILITY_CAP = 0.28
HEIGHT_ENVELOPE_TOLERANCE = 0.06
HUMAN_CONFIRM_CONFIDENCE_THRESHOLD = 0.75
DEFAULT_CONTRACT_CONFIDENCE = 0.90
DEFAULT_LOCKED_ZONE_CONFIDENCE = 0.95
PROXY_MODE_CONFIDENCE_CAP = 0.72

MIN_PASSING_CLARITY_SCORE = 42.0
MAX_SCORE_ON_VETO = 80.0
PERCENTAGE_SCALE = 100.0
MIN_FOUNDATION_PASSING_ZONES = 1

LAYER_INDEX_MACRO_BACKDROP = 1
LAYER_INDEX_MESO_STRUCTURE = 2
LAYER_INDEX_MICRO_ENTITIES = 3

MAX_DYNAMIC_DISCOVERED_MODELS = 5

# 修復 P0-4：移出真實光學底片顆粒詞，僅繼續清除霧化、灰階、褪色與模糊退化詞
NEGATED_HAZE_PATTERNS = (
    r"\b(?:no|without|free of|zero)\s+(?:atmospheric\s+)?(?:haze|fog|mist|smog|blur)\b",
)
FORBIDDEN_DEGRADING_PATTERNS = (
    r"\bsubtle atmospheric haze\b",
    r"\batmospheric haze\b",
    r"\bslight atmospheric haze\b",
    r"\bwarm cinematic 1970s color grading\b",
    r"\bwarm color grading\b",
    r"\bmonochrome\b",
    r"\bblack and white\b",
    r"\bgreyscale\b",
    r"\bgrayscale\b",
    r"\bsmoggy\b",
    r"\bhazy\b",
    r"\bhaze\b",
    r"\bfoggy\b",
    r"\bfog\b",
    r"\bmisty\b",
    r"\bmist\b",
    r"\bdusty\b",
    r"\bsepia\b",
    r"\bblurry\b",
)
DAYLIGHT_FORBIDDEN_NIGHT_PATTERNS = (
    r"\bat dusk\b",
    r"\bdusk\b",
    r"\bnighttime\b",
    r"\bnight scene\b",
    r"\bnight\b",
    r"\bdark steel\b",
    r"\bdark building\b",
    r"\bglowing white incandescent bulb\b",
    r"\bglowing neon\b",
    r"\bwith headlights on\b",
    r"\bwith headlights\b",
    r"\bheadlights\b",
)

try:
    _api_key = os.getenv("GEMINI_API_KEY")
    client = (
        genai.Client(api_key=_api_key, http_options={"api_version": "v1beta"})
        if _api_key
        else genai.Client(http_options={"api_version": "v1beta"})
    )
except Exception as e:
    logger.error(
        f"🚨 Gemini SDK 初始化失敗，請檢查環境變數: {_sanitize_sensitive_log_text(e)}"
    )
    client = None


async def get_candidate_models(api_client: Any = None) -> List[str]:
    primary_env_model = os.environ.get(
        "VLM_MODEL_NAME", DEFAULT_PRIMARY_ENV_MODEL
    )
    seed_candidates = [primary_env_model, *FALLBACK_GEMINI_MODELS]
    with _MODEL_QUEUE_LOCK:
        dead_snapshot = set(DEAD_MODELS_BLACKLIST)

    discovered_models: List[str] = []
    active_client = api_client or client
    if active_client is not None:
        try:
            listed_models = await asyncio.wait_for(
                asyncio.to_thread(lambda: list(active_client.models.list())),
                timeout=GEMINI_MODELS_LIST_TIMEOUT_SEC,
            )
            for m in listed_models:
                raw_name = getattr(m, "name", "") or ""
                short_name = (
                    raw_name.split("/")[LAST_ITEM_INDEX]
                    if "/" in raw_name
                    else raw_name
                )
                actions = getattr(m, "supported_actions", None) or []
                if (
                    short_name.startswith("gemini-")
                    and "flash" in short_name
                    and short_name not in dead_snapshot
                    and "tts" not in short_name
                    and "image" not in short_name
                    and "audio" not in short_name
                    and (not actions or "generateContent" in actions)
                ):
                    discovered_models.append(short_name)
                    if len(discovered_models) >= MAX_DYNAMIC_DISCOVERED_MODELS:
                        break
        except Exception as e:
            logger.debug(
                f"動態查詢模型清單略過，使用預設候選佇列: {_sanitize_sensitive_log_text(e)}"
            )

    ordered_queue: List[str] = []
    seen = set()
    for model_name in seed_candidates + discovered_models:
        if (
            model_name
            and model_name not in seen
            and model_name not in dead_snapshot
        ):
            seen.add(model_name)
            ordered_queue.append(model_name)

    return ordered_queue


# ==============================================================================
# 2. 全地貌四算子、目標基底與標準分區單一數據源常數
# ==============================================================================
class SceneChangeOperator(str, Enum):
    KEEP = "KEEP"
    DEMOLISH = "DEMOLISH"
    REPLACE = "REPLACE"
    GEOMORPHIC_CHANGE = "GEOMORPHIC_CHANGE"


class TargetHistoricalSubstrate(str, Enum):
    SUBSTRATE_SKY = "SUBSTRATE_SKY"
    SUBSTRATE_WATER_AND_DOCKYARD = "SUBSTRATE_WATER_AND_DOCKYARD"
    SUBSTRATE_STREET_CORRIDOR = "SUBSTRATE_STREET_CORRIDOR"
    SUBSTRATE_ARCHITECTURAL_FACADE = "SUBSTRATE_ARCHITECTURAL_FACADE"
    SUBSTRATE_NATURAL_TERRAIN = "SUBSTRATE_NATURAL_TERRAIN"


class PerspectivePolicy(str, Enum):
    LOCK_STREET_CORRIDOR = "LOCK_STREET_CORRIDOR"
    ALIGN_LANDMARK_VIEWPOINT = "ALIGN_LANDMARK_VIEWPOINT"
    REBUILD_FOREGROUND_PLANE = "REBUILD_FOREGROUND_PLANE"


class VerticalMassPolicy(str, Enum):
    KEEP_CANYON_MASS = "KEEP_CANYON_MASS"
    TRUNCATE_TO_LOW_RISE = "TRUNCATE_TO_LOW_RISE"
    DEMOLISH_TO_WATER_LEVEL = "DEMOLISH_TO_WATER_LEVEL"
    EXTRUDE_HISTORICAL_MASS = "EXTRUDE_HISTORICAL_MASS"


class SurfaceTopoPolicy(str, Enum):
    VERNACULAR_FACADE_SIGNAGE = "VERNACULAR_FACADE_SIGNAGE"
    RESTYLE_BILLBOARDS_FACADE = "RESTYLE_BILLBOARDS_FACADE"
    RECONSTRUCT_DOCKYARD_INFRA = "RECONSTRUCT_DOCKYARD_INFRA"


class BackdropSkyPolicy(str, Enum):
    RELEASE_UPPER_SKY = "RELEASE_UPPER_SKY"
    KEEP_EXISTING_SKY = "KEEP_EXISTING_SKY"
    LOCK_MOUNTAIN_RIDGELINE = "LOCK_MOUNTAIN_RIDGELINE"


class UrbanDensityClass(str, Enum):
    HIGH_DENSITY_METROPOLITAN_CANYON = "HIGH_DENSITY_METROPOLITAN_CANYON"
    DENSE_COMMERCIAL_CORRIDOR = "DENSE_COMMERCIAL_CORRIDOR"
    INDUSTRIAL_PORT_WATERFRONT = "INDUSTRIAL_PORT_WATERFRONT"
    LOW_DENSITY_SETTLEMENT = "LOW_DENSITY_SETTLEMENT"


class TopologicalZoneType(str, Enum):
    SKY_CANVAS = "SKY_CANVAS"
    STREET_CORRIDOR = "STREET_CORRIDOR"
    CENTRAL_BACKDROP = "CENTRAL_BACKDROP"
    LEFT_FACADE = "LEFT_FACADE"
    RIGHT_FACADE = "RIGHT_FACADE"
    WATER_AND_DOCKYARD = "WATER_AND_DOCKYARD"
    LOCKED_RIDGELINE = "LOCKED_RIDGELINE"


class RegionActionType(str, Enum):
    DETERMINISTIC_LOCK = "DETERMINISTIC_LOCK"
    GEOMETRY_GUIDED_RESTYLE = "GEOMETRY_GUIDED_RESTYLE"
    TRUNCATE_AND_REBUILD = "TRUNCATE_AND_REBUILD"
    TOPOGRAPHICAL_REPLACE = "TOPOGRAPHICAL_REPLACE"


class InpaintMaskMode(str, Enum):
    ZERO_LOCK = "ZERO_LOCK"
    FEATHERED_RESTYLE = "FEATHERED_RESTYLE"
    FULL_RECONSTRUCT = "FULL_RECONSTRUCT"


class ControlRepresentationType(str, Enum):
    ORIGINAL_DEPTH_GRADIENT = "ORIGINAL_DEPTH_GRADIENT"
    TRUNCATED_LOW_RISE_DEPTH = "TRUNCATED_LOW_RISE_DEPTH"
    FLATTENED_WATER_PLANE = "FLATTENED_WATER_PLANE"
    STRUCTURAL_EDGE_FRAME = "STRUCTURAL_EDGE_FRAME"


class PostCompositeRule(str, Enum):
    PIXEL_EXACT_COPY_BACK = "PIXEL_EXACT_COPY_BACK"
    BLEND_FEATHER_SEAM = "BLEND_FEATHER_SEAM"
    NONE = "NONE"


class MediaStyleClassification(str, Enum):
    AUTHENTIC_PHOTOGRAPH = "AUTHENTIC_PHOTOGRAPH"
    CARTOON_OR_ILLUSTRATION = "CARTOON_OR_ILLUSTRATION"
    VIDEO_GAME_3D_RENDER = "VIDEO_GAME_3D_RENDER"
    PAINTING_OR_POSTER = "PAINTING_OR_POSTER"


CANONICAL_ZONE_SEMANTIC_CLASS: Dict[str, str] = {
    TopologicalZoneType.SKY_CANVAS.value: "sky",
    TopologicalZoneType.LOCKED_RIDGELINE.value: "mountain_ridgeline",
    TopologicalZoneType.LEFT_FACADE.value: "left_building_facade",
    TopologicalZoneType.RIGHT_FACADE.value: "right_building_facade",
    TopologicalZoneType.CENTRAL_BACKDROP.value: "central_corridor_backdrop",
    TopologicalZoneType.STREET_CORRIDOR.value: "street_corridor_and_entities",
    TopologicalZoneType.WATER_AND_DOCKYARD.value: "harbour_water_and_dockyard",
}

CANONICAL_ZONE_LAYER_INDEX: Dict[str, int] = {
    TopologicalZoneType.SKY_CANVAS.value: LAYER_INDEX_MACRO_BACKDROP,
    TopologicalZoneType.LOCKED_RIDGELINE.value: LAYER_INDEX_MACRO_BACKDROP,
    TopologicalZoneType.LEFT_FACADE.value: LAYER_INDEX_MESO_STRUCTURE,
    TopologicalZoneType.RIGHT_FACADE.value: LAYER_INDEX_MESO_STRUCTURE,
    TopologicalZoneType.CENTRAL_BACKDROP.value: LAYER_INDEX_MESO_STRUCTURE,
    TopologicalZoneType.STREET_CORRIDOR.value: LAYER_INDEX_MICRO_ENTITIES,
    TopologicalZoneType.WATER_AND_DOCKYARD.value: LAYER_INDEX_MICRO_ENTITIES,
}

DEFAULT_ZONE_NEGATIVE_PROMPTS: Dict[str, str] = {
    TopologicalZoneType.SKY_CANVAS.value: "dark sky, night, dusk, modern skyscrapers blocking sky, heavy smog, artificial blue block",
    TopologicalZoneType.LOCKED_RIDGELINE.value: "modern buildings on ridgeline, dark night sky, artificial overlay",
    TopologicalZoneType.LEFT_FACADE.value: "modern glass skyscrapers, LED video screens, flat blank barrier wall, contemporary signage, monochrome, night scene",
    TopologicalZoneType.RIGHT_FACADE.value: "modern glass skyscrapers, LED video screens, flat blank barrier wall, contemporary signage, monochrome, night scene",
    TopologicalZoneType.CENTRAL_BACKDROP.value: "modern high-rise curtain wall towers, LED screens, underpass tunnel, flat blind wall blocking corridor, night scene",
    TopologicalZoneType.STREET_CORRIDOR.value: "modern 2020s cars, Ford Crown Victoria, modern LED bus, oversized blurry foreground car hood, empty deserted road, modern hoodies and backpacks, smartphones, night headlights",
    TopologicalZoneType.WATER_AND_DOCKYARD.value: "modern reclaimed land skyscrapers, modern highways, glass convention center, night scene",
}

DEFAULT_STREET_FIVE_ZONES: Tuple[str, ...] = (
    TopologicalZoneType.SKY_CANVAS.value,
    TopologicalZoneType.LEFT_FACADE.value,
    TopologicalZoneType.CENTRAL_BACKDROP.value,
    TopologicalZoneType.RIGHT_FACADE.value,
    TopologicalZoneType.STREET_CORRIDOR.value,
)


def compute_corridor_x_bounds(vp_x: float) -> Tuple[float, float]:
    """
    跨模組單一真實數據源：
    以實測消失點 vp_x 為中心對稱展開走廊左右邊界 (xl, xr)，
    確保 CENTRAL_BACKDROP 寬度穩定且左右立面均衡，供 Stage 1、Stage 2 與 Stage 4 共用。
    """
    clamped_vp_x = max(VP_X_MIN_CLAMP, min(VP_X_MAX_CLAMP, float(vp_x)))
    xl = round(
        max(
            MIN_CORRIDOR_X_LEFT_BOUND,
            min(
                MAX_CORRIDOR_X_LEFT_BOUND,
                clamped_vp_x - CORRIDOR_HALF_SPAN_X,
            ),
        ),
        RATIO_ROUND_DIGITS,
    )
    min_xr = xl + (CORRIDOR_FULL_SPAN_FACTOR * CORRIDOR_HALF_SPAN_X)
    xr = round(
        min(
            MAX_CORRIDOR_X_RIGHT_BOUND,
            max(min_xr, clamped_vp_x + CORRIDOR_HALF_SPAN_X),
        ),
        RATIO_ROUND_DIGITS,
    )
    return xl, xr


def compute_road_top_y_ratio(vp_y: float, sky_cutoff_y: float) -> float:
    """
    跨模組單一真實數據源 (修復 P1-1)：
    依實測消失點 vp_y 與天際包絡線 sky_cutoff_y 動態對齊路面頂緣 Y 座標，
    消除固定 0.68 / 0.72 硬截斷造成的立面與路面割裂。
    """
    clamped_vp_y = max(VP_Y_MIN_CLAMP, min(VP_Y_MAX_CLAMP, float(vp_y)))
    candidate_y = clamped_vp_y + VP_TO_ROAD_Y_OFFSET
    min_allowed_y = max(
        ROAD_TOP_Y_MIN_CLAMP, float(sky_cutoff_y) + MIN_FACADE_VERTICAL_SPAN
    )
    effective_y = max(min_allowed_y, min(ROAD_TOP_Y_MAX_CLAMP, candidate_y))
    return round(effective_y, RATIO_ROUND_DIGITS)


# ==============================================================================
# 3. Phase 1 全地貌結構化三實體史實證據卡 (統一 architectural / vehicle / pedestrian 正交槽)
# ==============================================================================
DEFAULT_PHASE1_EVIDENCE_CARDS: List[Dict[str, Any]] = [
    {
        "evidence_ref_id": "EVID_HK_CWB_1960S_01",
        "location_keywords": [
            "causeway bay",
            "銅鑼灣",
            "軒尼詩",
            "怡和",
            "yee wo",
            "hennessy",
            "sogo",
        ],
        "era_keywords": ["1950", "1960", "60s", "五十年代", "六十年代"],
        "archive_source_title": "HK Public Records Office & Gwulo 1960s Causeway Bay Hennessy Road / Yee Wo Street Color Archival Collection",
        "grounding_mode": "DIRECT_ARCHIVAL_EVIDENCE",
        "max_historical_stories": CWB_HISTORICAL_MAX_STORIES,
        "height_to_street_width_ratio": CWB_HEIGHT_TO_STREET_RATIO,
        "ipadapter_weight": DEFAULT_IPADAPTER_WEIGHT,
        "ipadapter_end_at": DEFAULT_IPADAPTER_END_AT,
        "required_policy_matrix": {
            "perspective_policy": "LOCK_STREET_CORRIDOR",
            "vertical_mass_policy": "TRUNCATE_TO_LOW_RISE",
            "surface_topo_policy": "VERNACULAR_FACADE_SIGNAGE",
            "backdrop_sky_policy": "RELEASE_UPPER_SKY",
        },
        "conjugate_landmarks": [
            "Hennessy Road / Yee Wo Street double-track tramway corridor axis",
            "Left and right 5-to-6 story Tong Lau perspective roofline envelope",
            "Central street corridor perspective vanishing point",
        ],
        "operator_mapping_rules": {
            "SKY_CANVAS": "DEMOLISH",
            "CENTRAL_BACKDROP": "REPLACE",
            "LEFT_FACADE": "REPLACE",
            "RIGHT_FACADE": "REPLACE",
            "STREET_CORRIDOR": "REPLACE",
        },
        "verified_color_palette_prompt": (
            "full-color 1960s Kodachrome daylight street photograph, warm sunlit ochre and beige concrete facades, "
            "vibrant vermilion-red, gold, and cobalt-blue vertical calligraphy shop signs, "
            "olive-green and cream double-decker tram, red and cream buses"
        ),
        "verified_architectural_features": (
            "5-story 1960s Hong Kong concrete Tong Lau with balconies, shopfront awnings, vertical Chinese signs"
        ),
        "verified_vehicle_features": (
            "asphalt street with tram tracks, green double-decker tram, red-cream CMB bus, classic sedans"
        ),
        "verified_pedestrian_features": (
            "Hong Kong pedestrians on sidewalks in 1960s collared shirts, trousers, and cheongsam"
        ),
        "verified_street_features": (
            "asphalt street with tram tracks, green double-decker tram, red-cream CMB bus, classic sedans, "
            "Hong Kong pedestrians on sidewalks in 1960s collared shirts, trousers, and cheongsam"
        ),
    },
    {
        "evidence_ref_id": "EVID_NYC_TSQ_1970S_01",
        "location_keywords": [
            "times square",
            "time square",
            "broadway",
            "時代廣場",
        ],
        "era_keywords": ["1960", "1970", "1972", "70s", "七十年代"],
        "archive_source_title": "NYC Municipal Archives 1972 Broadway & 7th Avenue Times Square Color Archival Survey",
        "grounding_mode": "DIRECT_ARCHIVAL_EVIDENCE",
        "max_historical_stories": DEFAULT_CANYON_MAX_STORIES,
        "height_to_street_width_ratio": CANYON_HEIGHT_TO_STREET_RATIO,
        "ipadapter_weight": DEFAULT_IPADAPTER_WEIGHT,
        "ipadapter_end_at": DEFAULT_IPADAPTER_END_AT,
        "required_policy_matrix": {
            "perspective_policy": "LOCK_STREET_CORRIDOR",
            "vertical_mass_policy": "KEEP_CANYON_MASS",
            "surface_topo_policy": "RESTYLE_BILLBOARDS_FACADE",
            "backdrop_sky_policy": "KEEP_EXISTING_SKY",
        },
        "conjugate_landmarks": [
            "One Times Square central wedge building with SONY / Canadian Club / Coca-Cola stacked vintage signs",
            "Y-shaped Broadway and 7th Avenue road intersection",
            "Right-side brownstone masonry tower with GORDON'S / BOND / WOOLWORTH marquees",
        ],
        "operator_mapping_rules": {
            "SKY_CANVAS": "KEEP",
            "CENTRAL_BACKDROP": "REPLACE",
            "LEFT_FACADE": "REPLACE",
            "RIGHT_FACADE": "REPLACE",
            "STREET_CORRIDOR": "REPLACE",
        },
        "verified_color_palette_prompt": (
            "full-color 1972 Kodachrome archival street photograph, natural daylight illumination, warm ruby-red, "
            "amber-gold, and classic painted theatre marquees, brownstone and buff brick masonry facades, bright chrome-bumper yellow taxicabs"
        ),
        "verified_architectural_features": (
            "1970s Times Square masonry buildings, painted movie billboards, SONY and Coca-Cola signs, theatre marquees"
        ),
        "verified_vehicle_features": (
            "Broadway asphalt intersection with boxy 1970s chrome-bumper yellow Checker taxicabs and vintage American sedans"
        ),
        "verified_pedestrian_features": (
            "bustling crosswalk crowds of New York pedestrians in 1970s flared trousers and trench coats"
        ),
        "verified_street_features": (
            "Broadway asphalt intersection with boxy 1970s chrome-bumper yellow Checker taxicabs and vintage American sedans, "
            "bustling crosswalk crowds of New York pedestrians in 1970s flared trousers and trench coats"
        ),
    },
    {
        "evidence_ref_id": "EVID_NYC_CENTRAL_PARK_1970S_01",
        "location_keywords": [
            "central park",
            "manhattan",
            "fifth avenue",
            "central park south",
            "中央公園",
            "曼克頓",
            "曼哈頓",
        ],
        "era_keywords": ["1960", "1970", "70s", "七十年代"],
        "archive_source_title": "NYC Parks & Municipal Archives 1970s Central Park & Midtown Manhattan Skyline Collection",
        "grounding_mode": "DIRECT_ARCHIVAL_EVIDENCE",
        "max_historical_stories": CENTRAL_PARK_MAX_STORIES,
        "height_to_street_width_ratio": CANYON_HEIGHT_TO_STREET_RATIO,
        "ipadapter_weight": DEFAULT_IPADAPTER_WEIGHT,
        "ipadapter_end_at": DEFAULT_IPADAPTER_END_AT,
        "required_policy_matrix": {
            "perspective_policy": "ALIGN_LANDMARK_VIEWPOINT",
            "vertical_mass_policy": "KEEP_CANYON_MASS",
            "surface_topo_policy": "VERNACULAR_FACADE_SIGNAGE",
            "backdrop_sky_policy": "KEEP_EXISTING_SKY",
        },
        "conjugate_landmarks": [
            "Midtown / Central Park South 1970s masonry and steel skyscraper skyline",
            "Central Park natural lawns, rock outcrops, and tree-lined walkways",
        ],
        "operator_mapping_rules": {
            "SKY_CANVAS": "KEEP",
            "CENTRAL_BACKDROP": "REPLACE",
            "LEFT_FACADE": "REPLACE",
            "RIGHT_FACADE": "REPLACE",
            "STREET_CORRIDOR": "REPLACE",
        },
        "verified_color_palette_prompt": (
            "full-color 1970s Kodachrome daylight photograph, lush olive and emerald park foliage, warm limestone, "
            "buff brick, and bronze-tinted 1970s Manhattan skyscrapers under natural daylight"
        ),
        "verified_architectural_features": (
            "1970s Manhattan limestone Art Deco and mid-century skyscrapers bordering Central Park without modern glass supertalls"
        ),
        "verified_vehicle_features": (
            "Central Park pathways and drives with cast-iron lampposts, wood-slat benches, and vintage 1970s sedans"
        ),
        "verified_pedestrian_features": (
            "New Yorkers strolling in 1970s bell-bottom jeans, knitwear, and casual retro attire"
        ),
        "verified_street_features": (
            "Central Park pathways and drives with cast-iron lampposts, wood-slat benches, and vintage 1970s sedans, "
            "New Yorkers strolling in 1970s bell-bottom jeans, knitwear, and casual retro attire"
        ),
    },
    {
        "evidence_ref_id": "EVID_HK_WATERFRONT_RECLAMATION_01",
        "location_keywords": [
            "taikoo",
            "quarry bay",
            "wan chai",
            "convention",
            "太古",
            "船塢",
            "鰂魚涌",
            "灣仔",
            "會展",
        ],
        "era_keywords": ["1950", "1960", "1970", "1980", "六十年代", "七十年代"],
        "archive_source_title": "HK Lands Department Historical Coastline & Taikoo Dockyard / Victoria Harbour Archives",
        "grounding_mode": "DIRECT_ARCHIVAL_EVIDENCE",
        "max_historical_stories": WATERFRONT_HISTORICAL_MAX_STORIES,
        "height_to_street_width_ratio": WATERFRONT_HEIGHT_TO_STREET_RATIO,
        "ipadapter_weight": DEFAULT_IPADAPTER_WEIGHT,
        "ipadapter_end_at": DEFAULT_IPADAPTER_END_AT,
        "required_policy_matrix": {
            "perspective_policy": "ALIGN_LANDMARK_VIEWPOINT",
            "vertical_mass_policy": "DEMOLISH_TO_WATER_LEVEL",
            "surface_topo_policy": "RECONSTRUCT_DOCKYARD_INFRA",
            "backdrop_sky_policy": "LOCK_MOUNTAIN_RIDGELINE",
        },
        "conjugate_landmarks": [
            "Distant natural mountain ridgeline (Mount Parker / Kowloon Ridgeline)",
            "Historical pre-reclamation stone seawall coastline boundary",
        ],
        "operator_mapping_rules": {
            "LOCKED_RIDGELINE": "KEEP",
            "SKY_CANVAS": "KEEP",
            "WATER_AND_DOCKYARD": "GEOMORPHIC_CHANGE",
            "CENTRAL_BACKDROP": "GEOMORPHIC_CHANGE",
            "LEFT_FACADE": "REPLACE",
            "RIGHT_FACADE": "REPLACE",
        },
        "verified_color_palette_prompt": (
            "full-color 1960s Kodachrome archival daylight photograph, weathered terracotta red-brick industrial workshops, "
            "oxide-red and slate-grey steel portal cranes, warm granite stone seawalls, deep greenish-blue Victoria Harbour water"
        ),
        "verified_architectural_features": (
            "1960s Taikoo Dockyard red-brick workshops, sloping concrete slipways, steel hammerhead cranes, stone quay walls"
        ),
        "verified_vehicle_features": (
            "open greenish-blue Victoria Harbour water, dry dock basins, moored red-black cargo steamships and tugboats"
        ),
        "verified_pedestrian_features": (
            "dockyard workers in 1960s industrial workwear along the granite masonry seawall"
        ),
        "verified_street_features": (
            "open greenish-blue Victoria Harbour water, dry dock basins, moored red-black cargo steamships and tugboats, "
            "dockyard workers in 1960s industrial workwear along the granite masonry seawall"
        ),
    },
]


def _safe_int(val: Any, default: int) -> int:
    """安全整數轉換：防範 dict.get 鍵存在但值為 None 或非數值時拋出 TypeError。"""
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _safe_float(val: Any, default: float) -> float:
    """安全浮點數轉換：防範 dict.get 鍵存在但值為 None 或非數值時拋出 TypeError。"""
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _ensure_evidence_registry_on_disk() -> List[Dict[str, Any]]:
    global _EVIDENCE_REGISTRY_INITIALIZED, _EVIDENCE_REGISTRY_CACHE
    if _EVIDENCE_REGISTRY_INITIALIZED and _EVIDENCE_REGISTRY_CACHE is not None:
        return _EVIDENCE_REGISTRY_CACHE

    with _EVIDENCE_REGISTRY_LOCK:
        if (
            _EVIDENCE_REGISTRY_INITIALIZED
            and _EVIDENCE_REGISTRY_CACHE is not None
        ):
            return _EVIDENCE_REGISTRY_CACHE
        tmp_path: Optional[str] = None
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            if os.path.exists(EVIDENCE_REGISTRY_JSON_PATH):
                with open(
                    EVIDENCE_REGISTRY_JSON_PATH, "r", encoding="utf-8"
                ) as f:
                    existing_data = json.load(f)
                if existing_data.get("version") == EVIDENCE_REGISTRY_VERSION:
                    cards = existing_data.get(
                        "evidence_cards", DEFAULT_PHASE1_EVIDENCE_CARDS
                    )
                    _EVIDENCE_REGISTRY_CACHE = cards
                    _EVIDENCE_REGISTRY_INITIALIZED = True
                    return cards

            tmp_path = (
                f"{EVIDENCE_REGISTRY_JSON_PATH}."
                f"{os.getpid()}.{uuid.uuid4().hex}.tmp"
            )
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": EVIDENCE_REGISTRY_VERSION,
                        "evidence_cards": DEFAULT_PHASE1_EVIDENCE_CARDS,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            os.replace(tmp_path, EVIDENCE_REGISTRY_JSON_PATH)
            tmp_path = None
            _EVIDENCE_REGISTRY_CACHE = DEFAULT_PHASE1_EVIDENCE_CARDS
            _EVIDENCE_REGISTRY_INITIALIZED = True
            return DEFAULT_PHASE1_EVIDENCE_CARDS
        except Exception as e:
            logger.warning(
                f"讀寫 evidence_registry.json 略過，使用內建證據集: {_sanitize_sensitive_log_text(e)}"
            )
            return DEFAULT_PHASE1_EVIDENCE_CARDS
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


def _measure_mean_hsv_saturation(image_bytes: bytes) -> Optional[float]:
    """確定性量測影像平均 HSV 飽和度 (0~255)，供參考圖與生成圖客觀色彩空間判定共用。"""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            hsv_img = img.convert("HSV")
            sat_channel = np.array(hsv_img)[:, :, HSV_SATURATION_CHANNEL_INDEX]
            return round(float(np.mean(sat_channel)), LUMA_ROUND_DIGITS)
    except Exception as e:
        logger.warning(
            f"⚠️ 解析影像 HSV 飽和度失敗，回傳 None: {_sanitize_sensitive_log_text(e)}"
        )
        return None


def _is_monochrome_image(image_bytes: bytes) -> bool:
    """檢測歷史參考照片是否為黑白灰階相片，以啟動結構與色彩解耦。"""
    mean_sat = _measure_mean_hsv_saturation(image_bytes)
    if mean_sat is None:
        return False
    return mean_sat < MONOCHROME_SATURATION_THRESHOLD


def _detect_daylight_illumination(
    image_bytes: bytes,
) -> Tuple[Optional[float], Optional[bool]]:
    """量測影像整體明度 (Luma) 與日間判定；解碼失敗時回傳 (None, None)，嚴禁偽造數值。"""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            gray_arr = np.array(img.convert("L"), dtype=np.float32)
            mean_luma = float(np.mean(gray_arr))
            return round(mean_luma, LUMA_ROUND_DIGITS), (
                mean_luma >= DAYLIGHT_LUMINANCE_THRESHOLD
            )
    except Exception as e:
        logger.warning(
            f"⚠️ 解析影像明度 (Luma) 失敗，回傳 (None, None) 供上游顯式攔截: "
            f"{_sanitize_sensitive_log_text(e)}"
        )
        return None, None


def _extract_era_query_spec(
    year: str,
) -> Tuple[Optional[int], Optional[int], Tuple[str, ...]]:
    """
    從用戶請求年份字串提取 (精準4位數年份, 10年代起點, 年代別名詞組)。
    例如 '1960s' -> (None, 1960, ('1960', '60s', '六十年代', '60年代'))；
    '1972' -> (1972, 1970, ('1970', '70s', '七十年代', '70年代'))。
    """
    year_str = str(year or "").strip().lower()
    exact_year: Optional[int] = None
    target_decade: Optional[int] = None

    m4 = re.search(YEAR_FOUR_DIGIT_PATTERN, year_str)
    if m4:
        parsed_year = int(m4.group(FIRST_ITEM_INDEX))
        target_decade = (parsed_year // DECADE_SPAN_YEARS) * DECADE_SPAN_YEARS
        if not year_str.endswith("s") and parsed_year != target_decade:
            exact_year = parsed_year
    else:
        m2 = re.search(DECADE_TWO_DIGIT_PATTERN, year_str)
        if m2:
            target_decade = CENTURY_1900_BASE + (
                int(m2.group(SECOND_ITEM_INDEX)) * DECADE_SPAN_YEARS
            )
        else:
            for dec, aliases in DECADE_TEXT_ALIASES.items():
                if any(a in year_str for a in aliases):
                    target_decade = dec
                    break

    aliases_out: Tuple[str, ...] = (
        DECADE_TEXT_ALIASES.get(target_decade, (str(target_decade),))
        if target_decade is not None
        else ()
    )
    return exact_year, target_decade, aliases_out


def _score_candidate_reference_file(
    fname_lower: str,
    card_loc_kws: List[str],
    exact_year: Optional[int],
    target_decade: Optional[int],
    era_aliases: Tuple[str, ...],
    is_mono: bool,
) -> int:
    """為樣本庫候選歷史舊照計算「地點 AND 目標年代相容＋全彩優先」綜合評分 (黑名單 #5)。"""
    if not any(lk in fname_lower for lk in card_loc_kws):
        return ZERO_COUNT

    file_years = [int(y) for y in re.findall(YEAR_FOUR_DIGIT_PATTERN, fname_lower)]
    decade_matched = False

    if target_decade is not None:
        if any(
            (fy // DECADE_SPAN_YEARS) * DECADE_SPAN_YEARS == target_decade
            for fy in file_years
        ):
            decade_matched = True
        elif any(alias in fname_lower for alias in era_aliases):
            decade_matched = True
        if not decade_matched:
            return ZERO_COUNT

    score = REF_SCORE_LOCATION_MATCH
    if decade_matched:
        score += REF_SCORE_DECADE_MATCH
    if exact_year is not None and exact_year in file_years:
        score += REF_SCORE_EXACT_YEAR_BONUS
    if not is_mono:
        score += REF_SCORE_FULL_COLOR_BONUS
    return score


def retrieve_historical_evidence_context(
    location: str, year: str, input_image_bytes: bytes
) -> Dict[str, Any]:
    cards = _ensure_evidence_registry_on_disk()
    sample_dir = os.environ.get(
        "EVIDENCE_SAMPLE_DIR", DEFAULT_EVIDENCE_SAMPLE_DIR
    )
    input_sha256 = hashlib.sha256(input_image_bytes).hexdigest()
    input_luma, input_is_daylight = _detect_daylight_illumination(
        input_image_bytes
    )

    loc_lower = (location or "").lower()
    exact_year, target_decade, era_aliases = _extract_era_query_spec(year)

    # 1. 地點 AND 目標年代相容雙重檢核匹配最佳證據卡（錯年代禁止硬套，強制降級 Proxy）
    matched_card: Optional[Dict[str, Any]] = None
    best_card_score = ZERO_COUNT
    for card in cards:
        loc_kws = [k.lower() for k in card.get("location_keywords", [])]
        if not any(kw in loc_lower for kw in loc_kws):
            continue
        era_kws = [e.lower() for e in card.get("era_keywords", [])]
        if target_decade is not None:
            if not any(alias in era_kws for alias in era_aliases):
                continue
            c_score = CARD_SCORE_LOCATION_MATCH + CARD_SCORE_ERA_MATCH
        else:
            c_score = CARD_SCORE_LOCATION_MATCH
        if c_score > best_card_score:
            best_card_score = c_score
            matched_card = card

    if matched_card is None:
        loc_slug = re.sub(r"[^A-Z0-9]", "", location.upper())[
            :PROXY_LOCATION_PREFIX_LEN
        ]
        year_slug = (
            re.sub(r"[^0-9]", "", year)[:PROXY_YEAR_PREFIX_LEN] or "ERA"
        )
        proxy_vehicle_desc = f"{year} {location} period street surface and vintage period vehicles"
        proxy_pedestrian_desc = f"local pedestrians walking in authentic {year} period attire"
        matched_card = {
            "evidence_ref_id": f"PROXY_{loc_slug}_{year_slug}",
            "location_keywords": [loc_lower],
            "archive_source_title": f"Spatial-Temporal Neighboring District Proxy for {location} ({year})",
            "grounding_mode": "SPATIAL_TEMPORAL_PROXY",
            "max_historical_stories": DEFAULT_LOW_RISE_MAX_STORIES,
            "height_to_street_width_ratio": DEFAULT_HISTORICAL_CEILING_RATIO,
            "ipadapter_weight": DEFAULT_IPADAPTER_WEIGHT,
            "ipadapter_end_at": DEFAULT_IPADAPTER_END_AT,
            "required_policy_matrix": {},
            "conjugate_landmarks": [
                "Primary street corridor vanishing point",
                "Adjacent building setback baselines",
            ],
            "operator_mapping_rules": {},
            "verified_color_palette_prompt": f"full-color {year} Kodachrome archival photograph, natural daylight, authentic period material colors",
            "verified_architectural_features": f"{year} {location} regional historical architecture with period storefronts and signage",
            "verified_vehicle_features": proxy_vehicle_desc,
            "verified_pedestrian_features": proxy_pedestrian_desc,
            "verified_street_features": f"{proxy_vehicle_desc}, {proxy_pedestrian_desc}",
        }

    # 2. 全目錄掃描並按「地點 + 目標年代精準配對 + 全彩優先」選出最高分歷史參考照
    card_loc_kws = [k.lower() for k in matched_card.get("location_keywords", [])]
    discovered_sample_files: List[str] = []
    matched_ref_image_path: Optional[str] = None
    matched_ref_image_bytes: Optional[bytes] = None
    best_ref_score = ZERO_COUNT
    best_color_ref_score = ZERO_COUNT
    min_color_ref_score = (
        REF_SCORE_LOCATION_MATCH + REF_SCORE_DECADE_MATCH
        if target_decade is not None
        else REF_SCORE_LOCATION_MATCH
    )
    fallback_color_ref_bytes: Optional[bytes] = None
    fallback_color_ref_name: Optional[str] = None

    if os.path.isdir(sample_dir):
        try:
            for fname in sorted(os.listdir(sample_dir)):
                if not fname.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS):
                    continue
                full_path = os.path.join(sample_dir, fname)
                if not os.path.isfile(full_path):
                    continue
                discovered_sample_files.append(fname)

                fname_lower = fname.lower()
                if re.search(MODERN_YEAR_REGEX_PATTERN, fname_lower) or any(
                    ex in fname_lower for ex in MODERN_FILENAME_EXCLUSIONS
                ):
                    continue
                has_hist_marker = any(
                    m in fname_lower for m in HISTORICAL_FILENAME_MARKERS
                )
                if not has_hist_marker:
                    continue

                with open(full_path, "rb") as img_f:
                    f_bytes = img_f.read()
                if hashlib.sha256(f_bytes).hexdigest() == input_sha256:
                    continue

                is_mono = _is_monochrome_image(f_bytes)
                candidate_score = _score_candidate_reference_file(
                    fname_lower=fname_lower,
                    card_loc_kws=card_loc_kws,
                    exact_year=exact_year,
                    target_decade=target_decade,
                    era_aliases=era_aliases,
                    is_mono=is_mono,
                )
                if candidate_score > best_ref_score:
                    best_ref_score = candidate_score
                    matched_ref_image_path = full_path
                    matched_ref_image_bytes = f_bytes
                if (
                    not is_mono
                    and candidate_score >= min_color_ref_score
                    and candidate_score > best_color_ref_score
                ):
                    best_color_ref_score = candidate_score
                    fallback_color_ref_bytes = f_bytes
                    fallback_color_ref_name = fname
        except Exception as e:
            logger.warning(
                f"掃描樣本目錄 {sample_dir} 時發生非致命異常: {_sanitize_sensitive_log_text(e)}"
            )

    ref_is_monochrome = (
        _is_monochrome_image(matched_ref_image_bytes)
        if matched_ref_image_bytes is not None
        else False
    )
    color_ref_bytes = (
        matched_ref_image_bytes
        if (
            matched_ref_image_bytes is not None
            and not ref_is_monochrome
            and best_ref_score >= min_color_ref_score
        )
        else fallback_color_ref_bytes
    )

    ref_label = (
        f"{os.path.basename(matched_ref_image_path)} (配對得分={best_ref_score}, {'黑白結構參考+彩色色譜補償' if ref_is_monochrome else '全彩歷史參考圖'})"
        if matched_ref_image_path
        else f"結構化證據卡 + 懷舊彩色色譜 ({fallback_color_ref_name or '內建色票'})"
    )
    daylight_mode_label = (
        "影像明度解碼失敗"
        if input_is_daylight is None
        else ("日間守恆模式" if input_is_daylight else "原圖低光/夜間模式")
    )
    logger.info(
        f"📚 [Stage 1 歷史證據模態] 樣本庫: '{sample_dir}' (共 {len(discovered_sample_files)} 檔) | "
        f"請求年代: {year} (目標10年代={target_decade}) | "
        f"證據卡: {matched_card['evidence_ref_id']} | 匹配參考源: {ref_label} | "
        f"原圖明度: {input_luma} ({daylight_mode_label})"
    )

    return {
        "evidence_card": matched_card,
        "sample_dir": sample_dir,
        "discovered_sample_count": len(discovered_sample_files),
        "reference_image_path": matched_ref_image_path,
        "reference_image_bytes": matched_ref_image_bytes,
        "reference_match_score": best_ref_score,
        "reference_is_monochrome": ref_is_monochrome,
        "color_reference_bytes": color_ref_bytes,
        "input_luma": input_luma,
        "input_is_daylight": input_is_daylight,
    }


# ==============================================================================
# 4. 向下相容啟動自檢 Schema (供 main.py 啟動時測試 Image+Schema 全能力使用)
# ==============================================================================
class GeographyProfile(BaseModel):
    background_type: str = Field(
        description="Must be one of: 'EXPANSIVE_SKY', 'MOUNTAIN_BACKDROP', 'HARBOUR_WATERLINE'"
    )
    current_building_height_ratio: float
    max_architecture_height_ratio: float
    ground_surface: str


class VisualArchetype(BaseModel):
    camera_angle: str
    architectural_prompt: str


class ProtectedZone(BaseModel):
    category: str
    confidence: float
    bbox: List[int]


class VLMResponse(BaseModel):
    schema_version: str = Field(default=COT_SCHEMA_VERSION)
    reasoning_steps: List[str]
    pass_validation: bool
    error_level: str
    primary_archetype: str
    geography_profile: GeographyProfile
    visual_archetype: VisualArchetype
    protected_zones: List[ProtectedZone]


# ==============================================================================
# 5. 跨年代場景變化圖 & 三圖對照盲測取證 QA Schema (版本同步 PIPELINE_VERSION_TAG)
# ==============================================================================
class LandmarkCorrespondenceSchema(BaseModel):
    landmark_id: str
    landmark_description: str
    x_ratio: float
    y_ratio: float
    cross_era_stability_confidence: float


class PolicyMatrix4DSchema(BaseModel):
    perspective_policy: str
    vertical_mass_policy: str
    surface_topo_policy: str
    backdrop_sky_policy: str


class PlannerGeographySchema(BaseModel):
    background_type: str
    urban_density_class: str
    current_building_height_ratio: float
    max_architecture_height_ratio: float
    min_sky_visibility_ratio: float
    vanishing_point_x_ratio: float
    vanishing_point_y_ratio: float
    ground_surface: str


class RegionContractSchema(BaseModel):
    region_id: str
    layer_index: int
    topological_zone: str
    change_operator: str
    target_substrate: str
    anchor_landmark_id: str
    relative_topology_relation: str
    evidence_ref_id: str
    uncertainty_flag: bool
    uncertainty_reason: str
    semantic_class: str
    x_min_ratio: float
    y_min_ratio: float
    x_max_ratio: float
    y_max_ratio: float
    polygon_xy_ratios_flat: List[float]
    action_type: str
    historical_evidence_source: str
    regional_positive_prompt: str
    regional_negative_prompt: str
    confidence: float
    requires_human_confirmation: bool
    inpaint_mask_mode: str
    control_representation: str
    post_composite_rule: str


class ReconstructionPlanResponse(BaseModel):
    schema_version: str = Field(default=PLAN_SCHEMA_VERSION)
    reasoning_steps: List[str]
    already_historically_authentic: bool
    primary_archetype: str
    conjugate_landmarks: List[LandmarkCorrespondenceSchema]
    policy_matrix: PolicyMatrix4DSchema
    geography_profile: PlannerGeographySchema
    visual_archetype: VisualArchetype
    region_contracts: List[RegionContractSchema]


class VisualEvidenceInventory(BaseModel):
    media_style_classification: str = Field(
        description="Must be one of: 'AUTHENTIC_PHOTOGRAPH', 'CARTOON_OR_ILLUSTRATION', 'VIDEO_GAME_3D_RENDER', 'PAINTING_OR_POSTER'."
    )
    is_photorealistic_documentary_photo: bool = Field(
        description="True ONLY IF the image looks like a genuine optical archival photograph with realistic surface textures. False if it shows cartoon/illustrative shading, large flat untextured solid-color barrier walls/panels, smooth plastic-like asphalt, or 3D video game rendering."
    )
    is_full_color_not_monochrome: bool = Field(
        description="True ONLY IF the Candidate Generated Image is a full-color photograph. False if black-and-white, greyscale, or monochromatic."
    )
    daylight_illumination_preserved: bool = Field(
        description="True if Candidate Generated Image preserves natural daytime brightness when Modern Input is daytime."
    )
    tallest_building_bbox_xyxy: List[float]
    estimated_max_building_stories: int
    visible_sky_bbox_xyxy: List[float]
    primary_vehicle_bbox_xyxy: List[float]
    vehicles_structurally_realistic_and_on_lanes: bool = Field(
        description="True ONLY IF vehicles are period-authentic, structurally intact, properly positioned on lanes, NOT conjoined/fused/merged/double-bodied, and NOT oversized blurry car roofs/hoods obstructing the foreground."
    )
    pedestrians_attire_and_appearance_authentic: bool = Field(
        description="True ONLY IF visible pedestrians wear period-authentic clothing with natural human proportions AND existing foreground crosswalk crowds from IMAGE 1 were NOT erased or obscured by an oversized blurry foreground car roof/hood."
    )


class ZoneAuditItem(BaseModel):
    topological_zone: str
    zone_passed: bool
    observed_visual_content: str


class SceneIdentityAudit(BaseModel):
    pass_scene_identity: bool
    road_scale_and_width_preserved: bool
    regional_urban_identity_verified: bool
    no_village_or_alley_degradation: bool
    identity_failure_reason: str


class Track1VisualConsistencyAudit(BaseModel):
    pass_track1: bool
    perspective_and_corridor_aligned: bool
    envelope_and_sky_compliant: bool
    render_integrity_and_color_valid: bool
    measured_building_height_ratio: float
    measured_sky_visibility_ratio: float
    modern_artifacts_detected: List[str]
    track1_failure_reason: str


class Track2HistoricalEvidenceAudit(BaseModel):
    pass_track2: bool
    architectural_typology_verified: bool
    urban_density_and_commercial_fidelity: bool
    signage_and_vehicles_valid: bool
    verified_historical_features: List[str]
    historical_discrepancies: List[str]
    track2_failure_reason: str


class DualTrackQAResponse(BaseModel):
    schema_version: str = Field(default=QA_SCHEMA_VERSION)
    reasoning_steps: List[str]
    visual_evidence_inventory: VisualEvidenceInventory
    zone_audits: List[ZoneAuditItem]
    scene_identity_audit: SceneIdentityAudit
    track1_audit: Track1VisualConsistencyAudit
    track2_audit: Track2HistoricalEvidenceAudit
    modern_artifact_zones: List[str] = Field(
        default_factory=list,
        description="Exact topological zone names where modern_artifacts_detected actually appear. Never include clean zones such as SKY_CANVAS unless a modern artifact is physically inside that zone.",
    )
    overall_pass: bool
    primary_defect_zone: str
    failed_region_ids: List[str]
    failed_topological_zones: List[str]
    remediation_directives: List[str]


# ==============================================================================
# 6. 內部確定性工具與「全地貌 100% 無重疊鑲嵌分區」幾何正規化函數
# ==============================================================================
def _detect_mime_type(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if (
        image_bytes.startswith(b"RIFF")
        and image_bytes[WEBP_HEADER_START_IDX:WEBP_HEADER_END_IDX] == b"WEBP"
    ):
        return "image/webp"
    return "image/png"


def _clean_json_markdown(raw_text: str) -> str:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _strip_haze_and_degrading_terms(
    prompt_text: str, enforce_daylight: bool = True
) -> str:
    if not prompt_text:
        return ""
    cleaned = prompt_text
    cleaned = re.sub(
        r"\bno\s+crisp\s+clear\s+daylight\b",
        "crisp clear daylight",
        cleaned,
        flags=re.IGNORECASE,
    )
    for neg_pat in NEGATED_HAZE_PATTERNS:
        cleaned = re.sub(neg_pat, "clear daylight", cleaned, flags=re.IGNORECASE)
    for deg_pat in FORBIDDEN_DEGRADING_PATTERNS:
        cleaned = re.sub(deg_pat, "", cleaned, flags=re.IGNORECASE)
    if enforce_daylight:
        for night_pat in DAYLIGHT_FORBIDDEN_NIGHT_PATTERNS:
            cleaned = re.sub(
                night_pat, "natural daylight", cleaned, flags=re.IGNORECASE
            )
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" ,")


def _normalize_ratio(
    val: Any, default_val: float = DEFAULT_FALLBACK_HEIGHT_RATIO
) -> float:
    try:
        f_val = float(val)
        if f_val > RATIO_MAX:
            f_val = f_val / float(LEGACY_COORD_SCALE)
        return max(RATIO_MIN, min(RATIO_MAX, round(f_val, RATIO_ROUND_DIGITS)))
    except (ValueError, TypeError):
        return default_val


def _sanitize_box_ratios(
    x_min: Any, y_min: Any, x_max: Any, y_max: Any
) -> Dict[str, float]:
    rx1 = _normalize_ratio(x_min, RATIO_MIN)
    ry1 = _normalize_ratio(y_min, RATIO_MIN)
    rx2 = _normalize_ratio(x_max, RATIO_MAX)
    ry2 = _normalize_ratio(y_max, RATIO_MAX)
    if rx1 > rx2:
        rx1, rx2 = rx2, rx1
    if ry1 > ry2:
        ry1, ry2 = ry2, ry1
    if (rx2 - rx1) < MIN_RATIO_SPAN:
        rx2 = min(RATIO_MAX, rx1 + MIN_RATIO_SPAN)
    if (ry2 - ry1) < MIN_RATIO_SPAN:
        ry2 = min(RATIO_MAX, ry1 + MIN_RATIO_SPAN)
    return {
        "x_min_ratio": rx1,
        "y_min_ratio": ry1,
        "x_max_ratio": rx2,
        "y_max_ratio": ry2,
    }


def _normalize_topological_zone(
    raw_zone: Any,
    sem_cls: str,
    region_id: str = "",
    rel_relation: str = "",
) -> str:
    """
    交叉核對 region_id、semantic_class、relative_topology_relation 與 raw_zone：
    杜絕因 LLM 誤填 topological_zone 而令立面合約被錯判成底部街道矩形。
    """
    valid_values = {e.value for e in TopologicalZoneType}
    z_str = str(raw_zone or "").strip().upper()
    rid_upper = str(region_id or "").strip().upper()
    sem_upper = str(sem_cls or "").strip().upper()
    rel_upper = str(rel_relation or "").strip().upper()

    if "LEFT" in rid_upper and ("FACADE" in rid_upper or "BUILDING" in sem_upper):
        return TopologicalZoneType.LEFT_FACADE.value
    if "RIGHT" in rid_upper and (
        "FACADE" in rid_upper or "BUILDING" in sem_upper
    ):
        return TopologicalZoneType.RIGHT_FACADE.value
    if "CENTRAL" in rid_upper or "BACKDROP" in rid_upper:
        return TopologicalZoneType.CENTRAL_BACKDROP.value
    if "RIDGE" in rid_upper or "MOUNTAIN" in rid_upper:
        return TopologicalZoneType.LOCKED_RIDGELINE.value
    if "WATER" in rid_upper or "DOCK" in rid_upper or "HARBOUR" in rid_upper:
        return TopologicalZoneType.WATER_AND_DOCKYARD.value
    if "SKY" in rid_upper:
        return TopologicalZoneType.SKY_CANVAS.value

    if z_str == TopologicalZoneType.STREET_CORRIDOR.value and (
        "BUILDING" in sem_upper or "FACADE" in sem_upper
    ):
        if "LEFT" in rel_upper:
            return TopologicalZoneType.LEFT_FACADE.value
        if "RIGHT" in rel_upper:
            return TopologicalZoneType.RIGHT_FACADE.value
        return TopologicalZoneType.CENTRAL_BACKDROP.value

    if z_str in valid_values:
        return z_str

    combined = f"{rid_upper} {z_str} {sem_upper} {rel_upper}"
    if "SKY" in combined:
        return TopologicalZoneType.SKY_CANVAS.value
    if "MOUNTAIN" in combined or "RIDGE" in combined:
        return TopologicalZoneType.LOCKED_RIDGELINE.value
    if "WATER" in combined or "DOCK" in combined or "HARBOUR" in combined:
        return TopologicalZoneType.WATER_AND_DOCKYARD.value
    if "LEFT" in combined:
        return TopologicalZoneType.LEFT_FACADE.value
    if "RIGHT" in combined:
        return TopologicalZoneType.RIGHT_FACADE.value
    if (
        "STREET" in combined
        or "ROAD" in combined
        or "TRAFFIC" in combined
        or "VEHICLE" in combined
        or "WALKWAY" in combined
    ):
        return TopologicalZoneType.STREET_CORRIDOR.value
    return TopologicalZoneType.CENTRAL_BACKDROP.value


def _derive_operator_and_substrate(
    topo_zone: str,
    raw_operator: Any,
    vertical_policy: str,
    backdrop_policy: str,
    evidence_card: Dict[str, Any],
) -> Tuple[str, str, str, str, str, str]:
    card_op_map = evidence_card.get("operator_mapping_rules", {})
    valid_ops = {e.value for e in SceneChangeOperator}
    op_str = str(raw_operator or "").strip().upper()
    if topo_zone in card_op_map:
        op_str = card_op_map[topo_zone]
    elif op_str not in valid_ops:
        if topo_zone == TopologicalZoneType.LOCKED_RIDGELINE.value:
            op_str = SceneChangeOperator.KEEP.value
        elif (
            topo_zone == TopologicalZoneType.SKY_CANVAS.value
            and backdrop_policy == BackdropSkyPolicy.KEEP_EXISTING_SKY.value
        ):
            op_str = SceneChangeOperator.KEEP.value
        elif (
            topo_zone == TopologicalZoneType.SKY_CANVAS.value
            and backdrop_policy == BackdropSkyPolicy.RELEASE_UPPER_SKY.value
        ):
            op_str = SceneChangeOperator.DEMOLISH.value
        elif vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value:
            op_str = SceneChangeOperator.GEOMORPHIC_CHANGE.value
        else:
            op_str = SceneChangeOperator.REPLACE.value

    if op_str == SceneChangeOperator.KEEP.value:
        substrate = (
            TargetHistoricalSubstrate.SUBSTRATE_SKY.value
            if topo_zone == TopologicalZoneType.SKY_CANVAS.value
            else TargetHistoricalSubstrate.SUBSTRATE_NATURAL_TERRAIN.value
        )
        return (
            op_str,
            substrate,
            RegionActionType.DETERMINISTIC_LOCK.value,
            InpaintMaskMode.ZERO_LOCK.value,
            ControlRepresentationType.ORIGINAL_DEPTH_GRADIENT.value,
            PostCompositeRule.PIXEL_EXACT_COPY_BACK.value,
        )

    if op_str == SceneChangeOperator.DEMOLISH.value:
        return (
            op_str,
            TargetHistoricalSubstrate.SUBSTRATE_SKY.value,
            RegionActionType.TRUNCATE_AND_REBUILD.value,
            InpaintMaskMode.FULL_RECONSTRUCT.value,
            ControlRepresentationType.TRUNCATED_LOW_RISE_DEPTH.value,
            PostCompositeRule.BLEND_FEATHER_SEAM.value,
        )

    if op_str == SceneChangeOperator.GEOMORPHIC_CHANGE.value:
        return (
            op_str,
            TargetHistoricalSubstrate.SUBSTRATE_WATER_AND_DOCKYARD.value,
            RegionActionType.TOPOGRAPHICAL_REPLACE.value,
            InpaintMaskMode.FULL_RECONSTRUCT.value,
            ControlRepresentationType.FLATTENED_WATER_PLANE.value,
            PostCompositeRule.BLEND_FEATHER_SEAM.value,
        )

    substrate = (
        TargetHistoricalSubstrate.SUBSTRATE_STREET_CORRIDOR.value
        if topo_zone == TopologicalZoneType.STREET_CORRIDOR.value
        else TargetHistoricalSubstrate.SUBSTRATE_ARCHITECTURAL_FACADE.value
    )
    return (
        SceneChangeOperator.REPLACE.value,
        substrate,
        RegionActionType.GEOMETRY_GUIDED_RESTYLE.value,
        InpaintMaskMode.FEATHERED_RESTYLE.value,
        ControlRepresentationType.STRUCTURAL_EDGE_FRAME.value,
        PostCompositeRule.BLEND_FEATHER_SEAM.value,
    )


def _apply_polygon_and_sync_fields(
    contract: Dict[str, Any],
    poly_xy: List[List[float]],
) -> None:
    """由單一多邊形頂點清單自動派生 box_ratios、polygon_xy_ratios_flat 與 bbox_xyxy_1000，確保 100% 數學恆等。"""
    xs = [pt[FIRST_ITEM_INDEX] for pt in poly_xy]
    ys = [pt[SECOND_ITEM_INDEX] for pt in poly_xy]
    box_ratios = _sanitize_box_ratios(min(xs), min(ys), max(xs), max(ys))
    contract.update(box_ratios)
    contract["polygon_xy_ratios"] = [
        [
            round(float(pt[FIRST_ITEM_INDEX]), RATIO_ROUND_DIGITS),
            round(float(pt[SECOND_ITEM_INDEX]), RATIO_ROUND_DIGITS),
        ]
        for pt in poly_xy
    ]
    contract["polygon_xy_ratios_flat"] = [
        round(float(coord), RATIO_ROUND_DIGITS)
        for pt in contract["polygon_xy_ratios"]
        for coord in pt
    ]
    contract["vertical_envelope_ratio"] = [
        box_ratios["y_min_ratio"],
        box_ratios["y_max_ratio"],
    ]
    bbox_xyxy = [
        int(round(box_ratios["x_min_ratio"] * LEGACY_COORD_SCALE)),
        int(round(box_ratios["y_min_ratio"] * LEGACY_COORD_SCALE)),
        int(round(box_ratios["x_max_ratio"] * LEGACY_COORD_SCALE)),
        int(round(box_ratios["y_max_ratio"] * LEGACY_COORD_SCALE)),
    ]
    contract["bbox_xyxy_1000"] = bbox_xyxy
    contract["bbox"] = bbox_xyxy


def compute_waterfront_y_bounds(
    vp_y: float,
    has_locked_ridgeline: bool = False,
) -> Tuple[float, float, float]:
    """
    單一真實來源：依實測消失點 vp_y 計算水岸填海模式之 (sky_bottom_y, ridge_y, water_y)，
    供 _build_perspective_aligned_polygon 與 _sanitize_and_enrich_plan 共用。
    """
    clamped_vp_y = max(VP_Y_MIN_CLAMP, min(VP_Y_MAX_CLAMP, float(vp_y)))
    water_y = round(
        max(
            WATERFRONT_WATER_Y_TOP - MIN_RATIO_SPAN,
            min(ROAD_TOP_Y_MAX_CLAMP, clamped_vp_y),
        ),
        RATIO_ROUND_DIGITS,
    )
    ridge_y = round(
        max(
            WATERFRONT_SKY_Y_BOTTOM + MIN_RATIO_SPAN,
            water_y - WATERFRONT_RIDGE_VERTICAL_SPAN,
        ),
        RATIO_ROUND_DIGITS,
    )
    sky_bottom_y = (
        round(
            max(
                WATERFRONT_SKY_MIN_Y_BOTTOM,
                ridge_y - WATERFRONT_RIDGELINE_BAND_SPAN,
            ),
            RATIO_ROUND_DIGITS,
        )
        if has_locked_ridgeline
        else ridge_y
    )
    return sky_bottom_y, ridge_y, water_y


def _build_perspective_aligned_polygon(
    topo_zone: str,
    vertical_policy: str,
    enforce_sky_truncation: bool,
    sky_cutoff_y: float,
    vp_x: float,
    vp_y: float,
    road_top_y: float,
    box_ratios: Dict[str, float],
    has_locked_ridgeline: bool = False,
    perspective_policy: str = "",
    surface_topo_policy: str = "",
) -> List[List[float]]:
    """
    全地貌四模態「100% 無重疊對稱鑲嵌分區」多邊形生成器：
    結合實測消失點 (vp_x, vp_y) 動態對齊水岸填海、低層削頂、空地建築還原、開闊公園天際線與高密度都會峽谷。
    """
    xl, xr = compute_corridor_x_bounds(vp_x)
    outer_y = PERSPECTIVE_OUTER_ROOF_Y_RATIO
    road_y = road_top_y

    # 模態 A：填海地貌還原海域/船塢 (DEMOLISH_TO_WATER_LEVEL) —— 共用 compute_waterfront_y_bounds 動態計算
    if vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value:
        sky_bottom_y, ridge_y, water_y = compute_waterfront_y_bounds(
            vp_y=vp_y,
            has_locked_ridgeline=has_locked_ridgeline,
        )
        if topo_zone == TopologicalZoneType.SKY_CANVAS.value:
            return [
                [RATIO_MIN, RATIO_MIN],
                [RATIO_MAX, RATIO_MIN],
                [RATIO_MAX, sky_bottom_y],
                [RATIO_MIN, sky_bottom_y],
            ]
        if topo_zone == TopologicalZoneType.LOCKED_RIDGELINE.value:
            return [
                [RATIO_MIN, sky_bottom_y],
                [RATIO_MAX, sky_bottom_y],
                [RATIO_MAX, ridge_y],
                [RATIO_MIN, ridge_y],
            ]
        if topo_zone == TopologicalZoneType.LEFT_FACADE.value:
            return [
                [RATIO_MIN, ridge_y],
                [xl, ridge_y],
                [xl, water_y],
                [RATIO_MIN, water_y],
            ]
        if topo_zone == TopologicalZoneType.CENTRAL_BACKDROP.value:
            return [
                [xl, ridge_y],
                [xr, ridge_y],
                [xr, water_y],
                [xl, water_y],
            ]
        if topo_zone == TopologicalZoneType.RIGHT_FACADE.value:
            return [
                [xr, ridge_y],
                [RATIO_MAX, ridge_y],
                [RATIO_MAX, water_y],
                [xr, water_y],
            ]
        if topo_zone in (
            TopologicalZoneType.STREET_CORRIDOR.value,
            TopologicalZoneType.WATER_AND_DOCKYARD.value,
        ):
            return [
                [RATIO_MIN, water_y],
                [RATIO_MAX, water_y],
                [RATIO_MAX, RATIO_MAX],
                [RATIO_MIN, RATIO_MAX],
            ]

    # 模態 B：高樓降維至歷史低層唐樓街區 (TRUNCATE_TO_LOW_RISE) —— 100% 嚴格無重疊鑲嵌
    if enforce_sky_truncation:
        if topo_zone == TopologicalZoneType.SKY_CANVAS.value:
            return [
                [RATIO_MIN, RATIO_MIN],
                [RATIO_MAX, RATIO_MIN],
                [RATIO_MAX, outer_y],
                [xr, sky_cutoff_y],
                [xl, sky_cutoff_y],
                [RATIO_MIN, outer_y],
            ]
        if topo_zone == TopologicalZoneType.LEFT_FACADE.value:
            return [
                [RATIO_MIN, outer_y],
                [xl, sky_cutoff_y],
                [xl, road_y],
                [RATIO_MIN, road_y],
            ]
        if topo_zone == TopologicalZoneType.RIGHT_FACADE.value:
            return [
                [xr, sky_cutoff_y],
                [RATIO_MAX, outer_y],
                [RATIO_MAX, road_y],
                [xr, road_y],
            ]
        if topo_zone == TopologicalZoneType.CENTRAL_BACKDROP.value:
            return [
                [xl, sky_cutoff_y],
                [xr, sky_cutoff_y],
                [xr, road_y],
                [xl, road_y],
            ]
        if topo_zone == TopologicalZoneType.STREET_CORRIDOR.value:
            return [
                [RATIO_MIN, road_y],
                [RATIO_MAX, road_y],
                [RATIO_MAX, RATIO_MAX],
                [RATIO_MIN, RATIO_MAX],
            ]

    # 模態 C1：空地還原歷史建築群模式 (EXTRUDE_HISTORICAL_MASS) —— 專屬中景建築拉升包絡與上方淨空
    if vertical_policy == VerticalMassPolicy.EXTRUDE_HISTORICAL_MASS.value:
        extrude_roof_y = round(
            max(
                EXTRUDE_ROOF_MIN_Y_RATIO,
                min(sky_cutoff_y, road_y - MIN_FACADE_VERTICAL_SPAN),
            ),
            RATIO_ROUND_DIGITS,
        )
        if topo_zone == TopologicalZoneType.SKY_CANVAS.value:
            return [
                [RATIO_MIN, RATIO_MIN],
                [RATIO_MAX, RATIO_MIN],
                [RATIO_MAX, extrude_roof_y],
                [RATIO_MIN, extrude_roof_y],
            ]
        if topo_zone == TopologicalZoneType.LEFT_FACADE.value:
            return [
                [RATIO_MIN, extrude_roof_y],
                [xl, extrude_roof_y],
                [xl, road_y],
                [RATIO_MIN, road_y],
            ]
        if topo_zone == TopologicalZoneType.CENTRAL_BACKDROP.value:
            return [
                [xl, extrude_roof_y],
                [xr, extrude_roof_y],
                [xr, road_y],
                [xl, road_y],
            ]
        if topo_zone == TopologicalZoneType.RIGHT_FACADE.value:
            return [
                [xr, extrude_roof_y],
                [RATIO_MAX, extrude_roof_y],
                [RATIO_MAX, road_y],
                [xr, road_y],
            ]
        if topo_zone == TopologicalZoneType.STREET_CORRIDOR.value:
            return [
                [RATIO_MIN, road_y],
                [RATIO_MAX, road_y],
                [RATIO_MAX, RATIO_MAX],
                [RATIO_MIN, RATIO_MAX],
            ]

    # 模態 C2：開闊公園／天際線模式 (KEEP_CANYON_MASS + ALIGN_LANDMARK_VIEWPOINT 或非廣告峽谷)
    # 保留左右與中央上方開闊天空，不將兩側天空錯劃為高樓立面，亦不硬套時代廣場窄楔尖塔
    is_open_skyline_mode = (
        perspective_policy == PerspectivePolicy.ALIGN_LANDMARK_VIEWPOINT.value
        or surface_topo_policy
        != SurfaceTopoPolicy.RESTYLE_BILLBOARDS_FACADE.value
    )
    if is_open_skyline_mode:
        skyline_top_y = round(
            max(
                OPEN_SKYLINE_MIN_TOP_Y_RATIO,
                min(CANYON_SKY_SIDE_Y_BOTTOM, road_y - MIN_FACADE_VERTICAL_SPAN),
            ),
            RATIO_ROUND_DIGITS,
        )
        if topo_zone == TopologicalZoneType.SKY_CANVAS.value:
            return [
                [RATIO_MIN, RATIO_MIN],
                [RATIO_MAX, RATIO_MIN],
                [RATIO_MAX, skyline_top_y],
                [RATIO_MIN, skyline_top_y],
            ]
        if topo_zone == TopologicalZoneType.LEFT_FACADE.value:
            return [
                [RATIO_MIN, skyline_top_y],
                [xl, skyline_top_y],
                [xl, road_y],
                [RATIO_MIN, road_y],
            ]
        if topo_zone == TopologicalZoneType.CENTRAL_BACKDROP.value:
            return [
                [xl, skyline_top_y],
                [xr, skyline_top_y],
                [xr, road_y],
                [xl, road_y],
            ]
        if topo_zone == TopologicalZoneType.RIGHT_FACADE.value:
            return [
                [xr, skyline_top_y],
                [RATIO_MAX, skyline_top_y],
                [RATIO_MAX, road_y],
                [xr, road_y],
            ]
        if topo_zone == TopologicalZoneType.STREET_CORRIDOR.value:
            return [
                [RATIO_MIN, road_y],
                [RATIO_MAX, road_y],
                [RATIO_MAX, RATIO_MAX],
                [RATIO_MIN, RATIO_MAX],
            ]

    # 模態 C3：高密度商業都會峽谷模式 (KEEP_CANYON_MASS + RESTYLE_BILLBOARDS_FACADE)
    mid_x = round(MIDPOINT_FACTOR * (xl + xr), RATIO_ROUND_DIGITS)
    c_l = round(
        max(xl + MIN_RATIO_SPAN, mid_x - CANYON_TOWER_HALF_SPAN_X),
        RATIO_ROUND_DIGITS,
    )
    c_r = round(
        min(xr - MIN_RATIO_SPAN, mid_x + CANYON_TOWER_HALF_SPAN_X),
        RATIO_ROUND_DIGITS,
    )

    if topo_zone == TopologicalZoneType.SKY_CANVAS.value:
        return [
            [xl, RATIO_MIN],
            [xr, RATIO_MIN],
            [xr, CANYON_SKY_SIDE_Y_BOTTOM],
            [c_r, CANYON_SKY_SIDE_Y_BOTTOM],
            [c_r, CANYON_CENTRAL_Y_TOP],
            [c_l, CANYON_CENTRAL_Y_TOP],
            [c_l, CANYON_SKY_SIDE_Y_BOTTOM],
            [xl, CANYON_SKY_SIDE_Y_BOTTOM],
        ]
    if topo_zone == TopologicalZoneType.LEFT_FACADE.value:
        return [
            [RATIO_MIN, RATIO_MIN],
            [xl, RATIO_MIN],
            [xl, road_y],
            [RATIO_MIN, road_y],
        ]
    if topo_zone == TopologicalZoneType.RIGHT_FACADE.value:
        return [
            [xr, RATIO_MIN],
            [RATIO_MAX, RATIO_MIN],
            [RATIO_MAX, road_y],
            [xr, road_y],
        ]
    if topo_zone == TopologicalZoneType.CENTRAL_BACKDROP.value:
        return [
            [xl, CANYON_SKY_SIDE_Y_BOTTOM],
            [c_l, CANYON_SKY_SIDE_Y_BOTTOM],
            [c_l, CANYON_CENTRAL_Y_TOP],
            [c_r, CANYON_CENTRAL_Y_TOP],
            [c_r, CANYON_SKY_SIDE_Y_BOTTOM],
            [xr, CANYON_SKY_SIDE_Y_BOTTOM],
            [xr, road_y],
            [xl, road_y],
        ]
    if topo_zone == TopologicalZoneType.STREET_CORRIDOR.value:
        return [
            [RATIO_MIN, road_y],
            [RATIO_MAX, road_y],
            [RATIO_MAX, RATIO_MAX],
            [RATIO_MIN, RATIO_MAX],
        ]

    x1, y1 = box_ratios["x_min_ratio"], box_ratios["y_min_ratio"]
    x2, y2 = box_ratios["x_max_ratio"], box_ratios["y_max_ratio"]
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _extract_structured_entity_features(
    evidence_card: Dict[str, Any],
    input_is_daylight: bool,
) -> Tuple[str, str, str, str]:
    """
    由證據卡提取並清洗正交三實體槽 (建築 / 載具 / 行人) 與向後相容街道描述。
    若清洗後任一實體槽變為空字串，自動回退至對應地貌證據卡之預設核心實體詞，確保非空保底。
    """
    ref_id = str(evidence_card.get("evidence_ref_id", "")).strip()
    req_policy = evidence_card.get("required_policy_matrix", {})
    vertical_policy = (
        str(req_policy.get("vertical_mass_policy", "")).strip()
        if isinstance(req_policy, dict)
        else ""
    )
    fallback_card = next(
        (
            card
            for card in DEFAULT_PHASE1_EVIDENCE_CARDS
            if card.get("evidence_ref_id") == ref_id
        ),
        None,
    )
    if (
        fallback_card is None
        and vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
    ):
        fallback_card = next(
            (
                card
                for card in DEFAULT_PHASE1_EVIDENCE_CARDS
                if card.get("evidence_ref_id")
                == "EVID_HK_WATERFRONT_RECLAMATION_01"
            ),
            None,
        )

    default_arch = (
        str(fallback_card.get("verified_architectural_features", "")).strip()
        if fallback_card
        else "historical regional vernacular buildings with period shopfronts and signage"
    )
    default_vehicle = (
        str(fallback_card.get("verified_vehicle_features", "")).strip()
        if fallback_card
        else "historical street surface with authentic period vehicles"
    )
    default_pedestrian = (
        str(fallback_card.get("verified_pedestrian_features", "")).strip()
        if fallback_card
        else "local pedestrians in authentic period attire"
    )

    arch_feat = _strip_haze_and_degrading_terms(
        str(evidence_card.get("verified_architectural_features", "")),
        enforce_daylight=input_is_daylight,
    )
    if not arch_feat:
        logger.warning(
            f"⚠️ [三實體槽非空保底] 證據卡 {ref_id or 'UNKNOWN'} 建築實體槽清洗後為空，回退至預設核心建築詞。"
        )
        arch_feat = default_arch

    vehicle_feat = _strip_haze_and_degrading_terms(
        str(evidence_card.get("verified_vehicle_features", "")),
        enforce_daylight=input_is_daylight,
    )
    if not vehicle_feat:
        logger.warning(
            f"⚠️ [三實體槽非空保底] 證據卡 {ref_id or 'UNKNOWN'} 載具實體槽清洗後為空，回退至預設核心載具詞。"
        )
        vehicle_feat = default_vehicle

    pedestrian_feat = _strip_haze_and_degrading_terms(
        str(evidence_card.get("verified_pedestrian_features", "")),
        enforce_daylight=input_is_daylight,
    )
    if not pedestrian_feat:
        logger.warning(
            f"⚠️ [三實體槽非空保底] 證據卡 {ref_id or 'UNKNOWN'} 行人實體槽清洗後為空，回退至預設核心行人詞。"
        )
        pedestrian_feat = default_pedestrian

    street_feat = ", ".join(
        part for part in (vehicle_feat, pedestrian_feat) if part
    )
    return arch_feat, vehicle_feat, pedestrian_feat, street_feat


def _build_zone_positive_prompt(
    topo_zone: str,
    evidence_card: Dict[str, Any],
    input_is_daylight: bool,
) -> str:
    arch_feat, _, _, street_feat = _extract_structured_entity_features(
        evidence_card, input_is_daylight
    )
    if topo_zone in (
        TopologicalZoneType.STREET_CORRIDOR.value,
        TopologicalZoneType.WATER_AND_DOCKYARD.value,
    ):
        return street_feat
    if topo_zone == TopologicalZoneType.SKY_CANVAS.value:
        return "clear natural daylight blue sky, realistic atmospheric horizon"
    if topo_zone == TopologicalZoneType.LOCKED_RIDGELINE.value:
        return "natural green mountain ridgeline under daylight sky"
    return arch_feat


def _sanitize_and_enrich_plan(
    plan_dict: Dict[str, Any],
    year: str,
    location: str,
    evidence_context: Dict[str, Any],
) -> Dict[str, Any]:
    safe_year = re.sub(r"[^a-zA-Z0-9]", "", str(year)) or "ERA"
    plan_id = f"PLAN_{safe_year}_{uuid.uuid4().hex[:PLAN_ID_HEX_LEN].upper()}"
    plan_dict["plan_id"] = plan_id
    plan_dict["schema_version"] = PLAN_SCHEMA_VERSION

    evidence_card = evidence_context["evidence_card"]
    grounding_mode = evidence_card.get(
        "grounding_mode", "DIRECT_ARCHIVAL_EVIDENCE"
    )
    evidence_ref_id = evidence_card.get("evidence_ref_id", "EVID_DEFAULT_01")
    max_hist_stories = _safe_int(
        evidence_card.get("max_historical_stories"),
        DEFAULT_LOW_RISE_MAX_STORIES,
    )
    raw_input_is_daylight = evidence_context.get("input_is_daylight")
    if raw_input_is_daylight is None:
        err_msg = _sanitize_sensitive_log_text(
            "輸入原圖無法解碼或影像格式損毀，無法產生重建規劃契約"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INPUT_IMAGE",
                "error_level": "CONTENT_REJECT",
                "message": err_msg,
            },
        )
    input_is_daylight = bool(raw_input_is_daylight)
    raw_palette = evidence_card.get("verified_color_palette_prompt", "")
    color_palette_prompt = _strip_haze_and_degrading_terms(
        raw_palette, enforce_daylight=input_is_daylight
    )
    arch_feat, vehicle_feat, pedestrian_feat, street_feat = (
        _extract_structured_entity_features(evidence_card, input_is_daylight)
    )
    is_proxy_mode = grounding_mode == "SPATIAL_TEMPORAL_PROXY"

    plan_dict["evidence_ref_id"] = evidence_ref_id
    plan_dict["grounding_mode"] = grounding_mode
    plan_dict["max_historical_stories"] = max_hist_stories
    plan_dict["verified_color_palette_prompt"] = color_palette_prompt
    plan_dict["verified_architectural_features"] = arch_feat
    plan_dict["verified_vehicle_features"] = vehicle_feat
    plan_dict["verified_pedestrian_features"] = pedestrian_feat
    plan_dict["verified_street_features"] = street_feat
    plan_dict["archive_source_title"] = evidence_card.get(
        "archive_source_title", ""
    )
    plan_dict["sample_dir_indexed"] = evidence_context.get("sample_dir", "")
    plan_dict["reference_image_path"] = evidence_context.get(
        "reference_image_path"
    )
    plan_dict["reference_match_score"] = evidence_context.get(
        "reference_match_score", ZERO_COUNT
    )
    plan_dict["reference_is_monochrome"] = evidence_context.get(
        "reference_is_monochrome", False
    )
    plan_dict["input_is_daylight"] = input_is_daylight
    plan_dict["input_luma"] = evidence_context.get("input_luma")
    plan_dict["ipadapter_weight"] = _safe_float(
        evidence_card.get("ipadapter_weight"), DEFAULT_IPADAPTER_WEIGHT
    )
    plan_dict["ipadapter_end_at"] = _safe_float(
        evidence_card.get("ipadapter_end_at"), DEFAULT_IPADAPTER_END_AT
    )

    vis_arch = plan_dict.get("visual_archetype", {})
    if isinstance(vis_arch, dict):
        vis_arch["architectural_prompt"] = _strip_haze_and_degrading_terms(
            f"{color_palette_prompt}, {arch_feat}",
            enforce_daylight=input_is_daylight,
        )

    req_policy = evidence_card.get("required_policy_matrix")
    if isinstance(req_policy, dict) and len(req_policy) == MIN_POLICY_MATRIX_KEYS:
        raw_policy_matrix = dict(req_policy)
    else:
        raw_policy_matrix = plan_dict.get("policy_matrix", {})
        if not isinstance(raw_policy_matrix, dict):
            raw_policy_matrix = {}

    valid_perspectives = {e.value for e in PerspectivePolicy}
    valid_verticals = {e.value for e in VerticalMassPolicy}
    valid_surfaces = {e.value for e in SurfaceTopoPolicy}
    valid_backdrops = {e.value for e in BackdropSkyPolicy}

    raw_p = str(raw_policy_matrix.get("perspective_policy", "")).strip().upper()
    raw_v = str(raw_policy_matrix.get("vertical_mass_policy", "")).strip().upper()
    raw_s = str(raw_policy_matrix.get("surface_topo_policy", "")).strip().upper()
    raw_b = str(raw_policy_matrix.get("backdrop_sky_policy", "")).strip().upper()

    perspective_policy = (
        raw_p
        if raw_p in valid_perspectives
        else PerspectivePolicy.LOCK_STREET_CORRIDOR.value
    )
    vertical_policy = (
        raw_v
        if raw_v in valid_verticals
        else VerticalMassPolicy.TRUNCATE_TO_LOW_RISE.value
    )
    surface_topo_policy = (
        raw_s
        if raw_s in valid_surfaces
        else SurfaceTopoPolicy.VERNACULAR_FACADE_SIGNAGE.value
    )
    backdrop_policy = (
        raw_b
        if raw_b in valid_backdrops
        else BackdropSkyPolicy.RELEASE_UPPER_SKY.value
    )
    if (
        raw_p != perspective_policy
        or raw_v != vertical_policy
        or raw_s != surface_topo_policy
        or raw_b != backdrop_policy
    ):
        logger.warning(
            f"⚠️ [Stage 1 政策枚舉正規化] 偵測到非預期 policy_matrix 值 "
            f"({raw_policy_matrix})，已安全回退為合法枚舉。"
        )
    policy_matrix = {
        "perspective_policy": perspective_policy,
        "vertical_mass_policy": vertical_policy,
        "surface_topo_policy": surface_topo_policy,
        "backdrop_sky_policy": backdrop_policy,
    }
    plan_dict["policy_matrix"] = policy_matrix

    enforce_sky_truncation = (
        backdrop_policy == BackdropSkyPolicy.RELEASE_UPPER_SKY.value
        or vertical_policy == VerticalMassPolicy.TRUNCATE_TO_LOW_RISE.value
    )
    is_waterfront_lock_mode = (
        vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
        and backdrop_policy == BackdropSkyPolicy.LOCK_MOUNTAIN_RIDGELINE.value
    )

    geo = plan_dict.get("geography_profile", {})
    if not isinstance(geo, dict):
        geo = {}
    vp_x = max(
        VP_X_MIN_CLAMP,
        min(
            VP_X_MAX_CLAMP,
            _normalize_ratio(
                geo.get("vanishing_point_x_ratio", DEFAULT_VANISHING_POINT_X),
                DEFAULT_VANISHING_POINT_X,
            ),
        ),
    )
    vp_y = max(
        VP_Y_MIN_CLAMP,
        min(
            VP_Y_MAX_CLAMP,
            _normalize_ratio(
                geo.get("vanishing_point_y_ratio", DEFAULT_VANISHING_POINT_Y),
                DEFAULT_VANISHING_POINT_Y,
            ),
        ),
    )
    card_hw_ratio = _safe_float(
        evidence_card.get("height_to_street_width_ratio"),
        DEFAULT_HISTORICAL_CEILING_RATIO,
    )
    max_arch_h = (
        min(LOW_RISE_MAX_HEIGHT_CAP, card_hw_ratio)
        if enforce_sky_truncation
        else (
            card_hw_ratio
            if vertical_policy
            == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
            else max(CANYON_MIN_ARCH_HEIGHT_RATIO, card_hw_ratio)
        )
    )

    _, waterfront_ridge_y, waterfront_water_y = compute_waterfront_y_bounds(
        vp_y=vp_y,
        has_locked_ridgeline=is_waterfront_lock_mode,
    )
    sky_cutoff_y_ratio = (
        round(
            max(MIN_SKY_CUTOFF_Y_RATIO, RATIO_MAX - max_arch_h),
            RATIO_ROUND_DIGITS,
        )
        if enforce_sky_truncation
        else (
            waterfront_ridge_y
            if vertical_policy
            == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
            else CANYON_SKY_SIDE_Y_BOTTOM
        )
    )
    road_top_y_ratio = (
        waterfront_water_y
        if vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
        else compute_road_top_y_ratio(vp_y, sky_cutoff_y_ratio)
    )
    realistic_min_sky = (
        round(
            min(
                MAX_REQUIRED_SKY_VISIBILITY_CAP,
                max(
                    MIN_SKY_VISIBILITY_RATIO,
                    sky_cutoff_y_ratio * PERSPECTIVE_SKY_AREA_DISCOUNT,
                ),
            ),
            RATIO_ROUND_DIGITS,
        )
        if enforce_sky_truncation
        else CANYON_MIN_SKY_VISIBILITY_RATIO
    )
    geo["vanishing_point_x_ratio"] = vp_x
    geo["vanishing_point_y_ratio"] = vp_y
    geo["road_top_y_ratio"] = road_top_y_ratio
    geo["max_architecture_height_ratio"] = max_arch_h
    geo["outer_wing_max_height_ratio"] = (
        round(RATIO_MAX - PERSPECTIVE_OUTER_ROOF_Y_RATIO, RATIO_ROUND_DIGITS)
        if enforce_sky_truncation
        else RATIO_MAX
    )
    geo["min_sky_visibility_ratio"] = realistic_min_sky
    plan_dict["geography_profile"] = geo

    landmarks = plan_dict.get("conjugate_landmarks", [])
    if not isinstance(landmarks, list) or len(landmarks) == ZERO_COUNT:
        landmarks = [
            {
                "landmark_id": "anchor_corridor_vp",
                "landmark_description": "Primary street corridor perspective vanishing point",
                "x_ratio": vp_x,
                "y_ratio": vp_y,
                "cross_era_stability_confidence": DEFAULT_LOCKED_ZONE_CONFIDENCE,
            }
        ]
    plan_dict["conjugate_landmarks"] = landmarks
    primary_anchor_id = landmarks[FIRST_ITEM_INDEX].get(
        "landmark_id", "anchor_corridor_vp"
    )

    contracts = plan_dict.get("region_contracts", [])
    sanitized_contracts: List[Dict[str, Any]] = []
    seen_zones: Set[str] = set()

    for contract in contracts:
        if not isinstance(contract, dict):
            continue

        sem_cls = str(contract.get("semantic_class", "structure"))
        raw_rid = str(contract.get("region_id", ""))
        raw_rel = str(contract.get("relative_topology_relation", ""))
        topo_zone = _normalize_topological_zone(
            raw_zone=contract.get("topological_zone"),
            sem_cls=sem_cls,
            region_id=raw_rid,
            rel_relation=raw_rel,
        )

        if (
            topo_zone == TopologicalZoneType.WATER_AND_DOCKYARD.value
            and TopologicalZoneType.STREET_CORRIDOR.value in seen_zones
        ):
            continue
        if (
            topo_zone == TopologicalZoneType.STREET_CORRIDOR.value
            and TopologicalZoneType.WATER_AND_DOCKYARD.value in seen_zones
        ):
            continue
        if topo_zone in seen_zones:
            continue
        seen_zones.add(topo_zone)

        contract["topological_zone"] = topo_zone
        contract["region_id"] = f"reg_{topo_zone.lower()}"
        contract["semantic_class"] = CANONICAL_ZONE_SEMANTIC_CLASS.get(
            topo_zone, topo_zone.lower()
        )
        contract["layer_index"] = CANONICAL_ZONE_LAYER_INDEX.get(
            topo_zone, LAYER_INDEX_MESO_STRUCTURE
        )

        raw_box = _sanitize_box_ratios(
            contract.get("x_min_ratio", RATIO_MIN),
            contract.get("y_min_ratio", RATIO_MIN),
            contract.get("x_max_ratio", RATIO_MAX),
            contract.get("y_max_ratio", RATIO_MAX),
        )
        aligned_poly = _build_perspective_aligned_polygon(
            topo_zone=topo_zone,
            vertical_policy=vertical_policy,
            enforce_sky_truncation=enforce_sky_truncation,
            sky_cutoff_y=sky_cutoff_y_ratio,
            vp_x=vp_x,
            vp_y=vp_y,
            road_top_y=road_top_y_ratio,
            box_ratios=raw_box,
            has_locked_ridgeline=is_waterfront_lock_mode,
            perspective_policy=perspective_policy,
            surface_topo_policy=surface_topo_policy,
        )
        _apply_polygon_and_sync_fields(contract, aligned_poly)

        contract["regional_positive_prompt"] = _build_zone_positive_prompt(
            topo_zone=topo_zone,
            evidence_card=evidence_card,
            input_is_daylight=input_is_daylight,
        )
        contract["regional_negative_prompt"] = DEFAULT_ZONE_NEGATIVE_PROMPTS.get(
            topo_zone,
            DEFAULT_ZONE_NEGATIVE_PROMPTS[
                TopologicalZoneType.CENTRAL_BACKDROP.value
            ],
        )

        (
            change_op,
            substrate,
            act_type,
            mask_mode,
            ctrl_rep,
            post_rule,
        ) = _derive_operator_and_substrate(
            topo_zone=topo_zone,
            raw_operator=contract.get("change_operator"),
            vertical_policy=vertical_policy,
            backdrop_policy=backdrop_policy,
            evidence_card=evidence_card,
        )

        contract["change_operator"] = change_op
        contract["target_substrate"] = substrate
        contract["anchor_landmark_id"] = (
            contract.get("anchor_landmark_id") or primary_anchor_id
        )
        contract["relative_topology_relation"] = f"{change_op}_{topo_zone}"
        contract["evidence_ref_id"] = evidence_ref_id
        contract["uncertainty_flag"] = bool(
            contract.get("uncertainty_flag", False) or is_proxy_mode
        )
        contract["uncertainty_reason"] = (
            "SPATIAL_TEMPORAL_NEIGHBOR_PROXY"
            if contract["uncertainty_flag"]
            else "VERIFIED_BY_ARCHIVE_CARD"
        )
        contract["action_type"] = act_type
        contract["inpaint_mask_mode"] = mask_mode
        contract["control_representation"] = ctrl_rep
        contract["post_composite_rule"] = post_rule
        contract["generator_inputs"] = {
            "inpaint_mask_mode": mask_mode,
            "control_representations": [ctrl_rep],
            "post_composite_rule": post_rule,
        }

        conf = _safe_float(
            contract.get("confidence"), DEFAULT_CONTRACT_CONFIDENCE
        )
        if is_proxy_mode:
            conf = min(PROXY_MODE_CONFIDENCE_CAP, conf)
        contract["confidence"] = max(RATIO_MIN, min(RATIO_MAX, conf))
        contract["requires_human_confirmation"] = (
            contract["uncertainty_flag"]
            or contract["confidence"] < HUMAN_CONFIRM_CONFIDENCE_THRESHOLD
        )

        sanitized_contracts.append(contract)

    card_zones = list(evidence_card.get("operator_mapping_rules", {}).keys())
    if card_zones:
        required_zones = list(card_zones)
    elif vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value:
        required_zones = [
            TopologicalZoneType.SKY_CANVAS.value,
            TopologicalZoneType.LEFT_FACADE.value,
            TopologicalZoneType.CENTRAL_BACKDROP.value,
            TopologicalZoneType.RIGHT_FACADE.value,
            TopologicalZoneType.WATER_AND_DOCKYARD.value,
        ]
    else:
        required_zones = list(DEFAULT_STREET_FIVE_ZONES)
    if (
        is_waterfront_lock_mode
        and TopologicalZoneType.LOCKED_RIDGELINE.value not in required_zones
    ):
        required_zones.append(TopologicalZoneType.LOCKED_RIDGELINE.value)

    for req_z in required_zones:
        if req_z in seen_zones:
            continue
        if (
            req_z == TopologicalZoneType.STREET_CORRIDOR.value
            and TopologicalZoneType.WATER_AND_DOCKYARD.value in seen_zones
        ):
            continue
        if (
            req_z == TopologicalZoneType.WATER_AND_DOCKYARD.value
            and TopologicalZoneType.STREET_CORRIDOR.value in seen_zones
        ):
            continue
        seen_zones.add(req_z)

        (
            c_op,
            c_sub,
            c_act,
            c_mask,
            c_ctrl,
            c_post,
        ) = _derive_operator_and_substrate(
            topo_zone=req_z,
            raw_operator=None,
            vertical_policy=vertical_policy,
            backdrop_policy=backdrop_policy,
            evidence_card=evidence_card,
        )
        auto_contract: Dict[str, Any] = {
            "region_id": f"reg_{req_z.lower()}",
            "layer_index": CANONICAL_ZONE_LAYER_INDEX.get(
                req_z, LAYER_INDEX_MESO_STRUCTURE
            ),
            "topological_zone": req_z,
            "change_operator": c_op,
            "target_substrate": c_sub,
            "anchor_landmark_id": primary_anchor_id,
            "relative_topology_relation": f"{c_op}_{req_z}",
            "evidence_ref_id": evidence_ref_id,
            "uncertainty_flag": is_proxy_mode,
            "uncertainty_reason": (
                "SPATIAL_TEMPORAL_NEIGHBOR_PROXY"
                if is_proxy_mode
                else "VERIFIED_BY_ARCHIVE_CARD"
            ),
            "semantic_class": CANONICAL_ZONE_SEMANTIC_CLASS.get(
                req_z, req_z.lower()
            ),
            "action_type": c_act,
            "historical_evidence_source": evidence_card.get(
                "archive_source_title", ""
            ),
            "regional_positive_prompt": _build_zone_positive_prompt(
                topo_zone=req_z,
                evidence_card=evidence_card,
                input_is_daylight=input_is_daylight,
            ),
            "regional_negative_prompt": DEFAULT_ZONE_NEGATIVE_PROMPTS.get(
                req_z,
                DEFAULT_ZONE_NEGATIVE_PROMPTS[
                    TopologicalZoneType.CENTRAL_BACKDROP.value
                ],
            ),
            "confidence": (
                min(PROXY_MODE_CONFIDENCE_CAP, DEFAULT_CONTRACT_CONFIDENCE)
                if is_proxy_mode
                else DEFAULT_CONTRACT_CONFIDENCE
            ),
            "requires_human_confirmation": (
                is_proxy_mode
                or DEFAULT_CONTRACT_CONFIDENCE
                < HUMAN_CONFIRM_CONFIDENCE_THRESHOLD
            ),
            "inpaint_mask_mode": c_mask,
            "control_representation": c_ctrl,
            "post_composite_rule": c_post,
            "generator_inputs": {
                "inpaint_mask_mode": c_mask,
                "control_representations": [c_ctrl],
                "post_composite_rule": c_post,
            },
        }
        auto_poly = _build_perspective_aligned_polygon(
            topo_zone=req_z,
            vertical_policy=vertical_policy,
            enforce_sky_truncation=enforce_sky_truncation,
            sky_cutoff_y=sky_cutoff_y_ratio,
            vp_x=vp_x,
            vp_y=vp_y,
            road_top_y=road_top_y_ratio,
            box_ratios=_sanitize_box_ratios(
                RATIO_MIN, RATIO_MIN, RATIO_MAX, RATIO_MAX
            ),
            has_locked_ridgeline=is_waterfront_lock_mode,
            perspective_policy=perspective_policy,
            surface_topo_policy=surface_topo_policy,
        )
        _apply_polygon_and_sync_fields(auto_contract, auto_poly)
        sanitized_contracts.append(auto_contract)

    sanitized_contracts.sort(key=lambda c: c["layer_index"])
    plan_dict["region_contracts"] = sanitized_contracts

    protected_zones = []
    for c in sanitized_contracts:
        if c.get("change_operator") == SceneChangeOperator.KEEP.value:
            protected_zones.append(
                {
                    "category": c.get("semantic_class", "LOCKED_LANDMARK"),
                    "confidence": c.get(
                        "confidence", DEFAULT_LOCKED_ZONE_CONFIDENCE
                    ),
                    "bbox": c["bbox"],
                }
            )
    plan_dict["protected_zones"] = protected_zones
    return plan_dict


async def _call_gemini_with_fallback(
    contents: List[Any],
    system_instruction: str,
    response_schema: Any,
    temperature: float,
    task_label: str,
    prefer_strong_auditor: bool = False,
) -> Optional[Dict[str, Any]]:
    if not client:
        logger.error(f"🚨 [{task_label}] Gemini Client 未初始化。")
        return None

    with _MODEL_QUEUE_LOCK:
        queue_snapshot = list(CANDIDATE_MODELS_QUEUE)
        dead_snapshot = set(DEAD_MODELS_BLACKLIST)
    raw_queue = (
        queue_snapshot
        if queue_snapshot
        else await get_candidate_models(client)
    )
    candidate_models = [
        m for m in raw_queue if m and m not in dead_snapshot
    ]
    if not candidate_models:
        candidate_models = list(FALLBACK_GEMINI_MODELS)

    if prefer_strong_auditor:
        candidate_models.sort(
            key=lambda m: (
                MODEL_PRIORITY_LITE if "lite" in m else MODEL_PRIORITY_PRIMARY
            )
        )
    elif ACTIVE_MODEL and ACTIVE_MODEL not in dead_snapshot:
        if ACTIVE_MODEL in candidate_models:
            candidate_models.remove(ACTIVE_MODEL)
        candidate_models.insert(FIRST_ITEM_INDEX, ACTIVE_MODEL)

    last_error = None
    for model_name in candidate_models:
        try:
            logger.info(f"🧠 [{task_label}] 執行非同步模型: {model_name}")
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=temperature,
                    ),
                ),
                timeout=GEMINI_REQUEST_TIMEOUT_SEC,
            )
            if (
                not response
                or not getattr(response, "text", None)
                or not str(response.text).strip()
            ):
                raise ValueError(
                    f"[{task_label}] 模型 {model_name} 回傳空內容或遭安全攔截"
                )
            raw_text = _clean_json_markdown(response.text)
            parsed_data = json.loads(raw_text)
            if response_schema is not None:
                if hasattr(response_schema, "model_validate"):
                    validated = response_schema.model_validate(parsed_data)
                    return validated.model_dump()
                if hasattr(response_schema, "parse_obj"):
                    validated = response_schema.parse_obj(parsed_data)
                    return validated.dict()
            return parsed_data
        except Exception as e:
            safe_err_str = _sanitize_sensitive_log_text(e)
            last_error = safe_err_str
            if "404" in safe_err_str or "NOT_FOUND" in safe_err_str:
                with _MODEL_QUEUE_LOCK:
                    DEAD_MODELS_BLACKLIST.add(model_name)
                    if model_name in CANDIDATE_MODELS_QUEUE:
                        CANDIDATE_MODELS_QUEUE.remove(model_name)
                logger.warning(
                    f"🚫 [{task_label}] 模型 {model_name} 回傳 404，已永久移出候選佇列。"
                )
            else:
                logger.warning(
                    f"⚠️ [{task_label}] 模型 {model_name} 執行異常，切換下一候選模型: {safe_err_str}"
                )

    logger.error(
        f"❌ [{task_label}] 所有候選模型均失敗，最後錯誤: {_sanitize_sensitive_log_text(last_error)}"
    )
    return None


# ==============================================================================
# 7. 核心接口一：Stage 1 歷史證據驅動之跨年代場景變化圖規劃器
# ==============================================================================
async def plan_historical_reconstruction(
    image_bytes: bytes, year: str, location: str
) -> Dict[str, Any]:
    evidence_context = retrieve_historical_evidence_context(
        location=location, year=year, input_image_bytes=image_bytes
    )
    evidence_card = evidence_context["evidence_card"]
    ref_img_bytes = evidence_context.get("reference_image_bytes")
    ref_is_mono = evidence_context.get("reference_is_monochrome", False)
    raw_input_is_daylight = evidence_context.get("input_is_daylight")
    if raw_input_is_daylight is None:
        err_msg = _sanitize_sensitive_log_text(
            "輸入原圖無法解碼或影像格式損毀，無法進行 Stage 1 明度與地貌分析"
        )
        logger.error(
            f"🚨 [Stage 1 原圖解碼失敗攔截] HTTP {HTTP_STATUS_UNPROCESSABLE_ENTITY} | {err_msg}"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INPUT_IMAGE",
                "error_level": "CONTENT_REJECT",
                "message": err_msg,
            },
        )
    input_is_daylight = bool(raw_input_is_daylight)

    mime_type = _detect_mime_type(image_bytes)
    contents_list: List[Any] = [
        types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    ]
    if ref_img_bytes is not None:
        ref_mime = _detect_mime_type(ref_img_bytes)
        contents_list.append(
            types.Part.from_bytes(data=ref_img_bytes, mime_type=ref_mime)
        )

    mono_notice = (
        "CRITICAL COLOR DECOUPLING RULE: The attached historical reference photo is monochrome/black-and-white. "
        "Use it ONLY for structural massing and layout! You MUST specify FULL-COLOR Kodachrome descriptions!"
        if ref_is_mono
        else "Use the structural proportions and authentic vintage color palette from the attached historical reference photo."
    )
    daylight_notice = (
        "CRITICAL DAYLIGHT INVARIANCE RULE: The user's input photo is taken in BRIGHT DAYLIGHT. "
        "Even if the historical reference photo was taken at dusk or night, you MUST specify BRIGHT DAYTIME SUNLIGHT and NEVER output dusk, night, dark facades, or vehicle headlights!"
        if input_is_daylight
        else "Preserve the ambient lighting time-of-day of the user's input photo."
    )

    card_rule_zones = list(
        evidence_card.get("operator_mapping_rules", {}).keys()
    )
    if card_rule_zones:
        required_zones_list = card_rule_zones
    else:
        req_vert = str(
            evidence_card.get("required_policy_matrix", {}).get(
                "vertical_mass_policy", ""
            )
        ).upper()
        loc_hint_lower = (location or "").lower()
        is_waterfront_hint = (
            req_vert == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
            or any(
                kw in loc_hint_lower
                for kw in (
                    "harbour",
                    "harbor",
                    "waterfront",
                    "dockyard",
                    "seawall",
                    "pier",
                    "船塢",
                    "海旁",
                    "海濱",
                    "碼頭",
                    "填海",
                )
            )
        )
        required_zones_list = (
            [
                TopologicalZoneType.SKY_CANVAS.value,
                TopologicalZoneType.LOCKED_RIDGELINE.value,
                TopologicalZoneType.LEFT_FACADE.value,
                TopologicalZoneType.CENTRAL_BACKDROP.value,
                TopologicalZoneType.RIGHT_FACADE.value,
                TopologicalZoneType.WATER_AND_DOCKYARD.value,
            ]
            if is_waterfront_hint
            else list(DEFAULT_STREET_FIVE_ZONES)
        )

    arch_feat, vehicle_feat, pedestrian_feat, _ = (
        _extract_structured_entity_features(evidence_card, input_is_daylight)
    )

    system_instruction = f"""You are the Chief Historical Geomorphic Reconstruction Planner for a commercial Time Machine App.
Target Era: {year}. Target Location: {location}.
{mono_notice}
{daylight_notice}

MANDATORY REGION CONTRACT SCHEMA INTEGRITY RULES:
1. You MUST emit exactly ONE `RegionContractSchema` entry for EACH of these required topological zones: {json.dumps(required_zones_list)}.
2. For every entry, `region_id`, `topological_zone`, `semantic_class`, and `relative_topology_relation` MUST strictly match each other (NEVER label a building facade as `STREET_CORRIDOR`, and NEVER label a street as a facade).
3. Accurately estimate `vanishing_point_x_ratio` and `vanishing_point_y_ratio` at the true perspective vanishing point of the modern input street/harbour view.

VERIFIED HISTORICAL EVIDENCE CARD TO ENFORCE:
- Evidence Ref ID: {evidence_card['evidence_ref_id']} ({evidence_card['grounding_mode']})
- Required 4D Policy Matrix: {json.dumps(evidence_card.get('required_policy_matrix', {}))}
- Max Historical Building Stories Allowed: {evidence_card['max_historical_stories']} stories
- Verified Color Palette: {evidence_card.get('verified_color_palette_prompt', '')}
- Required 4-Operator Mapping (`change_operator`): {json.dumps(evidence_card['operator_mapping_rules'])}
- Verified Architectural Typology: {arch_feat}
- Verified Vehicles & Transport/Harbour Craft: {vehicle_feat}
- Verified Pedestrians & Period Attire: {pedestrian_feat}"""

    prompt = (
        f"Formulate the {PIPELINE_VERSION_TAG} Cross-Era Scene Change Graph for {location} in {year} "
        f"strictly grounded in Evidence ID {evidence_card['evidence_ref_id']} with all {len(required_zones_list)} required region contracts."
    )
    contents_list.append(prompt)

    plan_dict = await _call_gemini_with_fallback(
        contents=contents_list,
        system_instruction=system_instruction,
        response_schema=ReconstructionPlanResponse,
        temperature=VLM_PLANNER_TEMPERATURE,
        task_label="Stage1-Planner",
        prefer_strong_auditor=True,
    )

    if not plan_dict:
        return {
            "pass": False,
            "reason": "VLM Planner 服務無法取得有效回應，啟動安全跳過",
            "bboxes": [],
            "error_level": "SYSTEM_WARNING_SKIP",
            "raw_semantic_data": {},
        }

    plan_dict = _sanitize_and_enrich_plan(
        plan_dict, year, location, evidence_context
    )
    is_already_authentic = bool(
        plan_dict.get("already_historically_authentic", False)
    )
    error_level = "NONE" if is_already_authentic else "CONTENT_REJECT"
    plan_dict["pass_validation"] = is_already_authentic
    plan_dict["error_level"] = error_level

    legacy_bboxes = [z["bbox"] for z in plan_dict.get("protected_zones", [])]
    raw_reasoning_steps = plan_dict.get("reasoning_steps") or []
    reasoning_str = " | ".join(
        str(step) for step in raw_reasoning_steps if step is not None
    )

    op_summary = {
        c["topological_zone"]: c["change_operator"]
        for c in plan_dict.get("region_contracts", [])
    }
    logger.info(
        f"🗺️ [Stage 1 跨年代場景變化圖完成] Plan ID: {plan_dict['plan_id']} | "
        f"Evidence ID: {plan_dict.get('evidence_ref_id')} (上限={plan_dict.get('max_historical_stories')}層) | "
        f"4D Policy: {plan_dict.get('policy_matrix')} | 四算子配置: {op_summary}"
    )

    return {
        "pass": is_already_authentic,
        "reason": reasoning_str,
        "bboxes": legacy_bboxes,
        "error_level": error_level,
        "raw_semantic_data": plan_dict,
        "reference_image_path": evidence_context.get("reference_image_path"),
        "reference_image_bytes": ref_img_bytes,
        "reference_is_monochrome": ref_is_mono,
        "color_reference_bytes": evidence_context.get("color_reference_bytes"),
        "input_is_daylight": input_is_daylight,
    }


# ==============================================================================
# 8. 核心接口二：Stage 4 全地貌三圖對照盲測取證 + 嚴格寫實度與分側屋頂包絡核驗
# ==============================================================================
def _sanitize_evidence_bbox_1000(raw_xyxy: Any) -> List[int]:
    if not isinstance(raw_xyxy, list) or len(raw_xyxy) < MIN_BBOX_COORDS:
        return [ZERO_COUNT, ZERO_COUNT, LEGACY_COORD_SCALE, LEGACY_COORD_SCALE]
    x_min, y_min, x_max, y_max = raw_xyxy[:MIN_BBOX_COORDS]
    box = _sanitize_box_ratios(x_min, y_min, x_max, y_max)
    return [
        int(round(box["x_min_ratio"] * LEGACY_COORD_SCALE)),
        int(round(box["y_min_ratio"] * LEGACY_COORD_SCALE)),
        int(round(box["x_max_ratio"] * LEGACY_COORD_SCALE)),
        int(round(box["y_max_ratio"] * LEGACY_COORD_SCALE)),
    ]


def _extract_expected_zones_from_plan(
    plan_data: Optional[Dict[str, Any]],
) -> List[str]:
    zones: List[str] = []
    if isinstance(plan_data, dict):
        for contract in plan_data.get("region_contracts", []):
            if isinstance(contract, dict):
                z_name = str(contract.get("topological_zone", "")).strip().upper()
                if z_name and z_name not in zones:
                    zones.append(z_name)
    return zones if zones else list(DEFAULT_STREET_FIVE_ZONES)


async def verify_reconstruction_dual_track(
    original_image_bytes: bytes,
    generated_image_bytes: bytes,
    year: str,
    location: str,
    plan_data: Optional[Dict[str, Any]] = None,
    cv_compliance: Optional[Dict[str, Any]] = None,
    clarity_score: Optional[float] = None,
    reference_image_bytes: Optional[bytes] = None,
    historical_reference_applied: bool = False,
) -> Dict[str, Any]:
    orig_mime = _detect_mime_type(original_image_bytes)
    gen_mime = _detect_mime_type(generated_image_bytes)

    orig_part = types.Part.from_bytes(
        data=original_image_bytes, mime_type=orig_mime
    )
    gen_part = types.Part.from_bytes(
        data=generated_image_bytes, mime_type=gen_mime
    )

    contents_list: List[Any] = [orig_part]
    has_ref_image = reference_image_bytes is not None
    if historical_reference_applied and not has_ref_image:
        logger.warning(
            "⚠️ [Stage 4 零靜默欺騙攔截] 呼叫端傳入 historical_reference_applied=True，"
            "但未提供實體史料參考圖 (reference_image_bytes=None)，強制覆寫為 False。"
        )
    effective_historical_ref_applied = bool(
        historical_reference_applied and has_ref_image
    )
    if has_ref_image:
        ref_mime = _detect_mime_type(reference_image_bytes)
        ref_part = types.Part.from_bytes(
            data=reference_image_bytes, mime_type=ref_mime
        )
        contents_list.append(ref_part)
        contents_list.append(gen_part)
        image_role_desc = (
            "IMAGE 1 = Modern Input Photo (for road width, foreground crosswalk crowds, and perspective alignment).\n"
            "IMAGE 2 = Authentic Historical Reference Photo from Archive (ground truth for era architecture, stories, signage, vehicles, and pedestrian attire).\n"
            "IMAGE 3 = Candidate Generated Image to audit."
        )
        candidate_label = "Image 3"
    else:
        contents_list.append(gen_part)
        image_role_desc = (
            "IMAGE 1 = Modern Input Photo (for road width, foreground crosswalk crowds, and perspective alignment).\n"
            "IMAGE 2 = Candidate Generated Image to audit."
        )
        candidate_label = "Image 2"

    policy_matrix = (plan_data or {}).get("policy_matrix", {})
    geo_profile = (plan_data or {}).get("geography_profile", {})
    plan_id = (plan_data or {}).get(
        "plan_id", f"AUDIT_{uuid.uuid4().hex[:AUDIT_ID_HEX_LEN].upper()}"
    )
    evidence_ref_id = (plan_data or {}).get("evidence_ref_id", "EVID_DEFAULT_01")
    allowed_max_stories = _safe_int(
        (plan_data or {}).get("max_historical_stories"),
        DEFAULT_LOW_RISE_MAX_STORIES,
    )
    raw_plan_daylight = (plan_data or {}).get("input_is_daylight")
    if raw_plan_daylight is None:
        orig_luma, orig_is_daylight = _detect_daylight_illumination(
            original_image_bytes
        )
    else:
        orig_luma = (plan_data or {}).get("input_luma")
        orig_is_daylight = bool(raw_plan_daylight)
    input_is_daylight = bool(orig_is_daylight is True)

    vp_x = _safe_float(
        geo_profile.get("vanishing_point_x_ratio"), DEFAULT_VANISHING_POINT_X
    )
    corridor_xl, corridor_xr = compute_corridor_x_bounds(vp_x)

    target_max_height = _safe_float(
        geo_profile.get("max_architecture_height_ratio"),
        DEFAULT_HISTORICAL_CEILING_RATIO,
    )
    outer_wing_max_height = _safe_float(
        geo_profile.get("outer_wing_max_height_ratio"),
        round(RATIO_MAX - PERSPECTIVE_OUTER_ROOF_Y_RATIO, RATIO_ROUND_DIGITS),
    )
    target_min_sky = _safe_float(
        geo_profile.get("min_sky_visibility_ratio"), MIN_SKY_VISIBILITY_RATIO
    )

    expected_zones = _extract_expected_zones_from_plan(plan_data)
    foreground_zone = (
        TopologicalZoneType.STREET_CORRIDOR.value
        if TopologicalZoneType.STREET_CORRIDOR.value in expected_zones
        else (
            TopologicalZoneType.WATER_AND_DOCKYARD.value
            if TopologicalZoneType.WATER_AND_DOCKYARD.value in expected_zones
            else expected_zones[LAST_ITEM_INDEX]
        )
    )

    system_instruction = f"""You are a Strict Tri-Modal Forensic Visual Auditor for a Historical Time Machine App.
Target Historical Era & Location to verify: {location} in {year} (Evidence Ref: {evidence_ref_id}).
{image_role_desc}

CRITICAL BLIND FORENSIC RULES:
1. FULL-COLOR, DAYLIGHT & STRICT OPTICAL PHOTOREALISM CHECK (`visual_evidence_inventory`):
   - Inspect {candidate_label} carefully. Set `is_full_color_not_monochrome = false` ONLY IF {candidate_label} is truly black-and-white, greyscale, or monochromatic (do NOT mark vibrant multi-colored warm images as monochrome).
   - Set `daylight_illumination_preserved = false` if IMAGE 1 is daytime but {candidate_label} was turned into a dark night/dusk scene!
   - STRICT PHOTOREALISM VETO: If {candidate_label} exhibits cartoon/illustrative shading, painterly smoothing, 3D video game graphics, large untextured flat solid-color barrier walls or panels, smooth plastic-like artificial asphalt, or cartoonish flat billboard blocks, you MUST set `is_photorealistic_documentary_photo = false` and set `media_style_classification` to `CARTOON_OR_ILLUSTRATION` or `VIDEO_GAME_3D_RENDER`!
2. EXACT BBOX, STORY COUNT, VEHICLE/WATERCRAFT STRUCTURAL INTEGRITY & FOREGROUND CROWD CHECK (`visual_evidence_inventory`):
   - Measure `tallest_building_bbox_xyxy` `[x_min, y_min, x_max, y_max]` (0.0 to 1.0) and `estimated_max_building_stories` of the tallest building in {candidate_label}.
   - Set `vehicles_structurally_realistic_and_on_lanes = false` if modern 2000s/2020s vehicles remain unrewritten, if expected iconic transit vehicles (trams, buses, taxicabs) are missing on a busy main avenue, if vehicles are deformed/toy-like, if ANY vehicles are conjoined/fused/merged/double-bodied, OR if an oversized blurry foreground car roof/hood obstructs a major corner of the roadway. For waterfront reclamation (`DEMOLISH_TO_WATER_LEVEL`), evaluate this field by historical realism and structural integrity of harbour watercraft (period cargo steamships, tugboats, ferries) and absence of modern cars/highways on reclaimed water. For open park/landscape viewpoints (`ALIGN_LANDMARK_VIEWPOINT`), evaluate this field by period authenticity of vehicles on surrounding drives/pathways or absence of modern vehicles intruding onto lawns/walkways.
   - Set `pedestrians_attire_and_appearance_authentic = false` if pedestrians wear modern 21st-century clothing/backpacks, look like distorted/abstract ghost figures, OR if IMAGE 1 clearly has a bustling foreground pedestrian crosswalk/sidewalk crowd that vanished or was wiped out in {candidate_label}!
3. ALL-TERRAIN ZONE-BY-ZONE INDEPENDENT VERDICT (`zone_audits` & `modern_artifact_zones`):
   - Evaluate ALL {len(expected_zones)} active zones ({', '.join(expected_zones)}) in {candidate_label} independently against the Historical Reference and Evidence Card.
   - Whenever `track1_audit.modern_artifacts_detected` is non-empty, list ONLY the exact topological zone(s) physically containing those modern artifacts in `modern_artifact_zones` (never list clean `SKY_CANVAS`).
   - Having abundant open sky does NOT mean building heights are compliant: audit each flanking facade (`LEFT_FACADE`, `RIGHT_FACADE`, `CENTRAL_BACKDROP`) independently for height envelope, authentic storefronts, and signage without wrongly failing a clean `SKY_CANVAS`."""

    prompt = (
        f"Perform a strict forensic visual audit on {candidate_label} (Candidate for {location} in {year}) "
        f"using {'Tri-Image comparison (Modern + Historical Reference + Candidate)' if has_ref_image else 'Dual-Image comparison'}. "
        f"Output strict DualTrackQAResponse JSON covering all {len(expected_zones)} zones."
    )
    contents_list.append(prompt)

    qa_dict = await _call_gemini_with_fallback(
        contents=contents_list,
        system_instruction=system_instruction,
        response_schema=DualTrackQAResponse,
        temperature=VLM_AUDITOR_TEMPERATURE,
        task_label="Stage4-TriModalQA",
        prefer_strong_auditor=True,
    )

    if not qa_dict:
        err_msg = _sanitize_sensitive_log_text(
            "Tri-Modal QA 服務所有 Gemini 候選模型均失效，無法取得有效驗收結果"
        )
        logger.error(
            f"🚨 [Stage 4 基礎設施故障熔斷] Plan: {plan_id} | "
            f"HTTP {HTTP_STATUS_SERVICE_UNAVAILABLE} | {err_msg}"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "VLM_QA_SERVICE_UNAVAILABLE",
                "error_level": "SYSTEM_WARNING_SKIP",
                "plan_id": plan_id,
                "message": err_msg,
            },
        )

    qa_dict["schema_version"] = QA_SCHEMA_VERSION

    inv = qa_dict.get("visual_evidence_inventory", {})
    s_id = qa_dict.get("scene_identity_audit", {})
    t1 = qa_dict.get("track1_audit", {})
    t2 = qa_dict.get("track2_audit", {})
    zone_audits = qa_dict.get("zone_audits", [])

    media_style = str(
        inv.get(
            "media_style_classification",
            MediaStyleClassification.AUTHENTIC_PHOTOGRAPH.value,
        )
    ).upper()

    measured_gen_saturation = _measure_mean_hsv_saturation(
        generated_image_bytes
    )
    vlm_reported_full_color = bool(inv.get("is_full_color_not_monochrome", True))
    if measured_gen_saturation is not None:
        is_full_color = (
            measured_gen_saturation >= MONOCHROME_SATURATION_THRESHOLD
        )
        if is_full_color != vlm_reported_full_color:
            logger.info(
                f"🎨 [客觀色彩空間校準] VLM 主觀回報全彩={vlm_reported_full_color}，"
                f"但實測 HSV 平均飽和度={measured_gen_saturation:.1f} (門檻={MONOCHROME_SATURATION_THRESHOLD})，"
                f"改採客觀物理量測 is_full_color={is_full_color}。"
            )
    else:
        is_full_color = vlm_reported_full_color
    inv["is_full_color_not_monochrome"] = is_full_color

    measured_gen_luma, gen_is_daylight = _detect_daylight_illumination(
        generated_image_bytes
    )
    vlm_reported_daylight = bool(
        inv.get("daylight_illumination_preserved", True)
    )
    illumination_decode_failed = (
        orig_is_daylight is None
        or measured_gen_luma is None
        or gen_is_daylight is None
    )
    lowlight_overexposed = False
    if illumination_decode_failed:
        daylight_ok = False
        logger.warning(
            f"⚠️ [影像明度解碼失敗攔截] 原圖或生成圖 Luma 解碼失敗 "
            f"(orig_luma={orig_luma}, gen_luma={measured_gen_luma})，強制 daylight_ok=False。"
        )
    elif orig_is_daylight is True:
        daylight_ok = bool(vlm_reported_daylight and gen_is_daylight)
        if vlm_reported_daylight and not gen_is_daylight:
            logger.info(
                f"☀️ [客觀日間明度校準] VLM 主觀回報日間守恆={vlm_reported_daylight}，"
                f"但生成圖實測 Luma={measured_gen_luma:.1f} 低於日間門檻 ({DAYLIGHT_LUMINANCE_THRESHOLD})，"
                f"強制覆寫 daylight_ok=False。"
            )
    else:
        lowlight_overexposed = (
            measured_gen_luma >= NIGHT_OVEREXPOSED_LUMA_THRESHOLD
        )
        daylight_ok = bool(vlm_reported_daylight and (not lowlight_overexposed))
        if lowlight_overexposed:
            logger.info(
                f"🌙 [低光/夜間光照守恆校準] 原圖為低光/夜間場景 (orig_luma={orig_luma})，"
                f"但生成圖實測 Luma={measured_gen_luma:.1f} 過曝為白天 (>= {NIGHT_OVEREXPOSED_LUMA_THRESHOLD})，"
                f"強制覆寫 daylight_ok=False。"
            )
    inv["daylight_illumination_preserved"] = daylight_ok
    is_photorealistic = (
        bool(inv.get("is_photorealistic_documentary_photo", False))
        and is_full_color
        and media_style == MediaStyleClassification.AUTHENTIC_PHOTOGRAPH.value
    )
    vehicles_realistic = bool(
        inv.get("vehicles_structurally_realistic_and_on_lanes", False)
    )
    pedestrians_authentic = bool(
        inv.get("pedestrians_attire_and_appearance_authentic", True)
    )
    estimated_stories = _safe_int(
        inv.get("estimated_max_building_stories"), DEFAULT_ESTIMATED_STORIES
    )

    raw_tallest = inv.get("tallest_building_bbox_xyxy")
    if isinstance(raw_tallest, list) and len(raw_tallest) >= MIN_BBOX_COORDS:
        tb_x1, tb_y1, tb_x2, tb_y2 = raw_tallest[:MIN_BBOX_COORDS]
    else:
        tb_x1, tb_y1, tb_x2, tb_y2 = DEFAULT_TALLEST_BUILDING_BBOX
    tallest_b_box = _sanitize_box_ratios(tb_x1, tb_y1, tb_x2, tb_y2)

    bbox_derived_height = round(
        RATIO_MAX - tallest_b_box["y_min_ratio"], RATIO_ROUND_DIGITS
    )
    reported_height = _normalize_ratio(
        t1.get("measured_building_height_ratio", bbox_derived_height),
        bbox_derived_height,
    )
    measured_height = max(bbox_derived_height, reported_height)
    t1["measured_building_height_ratio"] = measured_height

    bbox_center_x = MIDPOINT_FACTOR * (
        tallest_b_box["x_min_ratio"] + tallest_b_box["x_max_ratio"]
    )
    is_outer_perspective_wing = (
        bbox_center_x < corridor_xl or bbox_center_x > corridor_xr
    )
    effective_allowed_height = (
        outer_wing_max_height
        if is_outer_perspective_wing
        else target_max_height
    )
    if bbox_center_x < corridor_xl:
        tallest_building_zone = TopologicalZoneType.LEFT_FACADE.value
    elif bbox_center_x > corridor_xr:
        tallest_building_zone = TopologicalZoneType.RIGHT_FACADE.value
    else:
        tallest_building_zone = TopologicalZoneType.CENTRAL_BACKDROP.value

    measured_sky = _normalize_ratio(
        t1.get("measured_sky_visibility_ratio", RATIO_MIN), RATIO_MIN
    )

    zone_verification_map: Dict[str, bool] = {
        z_name: False for z_name in expected_zones
    }
    audited_zones: Set[str] = set()
    failed_zones: List[str] = []

    for z_item in zone_audits:
        if isinstance(z_item, dict):
            z_name = _normalize_topological_zone(
                z_item.get("topological_zone"), ""
            )
            if z_name in zone_verification_map:
                audited_zones.add(z_name)
                z_pass = bool(z_item.get("zone_passed", False))
                zone_verification_map[z_name] = z_pass
                if not z_pass and z_name not in failed_zones:
                    failed_zones.append(z_name)

    for raw_fz in qa_dict.get("failed_topological_zones", []):
        fz = _normalize_topological_zone(raw_fz, "")
        if fz in zone_verification_map:
            zone_verification_map[fz] = False
            if fz not in failed_zones:
                failed_zones.append(fz)

    unaudited_zones = [z for z in expected_zones if z not in audited_zones]
    for u_z in unaudited_zones:
        zone_verification_map[u_z] = False
        if u_z not in failed_zones:
            failed_zones.append(u_z)

    perspective_policy = policy_matrix.get("perspective_policy", "")
    surface_topo_policy = policy_matrix.get("surface_topo_policy", "")
    backdrop_policy = policy_matrix.get("backdrop_sky_policy", "")
    vertical_policy = policy_matrix.get("vertical_mass_policy", "")
    enforce_low_rise_truncation = (
        backdrop_policy == BackdropSkyPolicy.RELEASE_UPPER_SKY.value
        or vertical_policy == VerticalMassPolicy.TRUNCATE_TO_LOW_RISE.value
    )
    is_waterfront_demolition = (
        vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
    )
    is_extrude_historical_mass = (
        vertical_policy == VerticalMassPolicy.EXTRUDE_HISTORICAL_MASS.value
    )
    enforce_envelope_and_story_audit = (
        enforce_low_rise_truncation or is_waterfront_demolition
    )
    is_reclaimed_to_water_or_landscape = (
        is_waterfront_demolition
        or surface_topo_policy
        == SurfaceTopoPolicy.RECONSTRUCT_DOCKYARD_INFRA.value
        or (
            perspective_policy
            == PerspectivePolicy.ALIGN_LANDMARK_VIEWPOINT.value
            and surface_topo_policy
            != SurfaceTopoPolicy.RESTYLE_BILLBOARDS_FACADE.value
        )
    )
    if is_waterfront_demolition:
        effective_allowed_height = target_max_height
        water_top_y = _safe_float(
            geo_profile.get("road_top_y_ratio"), WATERFRONT_WATER_Y_TOP
        )
        bbox_center_y = MIDPOINT_FACTOR * (
            tallest_b_box["y_min_ratio"] + tallest_b_box["y_max_ratio"]
        )
        if (
            TopologicalZoneType.WATER_AND_DOCKYARD.value
            in zone_verification_map
            and bbox_center_y >= water_top_y
        ):
            tallest_building_zone = TopologicalZoneType.WATER_AND_DOCKYARD.value

    global_render_failed = (
        (not is_photorealistic) or (not is_full_color) or (not daylight_ok)
    )

    override_reasons: List[str] = []
    if unaudited_zones:
        override_reasons.append(
            f"[分區漏審攔截] VLM 未顯式審計以下預期分區，強制判為未通過: {unaudited_zones}"
        )

    if not is_full_color:
        t1["render_integrity_and_color_valid"] = False
        sat_str = (
            f"{measured_gen_saturation:.1f}"
            if measured_gen_saturation is not None
            else "N/A"
        )
        override_reasons.append(
            f"[色彩空間一票否決] 實測 HSV 平均飽和度={sat_str} 低於門檻 ({MONOCHROME_SATURATION_THRESHOLD})，畫面退化為黑白或灰階單色調"
        )

    if not daylight_ok:
        t1["render_integrity_and_color_valid"] = False
        if illumination_decode_failed:
            override_reasons.append(
                f"[影像明度解碼失敗攔截] 無法解析原圖或生成圖明度 (orig_luma={orig_luma}, gen_luma={measured_gen_luma})，禁止放行"
            )
        elif lowlight_overexposed:
            override_reasons.append(
                f"[低光/夜間光照守恆攔截] 原圖為低光/夜間場景，但生成圖過曝為明亮白天 (gen_luma={measured_gen_luma:.1f})"
            )
        else:
            override_reasons.append(
                "[光照守恆攔截] 原圖為日間場景，但生成圖被錯誤拉暗為黃昏或夜景"
            )

    if not is_photorealistic:
        t1["render_integrity_and_color_valid"] = False
        override_reasons.append(
            f"[寫實度一票否決] 全域渲染失效：畫面呈現非寫實照片風格、扁平純色牆或塑膠質感 (檢測分類={media_style}, 客觀全彩={is_full_color})"
        )

    if (
        clarity_score is not None
        and float(clarity_score) < MIN_PASSING_CLARITY_SCORE
    ):
        t1["render_integrity_and_color_valid"] = False
        zone_verification_map[foreground_zone] = False
        if foreground_zone not in failed_zones:
            failed_zones.insert(FIRST_ITEM_INDEX, foreground_zone)
        override_reasons.append(
            f"[清晰度硬門檻攔截] 實測非天空區清晰度 ({clarity_score:.1f}) 低於最低寫實門檻 ({MIN_PASSING_CLARITY_SCORE})"
        )

    if not vehicles_realistic:
        t2["signage_and_vehicles_valid"] = False
        zone_verification_map[foreground_zone] = False
        if foreground_zone not in failed_zones:
            failed_zones.insert(FIRST_ITEM_INDEX, foreground_zone)
        override_reasons.append(
            "[載具結構與融合畸變攔截] 缺乏時代標誌載具/船隻、殘留現代車輛、雙車體融合粘連或存在失焦巨型車體遮擋"
        )

    if not pedestrians_authentic:
        t2["signage_and_vehicles_valid"] = False
        zone_verification_map[foreground_zone] = False
        if foreground_zone not in failed_zones:
            failed_zones.insert(FIRST_ITEM_INDEX, foreground_zone)
        override_reasons.append(
            "[行人衣著與前景人群攔截] 行人穿著現代服飾、形態畸變或原圖前景斑馬線人群蒸發"
        )

    # 嚴格遵守黑名單 #10：僅標記實際超高建築所屬分區，絕不連坐抹殺已合格之 SKY_CANVAS
    # 同步納入 DEMOLISH_TO_WATER_LEVEL 水岸/填海逆轉地貌與 EXTRUDE_HISTORICAL_MASS 空地建築還原審計
    if enforce_envelope_and_story_audit:
        if estimated_stories > allowed_max_stories or measured_height > (
            effective_allowed_height + HEIGHT_ENVELOPE_TOLERANCE
        ):
            t1["envelope_and_sky_compliant"] = False
            t2["architectural_typology_verified"] = False
            if tallest_building_zone in zone_verification_map:
                zone_verification_map[tallest_building_zone] = False
                if tallest_building_zone not in failed_zones:
                    failed_zones.insert(FIRST_ITEM_INDEX, tallest_building_zone)
            if (
                is_waterfront_demolition
                and TopologicalZoneType.WATER_AND_DOCKYARD.value
                in zone_verification_map
                and tallest_b_box["y_max_ratio"]
                >= (
                    _safe_float(
                        geo_profile.get("road_top_y_ratio"),
                        WATERFRONT_WATER_Y_TOP,
                    )
                    - MIN_RATIO_SPAN
                )
            ):
                zone_verification_map[
                    TopologicalZoneType.WATER_AND_DOCKYARD.value
                ] = False
                if (
                    TopologicalZoneType.WATER_AND_DOCKYARD.value
                    not in failed_zones
                ):
                    failed_zones.insert(
                        FIRST_ITEM_INDEX,
                        TopologicalZoneType.WATER_AND_DOCKYARD.value,
                    )
            override_reasons.append(
                f"[樓層與透視包絡攔截] {tallest_building_zone} 出現約 {estimated_stories} 層高樓 "
                f"(高度佔比={measured_height:.2f})，超出低層/水岸證據卡上限 ({allowed_max_stories} 層 / 允許佔比<={effective_allowed_height:.2f})"
            )

        if enforce_low_rise_truncation and measured_sky < target_min_sky:
            t1["envelope_and_sky_compliant"] = False
            if TopologicalZoneType.SKY_CANVAS.value in zone_verification_map:
                zone_verification_map[TopologicalZoneType.SKY_CANVAS.value] = (
                    False
                )
                if TopologicalZoneType.SKY_CANVAS.value not in failed_zones:
                    failed_zones.insert(
                        FIRST_ITEM_INDEX, TopologicalZoneType.SKY_CANVAS.value
                    )
            override_reasons.append(
                f"[P2 天際線不變量攔截] 實測天空可見度 ({measured_sky:.2f}) 低於要求 ({target_min_sky:.2f})"
            )
    elif is_extrude_historical_mass:
        if estimated_stories < 1 or measured_height < MIN_FACADE_VERTICAL_SPAN:
            t1["envelope_and_sky_compliant"] = False
            t2["architectural_typology_verified"] = False
            if TopologicalZoneType.CENTRAL_BACKDROP.value in zone_verification_map:
                zone_verification_map[
                    TopologicalZoneType.CENTRAL_BACKDROP.value
                ] = False
                if (
                    TopologicalZoneType.CENTRAL_BACKDROP.value
                    not in failed_zones
                ):
                    failed_zones.insert(
                        FIRST_ITEM_INDEX,
                        TopologicalZoneType.CENTRAL_BACKDROP.value,
                    )
            override_reasons.append(
                f"[空地建築還原審計攔截] EXTRUDE_HISTORICAL_MASS 未成功建構歷史建築群 "
                f"(實測樓層={estimated_stories}層, 高度佔比={measured_height:.2f})"
            )

    modern_artifacts = t1.get("modern_artifacts_detected", [])
    if modern_artifacts:
        t1["render_integrity_and_color_valid"] = False
        for raw_az in qa_dict.get("modern_artifact_zones", []) or []:
            az_name = _normalize_topological_zone(raw_az, "")
            if az_name in zone_verification_map:
                zone_verification_map[az_name] = False
                if az_name not in failed_zones:
                    failed_zones.append(az_name)
        for z_item in zone_audits:
            if not isinstance(z_item, dict):
                continue
            if not bool(z_item.get("zone_passed", True)):
                z_name = _normalize_topological_zone(
                    z_item.get("topological_zone"), ""
                )
                if z_name in zone_verification_map:
                    zone_verification_map[z_name] = False
                    if z_name not in failed_zones:
                        failed_zones.append(z_name)
        override_reasons.append(
            f"[現代殘留攔截] 發現未清除現代元素: {', '.join(str(a) for a in modern_artifacts if a is not None)}"
        )

    haze_washout = False
    if isinstance(cv_compliance, dict):
        # 整合「天空很多不等於樓高合格」：嚴格分離 cv_sky_openness_pass 與 cv_rooftop_envelope_pass (不連坐 SKY_CANVAS)
        cv_sky_openness_pass = bool(
            cv_compliance.get(
                "cv_sky_openness_pass",
                cv_compliance.get(
                    "cv_upper_edge_residual_pass",
                    cv_compliance.get("cv_sky_compliant", True),
                ),
            )
        )
        cv_rooftop_envelope_pass = bool(
            cv_compliance.get("cv_rooftop_envelope_pass", True)
        )
        cv_envelope_breached_zones = list(
            cv_compliance.get("cv_envelope_breached_zones", [])
        )

        if enforce_low_rise_truncation and not cv_sky_openness_pass:
            t1["envelope_and_sky_compliant"] = False
            if TopologicalZoneType.SKY_CANVAS.value in zone_verification_map:
                zone_verification_map[TopologicalZoneType.SKY_CANVAS.value] = (
                    False
                )
                if TopologicalZoneType.SKY_CANVAS.value not in failed_zones:
                    failed_zones.insert(
                        FIRST_ITEM_INDEX, TopologicalZoneType.SKY_CANVAS.value
                    )
            override_reasons.append(
                "[CV 天空開闊度攔截] 全幅 SKY_CANVAS 淨空區天空像素佔比不足或殘留過多結構邊緣"
            )

        if enforce_envelope_and_story_audit and not cv_rooftop_envelope_pass:
            t1["envelope_and_sky_compliant"] = False
            for breach_zone in cv_envelope_breached_zones:
                if (
                    breach_zone == TopologicalZoneType.SKY_CANVAS.value
                    or breach_zone not in zone_verification_map
                ):
                    continue
                zone_verification_map[breach_zone] = False
                if breach_zone not in failed_zones:
                    failed_zones.insert(FIRST_ITEM_INDEX, breach_zone)
            override_reasons.append(
                f"[CV 分側屋頂高度包絡攔截] 縱使上層天空開闊，以下分區建築實測屋頂高度仍突破低層包絡上限: "
                f"{cv_envelope_breached_zones} (實測分側高度={cv_compliance.get('cv_measured_building_height_by_side', {})})"
            )

        if bool(cv_compliance.get("haze_washout_detected", False)):
            haze_washout = True
            t1["render_integrity_and_color_valid"] = False
            zone_verification_map[foreground_zone] = False
            if foreground_zone not in failed_zones:
                failed_zones.insert(FIRST_ITEM_INDEX, foreground_zone)
            override_reasons.append(
                "[CV 物理攔截] 畫面對比度或色彩飽和度過低，存在明顯霧化或黑白退化"
            )
        if bool(cv_compliance.get("unrewritten_central_void_detected", False)):
            t1["render_integrity_and_color_valid"] = False
            for u_zone in cv_compliance.get(
                "under_restyled_zones",
                [TopologicalZoneType.CENTRAL_BACKDROP.value],
            ):
                if (
                    u_zone == TopologicalZoneType.SKY_CANVAS.value
                    or u_zone not in zone_verification_map
                ):
                    continue
                zone_verification_map[u_zone] = False
                if u_zone not in failed_zones:
                    failed_zones.insert(FIRST_ITEM_INDEX, u_zone)
            override_reasons.append(
                f"[CV 原圖複製攔截] 非天空分區像素變化過低 ({cv_compliance.get('under_restyled_zones', [])})，存在未重繪原圖殘留"
            )

    road_scale_ok = (
        True
        if (is_reclaimed_to_water_or_landscape and not modern_artifacts)
        else bool(s_id.get("road_scale_and_width_preserved", False))
    )
    pass_identity = (
        bool(s_id.get("pass_scene_identity", False))
        and road_scale_ok
        and bool(s_id.get("regional_urban_identity_verified", False))
        and bool(s_id.get("no_village_or_alley_degradation", False))
    )
    if not pass_identity:
        id_reason = s_id.get("identity_failure_reason", "場景身份或道路尺度不符")
        override_reasons.append(f"[P3 場景身份一票否決] {id_reason}")
        zone_verification_map[foreground_zone] = False
        if foreground_zone not in failed_zones:
            failed_zones.insert(FIRST_ITEM_INDEX, foreground_zone)

    pass_t1 = (
        is_photorealistic
        and daylight_ok
        and bool(t1.get("perspective_and_corridor_aligned", False))
        and bool(t1.get("envelope_and_sky_compliant", False))
        and bool(t1.get("render_integrity_and_color_valid", False))
    )
    pass_t2 = (
        vehicles_realistic
        and pedestrians_authentic
        and bool(t2.get("architectural_typology_verified", False))
        and bool(t2.get("urban_density_and_commercial_fidelity", False))
        and bool(t2.get("signage_and_vehicles_valid", False))
    )
    all_zones_passed = (
        bool(expected_zones)
        and all(z in audited_zones for z in expected_zones)
        and all(zone_verification_map.values())
        and len(failed_zones) == ZERO_COUNT
    )

    overall_pass = pass_identity and pass_t1 and pass_t2 and all_zones_passed

    s_id["pass_scene_identity"] = pass_identity
    t1["pass_track1"] = pass_t1
    t2["pass_track2"] = pass_t2
    qa_dict["overall_pass"] = overall_pass
    qa_dict["failed_topological_zones"] = failed_zones

    sub_checks = [
        is_photorealistic,
        is_full_color,
        daylight_ok,
        vehicles_realistic,
        pedestrians_authentic,
        road_scale_ok,
        bool(s_id.get("regional_urban_identity_verified", False)),
        bool(s_id.get("no_village_or_alley_degradation", False)),
        bool(t1.get("perspective_and_corridor_aligned", False)),
        bool(t1.get("envelope_and_sky_compliant", False)),
        bool(t1.get("render_integrity_and_color_valid", False)),
        bool(t2.get("architectural_typology_verified", False)),
        bool(t2.get("urban_density_and_commercial_fidelity", False)),
        bool(t2.get("signage_and_vehicles_valid", False)),
    ]
    raw_score = round(
        (sum(1 for chk in sub_checks if chk) / float(len(sub_checks)))
        * PERCENTAGE_SCALE,
        SCORE_ROUND_DIGITS,
    )
    qa_compliance_score = (
        raw_score if overall_pass else min(MAX_SCORE_ON_VETO, raw_score)
    )

    primary_defect = (
        "NONE"
        if overall_pass
        else (failed_zones[FIRST_ITEM_INDEX] if failed_zones else None)
    )
    qa_dict["primary_defect_zone"] = primary_defect or "NONE"

    passing_zone_count = sum(1 for v in zone_verification_map.values() if v)
    has_valid_global_foundation = (
        is_photorealistic
        and daylight_ok
        and (not haze_washout)
        and pass_identity
        and passing_zone_count >= MIN_FOUNDATION_PASSING_ZONES
    )

    evidence_bboxes = [
        _sanitize_evidence_bbox_1000(inv.get("tallest_building_bbox_xyxy")),
        _sanitize_evidence_bbox_1000(inv.get("visible_sky_bbox_xyxy")),
        _sanitize_evidence_bbox_1000(inv.get("primary_vehicle_bbox_xyxy")),
    ]

    error_level = "NONE" if overall_pass else "CONTENT_REJECT"
    raw_qa_reasoning = qa_dict.get("reasoning_steps") or []
    reasoning_list = list(raw_qa_reasoning) + override_reasons
    reasoning_str = " | ".join(
        str(step) for step in reasoning_list if step is not None
    )

    merged_semantic_data = (
        dict(plan_data) if isinstance(plan_data, dict) else {}
    )
    merged_semantic_data.pop("color_reference_bytes", None)
    merged_semantic_data.pop("reference_image_bytes", None)
    merged_semantic_data["plan_id"] = plan_id
    merged_semantic_data["schema_version"] = PLAN_SCHEMA_VERSION
    merged_semantic_data["historical_reference_applied"] = (
        effective_historical_ref_applied
    )
    merged_semantic_data["measured_hsv_saturation"] = measured_gen_saturation
    merged_semantic_data["requires_global_reconstruction"] = (
        global_render_failed
    )
    merged_semantic_data["pass_validation"] = overall_pass
    merged_semantic_data["error_level"] = error_level
    merged_semantic_data["zone_verification_map"] = zone_verification_map
    merged_semantic_data["dual_track_qa"] = qa_dict

    verdict_label = (
        "✅ PASS"
        if overall_pass
        else f"❌ REJECT (QA得分={qa_compliance_score} | 寫實全彩={is_photorealistic} | HSV飽和度={measured_gen_saturation} | 車輛合規={vehicles_realistic} | 行人合規={pedestrians_authentic} | 未達標分區={failed_zones})"
    )
    logger.info(
        f"⚖️ [Stage 4 三圖對照取證結果] Plan: {plan_id} (QA附歷史圖={has_ref_image} | 生成器IPAdapter實證生效={effective_historical_ref_applied}) | "
        f"P3場景身份: {pass_identity} | Track1幾何畫質: {pass_t1} | Track2史實密度: {pass_t2} | "
        f"實測最高樓層: {estimated_stories}層 (建築高度佔比={measured_height:.2f}) | 最終判定: {verdict_label}"
    )

    return {
        "pass": overall_pass,
        "qa_compliance_score": qa_compliance_score,
        "passing_zone_count": passing_zone_count,
        "total_zone_count": len(zone_verification_map),
        "pass_scene_identity": pass_identity,
        "is_photorealistic": is_photorealistic,
        "is_full_color": is_full_color,
        "daylight_ok": daylight_ok,
        "requires_global_reconstruction": global_render_failed,
        "vehicles_realistic": vehicles_realistic,
        "pedestrians_authentic": pedestrians_authentic,
        "historical_reference_applied": effective_historical_ref_applied,
        "measured_hsv_saturation": measured_gen_saturation,
        "measured_building_height_ratio": measured_height,
        "estimated_max_building_stories": estimated_stories,
        "has_valid_global_foundation": has_valid_global_foundation,
        "zone_verification_map": zone_verification_map,
        "reason": reasoning_str,
        "bboxes": evidence_bboxes,
        "error_level": error_level,
        "primary_defect_zone": primary_defect,
        "failed_region_ids": qa_dict.get("failed_region_ids", []),
        "failed_topological_zones": failed_zones,
        "raw_semantic_data": merged_semantic_data,
    }
