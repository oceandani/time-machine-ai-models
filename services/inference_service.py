import json
import math
import os
import random
import re
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, TypedDict

import requests
from dotenv import load_dotenv
from fastapi import HTTPException
from websocket import (
    WebSocketException,
    WebSocketTimeoutException,
    create_connection,
)

from core.logging import logger

load_dotenv()

# ==============================================================================
# 1. 全系統單一真實版本標籤、顯式功能開關、連線與雙 ControlNet 契約常數
#    (與 configs/global_rebuild_workflow_api.json 100% 同步；供 vlm/agent/image 共用)
# ==============================================================================
PIPELINE_VERSION_TAG = "v10.5.7"

COMFYUI_HTTP_URL = os.getenv("COMFYUI_HTTP_URL", "http://127.0.0.1:8188")
COMFYUI_WS_URL = os.getenv("COMFYUI_WS_URL", "ws://127.0.0.1:8188/ws")

# 三態視覺參考執行模式 (消除 ENABLE_IPADAPTER=false 與 StrictVisualRef=True 語義衝突)
MODE_ISOLATION_OFF = "ISOLATION_OFF"
MODE_STRICT_REQUIRED = "STRICT_REQUIRED"
MODE_OPTIONAL_FALLBACK = "OPTIONAL_FALLBACK"
VALID_VISUAL_REFERENCE_MODES = (
    MODE_ISOLATION_OFF,
    MODE_STRICT_REQUIRED,
    MODE_OPTIONAL_FALLBACK,
)

TRUTHY_BOOL_ENV_VALUES = ("true", "1", "yes", "on")
FALSY_BOOL_ENV_VALUES = ("false", "0", "no", "off")


def _resolve_bool_env(env_key: str, default_val: bool) -> bool:
    """嚴格解析布林環境變數：支援標準真假字串，對拼字錯誤記錄明確警告並回退安全預設值。"""
    raw_val = os.getenv(env_key)
    if raw_val is None or not raw_val.strip():
        return default_val
    normalized = raw_val.strip().lower()
    if normalized in TRUTHY_BOOL_ENV_VALUES:
        return True
    if normalized in FALSY_BOOL_ENV_VALUES:
        return False
    logger.warning(
        f"⚠️ 環境變數 {env_key}='{raw_val}' 非有效布林值 "
        f"(允許 {TRUTHY_BOOL_ENV_VALUES} / {FALSY_BOOL_ENV_VALUES})，回退安全預設值 {default_val}。"
    )
    return default_val


def _resolve_int_env(
    env_key: str, default_val: int, min_val: Optional[int] = None
) -> int:
    """安全解析整數環境變數：留空或格式錯誤時不導致啟動崩潰，明確警告並套用安全預設值。"""
    raw_val = os.getenv(env_key)
    if raw_val is None or not raw_val.strip():
        parsed = default_val
    else:
        try:
            parsed = int(raw_val.strip())
        except ValueError:
            logger.warning(
                f"⚠️ 環境變數 {env_key}='{raw_val}' 非有效整數，回退預設值 {default_val}。"
            )
            parsed = default_val
    if min_val is not None:
        return max(min_val, parsed)
    return parsed


def _resolve_visual_reference_mode() -> Tuple[str, bool, bool]:
    """
    單一真實配置來源解析器：
    - 若明確設定 VISUAL_REFERENCE_MODE 但值無效 (例如拼字錯誤)，立即拋出 ValueError 禁止靜默回退。
    - 若未設定或為空字串，則向下相容讀取 ENABLE_IPADAPTER 與 STRICT_VISUAL_REFERENCE_REQUIRED，
      在關閉 IPAdapter 時強制將 strict_enforcement_active 設為 False，杜絕語義矛盾。
    """
    raw_mode = os.getenv("VISUAL_REFERENCE_MODE", "").strip().upper()
    if raw_mode:
        if raw_mode not in VALID_VISUAL_REFERENCE_MODES:
            raise ValueError(
                f"無效的環境變數 VISUAL_REFERENCE_MODE='{raw_mode}'，"
                f"僅允許 {VALID_VISUAL_REFERENCE_MODES}（拒絕靜默回退為 {MODE_ISOLATION_OFF}）。"
            )
        if raw_mode == MODE_ISOLATION_OFF:
            return MODE_ISOLATION_OFF, False, False
        if raw_mode == MODE_STRICT_REQUIRED:
            return MODE_STRICT_REQUIRED, True, True
        return MODE_OPTIONAL_FALLBACK, True, False

    legacy_enable = _resolve_bool_env("ENABLE_IPADAPTER", False)
    legacy_strict = _resolve_bool_env("STRICT_VISUAL_REFERENCE_REQUIRED", True)
    if not legacy_enable:
        return MODE_ISOLATION_OFF, False, False
    if legacy_strict:
        return MODE_STRICT_REQUIRED, True, True
    return MODE_OPTIONAL_FALLBACK, True, False


(
    VISUAL_REFERENCE_MODE,
    ENABLE_IPADAPTER,
    STRICT_ENFORCEMENT_ACTIVE,
) = _resolve_visual_reference_mode()
STRICT_VISUAL_REFERENCE_REQUIRED = STRICT_ENFORCEMENT_ACTIVE

# 路線 A 顯式開關：預設關閉線上真實深度前處理器，禁止於未經磁碟驗證前觸發任何 ComfyUI Aux 下載
ENABLE_REAL_DEPTH_PREPROCESSOR = _resolve_bool_env(
    "ENABLE_REAL_DEPTH_PREPROCESSOR", False
)
# 保護開關：預設禁止自動發送全域 POST /interrupt，避免多工環境誤中斷其他任務
ALLOW_GLOBAL_COMFYUI_INTERRUPT = _resolve_bool_env(
    "ALLOW_GLOBAL_COMFYUI_INTERRUPT", False
)
# 併發排隊開關：Phase 1 單執行緒預設 False，避免卡死任務掩護排隊與跨任務逾時互拖；Stage 3 可按需開啟
ALLOW_COMFYUI_CONCURRENT_QUEUEING = _resolve_bool_env(
    "ALLOW_COMFYUI_CONCURRENT_QUEUEING", False
)
# 上傳暫存檔回收開關：預設開啟，於任務正常結束後清理本次專屬隔離前綴 PNG 防止磁碟累積
CLEANUP_UPLOADED_COMFYUI_INPUTS = _resolve_bool_env(
    "CLEANUP_UPLOADED_COMFYUI_INPUTS", True
)

# 獨立狀態常數：嚴格分離 Depth 與 IPAdapter 領域語義
DEPTH_STATUS_DISABLED_ROUTE_A = "DISABLED_BY_ROUTE_A_ISOLATION"
DEPTH_STATUS_DISABLED_TERRAIN = "DISABLED_BY_TERRAIN_POLICY"
DEPTH_STATUS_CONFIGURED_PENDING = "CONFIGURED_PENDING_EXECUTION_PROOF"
DEPTH_STATUS_APPLIED_VERIFIED = "APPLIED_VERIFIED"
DEPTH_STATUS_UNVERIFIED_NODES = "UNVERIFIED_EXECUTION_NODES"

IPADAPTER_STATUS_DISABLED_ISOLATION = "DISABLED_BY_ISOLATION_MODE"
IPADAPTER_STATUS_PROXY_NO_ARCHIVE = "PROXY_MODE_NO_ARCHIVE_IMAGE"
IPADAPTER_STATUS_NO_REF_IMAGE = "NO_HISTORICAL_REFERENCE_IMAGE"
IPADAPTER_STATUS_BYPASSED_OBJECT_INFO_UNAVAILABLE = (
    "BYPASSED_OBJECT_INFO_UNAVAILABLE"
)
IPADAPTER_STATUS_BYPASSED_MISSING_NODE = "BYPASSED_MISSING_IPADAPTER_NODE"
IPADAPTER_STATUS_BYPASSED_UNSUPPORTED_PRESET = (
    "BYPASSED_UNSUPPORTED_IPADAPTER_PRESET"
)
IPADAPTER_STATUS_BYPASSED_MISSING_ADAPTER = "BYPASSED_MISSING_IPADAPTER_MODEL"
IPADAPTER_STATUS_BYPASSED_MISSING_CLIPVISION = (
    "BYPASSED_MISSING_CLIPVISION_MODEL"
)
IPADAPTER_STATUS_BYPASSED_NO_SAFE_WEIGHT = "BYPASSED_NO_SAFE_WEIGHT_TYPE"
IPADAPTER_STATUS_BYPASSED_INVALID_NODES = "BYPASSED_INVALID_WORKFLOW_NODES"
IPADAPTER_STATUS_CONFIGURED_PENDING = "CONFIGURED_PENDING_EXECUTION_PROOF"
IPADAPTER_STATUS_APPLIED_VERIFIED = "APPLIED_VERIFIED"
IPADAPTER_STATUS_UNVERIFIED_NODES = "UNVERIFIED_EXECUTION_NODES"

COMFYUI_EXEC_STATUS_SUCCESS = "success"
COMFYUI_EXEC_STATUS_ERROR = "error"
COMFYUI_EXEC_STATUS_UNKNOWN = "unknown"
COMFYUI_DEFAULT_IMAGE_TYPE = "output"

WS_EVENT_EXECUTION_ERROR = "execution_error"
WS_EVENT_EXECUTION_INTERRUPTED = "execution_interrupted"
WS_EVENT_EXECUTION_CACHED = "execution_cached"
WS_EVENT_EXECUTING = "executing"
WS_EVENT_EXECUTED = "executed"
WS_EVENT_PROGRESS = "progress"

NODE_VERIFY_SOURCE_WS_LIVE = "WEBSOCKET_LIVE"
NODE_VERIFY_SOURCE_HISTORY_DAG_FALLBACK = "HISTORY_DAG_FALLBACK"

DEFAULT_FIXED_DEBUG_SEED = 42
FIXED_DEBUG_SEED = _resolve_int_env(
    "FIXED_DEBUG_SEED", DEFAULT_FIXED_DEBUG_SEED
)
ZERO_SEED_SENTINEL = 0
ZERO_FLOAT = 0.0
UPLOAD_PREFIX_HEX_LEN = 8

WS_CONNECT_TIMEOUT_SEC = 2.0
WS_POLL_DRAIN_TIMEOUT_SEC = 0.5
WS_POST_FINISH_DRAIN_TIMEOUT_SEC = 0.05
WS_MIN_RECV_TIMEOUT_SEC = 0.01
HISTORY_POLL_INTERVAL_SEC = 0.5
HISTORY_SETTLE_POLL_INTERVAL_SEC = 0.15
POST_COMPLETE_QUEUE_SETTLE_TIMEOUT_SEC = 2.0
POST_COMPLETE_QUEUE_SETTLE_INTERVAL_SEC = 0.1
RECENTLY_COMPLETED_GRACE_SEC = 5.0
IN_FLIGHT_STALL_SUSPECT_SEC = 60.0
IN_FLIGHT_NON_PROGRESS_NODE_STALL_SEC = 120.0
IN_FLIGHT_HISTORY_POLLING_STALL_MULTIPLIER = 2.5
HTTP_POLL_TIMEOUT_SEC = 2.0
OBJECT_INFO_TIMEOUT_SEC = 5.0
OBJECT_INFO_CACHE_TTL_SEC = 30.0
QUEUE_API_TIMEOUT_SEC = 3.0
UPLOAD_HTTP_TIMEOUT_SEC = 30.0
DOWNLOAD_HTTP_TIMEOUT_SEC = 30.0
PROMPT_SUBMIT_TIMEOUT_SEC = 15.0
POST_INTERRUPT_VERIFY_DELAY_SEC = 1.0
WORKFLOW_EXECUTION_TIMEOUT_SEC = 600
ESTIMATED_TYPICAL_WORKFLOW_SEC = 60.0
ESTIMATED_TYPICAL_DEPTH_SEC = 20.0
MIN_ESTIMATED_REMAINING_SEC = 10.0
MIN_DEPTH_EXTRACTION_TIMEOUT_SEC = 15
DEFAULT_DEPTH_EXTRACTION_TIMEOUT_SEC = 90
DEPTH_EXTRACTION_TIMEOUT_SEC = _resolve_int_env(
    "DEPTH_EXTRACTION_TIMEOUT_SEC",
    DEFAULT_DEPTH_EXTRACTION_TIMEOUT_SEC,
    min_val=MIN_DEPTH_EXTRACTION_TIMEOUT_SEC,
)
MIN_RANDOM_SEED = 1
MAX_RANDOM_SEED = 1000000000

# 語義分離之節點插槽、上傳槽位與元組索引常數
DEFAULT_NODE_OUTPUT_SLOT = 0
POSITIVE_COND_OUTPUT_SLOT = 0
NEGATIVE_COND_OUTPUT_SLOT = 1
IPADAPTER_OBJ_OUTPUT_SLOT = 1
CHECKPOINT_VAE_OUTPUT_SLOT = 2
NODE_LINK_NODE_ID_INDEX = 0
NODE_LINK_OUTPUT_SLOT_INDEX = 1
MIN_NODE_LINK_PARTS = 2

UPLOAD_SLOT_BASE = "base"
UPLOAD_SLOT_MASK = "mask"
UPLOAD_SLOT_CONTROLNET = "ctrl"
UPLOAD_SLOT_DEPTH = "depth"
UPLOAD_SLOT_HISTORICAL_REF = "histref"

COMBO_OPTIONS_INDEX = 0
FIRST_IMAGE_INDEX = 0
QUEUE_ENTRY_PROMPT_ID_INDEX = 1
MIN_QUEUE_ENTRY_LEN = 2
HISTORY_MSG_EVENT_TYPE_INDEX = 0
HISTORY_MSG_PAYLOAD_INDEX = 1
MIN_HISTORY_MESSAGE_PARTS = 2
HISTORY_PROMPT_GRAPH_INDEX = 2

# 雙 ControlNet 與採樣器基準與值域驗證常數 (與 global_rebuild_workflow_api.json 及黑名單 #1 100% 一致)
STANDARD_CONTROLNET_RESOLUTION = 768
DEFAULT_CONTROLNET_STRENGTH = 0.46
DEFAULT_CONTROLNET_END_PERCENT = 0.54
DEFAULT_DEPTH_CONTROLNET_STRENGTH = 0.65
DEFAULT_DEPTH_CONTROLNET_END_PERCENT = 0.70
DEFAULT_DENOISE = 0.94

# 跨檔案單一真實來源：MIN_ACTIVE_DEPTH_STRENGTH=0.0 為 core/image_processor.py 與 services/agent_service.py
# 共用之「關閉深度控制」零值常數，嚴禁變更語義；啟用深度時之最小正強度下限改由 MIN_ENABLED_DEPTH_STRENGTH 獨立約束
MIN_ACTIVE_DEPTH_STRENGTH = 0.0
MIN_ENABLED_DEPTH_STRENGTH = 0.01
MIN_ACTIVE_CONTROLNET_STRENGTH = 0.01
MIN_ACTIVE_END_PERCENT = 0.01
MIN_ACTIVE_IPADAPTER_WEIGHT = 0.01
MIN_ACTIVE_IPADAPTER_END_AT = 0.01
MIN_INPAINT_DENOISE = 0.93
MAX_INPAINT_DENOISE = 1.0
MIN_CONTROLNET_STRENGTH = 0.0
MAX_CONTROLNET_STRENGTH = 2.0
MIN_PERCENT_RATIO = 0.0
MAX_PERCENT_RATIO = 1.0
MIN_IPADAPTER_WEIGHT = 0.0
MAX_IPADAPTER_WEIGHT = 2.0
MIN_DEPTH_RESOLUTION = 64
MAX_DEPTH_RESOLUTION = 16384

HTTP_STATUS_OK = 200
HTTP_STATUS_UNPROCESSABLE_ENTITY = 422
HTTP_STATUS_INTERNAL_ERROR = 500
HTTP_STATUS_BAD_GATEWAY = 502
HTTP_STATUS_SERVICE_UNAVAILABLE = 503
HTTP_STATUS_GATEWAY_TIMEOUT = 504

BASE_INPAINT_CHECKPOINT_NAME = "dreamshaper_8Inpainting.safetensors"
ENV_COMFYUI_INPAINT_CHECKPOINT_KEY = "COMFYUI_INPAINT_CHECKPOINT"
ENV_COMFYUI_CHECKPOINTS_DIR = os.getenv("COMFYUI_CHECKPOINTS_DIR", "").strip()
INPAINT_CHECKPOINT_REQUIRED_NAME_TOKENS = ("inpainting", "inpaint")
INPAINT_UNET_EXPECTED_IN_CHANNELS = 9
INPAINT_UNET_INPUT_WEIGHT_KEY = "model.diffusion_model.input_blocks.0.0.weight"
INPAINT_UNET_WEIGHT_SHAPE_MIN_DIMS = 2
INPAINT_UNET_IN_CHANNELS_DIM_INDEX = 1
SAFETENSORS_HEADER_LEN_BYTES = 8
SAFETENSORS_MAX_HEADER_BYTES = 64 * 1024 * 1024
SAFETENSORS_FILE_EXTENSION = ".safetensors"
DEFAULT_COMFYUI_CHECKPOINT_SUBPATHS = (
    "ComfyUI-Shared/models/checkpoints",
    "ComfyUI/models/checkpoints",
    "ComfyUI-Installs/ComfyUI/ComfyUI/models/checkpoints",
)
MLSD_CONTROLNET_MODEL_NAME = "control_v11p_sd15_mlsd.pth"
DEPTH_CONTROLNET_MODEL_NAME = "control_v11f1p_sd15_depth.pth"
MLSD_PREPROCESSOR_NODE_NAME = "M-LSDPreprocessor"

# 本地實查確認之真實單目深度預處理器契約常數 (僅於 ENABLE_REAL_DEPTH_PREPROCESSOR=true 且通過磁碟實存預檢時啟用)
DEPTH_PREPROCESSOR_PRIMARY_NODE = "DepthAnythingV2Preprocessor"
DEPTH_PREPROCESSOR_FALLBACK_NODE = "MiDaS-DepthMapPreprocessor"
ENV_PREFERRED_DEPTH_PREPROCESSOR = os.getenv(
    "PREFERRED_DEPTH_PREPROCESSOR", ""
).strip()
ENV_DEPTH_ANYTHING_V2_CKPT = os.getenv("DEPTH_ANYTHING_V2_CKPT", "").strip()
PREFERRED_DEPTH_ANYTHING_V2_CKPTS = (
    "depth_anything_v2_vits.pth",
    "depth_anything_v2_vitb.pth",
    "depth_anything_v2_vitl.pth",
    "depth_anything_v2_vitg.pth",
)
MIDAS_AUX_CKPT_FILENAME = "dpt_hybrid-midas-501f0c75.pt"
DEPTH_PREPROCESSOR_RESOLUTION = 512
MIDAS_DEFAULT_A = 6.283185307179586
MIDAS_DEFAULT_BG_THRESHOLD = 0.1
DEPTH_EXTRACT_LOAD_NODE_ID = "1"
DEPTH_EXTRACT_PROC_NODE_ID = "2"
DEPTH_EXTRACT_SAVE_NODE_ID = "3"
DEPTH_EXTRACT_FILENAME_PREFIX = "TimeMachineRawDepth"

# 離線磁碟權重與輸入暫存回收目錄常數 (Baseline v2.0 鐵律 #2)
ENV_COMFYUI_ROOT_DIR = os.getenv("COMFYUI_ROOT_DIR", "").strip()
ENV_COMFYUI_AUX_CKPTS_DIR = os.getenv("COMFYUI_AUX_CKPTS_DIR", "").strip()
ENV_COMFYUI_INPUT_DIR = os.getenv("COMFYUI_INPUT_DIR", "").strip()
DEFAULT_COMFYUI_AUX_RELATIVE_SUBPATH = (
    "custom_nodes/comfyui_controlnet_aux/ckpts"
)
DEFAULT_COMFYUI_INSTALL_SUBPATHS = (
    "ComfyUI",
    "ComfyUI-Installs/ComfyUI/ComfyUI",
)
DEFAULT_COMFYUI_INPUT_SUBPATHS = (
    "ComfyUI-Shared/input",
    "ComfyUI/input",
    "ComfyUI-Installs/ComfyUI/ComfyUI/input",
)
DEPTH_AUX_EXPECTED_RELATIVE_PATHS: Dict[str, Tuple[str, ...]] = {
    "depth_anything_v2_vits.pth": (
        "depth-anything/Depth-Anything-V2-Small/depth_anything_v2_vits.pth",
    ),
    "depth_anything_v2_vitb.pth": (
        "depth-anything/Depth-Anything-V2-Base/depth_anything_v2_vitb.pth",
    ),
    "depth_anything_v2_vitl.pth": (
        "depth-anything/Depth-Anything-V2-Large/depth_anything_v2_vitl.pth",
    ),
    "depth_anything_v2_vitg.pth": (
        "depth-anything/Depth-Anything-V2-Giant/depth_anything_v2_vitg.pth",
    ),
    MIDAS_AUX_CKPT_FILENAME: (
        f"lllyasviel/Annotators/{MIDAS_AUX_CKPT_FILENAME}",
    ),
}
_DEPTH_AUX_EXPECTED_PATHS_LOWER: Dict[str, Tuple[str, ...]] = {
    k.lower(): v for k, v in DEPTH_AUX_EXPECTED_RELATIVE_PATHS.items()
}
HF_LOCAL_DOWNLOAD_CACHE_SUBPATH = (".cache", "huggingface", "download")
# 注意：不包含 .lock（huggingface_hub/filelock 於 macOS/Linux 完成下載後會保留 .lock 檔）
INCOMPLETE_WEIGHT_SUFFIXES = (
    ".incomplete",
    ".part",
    ".tmp",
    ".download",
)
# 離線深度模型最小完整檔案門檻 (全域底線 50MB + 各官方模型實測體積下限，防截斷損毀殘檔通過預檢)
MIN_VALID_DEPTH_WEIGHT_BYTES = 50 * 1024 * 1024
DEPTH_AUX_MIN_VALID_BYTES: Dict[str, int] = {
    "depth_anything_v2_vits.pth": 80 * 1024 * 1024,
    "depth_anything_v2_vitb.pth": 300 * 1024 * 1024,
    "depth_anything_v2_vitl.pth": 1000 * 1024 * 1024,
    "depth_anything_v2_vitg.pth": 3500 * 1024 * 1024,
    MIDAS_AUX_CKPT_FILENAME: 400 * 1024 * 1024,
}
_DEPTH_AUX_MIN_VALID_BYTES_LOWER: Dict[str, int] = {
    k.lower(): v for k, v in DEPTH_AUX_MIN_VALID_BYTES.items()
}

QUEUE_STATE_RUNNING = "RUNNING"
QUEUE_STATE_PENDING = "PENDING"
QUEUE_STATE_NOT_IN_QUEUE = "NOT_IN_QUEUE"
QUEUE_STATE_QUERY_FAILED = "QUERY_FAILED"

# 安全日誌脫敏規則 (Baseline v2.0 鐵律 #1，全線性時間 O(n) 零 ReDoS 風險)：
# 1. 前後綴字元集 [A-Za-z0-9.] 與分隔符 [_-] 嚴格互斥並設上限，杜絕指數級回溯。
# 2. 區分可擴展敏感字根與僅精準匹配短鍵 (sig/key/auth)，避免誤殺 input_key/cache_key/outputs_keys。
# 3. 覆蓋多行 PEM 私鑰、轉義雙引號/單引號 JSON、一般 JSON/Python dict、HTTP Header 及 URL 編碼 Query 參數。
_SENSITIVE_EXPANDABLE_KEYS = (
    r"access_token|refresh_token|id_token|api_key|apikey|"
    r"x-goog-api-key|x-api-key|private_key|secret_key|signing_key|"
    r"client_key|master_key|encryption_key|session_key|auth_key|"
    r"auth_token|auth_header|token|secret|signature|"
    r"password|passwd|authorization|proxy-authorization|cookie|set-cookie|"
    r"credential|x-amz-credential|x-amz-signature|x-amz-security-token|"
    r"awsaccesskeyid|googleaccessid"
)
_SENSITIVE_EXACT_ONLY_KEYS = r"sig|key|auth"
_SENSITIVE_KEY_NAMES = (
    rf"(?:(?:[A-Za-z0-9.]+[_-]){{0,4}}(?:{_SENSITIVE_EXPANDABLE_KEYS})(?:[_-][A-Za-z0-9.]+){{0,3}}"
    rf"|(?:{_SENSITIVE_EXACT_ONLY_KEYS}))"
)
_SENSITIVE_HEADER_NAMES = (
    r"authorization|proxy-authorization|x-goog-api-key|x-api-key|cookie|set-cookie"
)
SENSITIVE_LOG_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
        "<REDACTED_PRIVATE_KEY>",
    ),
    (r"(xet-read-token/)[^\s\"'&?#]+", r"\1<REDACTED>"),
    (r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1<REDACTED>@"),
    (r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", r"\1<REDACTED>"),
    (r"\b(Basic\s+)[A-Za-z0-9._\-+/=]{8,}", r"\1<REDACTED>"),
    (r"\bAIza[0-9A-Za-z\-_]{20,}", "<REDACTED>"),
    (r"\bhf_[A-Za-z0-9]{10,}\b", "<REDACTED>"),
    (
        rf'((\\+)"(?:{_SENSITIVE_KEY_NAMES})\2"\s*:\s*\2")(?:\\\\\\\\|\\\\\\"|\\\\[^\\"]|\\[^\\"]|[^\\"])*(\2")',
        r"\1<REDACTED>\3",
    ),
    (
        rf"((\\+)'(?:{_SENSITIVE_KEY_NAMES})\2'\s*:\s*\2')(?:\\\\\\\\|\\\\\\'|\\\\[^\\']|\\[^\\']|[^\\'])*(\2')",
        r"\1<REDACTED>\3",
    ),
    (rf'("(?:{_SENSITIVE_KEY_NAMES})"\s*:\s*")((?:\\[\s\S]|[^"\\])*)(")', r"\1<REDACTED>\3"),
    (rf"('(?:{_SENSITIVE_KEY_NAMES})'\s*:\s*')((?:\\[\s\S]|[^'\\])*)(')", r"\1<REDACTED>\3"),
    (
        rf'((\\+)"(?:{_SENSITIVE_KEY_NAMES})\2"\s*:\s*\2")(?:\\\\\\\\|\\\\\\"|\\\\[^\\"\r\n]|\\[^\\"\r\n]|[^\\"\r\n])+$',
        r"\1<REDACTED>",
    ),
    (
        rf"((\\+)'(?:{_SENSITIVE_KEY_NAMES})\2'\s*:\s*\2')(?:\\\\\\\\|\\\\\\'|\\\\[^\\'\r\n]|\\[^\\'\r\n]|[^\\'\r\n])+$",
        r"\1<REDACTED>",
    ),
    (rf'("(?:{_SENSITIVE_KEY_NAMES})"\s*:\s*")(?:\\[^\r\n]|[^"\\\r\n])+$', r"\1<REDACTED>"),
    (rf"('(?:{_SENSITIVE_KEY_NAMES})'\s*:\s*')(?:\\[^\r\n]|[^'\\\r\n])+$", r"\1<REDACTED>"),
    (
        rf"((?<![A-Za-z0-9_\-\"'])(?:{_SENSITIVE_HEADER_NAMES})\s*:\s*)[^\r\n,}}\]\"']+",
        r"\1<REDACTED>",
    ),
    (
        rf"((?:(?<![A-Za-z0-9_.-])|(?<=%3[Ff])|(?<=%26)|(?<=%3[Bb]))(?:{_SENSITIVE_KEY_NAMES})(?:=|%3D))(?:(?!%26|%23|%20|\\[\"'])[^\s\"'&,;#])+",
        r"\1<REDACTED>",
    ),
)

DEFAULT_IPADAPTER_WEIGHT = 0.58
DEFAULT_IPADAPTER_END_AT = 0.82
DEFAULT_IPADAPTER_MODEL_FILE = "ip-adapter-plus_sd15.safetensors"
DEFAULT_CLIP_VISION_MODEL_FILE = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
REQUIRED_CLIP_VISION_ARCH_TOKENS = ("vit-h", "vit_h")
FORBIDDEN_CLIP_VISION_ARCH_TOKENS = ("bigg", "big-g", "vit-g")
PREFERRED_IPADAPTER_PRESETS = (
    "PLUS (high strength)",
    "STANDARD (medium strength)",
    "VIT-G (medium strength)",
)
# 嚴守黑名單 #5：僅允許 style transfer 風格類權重類型，徹底禁用任何含 composition 之類型
ALLOWED_IPADAPTER_STYLE_WEIGHT_TYPES = (
    "style transfer",
    "strong style transfer",
)
PREFERRED_IPADAPTER_WEIGHT_TYPES = ALLOWED_IPADAPTER_STYLE_WEIGHT_TYPES
FORBIDDEN_IPADAPTER_WEIGHT_TOKENS = ("composition",)

# IPAdapter Plus 官方 SD1.5 x CLIP Vision 嚴格配對規則 (對應本地 ip-adapter-plus_sd15.safetensors -> ViT-H)
CLIP_VISION_INSTALL_DIR = "ComfyUI/models/clip_vision/"
IPADAPTER_INSTALL_DIR = "ComfyUI/models/ipadapter/"
CONTROLNET_INSTALL_DIR = "ComfyUI/models/controlnet/"
CHECKPOINT_INSTALL_DIR = "ComfyUI/models/checkpoints/"
IPADAPTER_PRESET_CLIPVISION_RULES: Dict[str, Dict[str, Any]] = {
    "PLUS (high strength)": {
        "adapter_filename": DEFAULT_IPADAPTER_MODEL_FILE,
        "official_filename": DEFAULT_CLIP_VISION_MODEL_FILE,
        "required_arch_tokens": REQUIRED_CLIP_VISION_ARCH_TOKENS,
        "forbidden_arch_tokens": FORBIDDEN_CLIP_VISION_ARCH_TOKENS,
    },
    "STANDARD (medium strength)": {
        "adapter_filename": "ip-adapter_sd15.safetensors",
        "official_filename": DEFAULT_CLIP_VISION_MODEL_FILE,
        "required_arch_tokens": REQUIRED_CLIP_VISION_ARCH_TOKENS,
        "forbidden_arch_tokens": FORBIDDEN_CLIP_VISION_ARCH_TOKENS,
    },
    "VIT-G (medium strength)": {
        "adapter_filename": "ip-adapter_sd15_vit-G.safetensors",
        "official_filename": "CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors",
        "required_arch_tokens": FORBIDDEN_CLIP_VISION_ARCH_TOKENS,
        "forbidden_arch_tokens": REQUIRED_CLIP_VISION_ARCH_TOKENS,
    },
}

SHARED_MULTI_MODEL_CKPT_DIRS = ("annotators",)

BASE_IMAGE_NODE_ID = "1"
MASK_IMAGE_NODE_ID = "2"
MASK_TO_MASK_NODE_ID = "3"
CHECKPOINT_NODE_ID = "4"
POSITIVE_PROMPT_NODE_ID = "5"
NEGATIVE_PROMPT_NODE_ID = "6"
MLSD_LOADER_NODE_ID = "7"
MLSD_PREPROCESSOR_NODE_ID = "8"
MLSD_CONTROLNET_APPLY_NODE_ID = "9"
INPAINT_ENCODE_NODE_ID = "10"
KSAMPLER_NODE_ID = "12"
CONTROLNET_IMAGE_NODE_ID = "15"
IPADAPTER_REF_IMAGE_NODE_ID = "16"
IPADAPTER_LOADER_NODE_ID = "17"
IPADAPTER_APPLY_NODE_ID = "18"
DEPTH_IMAGE_NODE_ID = "19"
DEPTH_LOADER_NODE_ID = "20"
DEPTH_APPLY_NODE_ID = "21"
CLIP_VISION_LOADER_NODE_ID = "22"

REQUIRED_BASE_EXEC_NODE_IDS = (
    MLSD_CONTROLNET_APPLY_NODE_ID,
    INPAINT_ENCODE_NODE_ID,
)
REQUIRED_IPADAPTER_EXEC_NODE_IDS = (
    IPADAPTER_REF_IMAGE_NODE_ID,
    IPADAPTER_LOADER_NODE_ID,
    IPADAPTER_APPLY_NODE_ID,
    CLIP_VISION_LOADER_NODE_ID,
)
REQUIRED_DEPTH_EXEC_NODE_IDS = (
    DEPTH_IMAGE_NODE_ID,
    DEPTH_LOADER_NODE_ID,
    DEPTH_APPLY_NODE_ID,
)

BASE_WORKFLOW_REQUIRED_OBJECT_INFO_NODES = (
    "CheckpointLoaderSimple",
    "ControlNetLoader",
    MLSD_PREPROCESSOR_NODE_NAME,
)
IPADAPTER_REQUIRED_OBJECT_INFO_NODES = (
    "IPAdapterModelLoader",
    "CLIPVisionLoader",
    "IPAdapterAdvanced",
)
DEPTH_PREPROCESSOR_OBJECT_INFO_NODES = (
    DEPTH_PREPROCESSOR_PRIMARY_NODE,
    DEPTH_PREPROCESSOR_FALLBACK_NODE,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(BASE_DIR, "configs")

# 執行緒安全快取與提交流程互斥狀態 (含活躍心跳追蹤、近期完成寬限與自動剪枝防記憶體洩漏)
_OBJECT_INFO_CACHE_LOCK = threading.Lock()
_CACHED_NODE_OBJECT_INFO: Dict[str, Tuple[float, Dict[str, Any]]] = {}

_COMFYUI_SUBMIT_LOCK = threading.Lock()
_COMFYUI_TRACKED_STATE_LOCK = threading.Lock()
# prompt_id -> {"submitted_ts": float, "deadline_ts": float, "last_activity_ts": float, "running_since_ts": Optional[float], "expected_duration_sec": float, "has_progress_events": bool, "ws_disconnected": bool}
_IN_FLIGHT_OUR_PROMPTS: Dict[str, Dict[str, Any]] = {}
_KNOWN_LOCKED_PROMPT_IDS: Set[str] = set()
# prompt_id -> expiry_monotonic_ts (保護剛完成但 ComfyUI 尚未自 /queue 清除之瞬間競態)
_RECENTLY_COMPLETED_PROMPT_IDS: Dict[str, float] = {}
_CLEANUP_WARN_LOCK = threading.Lock()
_CLEANUP_UNAVAILABLE_WARNED = False


class ComfyUIThreadLockedError(RuntimeError):
    """當 ComfyUI 執行緒仍被執行中任務佔用或無法查詢佇列狀態時拋出，立即熔斷避免後續任務白等。"""


class ComfyUINodeExecutionError(RuntimeError):
    """攜帶精準出錯節點 ID、節點型別與中斷旗標之 ComfyUI 執行期例外，確保錯誤歸因誠實。"""

    def __init__(
        self,
        message: str,
        node_id: Optional[str] = None,
        node_type: Optional[str] = None,
        is_interrupted: bool = False,
    ):
        super().__init__(message)
        self.node_id = str(node_id) if node_id is not None else None
        self.node_type = str(node_type) if node_type is not None else None
        self.is_interrupted = bool(is_interrupted)


class DepthExtractionResult(TypedDict):
    depth_image_bytes: bytes
    preprocessor_used: str
    ckpt_used: Optional[str]
    resolution: int
    prompt_id: str
    executed_nodes: List[str]
    node_verification_source: str


class ComfyUIExecutionResult(TypedDict):
    image_bytes: bytes
    seed_used: int
    prompt_id: str
    checkpoint_used: str
    visual_reference_mode: str
    real_depth_preprocessor_enabled: bool
    ipadapter_requested: bool
    strict_enforcement_active: bool
    historical_reference_applied: bool
    ipadapter_status: str
    depth_control_requested: bool
    depth_control_applied: bool
    depth_control_status: str
    depth_image_uploaded: Optional[str]
    executed_nodes: List[str]
    node_verification_source: str
    missing_models: List[str]
    reference_image_uploaded: Optional[str]


def _sanitize_sensitive_log_text(raw_text: Any) -> str:
    """對外部節點回傳、Python 字典序列化字串或異常訊息執行零信任憑證脫敏，嚴禁明文回顯敏感資訊。"""
    sanitized = str(raw_text or "")
    for pattern, replacement in SENSITIVE_LOG_PATTERNS:
        sanitized = re.sub(
            pattern,
            replacement,
            sanitized,
            flags=re.IGNORECASE | re.MULTILINE,
        )
    return sanitized


def _validate_finite_float_range(
    param_name: str,
    raw_value: Any,
    min_val: float,
    max_val: float,
    extra_reason: str = "",
) -> float:
    """嚴格驗證浮點超參數為有限實數 (排除 bool/NaN/Inf) 且落於合法區間，杜絕繞過黑名單 #1 或零強度假陽性。"""
    if isinstance(raw_value, bool):
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "parameter": param_name,
                "message": f"參數 {param_name} 不得為布林值: {raw_value}",
            },
        )
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "parameter": param_name,
                "message": f"參數 {param_name} 非有效數值: {raw_value}",
            },
        )
    if not math.isfinite(parsed) or parsed < min_val or parsed > max_val:
        suffix = f"（{extra_reason}）" if extra_reason else ""
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "parameter": param_name,
                "value": str(raw_value),
                "allowed_range": [min_val, max_val],
                "message": (
                    f"參數 {param_name}={raw_value} 必須為有限實數且介於 "
                    f"{min_val:.2f}–{max_val:.2f}{suffix}，拒絕執行！"
                ),
            },
        )
    return parsed


def _validate_int_range(
    param_name: str,
    raw_value: Any,
    min_val: int,
    max_val: int,
    extra_reason: str = "",
) -> int:
    """嚴格驗證整數參數 (排除 bool、浮點與超界值)，違規統一拋出 HTTP 422。"""
    if isinstance(raw_value, bool) or not isinstance(raw_value, int):
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "parameter": param_name,
                "value": str(raw_value),
                "message": f"參數 {param_name} 必須為整數 (不可為布林或浮點數): {raw_value}",
            },
        )
    if raw_value < min_val or raw_value > max_val:
        suffix = f"（{extra_reason}）" if extra_reason else ""
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "parameter": param_name,
                "value": raw_value,
                "allowed_range": [min_val, max_val],
                "message": (
                    f"參數 {param_name}={raw_value} 超出合法範圍 "
                    f"[{min_val}, {max_val}]{suffix}，拒絕執行！"
                ),
            },
        )
    return raw_value


def _resolve_generation_seed(seed_override: Optional[int] = None) -> int:
    """嚴格驗證 seed_override (排除 bool/非整數/超界)，若為正整數則固定 Seed，否則依預設或隨機生成。"""
    if seed_override is not None:
        validated_seed = _validate_int_range(
            "seed_override",
            seed_override,
            ZERO_SEED_SENTINEL,
            MAX_RANDOM_SEED,
        )
        if validated_seed > ZERO_SEED_SENTINEL:
            return validated_seed
    if FIXED_DEBUG_SEED > ZERO_SEED_SENTINEL:
        return min(FIXED_DEBUG_SEED, MAX_RANDOM_SEED)
    return random.randint(MIN_RANDOM_SEED, MAX_RANDOM_SEED)


def _load_workflow_json(workflow_filename: str) -> Dict[str, Any]:
    """統一工作流 JSON 載入器：捕捉檔案缺失、JSON 損毀、I/O 異常與非字典結構，統一回傳結構化 HTTP 500。"""
    json_path = os.path.join(CONFIG_DIR, workflow_filename)
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            prompt_data = json.load(f)
    except FileNotFoundError:
        logger.error(f"❌ 找不到工作流檔案: {json_path}")
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_FILE_MISSING",
                "workflow_file": workflow_filename,
                "message": f"系統缺少 {workflow_filename}",
            },
        )
    except json.JSONDecodeError as dec_err:
        safe_err = _sanitize_sensitive_log_text(dec_err)
        logger.error(f"❌ 工作流 JSON 損毀 ({workflow_filename}): {safe_err}")
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_JSON_CORRUPTED",
                "workflow_file": workflow_filename,
                "message": f"工作流 {workflow_filename} JSON 格式損毀: {safe_err}",
            },
        )
    except OSError as io_err:
        safe_err = _sanitize_sensitive_log_text(io_err)
        logger.error(f"❌ 讀取工作流檔案失敗 ({workflow_filename}): {safe_err}")
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_FILE_READ_ERROR",
                "workflow_file": workflow_filename,
                "message": f"無法讀取工作流 {workflow_filename}: {safe_err}",
            },
        )

    if not isinstance(prompt_data, dict):
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_CONTRACT_ERROR",
                "workflow_file": workflow_filename,
                "message": f"{workflow_filename} 缺乏有效的字典結構",
            },
        )
    return prompt_data


def _get_comfyui_object_info(
    node_names: Optional[Tuple[str, ...]] = None,
    force_refresh: bool = False,
) -> Tuple[Dict[str, Any], bool]:
    """
    查詢本地 ComfyUI 節點與已安裝模型清單 (按需單節點查詢 + TTL 快取，避免全量 /object_info 逾時抖動)：
    回傳: (node_info_dict, fetch_ok)
    """
    now = time.monotonic()
    result: Dict[str, Any] = {}

    if node_names:
        fetch_ok = True
        for node_name in node_names:
            if not force_refresh:
                with _OBJECT_INFO_CACHE_LOCK:
                    cached = _CACHED_NODE_OBJECT_INFO.get(node_name)
                if cached is not None:
                    cached_ts, cached_payload = cached
                    if (now - cached_ts) < OBJECT_INFO_CACHE_TTL_SEC:
                        if cached_payload:
                            result[node_name] = cached_payload
                        continue

            try:
                resp = requests.get(
                    f"{COMFYUI_HTTP_URL}/object_info/{node_name}",
                    timeout=OBJECT_INFO_TIMEOUT_SEC,
                )
                if resp.status_code == HTTP_STATUS_OK:
                    data = resp.json()
                    if isinstance(data, dict):
                        node_payload = data.get(node_name)
                        stored_payload = (
                            node_payload
                            if isinstance(node_payload, dict)
                            else {}
                        )
                        with _OBJECT_INFO_CACHE_LOCK:
                            _CACHED_NODE_OBJECT_INFO[node_name] = (
                                time.monotonic(),
                                stored_payload,
                            )
                        if stored_payload:
                            result[node_name] = stored_payload
                    else:
                        fetch_ok = False
                else:
                    logger.warning(
                        f"⚠️ 查詢 ComfyUI /object_info/{node_name} 回傳非 200 狀態碼: {resp.status_code}"
                    )
                    fetch_ok = False
            except requests.exceptions.RequestException as e:
                logger.warning(
                    f"⚠️ 無法連線 ComfyUI /object_info/{node_name}，立即熔斷剩餘節點查詢: "
                    f"{_sanitize_sensitive_log_text(e)}"
                )
                return result, False
            except ValueError as e:
                logger.warning(
                    f"⚠️ ComfyUI /object_info/{node_name} JSON 解析失敗: {_sanitize_sensitive_log_text(e)}"
                )
                fetch_ok = False
        return result, fetch_ok

    try:
        resp = requests.get(
            f"{COMFYUI_HTTP_URL}/object_info", timeout=OBJECT_INFO_TIMEOUT_SEC
        )
        if resp.status_code == HTTP_STATUS_OK:
            data = resp.json()
            if isinstance(data, dict):
                ts_now = time.monotonic()
                with _OBJECT_INFO_CACHE_LOCK:
                    for k, v in data.items():
                        if isinstance(v, dict):
                            _CACHED_NODE_OBJECT_INFO[str(k)] = (ts_now, v)
                return data, True
    except (requests.exceptions.RequestException, ValueError) as e:
        logger.warning(
            f"⚠️ 無法查詢 ComfyUI 全量 /object_info: {_sanitize_sensitive_log_text(e)}"
        )
    return {}, False


def _extract_combo_options(
    obj_info: Dict[str, Any], node_name: str, input_key: str
) -> List[str]:
    """同時查詢節點之 required 與 optional 欄位枚舉選項 (對齊 DepthAnythingV2Preprocessor.optional.ckpt_name)。"""
    node_meta = obj_info.get(node_name)
    if not isinstance(node_meta, dict):
        return []
    input_meta = node_meta.get("input")
    if not isinstance(input_meta, dict):
        return []
    for section in ("required", "optional"):
        section_inputs = input_meta.get(section)
        if not isinstance(section_inputs, dict):
            continue
        raw_spec = section_inputs.get(input_key)
        if (
            isinstance(raw_spec, list)
            and len(raw_spec) > COMBO_OPTIONS_INDEX
            and isinstance(raw_spec[COMBO_OPTIONS_INDEX], list)
        ):
            return [str(item) for item in raw_spec[COMBO_OPTIONS_INDEX]]
    return []


def _resolve_installed_model_option(
    installed_options: List[str], target_filename: str
) -> Optional[str]:
    """支援 ComfyUI models 子目錄路徑匹配：同時接受完整相對路徑或檔名尾段一致 (不區分大小寫)，回傳下拉原生字串。"""
    target_norm = target_filename.replace("\\", "/").strip().lower()
    target_base = os.path.basename(target_norm)
    for opt in installed_options:
        opt_norm = opt.replace("\\", "/").strip().lower()
        if opt_norm == target_norm or os.path.basename(opt_norm) == target_base:
            return opt
    return None


def _prune_tracked_queue_state_locked(live_queue_ids: Set[str]) -> None:
    """於 _COMFYUI_TRACKED_STATE_LOCK 內自動剪枝已離開 ComfyUI 佇列的鎖死清單與過期完成寬限項，杜絕記憶體洩漏。"""
    now = time.monotonic()
    stale_locked = [
        pid for pid in _KNOWN_LOCKED_PROMPT_IDS if pid not in live_queue_ids
    ]
    for pid in stale_locked:
        _KNOWN_LOCKED_PROMPT_IDS.discard(pid)

    expired_recent = [
        pid
        for pid, exp_ts in _RECENTLY_COMPLETED_PROMPT_IDS.items()
        if now >= exp_ts or pid not in live_queue_ids
    ]
    for pid in expired_recent:
        _RECENTLY_COMPLETED_PROMPT_IDS.pop(pid, None)


def _inspect_comfyui_queue() -> Tuple[List[str], List[str], bool, Optional[str]]:
    """
    查詢 ComfyUI 當前 queue_running 與 queue_pending 內所有 prompt_id，並同步剪枝已清除之追蹤紀錄。
    回傳: (running_ids, pending_ids, query_ok, query_error)
    若查詢逾時或非 200，明確回傳 query_ok=False，禁止偽裝為空佇列。
    """
    running_ids: List[str] = []
    pending_ids: List[str] = []
    try:
        resp = requests.get(
            f"{COMFYUI_HTTP_URL}/queue", timeout=QUEUE_API_TIMEOUT_SEC
        )
        if resp.status_code != HTTP_STATUS_OK:
            err_msg = f"HTTP {resp.status_code}"
            logger.warning(f"⚠️ 查詢 ComfyUI /queue 失敗: {err_msg}")
            return running_ids, pending_ids, False, err_msg
        queue_data = resp.json()
        if not isinstance(queue_data, dict):
            err_msg = "回應非有效 JSON 字典"
            logger.warning(f"⚠️ 查詢 ComfyUI /queue 異常: {err_msg}")
            return running_ids, pending_ids, False, err_msg

        raw_running = queue_data.get("queue_running")
        if isinstance(raw_running, list):
            for entry in raw_running:
                if (
                    isinstance(entry, list)
                    and len(entry) >= MIN_QUEUE_ENTRY_LEN
                ):
                    running_ids.append(str(entry[QUEUE_ENTRY_PROMPT_ID_INDEX]))

        raw_pending = queue_data.get("queue_pending")
        if isinstance(raw_pending, list):
            for entry in raw_pending:
                if (
                    isinstance(entry, list)
                    and len(entry) >= MIN_QUEUE_ENTRY_LEN
                ):
                    pending_ids.append(str(entry[QUEUE_ENTRY_PROMPT_ID_INDEX]))

        live_ids = set(running_ids) | set(pending_ids)
        with _COMFYUI_TRACKED_STATE_LOCK:
            _prune_tracked_queue_state_locked(live_ids)

        return running_ids, pending_ids, True, None
    except (requests.exceptions.RequestException, ValueError) as err:
        safe_err = _sanitize_sensitive_log_text(err)
        logger.warning(f"⚠️ 查詢 ComfyUI /queue 失敗: {safe_err}")
        return running_ids, pending_ids, False, safe_err


def _wait_for_prompt_queue_exit(prompt_id: str) -> bool:
    """任務經 /history 確認完成後短暫確認 ComfyUI 已將其移出 /queue，防止下輪緊接啟動時發生競態誤判。"""
    settle_deadline = time.monotonic() + POST_COMPLETE_QUEUE_SETTLE_TIMEOUT_SEC
    while True:
        running_ids, pending_ids, query_ok, _ = _inspect_comfyui_queue()
        if query_ok and (
            prompt_id not in running_ids and prompt_id not in pending_ids
        ):
            return True
        remaining = settle_deadline - time.monotonic()
        if remaining <= ZERO_FLOAT:
            return False
        time.sleep(min(POST_COMPLETE_QUEUE_SETTLE_INTERVAL_SEC, remaining))


def _assert_comfyui_queue_healthy(
    caller_label: str, requested_timeout_sec: float = WORKFLOW_EXECUTION_TIMEOUT_SEC
) -> None:
    """
    前置佇列健康檢查 (消除 TOCTOU、停滯掩護排隊與跨任務逾時拖累)：
    1. 無法查詢 /queue -> HTTP 503 (COMFYUI_QUEUE_QUERY_FAILED)。
    2. 發現未受控或已知鎖死之殭屍任務 -> HTTP 503 (COMFYUI_QUEUE_BLOCKED_BY_EXISTING_JOB)。
    3. 針對本程序進行中受控任務：
       - 若 ALLOW_COMFYUI_CONCURRENT_QUEUEING=False (Phase 1 單執行緒保護) -> HTTP 503 (COMFYUI_BUSY_WITH_ACTIVE_JOB)；
       - 若允許併發排隊，仍強制檢查所有進行中任務未停滯 (last_activity <= 60s) 且不致拖累本次 timeout 預算。
    """
    running_ids, pending_ids, query_ok, query_error = _inspect_comfyui_queue()
    if not query_ok:
        logger.error(
            f"🚨 [{caller_label}] 無法查詢 ComfyUI /queue ({query_error})，拒絕送出新任務以免死鎖！"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "COMFYUI_QUEUE_QUERY_FAILED",
                "caller": caller_label,
                "reason": query_error,
                "message": "無法取得 ComfyUI /queue 狀態，請確認 ComfyUI 服務正常且未卡死。",
            },
        )

    now = time.monotonic()
    with _COMFYUI_TRACKED_STATE_LOCK:
        active_ours = {k: dict(v) for k, v in _IN_FLIGHT_OUR_PROMPTS.items()}
        known_locked = set(_KNOWN_LOCKED_PROMPT_IDS)
        recent_grace = {
            pid
            for pid, exp_ts in _RECENTLY_COMPLETED_PROMPT_IDS.items()
            if now < exp_ts
        }

    untracked_running = [
        pid
        for pid in running_ids
        if (pid not in active_ours and pid not in recent_grace)
        or pid in known_locked
    ]
    untracked_pending = [
        pid
        for pid in pending_ids
        if (pid not in active_ours and pid not in recent_grace)
        or pid in known_locked
    ]

    if untracked_running or untracked_pending:
        logger.error(
            f"🚨 [{caller_label}] ComfyUI 佇列存在未受控或已鎖死之殘留任務 "
            f"(running={untracked_running}, pending={untracked_pending})，拒絕送出新任務以免連環超時！"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "COMFYUI_QUEUE_BLOCKED_BY_EXISTING_JOB",
                "caller": caller_label,
                "queue_running": untracked_running,
                "queue_pending": untracked_pending,
                "message": (
                    "ComfyUI 佇列目前存在未受控或已鎖死之舊任務正在佔用執行緒。"
                    "請先檢查 ComfyUI 終端機並確認佇列清空後再試。"
                ),
            },
        )

    tracked_active_ids = [
        pid for pid in (running_ids + pending_ids) if pid in active_ours
    ]
    if not tracked_active_ids:
        return

    if not ALLOW_COMFYUI_CONCURRENT_QUEUEING:
        logger.warning(
            f"⚠️ [{caller_label}] ComfyUI 正在執行受控任務 {tracked_active_ids}，"
            "目前 ALLOW_COMFYUI_CONCURRENT_QUEUEING=False，拒絕排隊以免跨任務逾時拖累。"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "COMFYUI_BUSY_WITH_ACTIVE_JOB",
                "caller": caller_label,
                "active_prompt_ids": tracked_active_ids,
                "message": "ComfyUI 目前正在執行另一項受控任務，請待完成後重試。",
            },
        )

    running_set = set(running_ids)
    pending_set = set(pending_ids)
    unique_tracked_ids = list(dict.fromkeys(tracked_active_ids))
    stalled_ids: List[str] = []
    total_estimated_remaining_sec = ZERO_FLOAT
    history_poll_stall_sec = min(
        float(WORKFLOW_EXECUTION_TIMEOUT_SEC),
        IN_FLIGHT_NON_PROGRESS_NODE_STALL_SEC
        * IN_FLIGHT_HISTORY_POLLING_STALL_MULTIPLIER,
    )
    for pid in unique_tracked_ids:
        meta = active_ours[pid]
        deadline_ts = float(meta["deadline_ts"])
        last_activity_ts = float(meta["last_activity_ts"])
        is_running = pid in running_set
        is_pending = pid in pending_set
        is_overdue = now > deadline_ts
        has_ws_progress = bool(meta.get("has_progress_events", False))
        is_history_polling = bool(meta.get("ws_disconnected", False))
        running_since_raw = meta.get("running_since_ts")
        if is_pending and not meta.get("was_pending", False):
            with _COMFYUI_TRACKED_STATE_LOCK:
                live_entry = _IN_FLIGHT_OUR_PROMPTS.get(pid)
                if live_entry is not None:
                    live_entry["was_pending"] = True
            meta = {**meta, "was_pending": True}
        if is_running and running_since_raw is None:
            if meta.get("was_pending", False):
                # 由 PENDING 剛轉入 RUNNING 且尚未收到首筆 WS executing 事件：以轉入時刻起算，避免排隊逾 120s 瞬間誤殺
                running_since_ts = now
                with _COMFYUI_TRACKED_STATE_LOCK:
                    live_entry = _IN_FLIGHT_OUR_PROMPTS.get(pid)
                    if (
                        live_entry is not None
                        and live_entry.get("running_since_ts") is None
                    ):
                        live_entry["running_since_ts"] = now
            else:
                # 未曾經歷 PENDING 即直接卡死於啟動前：維持以 submitted_ts 起算，不重發 120s 寬限
                running_since_ts = float(meta["submitted_ts"])
        else:
            running_since_ts = (
                float(running_since_raw)
                if running_since_raw is not None
                else float(meta["submitted_ts"])
            )
        # 依執行中有效活躍時間判斷停滯：WS 正常且已進入 progress 節點 60s；無 progress 節點 120s；
        # WS 斷線改走 /history 輪詢則放寬至 300s，避免 1024px 高解析度長推論超過 120s 遭誤殺
        running_idle_sec = max(
            ZERO_FLOAT, now - max(last_activity_ts, running_since_ts)
        )
        if is_running and (
            is_overdue
            or (
                not is_history_polling
                and has_ws_progress
                and running_idle_sec > IN_FLIGHT_STALL_SUSPECT_SEC
            )
            or (
                not is_history_polling
                and not has_ws_progress
                and running_idle_sec > IN_FLIGHT_NON_PROGRESS_NODE_STALL_SEC
            )
            or (
                is_history_polling
                and running_idle_sec > history_poll_stall_sec
            )
        ):
            stalled_ids.append(pid)
        rem_deadline_sec = max(ZERO_FLOAT, deadline_ts - now)
        expected_dur = float(
            meta.get("expected_duration_sec", ESTIMATED_TYPICAL_WORKFLOW_SEC)
        )
        if is_running:
            elapsed_running = max(ZERO_FLOAT, now - running_since_ts)
            est_rem_sec = min(
                rem_deadline_sec,
                max(MIN_ESTIMATED_REMAINING_SEC, expected_dur - elapsed_running),
            )
        else:
            est_rem_sec = min(rem_deadline_sec, expected_dur)
        total_estimated_remaining_sec += est_rem_sec

    if stalled_ids:
        logger.error(
            f"🚨 [{caller_label}] 前序執行中受控任務 {stalled_ids} 逾時或無節點/進度心跳 "
            f"(progress>{IN_FLIGHT_STALL_SUSPECT_SEC:.0f}s / non-progress>{IN_FLIGHT_NON_PROGRESS_NODE_STALL_SEC:.0f}s "
            f"/ history-poll>{history_poll_stall_sec:.0f}s)，"
            "拒絕排隊以免受卡死任務拖累！"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "COMFYUI_QUEUE_STALLED_SUSPECT",
                "caller": caller_label,
                "stalled_prompt_ids": stalled_ids,
                "message": "前序受控任務長時間無進度回應，疑似卡死，拒絕新任務排隊。",
            },
        )

    if total_estimated_remaining_sec >= float(requested_timeout_sec):
        logger.warning(
            f"⚠️ [{caller_label}] 前序受控任務累計預估尚需 {total_estimated_remaining_sec:.0f}s "
            f"(共 {len(unique_tracked_ids)} 個任務)，超過本次任務逾時上限 {requested_timeout_sec:.0f}s，"
            "拒絕排隊避免於 PENDING 逾時失敗。"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "COMFYUI_QUEUE_WAIT_EXCEEDS_TIMEOUT_BUDGET",
                "caller": caller_label,
                "active_prompt_ids": unique_tracked_ids,
                "estimated_queue_remaining_sec": round(
                    total_estimated_remaining_sec, 1
                ),
                "requested_timeout_sec": float(requested_timeout_sec),
                "message": "前序進行中任務累計預估剩餘時間超過本次任務逾時預算，拒絕排隊以免跨任務逾時拖累。",
            },
        )


def _cleanup_comfyui_prompt(prompt_id: str) -> Tuple[str, bool, str]:
    """
    分層安全佇列清理與真實狀態回報器：
    回傳: (initial_state, still_locked, cleanup_summary)
    1. 查詢 /queue 失敗時保守判為 still_locked=True，不誤判為 NOT_IN_QUEUE。
    2. 對 PENDING 任務核驗 POST /queue delete 回應 200 並復核 /queue，如實回報結果。
    3. 對 RUNNING 任務僅於 ALLOW_GLOBAL_COMFYUI_INTERRUPT=True 時送出 /interrupt 並復核。
    """
    running_ids, pending_ids, query_ok, query_error = _inspect_comfyui_queue()
    if not query_ok:
        summary = f"查詢 /queue 失敗 ({query_error})，無法確認 ComfyUI 執行緒狀態，保守觸發熔斷"
        logger.error(f"🚨 [ComfyUI 逾時清理] {summary}")
        return QUEUE_STATE_QUERY_FAILED, True, summary

    if prompt_id in running_ids:
        initial_state = QUEUE_STATE_RUNNING
    elif prompt_id in pending_ids:
        initial_state = QUEUE_STATE_PENDING
    else:
        summary = "逾時瞬間任務已不在 ComfyUI /queue 中（未執行刪除）"
        logger.warning(f"⚠️ [ComfyUI 逾時清理] 任務 {prompt_id}: {summary}")
        return QUEUE_STATE_NOT_IN_QUEUE, False, summary

    if initial_state == QUEUE_STATE_PENDING:
        delete_ok = False
        delete_err: Optional[str] = None
        try:
            del_resp = requests.post(
                f"{COMFYUI_HTTP_URL}/queue",
                json={"delete": [prompt_id]},
                timeout=QUEUE_API_TIMEOUT_SEC,
            )
            if del_resp.status_code == HTTP_STATUS_OK:
                delete_ok = True
            else:
                delete_err = f"HTTP {del_resp.status_code}"
        except requests.exceptions.RequestException as err:
            delete_err = _sanitize_sensitive_log_text(err)

        post_running, post_pending, post_ok, post_err = _inspect_comfyui_queue()
        if not post_ok:
            summary = f"刪除待執行任務後復核 /queue 失敗 ({post_err})，保守判定鎖死"
            logger.error(f"🚨 [ComfyUI 逾時清理] {summary}")
            return initial_state, True, summary
        if prompt_id in post_running:
            summary = "任務於清理期間已進入 queue_running，仍在佔用執行緒"
            logger.error(f"🚨 [ComfyUI 逾時清理] {summary}")
            return initial_state, True, summary
        if prompt_id in post_pending or not delete_ok:
            summary = f"無法從 queue_pending 移除任務 {prompt_id} ({delete_err or '復核仍存在於待執行佇列'})"
            logger.error(f"🚨 [ComfyUI 逾時清理] {summary}")
            return initial_state, True, summary

        summary = f"已驗證從 queue_pending 移除任務 {prompt_id}"
        logger.warning(f"🧹 [ComfyUI 逾時清理] {summary}")
        return initial_state, False, summary

    # initial_state == QUEUE_STATE_RUNNING
    if not ALLOW_GLOBAL_COMFYUI_INTERRUPT:
        summary = (
            "ALLOW_GLOBAL_COMFYUI_INTERRUPT=False，未發送全域 /interrupt，"
            f"任務 {prompt_id} 仍滯留於 queue_running"
        )
        logger.error(f"🚨 [ComfyUI 安全保護] {summary}")
        return initial_state, True, summary

    interrupt_err: Optional[str] = None
    try:
        int_resp = requests.post(
            f"{COMFYUI_HTTP_URL}/interrupt", timeout=QUEUE_API_TIMEOUT_SEC
        )
        if int_resp.status_code != HTTP_STATUS_OK:
            interrupt_err = f"HTTP {int_resp.status_code}"
        else:
            logger.warning(
                f"🛑 [ComfyUI 逾時清理] ALLOW_GLOBAL_COMFYUI_INTERRUPT=True，已對任務 {prompt_id} 發送 POST /interrupt。"
            )
    except requests.exceptions.RequestException as err:
        interrupt_err = _sanitize_sensitive_log_text(err)

    time.sleep(POST_INTERRUPT_VERIFY_DELAY_SEC)
    post_running, _, post_ok, post_err = _inspect_comfyui_queue()
    if not post_ok:
        summary = f"發送 /interrupt 後復核 /queue 失敗 ({post_err})，保守判定鎖死"
        logger.error(f"🚨 [ComfyUI 逾時清理] {summary}")
        return initial_state, True, summary

    still_locked_running = prompt_id in post_running
    if still_locked_running:
        summary = (
            f"發送 /interrupt ({interrupt_err or 'HTTP 200'}) 後任務 {prompt_id} 仍滯留於 queue_running"
        )
        logger.error(f"🚨 [ComfyUI 執行緒鎖死警報] {summary}")
        return initial_state, True, summary

    summary = f"發送 /interrupt 後已驗證任務 {prompt_id} 離開 queue_running"
    logger.warning(f"🧹 [ComfyUI 逾時清理] {summary}")
    return initial_state, False, summary


def _collect_aux_ckpts_search_dirs() -> List[Path]:
    """組裝本地 comfyui_controlnet_aux 權重盤點目錄清單 (支援 .env 顯式路徑與常見安裝位置)。"""
    candidates: List[Path] = []
    if ENV_COMFYUI_AUX_CKPTS_DIR:
        candidates.append(Path(ENV_COMFYUI_AUX_CKPTS_DIR).expanduser())
    if ENV_COMFYUI_ROOT_DIR:
        candidates.append(
            Path(ENV_COMFYUI_ROOT_DIR).expanduser()
            / DEFAULT_COMFYUI_AUX_RELATIVE_SUBPATH
        )
    home_dir = Path.home()
    for rel_install in DEFAULT_COMFYUI_INSTALL_SUBPATHS:
        candidates.append(
            home_dir / rel_install / DEFAULT_COMFYUI_AUX_RELATIVE_SUBPATH
        )

    dedup_existing: List[Path] = []
    seen_resolved: Set[str] = set()
    for path_item in candidates:
        if path_item.is_dir():
            key = str(path_item.resolve())
            if key not in seen_resolved:
                seen_resolved.add(key)
                dedup_existing.append(path_item)
    return dedup_existing


def _collect_comfyui_input_dirs() -> List[Path]:
    """組裝 ComfyUI input/ 目錄清單，僅用於安全回收本次上傳之專屬隔離前綴 PNG 檔。"""
    candidates: List[Path] = []
    if ENV_COMFYUI_INPUT_DIR:
        candidates.append(Path(ENV_COMFYUI_INPUT_DIR).expanduser())
    if ENV_COMFYUI_ROOT_DIR:
        candidates.append(Path(ENV_COMFYUI_ROOT_DIR).expanduser() / "input")
    home_dir = Path.home()
    for rel_input in DEFAULT_COMFYUI_INPUT_SUBPATHS:
        candidates.append(home_dir / rel_input)

    dedup_existing: List[Path] = []
    seen_resolved: Set[str] = set()
    for path_item in candidates:
        if path_item.is_dir():
            key = str(path_item.resolve())
            if key not in seen_resolved:
                seen_resolved.add(key)
                dedup_existing.append(path_item)
    return dedup_existing


def _cleanup_uploaded_comfyui_inputs(
    uploaded_names: List[str], required_prefix: str
) -> None:
    """最佳努力回收本輪上傳之帶隔離前綴輸入暫存檔；若遠端或未配置 COMFYUI_INPUT_DIR 則發出可觀測告警防靜默累積。"""
    global _CLEANUP_UNAVAILABLE_WARNED
    if not CLEANUP_UPLOADED_COMFYUI_INPUTS or not uploaded_names:
        return
    clean_prefix = re.sub(r"[^A-Za-z0-9_-]", "", required_prefix)[
        :UPLOAD_PREFIX_HEX_LEN
    ]
    if not clean_prefix:
        return

    input_dirs = _collect_comfyui_input_dirs()
    if not input_dirs:
        should_warn_missing_dir = False
        with _CLEANUP_WARN_LOCK:
            if not _CLEANUP_UNAVAILABLE_WARNED:
                _CLEANUP_UNAVAILABLE_WARNED = True
                should_warn_missing_dir = True
        if should_warn_missing_dir:
            logger.warning(
                "⚠️ 未偵測到本機 ComfyUI input 目錄 (若 ComfyUI 部署於遠端或使用自訂路徑，"
                "請配置 COMFYUI_INPUT_DIR 或排程清理遠端 input/ 暫存檔，避免孤兒 PNG 累積)。"
            )
        return

    expected_start = f"{clean_prefix}_"
    cleaned_count = 0
    eligible_count = 0
    for raw_name in uploaded_names:
        safe_base = os.path.basename(str(raw_name or "").replace("\\", "/"))
        if not safe_base or safe_base != raw_name:
            continue
        if not safe_base.startswith(expected_start):
            continue
        eligible_count += 1
        for input_dir in input_dirs:
            candidate = input_dir / safe_base
            if candidate.is_file():
                try:
                    candidate.unlink()
                    cleaned_count += 1
                except OSError as unlink_err:
                    logger.debug(
                        f"清理 ComfyUI 暫存輸入檔 {safe_base} 略過: {_sanitize_sensitive_log_text(unlink_err)}"
                    )
                break

    if eligible_count > 0 and cleaned_count == 0:
        should_warn_unmatched = False
        with _CLEANUP_WARN_LOCK:
            if not _CLEANUP_UNAVAILABLE_WARNED:
                _CLEANUP_UNAVAILABLE_WARNED = True
                should_warn_unmatched = True
        if should_warn_unmatched:
            logger.warning(
                f"⚠️ 本機掃描目錄 {[str(d) for d in input_dirs]} 未找到剛上傳的暫存檔 "
                f"(prefix={clean_prefix})，請確認 COMFYUI_INPUT_DIR 是否與 ComfyUI 實際 input/ 一致。"
            )


def _has_incomplete_weight_artifacts(
    file_path: Path, resolved_path: Path
) -> bool:
    """
    精準判定目標權重檔案是否仍存在未完成下載殘檔：
    1. 目標檔名或解析後實體檔名本身不得以未完成後綴結尾 (不含 .lock，因 filelock 會合法常駐)。
    2. 檢查 file_path 同層與 resolved_path 同層 (如 HF blobs/<sha256>.incomplete) 是否存在精準對應殘檔。
    3. 檢查同層 .cache/huggingface/download/：
       - 專屬單模型倉庫目錄：掃描全部未完成殘檔 (覆蓋 {filename_hash}.{etag}.incomplete，忽略 .lock)。
       - 共享多模型倉庫目錄 (如 lllyasviel/Annotators/)：僅比對歸屬目標檔名前綴或既有 .metadata etag，
         杜絕其他無關預處理器殘檔誤殺已完整落盤之 MiDaS 權重。
    """
    for candidate_name in (file_path.name.lower(), resolved_path.name.lower()):
        if candidate_name.endswith(INCOMPLETE_WEIGHT_SUFFIXES):
            return True

    exact_targets = (
        (file_path.parent, file_path.name.lower()),
        (resolved_path.parent, resolved_path.name.lower()),
    )
    for parent_dir, base_name_low in exact_targets:
        try:
            for suffix in INCOMPLETE_WEIGHT_SUFFIXES:
                if (parent_dir / f"{base_name_low}{suffix}").exists():
                    return True
            for sibling in parent_dir.iterdir():
                sib_low = sibling.name.lower()
                if sib_low.startswith(f"{base_name_low}.") and sib_low.endswith(
                    INCOMPLETE_WEIGHT_SUFFIXES
                ):
                    return True
        except OSError:
            return True

    hf_dl_cache_dir = file_path.parent.joinpath(
        *HF_LOCAL_DOWNLOAD_CACHE_SUBPATH
    )
    if hf_dl_cache_dir.is_dir():
        is_shared_repo_dir = (
            file_path.parent.name.lower() in SHARED_MULTI_MODEL_CKPT_DIRS
        )
        target_prefix_low = f"{file_path.name.lower()}."
        target_etag_low: Optional[str] = None
        if is_shared_repo_dir:
            meta_file = hf_dl_cache_dir / f"{file_path.name}.metadata"
            if meta_file.is_file():
                try:
                    meta_lines = meta_file.read_text(
                        encoding="utf-8", errors="ignore"
                    ).splitlines()
                    if len(meta_lines) >= 2 and meta_lines[1].strip():
                        target_etag_low = meta_lines[1].strip().lower()
                except OSError:
                    target_etag_low = None
        try:
            for item in hf_dl_cache_dir.rglob("*"):
                if not item.is_file():
                    continue
                item_low = item.name.lower()
                if not item_low.endswith(INCOMPLETE_WEIGHT_SUFFIXES):
                    continue
                if not is_shared_repo_dir:
                    return True
                # 共享目錄 (如 lllyasviel/Annotators/) 僅比對歸屬目標檔名或既有 .metadata etag 之殘檔，
                # 禁止無 .metadata 或跨檔時間戳連坐誤殺手動離線落盤之合法權重 (如 dpt_hybrid-midas-501f0c75.pt)
                if item_low.startswith(target_prefix_low) or (
                    target_etag_low is not None and target_etag_low in item_low
                ):
                    return True
        except OSError:
            return True

    return False


def _verify_depth_weight_on_disk(
    proc_name: str, ckpt_name: Optional[str]
) -> Tuple[bool, Optional[str], str]:
    """
    Baseline v2.0 鐵律 #2 實體磁碟存在性硬預檢：
    嚴格依 comfyui_controlnet_aux 官方固定倉庫子目錄 (_DEPTH_AUX_EXPECTED_PATHS_LOWER，不區分大小寫比對鍵名) 核對，
    禁止盲目 rglob 比對檔名，並驗證 symlink 完整、檔案 >= MIN_VALID_DEPTH_WEIGHT_BYTES 且無未完成下載殘檔。
    """
    target_filename = (
        ckpt_name
        if proc_name == DEPTH_PREPROCESSOR_PRIMARY_NODE
        else MIDAS_AUX_CKPT_FILENAME
    )
    if not target_filename:
        return False, None, "缺少目標權重檔名"

    lookup_key = os.path.basename(target_filename.replace("\\", "/")).lower()
    expected_rel_paths = _DEPTH_AUX_EXPECTED_PATHS_LOWER.get(lookup_key)
    if not expected_rel_paths:
        return (
            False,
            None,
            f"權重 '{target_filename}' 未登錄於官方離線路徑映射表，拒絕猜測路徑或觸發自動下載",
        )

    search_dirs = _collect_aux_ckpts_search_dirs()
    if not search_dirs:
        return (
            False,
            None,
            "找不到本地 comfyui_controlnet_aux/ckpts 目錄（請於 .env 設定 COMFYUI_AUX_CKPTS_DIR 或 COMFYUI_ROOT_DIR）",
        )

    reject_notes: List[str] = []
    checked_paths: List[str] = []

    for ckpt_root in search_dirs:
        for rel_path in expected_rel_paths:
            file_path = ckpt_root / rel_path
            checked_paths.append(str(file_path))

            if not file_path.exists() and not file_path.is_symlink():
                continue

            if file_path.is_symlink() and not file_path.exists():
                reject_notes.append(f"{file_path} (斷裂 symlink)")
                continue

            try:
                resolved_path = file_path.resolve(strict=True)
            except OSError as resolve_err:
                reject_notes.append(
                    f"{file_path} (無法解析路徑: {_sanitize_sensitive_log_text(resolve_err)})"
                )
                continue

            if not resolved_path.is_file():
                reject_notes.append(f"{file_path} (非一般檔案)")
                continue

            try:
                file_size = resolved_path.stat().st_size
            except OSError as stat_err:
                reject_notes.append(
                    f"{file_path} (無法讀取狀態: {_sanitize_sensitive_log_text(stat_err)})"
                )
                continue

            min_valid_bytes = _DEPTH_AUX_MIN_VALID_BYTES_LOWER.get(
                lookup_key, MIN_VALID_DEPTH_WEIGHT_BYTES
            )
            if file_size < min_valid_bytes:
                reject_notes.append(
                    f"{file_path} (檔案過小 {file_size} B < {min_valid_bytes} B)"
                )
                continue

            if _has_incomplete_weight_artifacts(file_path, resolved_path):
                reject_notes.append(f"{file_path} (存在對應未完成下載殘檔)")
                continue

            return (
                True,
                str(file_path),
                f"已核實官方路徑離線權重 {file_path} ({file_size} B)",
            )

    checked_str = ", ".join(checked_paths)
    detail_note = (
        f"；命中但未通過驗證: {'; '.join(reject_notes)}" if reject_notes else ""
    )
    return (
        False,
        None,
        f"指定倉庫路徑未找到完整離線權重 '{target_filename}'（已核查: {checked_str}{detail_note}）",
    )


def _extract_pure_filename(raw_path_or_name: Any) -> str:
    """剝離任意目錄前綴僅保留純檔名，確保日誌與回傳 metadata 絕不外洩本機絕對路徑。"""
    normalized = str(raw_path_or_name or "").replace("\\", "/").strip()
    return os.path.basename(normalized)


def _resolve_target_inpaint_checkpoint(default_ckpt_name: str) -> str:
    """單點讀取 COMFYUI_INPAINT_CHECKPOINT（去除前後空白）；未設定或為空時沿用工作流 JSON Node 4 預設值。"""
    env_ckpt = os.getenv(ENV_COMFYUI_INPAINT_CHECKPOINT_KEY, "").strip()
    if env_ckpt:
        return env_ckpt
    fallback = str(default_ckpt_name or "").strip()
    return fallback or BASE_INPAINT_CHECKPOINT_NAME


def _is_inpainting_checkpoint_name(ckpt_name: str) -> bool:
    """檢查 Checkpoint 純檔名是否包含具名常數定義之 9-channel Inpainting 識別詞。"""
    pure_lower = _extract_pure_filename(ckpt_name).lower()
    if not pure_lower:
        return False
    return any(
        token in pure_lower for token in INPAINT_CHECKPOINT_REQUIRED_NAME_TOKENS
    )


def _collect_comfyui_checkpoint_dirs() -> List[Path]:
    """組裝本機 ComfyUI checkpoints/ 唯讀掃描目錄清單（僅供 safetensors 9-ch 檔頭加驗，絕不外洩路徑）。"""
    candidates: List[Path] = []
    env_ckpt_dir = os.getenv("COMFYUI_CHECKPOINTS_DIR", "").strip() or ENV_COMFYUI_CHECKPOINTS_DIR
    if env_ckpt_dir:
        candidates.append(Path(env_ckpt_dir).expanduser())
    if ENV_COMFYUI_ROOT_DIR:
        candidates.append(
            Path(ENV_COMFYUI_ROOT_DIR).expanduser() / "models" / "checkpoints"
        )
    home_dir = Path.home()
    for rel_subpath in DEFAULT_COMFYUI_CHECKPOINT_SUBPATHS:
        candidates.append(home_dir / rel_subpath)

    dedup_existing: List[Path] = []
    seen_resolved: Set[str] = set()
    for path_item in candidates:
        if path_item.is_dir():
            try:
                key = str(path_item.resolve())
            except OSError:
                continue
            if key not in seen_resolved:
                seen_resolved.add(key)
                dedup_existing.append(path_item)
    return dedup_existing


def _find_local_checkpoint_file(ckpt_option: str) -> Optional[Path]:
    """安全唯讀定位本機 checkpoints 目錄下之對應實體檔案（防路徑遍歷）。"""
    rel_norm = str(ckpt_option or "").replace("\\", "/").strip().lstrip("/")
    pure_name = _extract_pure_filename(ckpt_option)
    if not pure_name:
        return None

    for ckpt_dir in _collect_comfyui_checkpoint_dirs():
        try:
            base_resolved = ckpt_dir.resolve()
        except OSError:
            continue
        for candidate_rel in (rel_norm, pure_name):
            if not candidate_rel or ".." in Path(candidate_rel).parts:
                continue
            candidate_path = ckpt_dir / candidate_rel
            if not candidate_path.is_file():
                continue
            try:
                resolved_candidate = candidate_path.resolve(strict=True)
                resolved_candidate.relative_to(base_resolved)
            except (OSError, ValueError):
                continue
            return resolved_candidate
    return None


def _read_safetensors_unet_in_channels(file_path: Path) -> Optional[int]:
    """純唯讀解析 safetensors JSON 檔頭（不載入權重張量），回傳 UNet 第一層卷積 in_channels。"""
    try:
        with open(file_path, "rb") as fp:
            raw_len = fp.read(SAFETENSORS_HEADER_LEN_BYTES)
            if len(raw_len) != SAFETENSORS_HEADER_LEN_BYTES:
                return None
            header_len = int.from_bytes(raw_len, byteorder="little", signed=False)
            if header_len <= 0 or header_len > SAFETENSORS_MAX_HEADER_BYTES:
                return None
            raw_header = fp.read(header_len)
            if len(raw_header) != header_len:
                return None
        header_obj = json.loads(raw_header.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None

    if not isinstance(header_obj, dict):
        return None
    weight_meta = header_obj.get(INPAINT_UNET_INPUT_WEIGHT_KEY)
    if not isinstance(weight_meta, dict):
        return None
    shape = weight_meta.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) < INPAINT_UNET_WEIGHT_SHAPE_MIN_DIMS
    ):
        return None
    in_ch = shape[INPAINT_UNET_IN_CHANNELS_DIM_INDEX]
    if isinstance(in_ch, bool) or not isinstance(in_ch, int):
        return None
    return in_ch


def _validate_inpaint_checkpoint_9ch_guard(
    resolved_ckpt_option: str,
) -> str:
    """
    防輪迴黑名單 #1 9-channel Inpainting 底模安全門檻（Fail-Fast）：
    1. 無論本機檔案是否可直讀，檔名均須含具名常數定義之 inpainting 識別詞，嚴禁誤載 4-channel 底模。
    2. 若為 .safetensors 且可唯讀取得本機檔案，額外解析檔頭核驗 UNet in_channels == 9。
    3. 所有日誌與錯誤訊息僅回報純檔名，絕不外洩本機絕對路徑。
    """
    pure_name = _extract_pure_filename(resolved_ckpt_option)
    if not _is_inpainting_checkpoint_name(pure_name):
        logger.error(
            f"🚨 [9-Channel 底模防線攔截] 目標底模 '{pure_name}' 不含 Inpainting 識別詞 "
            f"{INPAINT_CHECKPOINT_REQUIRED_NAME_TOKENS}，疑似 4-channel 一般底模，拒絕載入！"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INPAINT_CHECKPOINT_NOT_9CH",
                "checkpoint": pure_name,
                "required_name_tokens": list(
                    INPAINT_CHECKPOINT_REQUIRED_NAME_TOKENS
                ),
                "message": (
                    f"防輪迴黑名單 #1 攔截：底模 '{pure_name}' 未符合 9-channel Inpainting 命名門檻 "
                    f"(須含 {INPAINT_CHECKPOINT_REQUIRED_NAME_TOKENS})，嚴禁誤載 4-channel 底模！"
                ),
            },
        )

    if pure_name.lower().endswith(SAFETENSORS_FILE_EXTENSION):
        local_ckpt_path = _find_local_checkpoint_file(resolved_ckpt_option)
        if local_ckpt_path is not None:
            detected_channels = _read_safetensors_unet_in_channels(
                local_ckpt_path
            )
            if (
                detected_channels is not None
                and detected_channels != INPAINT_UNET_EXPECTED_IN_CHANNELS
            ):
                logger.error(
                    f"🚨 [9-Channel 檔頭實測攔截] 底模 '{pure_name}' 實測 UNet in_channels="
                    f"{detected_channels} != {INPAINT_UNET_EXPECTED_IN_CHANNELS}，拒絕載入！"
                )
                raise HTTPException(
                    status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
                    detail={
                        "error": "INVALID_INPAINT_CHECKPOINT_CHANNEL_MISMATCH",
                        "checkpoint": pure_name,
                        "detected_in_channels": detected_channels,
                        "expected_in_channels": INPAINT_UNET_EXPECTED_IN_CHANNELS,
                        "message": (
                            f"防輪迴黑名單 #1 攔截：底模 '{pure_name}' safetensors 檔頭實測為 "
                            f"{detected_channels}-channel（需 {INPAINT_UNET_EXPECTED_IN_CHANNELS}-channel Inpainting UNet），拒絕載入！"
                        ),
                    },
                )
    return pure_name


def _validate_explicit_clip_vision_name(clip_name: str) -> Tuple[bool, str]:
    """
    顯式 CLIPVisionLoader ViT-H 配對規則驗證（對應 ip-adapter-plus_sd15.safetensors 1280 維輸入）：
    檔名純名稱（小寫）必須包含 REQUIRED_CLIP_VISION_ARCH_TOKENS (vit-h / vit_h)
    且不得包含 FORBIDDEN_CLIP_VISION_ARCH_TOKENS (bigg / big-g / vit-g)。
    """
    pure_name = _extract_pure_filename(clip_name)
    pure_lower = pure_name.lower()
    if not pure_lower:
        return False, "CLIP Vision 檔名為空"
    has_req = any(
        tok in pure_lower for tok in REQUIRED_CLIP_VISION_ARCH_TOKENS
    )
    has_forbid = any(
        tok in pure_lower for tok in FORBIDDEN_CLIP_VISION_ARCH_TOKENS
    )
    if has_req and not has_forbid:
        return True, pure_name
    return (
        False,
        (
            f"CLIP Vision 檔名 '{pure_name}' 不符合 ViT-H 配對規則 "
            f"(須含 {REQUIRED_CLIP_VISION_ARCH_TOKENS} 且禁用 {FORBIDDEN_CLIP_VISION_ARCH_TOKENS})"
        ),
    )


def _validate_clip_vision_for_preset(
    obj_info: Dict[str, Any], preset_name: str
) -> Tuple[bool, List[str], List[str]]:
    """
    向下相容輔助：核對本地 ComfyUI/models/clip_vision/ 是否安裝與指定 IPAdapter preset 相容之官方 CLIP Vision 模型。
    回傳: (是否相容就緒, 缺少之官方模型清單, 本地已檢測到之 CLIP Vision 檔案清單)
    """
    installed_clips = _extract_combo_options(
        obj_info, "CLIPVisionLoader", "clip_name"
    )
    rule = IPADAPTER_PRESET_CLIPVISION_RULES.get(preset_name)
    if not rule:
        return (
            False,
            [
                f"未登錄於官方安全配對白名單之 IPAdapter preset '{preset_name}'，拒絕靜默跳過 CLIP Vision 架構預檢"
            ],
            installed_clips,
        )

    official_name = str(rule["official_filename"])
    req_tokens = tuple(rule["required_arch_tokens"])
    forbid_tokens = tuple(rule["forbidden_arch_tokens"])

    for clip_file in installed_clips:
        clip_lower = _extract_pure_filename(clip_file).lower()
        if clip_lower == official_name.lower():
            return True, [], installed_clips
        has_req = any(tok in clip_lower for tok in req_tokens)
        has_forbid = any(tok in clip_lower for tok in forbid_tokens)
        if has_req and not has_forbid:
            return True, [], installed_clips

    return (
        False,
        [
            f"{CLIP_VISION_INSTALL_DIR}{official_name} (配對 {rule['adapter_filename']} / preset: {preset_name})"
        ],
        installed_clips,
    )


def _preflight_verify_checkpoint_exists(
    target_ckpt_name: str,
) -> str:
    """獨立預檢 Checkpoint 是否已安裝於本地 ComfyUI (支援子目錄，供 Tier 1 Inpaint 等次級入口於上傳前核對)。"""
    ckpt_info, info_ok = _get_comfyui_object_info(
        node_names=("CheckpointLoaderSimple",), force_refresh=False
    )
    resolved: Optional[str] = None
    if info_ok and ckpt_info:
        installed = _extract_combo_options(
            ckpt_info, "CheckpointLoaderSimple", "ckpt_name"
        )
        resolved = _resolve_installed_model_option(installed, target_ckpt_name)
    if not resolved:
        if not info_ok:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "COMFYUI_OBJECT_INFO_UNAVAILABLE",
                    "message": "無法連線取得 ComfyUI /object_info/CheckpointLoaderSimple，拒絕在未完成預檢前上傳圖片。",
                },
            )
        ckpt_info, info_ok = _get_comfyui_object_info(
            node_names=("CheckpointLoaderSimple",), force_refresh=True
        )
        if not info_ok or not ckpt_info:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "COMFYUI_OBJECT_INFO_UNAVAILABLE",
                    "message": "無法連線取得 ComfyUI /object_info/CheckpointLoaderSimple，拒絕在未完成預檢前上傳圖片。",
                },
            )
        installed = _extract_combo_options(
            ckpt_info, "CheckpointLoaderSimple", "ckpt_name"
        )
        resolved = _resolve_installed_model_option(installed, target_ckpt_name)
        if not resolved:
            pure_target = _extract_pure_filename(target_ckpt_name)
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "BASE_CHECKPOINT_MODEL_NOT_FOUND",
                    "required_model": pure_target,
                    "installed_checkpoints": [
                        _extract_pure_filename(c) for c in installed
                    ],
                    "message": f"本地 ComfyUI 缺少工作流所需 Checkpoint 模型 {pure_target}。",
                },
            )
    return resolved


def _preflight_verify_base_workflow_assets(
    obj_info: Dict[str, Any],
    obj_info_ok: bool,
    target_ckpt_name: str = BASE_INPAINT_CHECKPOINT_NAME,
) -> Tuple[str, str, Dict[str, Any]]:
    """
    全地貌基礎離線資產硬預檢 (支援 .env 單點切換 9-channel 底模與子目錄路徑，快取缺件時自動重整一次)：
    1. 先行攔截未通過 9-channel Inpainting 命名門檻之目標底模（嚴禁誤載 4-channel 底模）。
    2. 驗證 M-LSDPreprocessor 已註冊，且目標 Checkpoint 與 M-LSD ControlNet 存在於 ComfyUI /object_info。
    3. 通過選項核驗後執行 9-channel 安全門檻（含本機 safetensors header in_channels == 9 加驗）。
    """
    pure_target_ckpt = _extract_pure_filename(target_ckpt_name)
    if not _is_inpainting_checkpoint_name(pure_target_ckpt):
        _validate_inpaint_checkpoint_9ch_guard(target_ckpt_name)

    if obj_info_ok and not obj_info:
        obj_info, obj_info_ok = _get_comfyui_object_info(
            node_names=BASE_WORKFLOW_REQUIRED_OBJECT_INFO_NODES,
            force_refresh=True,
        )
    if not obj_info_ok or not obj_info:
        logger.error("🚨 [基礎模型預檢失敗] 無法從 ComfyUI 取得基礎節點 /object_info！")
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "COMFYUI_OBJECT_INFO_UNAVAILABLE",
                "message": "無法連線取得 ComfyUI /object_info，拒絕在未完成離線模型預檢下啟動生成。",
            },
        )

    def _check_once(
        info_map: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[str], bool]:
        has_mlsd_node = MLSD_PREPROCESSOR_NODE_NAME in info_map
        ckpts = _extract_combo_options(
            info_map, "CheckpointLoaderSimple", "ckpt_name"
        )
        cns = _extract_combo_options(
            info_map, "ControlNetLoader", "control_net_name"
        )
        return (
            _resolve_installed_model_option(ckpts, target_ckpt_name),
            _resolve_installed_model_option(cns, MLSD_CONTROLNET_MODEL_NAME),
            has_mlsd_node,
        )

    resolved_ckpt, resolved_mlsd, has_mlsd_node = _check_once(obj_info)
    if not (has_mlsd_node and resolved_ckpt and resolved_mlsd):
        refreshed, refresh_ok = _get_comfyui_object_info(
            node_names=BASE_WORKFLOW_REQUIRED_OBJECT_INFO_NODES,
            force_refresh=True,
        )
        if not refresh_ok:
            logger.error(
                "🚨 [基礎模型預檢失敗] 強制重整 ComfyUI 基礎節點 /object_info 連線失敗！"
            )
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "COMFYUI_OBJECT_INFO_UNAVAILABLE",
                    "message": "無法連線取得 ComfyUI /object_info，拒絕在未完成離線模型預檢下啟動生成。",
                },
            )
        if refreshed:
            obj_info = refreshed
            resolved_ckpt, resolved_mlsd, has_mlsd_node = _check_once(obj_info)

    if not has_mlsd_node:
        logger.error(
            f"🚨 [基礎節點預檢失敗] 本地 ComfyUI 缺少 {MLSD_PREPROCESSOR_NODE_NAME} 節點！"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "MLSD_PREPROCESSOR_NODE_MISSING",
                "required_node": MLSD_PREPROCESSOR_NODE_NAME,
                "message": f"本地 ComfyUI 未註冊必要結構節點 {MLSD_PREPROCESSOR_NODE_NAME}。",
            },
        )

    if not resolved_ckpt:
        installed_ckpts = [
            _extract_pure_filename(c)
            for c in _extract_combo_options(
                obj_info, "CheckpointLoaderSimple", "ckpt_name"
            )
        ]
        logger.error(
            f"🚨 [基礎模型預檢失敗] 本地 ComfyUI 缺少目標底模 {pure_target_ckpt} | "
            f"已安裝清單: {installed_ckpts}"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "BASE_CHECKPOINT_MODEL_NOT_FOUND",
                "required_model": pure_target_ckpt,
                "installed_checkpoints": installed_ckpts,
                "message": f"本地 ComfyUI 缺少目標 9-channel Inpainting 底模 {pure_target_ckpt}。",
            },
        )

    _validate_inpaint_checkpoint_9ch_guard(resolved_ckpt)

    if not resolved_mlsd:
        installed_cns = _extract_combo_options(
            obj_info, "ControlNetLoader", "control_net_name"
        )
        logger.error(
            f"🚨 [基礎模型預檢失敗] 本地 ComfyUI 缺少 {MLSD_CONTROLNET_MODEL_NAME} | "
            f"已安裝清單: {installed_cns}"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "MLSD_CONTROLNET_MODEL_NOT_FOUND",
                "required_model": f"{CONTROLNET_INSTALL_DIR}{MLSD_CONTROLNET_MODEL_NAME}",
                "installed_controlnets": installed_cns,
                "message": f"本地 ComfyUI 缺少基礎幾何模型 {MLSD_CONTROLNET_MODEL_NAME}。",
            },
        )

    return resolved_ckpt, resolved_mlsd, obj_info


def upload_image_to_comfyui(
    image_path: str,
    upload_prefix: Optional[str] = None,
    slot_tag: Optional[str] = None,
) -> str:
    """上傳圖片至 ComfyUI，以請求前綴＋槽位標籤隔離檔名 (防止同批次多張同名檔案互相覆寫)。"""
    upload_url = f"{COMFYUI_HTTP_URL}/upload/image"
    cleaned_prefix = (
        re.sub(r"[^A-Za-z0-9_-]", "", str(upload_prefix))[
            :UPLOAD_PREFIX_HEX_LEN
        ]
        if upload_prefix is not None
        else ""
    )
    prefix_token = cleaned_prefix or uuid.uuid4().hex[:UPLOAD_PREFIX_HEX_LEN]
    cleaned_slot = (
        re.sub(r"[^A-Za-z0-9_-]", "", str(slot_tag)).strip("_")
        if slot_tag is not None
        else ""
    )
    base_name = os.path.basename(image_path)
    isolated_filename = (
        f"{prefix_token}_{cleaned_slot}_{base_name}"
        if cleaned_slot
        else f"{prefix_token}_{base_name}"
    )
    try:
        with open(image_path, "rb") as f:
            files = {"image": (isolated_filename, f)}
            data = {"overwrite": "true"}
            response = requests.post(
                upload_url,
                files=files,
                data=data,
                timeout=UPLOAD_HTTP_TIMEOUT_SEC,
            )
            response.raise_for_status()
            resp_json = response.json()
            uploaded_name = (
                str(resp_json.get("name") or "").strip()
                if isinstance(resp_json, dict)
                else ""
            )
            if not uploaded_name:
                raise RuntimeError("ComfyUI /upload/image 回應缺少 name 欄位")
            return uploaded_name
    except Exception as e:
        safe_err = _sanitize_sensitive_log_text(e)
        logger.error(f"上傳圖片至 ComfyUI 失敗: {safe_err}")
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "COMFYUI_IMAGE_UPLOAD_FAILED",
                "message": f"上傳圖片失敗: {safe_err}",
            },
        )


def download_image(filename: str, subfolder: str, image_type: str) -> bytes:
    """使用 params 執行安全 URL 編碼並附帶顯式 timeout，防止特殊字元報錯與無限期掛起。"""
    view_url = f"{COMFYUI_HTTP_URL}/view"
    params = {
        "filename": filename,
        "subfolder": subfolder,
        "type": image_type,
    }
    try:
        img_response = requests.get(
            view_url, params=params, timeout=DOWNLOAD_HTTP_TIMEOUT_SEC
        )
        img_response.raise_for_status()
        return img_response.content
    except requests.exceptions.RequestException as err:
        safe_err = _sanitize_sensitive_log_text(err)
        logger.error(f"從 ComfyUI 下載輸出影像失敗: {safe_err}")
        raise HTTPException(
            status_code=HTTP_STATUS_BAD_GATEWAY,
            detail={
                "error": "COMFYUI_IMAGE_DOWNLOAD_FAILED",
                "message": f"從 ComfyUI 下載輸出影像失敗: {safe_err}",
            },
        )


def _build_ordered_depth_preprocessors(obj_info: Dict[str, Any]) -> List[str]:
    """依 .env 優先指定與本地 /object_info 實際註冊清單決定深度預處理器執行順序。"""
    default_order = [
        DEPTH_PREPROCESSOR_PRIMARY_NODE,
        DEPTH_PREPROCESSOR_FALLBACK_NODE,
    ]
    if ENV_PREFERRED_DEPTH_PREPROCESSOR:
        if ENV_PREFERRED_DEPTH_PREPROCESSOR not in default_order:
            raise ValueError(
                f"無效的 PREFERRED_DEPTH_PREPROCESSOR='{ENV_PREFERRED_DEPTH_PREPROCESSOR}'，"
                f"僅允許 {default_order}。"
            )
        default_order.remove(ENV_PREFERRED_DEPTH_PREPROCESSOR)
        default_order.insert(
            COMBO_OPTIONS_INDEX, ENV_PREFERRED_DEPTH_PREPROCESSOR
        )
    return [node_name for node_name in default_order if node_name in obj_info]


def _select_depth_anything_v2_ckpt(valid_ckpts: List[str]) -> str:
    """
    選擇 DepthAnythingV2 權重：
    - 若 .env 明確指定 DEPTH_ANYTHING_V2_CKPT 但不在 valid_ckpts，立即拋出 ValueError 禁止靜默忽略；
    - 否則優先回傳有效且已在官方路徑落盤的輕量權重，若皆未落盤則回傳首個有效輕量選項供磁碟預檢明示缺件。
    """
    if ENV_DEPTH_ANYTHING_V2_CKPT:
        resolved_env = (
            _resolve_installed_model_option(
                valid_ckpts, ENV_DEPTH_ANYTHING_V2_CKPT
            )
            if valid_ckpts
            else ENV_DEPTH_ANYTHING_V2_CKPT
        )
        if not resolved_env:
            raise ValueError(
                f"環境變數 DEPTH_ANYTHING_V2_CKPT='{ENV_DEPTH_ANYTHING_V2_CKPT}' "
                f"不在 ComfyUI 有效清單中: {valid_ckpts}"
            )
        return resolved_env

    ordered_valid = [
        ckpt
        for ckpt in PREFERRED_DEPTH_ANYTHING_V2_CKPTS
        if (not valid_ckpts or ckpt in valid_ckpts)
    ]
    if not ordered_valid and valid_ckpts:
        ordered_valid = list(valid_ckpts)

    for ckpt in ordered_valid:
        disk_ok, _, _ = _verify_depth_weight_on_disk(
            DEPTH_PREPROCESSOR_PRIMARY_NODE, ckpt
        )
        if disk_ok:
            return ckpt

    return ordered_valid[COMBO_OPTIONS_INDEX]


def extract_real_scene_depth_map(
    input_image_path: str,
    resolution: int = DEPTH_PREPROCESSOR_RESOLUTION,
    timeout_sec: int = DEPTH_EXTRACTION_TIMEOUT_SEC,
) -> DepthExtractionResult:
    """
    獨立真實單目深度提取器 (零改動 global_rebuild_workflow_api.json)：
    0. 入口防線：ENABLE_REAL_DEPTH_PREPROCESSOR=False (路線 A) 拒絕呼叫；嚴格檢核 resolution 與 timeout_sec。
    1. 前置佇列健康檢查 + /object_info 節點驗證 (空快取強制重整) + 官方子目錄實體磁碟硬預檢。
    2. .env 無效配置立即中止；任務遭外部中斷立即拋出 HTTP 503，不靜默啟動備援預處理器。
    """
    if not ENABLE_REAL_DEPTH_PREPROCESSOR:
        logger.error(
            f"🚨 [路線 A 防線攔截] ENABLE_REAL_DEPTH_PREPROCESSOR=False ({DEPTH_STATUS_DISABLED_ROUTE_A})，"
            "拒絕呼叫 ComfyUI 線上深度預處理節點！"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "REAL_DEPTH_PREPROCESSOR_DISABLED",
                "depth_control_status": DEPTH_STATUS_DISABLED_ROUTE_A,
                "message": (
                    "目前處於路線 A 解耦模式 (ENABLE_REAL_DEPTH_PREPROCESSOR=false)，"
                    "禁止呼叫 ComfyUI 線上深度預處理器，防止觸發未驗證之模型下載。"
                ),
            },
        )

    validated_resolution = _validate_int_range(
        "resolution",
        resolution,
        MIN_DEPTH_RESOLUTION,
        MAX_DEPTH_RESOLUTION,
    )
    validated_timeout_sec = int(
        _validate_finite_float_range(
            "timeout_sec",
            timeout_sec,
            float(MIN_DEPTH_EXTRACTION_TIMEOUT_SEC),
            float(WORKFLOW_EXECUTION_TIMEOUT_SEC),
        )
    )

    if not input_image_path or not os.path.isfile(input_image_path):
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "DEPTH_SOURCE_IMAGE_NOT_FOUND",
                "message": f"找不到深度提取來源影像: {input_image_path}",
            },
        )

    _assert_comfyui_queue_healthy(
        "extract_real_scene_depth_map",
        requested_timeout_sec=float(validated_timeout_sec),
    )

    obj_info, obj_info_ok = _get_comfyui_object_info(
        node_names=DEPTH_PREPROCESSOR_OBJECT_INFO_NODES, force_refresh=False
    )
    if obj_info_ok and not obj_info:
        obj_info, obj_info_ok = _get_comfyui_object_info(
            node_names=DEPTH_PREPROCESSOR_OBJECT_INFO_NODES, force_refresh=True
        )
    if not obj_info_ok:
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "COMFYUI_OBJECT_INFO_UNAVAILABLE",
                "message": "無法取得 ComfyUI /object_info，無法預檢深度預處理器。",
            },
        )

    try:
        candidate_preprocessors = _build_ordered_depth_preprocessors(obj_info)
    except ValueError as cfg_err:
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "DEPTH_PREPROCESSOR_CONFIG_INVALID",
                "message": str(cfg_err),
            },
        )

    if not candidate_preprocessors:
        logger.error(
            "🚨 [真實深度提取前置失敗] 本地 ComfyUI 未註冊 DepthAnythingV2Preprocessor 或 MiDaS-DepthMapPreprocessor！"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "DEPTH_PREPROCESSOR_NODE_MISSING",
                "required_nodes": [
                    DEPTH_PREPROCESSOR_PRIMARY_NODE,
                    DEPTH_PREPROCESSOR_FALLBACK_NODE,
                ],
                "message": "本地 ComfyUI 缺少真實單目深度預處理器，拒絕在無真實空間深度下退回假幾何深度圖。",
            },
        )

    # 先對候選預處理器驗證配置與官方子目錄離線權重，確認落盤後才上傳圖片
    verified_candidates: List[Tuple[str, Optional[str], str]] = []
    errors_by_preprocessor: Dict[str, str] = {}

    for proc_name in candidate_preprocessors:
        chosen_ckpt: Optional[str] = None
        if proc_name == DEPTH_PREPROCESSOR_PRIMARY_NODE:
            valid_ckpts = _extract_combo_options(
                obj_info, DEPTH_PREPROCESSOR_PRIMARY_NODE, "ckpt_name"
            )
            try:
                chosen_ckpt = _select_depth_anything_v2_ckpt(valid_ckpts)
            except ValueError as ckpt_err:
                logger.error(f"🚨 [深度權重配置無效] {proc_name}: {ckpt_err}")
                raise HTTPException(
                    status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "DEPTH_PREPROCESSOR_CONFIG_INVALID",
                        "preprocessor": proc_name,
                        "message": str(ckpt_err),
                    },
                )

        disk_ok, verified_path, disk_msg = _verify_depth_weight_on_disk(
            proc_name, chosen_ckpt
        )
        if not disk_ok:
            errors_by_preprocessor[proc_name] = disk_msg
            logger.error(
                f"🚨 [離線深度權重磁碟預檢失敗] {proc_name}: {disk_msg}"
            )
            continue

        logger.info(f"✅ [離線深度權重核實] {proc_name}: {disk_msg}")
        verified_candidates.append(
            (proc_name, chosen_ckpt, str(verified_path))
        )

    if not verified_candidates:
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "REAL_DEPTH_WEIGHT_NOT_ON_DISK",
                "errors_by_preprocessor": errors_by_preprocessor,
                "message": (
                    "本地官方倉庫路徑找不到已完整落盤的離線深度模型權重，"
                    "依 Baseline v2.0 鐵律 #2 拒絕於線上請求中觸發自動聯網下載。"
                ),
            },
        )

    batch_prefix = uuid.uuid4().hex[:UPLOAD_PREFIX_HEX_LEN]
    comfy_image_name = upload_image_to_comfyui(
        input_image_path, upload_prefix=batch_prefix
    )
    workflow_still_locked = False

    try:
        for proc_name, chosen_ckpt, _ in verified_candidates:
            client_id = str(uuid.uuid4())
            if proc_name == DEPTH_PREPROCESSOR_PRIMARY_NODE:
                proc_inputs: Dict[str, Any] = {
                    "image": [
                        DEPTH_EXTRACT_LOAD_NODE_ID,
                        DEFAULT_NODE_OUTPUT_SLOT,
                    ],
                    "ckpt_name": chosen_ckpt,
                    "resolution": validated_resolution,
                }
            else:
                proc_inputs = {
                    "image": [
                        DEPTH_EXTRACT_LOAD_NODE_ID,
                        DEFAULT_NODE_OUTPUT_SLOT,
                    ],
                    "a": MIDAS_DEFAULT_A,
                    "bg_threshold": MIDAS_DEFAULT_BG_THRESHOLD,
                    "resolution": validated_resolution,
                }

            depth_payload: Dict[str, Any] = {
                DEPTH_EXTRACT_LOAD_NODE_ID: {
                    "inputs": {"image": comfy_image_name, "upload": "image"},
                    "class_type": "LoadImage",
                    "_meta": {"title": "Raw Depth Source Image"},
                },
                DEPTH_EXTRACT_PROC_NODE_ID: {
                    "inputs": proc_inputs,
                    "class_type": proc_name,
                    "_meta": {"title": f"Real Monocular Depth ({proc_name})"},
                },
                DEPTH_EXTRACT_SAVE_NODE_ID: {
                    "inputs": {
                        "filename_prefix": DEPTH_EXTRACT_FILENAME_PREFIX,
                        "images": [
                            DEPTH_EXTRACT_PROC_NODE_ID,
                            DEFAULT_NODE_OUTPUT_SLOT,
                        ],
                    },
                    "class_type": "SaveImage",
                    "_meta": {"title": "Save Raw Scene Depth"},
                },
            }

            try:
                logger.info(
                    f"🧭 [真實單目深度提取] 呼叫本地 ComfyUI {proc_name} "
                    f"(ckpt={chosen_ckpt or 'N/A'}, Res={validated_resolution}, Timeout={validated_timeout_sec}s)..."
                )
                (
                    depth_bytes,
                    executed_nodes,
                    exec_status_str,
                    prompt_id,
                    verify_source,
                ) = _execute_comfyui_workflow(
                    client_id=client_id,
                    prompt_data=depth_payload,
                    target_node_id=DEPTH_EXTRACT_SAVE_NODE_ID,
                    timeout_sec=validated_timeout_sec,
                    caller_label=f"extract_real_scene_depth_map:{proc_name}",
                )
                executed_set = set(executed_nodes)
                if (
                    exec_status_str != COMFYUI_EXEC_STATUS_SUCCESS
                    or DEPTH_EXTRACT_PROC_NODE_ID not in executed_set
                ):
                    raise RuntimeError(
                        f"深度預處理節點未完成實證執行: status={exec_status_str}, "
                        f"source={verify_source}, executed={sorted(executed_set)}"
                    )

                logger.info(
                    f"✅ [真實單目深度提取成功] Preprocessor={proc_name} (ckpt={chosen_ckpt or 'N/A'}) | "
                    f"Res={validated_resolution} | PromptID={prompt_id} | VerifySource={verify_source} | "
                    f"ExecutedNodes={sorted(executed_set)}"
                )
                return {
                    "depth_image_bytes": depth_bytes,
                    "preprocessor_used": proc_name,
                    "ckpt_used": chosen_ckpt,
                    "resolution": validated_resolution,
                    "prompt_id": prompt_id,
                    "executed_nodes": sorted(executed_set),
                    "node_verification_source": verify_source,
                }
            except HTTPException:
                raise
            except ComfyUIThreadLockedError as lock_err:
                workflow_still_locked = True
                safe_lock_err = _sanitize_sensitive_log_text(lock_err)
                errors_by_preprocessor[proc_name] = safe_lock_err
                logger.error(
                    f"🚨 [真實單目深度提取熔斷中止] {proc_name} 仍佔用 ComfyUI 執行緒 ({safe_lock_err})，"
                    "立即中止而不再排入備援節點白等！"
                )
                raise HTTPException(
                    status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "COMFYUI_THREAD_LOCKED",
                        "errors_by_preprocessor": errors_by_preprocessor,
                        "message": safe_lock_err,
                    },
                )
            except ComfyUINodeExecutionError as node_err:
                safe_node_err = _sanitize_sensitive_log_text(node_err)
                errors_by_preprocessor[proc_name] = safe_node_err
                if node_err.is_interrupted:
                    logger.error(
                        f"🛑 [真實單目深度提取遭外部中斷] {proc_name}: {safe_node_err}，立即中止不再切換備援！"
                    )
                    raise HTTPException(
                        status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                        detail={
                            "error": "DEPTH_EXTRACTION_INTERRUPTED",
                            "preprocessor": proc_name,
                            "errors_by_preprocessor": errors_by_preprocessor,
                            "message": safe_node_err,
                        },
                    )
                logger.warning(
                    f"⚠️ [真實單目深度提取切換備援] {proc_name} 節點異常 ({safe_node_err})，嘗試下一備援預處理器..."
                )
            except TimeoutError as timeout_err:
                safe_timeout = _sanitize_sensitive_log_text(timeout_err)
                errors_by_preprocessor[proc_name] = safe_timeout
                logger.warning(
                    f"⚠️ [真實單目深度提取逾時切換備援] {proc_name}: {safe_timeout}"
                )
            except Exception as err:
                safe_err = _sanitize_sensitive_log_text(err)
                errors_by_preprocessor[proc_name] = safe_err
                logger.warning(
                    f"⚠️ [真實單目深度提取切換備援] {proc_name} 執行異常 ({safe_err})，嘗試下一備援預處理器..."
                )

        logger.error(
            f"🚨 [真實單目深度提取全部失敗] 詳細錯誤清單: {errors_by_preprocessor}"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "REAL_DEPTH_EXTRACTION_FAILED",
                "errors_by_preprocessor": errors_by_preprocessor,
                "message": (
                    "本地單目深度提取失敗，拒絕靜默退回假方盒深度圖。請檢查 ComfyUI 終端機狀態。"
                ),
            },
        )
    finally:
        if not workflow_still_locked:
            _cleanup_uploaded_comfyui_inputs([comfy_image_name], batch_prefix)


def inject_prompts(prompt_data: dict, year: str, location: str) -> None:
    """替換靜態工作流之 [YEAR] / [LOCATION] 佔位符，附帶結構防呆與注入斷言。"""
    replaced_count = 0
    for node_id, node_info in prompt_data.items():
        if not isinstance(node_info, dict):
            continue
        inputs = node_info.get("inputs")
        if (
            node_info.get("class_type") == "CLIPTextEncode"
            and isinstance(inputs, dict)
        ):
            original_text = str(inputs.get("text", ""))
            if "[YEAR]" in original_text or "[LOCATION]" in original_text:
                new_text = original_text.replace("[YEAR]", year).replace(
                    "[LOCATION]", location
                )
                inputs["text"] = new_text
                replaced_count += 1
                logger.info(
                    f"📝 成功將 Node {node_id} 的 Prompt 佔位符替換為: {year}, {location}"
                )
    if replaced_count == 0:
        raise RuntimeError(
            "❌ 工作流缺少可替換 [YEAR]/[LOCATION] 佔位符的有效 CLIPTextEncode 節點！"
        )


def inject_dynamic_prompts(
    prompt_data: dict, positive_prompt: str, negative_prompt: str
) -> None:
    """注入動態正負向 Prompt，嚴格防呆並硬斷言 Positive 與 Negative 均成功注入，禁止送出佔位文案。"""
    pos_injected = False
    neg_injected = False
    for node_id, node_info in prompt_data.items():
        if not isinstance(node_info, dict):
            continue
        inputs = node_info.get("inputs")
        if (
            node_info.get("class_type") == "CLIPTextEncode"
            and isinstance(inputs, dict)
        ):
            meta = node_info.get("_meta")
            title = str(meta.get("title", "")) if isinstance(meta, dict) else ""
            if "Positive" in title:
                inputs["text"] = str(positive_prompt)
                pos_injected = True
                logger.info(f"📝 [Node {node_id}] 注入動態正向 Prompt")
            elif "Negative" in title:
                inputs["text"] = str(negative_prompt)
                neg_injected = True
                logger.info(f"📝 [Node {node_id}] 注入動態負向 Prompt")

    missing_prompts = []
    if not pos_injected:
        missing_prompts.append("Positive Prompt (CLIPTextEncode)")
    if not neg_injected:
        missing_prompts.append("Negative Prompt (CLIPTextEncode)")
    if missing_prompts:
        raise RuntimeError(
            f"❌ 動態 Prompt 注入失敗，工作流缺少必要節點: {', '.join(missing_prompts)}"
        )


def get_save_image_node_id(prompt_data: dict) -> str:
    for node_id, node_info in prompt_data.items():
        if (
            isinstance(node_info, dict)
            and node_info.get("class_type") == "SaveImage"
            and isinstance(node_info.get("inputs"), dict)
        ):
            return str(node_id)
    raise ValueError("❌ 找不到有效的 SaveImage 節點，請檢查 JSON 檔案！")


def _bypass_ipadapter_in_payload(prompt_data: dict) -> None:
    """移除 Node 16/17/18/22，並將 KSampler (Node 12) 的 model 輸入直接連回 Node 4 Checkpoint。"""
    for _, node_info in prompt_data.items():
        if (
            isinstance(node_info, dict)
            and node_info.get("class_type") == "KSampler"
        ):
            inputs = node_info.get("inputs")
            if isinstance(inputs, dict):
                inputs["model"] = [CHECKPOINT_NODE_ID, DEFAULT_NODE_OUTPUT_SLOT]

    for rm_id in REQUIRED_IPADAPTER_EXEC_NODE_IDS:
        prompt_data.pop(rm_id, None)


def _bypass_depth_controlnet_in_payload(prompt_data: dict) -> None:
    """
    移除 Node 19/20/21，並將 KSampler (Node 12) 的 positive/negative 條件接回 Node 9 (M-LSD ControlNetApplyAdvanced)。
    於路線 A (ENABLE_REAL_DEPTH_PREPROCESSOR=False) 或地貌強度 <= 0 時潔淨繞過。
    """
    for _, node_info in prompt_data.items():
        if (
            isinstance(node_info, dict)
            and node_info.get("class_type") == "KSampler"
        ):
            inputs = node_info.get("inputs")
            if isinstance(inputs, dict):
                inputs["positive"] = [
                    MLSD_CONTROLNET_APPLY_NODE_ID,
                    POSITIVE_COND_OUTPUT_SLOT,
                ]
                inputs["negative"] = [
                    MLSD_CONTROLNET_APPLY_NODE_ID,
                    NEGATIVE_COND_OUTPUT_SLOT,
                ]

    for rm_id in REQUIRED_DEPTH_EXEC_NODE_IDS:
        prompt_data.pop(rm_id, None)


def _is_valid_node_link(
    link: Any, expected_node_id: str, expected_slot: int
) -> bool:
    """嚴格核對 ComfyUI 節點連結格式 [node_id, output_slot] (排除布林插槽與長度不符)。"""
    return (
        isinstance(link, list)
        and len(link) == MIN_NODE_LINK_PARTS
        and str(link[NODE_LINK_NODE_ID_INDEX]) == str(expected_node_id)
        and isinstance(link[NODE_LINK_OUTPUT_SLOT_INDEX], int)
        and not isinstance(link[NODE_LINK_OUTPUT_SLOT_INDEX], bool)
        and link[NODE_LINK_OUTPUT_SLOT_INDEX] == expected_slot
    )


def _prepare_depth_controlnet_plan(
    prompt_data: dict,
    obj_info: Dict[str, Any],
    depth_image_path: Optional[str],
    depth_controlnet_strength: float,
    depth_controlnet_end_percent: float,
) -> Tuple[bool, str, Optional[str]]:
    """
    上傳前之 Depth ControlNet 契約預檢與接線配置 (Nodes 19, 20, 21)：
    - 若 ENABLE_REAL_DEPTH_PREPROCESSOR=False (路線 A)，潔淨移除 Node 19/20/21 並回報 DISABLED_BY_ROUTE_A_ISOLATION。
    - 若開關開啟且 depth_controlnet_strength <= 0，潔淨移除並回報 DISABLED_BY_TERRAIN_POLICY。
    - 若開關開啟且 strength 落於 (0.0, 0.01) 零約束縫隙，直接拋出 HTTP 422 拒絕執行。
    - 若開關開啟且政策要求深度 (strength >= 0.01)：嚴格核驗檔案、模型、Node 19/20/21 內部上游接線
      及有效時間窗 (end_percent > start_percent)。
    回傳: (depth_configured, depth_status, local_depth_path_to_upload)
    """
    if not ENABLE_REAL_DEPTH_PREPROCESSOR:
        _bypass_depth_controlnet_in_payload(prompt_data)
        return False, DEPTH_STATUS_DISABLED_ROUTE_A, None

    if depth_controlnet_strength <= ZERO_FLOAT:
        _bypass_depth_controlnet_in_payload(prompt_data)
        return False, DEPTH_STATUS_DISABLED_TERRAIN, None

    if depth_controlnet_strength < MIN_ENABLED_DEPTH_STRENGTH:
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "parameter": "depth_controlnet_strength",
                "value": str(depth_controlnet_strength),
                "allowed_range": [
                    MIN_ENABLED_DEPTH_STRENGTH,
                    MAX_CONTROLNET_STRENGTH,
                ],
                "message": (
                    f"啟用 Depth ControlNet 時 depth_controlnet_strength ({depth_controlnet_strength}) "
                    f"必須 >= {MIN_ENABLED_DEPTH_STRENGTH:.2f}，拒絕 (0.00, {MIN_ENABLED_DEPTH_STRENGTH:.2f}) 零約束縫隙！"
                ),
            },
        )

    if not depth_image_path or not os.path.isfile(depth_image_path):
        logger.error(
            f"🚨 [Depth ControlNet 預檢失敗] 地形政策要求深度控制 (strength={depth_controlnet_strength:.2f})，"
            f"但缺少有效深度圖檔: {depth_image_path}"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "DEPTH_CONTROL_IMAGE_MISSING",
                "depth_controlnet_strength": float(depth_controlnet_strength),
                "message": "地形政策要求啟用深度控制，但未提供有效深度控制圖，拒絕靜默降級繞過。",
            },
        )

    installed_controlnets = _extract_combo_options(
        obj_info, "ControlNetLoader", "control_net_name"
    )
    resolved_depth_cn = _resolve_installed_model_option(
        installed_controlnets, DEPTH_CONTROLNET_MODEL_NAME
    )
    if not resolved_depth_cn:
        refreshed_cn, refresh_ok = _get_comfyui_object_info(
            node_names=("ControlNetLoader",), force_refresh=True
        )
        if not refresh_ok:
            logger.error(
                "🚨 [Depth ControlNet 預檢失敗] 強制重整 ComfyUI /object_info/ControlNetLoader 連線失敗！"
            )
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "COMFYUI_OBJECT_INFO_UNAVAILABLE",
                    "message": "無法連線取得 ComfyUI /object_info/ControlNetLoader，拒絕在未完成深度模型預檢前執行。",
                },
            )
        if refreshed_cn:
            installed_controlnets = _extract_combo_options(
                refreshed_cn, "ControlNetLoader", "control_net_name"
            )
            resolved_depth_cn = _resolve_installed_model_option(
                installed_controlnets, DEPTH_CONTROLNET_MODEL_NAME
            )

    if not resolved_depth_cn:
        logger.error(
            f"🚨 [Depth ControlNet 預檢失敗] 本地 ComfyUI 缺少 {DEPTH_CONTROLNET_MODEL_NAME} | "
            f"已安裝清單: {installed_controlnets}"
        )
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "DEPTH_CONTROLNET_MODEL_NOT_FOUND",
                "required_model": f"{CONTROLNET_INSTALL_DIR}{DEPTH_CONTROLNET_MODEL_NAME}",
                "installed_controlnets": installed_controlnets,
                "message": (
                    f"系統缺少必要之幾何深度模型 {DEPTH_CONTROLNET_MODEL_NAME}，"
                    "拒絕在無深度約束下繼續執行全地貌空間重構。"
                ),
            },
        )

    node19 = prompt_data.get(DEPTH_IMAGE_NODE_ID)
    node20 = prompt_data.get(DEPTH_LOADER_NODE_ID)
    node21 = prompt_data.get(DEPTH_APPLY_NODE_ID)
    node19_meta = node19.get("_meta") if isinstance(node19, dict) else None
    node19_title = (
        str(node19_meta.get("title", ""))
        if isinstance(node19_meta, dict)
        else ""
    )
    depth_nodes_valid = (
        isinstance(node19, dict)
        and node19.get("class_type") == "LoadImage"
        and "Depth" in node19_title
        and isinstance(node19.get("inputs"), dict)
        and isinstance(node20, dict)
        and node20.get("class_type") == "ControlNetLoader"
        and isinstance(node20.get("inputs"), dict)
        and isinstance(node21, dict)
        and node21.get("class_type") == "ControlNetApplyAdvanced"
        and isinstance(node21.get("inputs"), dict)
    )
    if not depth_nodes_valid:
        raise RuntimeError(
            "🚨 [跨檔案節點契約斷裂] global_rebuild_workflow_api.json 缺少或無效 Depth 節點 "
            "(需 Node 19 LoadImage / Node 20 ControlNetLoader / Node 21 ControlNetApplyAdvanced)！"
        )

    node21_inputs = node21["inputs"]
    depth_link_errors: List[str] = []
    if not _is_valid_node_link(
        node21_inputs.get("positive"),
        MLSD_CONTROLNET_APPLY_NODE_ID,
        POSITIVE_COND_OUTPUT_SLOT,
    ):
        depth_link_errors.append(
            f"Node 21.positive={node21_inputs.get('positive')} (需 [{MLSD_CONTROLNET_APPLY_NODE_ID!r}, {POSITIVE_COND_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        node21_inputs.get("negative"),
        MLSD_CONTROLNET_APPLY_NODE_ID,
        NEGATIVE_COND_OUTPUT_SLOT,
    ):
        depth_link_errors.append(
            f"Node 21.negative={node21_inputs.get('negative')} (需 [{MLSD_CONTROLNET_APPLY_NODE_ID!r}, {NEGATIVE_COND_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        node21_inputs.get("control_net"),
        DEPTH_LOADER_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        depth_link_errors.append(
            f"Node 21.control_net={node21_inputs.get('control_net')} (需 [{DEPTH_LOADER_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        node21_inputs.get("image"),
        DEPTH_IMAGE_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        depth_link_errors.append(
            f"Node 21.image={node21_inputs.get('image')} (需 [{DEPTH_IMAGE_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if depth_link_errors:
        raise RuntimeError(
            "🚨 [跨檔案節點契約斷裂] Depth ControlNet 上游內部接線無效: "
            + "; ".join(depth_link_errors)
        )

    depth_start_pct = _validate_finite_float_range(
        "node21.start_percent",
        node21_inputs.get("start_percent", ZERO_FLOAT),
        MIN_PERCENT_RATIO,
        MAX_PERCENT_RATIO,
        extra_reason="JSON 中 Node 21 Depth ControlNet start_percent 必須為有效比率",
    )
    if depth_controlnet_end_percent <= depth_start_pct:
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "parameter": "depth_controlnet_end_percent",
                "message": (
                    f"啟用 Depth ControlNet 時 depth_controlnet_end_percent ({depth_controlnet_end_percent:.2f}) "
                    f"必須嚴格大於 start_percent ({depth_start_pct:.2f})，拒絕零步長假陽性！"
                ),
            },
        )

    node20["inputs"]["control_net_name"] = resolved_depth_cn
    node21["inputs"]["strength"] = float(depth_controlnet_strength)
    node21["inputs"]["end_percent"] = float(depth_controlnet_end_percent)

    ksampler_inputs = prompt_data[KSAMPLER_NODE_ID]["inputs"]
    ksampler_inputs["positive"] = [
        DEPTH_APPLY_NODE_ID,
        POSITIVE_COND_OUTPUT_SLOT,
    ]
    ksampler_inputs["negative"] = [
        DEPTH_APPLY_NODE_ID,
        NEGATIVE_COND_OUTPUT_SLOT,
    ]

    logger.info(
        f"🔒 [覆寫合約] 預檢鎖定 Depth ControlNet (Node {DEPTH_APPLY_NODE_ID}) -> "
        f"Model={resolved_depth_cn}, Strength={depth_controlnet_strength:.2f}, "
        f"EndPct={depth_controlnet_end_percent:.2f}"
    )
    return True, DEPTH_STATUS_CONFIGURED_PENDING, str(depth_image_path)


def _prepare_ipadapter_conditioning_plan(
    prompt_data: dict,
    enable_ipadapter: bool,
    strict_required: bool,
    requires_direct_archival_ref: bool,
    reference_image_path: Optional[str],
    ipadapter_weight: float,
    ipadapter_end_at: float,
) -> Tuple[bool, str, List[str], Optional[str]]:
    """
    上傳前之 ComfyUI IPAdapter 顯式雙 Loader 視覺條件鏈嚴格預檢與配置 (Nodes 16, 17, 18, 22)：
    - 徹底關閉 P2-3 / 黑名單 #6：移除對 IPAdapterUnifiedLoader 黑盒之依賴，強制核驗
      Node 17 (IPAdapterModelLoader)、Node 22 (CLIPVisionLoader) 與 Node 18 (IPAdapterAdvanced)。
    - 核驗 Node 18 精準接線：model=["4", 0]、ipadapter=["17", 0]、clip_vision=["22", 0]、image=["16", 0]。
    - 透過 /object_info 實測核驗模型存在，將驗證通過的精確檔名寫入 Node 17.ipadapter_file 與 Node 22.clip_name。
    - 嚴守 ViT-H 配對規則與黑名單 #5（僅允許 style transfer 風格類，嚴禁含 composition）。
    回傳: (ipadapter_configured, ipa_status, missing_models, local_ref_path_to_upload)
    """
    if not enable_ipadapter:
        _bypass_ipadapter_in_payload(prompt_data)
        return False, IPADAPTER_STATUS_DISABLED_ISOLATION, [], None

    has_valid_ref_file = bool(
        reference_image_path and os.path.isfile(reference_image_path)
    )
    if not has_valid_ref_file:
        if strict_required and requires_direct_archival_ref:
            missing_ref = [
                "該地點屬於 DIRECT_ARCHIVAL_EVIDENCE 模式，但未能取得實體歷史參考圖上傳至 Node 16"
            ]
            logger.error(
                "🚨 [嚴格模式中止] VISUAL_REFERENCE_MODE=STRICT_REQUIRED 且需直接史料圖，但找不到實體參考圖！"
            )
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "HISTORICAL_REFERENCE_IMAGE_MISSING",
                    "historical_reference_applied": False,
                    "missing_models": missing_ref,
                    "message": "嚴格模式已中止任務：找不到符合地點與年代之實體歷史參考照片，拒絕靜默降級。",
                },
            )
        _bypass_ipadapter_in_payload(prompt_data)
        status_label = (
            IPADAPTER_STATUS_PROXY_NO_ARCHIVE
            if not requires_direct_archival_ref
            else IPADAPTER_STATUS_NO_REF_IMAGE
        )
        return False, status_label, [], None

    obj_info, obj_info_ok = _get_comfyui_object_info(
        node_names=IPADAPTER_REQUIRED_OBJECT_INFO_NODES, force_refresh=False
    )
    refreshed_once = False
    if obj_info_ok and not all(
        n in obj_info for n in IPADAPTER_REQUIRED_OBJECT_INFO_NODES
    ):
        obj_info, obj_info_ok = _get_comfyui_object_info(
            node_names=IPADAPTER_REQUIRED_OBJECT_INFO_NODES, force_refresh=True
        )
        refreshed_once = True

    if not obj_info_ok:
        logger.error(
            "🚨 [IPAdapter 預檢失敗] 無法連線取得 ComfyUI /object_info，拒絕誤判為節點缺失！"
        )
        if strict_required:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "COMFYUI_OBJECT_INFO_UNAVAILABLE",
                    "historical_reference_applied": False,
                    "message": "嚴格模式已中止：無法連線取得 ComfyUI IPAdapter 節點 /object_info。",
                },
            )
        _bypass_ipadapter_in_payload(prompt_data)
        return (
            False,
            IPADAPTER_STATUS_BYPASSED_OBJECT_INFO_UNAVAILABLE,
            ["ComfyUI /object_info 查詢失敗"],
            None,
        )

    missing_models: List[str] = []
    missing_ipa_nodes = [
        n for n in IPADAPTER_REQUIRED_OBJECT_INFO_NODES if n not in obj_info
    ]
    if missing_ipa_nodes:
        missing_models.append(
            f"ComfyUI 缺少必要 IPAdapter/CLIP 節點: {', '.join(missing_ipa_nodes)}"
        )
        if strict_required:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "IPADAPTER_NODE_MISSING",
                    "historical_reference_applied": False,
                    "missing_nodes": missing_ipa_nodes,
                    "missing_models": missing_models,
                    "message": "嚴格模式已攔截：本地 ComfyUI 缺少必要 IPAdapter/CLIP 節點，拒絕靜默降級。",
                },
            )
        _bypass_ipadapter_in_payload(prompt_data)
        return (
            False,
            IPADAPTER_STATUS_BYPASSED_MISSING_NODE,
            missing_models,
            None,
        )

    # 1. 核驗工作流 JSON 之 Node 16 / 17 / 22 / 18 顯式雙 Loader 完整契約
    node16 = prompt_data.get(IPADAPTER_REF_IMAGE_NODE_ID)
    node17 = prompt_data.get(IPADAPTER_LOADER_NODE_ID)
    node22 = prompt_data.get(CLIP_VISION_LOADER_NODE_ID)
    node18 = prompt_data.get(IPADAPTER_APPLY_NODE_ID)
    node16_meta = node16.get("_meta") if isinstance(node16, dict) else None
    node16_title = (
        str(node16_meta.get("title", ""))
        if isinstance(node16_meta, dict)
        else ""
    )
    nodes_valid = (
        isinstance(node16, dict)
        and node16.get("class_type") == "LoadImage"
        and "Historical Reference Image" in node16_title
        and isinstance(node16.get("inputs"), dict)
        and isinstance(node17, dict)
        and node17.get("class_type") == "IPAdapterModelLoader"
        and isinstance(node17.get("inputs"), dict)
        and isinstance(node22, dict)
        and node22.get("class_type") == "CLIPVisionLoader"
        and isinstance(node22.get("inputs"), dict)
        and isinstance(node18, dict)
        and node18.get("class_type") == "IPAdapterAdvanced"
        and isinstance(node18.get("inputs"), dict)
    )
    ipa_link_errors: List[str] = []
    if nodes_valid:
        node18_inputs = node18["inputs"]
        if not _is_valid_node_link(
            node18_inputs.get("model"),
            CHECKPOINT_NODE_ID,
            DEFAULT_NODE_OUTPUT_SLOT,
        ):
            ipa_link_errors.append(
                f"Node 18.model={node18_inputs.get('model')} (需 [{CHECKPOINT_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
            )
        if not _is_valid_node_link(
            node18_inputs.get("ipadapter"),
            IPADAPTER_LOADER_NODE_ID,
            DEFAULT_NODE_OUTPUT_SLOT,
        ):
            ipa_link_errors.append(
                f"Node 18.ipadapter={node18_inputs.get('ipadapter')} (需 [{IPADAPTER_LOADER_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
            )
        if not _is_valid_node_link(
            node18_inputs.get("clip_vision"),
            CLIP_VISION_LOADER_NODE_ID,
            DEFAULT_NODE_OUTPUT_SLOT,
        ):
            ipa_link_errors.append(
                f"Node 18.clip_vision={node18_inputs.get('clip_vision')} (需 [{CLIP_VISION_LOADER_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
            )
        if not _is_valid_node_link(
            node18_inputs.get("image"),
            IPADAPTER_REF_IMAGE_NODE_ID,
            DEFAULT_NODE_OUTPUT_SLOT,
        ):
            ipa_link_errors.append(
                f"Node 18.image={node18_inputs.get('image')} (需 [{IPADAPTER_REF_IMAGE_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
            )

    if not nodes_valid or ipa_link_errors:
        if not nodes_valid:
            missing_models.append(
                "JSON 缺少或無效之 Node 16 (Historical Reference Image) / Node 17 (IPAdapterModelLoader) / "
                "Node 22 (CLIPVisionLoader) / Node 18 (IPAdapterAdvanced)"
            )
        else:
            missing_models.append(
                "IPAdapter 上游內部接線無效: " + "; ".join(ipa_link_errors)
            )
        if strict_required:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "IPADAPTER_WORKFLOW_NODES_INVALID",
                    "historical_reference_applied": False,
                    "missing_models": missing_models,
                },
            )
        _bypass_ipadapter_in_payload(prompt_data)
        return (
            False,
            IPADAPTER_STATUS_BYPASSED_INVALID_NODES,
            missing_models,
            None,
        )

    ipa_start_at = _validate_finite_float_range(
        "node18.start_at",
        node18["inputs"].get("start_at", ZERO_FLOAT),
        MIN_PERCENT_RATIO,
        MAX_PERCENT_RATIO,
        extra_reason="JSON 中 Node 18 IPAdapter start_at 必須為有效比率",
    )
    if ipadapter_end_at <= ipa_start_at:
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "parameter": "ipadapter_end_at",
                "message": (
                    f"啟用 IPAdapter 時 ipadapter_end_at ({ipadapter_end_at:.2f}) "
                    f"必須嚴格大於 start_at ({ipa_start_at:.2f})，拒絕零步長假陽性！"
                ),
            },
        )

    # 2. 顯式驗證 Node 17 (IPAdapterModelLoader) 權重檔存在於 /object_info 並寫回精確選項字串
    requested_adapter = (
        str(node17["inputs"].get("ipadapter_file") or "").strip()
        or DEFAULT_IPADAPTER_MODEL_FILE
    )
    installed_adapters = _extract_combo_options(
        obj_info, "IPAdapterModelLoader", "ipadapter_file"
    )
    resolved_adapter = _resolve_installed_model_option(
        installed_adapters, requested_adapter
    )
    if not resolved_adapter and not refreshed_once:
        fresh_info, fresh_ok = _get_comfyui_object_info(
            node_names=IPADAPTER_REQUIRED_OBJECT_INFO_NODES,
            force_refresh=True,
        )
        refreshed_once = True
        if not fresh_ok:
            logger.error(
                "🚨 [IPAdapter 預檢失敗] 強制重整 ComfyUI IPAdapter /object_info 連線失敗！"
            )
            if strict_required:
                raise HTTPException(
                    status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "COMFYUI_OBJECT_INFO_UNAVAILABLE",
                        "historical_reference_applied": False,
                        "message": "嚴格模式已中止：強制重整 ComfyUI IPAdapter 節點 /object_info 連線失敗。",
                    },
                )
            _bypass_ipadapter_in_payload(prompt_data)
            return (
                False,
                IPADAPTER_STATUS_BYPASSED_OBJECT_INFO_UNAVAILABLE,
                ["ComfyUI /object_info 強制重整連線失敗"],
                None,
            )
        if fresh_info:
            obj_info = fresh_info
            installed_adapters = _extract_combo_options(
                obj_info, "IPAdapterModelLoader", "ipadapter_file"
            )
            resolved_adapter = _resolve_installed_model_option(
                installed_adapters, requested_adapter
            )

    if not resolved_adapter:
        pure_req_adapter = _extract_pure_filename(requested_adapter)
        missing_models.append(f"{IPADAPTER_INSTALL_DIR}{pure_req_adapter}")
        logger.error(
            f"🚨 [IPAdapter 權重預檢失敗] 缺少 {pure_req_adapter} | "
            f"本地已安裝: {[_extract_pure_filename(a) for a in installed_adapters] or '空目錄'}"
        )
        if strict_required:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "IPADAPTER_MODEL_NOT_FOUND",
                    "historical_reference_applied": False,
                    "missing_models": missing_models,
                    "installed_ipadapter_models": [
                        _extract_pure_filename(a) for a in installed_adapters
                    ],
                    "message": f"嚴格模式已中止：缺少 IPAdapter 權重檔 {pure_req_adapter}。",
                },
            )
        _bypass_ipadapter_in_payload(prompt_data)
        return (
            False,
            IPADAPTER_STATUS_BYPASSED_MISSING_ADAPTER,
            missing_models,
            None,
        )
    node17["inputs"]["ipadapter_file"] = resolved_adapter

    # 3. 顯式驗證 Node 22 (CLIPVisionLoader) ViT-H 配對規則與 /object_info 實存並寫回精確選項字串
    requested_clip = (
        str(node22["inputs"].get("clip_name") or "").strip()
        or DEFAULT_CLIP_VISION_MODEL_FILE
    )
    clip_name_ok, clip_name_msg = _validate_explicit_clip_vision_name(
        requested_clip
    )
    if not clip_name_ok:
        missing_models.append(clip_name_msg)
        logger.error(f"🚨 [CLIP Vision ViT-H 規則攔截] {clip_name_msg}")
        if strict_required:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "CLIP_VISION_MODEL_NOT_FOUND",
                    "historical_reference_applied": False,
                    "missing_models": missing_models,
                    "message": f"嚴格模式已中止：{clip_name_msg}",
                },
            )
        _bypass_ipadapter_in_payload(prompt_data)
        return (
            False,
            IPADAPTER_STATUS_BYPASSED_MISSING_CLIPVISION,
            missing_models,
            None,
        )

    installed_clips = _extract_combo_options(
        obj_info, "CLIPVisionLoader", "clip_name"
    )
    resolved_clip = _resolve_installed_model_option(
        installed_clips, requested_clip
    )
    if not resolved_clip and not refreshed_once:
        fresh_info, fresh_ok = _get_comfyui_object_info(
            node_names=IPADAPTER_REQUIRED_OBJECT_INFO_NODES, force_refresh=True
        )
        refreshed_once = True
        if not fresh_ok:
            logger.error(
                "🚨 [IPAdapter x CLIP Vision 預檢失敗] 強制重整 ComfyUI CLIP Vision /object_info 連線失敗！"
            )
            if strict_required:
                raise HTTPException(
                    status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "COMFYUI_OBJECT_INFO_UNAVAILABLE",
                        "historical_reference_applied": False,
                        "message": "嚴格模式已中止：強制重整 ComfyUI CLIP Vision 節點 /object_info 連線失敗。",
                    },
                )
            _bypass_ipadapter_in_payload(prompt_data)
            return (
                False,
                IPADAPTER_STATUS_BYPASSED_OBJECT_INFO_UNAVAILABLE,
                ["ComfyUI /object_info 強制重整連線失敗"],
                None,
            )
        if fresh_info:
            obj_info = fresh_info
            installed_clips = _extract_combo_options(
                obj_info, "CLIPVisionLoader", "clip_name"
            )
            resolved_clip = _resolve_installed_model_option(
                installed_clips, requested_clip
            )

    resolved_clip_valid = False
    if resolved_clip:
        resolved_clip_valid, _ = _validate_explicit_clip_vision_name(
            resolved_clip
        )

    if not resolved_clip or not resolved_clip_valid:
        pure_req_clip = _extract_pure_filename(requested_clip)
        missing_models.append(
            f"{CLIP_VISION_INSTALL_DIR}{pure_req_clip} (須符合 ViT-H 配對規則)"
        )
        logger.error(
            f"🚨 [IPAdapter x CLIP Vision 預檢失敗] 找不到符合 ViT-H 規則之 {pure_req_clip} | "
            f"本地已安裝 CLIP Vision: {[_extract_pure_filename(c) for c in installed_clips] or '空目錄'}"
        )
        if strict_required:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "CLIP_VISION_MODEL_NOT_FOUND",
                    "historical_reference_applied": False,
                    "missing_models": missing_models,
                    "installed_clip_vision_models": [
                        _extract_pure_filename(c) for c in installed_clips
                    ],
                    "message": (
                        f"嚴格模式已中止任務 (VISUAL_REFERENCE_MODE={MODE_STRICT_REQUIRED})："
                        f"CLIPVisionLoader 找不到符合 ViT-H 配對規則之 {pure_req_clip}，"
                        f"請放入 {CLIP_VISION_INSTALL_DIR} 後再啟用 IPAdapter。"
                    ),
                },
            )
        _bypass_ipadapter_in_payload(prompt_data)
        return (
            False,
            IPADAPTER_STATUS_BYPASSED_MISSING_CLIPVISION,
            missing_models,
            None,
        )
    node22["inputs"]["clip_name"] = resolved_clip

    # 4. 驗證安全 weight_type (嚴守黑名單 #5：須屬於 style transfer 風格類且嚴禁含 composition)
    raw_wt = str(node18["inputs"].get("weight_type", "")).strip()
    raw_wt_low = raw_wt.lower()
    valid_w_types = _extract_combo_options(
        obj_info, "IPAdapterAdvanced", "weight_type"
    )
    raw_wt_has_forbidden = any(
        forb in raw_wt_low for forb in FORBIDDEN_IPADAPTER_WEIGHT_TOKENS
    )
    raw_wt_in_allowed_style = raw_wt_low in ALLOWED_IPADAPTER_STYLE_WEIGHT_TYPES

    chosen_wt: Optional[str] = None
    if raw_wt and not raw_wt_has_forbidden and raw_wt_in_allowed_style:
        if valid_w_types:
            chosen_wt = next(
                (
                    wt
                    for wt in valid_w_types
                    if wt.lower() == raw_wt_low
                    and not any(
                        forb in wt.lower()
                        for forb in FORBIDDEN_IPADAPTER_WEIGHT_TOKENS
                    )
                ),
                None,
            )
        else:
            chosen_wt = raw_wt

    if not chosen_wt:
        missing_models.append(
            f"無安全之 IPAdapter weight_type (須屬於 {ALLOWED_IPADAPTER_STYLE_WEIGHT_TYPES} "
            f"且嚴禁含 {FORBIDDEN_IPADAPTER_WEIGHT_TOKENS}，"
            f"枚舉={valid_w_types or '未取得'}, JSON原值={node18['inputs'].get('weight_type')})"
        )
        logger.error(
            f"🚨 [防輪迴黑名單 #5 攔截] IPAdapter weight_type='{raw_wt}' 違反安全規則 "
            f"(允許={ALLOWED_IPADAPTER_STYLE_WEIGHT_TYPES}, 禁用詞={FORBIDDEN_IPADAPTER_WEIGHT_TOKENS})"
        )
        if strict_required:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "IPADAPTER_SAFE_WEIGHT_TYPE_UNAVAILABLE",
                    "historical_reference_applied": False,
                    "missing_models": missing_models,
                    "message": (
                        f"嚴格模式已攔截：IPAdapter weight_type='{raw_wt}' 違反防輪迴黑名單 #5 "
                        f"(僅允許 {ALLOWED_IPADAPTER_STYLE_WEIGHT_TYPES}，嚴禁含 {FORBIDDEN_IPADAPTER_WEIGHT_TOKENS})。"
                    ),
                },
            )
        _bypass_ipadapter_in_payload(prompt_data)
        return (
            False,
            IPADAPTER_STATUS_BYPASSED_NO_SAFE_WEIGHT,
            missing_models,
            None,
        )
    node18["inputs"]["weight_type"] = chosen_wt

    # 5. 強制覆寫 Node 18 權重與 end_at 並主動強制接線 KSampler.model = ["18", 0]
    node18["inputs"]["weight"] = float(ipadapter_weight)
    node18["inputs"]["end_at"] = float(ipadapter_end_at)
    prompt_data[KSAMPLER_NODE_ID]["inputs"]["model"] = [
        IPADAPTER_APPLY_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ]

    logger.info(
        f"🔒 [覆寫合約] 預檢鎖定顯式雙 Loader IPAdapter (Node {IPADAPTER_LOADER_NODE_ID}/"
        f"{CLIP_VISION_LOADER_NODE_ID}/{IPADAPTER_APPLY_NODE_ID}) -> "
        f"Adapter={_extract_pure_filename(resolved_adapter)}, "
        f"CLIPVision={_extract_pure_filename(resolved_clip)}, "
        f"Weight={ipadapter_weight:.2f}, WeightType={chosen_wt}, EndAt={ipadapter_end_at:.2f}"
    )
    return (
        True,
        IPADAPTER_STATUS_CONFIGURED_PENDING,
        [],
        str(reference_image_path),
    )


def run_comfyui_inference(
    year: str, location: str, input_image_path: str
) -> bytes:
    client_id = str(uuid.uuid4())
    if not input_image_path or not os.path.isfile(input_image_path):
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "message": f"找不到輸入圖片: {input_image_path}",
            },
        )

    prompt_data = _load_workflow_json("pass0_workflow_api.json")

    try:
        target_node_id = get_save_image_node_id(prompt_data)
        inject_prompts(prompt_data, year, location)
    except (RuntimeError, ValueError) as wf_err:
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_CONTRACT_ERROR",
                "message": _sanitize_sensitive_log_text(wf_err),
            },
        )

    load_image_inputs: Optional[Dict[str, Any]] = None
    ksampler_inputs: Optional[Dict[str, Any]] = None
    ckpt_inputs: Optional[Dict[str, Any]] = None
    for _, node_info in prompt_data.items():
        if not isinstance(node_info, dict):
            continue
        inputs = node_info.get("inputs")
        if not isinstance(inputs, dict):
            continue
        c_type = node_info.get("class_type")
        if c_type == "LoadImage" and load_image_inputs is None:
            load_image_inputs = inputs
        elif c_type == "KSampler" and ksampler_inputs is None:
            ksampler_inputs = inputs
        elif c_type == "CheckpointLoaderSimple" and ckpt_inputs is None:
            ckpt_inputs = inputs

    if load_image_inputs is None or ksampler_inputs is None:
        missing = []
        if load_image_inputs is None:
            missing.append("LoadImage")
        if ksampler_inputs is None:
            missing.append("KSampler")
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_CONTRACT_ERROR",
                "message": f"pass0_workflow_api.json 缺少必要節點: {', '.join(missing)}",
            },
        )

    _assert_comfyui_queue_healthy("run_comfyui_inference")
    if ckpt_inputs is not None:
        ckpt_target = str(
            ckpt_inputs.get("ckpt_name") or BASE_INPAINT_CHECKPOINT_NAME
        )
        ckpt_inputs["ckpt_name"] = _preflight_verify_checkpoint_exists(
            ckpt_target
        )

    logger.info(
        f"[{client_id}] 1. 正在上傳圖片至 ComfyUI (Target={location}, {year})..."
    )
    comfy_image_name = upload_image_to_comfyui(
        input_image_path, upload_prefix=client_id
    )
    load_image_inputs["image"] = comfy_image_name
    ksampler_inputs["seed"] = _resolve_generation_seed()
    workflow_still_locked = False

    try:
        img_bytes, _, _, _, _ = _execute_comfyui_workflow(
            client_id,
            prompt_data,
            target_node_id=target_node_id,
            caller_label="run_comfyui_inference",
        )
        return img_bytes
    except HTTPException:
        raise
    except ComfyUIThreadLockedError as lock_err:
        workflow_still_locked = True
        raise HTTPException(
            status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
            detail={
                "error": "COMFYUI_THREAD_LOCKED",
                "message": _sanitize_sensitive_log_text(lock_err),
            },
        )
    except TimeoutError as timeout_err:
        raise HTTPException(
            status_code=HTTP_STATUS_GATEWAY_TIMEOUT,
            detail={
                "error": "COMFYUI_EXECUTION_TIMEOUT",
                "message": _sanitize_sensitive_log_text(timeout_err),
            },
        )
    except ComfyUINodeExecutionError as node_err:
        safe_err = _sanitize_sensitive_log_text(node_err)
        logger.error(f"執行 Pass 0 推論節點失敗: {safe_err}")
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "COMFYUI_WORKFLOW_EXECUTION_FAILED",
                "node_id": node_err.node_id,
                "node_type": node_err.node_type,
                "message": safe_err,
            },
        )
    except Exception as err:
        safe_err = _sanitize_sensitive_log_text(err)
        logger.error(f"執行 Pass 0 推論失敗: {safe_err}")
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "COMFYUI_WORKFLOW_EXECUTION_FAILED",
                "message": safe_err,
            },
        )
    finally:
        if not workflow_still_locked:
            _cleanup_uploaded_comfyui_inputs([comfy_image_name], client_id)


def run_comfyui_inpaint(
    year: str,
    location: str,
    base_image_path: str,
    mask_image_path: str,
    denoise: float,
    pos_prompt: str,
    neg_prompt: str,
) -> bytes:
    client_id = str(uuid.uuid4())
    logger.info(
        f"[{client_id}] 🎨 開始執行 Tier 1 局部 Inpaint 修正 (Target={location}, {year})..."
    )

    effective_denoise = _validate_finite_float_range(
        "denoise",
        denoise,
        MIN_INPAINT_DENOISE,
        MAX_INPAINT_DENOISE,
        extra_reason="防輪迴黑名單 #1：9 通道 Inpaint 模型低去噪會引發 0.5 死灰霧化",
    )

    for label, fpath in (
        ("Base", base_image_path),
        ("Mask", mask_image_path),
    ):
        if not fpath or not os.path.isfile(fpath):
            raise HTTPException(
                status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
                detail={
                    "error": "INVALID_INFERENCE_PARAMETERS",
                    "message": f"找不到 Tier 1 {label} 影像: {fpath}",
                },
            )

    prompt_data = _load_workflow_json("inpaint_workflow_api.json")

    try:
        target_node_id = get_save_image_node_id(prompt_data)
        inject_dynamic_prompts(prompt_data, pos_prompt, neg_prompt)
    except (RuntimeError, ValueError) as wf_err:
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_CONTRACT_ERROR",
                "message": _sanitize_sensitive_log_text(wf_err),
            },
        )

    base_inputs: Optional[Dict[str, Any]] = None
    mask_inputs: Optional[Dict[str, Any]] = None
    ksampler_inputs: Optional[Dict[str, Any]] = None
    ckpt_inputs: Optional[Dict[str, Any]] = None
    inpaint_encode_node_id: Optional[str] = None

    for node_id, node_info in prompt_data.items():
        if not isinstance(node_info, dict):
            continue
        c_type = node_info.get("class_type")
        if c_type in ("VAEEncode", "SetLatentNoiseMask"):
            raise HTTPException(
                status_code=HTTP_STATUS_INTERNAL_ERROR,
                detail={
                    "error": "WORKFLOW_CONTRACT_ERROR",
                    "message": (
                        f"🚨 [防輪迴黑名單 #1 攔截] Tier 1 工作流偵測到 Node {node_id} ({c_type})，"
                        "必須使用 VAEEncodeForInpaint 隔離背景原圖！"
                    ),
                },
            )
        inputs = node_info.get("inputs")
        if not isinstance(inputs, dict):
            continue
        meta = node_info.get("_meta")
        title = str(meta.get("title", "")) if isinstance(meta, dict) else ""

        if c_type == "LoadImage":
            if "Base" in title:
                base_inputs = inputs
            elif "Mask" in title:
                mask_inputs = inputs
        elif c_type == "CheckpointLoaderSimple" and ckpt_inputs is None:
            ckpt_inputs = inputs
        elif c_type == "VAEEncodeForInpaint":
            inpaint_encode_node_id = str(node_id)
        elif c_type == "KSampler":
            inputs["seed"] = _resolve_generation_seed()
            inputs["denoise"] = effective_denoise
            ksampler_inputs = inputs

    missing_nodes = []
    if base_inputs is None:
        missing_nodes.append("Base Image")
    if mask_inputs is None:
        missing_nodes.append("Mask Image")
    if inpaint_encode_node_id is None:
        missing_nodes.append("VAEEncodeForInpaint")
    if ksampler_inputs is None:
        missing_nodes.append("KSampler")
    if missing_nodes:
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_CONTRACT_ERROR",
                "message": f"Tier 1 JSON 缺少必要節點: {', '.join(missing_nodes)}",
            },
        )

    latent_link = ksampler_inputs.get("latent_image")
    if not _is_valid_node_link(
        latent_link, inpaint_encode_node_id, DEFAULT_NODE_OUTPUT_SLOT
    ):
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_CONTRACT_ERROR",
                "message": (
                    f"🚨 [防輪迴黑名單 #1 攔截] Tier 1 KSampler.latent_image={latent_link} "
                    f"未接線至 VAEEncodeForInpaint (Node {inpaint_encode_node_id})！"
                ),
            },
        )

    # 上傳圖片前先完成佇列健康檢查與 Checkpoint 存在性預檢
    _assert_comfyui_queue_healthy("run_comfyui_inpaint")
    if ckpt_inputs is not None:
        ckpt_target = str(
            ckpt_inputs.get("ckpt_name") or BASE_INPAINT_CHECKPOINT_NAME
        )
        ckpt_inputs["ckpt_name"] = _preflight_verify_checkpoint_exists(
            ckpt_target
        )

    uploaded_inputs_for_cleanup: List[str] = []
    workflow_still_locked = False

    try:
        base_uploaded = upload_image_to_comfyui(
            base_image_path, upload_prefix=client_id, slot_tag=UPLOAD_SLOT_BASE
        )
        uploaded_inputs_for_cleanup.append(base_uploaded)

        mask_uploaded = upload_image_to_comfyui(
            mask_image_path, upload_prefix=client_id, slot_tag=UPLOAD_SLOT_MASK
        )
        uploaded_inputs_for_cleanup.append(mask_uploaded)

        base_inputs["image"] = base_uploaded
        mask_inputs["image"] = mask_uploaded

        try:
            (
                img_bytes,
                executed_nodes,
                exec_status_str,
                prompt_id,
                verify_source,
            ) = _execute_comfyui_workflow(
                client_id,
                prompt_data,
                target_node_id=target_node_id,
                caller_label="run_comfyui_inpaint",
            )
        except HTTPException:
            raise
        except ComfyUIThreadLockedError as lock_err:
            workflow_still_locked = True
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "COMFYUI_THREAD_LOCKED",
                    "message": _sanitize_sensitive_log_text(lock_err),
                },
            )
        except TimeoutError as timeout_err:
            raise HTTPException(
                status_code=HTTP_STATUS_GATEWAY_TIMEOUT,
                detail={
                    "error": "COMFYUI_EXECUTION_TIMEOUT",
                    "message": _sanitize_sensitive_log_text(timeout_err),
                },
            )
        except ComfyUINodeExecutionError as node_err:
            safe_err = _sanitize_sensitive_log_text(node_err)
            logger.error(f"執行 Tier 1 Inpaint 節點失敗: {safe_err}")
            raise HTTPException(
                status_code=HTTP_STATUS_INTERNAL_ERROR,
                detail={
                    "error": "COMFYUI_WORKFLOW_EXECUTION_FAILED",
                    "node_id": node_err.node_id,
                    "node_type": node_err.node_type,
                    "message": safe_err,
                },
            )
        except Exception as err:
            safe_err = _sanitize_sensitive_log_text(err)
            logger.error(f"執行 Tier 1 Inpaint 失敗: {safe_err}")
            raise HTTPException(
                status_code=HTTP_STATUS_INTERNAL_ERROR,
                detail={
                    "error": "COMFYUI_WORKFLOW_EXECUTION_FAILED",
                    "message": safe_err,
                },
            )

        executed_set = set(executed_nodes)
        if (
            exec_status_str != COMFYUI_EXEC_STATUS_SUCCESS
            or inpaint_encode_node_id not in executed_set
        ):
            logger.error(
                f"🚨 [Tier 1 Inpaint 執行實證未通過] status={exec_status_str} | "
                f"verify_source={verify_source} | required_node={inpaint_encode_node_id} | "
                f"executed_nodes={sorted(executed_set)}"
            )
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "INPAINT_WORKFLOW_EXECUTION_UNVERIFIED",
                    "prompt_id": prompt_id,
                    "node_verification_source": verify_source,
                    "executed_nodes": sorted(executed_set),
                    "required_node": inpaint_encode_node_id,
                    "message": (
                        f"Tier 1 Inpaint 核心節點 VAEEncodeForInpaint (Node {inpaint_encode_node_id}) "
                        "執行實證未通過，拒絕放行！"
                    ),
                },
            )

        return img_bytes
    finally:
        if not workflow_still_locked:
            _cleanup_uploaded_comfyui_inputs(
                uploaded_inputs_for_cleanup, client_id
            )


def run_comfyui_global_rebuild(
    year: str,
    location: str,
    base_image_path: str,
    mask_image_path: str,
    denoise: float = DEFAULT_DENOISE,
    controlnet_strength: float = DEFAULT_CONTROLNET_STRENGTH,
    pos_prompt: str = "",
    neg_prompt: str = "",
    controlnet_image_path: Optional[str] = None,
    controlnet_end_percent: float = DEFAULT_CONTROLNET_END_PERCENT,
    depth_image_path: Optional[str] = None,
    depth_controlnet_strength: float = ZERO_FLOAT,
    depth_controlnet_end_percent: float = DEFAULT_DEPTH_CONTROLNET_END_PERCENT,
    reference_image_path: Optional[str] = None,
    ipadapter_weight: float = DEFAULT_IPADAPTER_WEIGHT,
    ipadapter_end_at: float = DEFAULT_IPADAPTER_END_AT,
    enable_ipadapter_override: Optional[bool] = None,
    strict_visual_ref_override: Optional[bool] = None,
    requires_direct_archival_ref: bool = True,
    seed_override: Optional[int] = None,
) -> ComfyUIExecutionResult:
    """
    全地貌 ComfyUI 執行器 (嚴格遵守黑名單 #1/#5/#6、路線 A 潔淨繞過、正向有效參數驗證與上傳前全鏈路預檢)：
    1. 全面驗證浮點/整數超參數：防 NaN/bool，常駐 M-LSD 與啟用之 Depth/IPAdapter 均強制正向非零強度與步長。
    2. 上傳任何圖片前先完成：JSON 節點 ID+型別+latent_image=["10", 0] 契約核驗 -> 佇列健康斷言 -> 全離線資產預檢。
    3. 圖片上傳帶 client_id 隔離前綴，執行正常結束後於 finally 安全回收暫存輸入檔。
    4. 執行後對基礎核心節點 (Node 9 & 10)、Depth (正負雙線) 與 IPAdapter 強制實證，統一拋出結構化 HTTPException。
    """
    client_id = str(uuid.uuid4())

    effective_enable_ipa = (
        ENABLE_IPADAPTER
        if enable_ipadapter_override is None
        else bool(enable_ipadapter_override)
    )
    if not effective_enable_ipa:
        effective_strict_ref = False
        effective_mode = MODE_ISOLATION_OFF
    else:
        effective_strict_ref = (
            STRICT_ENFORCEMENT_ACTIVE
            if strict_visual_ref_override is None
            else bool(strict_visual_ref_override)
        )
        effective_mode = (
            MODE_STRICT_REQUIRED
            if effective_strict_ref
            else MODE_OPTIONAL_FALLBACK
        )

    effective_denoise = _validate_finite_float_range(
        "denoise",
        denoise,
        MIN_INPAINT_DENOISE,
        MAX_INPAINT_DENOISE,
        extra_reason="防輪迴黑名單 #1：9 通道 Inpaint 模型低去噪會引發 0.5 死灰霧化",
    )
    effective_cn_strength = _validate_finite_float_range(
        "controlnet_strength",
        controlnet_strength,
        MIN_ACTIVE_CONTROLNET_STRENGTH,
        MAX_CONTROLNET_STRENGTH,
        extra_reason="常駐 M-LSD ControlNet 強度必須大於 0",
    )
    effective_cn_end_pct = _validate_finite_float_range(
        "controlnet_end_percent",
        controlnet_end_percent,
        MIN_ACTIVE_END_PERCENT,
        MAX_PERCENT_RATIO,
        extra_reason="常駐 M-LSD ControlNet end_percent 必須大於 0",
    )
    effective_depth_strength = _validate_finite_float_range(
        "depth_controlnet_strength",
        depth_controlnet_strength,
        MIN_CONTROLNET_STRENGTH,
        MAX_CONTROLNET_STRENGTH,
    )
    if ZERO_FLOAT < effective_depth_strength < MIN_ENABLED_DEPTH_STRENGTH:
        raise HTTPException(
            status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
            detail={
                "error": "INVALID_INFERENCE_PARAMETERS",
                "parameter": "depth_controlnet_strength",
                "value": str(depth_controlnet_strength),
                "allowed_range": [
                    MIN_ENABLED_DEPTH_STRENGTH,
                    MAX_CONTROLNET_STRENGTH,
                ],
                "message": (
                    f"參數 depth_controlnet_strength={depth_controlnet_strength} 落於 "
                    f"(0.00, {MIN_ENABLED_DEPTH_STRENGTH:.2f}) 零約束縫隙；請設為 0.00 (停用) 或 "
                    f">= {MIN_ENABLED_DEPTH_STRENGTH:.2f}，拒絕執行！"
                ),
            },
        )
    depth_end_min = (
        MIN_ACTIVE_END_PERCENT
        if (
            ENABLE_REAL_DEPTH_PREPROCESSOR
            and effective_depth_strength >= MIN_ENABLED_DEPTH_STRENGTH
        )
        else MIN_PERCENT_RATIO
    )
    effective_depth_end_pct = _validate_finite_float_range(
        "depth_controlnet_end_percent",
        depth_controlnet_end_percent,
        depth_end_min,
        MAX_PERCENT_RATIO,
        extra_reason="啟用 Depth ControlNet 時 end_percent 必須大於 0",
    )
    # 與 _prepare_ipadapter_conditioning_plan() 採一致口徑：空字串或不存在路徑時不強制要求非零權重，避免 Proxy/Optional 誤報 HTTP 422
    ipa_will_activate = bool(
        effective_enable_ipa
        and reference_image_path
        and os.path.isfile(reference_image_path)
    )
    ipa_weight_min = (
        MIN_ACTIVE_IPADAPTER_WEIGHT
        if ipa_will_activate
        else MIN_IPADAPTER_WEIGHT
    )
    ipa_end_min = (
        MIN_ACTIVE_IPADAPTER_END_AT
        if ipa_will_activate
        else MIN_PERCENT_RATIO
    )
    effective_ipa_weight = _validate_finite_float_range(
        "ipadapter_weight",
        ipadapter_weight,
        ipa_weight_min,
        MAX_IPADAPTER_WEIGHT,
        extra_reason="啟用 IPAdapter 時 weight 必須大於 0",
    )
    effective_ipa_end_at = _validate_finite_float_range(
        "ipadapter_end_at",
        ipadapter_end_at,
        ipa_end_min,
        MAX_PERCENT_RATIO,
        extra_reason="啟用 IPAdapter 時 end_at 必須大於 0",
    )

    effective_ctrl_path = (
        controlnet_image_path if controlnet_image_path else base_image_path
    )
    for label, fpath in (
        ("Base Image", base_image_path),
        ("Mask Image", mask_image_path),
        ("ControlNet Image", effective_ctrl_path),
    ):
        if not fpath or not os.path.isfile(fpath):
            raise HTTPException(
                status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
                detail={
                    "error": "INVALID_INFERENCE_PARAMETERS",
                    "message": f"找不到必要輸入影像 ({label}): {fpath}",
                },
            )

    seed_to_use = _resolve_generation_seed(seed_override)
    depth_chain_label = (
        "RealDepthSurgery"
        if ENABLE_REAL_DEPTH_PREPROCESSOR
        else "DepthBypassed(RouteA)"
    )

    logger.info(
        f"[{client_id}] 🌍 開始執行 {PIPELINE_VERSION_TAG} | Target={location} ({year}) | "
        f"VisualRefMode={effective_mode} (StrictCheck={'ACTIVE' if effective_strict_ref else 'INACTIVE'}) | "
        f"VAEEncodeForInpaint + M-LSD + {depth_chain_label} + 純二值遮罩 | Seed={seed_to_use}"
    )

    prompt_data = _load_workflow_json("global_rebuild_workflow_api.json")

    try:
        target_node_id = get_save_image_node_id(prompt_data)
        inject_dynamic_prompts(prompt_data, pos_prompt, neg_prompt)
    except (RuntimeError, ValueError) as wf_err:
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_CONTRACT_ERROR",
                "message": _sanitize_sensitive_log_text(wf_err),
            },
        )

    # 步驟 A：以 Node ID + class_type + title 統一鎖定基礎節點契約、攔截黑名單 #1 並核驗 latent_image 接線
    base_node_inputs: Optional[Dict[str, Any]] = None
    mask_node_inputs: Optional[Dict[str, Any]] = None
    mask_to_mask_inputs: Optional[Dict[str, Any]] = None
    ctrl_node_inputs: Optional[Dict[str, Any]] = None
    ckpt_node_inputs: Optional[Dict[str, Any]] = None
    mlsd_loader_inputs: Optional[Dict[str, Any]] = None
    mlsd_preproc_inputs: Optional[Dict[str, Any]] = None
    mlsd_apply_inputs: Optional[Dict[str, Any]] = None
    inpaint_encode_inputs: Optional[Dict[str, Any]] = None
    ksampler_inputs_ref: Optional[Dict[str, Any]] = None

    for node_id, node_info in prompt_data.items():
        if not isinstance(node_info, dict):
            continue

        class_type = node_info.get("class_type")
        meta = node_info.get("_meta")
        title = str(meta.get("title", "")) if isinstance(meta, dict) else ""
        inputs = node_info.get("inputs")

        if class_type in ("VAEEncode", "SetLatentNoiseMask"):
            raise HTTPException(
                status_code=HTTP_STATUS_INTERNAL_ERROR,
                detail={
                    "error": "WORKFLOW_CONTRACT_ERROR",
                    "message": (
                        f"🚨 [防輪迴黑名單 #1 攔截] 偵測到 Node {node_id} ({class_type})！"
                        "9 通道 dreamshaper_8Inpainting 模型必須使用 VAEEncodeForInpaint (Node 10) 隔離背景原圖，"
                        "否則會觸發原圖 95% 複製 (Identity Copy)！"
                    ),
                },
            )

        if not isinstance(inputs, dict):
            continue

        nid_str = str(node_id)
        if class_type == "LoadImage":
            if nid_str == BASE_IMAGE_NODE_ID and "Base Image" in title:
                base_node_inputs = inputs
            elif nid_str == MASK_IMAGE_NODE_ID and "Mask Image" in title:
                mask_node_inputs = inputs
            elif (
                nid_str == CONTROLNET_IMAGE_NODE_ID
                and "ControlNet Image" in title
                and "Depth" not in title
            ):
                ctrl_node_inputs = inputs

        elif class_type == "ImageToMask" and nid_str == MASK_TO_MASK_NODE_ID:
            mask_to_mask_inputs = inputs

        elif (
            class_type == "CheckpointLoaderSimple"
            and nid_str == CHECKPOINT_NODE_ID
        ):
            ckpt_node_inputs = inputs

        elif (
            class_type == "ControlNetLoader" and nid_str == MLSD_LOADER_NODE_ID
        ):
            mlsd_loader_inputs = inputs

        elif (
            class_type == MLSD_PREPROCESSOR_NODE_NAME
            and nid_str == MLSD_PREPROCESSOR_NODE_ID
        ):
            inputs["resolution"] = STANDARD_CONTROLNET_RESOLUTION
            mlsd_preproc_inputs = inputs

        elif (
            class_type == "VAEEncodeForInpaint"
            and nid_str == INPAINT_ENCODE_NODE_ID
        ):
            inpaint_encode_inputs = inputs

        elif class_type == "KSampler" and nid_str == KSAMPLER_NODE_ID:
            inputs["seed"] = seed_to_use
            inputs["denoise"] = effective_denoise
            ksampler_inputs_ref = inputs
            logger.info(
                f"🔒 [覆寫合約] 動態定位 KSampler (Node {nid_str}) -> "
                f"Seed = {seed_to_use}, Denoise = {effective_denoise:.2f}"
            )

        elif (
            class_type == "ControlNetApplyAdvanced"
            and nid_str == MLSD_CONTROLNET_APPLY_NODE_ID
            and "Depth" not in title
        ):
            mlsd_start_pct = _validate_finite_float_range(
                "node9.start_percent",
                inputs.get("start_percent", ZERO_FLOAT),
                MIN_PERCENT_RATIO,
                MAX_PERCENT_RATIO,
                extra_reason="JSON 中 Node 9 M-LSD ControlNet start_percent 必須為有效比率",
            )
            if effective_cn_end_pct <= mlsd_start_pct:
                raise HTTPException(
                    status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
                    detail={
                        "error": "INVALID_INFERENCE_PARAMETERS",
                        "parameter": "controlnet_end_percent",
                        "message": (
                            f"M-LSD controlnet_end_percent ({effective_cn_end_pct:.2f}) "
                            f"必須嚴格大於 start_percent ({mlsd_start_pct:.2f})！"
                        ),
                    },
                )
            inputs["strength"] = effective_cn_strength
            inputs["end_percent"] = effective_cn_end_pct
            mlsd_apply_inputs = inputs
            logger.info(
                f"🔒 [覆寫合約] 動態定位 M-LSD ControlNet (Node {nid_str}) -> "
                f"Strength = {effective_cn_strength:.2f}, EndPct = {effective_cn_end_pct:.2f}"
            )

    missing_base_nodes = []
    if base_node_inputs is None:
        missing_base_nodes.append(f"Base Image (Node {BASE_IMAGE_NODE_ID})")
    if mask_node_inputs is None:
        missing_base_nodes.append(f"Mask Image (Node {MASK_IMAGE_NODE_ID})")
    if mask_to_mask_inputs is None:
        missing_base_nodes.append(f"ImageToMask (Node {MASK_TO_MASK_NODE_ID})")
    if ckpt_node_inputs is None:
        missing_base_nodes.append(
            f"CheckpointLoaderSimple (Node {CHECKPOINT_NODE_ID})"
        )
    if mlsd_loader_inputs is None:
        missing_base_nodes.append(
            f"M-LSD ControlNetLoader (Node {MLSD_LOADER_NODE_ID})"
        )
    if mlsd_preproc_inputs is None:
        missing_base_nodes.append(
            f"{MLSD_PREPROCESSOR_NODE_NAME} (Node {MLSD_PREPROCESSOR_NODE_ID})"
        )
    if mlsd_apply_inputs is None:
        missing_base_nodes.append(
            f"M-LSD ControlNetApplyAdvanced (Node {MLSD_CONTROLNET_APPLY_NODE_ID})"
        )
    if inpaint_encode_inputs is None:
        missing_base_nodes.append(
            f"VAEEncodeForInpaint (Node {INPAINT_ENCODE_NODE_ID})"
        )
    if ksampler_inputs_ref is None:
        missing_base_nodes.append(f"KSampler (Node {KSAMPLER_NODE_ID})")
    if ctrl_node_inputs is None:
        missing_base_nodes.append(
            f"ControlNet Image (Node {CONTROLNET_IMAGE_NODE_ID})"
        )

    if missing_base_nodes:
        err_msg = f"global_rebuild_workflow_api.json 缺少或無效節點: {', '.join(missing_base_nodes)}"
        logger.error(f"🚨 [API 注入硬性斷言失敗] {err_msg}")
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={"error": "WORKFLOW_CONTRACT_ERROR", "message": err_msg},
        )

    # 常駐基礎鏈路 (Node 3 / 8 / 9 / 10) 與 KSampler.latent_image 統一嚴格上游接線核驗
    base_link_errors: List[str] = []
    if not _is_valid_node_link(
        mask_to_mask_inputs.get("image"),
        MASK_IMAGE_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        base_link_errors.append(
            f"Node {MASK_TO_MASK_NODE_ID}.image={mask_to_mask_inputs.get('image')} (需 [{MASK_IMAGE_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        mlsd_preproc_inputs.get("image"),
        CONTROLNET_IMAGE_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        base_link_errors.append(
            f"Node {MLSD_PREPROCESSOR_NODE_ID}.image={mlsd_preproc_inputs.get('image')} (需 [{CONTROLNET_IMAGE_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        mlsd_apply_inputs.get("positive"),
        POSITIVE_PROMPT_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        base_link_errors.append(
            f"Node {MLSD_CONTROLNET_APPLY_NODE_ID}.positive={mlsd_apply_inputs.get('positive')} (需 [{POSITIVE_PROMPT_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        mlsd_apply_inputs.get("negative"),
        NEGATIVE_PROMPT_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        base_link_errors.append(
            f"Node {MLSD_CONTROLNET_APPLY_NODE_ID}.negative={mlsd_apply_inputs.get('negative')} (需 [{NEGATIVE_PROMPT_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        mlsd_apply_inputs.get("control_net"),
        MLSD_LOADER_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        base_link_errors.append(
            f"Node {MLSD_CONTROLNET_APPLY_NODE_ID}.control_net={mlsd_apply_inputs.get('control_net')} (需 [{MLSD_LOADER_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        mlsd_apply_inputs.get("image"),
        MLSD_PREPROCESSOR_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        base_link_errors.append(
            f"Node {MLSD_CONTROLNET_APPLY_NODE_ID}.image={mlsd_apply_inputs.get('image')} (需 [{MLSD_PREPROCESSOR_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        inpaint_encode_inputs.get("pixels"),
        BASE_IMAGE_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        base_link_errors.append(
            f"Node {INPAINT_ENCODE_NODE_ID}.pixels={inpaint_encode_inputs.get('pixels')} (需 [{BASE_IMAGE_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        inpaint_encode_inputs.get("vae"),
        CHECKPOINT_NODE_ID,
        CHECKPOINT_VAE_OUTPUT_SLOT,
    ):
        base_link_errors.append(
            f"Node {INPAINT_ENCODE_NODE_ID}.vae={inpaint_encode_inputs.get('vae')} (需 [{CHECKPOINT_NODE_ID!r}, {CHECKPOINT_VAE_OUTPUT_SLOT}])"
        )
    if not _is_valid_node_link(
        inpaint_encode_inputs.get("mask"),
        MASK_TO_MASK_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    ):
        base_link_errors.append(
            f"Node {INPAINT_ENCODE_NODE_ID}.mask={inpaint_encode_inputs.get('mask')} (需 [{MASK_TO_MASK_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    ksampler_latent_link = ksampler_inputs_ref.get("latent_image")
    ksampler_uses_inpaint_latent = _is_valid_node_link(
        ksampler_latent_link,
        INPAINT_ENCODE_NODE_ID,
        DEFAULT_NODE_OUTPUT_SLOT,
    )
    if not ksampler_uses_inpaint_latent:
        base_link_errors.append(
            f"KSampler.latent_image={ksampler_latent_link} (需 [{INPAINT_ENCODE_NODE_ID!r}, {DEFAULT_NODE_OUTPUT_SLOT}])"
        )
    if base_link_errors:
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_CONTRACT_ERROR",
                "message": (
                    "🚨 [常駐基礎鏈路接線契約斷裂] " + "; ".join(base_link_errors)
                ),
            },
        )

    # 步驟 B：確認 ComfyUI 佇列健康並完成全鏈路離線資產預檢 (尚未上傳任何圖片，避免孤兒殘檔)
    _assert_comfyui_queue_healthy(
        "run_comfyui_global_rebuild",
        requested_timeout_sec=float(WORKFLOW_EXECUTION_TIMEOUT_SEC),
    )

    json_default_ckpt = (
        str(
            ckpt_node_inputs.get("ckpt_name") or BASE_INPAINT_CHECKPOINT_NAME
        ).strip()
        or BASE_INPAINT_CHECKPOINT_NAME
    )
    target_ckpt_name = _resolve_target_inpaint_checkpoint(json_default_ckpt)

    base_obj_info, base_obj_ok = _get_comfyui_object_info(
        node_names=BASE_WORKFLOW_REQUIRED_OBJECT_INFO_NODES, force_refresh=False
    )
    resolved_ckpt_name, resolved_mlsd_name, fresh_base_obj_info = (
        _preflight_verify_base_workflow_assets(
            base_obj_info, base_obj_ok, target_ckpt_name=target_ckpt_name
        )
    )
    ckpt_node_inputs["ckpt_name"] = resolved_ckpt_name
    checkpoint_used_name = _extract_pure_filename(resolved_ckpt_name)
    mlsd_loader_inputs["control_net_name"] = resolved_mlsd_name

    try:
        depth_configured, depth_status, local_depth_upload_path = (
            _prepare_depth_controlnet_plan(
                prompt_data=prompt_data,
                obj_info=fresh_base_obj_info,
                depth_image_path=depth_image_path,
                depth_controlnet_strength=effective_depth_strength,
                depth_controlnet_end_percent=effective_depth_end_pct,
            )
        )
    except RuntimeError as depth_wf_err:
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "WORKFLOW_CONTRACT_ERROR",
                "message": _sanitize_sensitive_log_text(depth_wf_err),
            },
        )

    ipadapter_configured, ipa_status, missing_models, local_ref_upload_path = (
        _prepare_ipadapter_conditioning_plan(
            prompt_data=prompt_data,
            enable_ipadapter=effective_enable_ipa,
            strict_required=effective_strict_ref,
            requires_direct_archival_ref=requires_direct_archival_ref,
            reference_image_path=reference_image_path,
            ipadapter_weight=effective_ipa_weight,
            ipadapter_end_at=effective_ipa_end_at,
        )
    )

    # 步驟 C：全部預檢通過後才以 client_id 前綴隔離上傳圖片並於結束後安全回收
    uploaded_inputs_for_cleanup: List[str] = []
    workflow_still_locked = False
    try:
        base_img_name = upload_image_to_comfyui(
            base_image_path, upload_prefix=client_id, slot_tag=UPLOAD_SLOT_BASE
        )
        uploaded_inputs_for_cleanup.append(base_img_name)

        mask_img_name = upload_image_to_comfyui(
            mask_image_path, upload_prefix=client_id, slot_tag=UPLOAD_SLOT_MASK
        )
        uploaded_inputs_for_cleanup.append(mask_img_name)

        ctrl_img_name = upload_image_to_comfyui(
            effective_ctrl_path,
            upload_prefix=client_id,
            slot_tag=UPLOAD_SLOT_CONTROLNET,
        )
        uploaded_inputs_for_cleanup.append(ctrl_img_name)

        base_node_inputs["image"] = base_img_name
        mask_node_inputs["image"] = mask_img_name
        ctrl_node_inputs["image"] = ctrl_img_name

        depth_img_name: Optional[str] = None
        if depth_configured and local_depth_upload_path:
            depth_img_name = upload_image_to_comfyui(
                local_depth_upload_path,
                upload_prefix=client_id,
                slot_tag=UPLOAD_SLOT_DEPTH,
            )
            uploaded_inputs_for_cleanup.append(depth_img_name)
            prompt_data[DEPTH_IMAGE_NODE_ID]["inputs"]["image"] = depth_img_name

        ref_img_name: Optional[str] = None
        if ipadapter_configured and local_ref_upload_path:
            ref_img_name = upload_image_to_comfyui(
                local_ref_upload_path,
                upload_prefix=client_id,
                slot_tag=UPLOAD_SLOT_HISTORICAL_REF,
            )
            uploaded_inputs_for_cleanup.append(ref_img_name)
            prompt_data[IPADAPTER_REF_IMAGE_NODE_ID]["inputs"]["image"] = (
                ref_img_name
            )

        ksampler_model_link = ksampler_inputs_ref.get("model", [])
        ksampler_pos_link = ksampler_inputs_ref.get("positive", [])
        ksampler_neg_link = ksampler_inputs_ref.get("negative", [])

        logger.info(
            f"🖼️ [ComfyUI 生成器視覺輸入審計] Target={location} ({year}) | "
            f"Node 1 (Base)={base_img_name} | "
            f"Node 2 (BinaryMask)={mask_img_name} | "
            f"Node 4 (Ckpt)={checkpoint_used_name} | "
            f"Node 7 (M-LSD)={_extract_pure_filename(resolved_mlsd_name)} | "
            f"Node 15 (M-LSD Control)={ctrl_img_name} | "
            f"Node 19 (RealDepth Control)={depth_img_name if depth_configured else f'未啟用 ({depth_status})'} | "
            f"Node 16 (IPAdapter HistRef)={ref_img_name if ipadapter_configured else f'未啟用 ({ipa_status})'} | "
            f"KSampler.model={ksampler_model_link} | KSampler.positive={ksampler_pos_link} | "
            f"KSampler.negative={ksampler_neg_link} | KSampler.latent_image={ksampler_latent_link}"
        )

        try:
            (
                image_bytes,
                executed_nodes,
                exec_status_str,
                prompt_id,
                verify_source,
            ) = _execute_comfyui_workflow(
                client_id,
                prompt_data,
                target_node_id=target_node_id,
                timeout_sec=WORKFLOW_EXECUTION_TIMEOUT_SEC,
                caller_label="run_comfyui_global_rebuild",
            )
        except HTTPException:
            raise
        except ComfyUIThreadLockedError as lock_err:
            workflow_still_locked = True
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "COMFYUI_THREAD_LOCKED",
                    "message": _sanitize_sensitive_log_text(lock_err),
                },
            )
        except TimeoutError as timeout_err:
            raise HTTPException(
                status_code=HTTP_STATUS_GATEWAY_TIMEOUT,
                detail={
                    "error": "COMFYUI_EXECUTION_TIMEOUT",
                    "message": _sanitize_sensitive_log_text(timeout_err),
                },
            )
        except ComfyUINodeExecutionError as node_err:
            safe_exec_err = _sanitize_sensitive_log_text(node_err)
            is_ipa_origin = (
                node_err.node_id in REQUIRED_IPADAPTER_EXEC_NODE_IDS
                or (
                    node_err.node_type is not None
                    and (
                        "ipadapter" in node_err.node_type.lower()
                        or "clipvision" in node_err.node_type.lower()
                    )
                )
            )
            if ipadapter_configured and effective_strict_ref and is_ipa_origin:
                logger.error(
                    f"🚨 [嚴格模式中止] IPAdapter 節點執行失敗 ({safe_exec_err})，拒絕靜默降級！"
                )
                raise HTTPException(
                    status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "IPADAPTER_EXECUTION_FAILED",
                        "historical_reference_applied": False,
                        "node_id": node_err.node_id,
                        "node_type": node_err.node_type,
                        "message": safe_exec_err,
                    },
                )
            logger.error(f"🚨 [ComfyUI 節點執行失敗] {safe_exec_err}")
            raise HTTPException(
                status_code=HTTP_STATUS_INTERNAL_ERROR,
                detail={
                    "error": "COMFYUI_WORKFLOW_EXECUTION_FAILED",
                    "node_id": node_err.node_id,
                    "node_type": node_err.node_type,
                    "message": safe_exec_err,
                },
            )
        except Exception as exec_err:
            safe_exec_err = _sanitize_sensitive_log_text(exec_err)
            logger.error(f"🚨 [ComfyUI 工作流未預期失敗] {safe_exec_err}")
            raise HTTPException(
                status_code=HTTP_STATUS_INTERNAL_ERROR,
                detail={
                    "error": "COMFYUI_WORKFLOW_EXECUTION_FAILED",
                    "message": safe_exec_err,
                },
            )

        # 步驟 D：全鏈路節點執行實證判定 (常駐基礎核心 Node 9 & 10 + Depth 雙線 + IPAdapter)
        executed_set = set(executed_nodes)

        missing_core_exec = [
            nid for nid in REQUIRED_BASE_EXEC_NODE_IDS if nid not in executed_set
        ]
        if (
            exec_status_str != COMFYUI_EXEC_STATUS_SUCCESS
            or missing_core_exec
            or not ksampler_uses_inpaint_latent
        ):
            logger.error(
                f"🚨 [基礎核心節點執行實證未通過] status={exec_status_str} | "
                f"verify_source={verify_source} | missing_core={missing_core_exec} | "
                f"executed_nodes={sorted(executed_set)}"
            )
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail={
                    "error": "BASE_WORKFLOW_EXECUTION_UNVERIFIED",
                    "node_verification_source": verify_source,
                    "executed_nodes": sorted(executed_set),
                    "missing_core_nodes": missing_core_exec,
                    "message": "常駐核心節點 (Node 9 M-LSD / Node 10 VAEEncodeForInpaint) 執行實證未通過，拒絕放行！",
                },
            )

        all_ipa_nodes_executed = all(
            nid in executed_set for nid in REQUIRED_IPADAPTER_EXEC_NODE_IDS
        )
        ksampler_uses_ipa = _is_valid_node_link(
            ksampler_model_link,
            IPADAPTER_APPLY_NODE_ID,
            DEFAULT_NODE_OUTPUT_SLOT,
        )
        historical_reference_applied = bool(
            effective_enable_ipa
            and ipadapter_configured
            and ref_img_name is not None
            and effective_ipa_weight >= MIN_ACTIVE_IPADAPTER_WEIGHT
            and effective_ipa_end_at >= MIN_ACTIVE_IPADAPTER_END_AT
            and ksampler_uses_ipa
            and exec_status_str == COMFYUI_EXEC_STATUS_SUCCESS
            and all_ipa_nodes_executed
        )

        if ipadapter_configured:
            if historical_reference_applied:
                ipa_status = IPADAPTER_STATUS_APPLIED_VERIFIED
            else:
                ipa_status = IPADAPTER_STATUS_UNVERIFIED_NODES
                logger.error(
                    f"🚨 [IPAdapter 執行實證未通過] verify_source={verify_source} | "
                    f"executed_nodes={sorted(executed_set)} 缺少必要節點 {REQUIRED_IPADAPTER_EXEC_NODE_IDS} "
                    f"或 KSampler.model={ksampler_model_link} 未接線！"
                )
                if effective_strict_ref:
                    raise HTTPException(
                        status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                        detail={
                            "error": "IPADAPTER_EXECUTION_UNVERIFIED",
                            "historical_reference_applied": False,
                            "ipadapter_status": ipa_status,
                            "node_verification_source": verify_source,
                            "executed_nodes": sorted(executed_set),
                            "required_nodes": list(
                                REQUIRED_IPADAPTER_EXEC_NODE_IDS
                            ),
                            "message": "嚴格模式已攔截：IPAdapter 節點執行實證未通過，拒絕放行未套用歷史參考之影像。",
                        },
                    )

        all_depth_nodes_executed = all(
            nid in executed_set for nid in REQUIRED_DEPTH_EXEC_NODE_IDS
        )
        ksampler_uses_depth_pos = _is_valid_node_link(
            ksampler_pos_link,
            DEPTH_APPLY_NODE_ID,
            POSITIVE_COND_OUTPUT_SLOT,
        )
        ksampler_uses_depth_neg = _is_valid_node_link(
            ksampler_neg_link,
            DEPTH_APPLY_NODE_ID,
            NEGATIVE_COND_OUTPUT_SLOT,
        )
        ksampler_uses_depth = ksampler_uses_depth_pos and ksampler_uses_depth_neg
        depth_control_applied = bool(
            ENABLE_REAL_DEPTH_PREPROCESSOR
            and depth_configured
            and depth_img_name is not None
            and effective_depth_strength >= MIN_ENABLED_DEPTH_STRENGTH
            and effective_depth_end_pct >= MIN_ACTIVE_END_PERCENT
            and ksampler_uses_depth
            and exec_status_str == COMFYUI_EXEC_STATUS_SUCCESS
            and all_depth_nodes_executed
        )
        if depth_configured:
            if depth_control_applied:
                depth_status = DEPTH_STATUS_APPLIED_VERIFIED
            else:
                depth_status = DEPTH_STATUS_UNVERIFIED_NODES
                logger.error(
                    f"🚨 [Depth ControlNet 執行實證未通過] verify_source={verify_source} | "
                    f"executed_nodes={sorted(executed_set)} 缺少必要節點 {REQUIRED_DEPTH_EXEC_NODE_IDS} "
                    f"或 KSampler.positive={ksampler_pos_link} / negative={ksampler_neg_link} 未雙向接線！"
                )
                raise HTTPException(
                    status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "DEPTH_CONTROLNET_EXECUTION_UNVERIFIED",
                        "depth_control_applied": False,
                        "depth_control_status": depth_status,
                        "node_verification_source": verify_source,
                        "executed_nodes": sorted(executed_set),
                        "required_nodes": list(REQUIRED_DEPTH_EXEC_NODE_IDS),
                        "message": "Depth ControlNet 節點執行實證未通過，拒絕靜默放行未套用深度約束之影像。",
                    },
                )

        logger.info(
            f"✅ [ComfyUI 執行實證] Target={location} ({year}) | PromptID={prompt_id} | "
            f"Checkpoint={checkpoint_used_name} | "
            f"Seed={seed_to_use} | VisualRefMode={effective_mode} | VerifySource={verify_source} | "
            f"depth_control_applied={depth_control_applied} ({depth_status}) | "
            f"historical_reference_applied={historical_reference_applied} ({ipa_status}) | "
            f"ExecutedNodes={sorted(executed_set)}"
        )

        return {
            "image_bytes": image_bytes,
            "seed_used": seed_to_use,
            "prompt_id": prompt_id,
            "checkpoint_used": checkpoint_used_name,
            "visual_reference_mode": effective_mode,
            "real_depth_preprocessor_enabled": ENABLE_REAL_DEPTH_PREPROCESSOR,
            "ipadapter_requested": effective_enable_ipa,
            "strict_enforcement_active": effective_strict_ref,
            "historical_reference_applied": historical_reference_applied,
            "ipadapter_status": ipa_status,
            "depth_control_requested": depth_configured,
            "depth_control_applied": depth_control_applied,
            "depth_control_status": depth_status,
            "depth_image_uploaded": depth_img_name if depth_configured else None,
            "executed_nodes": sorted(executed_set),
            "node_verification_source": verify_source,
            "missing_models": missing_models,
            "reference_image_uploaded": (
                ref_img_name if ipadapter_configured else None
            ),
        }
    finally:
        if not workflow_still_locked:
            _cleanup_uploaded_comfyui_inputs(
                uploaded_inputs_for_cleanup, client_id
            )


def _collect_upstream_dag_nodes(
    prompt_graph: Dict[str, Any], seed_node_ids: List[str]
) -> Set[str]:
    """
    由 ComfyUI /history 紀錄之已執行圖譜從終端輸出節點反向遍歷上游實連 DAG：
    僅於 WebSocket 中途斷線改走 /history 輪詢且 ComfyUI 回報 completed=True & status=success 時使用，
    補齊未命中快取之中間節點同時嚴格保留接線完整性驗證。
    """
    visited: Set[str] = set()
    queue: deque[str] = deque()
    for raw_seed in seed_node_ids:
        seed_str = str(raw_seed)
        if seed_str in prompt_graph and seed_str not in visited:
            visited.add(seed_str)
            queue.append(seed_str)

    while queue:
        cur_id = queue.popleft()
        node_info = prompt_graph.get(cur_id)
        if not isinstance(node_info, dict):
            continue
        inputs = node_info.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for val in inputs.values():
            if (
                isinstance(val, list)
                and len(val) == MIN_NODE_LINK_PARTS
                and isinstance(val[NODE_LINK_NODE_ID_INDEX], (str, int))
                and isinstance(val[NODE_LINK_OUTPUT_SLOT_INDEX], int)
                and not isinstance(val[NODE_LINK_OUTPUT_SLOT_INDEX], bool)
            ):
                upstream_id = str(val[NODE_LINK_NODE_ID_INDEX])
                if upstream_id in prompt_graph and upstream_id not in visited:
                    visited.add(upstream_id)
                    queue.append(upstream_id)
    return visited


def _touch_prompt_activity(
    prompt_id: str,
    mark_progress: bool = False,
    mark_ws_disconnected: bool = False,
    mark_running: bool = False,
) -> None:
    """更新受控任務最新活躍時間戳與進度/連線/執行起始狀態，供佇列停滯偵測器精準區分正常推論與卡死任務。"""
    now = time.monotonic()
    with _COMFYUI_TRACKED_STATE_LOCK:
        entry = _IN_FLIGHT_OUR_PROMPTS.get(prompt_id)
        if entry is not None:
            entry["last_activity_ts"] = now
            if mark_running and entry.get("running_since_ts") is None:
                entry["running_since_ts"] = now
            if mark_progress:
                entry["has_progress_events"] = True
                if entry.get("running_since_ts") is None:
                    entry["running_since_ts"] = now
            if mark_ws_disconnected:
                entry["ws_disconnected"] = True


def _drain_websocket_node_events(
    ws: Any,
    prompt_id: str,
    executed_nodes: Set[str],
    target_node_id: Optional[str],
    drain_timeout: float,
    deadline: float,
) -> Tuple[Optional[Dict[str, Any]], bool, bool]:
    """
    帶雙重截止時間 (單輪上限 + 總截止時間) 之 WebSocket 事件排空器：
    - 高頻 progress/心跳訊息絕無法架空外層超時熔斷；
    - 攔截 execution_error 與 execution_interrupted 立即拋出 ComfyUINodeExecutionError；
    - 嚴格防範顯式 None 之 output/images/nodes 欄位引發 AttributeError；
    - 回傳: (found_image_info, ws_alive, execution_finished)。
    """
    found_image_info: Optional[Dict[str, Any]] = None
    ws_alive = True
    execution_finished = False
    prev_timeout: Optional[float] = None
    call_deadline = min(deadline, time.monotonic() + drain_timeout)

    try:
        prev_timeout = ws.gettimeout()
        while True:
            remaining = call_deadline - time.monotonic()
            if remaining <= ZERO_FLOAT:
                break
            ws.settimeout(max(WS_MIN_RECV_TIMEOUT_SEC, remaining))
            try:
                out = ws.recv()
            except (WebSocketTimeoutException, TimeoutError):
                break
            except (WebSocketException, OSError) as ws_err:
                ws_alive = False
                logger.warning(
                    f"⚠️ ComfyUI WebSocket 連線中斷 ({_sanitize_sensitive_log_text(ws_err)})，"
                    f"改由 /history 輪詢追蹤任務 {prompt_id}。"
                )
                break
            if not isinstance(out, str):
                continue
            try:
                msg = json.loads(out)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            msg_type = msg.get("type")
            data = msg.get("data")
            if not isinstance(data, dict):
                continue

            if data.get("prompt_id") == prompt_id:
                _touch_prompt_activity(prompt_id)

            if (
                msg_type == WS_EVENT_EXECUTION_ERROR
                and data.get("prompt_id") == prompt_id
            ):
                err_nid = data.get("node_id")
                err_ntype = data.get("node_type")
                safe_exc = _sanitize_sensitive_log_text(
                    data.get("exception_message")
                )
                raise ComfyUINodeExecutionError(
                    f"ComfyUI 執行階段錯誤 (Node {err_nid} - {err_ntype}): {safe_exc}",
                    node_id=err_nid,
                    node_type=err_ntype,
                )

            if (
                msg_type == WS_EVENT_EXECUTION_INTERRUPTED
                and data.get("prompt_id") == prompt_id
            ):
                int_nid = data.get("node_id")
                int_ntype = data.get("node_type")
                raise ComfyUINodeExecutionError(
                    f"ComfyUI 任務 {prompt_id} 已被外部中斷 (Node {int_nid} - {int_ntype})",
                    node_id=int_nid,
                    node_type=int_ntype,
                    is_interrupted=True,
                )

            if (
                msg_type == WS_EVENT_EXECUTION_CACHED
                and data.get("prompt_id") == prompt_id
            ):
                _touch_prompt_activity(prompt_id, mark_running=True)
                cached_list = data.get("nodes")
                if isinstance(cached_list, list):
                    for cached_nid in cached_list:
                        executed_nodes.add(str(cached_nid))

            elif (
                msg_type == WS_EVENT_EXECUTING
                and data.get("prompt_id") == prompt_id
            ):
                _touch_prompt_activity(prompt_id, mark_running=True)
                exec_nid = data.get("node")
                if exec_nid is None:
                    execution_finished = True
                    break
                executed_nodes.add(str(exec_nid))

            elif (
                msg_type == WS_EVENT_EXECUTED
                and data.get("prompt_id") == prompt_id
            ):
                _touch_prompt_activity(prompt_id, mark_running=True)
                exec_nid = data.get("node")
                if exec_nid is not None:
                    executed_nodes.add(str(exec_nid))
                if target_node_id and str(exec_nid) != str(target_node_id):
                    continue
                raw_output = data.get("output")
                raw_images = (
                    raw_output.get("images")
                    if isinstance(raw_output, dict)
                    else None
                )
                if (
                    isinstance(raw_images, list)
                    and len(raw_images) > FIRST_IMAGE_INDEX
                    and isinstance(raw_images[FIRST_IMAGE_INDEX], dict)
                ):
                    found_image_info = raw_images[FIRST_IMAGE_INDEX]
                    break
            elif (
                msg_type == WS_EVENT_PROGRESS
                and data.get("prompt_id") == prompt_id
            ):
                _touch_prompt_activity(prompt_id, mark_progress=True)
    except (WebSocketException, OSError) as init_ws_err:
        ws_alive = False
        logger.warning(
            f"⚠️ 設定 ComfyUI WebSocket timeout 失敗 ({_sanitize_sensitive_log_text(init_ws_err)})，改走 /history 輪詢。"
        )
    finally:
        if ws_alive and prev_timeout is not None:
            try:
                ws.settimeout(prev_timeout)
            except (WebSocketException, OSError) as restore_err:
                ws_alive = False
                logger.debug(
                    f"還原 WebSocket timeout 失敗 (socket 已關閉): {_sanitize_sensitive_log_text(restore_err)}"
                )
    return found_image_info, ws_alive, execution_finished


def _execute_comfyui_workflow(
    client_id: str,
    prompt_data: dict,
    target_node_id: Optional[str] = None,
    timeout_sec: int = WORKFLOW_EXECUTION_TIMEOUT_SEC,
    caller_label: str = "_execute_comfyui_workflow",
) -> Tuple[bytes, List[str], str, str, str]:
    ws = None
    prompt_id: Optional[str] = None
    registered_in_flight = False
    marked_locked = False
    history_confirmed = False
    node_execution_failed = False
    workflow_aborted = False

    try:
        ws = create_connection(
            f"{COMFYUI_WS_URL}?clientId={client_id}",
            timeout=WS_CONNECT_TIMEOUT_SEC,
        )
        ws.settimeout(WS_CONNECT_TIMEOUT_SEC)
    except Exception as e:
        safe_err = _sanitize_sensitive_log_text(e)
        logger.error(f"無法連接 WebSocket: {safe_err}")
        raise HTTPException(
            status_code=HTTP_STATUS_INTERNAL_ERROR,
            detail={
                "error": "COMFYUI_WEBSOCKET_CONNECT_FAILED",
                "message": f"無法連接 WebSocket: {safe_err}",
            },
        )

    try:
        payload = {"prompt": prompt_data, "client_id": client_id}
        # 鎖定佇列健康斷言 + /prompt 提交 + 受控登記為同一原子區間，消除 TOCTOU 競態
        with _COMFYUI_SUBMIT_LOCK:
            _assert_comfyui_queue_healthy(
                caller_label, requested_timeout_sec=float(timeout_sec)
            )
            try:
                response = requests.post(
                    f"{COMFYUI_HTTP_URL}/prompt",
                    json=payload,
                    timeout=PROMPT_SUBMIT_TIMEOUT_SEC,
                )
            except requests.exceptions.RequestException as req_err:
                safe_req_err = _sanitize_sensitive_log_text(req_err)
                raise HTTPException(
                    status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "COMFYUI_PROMPT_SUBMIT_FAILED",
                        "message": f"提交 ComfyUI /prompt 失敗: {safe_req_err}",
                    },
                )

            if response.status_code != HTTP_STATUS_OK:
                safe_resp = _sanitize_sensitive_log_text(response.text)
                raise RuntimeError(
                    f"ComfyUI /prompt 拒絕請求 ({response.status_code}): {safe_resp}"
                )

            try:
                resp_json = response.json()
            except ValueError as json_err:
                raise RuntimeError(
                    f"ComfyUI /prompt 回傳非有效 JSON: {_sanitize_sensitive_log_text(json_err)}"
                )

            prompt_id = (
                str(resp_json.get("prompt_id") or "").strip()
                if isinstance(resp_json, dict)
                else ""
            )
            if not prompt_id:
                raise RuntimeError(
                    "ComfyUI /prompt 回傳 HTTP 200 但缺少有效 prompt_id"
                )

            submit_ts = time.monotonic()
            deadline = submit_ts + float(timeout_sec)
            is_depth_task = (
                caller_label == "extract_real_scene_depth_map"
                or caller_label.startswith("extract_real_scene_depth_map:")
            )
            expected_duration = min(
                float(timeout_sec),
                ESTIMATED_TYPICAL_DEPTH_SEC
                if is_depth_task
                else ESTIMATED_TYPICAL_WORKFLOW_SEC,
            )
            with _COMFYUI_TRACKED_STATE_LOCK:
                # 提交當下若系統已有其他受控任務正在進行或排隊中，主動標記 was_pending=True，
                # 避免期間無人詢檢、任務於排隊逾 120s 後剛轉入 RUNNING 時遭誤殺
                queued_behind_existing = bool(_IN_FLIGHT_OUR_PROMPTS)
                _IN_FLIGHT_OUR_PROMPTS[prompt_id] = {
                    "submitted_ts": submit_ts,
                    "deadline_ts": deadline,
                    "last_activity_ts": submit_ts,
                    "running_since_ts": None,
                    "was_pending": queued_behind_existing,
                    "expected_duration_sec": expected_duration,
                    "has_progress_events": False,
                    "ws_disconnected": False,
                }
                registered_in_flight = True

        logger.info(
            f"[{client_id}] 任務已提交 (ID: {prompt_id}, Timeout={timeout_sec}s)，開始監控..."
        )

        ws_image_info: Optional[Dict[str, Any]] = None
        final_image_info: Optional[Dict[str, Any]] = None
        executed_nodes: Set[str] = set()
        exec_status_str = COMFYUI_EXEC_STATUS_UNKNOWN
        ws_alive = True
        ws_ever_disconnected = False
        verify_source = NODE_VERIFY_SOURCE_WS_LIVE

        while time.monotonic() < deadline:
            ws_exec_finished = False
            if ws_alive:
                ws_img, ws_alive, ws_exec_finished = (
                    _drain_websocket_node_events(
                        ws=ws,
                        prompt_id=prompt_id,
                        executed_nodes=executed_nodes,
                        target_node_id=target_node_id,
                        drain_timeout=WS_POLL_DRAIN_TIMEOUT_SEC,
                        deadline=deadline,
                    )
                )
                if not ws_alive:
                    ws_ever_disconnected = True
                    _touch_prompt_activity(prompt_id, mark_ws_disconnected=True)
                if ws_img is not None:
                    ws_image_info = ws_img

            try:
                hist_resp = requests.get(
                    f"{COMFYUI_HTTP_URL}/history/{prompt_id}",
                    timeout=HTTP_POLL_TIMEOUT_SEC,
                )
                if hist_resp.status_code == HTTP_STATUS_OK:
                    hist = hist_resp.json()
                    if isinstance(hist, dict) and prompt_id in hist:
                        hist_entry = hist[prompt_id]
                        raw_status = (
                            hist_entry.get("status")
                            if isinstance(hist_entry, dict)
                            else None
                        )
                        status_info = (
                            raw_status if isinstance(raw_status, dict) else {}
                        )
                        raw_status_str = status_info.get("status_str")
                        exec_status_str = (
                            str(raw_status_str).strip().lower()
                            if raw_status_str is not None
                            and str(raw_status_str).strip()
                            else COMFYUI_EXEC_STATUS_UNKNOWN
                        )
                        is_completed = bool(status_info.get("completed", False))

                        raw_messages = status_info.get("messages")
                        messages_list = (
                            raw_messages
                            if isinstance(raw_messages, list)
                            else []
                        )
                        for msg_entry in messages_list:
                            if (
                                not isinstance(msg_entry, list)
                                or len(msg_entry) < MIN_HISTORY_MESSAGE_PARTS
                            ):
                                continue
                            ev_type = msg_entry[HISTORY_MSG_EVENT_TYPE_INDEX]
                            ev_payload = msg_entry[HISTORY_MSG_PAYLOAD_INDEX]
                            if not isinstance(ev_payload, dict):
                                continue

                            if ev_type == WS_EVENT_EXECUTION_CACHED:
                                cached_nodes = ev_payload.get("nodes")
                                if isinstance(cached_nodes, list):
                                    for cnid in cached_nodes:
                                        executed_nodes.add(str(cnid))
                            elif ev_type == WS_EVENT_EXECUTION_ERROR:
                                err_nid = ev_payload.get("node_id")
                                err_ntype = ev_payload.get("node_type")
                                safe_exc = _sanitize_sensitive_log_text(
                                    ev_payload.get("exception_message")
                                )
                                raise ComfyUINodeExecutionError(
                                    f"ComfyUI 節點執行錯誤 (Node {err_nid} - {err_ntype}): {safe_exc}",
                                    node_id=err_nid,
                                    node_type=err_ntype,
                                )
                            elif ev_type == WS_EVENT_EXECUTION_INTERRUPTED:
                                int_nid = ev_payload.get("node_id")
                                int_ntype = ev_payload.get("node_type")
                                raise ComfyUINodeExecutionError(
                                    f"ComfyUI 任務 {prompt_id} 已被外部中斷 (Node {int_nid} - {int_ntype})",
                                    node_id=int_nid,
                                    node_type=int_ntype,
                                    is_interrupted=True,
                                )

                        if exec_status_str == COMFYUI_EXEC_STATUS_ERROR:
                            safe_msgs = _sanitize_sensitive_log_text(
                                messages_list
                            )
                            raise ComfyUINodeExecutionError(
                                f"ComfyUI 節點執行錯誤: {safe_msgs}"
                            )

                        raw_outputs = (
                            hist_entry.get("outputs")
                            if isinstance(hist_entry, dict)
                            else None
                        )
                        outputs = (
                            raw_outputs if isinstance(raw_outputs, dict) else {}
                        )
                        for out_nid in outputs.keys():
                            executed_nodes.add(str(out_nid))

                        hist_image_info: Optional[Dict[str, Any]] = None
                        if target_node_id and target_node_id in outputs:
                            target_out = outputs.get(target_node_id)
                            images = (
                                target_out.get("images")
                                if isinstance(target_out, dict)
                                else None
                            )
                            if (
                                isinstance(images, list)
                                and len(images) > FIRST_IMAGE_INDEX
                                and isinstance(images[FIRST_IMAGE_INDEX], dict)
                            ):
                                hist_image_info = images[FIRST_IMAGE_INDEX]
                        elif not target_node_id:
                            for node_output in outputs.values():
                                images = (
                                    node_output.get("images")
                                    if isinstance(node_output, dict)
                                    else None
                                )
                                if (
                                    isinstance(images, list)
                                    and len(images) > FIRST_IMAGE_INDEX
                                    and isinstance(
                                        images[FIRST_IMAGE_INDEX], dict
                                    )
                                ):
                                    hist_image_info = images[FIRST_IMAGE_INDEX]
                                    break

                        # 收緊 /history 完成判定：必須 completed=True 且不得為異常 status_str，徹底杜絕早退或異常狀態誤下載
                        if is_completed and exec_status_str not in (
                            COMFYUI_EXEC_STATUS_SUCCESS,
                            COMFYUI_EXEC_STATUS_UNKNOWN,
                        ):
                            safe_msgs = _sanitize_sensitive_log_text(
                                messages_list
                            )
                            raise ComfyUINodeExecutionError(
                                f"ComfyUI 任務 {prompt_id} 以異常狀態結束 "
                                f"(completed=True, status={exec_status_str}): {safe_msgs}"
                            )

                        resolved_img = hist_image_info or ws_image_info
                        history_completed_ok = is_completed and (
                            exec_status_str == COMFYUI_EXEC_STATUS_SUCCESS
                            or (
                                exec_status_str == COMFYUI_EXEC_STATUS_UNKNOWN
                                and resolved_img is not None
                            )
                        )
                        if is_completed and not history_completed_ok:
                            raise RuntimeError(
                                f"ComfyUI 任務 {prompt_id} 已標記完成 (completed=True, "
                                f"status={exec_status_str})，但目標 SaveImage 節點 "
                                f"(Node {target_node_id}) 未輸出影像 (outputs_keys={list(outputs.keys())})"
                            )
                        if history_completed_ok:
                            if resolved_img is None:
                                raise RuntimeError(
                                    f"ComfyUI 任務 {prompt_id} 已完成 (completed={is_completed}, "
                                    f"status={exec_status_str})，但目標 SaveImage 節點 "
                                    f"(Node {target_node_id}) 未輸出影像 (outputs_keys={list(outputs.keys())})"
                                )

                            if ws_alive:
                                _, ws_alive, _ = _drain_websocket_node_events(
                                    ws=ws,
                                    prompt_id=prompt_id,
                                    executed_nodes=executed_nodes,
                                    target_node_id=target_node_id,
                                    drain_timeout=WS_POST_FINISH_DRAIN_TIMEOUT_SEC,
                                    deadline=deadline,
                                )
                                if not ws_alive:
                                    ws_ever_disconnected = True
                                    _touch_prompt_activity(
                                        prompt_id, mark_ws_disconnected=True
                                    )

                            if ws_ever_disconnected and isinstance(
                                hist_entry, dict
                            ):
                                prompt_tuple = hist_entry.get("prompt")
                                if (
                                    isinstance(prompt_tuple, list)
                                    and len(prompt_tuple)
                                    > HISTORY_PROMPT_GRAPH_INDEX
                                    and isinstance(
                                        prompt_tuple[
                                            HISTORY_PROMPT_GRAPH_INDEX
                                        ],
                                        dict,
                                    )
                                ):
                                    seed_nodes = (
                                        [target_node_id]
                                        if target_node_id
                                        else list(outputs.keys())
                                    )
                                    dag_nodes = _collect_upstream_dag_nodes(
                                        prompt_tuple[
                                            HISTORY_PROMPT_GRAPH_INDEX
                                        ],
                                        seed_nodes,
                                    )
                                    executed_nodes.update(dag_nodes)
                                    verify_source = (
                                        NODE_VERIFY_SOURCE_HISTORY_DAG_FALLBACK
                                    )
                                    logger.info(
                                        f"ℹ️ [WebSocket 中斷回退 DAG 核驗] 任務 {prompt_id} 已由 /history "
                                        f"實存圖譜核實上游實連節點: {sorted(dag_nodes)}"
                                    )

                            final_image_info = resolved_img
                            history_confirmed = True
                            if exec_status_str == COMFYUI_EXEC_STATUS_UNKNOWN:
                                exec_status_str = COMFYUI_EXEC_STATUS_SUCCESS
                            break
            except (requests.exceptions.RequestException, ValueError) as poll_err:
                logger.debug(
                    f"輪詢 ComfyUI history 暫時異常: {_sanitize_sensitive_log_text(poll_err)}"
                )

            if history_confirmed:
                break
            if (
                not ws_alive
                or ws_exec_finished
                or ws_image_info is not None
            ):
                poll_gap = (
                    HISTORY_SETTLE_POLL_INTERVAL_SEC
                    if (ws_image_info is not None or ws_exec_finished)
                    else HISTORY_POLL_INTERVAL_SEC
                )
                sleep_budget = min(
                    poll_gap,
                    max(ZERO_FLOAT, deadline - time.monotonic()),
                )
                if sleep_budget > ZERO_FLOAT:
                    time.sleep(sleep_budget)

        if not history_confirmed or final_image_info is None:
            queue_state, still_locked, cleanup_summary = (
                _cleanup_comfyui_prompt(prompt_id)
            )
            if still_locked:
                with _COMFYUI_TRACKED_STATE_LOCK:
                    _KNOWN_LOCKED_PROMPT_IDS.add(prompt_id)
                marked_locked = True
                raise ComfyUIThreadLockedError(
                    f"任務 {prompt_id} 逾時 ({timeout_sec}s, 佇列狀態={queue_state})；{cleanup_summary}"
                )
            raise TimeoutError(
                f"ComfyUI 任務 {prompt_id} 執行逾時 ({timeout_sec}s, 逾時瞬間佇列狀態={queue_state})；{cleanup_summary}"
            )

        out_filename = (
            str(final_image_info.get("filename") or "").strip()
            if isinstance(final_image_info, dict)
            else ""
        )
        if not out_filename:
            raise RuntimeError(
                f"ComfyUI 任務 {prompt_id} 輸出結構缺少有效 filename 欄位: "
                f"{_sanitize_sensitive_log_text(final_image_info)}"
            )

        # 確認 ComfyUI 已將本任務自 /queue 清除，避免緊接之重試誤判為殘留任務
        _wait_for_prompt_queue_exit(prompt_id)

        logger.info(f"[{client_id}] 成功獲取圖片: {out_filename}")
        img_bytes = download_image(
            out_filename,
            str(final_image_info.get("subfolder") or ""),
            str(final_image_info.get("type") or COMFYUI_DEFAULT_IMAGE_TYPE),
        )
        return (
            img_bytes,
            sorted(executed_nodes),
            exec_status_str,
            prompt_id,
            verify_source,
        )

    except (ComfyUINodeExecutionError, RuntimeError) as exec_abort_err:
        if isinstance(exec_abort_err, ComfyUINodeExecutionError):
            node_execution_failed = True
        else:
            workflow_aborted = True
        if registered_in_flight and prompt_id and not marked_locked:
            try:
                exited_cleanly = _wait_for_prompt_queue_exit(prompt_id)
            except Exception as exit_err:
                exited_cleanly = False
                logger.debug(
                    f"等待異常任務 {prompt_id} 離開 ComfyUI 佇列略過: "
                    f"{_sanitize_sensitive_log_text(exit_err)}"
                )
            if not exited_cleanly:
                with _COMFYUI_TRACKED_STATE_LOCK:
                    _KNOWN_LOCKED_PROMPT_IDS.add(prompt_id)
                marked_locked = True
                raise ComfyUIThreadLockedError(
                    f"異常任務 {prompt_id} 逾 {POST_COMPLETE_QUEUE_SETTLE_TIMEOUT_SEC:.0f}s 仍滯留於 ComfyUI 佇列，"
                    f"已鎖定保護避免誤刪執行中輸入檔與備援衝突 (原錯誤: {_sanitize_sensitive_log_text(exec_abort_err)})"
                ) from exec_abort_err
        raise
    finally:
        if registered_in_flight and prompt_id:
            with _COMFYUI_TRACKED_STATE_LOCK:
                _IN_FLIGHT_OUR_PROMPTS.pop(prompt_id, None)
                if (
                    history_confirmed
                    or node_execution_failed
                    or workflow_aborted
                ) and not marked_locked:
                    _RECENTLY_COMPLETED_PROMPT_IDS[prompt_id] = (
                        time.monotonic() + RECENTLY_COMPLETED_GRACE_SEC
                    )
                if not marked_locked:
                    _KNOWN_LOCKED_PROMPT_IDS.discard(prompt_id)
        if ws is not None:
            try:
                ws.close()
            except Exception as close_err:
                logger.warning(
                    f"關閉 WebSocket 時發生輕微異常: {_sanitize_sensitive_log_text(close_err)}"
                )
