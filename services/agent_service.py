import io
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from dotenv import load_dotenv
from fastapi import HTTPException
from PIL import Image

from core.image_processor import (
    MAX_IDENTITY_COPY_RETENTION_CEILING,
    MIN_CORRIDOR_RETENTION_FLOOR,
    MIN_CV_UPPER_SKY_PIXEL_RATIO,
    MIN_EFFECTIVE_REWRITE_MSE,
    PERCENTAGE_SCALE,
    REPAIR_GATE_TOLERANCE,
    UPPER_SKY_EDGE_DENSITY_MAX,
    build_targeted_repair_tensors,
    build_unified_global_tensors,
    calculate_rewrite_diff,
    composite_locked_regions,
    compute_candidate_clarity_score,
    crop_to_original,
    evaluate_geometric_compliance,
    generate_mask_diagnostic_artifacts,
    prepare_ipadapter_reference_image,
    process_and_standardize_image,
    select_single_priority_defect_zone,
    stabilize_archival_color_grading,
)
from core.job_manager import JobManager
from core.logging import logger
from services.inference_service import (
    ENABLE_IPADAPTER,
    ENABLE_REAL_DEPTH_PREPROCESSOR,
    FIXED_DEBUG_SEED,
    HTTP_STATUS_INTERNAL_ERROR,
    HTTP_STATUS_SERVICE_UNAVAILABLE,
    HTTP_STATUS_UNPROCESSABLE_ENTITY,
    MIN_ACTIVE_DEPTH_STRENGTH,
    MODE_ISOLATION_OFF,
    MODE_STRICT_REQUIRED,
    PIPELINE_VERSION_TAG,
    STRICT_ENFORCEMENT_ACTIVE,
    VISUAL_REFERENCE_MODE,
    _resolve_int_env,
    _sanitize_sensitive_log_text,
    extract_real_scene_depth_map,
    run_comfyui_global_rebuild,
)
from services.vlm_service import (
    DEFAULT_ESTIMATED_STORIES,
    DEFAULT_FALLBACK_HEIGHT_RATIO,
    DEFAULT_HISTORICAL_CEILING_RATIO,
    DEFAULT_LOW_RISE_MAX_STORIES,
    HEIGHT_ENVELOPE_TOLERANCE,
    MIN_PASSING_CLARITY_SCORE,
    PERSPECTIVE_OUTER_ROOF_Y_RATIO,
    RATIO_MAX,
    BackdropSkyPolicy,
    PerspectivePolicy,
    SurfaceTopoPolicy,
    VerticalMassPolicy,
    plan_historical_reconstruction,
    verify_reconstruction_dual_track,
)

load_dotenv()

# ==============================================================================
# 1. 頂層常數與五槽保底 SD 1.5 CLIP 第 1 區塊 Token 預算 (零魔法數字散落)
# ==============================================================================
FIRST_PASS_NUM = 1
STAGE_ZERO_PASS_NUM = 0
FIRST_ITEM_INDEX = 0
NEXT_ITEM_OFFSET = 1
ZERO_COUNT = 0
SCORE_ROUND_DIGITS = 2
RATIO_ROUND_DIGITS = 4

MIN_CORRECTION_PASSES_FLOOR = 1
MAX_CORRECTION_PASSES_CEILING = 5
DEFAULT_MAX_CORRECTION_PASSES = min(
    MAX_CORRECTION_PASSES_CEILING,
    _resolve_int_env(
        "MAX_CORRECTION_PASSES",
        MIN_CORRECTION_PASSES_FLOOR,
        min_val=MIN_CORRECTION_PASSES_FLOOR,
    ),
)

# 嚴格對齊 SD 1.5 CLIP 第 1 區塊 (77 - 2 BOS/EOS = 75 content tokens)
CLIP_PRIMARY_CHUNK_TOKEN_LIMIT = 75
MAX_GLOBAL_PROMPT_TOKEN_BUDGET = CLIP_PRIMARY_CHUNK_TOKEN_LIMIT
MAX_REPAIR_PROMPT_TOKEN_BUDGET = 60
CLIP_COMMA_SEPARATOR_TOKENS = 1
CLIP_TOKEN_REGEX = r"[A-Za-z0-9]+|[^\w\s]"
YEAR_DECADE_PHRASE_REGEX = r"^(?:18|19|20)\d{2}s?$"

# 五槽保底配額 (10 + 13 + 19 + 18 + 11 = 71 tokens + 4 commas = 75 tokens，未用餘額自動重分配)
PROMPT_SLOT_ORDER: Tuple[str, ...] = (
    "spatial",
    "era",
    "architectural",
    "vehicle",
    "pedestrian",
)
SLOT_GUARANTEED_TOKEN_QUOTAS: Dict[str, int] = {
    "spatial": 10,
    "era": 13,
    "architectural": 19,
    "vehicle": 18,
    "pedestrian": 11,
}
OBJECT_TAKING_PREPOSITIONS: Tuple[str, ...] = (
    "bordering",
    "facing",
    "towards",
    "toward",
    "along",
    "across",
    "near",
    "around",
    "beside",
    "behind",
    "opposite",
)
REDUNDANT_DAYLIGHT_PHRASE_PATTERN = (
    r"\b(?:in|under)\s+(?:natural\s+|bright\s+)?daylight\b"
)
PARENTHETICAL_DETAIL_PATTERN = r"\s*\([^)]*\)"

MIN_REPAIR_PROMPT_SEGMENTS_FLOOR = 2
ZERO_TOLERANCE_FLOAT = 0.0

INITIAL_BEST_SCORE_SENTINEL = -1.0
INITIAL_BEST_ZONE_COUNT_SENTINEL = -1
QA_SCORE_WEIGHT = 0.75
CLARITY_SCORE_WEIGHT = 0.25
MAX_STORY_ERROR_SENTINEL = 999

DEFAULT_MAX_PROTECTED_LEAK_MSE = 3.5
DEFAULT_MIN_STRUCTURE_REWRITE_STD = 12.0
DEFAULT_MIN_SKY_REWRITE_STD = 4.0
LOW_TEXTURE_REWRITE_ZONES: Tuple[str, ...] = (
    "SKY_CANVAS",
    "WATER_AND_DOCKYARD",
)

DEFAULT_OUTER_WING_MAX_HEIGHT_RATIO = round(
    RATIO_MAX - PERSPECTIVE_OUTER_ROOF_Y_RATIO, RATIO_ROUND_DIGITS
)

PHOTOREALISTIC_DOCUMENTARY_LEAD = (
    "Kodachrome daylight documentary photo, 35mm film grain, sharp lens focus"
)

# 反卡通／反插畫／反 3D 渲染／反平牆／反隧道詞組前置至最高權重區，壓制底座模型半插畫傾向
ARCHIVAL_DOCUMENTARY_QUALITY_NEG = (
    "cartoon, anime, illustration, painting, watercolor, vector art, vintage poster, "
    "video game screenshot, 3D render, CGI, cel shading, stylized graphics, airbrushed, "
    "plastic smooth texture, flat blank barrier wall, solid color paneling, underpass tunnel, "
    "toy vehicles, monochrome, black and white, greyscale, grayscale, desaturated, sepia, "
    "night scene, dusk, dark sky, artificial blue mask, flat digital overlay, "
    "dark enclosed courtyard, blind wall blocking street, flat frontal wall, "
    "floating trams, oversized blurry foreground car roof, empty deserted road, "
    "modern 2020s cars, Ford Crown Victoria, modern LED bus, modern clothing, hoodies, "
    "backpacks, smartphones, distorted ghost pedestrians, narrow alley, ancient Chinese village, "
    "wooden shophouse, mud wall, brown atmospheric wash, grey washout, heavy fog, haze, blurry, "
    "modern glass skyscraper, glass curtain wall, LED screen, garbled text"
)

SKY_ISOLATION_NEGATIVE_PREFIX = (
    "buildings, skyscrapers, high-rise towers, spires, rooftops, architecture, billboards, neon signs, wires, "
)


def _sanitize_report_payload(value: Any) -> Any:
    """遞迴對寫入 HTTP 422 法證報告與日誌之字串、清單、元組與字典執行零信任敏感資訊脫敏。"""
    if isinstance(value, str):
        return _sanitize_sensitive_log_text(value)
    if isinstance(value, list):
        return [_sanitize_report_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_report_payload(item) for item in value)
    if isinstance(value, dict):
        return {k: _sanitize_report_payload(v) for k, v in value.items()}
    return value


def _safe_int(val: Any, default: int) -> int:
    """安全轉換整數：當欄位為 None、布林值或非法字串時回退預設常數，杜絕 TypeError。"""
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float) -> float:
    """安全轉換浮點數：當欄位為 None、布林值或非法字串時回退預設常數，杜絕 TypeError。"""
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _estimate_clip_token_count(text: str) -> int:
    """以英文字詞與連字號／標點切分估算 SD 1.5 CLIP 實際 BPE Token 負載。"""
    if not text:
        return ZERO_COUNT
    return len(re.findall(CLIP_TOKEN_REGEX, text))


def _deduplicate_text_against_context(
    raw_text: str,
    context_phrases: List[str],
    seen_context_phrases: Set[str],
    daylight_already_seen: bool,
) -> Tuple[str, bool]:
    """
    通用跨槽無損去重壓縮器 (零城市硬編碼)：
    1. 去除括號補充與重複 'in/under daylight' 片語。
    2. 年份/年代修飾詞若已於前槽出現則安全去除；地點詞僅在非受詞介系詞 (如 bordering/along) 之後去除，
       杜絕產生語法斷裂殘句。
    """
    text = re.sub(PARENTHETICAL_DETAIL_PATTERN, "", raw_text or "").strip()
    if not text:
        return "", daylight_already_seen

    if daylight_already_seen:
        text = re.sub(
            REDUNDANT_DAYLIGHT_PHRASE_PATTERN, "", text, flags=re.IGNORECASE
        )

    for phrase in context_phrases:
        p_key = phrase.lower()
        is_year_phrase = bool(re.match(YEAR_DECADE_PHRASE_REGEX, p_key))
        plain_pat = rf"(?<![-\w]){re.escape(phrase)}(?![-\w])"
        if not re.search(plain_pat, text, flags=re.IGNORECASE):
            continue

        if p_key in seen_context_phrases:
            if is_year_phrase:
                text = re.sub(plain_pat, "", text, flags=re.IGNORECASE)
            else:
                # Python re 不支援變長後行斷言，改用回調檢查前綴詞
                def _replace_if_unprotected(match: re.Match) -> str:
                    prefix = text[: match.start()].rstrip().lower()
                    for prep in OBJECT_TAKING_PREPOSITIONS:
                        if prefix.endswith(f" {prep}") or prefix == prep:
                            return match.group(FIRST_ITEM_INDEX)
                    return ""

                text = re.sub(
                    plain_pat,
                    _replace_if_unprotected,
                    text,
                    flags=re.IGNORECASE,
                )
        else:
            seen_context_phrases.add(p_key)

    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,;")
    now_daylight_seen = daylight_already_seen or ("daylight" in text.lower())
    return text, now_daylight_seen


def _fit_text_to_token_budget(
    text: str, max_tokens: int
) -> Tuple[str, List[str]]:
    """
    嚴格非貪婪子句預算截斷器：
    按逗號子句依序納入至 max_tokens；遇超標即停止並完整回報被截斷之子句，絕不跳抓尾段孤詞。
    """
    if not text or max_tokens <= ZERO_COUNT:
        return "", ([text] if text else [])
    if _estimate_clip_token_count(text) <= max_tokens:
        return text, []

    clauses = [c.strip() for c in text.split(",") if c.strip()]
    kept_clauses: List[str] = []
    dropped_clauses: List[str] = []
    used_tokens = ZERO_COUNT

    for idx, clause in enumerate(clauses):
        c_tokens = _estimate_clip_token_count(clause)
        sep_tokens = CLIP_COMMA_SEPARATOR_TOKENS if kept_clauses else ZERO_COUNT
        if used_tokens + sep_tokens + c_tokens <= max_tokens:
            kept_clauses.append(clause)
            used_tokens += sep_tokens + c_tokens
        elif not kept_clauses:
            words = clause.split()
            kept_words: List[str] = []
            for w in words:
                cand = " ".join(kept_words + [w])
                if _estimate_clip_token_count(cand) <= max_tokens:
                    kept_words.append(w)
                else:
                    break
            if kept_words:
                kept_clauses.append(" ".join(kept_words).rstrip(",;"))
            rem_tail = " ".join(words[len(kept_words) :]).strip(",; ")
            if rem_tail:
                dropped_clauses.append(rem_tail)
            dropped_clauses.extend(clauses[idx + NEXT_ITEM_OFFSET :])
            break
        else:
            dropped_clauses.extend(clauses[idx:])
            break

    return ", ".join(kept_clauses), dropped_clauses


def _compile_five_slot_budgeted_prompt(
    slot_texts: Dict[str, str],
    context_phrases: Optional[List[str]] = None,
    max_total_tokens: int = MAX_GLOBAL_PROMPT_TOKEN_BUDGET,
) -> Dict[str, Any]:
    """
    全地貌五槽保底配額＋餘額動態重分配 CLIP 第 1 區塊編譯器 (徹底修復 P0-3)：
    1. 依 PROMPT_SLOT_ORDER (spatial -> era -> architectural -> vehicle -> pedestrian)
       逐槽執行跨槽上下文無損去重。
    2. 先核發各槽保底配額 (SLOT_GUARANTEED_TOKEN_QUOTAS)，再將未用完之餘額動態重分配給
       超出保底線之槽位，從數學上確保五類關鍵實體 (空間/年代/建築招牌/雙層電車或載具/時代行人)
       全部進入 75-token CLIP 第 1 區塊且絕不互相擠殺。
    """
    dedup_phrases: List[str] = []
    if context_phrases:
        for raw_p in context_phrases:
            clean_p = raw_p.strip()
            if clean_p and clean_p.lower() not in {
                p.lower() for p in dedup_phrases
            }:
                dedup_phrases.append(clean_p)
    dedup_phrases.sort(key=len, reverse=True)

    seen_context_phrases: Set[str] = set()
    daylight_seen = False
    cleaned_slots: Dict[str, str] = {}
    needed_tokens: Dict[str, int] = {}

    for slot_name in PROMPT_SLOT_ORDER:
        raw_val = slot_texts.get(slot_name, "")
        cleaned_val, daylight_seen = _deduplicate_text_against_context(
            raw_text=raw_val,
            context_phrases=dedup_phrases,
            seen_context_phrases=seen_context_phrases,
            daylight_already_seen=daylight_seen,
        )
        cleaned_slots[slot_name] = cleaned_val
        needed_tokens[slot_name] = _estimate_clip_token_count(cleaned_val)

    active_slots = [s for s in PROMPT_SLOT_ORDER if cleaned_slots.get(s)]
    separator_tokens = (
        max(ZERO_COUNT, len(active_slots) - NEXT_ITEM_OFFSET)
        * CLIP_COMMA_SEPARATOR_TOKENS
    )
    available_content_tokens = max(
        ZERO_COUNT, max_total_tokens - separator_tokens
    )

    # 第一階段：按保底配額分配（若可用內容配額低於總保底線則按權重等比縮放，避免後序槽位獲配 0 token），回收未用餘額
    total_guaranteed_quota = sum(
        SLOT_GUARANTEED_TOKEN_QUOTAS[s] for s in active_slots
    )
    allocated: Dict[str, int] = {}
    surplus_pool = available_content_tokens
    for slot_name in active_slots:
        base_quota = SLOT_GUARANTEED_TOKEN_QUOTAS[slot_name]
        if (
            total_guaranteed_quota > ZERO_COUNT
            and available_content_tokens < total_guaranteed_quota
        ):
            scaled_quota = int(
                (base_quota * available_content_tokens) / total_guaranteed_quota
            )
            floor_quota = (
                max(NEXT_ITEM_OFFSET, scaled_quota)
                if available_content_tokens >= len(active_slots)
                else scaled_quota
            )
        else:
            floor_quota = base_quota
        take = min(needed_tokens[slot_name], floor_quota, surplus_pool)
        allocated[slot_name] = take
        surplus_pool -= take

    # 第二階段：將剩餘額度優先補齊仍欠缺之槽位 (不從他槽保底線搶額)
    while surplus_pool > ZERO_COUNT:
        hungry_slots = [
            s for s in active_slots if allocated[s] < needed_tokens[s]
        ]
        if not hungry_slots:
            break
        progress_made = False
        for s in hungry_slots:
            if surplus_pool <= ZERO_COUNT:
                break
            allocated[s] += NEXT_ITEM_OFFSET
            surplus_pool -= NEXT_ITEM_OFFSET
            progress_made = True
        if not progress_made:
            break

    final_slot_outputs: Dict[str, str] = {}
    slot_token_usage: Dict[str, int] = {}
    dropped_clauses: List[str] = []
    missing_entity_slots: List[str] = []

    for slot_name in PROMPT_SLOT_ORDER:
        if slot_name not in active_slots:
            final_slot_outputs[slot_name] = ""
            slot_token_usage[slot_name] = ZERO_COUNT
            missing_entity_slots.append(slot_name)
            continue

        fitted_text, slot_dropped = _fit_text_to_token_budget(
            cleaned_slots[slot_name], allocated[slot_name]
        )
        final_slot_outputs[slot_name] = fitted_text
        slot_token_usage[slot_name] = _estimate_clip_token_count(fitted_text)
        if not fitted_text:
            missing_entity_slots.append(slot_name)
        dropped_clauses.extend(slot_dropped)

    compiled_parts = [
        final_slot_outputs[s]
        for s in PROMPT_SLOT_ORDER
        if final_slot_outputs.get(s)
    ]
    compiled_prompt = ", ".join(compiled_parts)
    actual_word_count = len(compiled_prompt.split()) if compiled_prompt else ZERO_COUNT
    actual_token_estimate = _estimate_clip_token_count(compiled_prompt)

    return {
        "positive_prompt": compiled_prompt,
        "compiled_prompt_word_count": actual_word_count,
        "compiled_prompt_token_estimate": actual_token_estimate,
        "prompt_token_budget": max_total_tokens,
        "within_clip_primary_chunk": (
            actual_token_estimate <= CLIP_PRIMARY_CHUNK_TOKEN_LIMIT
        ),
        "prompt_truncation_detected": len(dropped_clauses) > ZERO_COUNT,
        "dropped_prompt_clauses": dropped_clauses,
        "slot_token_usage": slot_token_usage,
        "missing_entity_slots": missing_entity_slots,
    }


def _compile_sequential_repair_prompt(
    segments: List[str],
    context_phrases: Optional[List[str]] = None,
    max_tokens: int = MAX_REPAIR_PROMPT_TOKEN_BUDGET,
) -> Dict[str, Any]:
    """局部精準修補專用順序去重非貪婪編譯器 (嚴格 <= MAX_REPAIR_PROMPT_TOKEN_BUDGET)。"""
    dedup_phrases = sorted(
        {p.strip() for p in (context_phrases or []) if p.strip()},
        key=len,
        reverse=True,
    )
    seen_context: Set[str] = set()
    daylight_seen = False
    merged_clean: List[str] = []
    for seg in segments:
        cleaned, daylight_seen = _deduplicate_text_against_context(
            raw_text=seg,
            context_phrases=dedup_phrases,
            seen_context_phrases=seen_context,
            daylight_already_seen=daylight_seen,
        )
        if cleaned:
            merged_clean.append(cleaned)

    combined_raw = ", ".join(merged_clean)
    compiled_pos, dropped = _fit_text_to_token_budget(combined_raw, max_tokens)
    token_est = _estimate_clip_token_count(compiled_pos)
    return {
        "positive_prompt": compiled_pos,
        "compiled_prompt_word_count": (
            len(compiled_pos.split()) if compiled_pos else ZERO_COUNT
        ),
        "compiled_prompt_token_estimate": token_est,
        "prompt_token_budget": max_tokens,
        "within_clip_primary_chunk": token_est <= CLIP_PRIMARY_CHUNK_TOKEN_LIMIT,
        "prompt_truncation_detected": len(dropped) > ZERO_COUNT,
        "dropped_prompt_clauses": dropped,
        "slot_token_usage": {},
        "missing_entity_slots": [],
    }


# ==============================================================================
# 2. 字典序候選圖守門員 (黑名單 #9：樓層誤差與史實合規優先，嚴禁同分劣幣覆蓋)
# ==============================================================================
class CandidateSnapshotManager:
    def __init__(self, initial_canvas_bytes: bytes):
        self.initial_canvas_bytes: bytes = initial_canvas_bytes
        self.best_candidate_bytes: Optional[bytes] = None
        self.best_qa_passed: bool = False
        self.best_qa_score: float = INITIAL_BEST_SCORE_SENTINEL
        self.best_passing_zone_count: int = INITIAL_BEST_ZONE_COUNT_SENTINEL
        self.best_story_error: int = MAX_STORY_ERROR_SENTINEL
        self.best_composite_score: float = INITIAL_BEST_SCORE_SENTINEL
        self.best_clarity_score: float = ZERO_TOLERANCE_FLOAT
        self.best_pass_num: int = STAGE_ZERO_PASS_NUM
        self.best_has_valid_foundation: bool = False
        self.best_zone_verification_map: Dict[str, bool] = {}
        self.pass_history: List[Dict[str, Any]] = []

    def merge_and_check_all_zones_verified(
        self,
        is_global_pass: bool,
        repaired_zones: List[str],
        current_qa_zone_map: Dict[str, bool],
    ) -> Tuple[Dict[str, bool], List[str]]:
        if is_global_pass or not self.best_zone_verification_map:
            merged_map = dict(current_qa_zone_map)
        else:
            merged_map = dict(self.best_zone_verification_map)
            for z_name, z_passed in current_qa_zone_map.items():
                if z_name in repaired_zones or not z_passed:
                    merged_map[z_name] = z_passed

        unverified_zones = [
            z_name for z_name, passed in merged_map.items() if not passed
        ]
        return merged_map, unverified_zones

    def evaluate_and_update_candidate(
        self,
        pass_num: int,
        candidate_bytes: bytes,
        qa_score: float,
        passing_zone_count: int,
        story_error: int,
        clarity_score: float,
        measured_hsv_saturation: Optional[float],
        repaired_zone_label: str,
        qa_passed: bool,
        has_valid_foundation: bool,
        merged_zone_map: Dict[str, bool],
        phase1_metrics: Dict[str, Any],
        execution_audit: Dict[str, Any],
    ) -> bool:
        composite_score = round(
            (qa_score * QA_SCORE_WEIGHT) + (clarity_score * CLARITY_SCORE_WEIGHT),
            SCORE_ROUND_DIGITS,
        )
        clarity_acceptable = clarity_score >= MIN_PASSING_CLARITY_SCORE

        if self.best_candidate_bytes is None:
            is_improved = True
        elif qa_passed and clarity_acceptable and not self.best_qa_passed:
            is_improved = True
        elif self.best_qa_passed and not (qa_passed and clarity_acceptable):
            is_improved = False
        else:
            if has_valid_foundation != self.best_has_valid_foundation:
                is_improved = has_valid_foundation > self.best_has_valid_foundation
            elif qa_score != self.best_qa_score:
                is_improved = qa_score > self.best_qa_score
            elif passing_zone_count != self.best_passing_zone_count:
                is_improved = passing_zone_count > self.best_passing_zone_count
            elif story_error != self.best_story_error:
                is_improved = story_error < self.best_story_error
            else:
                is_improved = clarity_score > self.best_clarity_score

        if is_improved:
            self.best_candidate_bytes = candidate_bytes
            self.best_qa_passed = qa_passed and clarity_acceptable
            self.best_qa_score = qa_score
            self.best_passing_zone_count = passing_zone_count
            self.best_story_error = story_error
            self.best_composite_score = composite_score
            self.best_clarity_score = clarity_score
            self.best_pass_num = pass_num
            self.best_has_valid_foundation = has_valid_foundation
            self.best_zone_verification_map = dict(merged_zone_map)

        self.pass_history.append(
            {
                "pass_num": pass_num,
                "target_zone": repaired_zone_label,
                "qa_passed": qa_passed,
                "has_valid_foundation": has_valid_foundation,
                "qa_score": qa_score,
                "passing_zone_count": passing_zone_count,
                "total_zone_count": len(merged_zone_map),
                "story_error": story_error,
                "clarity_score": clarity_score,
                "measured_hsv_saturation": measured_hsv_saturation,
                "composite_score": composite_score,
                "unverified_zones": [
                    k for k, v in merged_zone_map.items() if not v
                ],
                "execution_audit": execution_audit,
                "phase1_verification_metrics": phase1_metrics,
                "accepted_as_best": is_improved,
            }
        )
        return is_improved

    def get_best_candidate_canvas(self) -> bytes:
        if self.best_candidate_bytes is not None:
            return self.best_candidate_bytes
        return self.initial_canvas_bytes


# ==============================================================================
# 3. 全地貌結構整合與五槽保底配額編譯器 (SemanticRouter)
# ==============================================================================
class SemanticRouter:
    @classmethod
    def extract_human_confirmation_alerts(
        cls, plan_data: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        alerts = []
        for c in plan_data.get("region_contracts", []):
            if isinstance(c, dict) and (
                bool(c.get("requires_human_confirmation", False))
                or bool(c.get("uncertainty_flag", False))
            ):
                alerts.append(
                    {
                        "region_id": c.get("region_id"),
                        "topological_zone": c.get("topological_zone"),
                        "change_operator": c.get("change_operator"),
                        "evidence_ref_id": c.get("evidence_ref_id"),
                        "uncertainty_flag": c.get("uncertainty_flag"),
                        "uncertainty_reason": c.get("uncertainty_reason"),
                        "confidence": c.get("confidence"),
                    }
                )
        return alerts

    @classmethod
    def _extract_context_phrases(cls, year: str, location: str) -> List[str]:
        phrases: List[str] = []
        clean_year = str(year or "").strip()
        if clean_year:
            phrases.append(clean_year)
        for loc_part in str(location or "").split(","):
            clean_part = loc_part.strip()
            if clean_part:
                phrases.append(clean_part)
        return phrases

    @classmethod
    def _build_spatial_composition_lead(
        cls, policy_matrix: Dict[str, Any]
    ) -> str:
        """依全地貌政策矩陣動態生成精煉空間構圖與天空／水域引導詞 (<= 10 tokens，零城市硬編碼)。"""
        perspective_policy = policy_matrix.get("perspective_policy", "")
        vertical_policy = policy_matrix.get("vertical_mass_policy", "")
        backdrop_policy = policy_matrix.get("backdrop_sky_policy", "")

        if vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value:
            return "wide open coastal harbour vista, open water"
        if (
            backdrop_policy == BackdropSkyPolicy.RELEASE_UPPER_SKY.value
            or vertical_policy == VerticalMassPolicy.TRUNCATE_TO_LOW_RISE.value
        ):
            return "wide perspective street, open blue sky"
        if perspective_policy == PerspectivePolicy.LOCK_STREET_CORRIDOR.value:
            return "wide perspective boulevard, tall skyline framing sky"
        return "wide realistic outdoor urban landscape"

    @classmethod
    def compile_global_synthesis_directives(
        cls,
        plan_data: Dict[str, Any],
        year: str,
        location: str,
        remediation_directives: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        全地貌五槽保底配額編譯器 (零單一地點硬改，嚴格 <= 75 CLIP tokens)：
        直接消費 vlm_service.py 產出之正交結構化三實體欄位 (architectural / vehicle / pedestrian)，
        並融合空間構圖與 35mm Kodachrome 光學底片質感，確保五大核心元素 100% 抵達 Node 5。
        """
        visual_arch = plan_data.get("visual_archetype", {})
        policy_matrix = plan_data.get("policy_matrix", {})
        contracts = plan_data.get("region_contracts", [])

        clean_location = re.sub(r"\s*,\s*", " ", str(location or "").strip())
        context_phrases = cls._extract_context_phrases(year, location)

        spatial_slot = cls._build_spatial_composition_lead(policy_matrix)
        era_slot = (
            f"{year} {clean_location} Kodachrome daylight photo, 35mm film grain".strip()
            if (year or clean_location)
            else PHOTOREALISTIC_DOCUMENTARY_LEAD
        )

        arch_slot = str(
            plan_data.get("verified_architectural_features", "")
        ).strip()
        vehicle_slot = str(
            plan_data.get("verified_vehicle_features", "")
        ).strip()
        pedestrian_slot = str(
            plan_data.get("verified_pedestrian_features", "")
        ).strip()

        # 向後相容備援：若外部呼叫端未填寫結構化欄位，由區域合約安全回退
        if not arch_slot:
            for c in contracts:
                if isinstance(c, dict) and c.get("topological_zone") in (
                    "LEFT_FACADE",
                    "CENTRAL_BACKDROP",
                    "RIGHT_FACADE",
                ):
                    arch_slot = str(
                        c.get("regional_positive_prompt", "")
                    ).strip()
                    if arch_slot:
                        break
            if not arch_slot:
                arch_slot = str(
                    visual_arch.get(
                        "architectural_prompt",
                        f"authentic {year} {clean_location} vernacular buildings",
                    )
                ).strip()

        if not vehicle_slot:
            for c in contracts:
                if isinstance(c, dict) and c.get("topological_zone") in (
                    "STREET_CORRIDOR",
                    "WATER_AND_DOCKYARD",
                ):
                    vehicle_slot = str(
                        c.get("regional_positive_prompt", "")
                    ).strip()
                    if vehicle_slot:
                        break
            if not vehicle_slot:
                vehicle_slot = f"period {year} {clean_location} street and vintage vehicles".strip()

        if not pedestrian_slot:
            pedestrian_slot = f"local pedestrians in authentic {year} period attire".strip()

        if remediation_directives:
            cleaned_directives = [
                str(d).strip() for d in remediation_directives if str(d).strip()
            ]
            if cleaned_directives:
                primary_remediation = cleaned_directives[FIRST_ITEM_INDEX]
                arch_slot = (
                    f"{arch_slot}, {primary_remediation}"
                    if arch_slot
                    else primary_remediation
                )

        compiled = _compile_five_slot_budgeted_prompt(
            slot_texts={
                "spatial": spatial_slot,
                "era": era_slot,
                "architectural": arch_slot,
                "vehicle": vehicle_slot,
                "pedestrian": pedestrian_slot,
            },
            context_phrases=context_phrases,
            max_total_tokens=MAX_GLOBAL_PROMPT_TOKEN_BUDGET,
        )
        compiled["negative_prompt"] = ARCHIVAL_DOCUMENTARY_QUALITY_NEG
        return compiled

    @classmethod
    def compile_targeted_repair_directives(
        cls,
        plan_data: Dict[str, Any],
        year: str,
        location: str,
        target_zones: List[str],
        remediation_directives: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        contracts = plan_data.get("region_contracts", [])
        visual_arch = plan_data.get("visual_archetype", {})
        color_palette = plan_data.get("verified_color_palette_prompt", "")
        clean_location = re.sub(r"\s*,\s*", " ", str(location or "").strip())
        context_phrases = cls._extract_context_phrases(year, location)

        if target_zones == ["SKY_CANVAS"]:
            sky_pos = (
                "Kodachrome archival daylight photo, 35mm film grain, "
                "clear unobstructed bright blue sky, natural atmospheric horizon"
            )
            sky_tokens = _estimate_clip_token_count(sky_pos)
            return {
                "positive_prompt": sky_pos,
                "negative_prompt": SKY_ISOLATION_NEGATIVE_PREFIX
                + ARCHIVAL_DOCUMENTARY_QUALITY_NEG,
                "compiled_prompt_word_count": len(sky_pos.split()),
                "compiled_prompt_token_estimate": sky_tokens,
                "prompt_token_budget": MAX_REPAIR_PROMPT_TOKEN_BUDGET,
                "within_clip_primary_chunk": (
                    sky_tokens <= CLIP_PRIMARY_CHUNK_TOKEN_LIMIT
                ),
                "prompt_truncation_detected": False,
                "dropped_prompt_clauses": [],
                "slot_token_usage": {},
                "missing_entity_slots": [],
            }

        segment_groups: List[str] = [
            f"{year} {clean_location} Kodachrome daylight photo, 35mm film grain".strip(),
        ]

        for c in contracts:
            if (
                isinstance(c, dict)
                and c.get("topological_zone") in target_zones
                and c.get("topological_zone") != "SKY_CANVAS"
            ):
                r_pos = str(c.get("regional_positive_prompt", "")).strip()
                if r_pos:
                    segment_groups.append(r_pos)

        if "SKY_CANVAS" in target_zones:
            segment_groups.append("clear unobstructed blue sky in upper frame")

        if len(segment_groups) < MIN_REPAIR_PROMPT_SEGMENTS_FLOOR:
            segment_groups.append(
                visual_arch.get(
                    "architectural_prompt",
                    color_palette
                    or f"period-accurate {year} {clean_location} streetscape",
                )
            )

        if remediation_directives:
            segment_groups.append(remediation_directives[FIRST_ITEM_INDEX])

        compiled = _compile_sequential_repair_prompt(
            segments=segment_groups,
            context_phrases=context_phrases,
            max_tokens=MAX_REPAIR_PROMPT_TOKEN_BUDGET,
        )
        compiled["negative_prompt"] = ARCHIVAL_DOCUMENTARY_QUALITY_NEG
        return compiled

# ==============================================================================
# 4. 全地貌真實深度手術閉環調度器 & P0 終局守門員 (AgentService)
# ==============================================================================
class AgentService:
    MAX_CORRECTION_PASSES = DEFAULT_MAX_CORRECTION_PASSES

    MAX_PROTECTED_LEAK_MSE = DEFAULT_MAX_PROTECTED_LEAK_MSE
    MIN_STRUCTURE_REWRITE_STD = DEFAULT_MIN_STRUCTURE_REWRITE_STD
    MIN_SKY_REWRITE_STD = DEFAULT_MIN_SKY_REWRITE_STD

    def __init__(self, job_manager: JobManager):
        self.job_manager = job_manager

    def _pre_generation_mask_and_geometry_gate(
        self,
        pass_num: int,
        mode_label: str,
        is_global_pass: bool,
        base_bytes: bytes,
        mask_bytes: bytes,
        ctrl_bytes: bytes,
        depth_bytes: Optional[bytes],
        rewrite_ratio: float,
        allowed_max_repair_ratio: float,
        mask_stats: Dict[str, Any],
        depth_surgery_audit: Dict[str, Any],
        directives: Dict[str, Any],
    ) -> None:
        """
        三維前置閉環硬性閘門 (在送出 ComfyUI 耗時生圖前，同步核驗 遮罩 × 真實深度手術 × 五槽 Prompt 實體)：
        任一項違反契約立即拋出 ValueError / RuntimeError 中止，絕不放行空跑。
        """
        # 維度 1：張量對齊與四算子純二值遮罩契約
        with (
            Image.open(io.BytesIO(base_bytes)) as b_img,
            Image.open(io.BytesIO(mask_bytes)) as m_img,
            Image.open(io.BytesIO(ctrl_bytes)) as c_img,
        ):
            if b_img.size != m_img.size or b_img.size != c_img.size:
                raise ValueError(
                    f"[P2 前置檢查失敗] 張量尺寸不對齊: Base={b_img.size}, Mask={m_img.size}, "
                    f"Ctrl={c_img.size}"
                )
            if ENABLE_REAL_DEPTH_PREPROCESSOR:
                if depth_bytes is None:
                    raise ValueError(
                        f"[P2 前置檢查失敗] Pass {pass_num} 已啟用真實深度但缺少 depth_bytes！"
                    )
                with Image.open(io.BytesIO(depth_bytes)) as d_img:
                    if b_img.size != d_img.size:
                        raise ValueError(
                            f"[P2 前置檢查失敗] 張量尺寸不對齊: Base={b_img.size}, Mask={m_img.size}, "
                            f"Ctrl={c_img.size}, Depth={d_img.size}"
                        )

        if not bool(mask_stats.get("dimensions_aligned", False)):
            raise ValueError(
                f"[P2 遮罩審計失敗] 遮罩與原圖尺寸不一致: {mask_stats}"
            )

        if not bool(mask_stats.get("is_strict_binary", False)):
            raise ValueError(
                f"[純二值遮罩攔截] Pass {pass_num} 送入 ComfyUI 的遮罩含灰階洩漏 "
                f"({mask_stats.get('grey_1_to_254_leak_pct')}%)，拒絕執行！"
            )

        lock_breakdown = mask_stats.get("lock_source_breakdown_pct", {})
        demolish_unexpected_pct = _safe_float(
            lock_breakdown.get("demolish_unexpected_pct"), ZERO_TOLERANCE_FLOAT
        )
        if demolish_unexpected_pct > ZERO_TOLERANCE_FLOAT:
            raise ValueError(
                f"[四算子契約硬性攔截] Pass {pass_num} 的 DEMOLISH 區域偵測到異常鎖定像素 "
                f"(demolish_unexpected_pct={demolish_unexpected_pct}%)，違反 FULL_RECONSTRUCT 契約，拒絕執行！"
            )

        if pass_num > FIRST_PASS_NUM and mode_label == "TRUE_TARGETED_REPAIR":
            if rewrite_ratio > (allowed_max_repair_ratio + REPAIR_GATE_TOLERANCE):
                raise RuntimeError(
                    f"[P1/P2 局部修補硬性斷言失敗] Pass {pass_num} 有效修補面積 ({rewrite_ratio * PERCENTAGE_SCALE:.1f}%) "
                    f"超出允許上限 ({allowed_max_repair_ratio * PERCENTAGE_SCALE:.1f}%)！"
                )

        # 維度 2：真實單目深度手術有效契約 (僅於 ENABLE_REAL_DEPTH_PREPROCESSOR=True 時啟用，路線 A 跳過)
        if ENABLE_REAL_DEPTH_PREPROCESSOR and not bool(
            depth_surgery_audit.get("depth_surgery_valid", False)
        ):
            raise ValueError(
                f"[真實深度手術契約攔截] Pass {pass_num} 深度手術未達標，拒絕退回假平盒或未削頂狀態: "
                f"{depth_surgery_audit}"
            )

        # 維度 3：Prompt CLIP 第 1 區塊與五槽實體覆蓋契約 (杜絕雙層電車或行人再次被靜默截斷)
        if not bool(directives.get("within_clip_primary_chunk", False)):
            raise ValueError(
                f"[CLIP 視窗硬性攔截] Pass {pass_num} 正向 Prompt 估算 Token "
                f"({directives.get('compiled_prompt_token_estimate')}) 超出第 1 區塊上限 "
                f"({CLIP_PRIMARY_CHUNK_TOKEN_LIMIT})，拒絕送入 ComfyUI！"
            )

        if is_global_pass:
            missing_slots = list(directives.get("missing_entity_slots", []))
            if missing_slots:
                raise ValueError(
                    f"[全實體覆蓋硬性攔截] Pass {pass_num} 全域 Prompt 缺少核心實體槽: {missing_slots}，"
                    "拒絕在缺失建築／載具／行人指令下執行生成！"
                )

    async def run_time_machine_pipeline(
        self, job_id: str, year: str, location: str, image_bytes: bytes
    ) -> bytes:
        is_isolation_mode = VISUAL_REFERENCE_MODE == MODE_ISOLATION_OFF
        stage_label = (
            "階段 A (純淨隔離測試：停用 IPAdapter 與後處理歷史調色)"
            if is_isolation_mode
            else f"階段 B (視覺參考對照模式：{VISUAL_REFERENCE_MODE})"
        )
        strict_label = "ACTIVE" if STRICT_ENFORCEMENT_ACTIVE else "INACTIVE"
        logger.info(
            f"[{job_id}] 🚀 啟動時光機 {PIPELINE_VERSION_TAG} {stage_label} | "
            f"VisualRefMode={VISUAL_REFERENCE_MODE} (StrictCheck={strict_label}) | "
            f"Passes={self.MAX_CORRECTION_PASSES} | FixedSeed={FIXED_DEBUG_SEED} | "
            f"目標: {location}, {year}"
        )

        # Stage 0: 無黑邊影像標準化 (cv2.BORDER_REPLICATE，黑名單 #4)
        original_standardized_bytes, metadata = process_and_standardize_image(
            image_bytes
        )
        processed_input_path = self.job_manager.save_image(
            job_id,
            STAGE_ZERO_PASS_NUM,
            "processed_input.png",
            original_standardized_bytes,
        )

        snapshot_manager = CandidateSnapshotManager(original_standardized_bytes)

        # Stage 1: 歷史證據檢索與跨年代場景變化圖規劃 (Pass 0)
        logger.info(
            f"[{job_id}] 🧠 [Stage 1] 啟動歷史證據檢索與跨年代場景變化圖規劃..."
        )
        plan_eval = await plan_historical_reconstruction(
            original_standardized_bytes, year, location
        )
        raw_ref_image_path = plan_eval.pop("reference_image_path", None)
        reference_image_bytes = plan_eval.pop("reference_image_bytes", None)
        reference_is_monochrome = bool(
            plan_eval.pop("reference_is_monochrome", False)
        )
        color_reference_bytes = plan_eval.pop("color_reference_bytes", None)
        input_is_daylight = bool(plan_eval.pop("input_is_daylight", True))
        self.job_manager.save_metadata(
            job_id,
            STAGE_ZERO_PASS_NUM,
            "qa_result.json",
            _sanitize_report_payload(plan_eval),
        )

        # 僅於非隔離模式 (ENABLE_IPADAPTER=True) 時才準備送入 Node 16 之參考圖 (黑名單 #5)
        ipadapter_ref_path: Optional[str] = None
        if ENABLE_IPADAPTER:
            ipadapter_ref_path = raw_ref_image_path
            prepared_ipa_ref_bytes = prepare_ipadapter_reference_image(
                reference_image_bytes=reference_image_bytes,
                reference_is_monochrome=reference_is_monochrome,
                color_reference_bytes=color_reference_bytes,
                input_is_daylight=input_is_daylight,
            )
            if prepared_ipa_ref_bytes is not None:
                ipadapter_ref_path = self.job_manager.save_image(
                    job_id,
                    STAGE_ZERO_PASS_NUM,
                    "ipadapter_historical_ref.png",
                    prepared_ipa_ref_bytes,
                )

        plan_data = plan_eval.get("raw_semantic_data", {})
        plan_id = plan_data.get("plan_id", "PLAN_FALLBACK")
        evidence_ref_id = plan_data.get("evidence_ref_id", "EVID_UNKNOWN")
        requires_direct_archival_ref = (
            plan_data.get("grounding_mode") == "DIRECT_ARCHIVAL_EVIDENCE"
        )
        allowed_max_stories = _safe_int(
            plan_data.get("max_historical_stories"), DEFAULT_LOW_RISE_MAX_STORIES
        )
        policy_matrix = plan_data.get("policy_matrix", {})
        geo_profile = plan_data.get("geography_profile", {})
        perspective_policy = policy_matrix.get("perspective_policy", "")
        vertical_policy = policy_matrix.get("vertical_mass_policy", "")
        surface_topo_policy = policy_matrix.get("surface_topo_policy", "")
        backdrop_policy = policy_matrix.get("backdrop_sky_policy", "")
        outer_wing_max_height = _safe_float(
            geo_profile.get("outer_wing_max_height_ratio"),
            DEFAULT_OUTER_WING_MAX_HEIGHT_RATIO,
        )
        target_max_height = _safe_float(
            geo_profile.get("max_architecture_height_ratio"),
            DEFAULT_HISTORICAL_CEILING_RATIO,
        )
        is_waterfront_demolition = (
            vertical_policy == VerticalMassPolicy.DEMOLISH_TO_WATER_LEVEL.value
        )
        enforce_low_rise_truncation = (
            backdrop_policy == BackdropSkyPolicy.RELEASE_UPPER_SKY.value
            or vertical_policy == VerticalMassPolicy.TRUNCATE_TO_LOW_RISE.value
        )
        enforce_envelope_and_story_audit = (
            enforce_low_rise_truncation or is_waterfront_demolition
        )
        effective_height_ceiling = (
            target_max_height
            if is_waterfront_demolition
            else outer_wing_max_height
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

        initial_error_level = plan_eval.get("error_level", "CONTENT_REJECT")

        if initial_error_level == "SYSTEM_FATAL":
            raise HTTPException(
                status_code=HTTP_STATUS_INTERNAL_ERROR,
                detail="系統視覺規劃大腦配置錯誤",
            )

        if initial_error_level == "SYSTEM_WARNING_SKIP" or not plan_data:
            raise HTTPException(
                status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                detail="Stage 1 歷史規劃服務暫時無法回應，請稍後重試。",
            )

        if plan_eval.get("pass", False) and initial_error_level == "NONE":
            logger.info(
                f"[{job_id}] ✅ Stage 1 判定輸入影像已符合 {year} {location} 史實特徵，直接輸出。"
            )
            return crop_to_original(original_standardized_bytes, metadata)

        human_alerts = SemanticRouter.extract_human_confirmation_alerts(plan_data)
        if human_alerts:
            self.job_manager.save_metadata(
                job_id,
                STAGE_ZERO_PASS_NUM,
                "human_confirmation_alerts.json",
                {"alerts": human_alerts},
            )

        # Stage 1.5: 單次提取原圖真實單目深度圖並原子快取 (路線 A 關閉時完全跳過，防止觸發 HTTP 503)
        raw_scene_depth_bytes: Optional[bytes] = None
        depth_preprocessor_used: Optional[str] = None
        depth_ckpt_used: Optional[str] = None
        if ENABLE_REAL_DEPTH_PREPROCESSOR:
            logger.info(
                f"[{job_id}] 🧭 [Stage 1.5] 提取原圖真實 3D 單目深度圖供全地貌四算子空間手術..."
            )
            depth_extract_result = extract_real_scene_depth_map(
                input_image_path=processed_input_path
            )
            raw_scene_depth_bytes = depth_extract_result["depth_image_bytes"]
            depth_preprocessor_used = depth_extract_result["preprocessor_used"]
            depth_ckpt_used = depth_extract_result["ckpt_used"]
            self.job_manager.save_image(
                job_id,
                STAGE_ZERO_PASS_NUM,
                "raw_scene_depth.png",
                raw_scene_depth_bytes,
            )
        else:
            logger.info(
                f"[{job_id}] 🧭 [Stage 1.5] 路線 A (ENABLE_REAL_DEPTH_PREPROCESSOR=False)，"
                "跳過 ComfyUI 線上真實深度提取，設定 raw_scene_depth_bytes=None。"
            )

        remediation_directives: List[str] = []
        failed_region_ids: List[str] = []
        failed_topological_zones: List[str] = []
        verified_passing_zones: List[str] = []
        already_repaired_zones: List[str] = []
        primary_defect_zone: str = "NONE"
        requires_global_reconstruction: bool = False
        global_retry_count: int = ZERO_COUNT
        last_stories_exceeded: bool = False

        final_qa_passed: bool = False
        microgate_rejected_passes: List[int] = []
        last_microgate_reason: str = ""
        last_microgate_rejected_snapshot: Dict[str, Any] = {}
        last_qa_eval: Dict[str, Any] = {}
        last_execution_audit: Dict[str, Any] = {}
        last_mask_stats: Dict[str, Any] = {}
        last_depth_surgery_audit: Dict[str, Any] = {}
        last_cv_compliance: Dict[str, Any] = {}
        last_phase1_metrics: Dict[str, Any] = {}

        # Stage 2, 3 & 4:
        for pass_num in range(
            FIRST_PASS_NUM, self.MAX_CORRECTION_PASSES + NEXT_ITEM_OFFSET
        ):
            if (
                pass_num == FIRST_PASS_NUM
                or snapshot_manager.best_candidate_bytes is None
                or not snapshot_manager.best_has_valid_foundation
                or requires_global_reconstruction
                or not failed_topological_zones
            ):
                mode_label = "ANCHORED_GLOBAL_CANDIDATE"
                is_global_pass = True
                already_repaired_zones = []
                is_clean_slate_global_rebuild = (
                    global_retry_count == ZERO_COUNT
                    or snapshot_manager.best_candidate_bytes is None
                    or not snapshot_manager.best_has_valid_foundation
                    or requires_global_reconstruction
                )
                if is_clean_slate_global_rebuild:
                    verified_passing_zones = []
                effective_global_verified_zones = (
                    []
                    if is_clean_slate_global_rebuild
                    else verified_passing_zones
                )
                effective_global_best_candidate = (
                    None
                    if is_clean_slate_global_rebuild
                    else snapshot_manager.best_candidate_bytes
                )
                adaptive_feedback = {
                    "retry_index": global_retry_count,
                    "stories_exceeded": last_stories_exceeded,
                    "verified_passing_zones": effective_global_verified_zones,
                }
                directives = SemanticRouter.compile_global_synthesis_directives(
                    plan_data=plan_data,
                    year=year,
                    location=location,
                    remediation_directives=remediation_directives,
                )
                tensors = build_unified_global_tensors(
                    image_bytes=original_standardized_bytes,
                    plan_data=plan_data,
                    raw_scene_depth_bytes=raw_scene_depth_bytes,
                    adaptive_feedback=adaptive_feedback,
                    best_candidate_bytes=effective_global_best_candidate,
                    enable_real_depth=ENABLE_REAL_DEPTH_PREPROCESSOR,
                )
                global_retry_count += NEXT_ITEM_OFFSET
            else:
                mode_label = "TRUE_TARGETED_REPAIR"
                is_global_pass = False
                candidate_base = snapshot_manager.get_best_candidate_canvas()
                selected_zone = select_single_priority_defect_zone(
                    primary_defect_zone=primary_defect_zone,
                    failed_topological_zones=failed_topological_zones,
                    already_repaired_zones=already_repaired_zones,
                )
                tensors = build_targeted_repair_tensors(
                    current_canvas_bytes=candidate_base,
                    original_bytes=original_standardized_bytes,
                    plan_data=plan_data,
                    failed_region_ids=failed_region_ids,
                    failed_topological_zones=failed_topological_zones,
                    raw_scene_depth_bytes=raw_scene_depth_bytes,
                    target_single_zone=selected_zone,
                    enable_real_depth=ENABLE_REAL_DEPTH_PREPROCESSOR,
                )
                repaired_now = tensors["repaired_topological_zones"]
                for rz in repaired_now:
                    if rz not in already_repaired_zones:
                        already_repaired_zones.append(rz)
                directives = SemanticRouter.compile_targeted_repair_directives(
                    plan_data=plan_data,
                    year=year,
                    location=location,
                    target_zones=repaired_now,
                    remediation_directives=remediation_directives,
                )

            prepared_base_bytes = tensors["prepared_base_canvas_bytes"]
            inpaint_mask_bytes = tensors["inpaint_noise_mask_bytes"]
            ctrl_map_bytes = tensors["structural_control_map_bytes"]
            depth_map_bytes = (
                tensors.get("depth_control_map_bytes")
                if ENABLE_REAL_DEPTH_PREPROCESSOR
                else None
            )
            lock_mask_bytes = tensors["composite_protection_mask_bytes"]
            lock_source_breakdown = tensors["lock_source_breakdown_pct"]
            depth_surgery_audit = tensors["depth_surgery_audit"]
            pass_depth_surgery_audit = depth_surgery_audit
            effective_denoise = tensors["recommended_denoise"]
            effective_ctrl_strength = tensors["recommended_controlnet_strength"]
            effective_ctrl_end_pct = tensors["recommended_controlnet_end_percent"]
            effective_depth_strength = (
                tensors["recommended_depth_controlnet_strength"]
                if ENABLE_REAL_DEPTH_PREPROCESSOR
                else MIN_ACTIVE_DEPTH_STRENGTH
            )
            effective_depth_end_pct = tensors[
                "recommended_depth_controlnet_end_percent"
            ]
            effective_ipa_weight = tensors["recommended_ipadapter_weight"]
            effective_ipa_end_at = tensors["recommended_ipadapter_end_at"]
            rewrite_ratio = tensors["rewrite_coverage_ratio"]
            protected_ratio = tensors["protected_coverage_ratio"]
            allowed_max_repair_ratio = tensors["allowed_max_repair_ratio"]
            repaired_zones = tensors["repaired_topological_zones"]
            target_zone_label = ",".join(repaired_zones)
            base_for_composite = prepared_base_bytes

            # 遮罩可視化存圖、純二值與鎖定像素溯源審計
            mask_overlay_bytes, mask_stats = generate_mask_diagnostic_artifacts(
                base_canvas_bytes=prepared_base_bytes,
                inpaint_noise_mask_bytes=inpaint_mask_bytes,
                composite_protection_mask_bytes=lock_mask_bytes,
                plan_data=plan_data,
                lock_source_breakdown_pct=lock_source_breakdown,
            )
            pass_mask_stats = mask_stats
            self.job_manager.save_image(
                job_id, pass_num, "debug_mask_overlay.png", mask_overlay_bytes
            )
            self.job_manager.save_metadata(
                job_id, pass_num, "debug_mask_stats.json", mask_stats
            )
            logger.info(
                f"🔍 [Pass {pass_num} 遮罩可視化與溯源審計] 尺寸對齊={mask_stats.get('dimensions_aligned')} | "
                f"純二值={mask_stats.get('is_strict_binary')} | "
                f"白(重繪255)={mask_stats.get('white_rewrite_255_pct')}% | "
                f"黑(鎖定0)={mask_stats.get('black_lock_0_pct')}% | "
                f"灰階洩漏={mask_stats.get('grey_1_to_254_leak_pct')}% | "
                f"鎖定溯源={mask_stats.get('lock_source_breakdown_pct')}"
            )
            logger.info(
                f"📝 [Pass {pass_num} 五槽保底 CLIP 編譯] "
                f"估算Token={directives['compiled_prompt_token_estimate']}/{directives['prompt_token_budget']} "
                f"(詞數={directives['compiled_prompt_word_count']}, CLIP主視窗<={CLIP_PRIMARY_CHUNK_TOKEN_LIMIT}: {directives['within_clip_primary_chunk']}) | "
                f"五槽配額={directives.get('slot_token_usage', {})} | "
                f"缺漏實體槽={directives.get('missing_entity_slots', [])} | "
                f"溢出子句數={len(directives['dropped_prompt_clauses'])} | "
                f"實際正向Prompt=\"{directives['positive_prompt']}\""
            )
            if directives["prompt_truncation_detected"]:
                logger.warning(
                    f"⚠️ [Pass {pass_num} Prompt 溢出明細] {directives['dropped_prompt_clauses']}"
                )

            # 三維前置閉環硬性閘門 (遮罩 × 真實深度手術 × 五槽 Prompt 實體)
            self._pre_generation_mask_and_geometry_gate(
                pass_num=pass_num,
                mode_label=mode_label,
                is_global_pass=is_global_pass,
                base_bytes=prepared_base_bytes,
                mask_bytes=inpaint_mask_bytes,
                ctrl_bytes=ctrl_map_bytes,
                depth_bytes=depth_map_bytes,
                rewrite_ratio=rewrite_ratio,
                allowed_max_repair_ratio=allowed_max_repair_ratio,
                mask_stats=mask_stats,
                depth_surgery_audit=depth_surgery_audit,
                directives=directives,
            )

            base_path = self.job_manager.save_image(
                job_id, pass_num, "base_input.png", prepared_base_bytes
            )
            inpaint_mask_path = self.job_manager.save_image(
                job_id, pass_num, "inpaint_noise_mask.png", inpaint_mask_bytes
            )
            ctrl_map_path = self.job_manager.save_image(
                job_id, pass_num, "structural_control_map.png", ctrl_map_bytes
            )
            depth_map_path: Optional[str] = None
            if (
                ENABLE_REAL_DEPTH_PREPROCESSOR
                and depth_map_bytes is not None
                and effective_depth_strength > MIN_ACTIVE_DEPTH_STRENGTH
            ):
                depth_map_path = self.job_manager.save_image(
                    job_id, pass_num, "depth_control_map.png", depth_map_bytes
                )
            self.job_manager.save_image(
                job_id, pass_num, "composite_lock_mask.png", lock_mask_bytes
            )

            logger.info(
                f"[{job_id}] 🎨 [Stage 3 {mode_label}] Pass {pass_num}/{self.MAX_CORRECTION_PASSES} | "
                f"TargetZones: {repaired_zones} | 白(重繪): {rewrite_ratio * PERCENTAGE_SCALE:.1f}% | "
                f"黑(鎖定): {protected_ratio * PERCENTAGE_SCALE:.1f}% | Denoise: {effective_denoise:.2f} | "
                f"M-LSD: {effective_ctrl_strength:.2f} (EndPct: {effective_ctrl_end_pct:.2f}) | "
                f"RealDepth: {effective_depth_strength:.2f} (EndPct: {effective_depth_end_pct:.2f}) | "
                f"VisualRefMode={VISUAL_REFERENCE_MODE}"
            )

            comfy_result = run_comfyui_global_rebuild(
                year=year,
                location=location,
                base_image_path=base_path,
                mask_image_path=inpaint_mask_path,
                denoise=effective_denoise,
                controlnet_strength=effective_ctrl_strength,
                pos_prompt=directives["positive_prompt"],
                neg_prompt=directives["negative_prompt"],
                controlnet_image_path=ctrl_map_path,
                controlnet_end_percent=effective_ctrl_end_pct,
                depth_image_path=(
                    depth_map_path if ENABLE_REAL_DEPTH_PREPROCESSOR else None
                ),
                depth_controlnet_strength=(
                    effective_depth_strength
                    if ENABLE_REAL_DEPTH_PREPROCESSOR
                    else MIN_ACTIVE_DEPTH_STRENGTH
                ),
                depth_controlnet_end_percent=effective_depth_end_pct,
                reference_image_path=ipadapter_ref_path,
                ipadapter_weight=effective_ipa_weight,
                ipadapter_end_at=effective_ipa_end_at,
                requires_direct_archival_ref=requires_direct_archival_ref,
            )

            raw_gen_bytes = comfy_result["image_bytes"]
            seed_used = int(comfy_result["seed_used"])
            historical_reference_applied = bool(
                comfy_result["historical_reference_applied"]
            )
            ipadapter_status = str(comfy_result["ipadapter_status"])
            depth_control_applied = bool(comfy_result["depth_control_applied"])
            depth_control_status = str(comfy_result["depth_control_status"])

            # 階段 A 隔離測試中停用後處理 LAB 歷史圖調色，僅保留 Auto-Levels 去霧與溫和日間明度守恆
            enable_post_color_transfer = not is_isolation_mode
            post_color_ref_bytes = (
                color_reference_bytes if enable_post_color_transfer else None
            )
            post_color_ref_applied = bool(
                enable_post_color_transfer and (post_color_ref_bytes is not None)
            )

            execution_audit = {
                "pipeline_version": PIPELINE_VERSION_TAG,
                "seed_used": seed_used,
                "prompt_id": comfy_result["prompt_id"],
                "visual_reference_mode": comfy_result["visual_reference_mode"],
                "ipadapter_requested": comfy_result["ipadapter_requested"],
                "strict_enforcement_active": comfy_result[
                    "strict_enforcement_active"
                ],
                "historical_reference_applied": historical_reference_applied,
                "post_color_ref_applied": post_color_ref_applied,
                "ipadapter_status": ipadapter_status,
                "depth_preprocessor_used": depth_preprocessor_used,
                "depth_ckpt_used": depth_ckpt_used,
                "depth_control_requested": comfy_result[
                    "depth_control_requested"
                ],
                "depth_control_applied": depth_control_applied,
                "depth_control_status": depth_control_status,
                "depth_image_uploaded": comfy_result["depth_image_uploaded"],
                "depth_surgery_audit": depth_surgery_audit,
                "executed_nodes": comfy_result["executed_nodes"],
                "missing_models": comfy_result["missing_models"],
                "reference_image_uploaded": comfy_result[
                    "reference_image_uploaded"
                ],
                "compiled_positive_prompt": directives["positive_prompt"],
                "compiled_prompt_word_count": directives[
                    "compiled_prompt_word_count"
                ],
                "compiled_prompt_token_estimate": directives[
                    "compiled_prompt_token_estimate"
                ],
                "prompt_token_budget": directives["prompt_token_budget"],
                "within_clip_primary_chunk": directives[
                    "within_clip_primary_chunk"
                ],
                "slot_token_usage": directives.get("slot_token_usage", {}),
                "missing_entity_slots": directives.get(
                    "missing_entity_slots", []
                ),
                "prompt_truncation_detected": directives[
                    "prompt_truncation_detected"
                ],
                "dropped_prompt_clauses": directives["dropped_prompt_clauses"],
            }
            pass_execution_audit = execution_audit

            color_stabilized_gen_bytes = stabilize_archival_color_grading(
                target_image_bytes=raw_gen_bytes,
                color_reference_bytes=post_color_ref_bytes,
                original_image_bytes=original_standardized_bytes,
                input_is_daylight=input_is_daylight,
                enable_archival_color_transfer=enable_post_color_transfer,
            )

            _, raw_vae_drift_mse, _ = calculate_rewrite_diff(
                base_for_composite,
                color_stabilized_gen_bytes,
                inpaint_mask_bytes,
            )

            composited_bytes = composite_locked_regions(
                original_bytes=original_standardized_bytes,
                generated_bytes=color_stabilized_gen_bytes,
                composite_protection_mask_bytes=lock_mask_bytes,
                base_canvas_bytes=base_for_composite,
                inpaint_noise_mask_bytes=inpaint_mask_bytes,
            )

            # 雙基準物理驗證：重繪幅度對照現代原圖，鎖定區零洩漏對照當輪鎖定基底
            rewrite_mse, _, rewrite_std = calculate_rewrite_diff(
                original_standardized_bytes, composited_bytes, inpaint_mask_bytes
            )
            _, post_protected_mse, _ = calculate_rewrite_diff(
                base_for_composite, composited_bytes, inpaint_mask_bytes
            )

            protected_mse_str = (
                "N/A (0% 鎖定區)"
                if post_protected_mse < ZERO_TOLERANCE_FLOAT
                else (
                    f"{post_protected_mse:.2f} "
                    f"(合成前VAE漂移={raw_vae_drift_mse:.2f}, 黑鎖定佔比={protected_ratio * PERCENTAGE_SCALE:.1f}%)"
                )
            )
            logger.info(
                f"📊 [Pass {pass_num} Micro-Gate] Seed={seed_used} | "
                f"相對於原圖之核心重繪 MSE: {rewrite_mse:.2f} (最低門檻={MIN_EFFECTIVE_REWRITE_MSE}) | "
                f"鎖定保護區 MSE: {protected_mse_str} | "
                f"核心重繪 StdDev: {rewrite_std:.2f}"
            )

            min_required_std = (
                self.MIN_SKY_REWRITE_STD
                if (
                    len(repaired_zones) == NEXT_ITEM_OFFSET
                    and repaired_zones[FIRST_ITEM_INDEX]
                    in LOW_TEXTURE_REWRITE_ZONES
                )
                else self.MIN_STRUCTURE_REWRITE_STD
            )

            if (
                post_protected_mse >= ZERO_TOLERANCE_FLOAT
                and post_protected_mse > self.MAX_PROTECTED_LEAK_MSE
            ) or rewrite_std < min_required_std:
                microgate_rejected_passes.append(pass_num)
                last_microgate_reason = (
                    f"Pass {pass_num} 遭 Micro-Gate 攔截 "
                    f"(保護區洩漏 MSE={post_protected_mse:.2f} > 上限 {self.MAX_PROTECTED_LEAK_MSE} "
                    f"或核心重繪 StdDev={rewrite_std:.2f} < 門檻 {min_required_std})"
                )
                last_microgate_rejected_snapshot = {
                    "execution_audit": pass_execution_audit,
                    "mask_stats": pass_mask_stats,
                    "depth_surgery_audit": pass_depth_surgery_audit,
                }
                self.job_manager.save_image(
                    job_id,
                    pass_num,
                    "synthesized_output_microgate_rejected.png",
                    composited_bytes,
                )
                logger.error(
                    f"🚨 [Pass {pass_num} Micro-Gate 攔截] 保護區洩漏或重繪標準差過低，已另存法證圖並捨棄本輪輸出。"
                )
                continue

            self.job_manager.save_image(
                job_id, pass_num, "synthesized_output.png", composited_bytes
            )

            logger.info(
                f"[{job_id}] ⚖️ [Stage 4] 啟動三圖對照盲測取證 + 分離式 CV 天空／屋頂包絡審計 (Pass {pass_num})..."
            )

            cv_compliance = evaluate_geometric_compliance(
                generated_bytes=composited_bytes,
                plan_data=plan_data,
                original_bytes=original_standardized_bytes,
            )
            cv_sky_openness_pass = bool(
                cv_compliance.get(
                    "cv_sky_openness_pass",
                    cv_compliance.get("cv_sky_compliant", False),
                )
            )
            cv_rooftop_envelope_pass = bool(
                cv_compliance.get("cv_rooftop_envelope_pass", True)
            )
            cv_envelope_breached_zones = list(
                cv_compliance.get("cv_envelope_breached_zones", [])
            )
            cv_measured_heights = cv_compliance.get(
                "cv_measured_building_height_by_side", {}
            )
            cv_upper_sky_ratio = _safe_float(
                cv_compliance.get("upper_sky_pixel_ratio"), ZERO_TOLERANCE_FLOAT
            )
            clarity_score = compute_candidate_clarity_score(composited_bytes)
            raw_v4_stage4 = cv_compliance.get("corridor_structure_retention")
            v4_stage4_str = (
                f"{float(raw_v4_stage4):.2f}"
                if raw_v4_stage4 is not None
                else "N/A(面積不足豁免)"
            )
            logger.info(
                f"📐 [Stage 4 CV 分離式物理審計] "
                f"天空開闊度(不代表樓高合格): {cv_sky_openness_pass} "
                f"(邊緣密度={cv_compliance['upper_edge_density']}<={UPPER_SKY_EDGE_DENSITY_MAX}, "
                f"天空像素={cv_upper_sky_ratio * PERCENTAGE_SCALE:.1f}%>={MIN_CV_UPPER_SKY_PIXEL_RATIO * PERCENTAGE_SCALE:.0f}%, "
                f"檢測面積={cv_compliance.get('upper_sky_eval_area_pct', ZERO_TOLERANCE_FLOAT)}%) | "
                f"三側屋頂高度包絡: {cv_rooftop_envelope_pass} "
                f"(違規側={cv_envelope_breached_zones}, 分側實測高度={cv_measured_heights}) | "
                f"逐區重繪幅度: {cv_compliance.get('zone_rewrite_diffs', {})} | "
                f"未重繪殘留分區: {cv_compliance.get('under_restyled_zones', [])} | "
                f"走廊結構保留度: {v4_stage4_str} "
                f"(有效面積={cv_compliance.get('v4_eval_area_pct', ZERO_TOLERANCE_FLOAT)}%, "
                f"豁免={cv_compliance.get('v4_exemption_reason', 'NONE')}) | "
                f"非天空區清晰度: {clarity_score:.1f}/100"
            )

            qa_eval = await verify_reconstruction_dual_track(
                original_image_bytes=original_standardized_bytes,
                generated_image_bytes=composited_bytes,
                year=year,
                location=location,
                plan_data=plan_data,
                cv_compliance=cv_compliance,
                clarity_score=clarity_score,
                reference_image_bytes=reference_image_bytes,
                historical_reference_applied=historical_reference_applied,
            )
            qa_error_level = qa_eval.get("error_level", "")
            if qa_error_level == "SYSTEM_FATAL":
                raise HTTPException(
                    status_code=HTTP_STATUS_INTERNAL_ERROR,
                    detail="Stage 4 雙軌品管視覺審計系統配置錯誤",
                )
            if (
                qa_error_level == "SYSTEM_WARNING_SKIP"
                or qa_eval.get("service_unavailable") is True
            ):
                raise HTTPException(
                    status_code=HTTP_STATUS_SERVICE_UNAVAILABLE,
                    detail="Stage 4 雙軌品管視覺審計服務暫時無法回應，請稍後重試。",
                )
            qa_eval["execution_audit"] = execution_audit
            qa_eval["mask_audit_stats"] = mask_stats
            qa_eval["cv_geometric_audit"] = cv_compliance

            current_zone_map = qa_eval.get("zone_verification_map", {})
            merged_zone_map, unverified_zones = (
                snapshot_manager.merge_and_check_all_zones_verified(
                    is_global_pass=is_global_pass,
                    repaired_zones=repaired_zones,
                    current_qa_zone_map=current_zone_map,
                )
            )
            total_zone_count = len(merged_zone_map)

            if unverified_zones and bool(qa_eval.get("pass", False)):
                logger.warning(
                    f"🛡️ [分區合格矩陣攔截] 局部修補後仍有未達標分區 {unverified_zones}，拒絕放行全圖！"
                )
                qa_eval["pass"] = False
                qa_eval["error_level"] = "CONTENT_REJECT"
                qa_eval["failed_topological_zones"] = unverified_zones
                qa_eval["primary_defect_zone"] = unverified_zones[
                    FIRST_ITEM_INDEX
                ]

            qa_score = _safe_float(
                qa_eval.get("qa_compliance_score"), ZERO_TOLERANCE_FLOAT
            )
            measured_hsv_sat = qa_eval.get("measured_hsv_saturation")
            passing_zone_count = sum(
                NEXT_ITEM_OFFSET
                for passed in merged_zone_map.values()
                if passed
            )
            has_valid_foundation = bool(
                qa_eval.get("has_valid_global_foundation", False)
            )
            requires_global_reconstruction = bool(
                qa_eval.get("requires_global_reconstruction", False)
            )
            estimated_stories = _safe_int(
                qa_eval.get("estimated_max_building_stories"),
                DEFAULT_ESTIMATED_STORIES,
            )
            measured_height = _safe_float(
                qa_eval.get("measured_building_height_ratio"),
                DEFAULT_FALLBACK_HEIGHT_RATIO,
            )
            story_error = (
                max(ZERO_COUNT, estimated_stories - allowed_max_stories)
                if enforce_envelope_and_story_audit
                else ZERO_COUNT
            )
            last_stories_exceeded = enforce_envelope_and_story_audit and (
                estimated_stories > allowed_max_stories
                or measured_height
                > (effective_height_ceiling + HEIGHT_ENVELOPE_TOLERANCE)
                or not cv_rooftop_envelope_pass
            )

            verified_passing_zones = (
                []
                if (not has_valid_foundation or requires_global_reconstruction)
                else [z_k for z_k, z_ok in merged_zone_map.items() if z_ok]
            )

            dual_qa_detail = qa_eval.get("raw_semantic_data", {}).get(
                "dual_track_qa", {}
            )
            s_id_audit = dual_qa_detail.get("scene_identity_audit", {})
            t1_audit = dual_qa_detail.get("track1_audit", {})
            t2_audit = dual_qa_detail.get("track2_audit", {})

            under_restyled = cv_compliance.get("under_restyled_zones", [])
            genuinely_rewritten = (
                rewrite_mse >= MIN_EFFECTIVE_REWRITE_MSE
                and len(under_restyled) == ZERO_COUNT
            )

            road_scale_passed = (
                True
                if (
                    is_reclaimed_to_water_or_landscape
                    and bool(qa_eval.get("pass_scene_identity", False))
                )
                else bool(
                    s_id_audit.get("road_scale_and_width_preserved", False)
                )
            )
            v1_passed = (
                bool(t1_audit.get("perspective_and_corridor_aligned", False))
                and road_scale_passed
            )

            # 嚴格強制：天空開闊度 AND 三側屋頂高度包絡 AND 樓層上限 同時達標方判 V2=True；水岸填海模式同步強制屋頂包絡與樓層上限
            v2_passed = genuinely_rewritten and (
                (
                    cv_sky_openness_pass
                    and cv_rooftop_envelope_pass
                    and not last_stories_exceeded
                )
                if enforce_low_rise_truncation
                else (
                    (
                        cv_rooftop_envelope_pass
                        and not last_stories_exceeded
                        and bool(
                            t1_audit.get("envelope_and_sky_compliant", False)
                        )
                    )
                    if is_waterfront_demolition
                    else bool(t1_audit.get("envelope_and_sky_compliant", False))
                )
            )

            v3_passed: Optional[bool]
            if post_protected_mse >= ZERO_TOLERANCE_FLOAT:
                v3_passed = (
                    post_protected_mse <= self.MAX_PROTECTED_LEAK_MSE
                    and genuinely_rewritten
                )
            else:
                v3_passed = None

            raw_v4_score = cv_compliance.get("corridor_structure_retention")
            v4_score: Optional[float] = (
                float(raw_v4_score) if raw_v4_score is not None else None
            )
            v4_exempted_area_pct = _safe_float(
                cv_compliance.get("v4_exempted_area_pct"), ZERO_TOLERANCE_FLOAT
            )
            v4_eval_area_pct = _safe_float(
                cv_compliance.get("v4_eval_area_pct"), ZERO_TOLERANCE_FLOAT
            )
            v4_exempted_zones = list(cv_compliance.get("v4_exempted_zones", []))
            v4_exemption_reason = str(
                cv_compliance.get("v4_exemption_reason", "NONE")
            )
            v4_area_insufficient_exempted = bool(
                cv_compliance.get("v4_area_insufficient_exempted", False)
            )
            v4_components = dict(cv_compliance.get("v4_components", {}))

            if v4_area_insufficient_exempted:
                v4_passed = genuinely_rewritten
            elif v4_score is None:
                v4_passed = False
            else:
                v4_passed = (
                    MIN_CORRIDOR_RETENTION_FLOOR
                    <= v4_score
                    <= MAX_IDENTITY_COPY_RETENTION_CEILING
                    and genuinely_rewritten
                )

            v5_visual_entities_ok = (
                bool(t2_audit.get("architectural_typology_verified", False))
                and bool(t2_audit.get("signage_and_vehicles_valid", False))
                and bool(qa_eval.get("vehicles_realistic", False))
                and bool(qa_eval.get("pedestrians_authentic", False))
            )
            v5_passed = v5_visual_entities_ok and (
                historical_reference_applied
                if reference_image_bytes is not None
                else True
            )

            strict_v5_required = (
                VISUAL_REFERENCE_MODE == MODE_STRICT_REQUIRED
                and reference_image_bytes is not None
            )
            metric_failures: List[str] = []
            if not v1_passed:
                metric_failures.append("V1_LANDMARKS_CORRIDOR")
            if not v2_passed:
                metric_failures.append("V2_OPERATORS_EFFECTIVE")
            if v3_passed is False:
                metric_failures.append("V3_LOCK_ZONE_PROTECTION")
            if not v4_passed:
                if v4_score is None:
                    metric_failures.append(
                        f"V4_CORRIDOR_RETENTION(面積不足豁免但未達真實重繪, reason={v4_exemption_reason})"
                    )
                else:
                    metric_failures.append(
                        f"V4_CORRIDOR_RETENTION({v4_score:.2f}不在{MIN_CORRIDOR_RETENTION_FLOOR}~{MAX_IDENTITY_COPY_RETENTION_CEILING})"
                    )
            if not v5_visual_entities_ok:
                metric_failures.append("V5_VISUAL_ENTITIES")
            if strict_v5_required and not v5_passed:
                metric_failures.append("V5_HISTORICAL_REFERENCE_NOT_APPLIED")

            metrics_gate_passed = len(metric_failures) == ZERO_COUNT

            if bool(qa_eval.get("pass", False)) and not metrics_gate_passed:
                logger.warning(
                    f"🛡️ [Phase 1 真實結果指標攔截] VLM 雖判通過，但核心指標未達標 {metric_failures}，強制拒絕放行 200 OK！"
                )
                qa_eval["pass"] = False
                qa_eval["error_level"] = "CONTENT_REJECT"
                qa_eval["reason"] = (
                    f"{qa_eval.get('reason', '')} | [Phase1指標攔截] 未達標項: {', '.join(metric_failures)}"
                )

            pass_verdict = (
                bool(qa_eval.get("pass", False))
                and (qa_eval.get("error_level") == "NONE")
                and (len(unverified_zones) == ZERO_COUNT)
                and metrics_gate_passed
            )

            phase1_metrics = {
                "v1_landmarks_anchored": v1_passed,
                "v2_operators_effective": v2_passed,
                "v2_cv_sky_openness_pass": cv_sky_openness_pass,
                "v2_cv_rooftop_envelope_pass": cv_rooftop_envelope_pass,
                "v2_cv_envelope_breached_zones": cv_envelope_breached_zones,
                "v3_targeted_zone_control": v3_passed,
                "v3_status": (
                    "N/A_NO_LOCK_ZONE"
                    if v3_passed is None
                    else ("PASS" if v3_passed else "FAIL")
                ),
                "v4_corridor_structure_retention": v4_score,
                "v4_corridor_retained_not_copied": v4_passed,
                "v4_exempted_area_pct": v4_exempted_area_pct,
                "v4_eval_area_pct": v4_eval_area_pct,
                "v4_exempted_zones": v4_exempted_zones,
                "v4_exemption_reason": v4_exemption_reason,
                "v4_area_insufficient_exempted": v4_area_insufficient_exempted,
                "v4_components": v4_components,
                "v5_visual_entities_verified": v5_visual_entities_ok,
                "v5_historical_reference_applied": historical_reference_applied,
                "v5_evidence_and_entities_verified": v5_passed,
                "v5_evidence_linked_id": evidence_ref_id,
                "metrics_gate_passed": metrics_gate_passed,
                "metric_failures": metric_failures,
            }
            qa_eval["phase1_verification_metrics"] = phase1_metrics

            v3_log_str = (
                "N/A(無鎖定區)"
                if v3_passed is None
                else f"{v3_passed} (黑鎖定={protected_ratio * PERCENTAGE_SCALE:.1f}%, 保護MSE={post_protected_mse:.2f})"
            )
            v4_log_score_str = (
                f"{v4_score:.2f}"
                if v4_score is not None
                else "N/A(面積不足豁免)"
            )
            logger.info(
                f"📋 [Phase 1 五大真實結果指標] V1走廊地標配準={v1_passed} | "
                f"V2四算子真實重繪={v2_passed} (MSE={rewrite_mse:.1f}, 天空開闊={cv_sky_openness_pass}, 屋頂包絡={cv_rooftop_envelope_pass}) | "
                f"V3分區受控={v3_log_str} | "
                f"V4結構保留且非照抄={v4_passed} ({v4_log_score_str}, 區間={MIN_CORRIDOR_RETENTION_FLOOR}~{MAX_IDENTITY_COPY_RETENTION_CEILING}, "
                f"有效面積={v4_eval_area_pct}%, 豁免={v4_exemption_reason}) | "
                f"V5史實視覺驗證={v5_passed} (Entities={v5_visual_entities_ok}, RefApplied={historical_reference_applied}, {ipadapter_status})"
            )

            is_best = snapshot_manager.evaluate_and_update_candidate(
                pass_num=pass_num,
                candidate_bytes=composited_bytes,
                qa_score=qa_score,
                passing_zone_count=passing_zone_count,
                story_error=story_error,
                clarity_score=clarity_score,
                measured_hsv_saturation=measured_hsv_sat,
                repaired_zone_label=target_zone_label,
                qa_passed=pass_verdict,
                has_valid_foundation=has_valid_foundation,
                merged_zone_map=merged_zone_map,
                phase1_metrics=phase1_metrics,
                execution_audit=execution_audit,
            )
            logger.info(
                f"🏆 [字典序防退化守門員] Pass {pass_num} QA得分={qa_score:.2f} "
                f"(合格分區={passing_zone_count}/{total_zone_count}, 樓層誤差={story_error}, 清晰度={clarity_score:.1f}) -> "
                f"{'✅ 更新為最佳候選圖' if is_best else f'⏪ 拒絕退化，保留 Pass {snapshot_manager.best_pass_num} (QA={snapshot_manager.best_qa_score:.2f}, 誤差={snapshot_manager.best_story_error})'}"
            )

            self.job_manager.save_metadata(
                job_id,
                pass_num,
                "qa_result.json",
                _sanitize_report_payload(qa_eval),
            )
            last_depth_surgery_audit = pass_depth_surgery_audit
            last_mask_stats = pass_mask_stats
            last_execution_audit = pass_execution_audit
            last_cv_compliance = cv_compliance
            last_phase1_metrics = phase1_metrics
            last_qa_eval = qa_eval

            if pass_verdict:
                final_qa_passed = True
                if is_isolation_mode:
                    logger.info(
                        f"[{job_id}] ✅ [階段 A 基礎管線隔離驗收通過] "
                        f"V1–V4 與建築/車輛/行人寫實度均達標 (V5 歷史參考注入將於階段 B 驗證 | Plan ID: {plan_id})"
                    )
                else:
                    logger.info(
                        f"[{job_id}] ✅ [Stage 4 全指標取證完全通過] "
                        f"Phase 1 五大驗證指標 (含 V5 歷史參考實證生效) 均合規！(Plan ID: {plan_id})"
                    )
                break

            if pass_num < self.MAX_CORRECTION_PASSES:
                failed_topological_zones = list(
                    dict.fromkeys(
                        unverified_zones
                        + qa_eval.get("failed_topological_zones", [])
                    )
                )
                primary_defect_zone = (
                    str(qa_eval.get("primary_defect_zone") or "NONE").strip()
                    or "NONE"
                )
                failed_region_ids = qa_eval.get("failed_region_ids", [])
                remediation_directives = list(
                    dual_qa_detail.get("remediation_directives", [])
                )

        # ======================================================================
        # P0 嚴格終局狀態管理 (紅線三：未通過 QA 嚴禁回傳 HTTP 200)
        # ======================================================================
        best_canvas_bytes = snapshot_manager.get_best_candidate_canvas()
        final_cropped_bytes = crop_to_original(best_canvas_bytes, metadata)

        if not final_qa_passed:
            rejected_path = self.job_manager.save_image(
                job_id,
                self.MAX_CORRECTION_PASSES,
                "rejected_best_candidate.png",
                final_cropped_bytes,
            )
            rejected_filename = (
                os.path.basename(str(rejected_path))
                if rejected_path
                else "rejected_best_candidate.png"
            )
            all_passes_microgate_rejected = (
                snapshot_manager.best_candidate_bytes is None
                and len(microgate_rejected_passes) > ZERO_COUNT
            )
            report_execution_audit = (
                last_microgate_rejected_snapshot.get("execution_audit", {})
                if all_passes_microgate_rejected
                else last_execution_audit
            )
            report_mask_stats = (
                last_microgate_rejected_snapshot.get("mask_stats", {})
                if all_passes_microgate_rejected
                else last_mask_stats
            )
            report_depth_surgery_audit = (
                last_microgate_rejected_snapshot.get("depth_surgery_audit", {})
                if all_passes_microgate_rejected
                else last_depth_surgery_audit
            )
            raw_failure_reason = (
                last_microgate_reason
                or "全輪次均遭 Micro-Gate 保護區洩漏或低重繪標準差攔截，無有效候選圖"
                if all_passes_microgate_rejected
                else last_qa_eval.get(
                    "reason", "未能通過三圖對照視覺取證與史實照片驗收"
                )
            )
            rejection_report = {
                "status": "QA_REJECTED_NEEDS_HUMAN_REVIEW",
                "pipeline_version": PIPELINE_VERSION_TAG,
                "job_id": job_id,
                "plan_id": plan_id,
                "evidence_ref_id": evidence_ref_id,
                "microgate_rejected": all_passes_microgate_rejected,
                "microgate_rejected_passes": microgate_rejected_passes,
                "best_candidate_pass": (
                    None
                    if all_passes_microgate_rejected
                    else snapshot_manager.best_pass_num
                ),
                "best_qa_score": (
                    None
                    if all_passes_microgate_rejected
                    else snapshot_manager.best_qa_score
                ),
                "best_story_error": (
                    None
                    if all_passes_microgate_rejected
                    else snapshot_manager.best_story_error
                ),
                "best_composite_score": (
                    None
                    if all_passes_microgate_rejected
                    else snapshot_manager.best_composite_score
                ),
                "rejected_candidate_filename": rejected_filename,
                "visual_reference_mode": report_execution_audit.get(
                    "visual_reference_mode", VISUAL_REFERENCE_MODE
                ),
                "strict_enforcement_active": report_execution_audit.get(
                    "strict_enforcement_active", STRICT_ENFORCEMENT_ACTIVE
                ),
                "historical_reference_applied": report_execution_audit.get(
                    "historical_reference_applied", False
                ),
                "post_color_ref_applied": report_execution_audit.get(
                    "post_color_ref_applied", False
                ),
                "ipadapter_status": report_execution_audit.get(
                    "ipadapter_status", "UNKNOWN"
                ),
                "depth_preprocessor_used": report_execution_audit.get(
                    "depth_preprocessor_used", depth_preprocessor_used
                ),
                "depth_ckpt_used": report_execution_audit.get(
                    "depth_ckpt_used", depth_ckpt_used
                ),
                "depth_control_requested": report_execution_audit.get(
                    "depth_control_requested", False
                ),
                "depth_control_applied": report_execution_audit.get(
                    "depth_control_applied", False
                ),
                "depth_control_status": report_execution_audit.get(
                    "depth_control_status", "UNKNOWN"
                ),
                "depth_surgery_audit": report_depth_surgery_audit,
                "seed_used": report_execution_audit.get(
                    "seed_used", FIXED_DEBUG_SEED
                ),
                "compiled_positive_prompt": report_execution_audit.get(
                    "compiled_positive_prompt", ""
                ),
                "compiled_prompt_word_count": report_execution_audit.get(
                    "compiled_prompt_word_count", ZERO_COUNT
                ),
                "compiled_prompt_token_estimate": report_execution_audit.get(
                    "compiled_prompt_token_estimate", ZERO_COUNT
                ),
                "within_clip_primary_chunk": report_execution_audit.get(
                    "within_clip_primary_chunk", True
                ),
                "slot_token_usage": report_execution_audit.get(
                    "slot_token_usage", {}
                ),
                "missing_entity_slots": report_execution_audit.get(
                    "missing_entity_slots", []
                ),
                "prompt_truncation_detected": report_execution_audit.get(
                    "prompt_truncation_detected", False
                ),
                "dropped_prompt_clauses": report_execution_audit.get(
                    "dropped_prompt_clauses", []
                ),
                "measured_hsv_saturation": last_qa_eval.get(
                    "measured_hsv_saturation"
                ),
                "mask_audit_stats": report_mask_stats,
                "cv_geometric_audit": last_cv_compliance,
                "phase1_verification_metrics": last_phase1_metrics,
                "is_photorealistic": last_qa_eval.get(
                    "is_photorealistic", False
                ),
                "is_full_color": last_qa_eval.get("is_full_color", False),
                "daylight_ok": last_qa_eval.get("daylight_ok", False),
                "requires_global_reconstruction": last_qa_eval.get(
                    "requires_global_reconstruction", False
                ),
                "vehicles_realistic": last_qa_eval.get(
                    "vehicles_realistic", False
                ),
                "pedestrians_authentic": last_qa_eval.get(
                    "pedestrians_authentic", False
                ),
                "pass_scene_identity": last_qa_eval.get(
                    "pass_scene_identity", False
                ),
                "zone_verification_map": snapshot_manager.best_zone_verification_map,
                "failed_topological_zones": last_qa_eval.get(
                    "failed_topological_zones", []
                ),
                "qa_failure_reason": raw_failure_reason,
                "pass_history": snapshot_manager.pass_history,
            }
            rejection_report = _sanitize_report_payload(rejection_report)
            self.job_manager.save_metadata(
                job_id,
                self.MAX_CORRECTION_PASSES,
                "final_rejection_report.json",
                rejection_report,
            )
            logger.error(
                f"[{job_id}] ❌ [P0 嚴格狀態攔截] 經歷 {self.MAX_CORRECTION_PASSES} 輪後 QA 仍判定 REJECT！"
                f"已儲存最佳候選圖 ({rejected_filename})，拒絕回傳 200 OK，改拋出 {HTTP_STATUS_UNPROCESSABLE_ENTITY} 驗收失敗報告。"
            )
            raise HTTPException(
                status_code=HTTP_STATUS_UNPROCESSABLE_ENTITY,
                detail=rejection_report,
            )

        logger.info(
            f"[{job_id}] 🏁 [200 OK 驗收合格] 回傳 Pass {snapshot_manager.best_pass_num} 通過驗收之最終歷史重構影像。"
        )
        return final_cropped_bytes
