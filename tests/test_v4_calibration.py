"""
V4 跨地貌走廊結構保留度 (MS-ST-HOG-Luma) 與局部水岸／景觀遮罩豁免離線回歸測試套件。
覆蓋：
  1. 負對照 ①（原圖照抄、輕微調色、微噪）全部 > 0.86
  2. 負對照 ②（平移 15%/25%、嚴重透視扭曲、75%/100% 純色塊、跨場景錯配）全部 < 0.32
  3. 正對照（純路面反照率反相壓暗 50%，保留幾何）穩居 [0.32, 0.86]
  4. 水岸局部遮罩測試（W1 40% 水域+正常街道 PASS、W2 40% 水域+崩塌街道 FAIL、
     W3 90% 水域面積不足豁免 + 下游 agent_service None 防線、SKY_CANVAS 絕不誤豁免）
  5. 極端邊界測試（全黑圖、全白圖、99% 遮罩圖均零 NaN/Inf/崩潰）
"""

import json
import math
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.image_processor import (
    CORRIDOR_RETENTION_Y_MIN_RATIO,
    MAX_IDENTITY_COPY_RETENTION_CEILING,
    MIN_CORRIDOR_RETENTION_FLOOR,
    V4_EXEMPTION_REASON_AREA_INSUFFICIENT,
    V4_EXEMPTION_REASON_NONE,
    V4_EXEMPTION_REASON_PARTIAL,
    V4_MIN_VALID_AREA_RATIO,
    _compute_v4_ms_st_hog_luma,
    evaluate_geometric_compliance,
)

TSQ_ORIG_PATH = (
    PROJECT_ROOT / "logs/jobs/job_7a1155c3/pass0/processed_input.png"
)
TSQ_GEN_PATH = (
    PROJECT_ROOT / "logs/jobs/job_7a1155c3/pass1/synthesized_output.png"
)
CWB_ORIG_PATH = (
    PROJECT_ROOT / "logs/jobs/job_66629394/pass0/processed_input.png"
)
CWB_GEN_PATH = (
    PROJECT_ROOT / "logs/jobs/job_66629394/pass1/synthesized_output.png"
)


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def _load_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"無法讀取測試圖片: {path}")
    return img


def _build_base_plan(contracts: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
    return {
        "policy_matrix": {
            "backdrop_sky_policy": "KEEP_EXISTING_SKY",
            "vertical_mass_policy": "KEEP_CANYON_MASS",
        },
        "geography_profile": {
            "vanishing_point_x_ratio": 0.5,
            "max_architecture_height_ratio": 0.72,
        },
        "region_contracts": contracts or [],
    }


def _make_rect_contract(
    zone: str,
    op: str,
    substrate: str,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> Dict[str, Any]:
    return {
        "topological_zone": zone,
        "change_operator": op,
        "target_substrate": substrate,
        "polygon_xy_ratios": [
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
        ],
    }


class TestV4CalibrationAndWaterfrontExemption(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tsq_orig = _load_bgr(TSQ_ORIG_PATH)
        cls.tsq_gen = _load_bgr(TSQ_GEN_PATH)
        cls.cwb_orig = _load_bgr(CWB_ORIG_PATH)
        cls.cwb_gen = _load_bgr(CWB_GEN_PATH)

        cls.tsq_orig_bytes = _encode_png(cls.tsq_orig)
        cls.tsq_gen_bytes = _encode_png(cls.tsq_gen)
        cls.cwb_orig_bytes = _encode_png(cls.cwb_orig)
        cls.cwb_gen_bytes = _encode_png(cls.cwb_gen)
        cls.empty_plan = _build_base_plan()

    # ------------------------------------------------------------------
    # 1. 負對照 ①：原圖照抄／輕微調色／加微噪 → 必須穩定 > 0.86
    # ------------------------------------------------------------------
    def test_neg_control_1_identity_copy_and_mild_edits(self) -> None:
        rng = np.random.default_rng(42)

        # (a) 完全原圖照抄
        res_exact = evaluate_geometric_compliance(
            generated_bytes=self.tsq_orig_bytes,
            plan_data=self.empty_plan,
            original_bytes=self.tsq_orig_bytes,
        )
        score_exact = res_exact["corridor_structure_retention"]
        self.assertIsNotNone(score_exact)
        self.assertGreater(
            score_exact,
            MAX_IDENTITY_COPY_RETENTION_CEILING,
            f"原圖照抄應 > {MAX_IDENTITY_COPY_RETENTION_CEILING}, 實測={score_exact}",
        )

        # (b) 輕微調色 (亮度 +8, 對比 ×1.05, 暖色微偏)
        color_shifted = np.clip(
            self.tsq_orig.astype(np.float32) * np.array([0.98, 1.02, 1.05])
            + 8.0,
            0,
            255,
        ).astype(np.uint8)
        res_color = evaluate_geometric_compliance(
            generated_bytes=_encode_png(color_shifted),
            plan_data=self.empty_plan,
            original_bytes=self.tsq_orig_bytes,
        )
        score_color = res_color["corridor_structure_retention"]
        self.assertIsNotNone(score_color)
        self.assertGreater(
            score_color,
            MAX_IDENTITY_COPY_RETENTION_CEILING,
            f"輕微調色應 > {MAX_IDENTITY_COPY_RETENTION_CEILING}, 實測={score_color}",
        )

        # (c) 加微噪 (sigma = 5)
        noise = rng.normal(0.0, 5.0, size=self.tsq_orig.shape)
        mild_noisy = np.clip(
            self.tsq_orig.astype(np.float32) + noise, 0, 255
        ).astype(np.uint8)
        res_noise = evaluate_geometric_compliance(
            generated_bytes=_encode_png(mild_noisy),
            plan_data=self.empty_plan,
            original_bytes=self.tsq_orig_bytes,
        )
        score_noise = res_noise["corridor_structure_retention"]
        self.assertIsNotNone(score_noise)
        self.assertGreater(
            score_noise,
            MAX_IDENTITY_COPY_RETENTION_CEILING,
            f"輕微加噪應 > {MAX_IDENTITY_COPY_RETENTION_CEILING}, 實測={score_noise}",
        )

    # ------------------------------------------------------------------
    # 2. 負對照 ②：結構崩塌檢測 → 必須穩定 < 0.32
    # ------------------------------------------------------------------
    def test_neg_control_2_structural_collapse(self) -> None:
        h, w = self.tsq_orig.shape[:2]

        # (a) 水平平移 15% 與 25%
        for shift_pct in (0.15, 0.25):
            shift_px = int(round(w * shift_pct))
            shifted = np.roll(self.tsq_orig, shift_px, axis=1)
            res = evaluate_geometric_compliance(
                generated_bytes=_encode_png(shifted),
                plan_data=self.empty_plan,
                original_bytes=self.tsq_orig_bytes,
            )
            score = res["corridor_structure_retention"]
            self.assertIsNotNone(score)
            self.assertLess(
                score,
                MIN_CORRIDOR_RETENTION_FLOOR,
                f"水平平移 {int(shift_pct * 100)}% 應 < {MIN_CORRIDOR_RETENTION_FLOOR}, 實測={score}",
            )

        # (b) 嚴重透視扭曲
        src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst_pts = np.float32(
            [
                [w * 0.18, h * 0.12],
                [w * 0.85, h * 0.05],
                [w * 0.72, h * 0.92],
                [w * 0.05, h * 0.78],
            ]
        )
        mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(
            self.tsq_orig, mat, (w, h), borderMode=cv2.BORDER_REPLICATE
        )
        res_warp = evaluate_geometric_compliance(
            generated_bytes=_encode_png(warped),
            plan_data=self.empty_plan,
            original_bytes=self.tsq_orig_bytes,
        )
        self.assertLess(
            res_warp["corridor_structure_retention"],
            MIN_CORRIDOR_RETENTION_FLOOR,
            f"嚴重透視扭曲應 < {MIN_CORRIDOR_RETENTION_FLOOR}, 實測={res_warp['corridor_structure_retention']}",
        )

        # (c) 75% 與 100% 下半部純色塊覆蓋
        y_start = int(h * CORRIDOR_RETENTION_Y_MIN_RATIO)
        for cover_ratio in (0.75, 1.0):
            blocked = self.tsq_orig.copy()
            cover_w = int(round(w * cover_ratio))
            blocked[y_start:h, 0:cover_w] = (128, 128, 128)
            res_blk = evaluate_geometric_compliance(
                generated_bytes=_encode_png(blocked),
                plan_data=self.empty_plan,
                original_bytes=self.tsq_orig_bytes,
            )
            self.assertLess(
                res_blk["corridor_structure_retention"],
                MIN_CORRIDOR_RETENTION_FLOOR,
                f"純色塊覆蓋 {int(cover_ratio * 100)}% 應 < {MIN_CORRIDOR_RETENTION_FLOOR}, 實測={res_blk['corridor_structure_retention']}",
            )

        # (d) 跨場景錯配：銅鑼灣原圖 vs 時代廣場生成圖
        tsq_gen_resized = cv2.resize(
            self.tsq_gen,
            (self.cwb_orig.shape[1], self.cwb_orig.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        res_cross = evaluate_geometric_compliance(
            generated_bytes=_encode_png(tsq_gen_resized),
            plan_data=self.empty_plan,
            original_bytes=self.cwb_orig_bytes,
        )
        self.assertLess(
            res_cross["corridor_structure_retention"],
            MIN_CORRIDOR_RETENTION_FLOOR,
            f"跨場景錯配應 < {MIN_CORRIDOR_RETENTION_FLOOR}, 實測={res_cross['corridor_structure_retention']}",
        )

    # ------------------------------------------------------------------
    # 3. 正對照：純路面反照率反相壓暗 50% (水泥路 -> 柏油路) → 穩居 [0.32, 0.86]
    # ------------------------------------------------------------------
    def test_pos_control_road_albedo_inversion(self) -> None:
        h, w = self.tsq_orig.shape[:2]
        albedo_flipped = self.tsq_orig.copy().astype(np.float32)

        # 模擬前景梯形道路區域反照率翻轉 (壓暗 50% + 輕微粗糙質感)
        road_poly = np.array(
            [
                [int(w * 0.25), int(h * 0.62)],
                [int(w * 0.75), int(h * 0.62)],
                [w, h],
                [0, h],
            ],
            dtype=np.int32,
        )
        road_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(road_mask, [road_poly], 255)
        albedo_flipped[road_mask > 0] = (
            255.0 - albedo_flipped[road_mask > 0]
        ) * 0.50
        # 建築與街道幾何保留，同時輕微懷舊色調變化 (避免被視為原圖未重繪照抄)
        non_road = road_mask == 0
        albedo_flipped[non_road] = np.clip(
            albedo_flipped[non_road] * np.array([0.85, 0.96, 1.08]) + 6.0,
            0,
            255,
        )
        albedo_u8 = np.clip(albedo_flipped, 0, 255).astype(np.uint8)

        res = evaluate_geometric_compliance(
            generated_bytes=_encode_png(albedo_u8),
            plan_data=self.empty_plan,
            original_bytes=self.tsq_orig_bytes,
        )
        score = res["corridor_structure_retention"]
        self.assertIsNotNone(score)
        self.assertGreaterEqual(
            score,
            MIN_CORRIDOR_RETENTION_FLOOR,
            f"純路面反照率翻轉應 >= {MIN_CORRIDOR_RETENTION_FLOOR}, 實測={score}",
        )
        self.assertLessEqual(
            score,
            MAX_IDENTITY_COPY_RETENTION_CEILING,
            f"純路面反照率翻轉應 <= {MAX_IDENTITY_COPY_RETENTION_CEILING}, 實測={score}",
        )

    # ------------------------------------------------------------------
    # 4. 水岸局部遮罩測試：W1 / W2 / W3 / SKY_CANVAS 不誤豁免
    # ------------------------------------------------------------------
    def test_waterfront_partial_exemption_w1_w2_w3_and_sky_guard(self) -> None:
        h, w = self.cwb_orig.shape[:2]
        y_start = int(h * CORRIDOR_RETENTION_Y_MIN_RATIO)

        # 構造 40% 左側水域填海契約 (x in [0.0, 0.40], y in [0.52, 1.0])
        plan_w40 = _build_base_plan(
            contracts=[
                _make_rect_contract(
                    zone="WATER_AND_DOCKYARD",
                    op="GEOMORPHIC_CHANGE",
                    substrate="SUBSTRATE_WATER_AND_DOCKYARD",
                    x_min=0.0,
                    y_min=CORRIDOR_RETENTION_Y_MIN_RATIO,
                    x_max=0.40,
                    y_max=1.0,
                )
            ]
        )

        # W1: 40% 水域改為平滑海面 + 60% 保留真實重繪街道 (取自 CWB 實測生成圖) → 應 PASS
        w1_img = self.cwb_gen.copy()
        w1_img[y_start:h, 0 : int(w * 0.40)] = (165, 130, 85)
        res_w1 = evaluate_geometric_compliance(
            generated_bytes=_encode_png(w1_img),
            plan_data=plan_w40,
            original_bytes=self.cwb_orig_bytes,
        )
        self.assertEqual(
            res_w1["v4_exemption_reason"], V4_EXEMPTION_REASON_PARTIAL
        )
        self.assertFalse(res_w1["v4_area_insufficient_exempted"])
        self.assertEqual(res_w1["v4_exempted_zones"], ["WATER_AND_DOCKYARD"])
        self.assertAlmostEqual(res_w1["v4_exempted_area_pct"], 40.0, delta=1.5)
        self.assertAlmostEqual(res_w1["v4_eval_area_pct"], 60.0, delta=1.5)
        self.assertIsNotNone(res_w1["corridor_structure_retention"])
        self.assertGreaterEqual(
            res_w1["corridor_structure_retention"],
            MIN_CORRIDOR_RETENTION_FLOOR,
        )
        self.assertLessEqual(
            res_w1["corridor_structure_retention"],
            MAX_IDENTITY_COPY_RETENTION_CEILING,
        )

        # W2: 40% 水域 + 60% 街道嚴重崩塌 (平移 25% + 純色破壞) → 局部遮罩仍須嚴格攔截 FAIL (< 0.32)
        w2_img = np.roll(self.cwb_orig, int(w * 0.25), axis=1)
        w2_img[y_start:h, 0 : int(w * 0.40)] = (165, 130, 85)
        res_w2 = evaluate_geometric_compliance(
            generated_bytes=_encode_png(w2_img),
            plan_data=plan_w40,
            original_bytes=self.cwb_orig_bytes,
        )
        self.assertEqual(
            res_w2["v4_exemption_reason"], V4_EXEMPTION_REASON_PARTIAL
        )
        self.assertFalse(res_w2["v4_area_insufficient_exempted"])
        self.assertIsNotNone(res_w2["corridor_structure_retention"])
        self.assertLess(
            res_w2["corridor_structure_retention"],
            MIN_CORRIDOR_RETENTION_FLOOR,
            f"W2 保留街道崩塌應 < {MIN_CORRIDOR_RETENTION_FLOOR}, 實測={res_w2['corridor_structure_retention']}",
        )

        # W3: 90% 水域 → 剩餘面積 10% < 15% 觸發 AREA_INSUFFICIENT_WATERFRONT_EXEMPTION
        plan_w90 = _build_base_plan(
            contracts=[
                _make_rect_contract(
                    zone="WATER_AND_DOCKYARD",
                    op="GEOMORPHIC_CHANGE",
                    substrate="SUBSTRATE_WATER_AND_DOCKYARD",
                    x_min=0.0,
                    y_min=CORRIDOR_RETENTION_Y_MIN_RATIO,
                    x_max=0.90,
                    y_max=1.0,
                )
            ]
        )
        res_w3 = evaluate_geometric_compliance(
            generated_bytes=self.cwb_gen_bytes,
            plan_data=plan_w90,
            original_bytes=self.cwb_orig_bytes,
        )
        self.assertEqual(
            res_w3["v4_exemption_reason"],
            V4_EXEMPTION_REASON_AREA_INSUFFICIENT,
        )
        self.assertTrue(res_w3["v4_area_insufficient_exempted"])
        self.assertIsNone(res_w3["corridor_structure_retention"])
        self.assertLess(
            res_w3["v4_eval_area_pct"], V4_MIN_VALID_AREA_RATIO * 100.0
        )

        # 模擬 agent_service.py 下游 None 防線（含 genuinely_rewritten=True 與 False 兩分支）
        for genuinely_rewritten in (True, False):
            raw_v4 = res_w3.get("corridor_structure_retention")
            v4_score = float(raw_v4) if raw_v4 is not None else None
            v4_area_insuff = bool(
                res_w3.get("v4_area_insufficient_exempted", False)
            )
            v4_reason = str(res_w3.get("v4_exemption_reason", "NONE"))
            if v4_area_insuff:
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
            self.assertEqual(v4_passed, genuinely_rewritten)

            v4_log_str = (
                f"{v4_score:.2f}"
                if v4_score is not None
                else "N/A(面積不足豁免)"
            )
            self.assertEqual(v4_log_str, "N/A(面積不足豁免)")

            failures: List[str] = []
            if not v4_passed:
                if v4_score is None:
                    failures.append(
                        f"V4_CORRIDOR_RETENTION(面積不足豁免但未達真實重繪, reason={v4_reason})"
                    )
                else:
                    failures.append(f"V4_CORRIDOR_RETENTION({v4_score:.2f})")

            # 確保 JSON 序列化完全正常 (None -> null)
            payload = {
                "v4_corridor_structure_retention": v4_score,
                "v4_corridor_retained_not_copied": v4_passed,
                "v4_exempted_area_pct": res_w3["v4_exempted_area_pct"],
                "v4_eval_area_pct": res_w3["v4_eval_area_pct"],
                "v4_exempted_zones": res_w3["v4_exempted_zones"],
                "v4_exemption_reason": v4_reason,
                "v4_area_insufficient_exempted": v4_area_insuff,
                "v4_components": res_w3["v4_components"],
                "metric_failures": failures,
            }
            dumped = json.dumps(payload, ensure_ascii=False)
            self.assertIn('"v4_corridor_structure_retention": null', dumped)

        # W4: SKY_CANVAS 即使為 DEMOLISH 且故意填入錯誤 substrate，仍絕不可被納入 V4 豁免
        plan_sky_attack = _build_base_plan(
            contracts=[
                _make_rect_contract(
                    zone="SKY_CANVAS",
                    op="DEMOLISH",
                    substrate="SUBSTRATE_WATER_AND_DOCKYARD",
                    x_min=0.0,
                    y_min=0.0,
                    x_max=1.0,
                    y_max=1.0,
                )
            ]
        )
        res_sky = evaluate_geometric_compliance(
            generated_bytes=self.cwb_gen_bytes,
            plan_data=plan_sky_attack,
            original_bytes=self.cwb_orig_bytes,
        )
        self.assertEqual(res_sky["v4_exempted_zones"], [])
        self.assertEqual(res_sky["v4_exempted_area_pct"], 0.0)
        self.assertEqual(res_sky["v4_eval_area_pct"], 100.0)
        self.assertEqual(res_sky["v4_exemption_reason"], V4_EXEMPTION_REASON_NONE)
        self.assertFalse(res_sky["v4_area_insufficient_exempted"])

    # ------------------------------------------------------------------
    # 5. 極端邊界測試：全黑圖、全白圖、99% 遮罩圖 → 零 NaN / Inf / 異常崩潰
    # ------------------------------------------------------------------
    def test_extreme_edge_cases_no_nan_inf_or_crash(self) -> None:
        h, w = 256, 256
        all_black = np.zeros((h, w, 3), dtype=np.uint8)
        all_white = np.full((h, w, 3), 255, dtype=np.uint8)
        black_bytes = _encode_png(all_black)
        white_bytes = _encode_png(all_white)

        for label, gen_b, orig_b in (
            ("all_black_vs_all_black", black_bytes, black_bytes),
            ("all_white_vs_all_white", white_bytes, white_bytes),
            ("all_black_vs_all_white", black_bytes, white_bytes),
        ):
            res = evaluate_geometric_compliance(
                generated_bytes=gen_b,
                plan_data=self.empty_plan,
                original_bytes=orig_b,
            )
            score = res["corridor_structure_retention"]
            self.assertIsNotNone(score, f"{label} score 不應為 None")
            self.assertTrue(
                math.isfinite(score), f"{label} score 必須為有限數: {score}"
            )
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            for comp_k, comp_v in res["v4_components"].items():
                self.assertTrue(
                    math.isfinite(comp_v), f"{label} {comp_k} 非有限數: {comp_v}"
                )

        # 99% 遮罩透過 evaluate_geometric_compliance → 應觸發面積不足豁免且不崩潰
        plan_99 = _build_base_plan(
            contracts=[
                _make_rect_contract(
                    zone="WATER_AND_DOCKYARD",
                    op="GEOMORPHIC_CHANGE",
                    substrate="SUBSTRATE_WATER_AND_DOCKYARD",
                    x_min=0.0,
                    y_min=CORRIDOR_RETENTION_Y_MIN_RATIO,
                    x_max=0.99,
                    y_max=1.0,
                )
            ]
        )
        res_99 = evaluate_geometric_compliance(
            generated_bytes=self.tsq_gen_bytes,
            plan_data=plan_99,
            original_bytes=self.tsq_orig_bytes,
        )
        self.assertTrue(res_99["v4_area_insufficient_exempted"])
        self.assertIsNone(res_99["corridor_structure_retention"])
        self.assertEqual(
            res_99["v4_exemption_reason"], V4_EXEMPTION_REASON_AREA_INSUFFICIENT
        )

        # 直接呼叫底層 _compute_v4_ms_st_hog_luma 測試 99% 遮罩與 100% 遮罩亦零 NaN/Inf
        tsq_o_gray = cv2.cvtColor(self.tsq_orig, cv2.COLOR_BGR2GRAY)
        tsq_g_gray = cv2.cvtColor(self.tsq_gen, cv2.COLOR_BGR2GRAY)
        mask_1pct = np.zeros_like(tsq_o_gray, dtype=bool)
        mask_1pct[-20:, -20:] = True
        score_1pct, comps_1pct = _compute_v4_ms_st_hog_luma(
            tsq_o_gray, tsq_g_gray, mask_1pct
        )
        self.assertTrue(math.isfinite(score_1pct))
        self.assertTrue(all(math.isfinite(v) for v in comps_1pct.values()))

        mask_0pct = np.zeros_like(tsq_o_gray, dtype=bool)
        score_0pct, comps_0pct = _compute_v4_ms_st_hog_luma(
            tsq_o_gray, tsq_g_gray, mask_0pct
        )
        self.assertEqual(score_0pct, 0.0)
        self.assertTrue(all(v == 0.0 for v in comps_0pct.values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
