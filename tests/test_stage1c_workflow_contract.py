"""
Stage 1C 閘門 2 離線合約回歸測試套件（不連真 ComfyUI、不生圖、零 skip）：
覆蓋：
  1. configs/global_rebuild_workflow_api.json 靜態契約核驗
     （Node 4/9/12/16/17/18/19/20/21/22 類型、接線插槽與 style transfer 預設值）
  2. _bypass_ipadapter_in_payload()：確認隔離模式下精準移除 16/17/18/22，
     剩餘節點恰為 17 個且 Node 4 / Node 12 接線完整無斷鏈
  3. _prepare_ipadapter_conditioning_plan()（Mock /object_info）：
     正常案例 + 錯名 clip_vision_g.safetensors + Node 18 接線錯誤 + weight_type 含 composition
  4. COMFYUI_INPAINT_CHECKPOINT 切換與 9-channel 防誤載測試：
     預設向後相容、切換 realisticVisionV51、阻斷 4-ch、safetensors header 實測、
     阻斷不存在檔名、及回傳／日誌零本機絕對路徑外洩驗證
"""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

from fastapi import HTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import services.inference_service as inf_svc

WORKFLOW_JSON_PATH = (
    PROJECT_ROOT / "configs" / "global_rebuild_workflow_api.json"
)

EXPECTED_TOTAL_WORKFLOW_NODES = 21
EXPECTED_ROUTE_B_ISOLATED_NODES = 17
REALISTIC_VISION_INPAINT_CKPT = (
    "realisticVisionV51_v61VAE-inpainting.safetensors"
)
FOUR_CHANNEL_CKPT_NAME = "dreamshaper_8.safetensors"
MISSING_INPAINT_CKPT_NAME = "nonexistent_model-inpainting.safetensors"
WRONG_CLIP_VISION_NAME = "clip_vision_g.safetensors"
DUMMY_PNG_BYTES = b"\x89PNG\r\n\x1a\n"
MOCK_PROMPT_ID = "mock-prompt-stage1c-001"
MOCK_SEED = 42
FAKE_4CH_SHAPE = [320, 4, 3, 3]
FAKE_9CH_SHAPE = [320, 9, 3, 3]


def _load_workflow_dict() -> Dict[str, Any]:
    with open(WORKFLOW_JSON_PATH, "r", encoding="utf-8") as fp:
        return json.load(fp)


def _build_mock_ipa_object_info(
    adapters: List[str] | None = None,
    clips: List[str] | None = None,
    weight_types: List[str] | None = None,
) -> Dict[str, Any]:
    return {
        "IPAdapterModelLoader": {
            "input": {
                "required": {
                    "ipadapter_file": [
                        adapters
                        if adapters is not None
                        else [inf_svc.DEFAULT_IPADAPTER_MODEL_FILE]
                    ]
                }
            }
        },
        "CLIPVisionLoader": {
            "input": {
                "required": {
                    "clip_name": [
                        clips
                        if clips is not None
                        else [inf_svc.DEFAULT_CLIP_VISION_MODEL_FILE]
                    ]
                }
            }
        },
        "IPAdapterAdvanced": {
            "input": {
                "required": {
                    "weight_type": [
                        weight_types
                        if weight_types is not None
                        else [
                            "linear",
                            "style transfer",
                            "composition",
                            "strong style transfer",
                        ]
                    ]
                }
            }
        },
    }


def _build_mock_base_object_info(
    ckpts: List[str] | None = None,
    controlnets: List[str] | None = None,
) -> Dict[str, Any]:
    return {
        "CheckpointLoaderSimple": {
            "input": {
                "required": {
                    "ckpt_name": [
                        ckpts
                        if ckpts is not None
                        else [
                            inf_svc.BASE_INPAINT_CHECKPOINT_NAME,
                            REALISTIC_VISION_INPAINT_CKPT,
                            FOUR_CHANNEL_CKPT_NAME,
                        ]
                    ]
                }
            }
        },
        "ControlNetLoader": {
            "input": {
                "required": {
                    "control_net_name": [
                        controlnets
                        if controlnets is not None
                        else [
                            inf_svc.MLSD_CONTROLNET_MODEL_NAME,
                            inf_svc.DEPTH_CONTROLNET_MODEL_NAME,
                        ]
                    ]
                }
            }
        },
        inf_svc.MLSD_PREPROCESSOR_NODE_NAME: {
            "input": {"required": {"resolution": ["INT", {"default": 768}]}}
        },
    }


def _write_fake_safetensors(path: Path, in_shape: List[int]) -> None:
    header_obj = {
        inf_svc.INPAINT_UNET_INPUT_WEIGHT_KEY: {
            "dtype": "F16",
            "shape": in_shape,
            "data_offsets": [0, 0],
        }
    }
    header_bytes = json.dumps(header_obj).encode("utf-8")
    len_prefix = len(header_bytes).to_bytes(
        inf_svc.SAFETENSORS_HEADER_LEN_BYTES, byteorder="little", signed=False
    )
    path.write_bytes(len_prefix + header_bytes)


class TestStage1CWorkflowContract(unittest.TestCase):
    def setUp(self) -> None:
        self.base_workflow = _load_workflow_dict()
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.dummy_base_img = self.tmp_path / "base_input.png"
        self.dummy_mask_img = self.tmp_path / "inpaint_noise_mask.png"
        self.dummy_ctrl_img = self.tmp_path / "structural_control_map.png"
        self.dummy_ref_img = self.tmp_path / "historical_ref.png"
        for img_path in (
            self.dummy_base_img,
            self.dummy_mask_img,
            self.dummy_ctrl_img,
            self.dummy_ref_img,
        ):
            img_path.write_bytes(DUMMY_PNG_BYTES)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    # ------------------------------------------------------------------
    # 1. configs/global_rebuild_workflow_api.json 靜態契約核驗
    # ------------------------------------------------------------------
    def test_workflow_json_static_contract_explicit_dual_loaders(self) -> None:
        wf = self.base_workflow
        self.assertEqual(len(wf), EXPECTED_TOTAL_WORKFLOW_NODES)

        # 全圖嚴禁殘留 IPAdapterUnifiedLoader 或黑名單 #1 禁止節點
        class_types = {
            nid: node.get("class_type") for nid, node in wf.items()
        }
        self.assertNotIn("IPAdapterUnifiedLoader", class_types.values())
        self.assertNotIn("VAEEncode", class_types.values())
        self.assertNotIn("SetLatentNoiseMask", class_types.values())

        # Node 4: 維持預設 dreamshaper_8Inpainting.safetensors
        node4 = wf[inf_svc.CHECKPOINT_NODE_ID]
        self.assertEqual(node4["class_type"], "CheckpointLoaderSimple")
        self.assertEqual(
            node4["inputs"]["ckpt_name"],
            inf_svc.BASE_INPAINT_CHECKPOINT_NAME,
        )

        # Node 9: M-LSD ControlNetApplyAdvanced
        node9 = wf[inf_svc.MLSD_CONTROLNET_APPLY_NODE_ID]
        self.assertEqual(node9["class_type"], "ControlNetApplyAdvanced")
        self.assertEqual(
            node9["inputs"]["strength"], inf_svc.DEFAULT_CONTROLNET_STRENGTH
        )
        self.assertEqual(
            node9["inputs"]["end_percent"],
            inf_svc.DEFAULT_CONTROLNET_END_PERCENT,
        )
        self.assertEqual(node9["inputs"]["positive"], ["5", 0])
        self.assertEqual(node9["inputs"]["negative"], ["6", 0])
        self.assertEqual(node9["inputs"]["control_net"], ["7", 0])
        self.assertEqual(node9["inputs"]["image"], ["8", 0])

        # Node 12: KSampler
        node12 = wf[inf_svc.KSAMPLER_NODE_ID]
        self.assertEqual(node12["class_type"], "KSampler")
        self.assertGreaterEqual(
            node12["inputs"]["denoise"], inf_svc.MIN_INPAINT_DENOISE
        )
        self.assertEqual(node12["inputs"]["model"], ["18", 0])
        self.assertEqual(node12["inputs"]["positive"], ["21", 0])
        self.assertEqual(node12["inputs"]["negative"], ["21", 1])
        self.assertEqual(node12["inputs"]["latent_image"], ["10", 0])

        # Node 16 / 17 / 22 / 18: 顯式雙 Loader 與接線契約
        node16 = wf[inf_svc.IPADAPTER_REF_IMAGE_NODE_ID]
        self.assertEqual(node16["class_type"], "LoadImage")
        self.assertIn("Historical Reference Image", node16["_meta"]["title"])

        node17 = wf[inf_svc.IPADAPTER_LOADER_NODE_ID]
        self.assertEqual(node17["class_type"], "IPAdapterModelLoader")
        self.assertEqual(
            node17["inputs"],
            {"ipadapter_file": inf_svc.DEFAULT_IPADAPTER_MODEL_FILE},
        )

        node22 = wf[inf_svc.CLIP_VISION_LOADER_NODE_ID]
        self.assertEqual(node22["class_type"], "CLIPVisionLoader")
        self.assertEqual(
            node22["inputs"],
            {"clip_name": inf_svc.DEFAULT_CLIP_VISION_MODEL_FILE},
        )

        node18 = wf[inf_svc.IPADAPTER_APPLY_NODE_ID]
        self.assertEqual(node18["class_type"], "IPAdapterAdvanced")
        self.assertEqual(node18["inputs"]["model"], ["4", 0])
        self.assertEqual(node18["inputs"]["ipadapter"], ["17", 0])
        self.assertEqual(node18["inputs"]["clip_vision"], ["22", 0])
        self.assertEqual(node18["inputs"]["image"], ["16", 0])
        self.assertEqual(node18["inputs"]["weight_type"], "style transfer")
        self.assertEqual(node18["inputs"]["combine_embeds"], "concat")
        self.assertEqual(node18["inputs"]["embeds_scaling"], "V only")

        # Node 19 / 20 / 21: Depth ControlNet 零變動
        self.assertEqual(
            wf[inf_svc.DEPTH_IMAGE_NODE_ID]["class_type"], "LoadImage"
        )
        self.assertEqual(
            wf[inf_svc.DEPTH_LOADER_NODE_ID]["class_type"], "ControlNetLoader"
        )
        self.assertEqual(
            wf[inf_svc.DEPTH_LOADER_NODE_ID]["inputs"]["control_net_name"],
            inf_svc.DEPTH_CONTROLNET_MODEL_NAME,
        )
        node21 = wf[inf_svc.DEPTH_APPLY_NODE_ID]
        self.assertEqual(node21["class_type"], "ControlNetApplyAdvanced")
        self.assertEqual(node21["inputs"]["positive"], ["9", 0])
        self.assertEqual(node21["inputs"]["negative"], ["9", 1])
        self.assertEqual(node21["inputs"]["control_net"], ["20", 0])
        self.assertEqual(node21["inputs"]["image"], ["19", 0])

        # 服務常數與 JSON 一致
        self.assertEqual(inf_svc.CLIP_VISION_LOADER_NODE_ID, "22")
        self.assertEqual(
            inf_svc.REQUIRED_IPADAPTER_EXEC_NODE_IDS, ("16", "17", "18", "22")
        )
        self.assertNotIn(
            "IPAdapterUnifiedLoader",
            inf_svc.IPADAPTER_REQUIRED_OBJECT_INFO_NODES,
        )

    # ------------------------------------------------------------------
    # 2. _bypass_ipadapter_in_payload()：隔離模式移除 16/17/18/22，剩餘 17 節點無斷鏈
    # ------------------------------------------------------------------
    def test_bypass_ipadapter_removes_16_17_18_22_and_preserves_17_nodes(
        self,
    ) -> None:
        payload = copy.deepcopy(self.base_workflow)
        inf_svc._bypass_ipadapter_in_payload(payload)

        for removed_id in ("16", "17", "18", "22"):
            self.assertNotIn(removed_id, payload)

        self.assertEqual(len(payload), EXPECTED_ROUTE_B_ISOLATED_NODES)
        self.assertIn(inf_svc.CHECKPOINT_NODE_ID, payload)
        self.assertIn(inf_svc.KSAMPLER_NODE_ID, payload)

        ksampler_inputs = payload[inf_svc.KSAMPLER_NODE_ID]["inputs"]
        self.assertEqual(ksampler_inputs["model"], ["4", 0])
        self.assertEqual(ksampler_inputs["positive"], ["21", 0])
        self.assertEqual(ksampler_inputs["negative"], ["21", 1])
        self.assertEqual(ksampler_inputs["latent_image"], ["10", 0])

        # 驗證剩餘 17 個節點的所有上游連結均無斷鏈
        remaining_ids = set(payload.keys())
        for nid, node_info in payload.items():
            for input_key, val in node_info["inputs"].items():
                if isinstance(val, list) and len(val) == 2:
                    self.assertIn(
                        str(val[0]),
                        remaining_ids,
                        f"Node {nid}.{input_key} 指向不存在之節點 {val[0]}",
                    )

    # ------------------------------------------------------------------
    # 3. _prepare_ipadapter_conditioning_plan() 正常與阻斷案例
    # ------------------------------------------------------------------
    def test_prepare_ipadapter_plan_valid_explicit_dual_loaders(self) -> None:
        payload = copy.deepcopy(self.base_workflow)
        mock_info = _build_mock_ipa_object_info(
            adapters=[f"sd15/{inf_svc.DEFAULT_IPADAPTER_MODEL_FILE}"],
            clips=[f"sd15/{inf_svc.DEFAULT_CLIP_VISION_MODEL_FILE}"],
        )

        with patch.object(
            inf_svc,
            "_get_comfyui_object_info",
            return_value=(mock_info, True),
        ):
            configured, status, missing, ref_path = (
                inf_svc._prepare_ipadapter_conditioning_plan(
                    prompt_data=payload,
                    enable_ipadapter=True,
                    strict_required=True,
                    requires_direct_archival_ref=True,
                    reference_image_path=str(self.dummy_ref_img),
                    ipadapter_weight=inf_svc.DEFAULT_IPADAPTER_WEIGHT,
                    ipadapter_end_at=inf_svc.DEFAULT_IPADAPTER_END_AT,
                )
            )

        self.assertTrue(configured)
        self.assertEqual(status, inf_svc.IPADAPTER_STATUS_CONFIGURED_PENDING)
        self.assertEqual(missing, [])
        self.assertEqual(ref_path, str(self.dummy_ref_img))
        self.assertEqual(
            payload["17"]["inputs"]["ipadapter_file"],
            f"sd15/{inf_svc.DEFAULT_IPADAPTER_MODEL_FILE}",
        )
        self.assertEqual(
            payload["22"]["inputs"]["clip_name"],
            f"sd15/{inf_svc.DEFAULT_CLIP_VISION_MODEL_FILE}",
        )
        self.assertEqual(payload["18"]["inputs"]["weight_type"], "style transfer")
        self.assertEqual(payload["12"]["inputs"]["model"], ["18", 0])

    def test_prepare_ipadapter_plan_blocks_wrong_clip_vision_name(self) -> None:
        # 情境 A: JSON Node 22 直接設為錯名 clip_vision_g.safetensors
        payload_bad_json = copy.deepcopy(self.base_workflow)
        payload_bad_json["22"]["inputs"]["clip_name"] = WRONG_CLIP_VISION_NAME
        mock_info_with_g = _build_mock_ipa_object_info(
            clips=[WRONG_CLIP_VISION_NAME]
        )

        with patch.object(
            inf_svc,
            "_get_comfyui_object_info",
            return_value=(mock_info_with_g, True),
        ):
            with self.assertRaises(HTTPException) as ctx_a:
                inf_svc._prepare_ipadapter_conditioning_plan(
                    prompt_data=payload_bad_json,
                    enable_ipadapter=True,
                    strict_required=True,
                    requires_direct_archival_ref=True,
                    reference_image_path=str(self.dummy_ref_img),
                    ipadapter_weight=inf_svc.DEFAULT_IPADAPTER_WEIGHT,
                    ipadapter_end_at=inf_svc.DEFAULT_IPADAPTER_END_AT,
                )
        self.assertEqual(ctx_a.exception.status_code, 503)
        self.assertEqual(
            ctx_a.exception.detail["error"], "CLIP_VISION_MODEL_NOT_FOUND"
        )

        # 情境 B: JSON Node 22 正確，但 ComfyUI /object_info 僅安裝錯名 clip_vision_g.safetensors
        payload_good_json = copy.deepcopy(self.base_workflow)
        with patch.object(
            inf_svc,
            "_get_comfyui_object_info",
            return_value=(mock_info_with_g, True),
        ):
            with self.assertRaises(HTTPException) as ctx_b:
                inf_svc._prepare_ipadapter_conditioning_plan(
                    prompt_data=payload_good_json,
                    enable_ipadapter=True,
                    strict_required=True,
                    requires_direct_archival_ref=True,
                    reference_image_path=str(self.dummy_ref_img),
                    ipadapter_weight=inf_svc.DEFAULT_IPADAPTER_WEIGHT,
                    ipadapter_end_at=inf_svc.DEFAULT_IPADAPTER_END_AT,
                )
        self.assertEqual(ctx_b.exception.status_code, 503)
        self.assertEqual(
            ctx_b.exception.detail["error"], "CLIP_VISION_MODEL_NOT_FOUND"
        )

    def test_prepare_ipadapter_plan_blocks_invalid_node18_wiring(self) -> None:
        mock_info = _build_mock_ipa_object_info()
        wiring_mutations = [
            ("missing_clip_vision_link", lambda wf: wf["18"]["inputs"].pop("clip_vision")),
            ("ipadapter_still_slot_1", lambda wf: wf["18"]["inputs"].__setitem__("ipadapter", ["17", 1])),
            ("model_still_node_17", lambda wf: wf["18"]["inputs"].__setitem__("model", ["17", 0])),
            ("missing_node_22", lambda wf: wf.pop("22")),
        ]

        for case_name, mutate_fn in wiring_mutations:
            with self.subTest(wiring_case=case_name):
                payload = copy.deepcopy(self.base_workflow)
                mutate_fn(payload)
                with patch.object(
                    inf_svc,
                    "_get_comfyui_object_info",
                    return_value=(mock_info, True),
                ):
                    with self.assertRaises(HTTPException) as ctx:
                        inf_svc._prepare_ipadapter_conditioning_plan(
                            prompt_data=payload,
                            enable_ipadapter=True,
                            strict_required=True,
                            requires_direct_archival_ref=True,
                            reference_image_path=str(self.dummy_ref_img),
                            ipadapter_weight=inf_svc.DEFAULT_IPADAPTER_WEIGHT,
                            ipadapter_end_at=inf_svc.DEFAULT_IPADAPTER_END_AT,
                        )
                self.assertEqual(ctx.exception.status_code, 503)
                self.assertEqual(
                    ctx.exception.detail["error"],
                    "IPADAPTER_WORKFLOW_NODES_INVALID",
                )

    def test_prepare_ipadapter_plan_blocks_composition_weight_type(
        self,
    ) -> None:
        mock_info = _build_mock_ipa_object_info(
            weight_types=[
                "style transfer",
                "composition",
                "style and composition",
            ]
        )
        for bad_weight_type in ("composition", "style and composition", "linear"):
            with self.subTest(weight_type=bad_weight_type):
                payload = copy.deepcopy(self.base_workflow)
                payload["18"]["inputs"]["weight_type"] = bad_weight_type
                with patch.object(
                    inf_svc,
                    "_get_comfyui_object_info",
                    return_value=(mock_info, True),
                ):
                    with self.assertRaises(HTTPException) as ctx:
                        inf_svc._prepare_ipadapter_conditioning_plan(
                            prompt_data=payload,
                            enable_ipadapter=True,
                            strict_required=True,
                            requires_direct_archival_ref=True,
                            reference_image_path=str(self.dummy_ref_img),
                            ipadapter_weight=inf_svc.DEFAULT_IPADAPTER_WEIGHT,
                            ipadapter_end_at=inf_svc.DEFAULT_IPADAPTER_END_AT,
                        )
                self.assertEqual(ctx.exception.status_code, 503)
                self.assertEqual(
                    ctx.exception.detail["error"],
                    "IPADAPTER_SAFE_WEIGHT_TYPE_UNAVAILABLE",
                )

    # ------------------------------------------------------------------
    # 4. COMFYUI_INPAINT_CHECKPOINT 切換與 9-channel 防誤載測試
    # ------------------------------------------------------------------
    def _run_global_rebuild_mocked(
        self,
        env_overrides: Dict[str, str],
        installed_ckpts: List[str] | None = None,
    ) -> tuple[Dict[str, Any], Dict[str, Any], List[str]]:
        captured_payload: Dict[str, Any] = {}
        captured_logs: List[str] = []

        def fake_execute(
            client_id: str,
            prompt_data: dict,
            target_node_id: str | None = None,
            timeout_sec: int = 600,
            caller_label: str = "",
        ):
            captured_payload.update(copy.deepcopy(prompt_data))
            return (
                DUMMY_PNG_BYTES,
                ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "13", "14", "15"],
                inf_svc.COMFYUI_EXEC_STATUS_SUCCESS,
                MOCK_PROMPT_ID,
                inf_svc.NODE_VERIFY_SOURCE_WS_LIVE,
            )

        base_info = _build_mock_base_object_info(ckpts=installed_ckpts)

        def record_info(msg: str, *args: Any, **kwargs: Any) -> None:
            captured_logs.append(str(msg))

        with (
            patch.dict(os.environ, env_overrides, clear=False),
            patch.object(inf_svc, "ENABLE_REAL_DEPTH_PREPROCESSOR", False),
            patch.object(inf_svc, "_assert_comfyui_queue_healthy"),
            patch.object(
                inf_svc,
                "_get_comfyui_object_info",
                return_value=(base_info, True),
            ),
            patch.object(
                inf_svc,
                "_find_local_checkpoint_file",
                return_value=None,
            ),
            patch.object(
                inf_svc,
                "upload_image_to_comfyui",
                side_effect=lambda p, upload_prefix=None, slot_tag=None: (
                    f"{upload_prefix}_{slot_tag}_{os.path.basename(p)}"
                ),
            ),
            patch.object(inf_svc, "_cleanup_uploaded_comfyui_inputs"),
            patch.object(
                inf_svc, "_execute_comfyui_workflow", side_effect=fake_execute
            ),
            patch.object(inf_svc.logger, "info", side_effect=record_info),
        ):
            result = inf_svc.run_comfyui_global_rebuild(
                year="1968",
                location="Causeway Bay, Hong Kong",
                base_image_path=str(self.dummy_base_img),
                mask_image_path=str(self.dummy_mask_img),
                controlnet_image_path=str(self.dummy_ctrl_img),
                pos_prompt="1968 Hong Kong street",
                neg_prompt="modern cars",
                enable_ipadapter_override=False,
                seed_override=MOCK_SEED,
            )
        return result, captured_payload, captured_logs

    def test_checkpoint_default_when_env_unset_or_blank(self) -> None:
        for env_val in ("", "   "):
            with self.subTest(env_val=repr(env_val)):
                result, submitted_payload, logs = self._run_global_rebuild_mocked(
                    env_overrides={
                        inf_svc.ENV_COMFYUI_INPAINT_CHECKPOINT_KEY: env_val
                    }
                )
                self.assertEqual(
                    submitted_payload["4"]["inputs"]["ckpt_name"],
                    inf_svc.BASE_INPAINT_CHECKPOINT_NAME,
                )
                self.assertEqual(
                    result["checkpoint_used"],
                    inf_svc.BASE_INPAINT_CHECKPOINT_NAME,
                )
                self.assertTrue(
                    any(
                        inf_svc.BASE_INPAINT_CHECKPOINT_NAME in line
                        for line in logs
                    )
                )

    def test_checkpoint_env_switch_to_realistic_vision_and_no_abs_path_leak(
        self,
    ) -> None:
        # 模擬 ComfyUI 回傳含子目錄之選項，驗證 metadata 與日誌皆僅含純檔名、無絕對路徑
        subdir_option = f"sd15/{REALISTIC_VISION_INPAINT_CKPT}"
        result, submitted_payload, logs = self._run_global_rebuild_mocked(
            env_overrides={
                inf_svc.ENV_COMFYUI_INPAINT_CHECKPOINT_KEY: (
                    f"  {REALISTIC_VISION_INPAINT_CKPT}  "
                )
            },
            installed_ckpts=[
                inf_svc.BASE_INPAINT_CHECKPOINT_NAME,
                subdir_option,
            ],
        )
        self.assertEqual(
            submitted_payload["4"]["inputs"]["ckpt_name"], subdir_option
        )
        self.assertEqual(
            result["checkpoint_used"], REALISTIC_VISION_INPAINT_CKPT
        )
        self.assertNotIn("/", result["checkpoint_used"])
        self.assertNotIn("\\", result["checkpoint_used"])
        self.assertTrue(
            any(REALISTIC_VISION_INPAINT_CKPT in line for line in logs)
        )
        for line in logs:
            self.assertNotIn("/Users/", line)
            self.assertNotIn(str(self.tmp_path), line)

    def test_checkpoint_blocks_4ch_model_and_missing_model(self) -> None:
        # (a) 4-channel 一般底模 dreamshaper_8.safetensors → Fail-Fast HTTP 422
        with self.assertRaises(HTTPException) as ctx_4ch:
            self._run_global_rebuild_mocked(
                env_overrides={
                    inf_svc.ENV_COMFYUI_INPAINT_CHECKPOINT_KEY: FOUR_CHANNEL_CKPT_NAME
                }
            )
        self.assertEqual(ctx_4ch.exception.status_code, 422)
        self.assertEqual(
            ctx_4ch.exception.detail["error"],
            "INVALID_INPAINT_CHECKPOINT_NOT_9CH",
        )
        self.assertEqual(
            ctx_4ch.exception.detail["checkpoint"], FOUR_CHANNEL_CKPT_NAME
        )
        self.assertNotIn("/Users/", str(ctx_4ch.exception.detail))

        # (b) 不存在於 ComfyUI /object_info 之檔名 → Fail-Fast HTTP 503
        with self.assertRaises(HTTPException) as ctx_missing:
            self._run_global_rebuild_mocked(
                env_overrides={
                    inf_svc.ENV_COMFYUI_INPAINT_CHECKPOINT_KEY: MISSING_INPAINT_CKPT_NAME
                }
            )
        self.assertEqual(ctx_missing.exception.status_code, 503)
        self.assertEqual(
            ctx_missing.exception.detail["error"],
            "BASE_CHECKPOINT_MODEL_NOT_FOUND",
        )
        self.assertEqual(
            ctx_missing.exception.detail["required_model"],
            MISSING_INPAINT_CKPT_NAME,
        )
        self.assertNotIn("/Users/", str(ctx_missing.exception.detail))

    def test_checkpoint_safetensors_header_9ch_guard_and_no_path_leak(
        self,
    ) -> None:
        fake_4ch_file = self.tmp_path / "spoofed_model-inpainting.safetensors"
        fake_9ch_file = self.tmp_path / REALISTIC_VISION_INPAINT_CKPT
        _write_fake_safetensors(fake_4ch_file, FAKE_4CH_SHAPE)
        _write_fake_safetensors(fake_9ch_file, FAKE_9CH_SHAPE)

        # 偽裝為 inpainting 名稱但 header 實測為 4-ch → 必須攔截且錯誤中不含本機路徑
        with patch.object(
            inf_svc,
            "_find_local_checkpoint_file",
            return_value=fake_4ch_file,
        ):
            with self.assertRaises(HTTPException) as ctx_spoof:
                inf_svc._validate_inpaint_checkpoint_9ch_guard(
                    fake_4ch_file.name
                )
        self.assertEqual(ctx_spoof.exception.status_code, 422)
        self.assertEqual(
            ctx_spoof.exception.detail["error"],
            "INVALID_INPAINT_CHECKPOINT_CHANNEL_MISMATCH",
        )
        self.assertEqual(ctx_spoof.exception.detail["detected_in_channels"], 4)
        self.assertEqual(ctx_spoof.exception.detail["expected_in_channels"], 9)
        self.assertNotIn(str(self.tmp_path), str(ctx_spoof.exception.detail))

        # header 實測為 9-ch → 正常放行並僅回傳純檔名
        with patch.object(
            inf_svc,
            "_find_local_checkpoint_file",
            return_value=fake_9ch_file,
        ):
            pure_name = inf_svc._validate_inpaint_checkpoint_9ch_guard(
                f"subdir/{REALISTIC_VISION_INPAINT_CKPT}"
            )
        self.assertEqual(pure_name, REALISTIC_VISION_INPAINT_CKPT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
