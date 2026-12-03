# 時光機 App — 開發進度藍圖與審查待辦清單

> **最後更新基準**：Baseline v2.0 總盤點 + 第三方專業程式審查報告 v0.4  
> **目前磁碟代碼版本**：`v10.5.7`（`services/inference_service.py` 已完成審查報告 v0.4 全部 P0 與 P1 修補並通過 VS Code Diff 與 `py_compile` 語法測試；P2-1 / P2-2 待後續排程）  
> **目前所處階段**：**Stage 1A — Phase 1 階段 A（純淨隔離基準測試）崩潰止血期**  
> **固定測試參數**：`ENABLE_IPADAPTER=false`、`STRICT_VISUAL_REFERENCE_REQUIRED=true`、`FIXED_DEBUG_SEED=42`、`MAX_CORRECTION_PASSES=1`  
> **標準對照場景**：
> 1. 場景 A1（100% 全白重繪 + 建築削頂 + 街景轉譯）：`現在銅鑼灣怡和街2.jpg` (`location="Causeway Bay, Hong Kong"`, `year="1960s"`)
> 2. 場景 A2（~9% 黑色天空鎖定 + ~91% 白色立面與街景轉譯）：`NY times square 2020.jpg` (`location="Times Square, New York"`, `year="1970s"`)

---

## 一、當前實況與最高優先級任務 (Current Focus)

### 現況摘要
* 系統先前在 Stage 1.5 自動呼叫 ComfyUI `DepthAnythingV2Preprocessor` 時觸發 Hugging Face 聯網下載逾時，鎖死 ComfyUI 執行緒並回傳 `HTTP 503`，導致 `v10.5.5` 已落盤的「五槽 Prompt 零截斷、拔除 `medianBlur(15)`、分離式三側屋頂高度包絡檢查」至今尚未能跑完一次完整生圖實測。
* 目前採取 **路線 A（解耦止血優先）**：透過 `ENABLE_REAL_DEPTH_PREPROCESSOR=False` 潔淨繞過凍結 JSON 之 Node 19/20/21，先用 100% 離線就緒模型（`dreamshaper_8Inpainting` + `M-LSD`）跑通 Stage 0–4 閉環。
* `services/inference_service.py` (`v10.5.7`) 針對第三方專業程式審查報告 `v0.4` 之 2 項 **P0**（安全脫敏與離線深度權重殘檔／大小預檢）及 5 項 **P1**（執行期錯誤退隊、併發佇列停滯與累計預算、同批多檔槽位隔離與 Inpaint 防洩漏實證、Depth 強度縫隙與比率防呆、`/history` 完成收緊與上游接線核驗）已全數修補落盤，並通過 VS Code Diff 與 `py_compile` 語法檢查（凍結之 `configs/global_rebuild_workflow_api.json` 零改動）；尚餘 2 項 **P2** 待後續排程。

### 此刻（Now）標準執行順序
1. **本機環境現場清理（手動執行）**：
   * 重啟 ComfyUI，確認 `GET /queue` 回傳空佇列，解除滯留的 `queue_running` 死鎖任務。
   * 清理 `ComfyUI/custom_nodes/comfyui_controlnet_aux/ckpts/` 與 Hugging Face cache 目錄下因中斷遺留的 `.incomplete` 殘檔。
2. **修復 `services/inference_service.py` 審查報告 v0.4 缺陷（見下方第二節）**：
   * ✅ 全部 **P0**（P0-1、P0-2）與 **P1**（P1-1 至 P1-5）已修補完成並通過 Diff／語法驗證；**P2**（P2-1、P2-2）列為後續優化項目。
3. **執行 Stage 1A 基準實測**：
   * 以路線 A 跑通銅鑼灣與時代廣場 Stage 0–4，驗證 `v10.5.5` 已寫入的五槽 Prompt 編譯器與 CV 屋頂高度審計。

---

## 二、第三方專業程式審查報告 v0.4 待修清單 (`services/inference_service.py`)

### [P0 — 致命阻斷 / 違反 Baseline v2.0 工程治理鐵律]
* [x] **[P0-1] 違反鐵律 #1（安全脫敏零容忍）：URL 編碼 Query 參數 (`%3F`/`%26`) 與轉義 JSON 字串可繞過脫敏**
  * **位置**：`SENSITIVE_LOG_PATTERNS`、`_SENSITIVE_KEY_NAMES`、`_sanitize_sensitive_log_text()`
  * **已落盤修補**：擴展 `_SENSITIVE_KEY_NAMES` 支援前後綴敏感鍵名；新增轉義引號 JSON 規則（`\"access_token\": \"...\"`）；Query 參數前置邊界加入 `(?<=%3[Ff])`、`(?<=%26)`、`(?<=%3[Bb])` 並安全截斷 `%26`/`%23`/`%20`/`\"`。
* [x] **[P0-2] 違反鐵律 #2（離線深度權重殘檔核查失準）：`.cache/huggingface/download/` 命名規則與檔案大小門檻不符**
  * **位置**：`_has_incomplete_weight_artifacts()`、`_verify_depth_weight_on_disk()`、`MIN_VALID_DEPTH_WEIGHT_BYTES`、`DEPTH_AUX_MIN_VALID_BYTES`
  * **已落盤修補**：改以 `rglob("*")` 掃描 `.cache/huggingface/download/` 捕捉 `{filename_hash}.{etag}.incomplete`（忽略 `.lock`）；`MIN_VALID_DEPTH_WEIGHT_BYTES` 調高至 `50MB` 並依官方模型分設 80MB–3500MB（MiDaS 400MB）最小體積下限。

### [P1 — 執行期漏洞 / 併發與狀態競態 / 契約缺口]
* [x] **[P1-1] 任務執行錯誤後欠缺佇列退出等待，導致深度提取備援切換 (MiDaS) 觸發自我誤殺 HTTP 503**
  * **位置**：`_execute_comfyui_workflow()`、`extract_real_scene_depth_map()`
  * **已落盤修補**：捕捉 `ComfyUINodeExecutionError` 並於 `finally` 呼叫 `_wait_for_prompt_queue_exit(prompt_id)` 及寫入 `_RECENTLY_COMPLETED_PROMPT_IDS` 寬限期，消除備援切換時的 `untracked_running` 誤殺。
* [x] **[P1-2] 併發排隊模式 (`ALLOW_COMFYUI_CONCURRENT_QUEUEING=True`) 存在停滯誤殺與逾時預算漏加雙重缺陷**
  * **位置**：`_assert_comfyui_queue_healthy()`、`_touch_prompt_activity()`、`_drain_websocket_node_events()`
  * **已落盤修補**：追蹤 `has_progress_events` 與 `ws_disconnected`，僅對 `RUNNING` 且已進入 WS 進度回報或已逾總限時之任務判停滯；逾時預算改為累加佇列中所有進行中任務的剩餘時間 `total_remaining_sec`。
* [x] **[P1-3] 同批次多檔上傳共用單一 `upload_prefix` 具同名覆寫風險，且 `run_comfyui_inpaint()` 存在上傳洩漏與漏檢執行實證**
  * **位置**：`upload_image_to_comfyui()`、`run_comfyui_global_rebuild()`、`run_comfyui_inpaint()`
  * **已落盤修補**：新增 `slot_tag` 槽位標籤（`base`/`mask`/`ctrl`/`depth`/`histref`）隔離檔名；`run_comfyui_inpaint()` 全數上傳納入 `try...finally` 回收保護，並驗證 `VAEEncodeForInpaint` 實際出現於 `executed_nodes`。
* [x] **[P1-4] Depth ControlNet 強度存在 `(0.0, 0.01)` 零約束縫隙，且讀取 JSON `start_percent` / `start_at` 缺少型別與有限性防呆**
  * **位置**：`run_comfyui_global_rebuild()`、`_prepare_depth_controlnet_plan()`、`_prepare_ipadapter_conditioning_plan()`
  * **已落盤修補**：`MIN_ACTIVE_DEPTH_STRENGTH` 升至 `0.01` 並於入口與規劃函式雙重攔截 `(0.0, 0.01)` 拋出 HTTP 422；Node 9／21 `start_percent` 與 Node 18 `start_at` 皆經 `_validate_finite_float_range()` 保護。
* [x] **[P1-5] `/history` 完成判定口徑過寬，且未檢核 Depth / IPAdapter 鏈路上游內部接線**
  * **位置**：`_execute_comfyui_workflow()`、`_prepare_depth_controlnet_plan()`、`_prepare_ipadapter_conditioning_plan()`
  * **已落盤修補**：收緊 `history_completed_ok`（要求 `completed=True` 且非異常 `status_str`）；新增 `_is_valid_node_link()` 驗證 Node 21（`positive`/`negative`/`control_net`/`image`）與 Node 17/18（`model`/`ipadapter`/`image`）內部接線完整性。

### [P2 — 參數規範與長期運維問題]
* [ ] **[P2-1] `/object_info` 串行查詢阻塞時間偏長，且輸入暫存清理僅限本機單一路徑推猜**
  * **位置**：`_get_comfyui_object_info()`、`_cleanup_uploaded_comfyui_inputs()`
  * **要求**：優化節點查詢逾時累積上限，並改善自訂或遠端 `COMFYUI_INPUT_DIR` 的暫存檔清理容錯。
* [ ] **[P2-2] 無史料圖之 Proxy / Optional 情境參數校驗過嚴，與階段 B 黑名單 #6 遺留邊界**
  * **位置**：`run_comfyui_global_rebuild()`、`_prepare_ipadapter_conditioning_plan()`
  * **要求**：當 `effective_enable_ipa=True` 但 `reference_image_path=None`（如 `SPATIAL_TEMPORAL_PROXY` 無歷史參考圖將自動繞過時）允許 `0.0` 權重不誤拋 `HTTP 422`；並備註待階段 B 解凍 JSON 時拆接顯式 `IPAdapterModelLoader` + `CLIPVisionLoader`。

---

## 三、分階段開發總藍圖 (Roadmap v2.0)

| 階段 | 階段名稱與核心目標 | 鎖定處理層級 | 明確過關驗收標準 (Exit Criteria) | 檔案異動與凍結邊界 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1A**<br>*(當前)* | **主鏈路止血與基礎閉環驗證**<br>解除 HTTP 503 Crash，驗證已寫入之五槽 Prompt 與 CV 屋頂審計 | 第 1 層（環境止血）<br>第 5 層（Prompt / CV 審計） | 1. ComfyUI 零死鎖、零隱性聯網下載；<br>2. 銅鑼灣與時代廣場均能完整跑完 Stage 0–4；<br>3. 五槽 Prompt `<= 75 tokens` 且 `missing_entity_slots == []`（雙層電車、招牌、行人零丟棄）。 | `global_rebuild_workflow_api.json` 凍結不動；僅修復 `inference_service.py` 審查問題並以路線 A 運行。 |
| **Stage 1B** | **幾何控制層定案**<br>解決銅鑼灣低層削頂不坍塌（`V4` 達標、無平牆/隧道） | 第 2 層（遮罩契約）<br>第 3 層（幾何控制） | 1. 若採深度控制：手動離線權重單點 10 秒內出圖通過；<br>2. 銅鑼灣最高樓層 `<= 6` 層、無假平牆與隧道、電車軌保留、`V4 ∈ [0.32, 0.86]`；<br>3. 時代廣場前景斑馬線出現過路人群。 | 僅操作深度開關與 `image_processor.py` 幾何控制邏輯；不混改風格層。 |
| **Stage 1C** | **光學寫實風格層攻堅**<br>徹底根治卡通/塑膠/扁平感，建立真實紀實照片質感 | 第 4 層（底模 / IPAdapter / 採樣） | 1. 手動放入 `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors`，開啟 `STRICT_VISUAL_REFERENCE_REQUIRED` 同 `Seed=42` 對照 IPAdapter 實證生效（`historical_reference_applied=True`）；<br>2. 評估導入寫實紀實專用 SD 1.5 Inpainting Checkpoint 替代偏插畫的 DreamShaper 8。 | 先行本地模型評估與確認，再切換 Checkpoint / IPAdapter 開關。 |
| **Stage 1D** | **多輪局部修補閉環驗證**<br>解除 `Passes=1` 限制，驗證局部修補防退化 | 第 2 層（局部鎖定）<br>第 5 層（多輪調度） | 1. 恢復 `MAX_CORRECTION_PASSES=3`；<br>2. Pass 2/3 `TRUE_TARGETED_REPAIR` 僅重繪失敗分區（面積 `<= 65%`），嚴守已合格區零退化。 | 檢核 `agent_service.py` 多輪調度與字典序守門員，凍結底層模型參數。 |
| **Stage 2** | **商業級四大全地貌全覆蓋壓力測試**<br>驗證系統不偏頗單一城市或單一地貌 | 全地貌通用性 | 1. 補測 1970s 曼克頓中央公園（綠地 + 摩天樓）與 1960s 太古船塢/灣仔會展（填海逆轉水域 + 遠山 `KEEP`）；<br>2. 驗證無直接史料圖地點的 `SPATIAL_TEMPORAL_PROXY` 代理模式與人工確認告警輸出。 | 僅補全跨地貌邊界案例，嚴禁單點硬編碼。 |
| **Stage 3** | **商業化服務架構與行動端整合**<br>由本機驗證原型升級為產品化 API | 系統併發與產品化 | 1. 將 ComfyUI 長時生圖改為非同步任務隊列（Job Polling / WebSocket 推播，避免阻塞 FastAPI Event Loop）；<br>2. 加入磁碟清理、任務逾時自動恢復、安全日誌脫敏過濾器與 App 前端 API 契約。 | 擴展 API 路由與任務狀態管理，核心生成管線維持穩定版號。 |

---

## 四、歷史開發版本與實測法證紀錄（供防輪迴查閱）

* **v10.5.1**：銅鑼灣 QA=35.71 (`0/5` 區)，`SKY_CANVAS [DEMOLISH]` 誤鎖 23.77% 高樓白牆致 22 層樓拆不掉；時代廣場 QA=80.0 (`4/5` 區)。
* **v10.5.2**：銅鑼灣清空鎖定變 100% 全白後 QA=28.57、`V4=0.29`，證實單靠弱 M-LSD (`0.46/0.54`) 無法維持 3D 走廊與削頂；Prompt 編譯器出現貪婪跳詞 Bug。
* **v10.5.3**：違規放寬詞數預算至 110 詞反將車輛與行人擠出 CLIP 75-token 主視窗（QA=42.86、`V4=0.25`）。
* **v10.5.4**：嚴重硬編碼違規——捏造假 3D 梯形方盒深度圖餵給 Depth ControlNet，把銅鑼灣騎樓變成紅黃光滑圍牆 + 盡頭隧道（`V4=0.18`）；重犯黑名單 #7 套用 `medianBlur(15)` 抹平電車雙軌。
* **v10.5.5 & v10.5.6**：未核實磁碟權重存在即在 API 鏈路觸發 Hugging Face 聯網自動下載（DepthAnythingV2 / MiDaS），鎖死 ComfyUI 執行緒並回傳 `HTTP 503` Crash。
* **v10.5.7**：轉向路線 A（`ENABLE_REAL_DEPTH_PREPROCESSOR=False`）繞過深度節點止血；第 4 次修改版 `services/inference_service.py` 經專業審查報告 v0.4 檢出 2 項 P0 + 5 項 P1 + 2 項 P2，判定 `REJECT` 待修。

---

## 五、交接日誌 (Handoff Log)

* **[Baseline v2.0 建檔]**：已將核心架構規範 v10.5、專案總盤點 Baseline v2.0 與第三方專業程式審查報告 v0.4 固化為本機 `PROJECT_RULES.md` 與 `PROGRESS.md`。下一步：清理 ComfyUI 死鎖佇列與 `.incomplete` 殘檔，並針對 `services/inference_service.py` 逐項修復審查報告 v0.4 之 P0/P1 問題。
* **[2026-12-03 — 審查報告 v0.4 P0/P1 全數修補]**：已於 `services/inference_service.py` 完成 P0-1、P0-2 及 P1-1 至 P1-5 修補（維持 `configs/global_rebuild_workflow_api.json` 凍結不變）。**已實測事實**：VS Code Diff 核對與 `py_compile` 語法測試全數通過。**待驗證項目**：清理 ComfyUI 死鎖佇列後以路線 A 實跑 Stage 1A（銅鑼灣與時代廣場）端到端驗證，以及後續處理 P2-1／P2-2。