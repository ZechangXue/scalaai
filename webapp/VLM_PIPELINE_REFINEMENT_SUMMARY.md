# VLM-First Pipeline 端到端升级总结

## A. 修改文件清单

### 1. `phase-clip-config.js`（新建）
**用途**: 集中配置 clip 选择、评分、gap、覆盖下限、角色体系  
**变更**:
- 新增 per-phase 默认 clip 时长 (2.5–5s)
- 新增 per-role 时长微调 (shorter / longer)
- 新增自适应 clip 数量 (CTD 5/6/7，其他 3/4/5)
- 新增 max temporal gap 规则 (25% 或 150s)
- 新增 coverage floor 配置（7 个 phase）
- 新增 role taxonomy 和 ROLE_METRIC_WEIGHTS、PENALTY_ROLES

### 2. `phase-clip-generator.js`
**变更**:
- 使用 `PhaseClipConfig` 获取 per-phase 默认 clip 时长
- 全局 MIN/MAX 2.5s–5.0s
- 导出 `getClipDurationForPhase(phaseId)`

### 3. `vlm-key-clip-selector-adapter.js`
**变更** (含 Hybrid Prefilter):
- 按 phase 时长自适应 clip 数量
- 引入 coverage floor：保证每个重要维度至少 1 个 clip（best-effort）
- 使用 PhaseClipConfig 的 max gap 规则
- Gap filler：按语义优先级选择
- CTD：未达成或 partial 时强制至少 1 个 late non-final clip
- **Hybrid Prefilter**：替代纯均匀采样，三池混合：
  - Pool A (30–40%)：时间覆盖，均匀分布
  - Pool B (30–35%)：可选 clipSignals 驱动（clarity/blood/changePoint）；无信号时用 quarter-boundary 多样性采样
  - Pool C (25–30%)：phase 启发式（CTD: early/best_exp/mid/late/pre-final/stagnation）
  - 合并优先级 C > B > A，按 2s 去重，保证 4 段每段至少 1 个
- **自适应候选数**：CTD 18/23/28；其他 12/16/20
- **CTD +1 explanatory clip**：满足任一条件时临时允许 max_clips+1（见前）
- 返回 `_trace`：coverage_by_dimension、dimensions_missing、gap_fillers、clip_contributions、prefilter_trace（pool_a/b/c、segment_coverage、dedup_dropped）

### 4. `phase-assessment-aggregator.js`
**变更**:
- 使用 PhaseClipConfig 的 ROLE_METRIC_WEIGHTS、PENALTY_ROLES
- CTD 新 schema：`cvs_assessment.final_state`、`path_reliability`、`overall_status`
- 扩展 penalty roles：persistent_ambiguity、unsafe_clipping、ineffective_pull

### 5. `finding-driven-evidence-selector.js`
**变更**:
- 引入 semantic buckets：CTD 4 类（exposure / progression / safety / final_cvs），其他 phase 4 类（state_setup / process / risk / final_result）
- 每条 evidence 带 `evidence_bucket`
- CTD partial/not_achieved 时，强制包含至少 1 条 explanatory evidence

### 6. `vlm-pipeline-orchestrator.js`
**变更**:
- 使用 PhaseClipConfig 计算 adaptive max_key_clips
- 使用 per-phase clip duration 生成 candidates
- 合并 selector trace 进 `_trace.selector_trace`

### 7. `vlm_api.py`
**变更**:
- `select_key_clips_with_openai` 接收 role_taxonomy、coverage_floor、gap_priority_roles
- 新增 `_build_role_instructions` 生成 role 指令
- GAP_FILLER_PROMPT 支持语义优先级

### 8. `main.py`
**变更**:
- 从请求 body 提取 role_taxonomy、coverage_floor、gap_priority_roles 并传给 VLM API

### 9. `templates/training.html`
**变更**:
- 在 phase-clip-generator 前加载 phase-clip-config.js

---

## B. Per-Phase 选择策略 (CTD: Weighted Coverage 7–9 clips)

| Phase | 默认 clip 时长 | 自适应 clip 数 | Coverage Floor (CTD) | 关键 Roles | Penalty Roles |
|-------|----------------|-----------------|--------------------|------------|---------------|
| **Preparation** | 3.0s | 短 3 / 中 4 / 长 5 | initial_setup, visibility_stability, early_safety, end_readiness | first_exposure, visibility_setup, initial_state, result_state | danger_if_premature |
| **CalotTriangleDissection** | 4.0s | <4min 7 / 4–8min 8 / >8min 9 | CVS≥2, Safety≥2, Exposure≥1, Prog≥1 | first_structure_exposure, best_exposure, cvs_progression, risk_moment, unsafe_progression, bleeding_event, persistent_ambiguity, stalled_dissection, pre_final_state, final_cvs_state | risk_moment, unsafe_progression, bleeding_event, persistent_ambiguity |
| **ClippingCutting** | 3.5s | 3 / 4 / 5 | pre_clip, execution, risk, result | pre_clip_readiness, clip_application, cut_moment, result_state | unsafe_clipping |
| **GallbladderDissection** | 4.0s | 3 / 4 / 5 | plane, progression, risk, late_state | plane_progression, traction_coordination, bleeding_onset, stalled_dissection | stalled_dissection |
| **GallbladderPackaging** | 3.0s | 3 / 4 / 5 | prep, placement, risk, result | packaging_moment, extraction_prep, contamination_risk | - |
| **CleaningCoagulation** | 3.5s | 3 / 4 / 5 | cleaning, hemostasis, risk, result | hemostasis_moment, residual_bleeding, cleaning_complete | residual_bleeding |
| **GallbladderRetraction** | 3.0s | 3 / 4 / 5 | setup, effectiveness, risk, result | retraction_moment, exposure_improvement, ineffective_pull | ineffective_pull |

---

## C. 聚合逻辑（Aggregation）

### 1. Visibility / Safety / Efficiency 来源
- 从 PhaseClipConfig.ROLE_METRIC_WEIGHTS 取每个 role 的权重
- 仅当 role 在某 metric 有定义时参与计算
- 使用 exposure_quality / technical_control / progression_quality 映射

### 2. CTD Final Window (last 20–40s)
- 取最后 2 个 clip（在 last 20–40s 窗口内）
- 规则：2 个都 achieved 且无 unsafe → achieved；其一 unsafe → partial；任一 not_achieved → not_achieved

### 3. CTD `cvs_assessment` 结构
```json
{
  "cvs_assessment": {
    "final_state": "achieved | partial | not_achieved",
    "path_reliability": "safe | questionable | unsafe",
    "overall_status": "achieved | partial | not_achieved",
    "status": "achieved | partial | not_achieved",
    "reason": "..."
  }
}
```
- **final_state**：由 final clips 决定
- **path_reliability**：由中间 clips 中 unsafe/ambiguous 决定
- **overall_status**：如 achieved + unsafe path → partial

### 4. Role = Hint, Findings = Truth
- 若 findings 与 role 语义冲突（如 best_exposure 但 findings=cvs_partial），该 clip 对该维度的权重 ×0.5

### 5. Penalty 逻辑
- PENALTY_ROLES 中的 role 若 score ≤ 2，则 cap 对应维度 ≤ 2.5
- 应用于 safety、efficiency

---

## D. Worked Example

### 长 CTD 示例（约 10 分钟）
1. **Candidates**: 约 80 个 clips（4s 时长，stride 1.5s）
2. **Anchors**: 首 clip → first_structure_exposure，尾 clip → final_cvs_state
3. **VLM 中间选择**: 5 个 slots，选出 cvs_progression、unsafe_progression、bleeding_event、stalled_dissection、pre_final_state
4. **Coverage floor**: 检查 exposure / progression / safety / final_state，均已覆盖
5. **Gap 检查**: 相邻 clip 间隔约 90s，max_gap = min(150s, 25%×600s=150s)，未超
6. **最终**: 7 clips（2 锚点 + 5 中间）
7. **Aggregation**: final_state=partial（尾 clip 不完整 CVS），path_reliability=unsafe（中间有 unsafe_progression）→ overall_status=partial

### 非 CTD 示例（GallbladderDissection，约 4 分钟）
1. **Candidates**: 约 50 个 clips（4s 时长）
2. **Anchors**: 首 → initial_state，尾 → result_state
3. **VLM 中间**: 2 个 slots，plane_progression、traction_coordination
4. **Coverage**: plane、progression 覆盖，risk 未覆盖（无候选）→ trace.dimensions_missing = ['risk']
5. **Gap**: 最大间隔 60s < 75s → 无需 filler
6. **最终**: 4 clips
7. **Aggregation**: 按 role weights 计算 visibility / safety / efficiency
