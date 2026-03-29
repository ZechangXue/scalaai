# Clip 选取与评分流程完整说明

## 一、整体流水线

```
Phase 时间段 (start_ts - end_ts)
    ↓
Step 1: Phase Clip Generator（生成候选 clips）
    ↓
Step 2: Key Clip Selector（选取关键 clips）
    ↓
Step 3: Clip Analyzer（分析每个选中 clip）
    ↓
Step 4: Phase Assessment Aggregator（聚合评估）
    ↓
Step 5: Finding-driven Evidence Selector（选取 evidence）
    ↓
Rich Phase Assessment → Legacy Format / Report
```

---

## 二、Clip 选取流程

### 2.1 Step 1：生成候选 Clips（phase-clip-generator.js）

**输入**：`phaseInfo`（phase_id, start_ts, end_ts）、clipDuration=3s、stride=1.5s、captureFrame

**逻辑**：
- 从 `start_ts + 1.5s` 开始，每隔 1.5s 取一个 clip 中心点
- 每个 clip 覆盖 3 秒（中心 ±1.5s）
- 若有 `captureFrame`，为每个 clip 采样 5–12 帧（间隔 ~0.4s）并存到 `clip.frames`
- 输出 clip 列表：`{ clip_id, start_t, end_t, t_center, duration, frames }`

**示例**：270s 的 CTD phase → 约 179 个 candidate clips

---

### 2.2 Step 2：选取关键 Clips（phase-key-clip-selector.js + vlm-key-clip-selector-adapter.js）

#### 2.2.0 锚点策略（必选首尾）

- **首 clip**（start_anchor）：role 按 phase 映射 — CTD → first_structure_exposure；其他 → initial_state
- **尾 clip**（end_anchor）：role 按 phase 映射 — CTD → final_cvs_state；其他 → result_state
- **中间**：由 VLM 选，可含 cvs_progression、unsafe_progression、risk_moment、stalled_or_ineffective 等
- 语义：首尾为固定锚点，中间由 VLM 发现关键时刻；不预设「cvs_achieved 仅绑定尾 clip」

#### 2.2.1 模式切换

| 条件 | 模式 |
|------|------|
| `USE_REAL_VLM_SELECTOR=true` 且 VLM 成功 | **Real VLM 选择** |
| VLM 失败或返回空 | **Heuristic 回退** |

#### 2.2.2 Real VLM 选择

1. **Prefilter（预过滤）**  
   - 候选数 > 25 时，从全部候选中采样最多 25 个  
   - 规则：固定包含首尾（index 0, n-1），中间 23 个按 stride 等距  
   - stride = `floor((n-2) / 23)`，保证覆盖整段 phase

2. **提取帧**  
   - 每个候选 clip 取 1 帧（中心帧，来自 `clip.frames` 或 `captureFrame`）

3. **调用后端**  
   - `POST /api/vlm/select-key-clips`  
   - 请求体：`{ clips: [{ clip_id, start_t, end_t, t_center, frame_base64 }], phase_id, phase_objective, max_key_clips }`

4. **Prompt 约束（事件驱动）**  
   - 要求 VLM 按**内容**选，不要按时间均匀覆盖  
   - 重点关注：最差/最佳 exposure、出血、危险操作、CVS 进展、最终状态等  
   - CTD：专门强调 first structure exposure、ambiguous anatomy、unsafe progression、CVS 结果等

5. **解析返回**  
   - 后端返回：`{ selected: [{ clip_id, role, reason, importance }] }`  
   - 按 clip_id 映射回完整 clip 对象，生成 `{ clip, role, importance, reason, selection_source: 'real_vlm' }`

#### 2.2.3 Heuristic 回退（phase-key-clip-selector.js）

- 按时间覆盖选：0%, 25%, 50%, 75%, 100%（5 个时）或类似划分  
- 按位置分配 role：early→first_structure_exposure/best_exposure，mid→meaningful_progress/risk_moment，late→result_state  
- 输出：`{ clip, role, importance, reason, selection_source: 'heuristic' }`

#### 2.2.4 数量限制

- 每个 phase 的 `max_key_clips` 来自 `PhaseObjectives`（如 CTD=5，Preparation=4）  
- 最终只保留前 `max_key_clips` 个 clips

---

## 三、评分流程

### 3.1 Step 3：Clip 分析（phase-clip-analyzer.js + vlm-clip-analyzer-adapter.js）

**输入**：每个选中 clip、phaseMeta（phase objective）、clipRole（选择时的 role）、captureFrame

#### 3.1.1 模式

| 条件 | 模式 |
|------|------|
| `USE_REAL_VLM_ANALYZER=true` 且有 analyzer | **Real VLM 分析** |
| 分析失败或未配置 | **Mock 分析** |

#### 3.1.2 Real VLM 分析

1. **帧准备**：每个 clip 取 5–10 帧（来自 `clip.frames` 或按时间 capture）
2. **请求**：`POST /api/vlm/analyze-clip`，`metadata.pipeline_mode = 'vlm_first'`
3. **Prompt**：包含 phase objective、clip role；CTD 时加入 CVS 相关要求
4. **返回结构**：
   - `scores`: exposure_quality, progression_quality, technical_control, safety_risk, bleeding_severity
   - `findings`: [{ type, severity, description, objective_dimension }]
   - `key_frames`: best_exposure, worst_visibility, peak_bleeding, dangerous_moment 等

#### 3.1.3 Mock 分析（回退）

- 根据 clip role 映射到预定义 finding（如 first_structure_exposure→good_exposure_progression）
- 统一返回 scores = 3/3/3，safety_risk=low，bleeding=none

#### 3.1.4 输出 ClipAnalysis

```js
{
  clip_id, clip_role, summary,
  scores: { exposure_quality, progression_quality, technical_control, safety_risk, bleeding_severity },
  objective_relevance, supports_objective, why_clip_matters,
  findings: [{ id, type, severity, description, objective_dimension }],
  recommended_evidence_timestamps: [...],
  confidence, scoring_source, analysis_source
}
```

---

### 3.2 Step 4：聚合评估（phase-assessment-aggregator.js）

采用 **objective-first** 的三层结构：

#### Layer 1：客观判断（achieved / partial / not_achieved）

**非 CTD**（如 Preparation）：
- 统计各 clip 的 `supports_objective` 和 `objective_relevance`
- `achieved`：支持数 ≥ 总 clip 数 × 0.6
- `not_achieved`：反对多于支持  
- 否则：`partial`

**CTD**（Calot Triangle Dissection）— **尾 clip 定状态 + 中间 clips 定可靠性**：
- **final_cvs_state 段**（尾 clip）：权重最高，决定 achieved / not_achieved / partial
- **中间 clips**（cvs_progression、unsafe_progression 等）：若出现 unsafe、prolonged ambiguous，则「可信、安全地达成」打折扣
- achieved + 中间有 unsafe → 降为 partial
- 不是「只看尾 clip」：CVS not achieved 的原因往往在中间过程（一直没有充分清理、unsafe progression、长时间 ambiguity）
- `cvs_achieved`：存在 type 含 `cvs_achieved` 的 finding
- `cvs_not_achieved`：存在 `cvs_not_achieved*`、`ambiguous_anatomy`、`exposure_insufficient` 等
- `cvs_partial`：存在 `cvs_partial*`
- `unsafe_maneuver`：存在 `unsafe*`、`risk`、`unsafe_progress` 等
- 最终映射为 objective status 和 `cvs_status`

#### Layer 2：策略上限

- **出血**：bleeding_severity=severe → safetyCap=2，gradeCap='C'
- **安全**：safety_risk=high → safetyCap=2，gradeCap='C+'
- **目标未达成**：objective not achieved → gradeCap='C+'
- **CTD CVS 未达成**：cvs_status=not_achieved → gradeCap='**C**'
- **CTD CVS 部分**：cvs_status=partial → gradeCap='B'

最终 overall_phase_grade 不得超过上述 gradeCap。

#### Layer 3：按 role 分维度加权（ROLE_METRIC_WEIGHTS）

- **Evidence roles**：正常贡献
- **Penalty roles**：其低分（≤2）主动拉低该维度，cap 到 2.5
  - efficiency：stalled_or_ineffective、stalled_dissection
  - safety：risk_moment、unsafe_progression、bleeding_event
- **unknown role**：使用 transition 兜底（0.5），并打 `console.warn`，便于发现 schema 不一致
- 若 clip 无 technical_control，则根据 safety_risk 推断：high→1.5，moderate→3，否则 4
- safety 分数受 policyCaps.safetyCap 限制
- 取 (visibility + safety + efficiency) / 3 得到平均分，用 GRADE_MAP 转为 A–F，再应用 Layer 2 的 gradeCap

**GRADE_MAP**：avg≥4.5→A，≥4→B+，≥3.5→B，≥3→C+，≥2.5→C，≥2→D，否则 F

#### 输出

```js
{
  objective_assessment: { status, reason, policy_reasons },
  scores: { visibility, safety, efficiency },
  overall_phase_grade,
  overall_phase_summary,
  findings,
  recommendations,
  cvs_assessment  // CTD 时有
}
```

---

### 3.3 Step 5：Evidence 选取（finding-driven-evidence-selector.js）

- **基于 findings**：每个 finding 对应若干 evidence（带 timestamp）
- **显式关联**：每个 evidence 含 supports_finding_id、supports_finding_type、supports_objective_dimension
- **无固定配额**：不限制每 clip 的 evidence 数量，按 finding 的重要性选
- **链式证据**：出血等持续事件可成组选取多帧 evidence chain
- 最终截取前 20 条作为 phase evidence

---

## 四、Phase 配置（phase-objectives.js）

各 phase 有独立配置，例如：

| Phase | max_key_clips | key_clip_types |
|-------|---------------|----------------|
| Preparation | 4 | first_exposure, visibility_setup, traction_initiation, danger_if_premature |
| CalotTriangleDissection | 5 | first_structure_exposure, cvs_progression, cvs_achieved, risk_moment, ... |

CTD 的 objective 围绕 CVS，grading_priority 含 cvs_status，并配有 CVS 相关 recommendation_templates。

---

## 五、开关与回退

| 开关 | 默认 | 作用 |
|------|------|------|
| `USE_VLM_PIPELINE` | true | 启用 VLM-first 流水线 |
| `USE_REAL_VLM_SELECTOR` | true | 使用真实 VLM 选 clips；false 则用 heuristic |
| `USE_REAL_VLM_ANALYZER` | true | 使用真实 VLM 分析 clips；false 则用 mock |
| `SCALA_DEBUG_TRACE` | true | 输出调试日志 |

**回退逻辑**：
- Selector 失败/空 → heuristic 选取
- Analyzer 失败 → 该 clip 使用 mock 分析
