# SCALA VLM Pipeline 精炼版 - 完整逻辑总结

## 一、Pipeline 总体流程

```
Video (state JSON / phase segmentation)
    │
    ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 1. Phase Clip Generator                                             │
│    按 stride=1.5s, clipDuration=3s 生成候选 clips                    │
│    输出: candidateClips[]                                            │
└─────────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 2. Phase Key Clip Selector                                          │
│    VLM 优先选关键 clips；失败时 role-aware heuristic 回退             │
│    输出: selectedClips[] (每项含 role, selection_source, confidence) │
└─────────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 3. Phase Clip Analyzer                                              │
│    对每个 selected clip 做 clip-level 分析                            │
│    输出: clipAnalyses[] (含 objective_relevance, supports_objective,│
│          findings with id/objective_dimension)                       │
└─────────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 4. Phase Assessment Aggregator (Objective-first)                    │
│    Layer 1: 客观判断 (achieved/partial/not_achieved)                 │
│    Layer 2: Policy caps (bleeding, safety, CVS 未达成)               │
│    Layer 3: 加权分数聚合                                             │
│    输出: PhaseAssessment                                            │
└─────────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 5. Finding-driven Evidence Selector                                │
│    由 findings 驱动选 evidence，显式链接 finding_id                  │
│    支持多帧 evidence chain (出血、持续事件)                           │
│    输出: EvidenceItem[] (含 supports_finding_id, importance)      │
└─────────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 6. Report / Legacy Format                                           │
│    toLegacyScoringFormat() 保持向后兼容                               │
│    toRichPhaseAssessment() 保留完整 schema                            │
│    报告结构: objective → judgment → CVS(CTD) → scores → findings →  │
│              evidence (with Supports) → recommendations             │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 二、数据结构（精炼后）

### Phase Objective Schema

```js
objective: {
  primary_goal: "...",
  success_criteria: ["...", "..."],
  failure_modes: ["...", "..."],
  grading_priority: ["cvs_status", "safety", "exposure_quality", ...]
}
```

### ClipAnalysis Schema

```js
{
  clip_id, clip_role, summary, scores,
  objective_relevance: "high|medium|low",
  supports_objective: true|false|mixed,
  why_clip_matters: "...",
  findings: [{ id, type, severity, description, objective_dimension }],
  recommended_evidence_timestamps: [...],
  confidence
}
```

### PhaseAssessment Schema

```js
{
  phase_id,
  objective_assessment: { status, reason, policy_reasons },
  scores: { visibility, safety, efficiency, ... },
  overall_phase_grade,
  overall_phase_summary,
  findings: [...],
  cvs_assessment: { status, reason },  // CTD only
  recommendations: [...]
}
```

### EvidenceItem Schema

```js
{
  evidence_id,
  phase_id, clip_id, timestamp,
  evidence_type: "negative|positive|transition",
  supports_finding_id,
  supports_finding_type,
  supports_objective_dimension,
  reason, importance,
  chain_id  // 多帧 chain 时
}
```

---

## 三、CTD / CVS 逻辑（核心）

### 评估顺序

1. **Layer 1 - 客观判断**  
   从 clip findings 推断：
   - `cvs_achieved` → CVS 已达成
   - `cvs_not_achieved` / `unsafe_maneuver` → CVS 未达成
   - `cvs_partial` → 部分达成

2. **Layer 2 - Policy**  
   - CVS `not_achieved` → 该 phase 最高 `B-`
   - 严重出血 / 高风险 → safety/grade cap

3. **Layer 3 - 分数**  
   按 clip role 加权聚合 exposure、safety、progression 等。

### Evidence 与 CVS 的链接

- 每条 evidence 有 `supports_finding_id`、`supports_objective_dimension`
- CVS 相关 findings (如 `cvs_not_achieved`) 的 evidence 优先级更高
- Report 中每张 evidence 会写明支持的 finding 类型

---

## 四、修改文件与变更说明

| 文件 | 变更 |
|------|------|
| **phase-objectives.js** | 每个 phase 的 objective 扩展为 `{ primary_goal, success_criteria, failure_modes, grading_priority }`；CTD 单独配置 CVS 相关 criteria 与 findings |
| **phase-key-clip-selector.js** | Fallback 改为 role-aware heuristic；新增 `selection_reason`、`selection_source`、`selection_confidence` |
| **phase-clip-analyzer.js** | 新增 `objective_relevance`、`supports_objective`、`why_clip_matters`；findings 增加 `id`、`objective_dimension` |
| **phase-assessment-aggregator.js** | 重构为 objective-first：Layer1 客观判断 → Layer2 policy → Layer3 分数；CTD 使用 CVS 专用逻辑 |
| **finding-driven-evidence-selector.js** | 每条 evidence 显式链接 `supports_finding_id`、`supports_objective_dimension`；支持多帧 chain |
| **vlm-pipeline-orchestrator.js** | 新增 `toRichPhaseAssessment()`；当 `SCALA_DEBUG_TRACE` 时输出 `_trace` |
| **report-template.js** | 报告改为 objective → judgment → CVS(CTD) → scores → Key Findings → Evidence(Supports) → Recommendations |
| **training-main.js** | phaseData 中增加 `objective_assessment`、`phase_objective`；evidence 中增加 `supports_finding_id` 等 |

---

## 五、启用方式

```javascript
window.USE_VLM_PIPELINE = true;   // 使用 VLM-first 流水线
window.SCALA_DEBUG_TRACE = true;  // 可选：输出 _trace 用于调试
```

---

## 六、Debug Trace 结构

当 `SCALA_DEBUG_TRACE === true` 时，每个 phase 的 pipeline 结果会包含：

```js
_trace: {
  candidate_clips: [...],
  selected_clips: [...],
  rejected_clips: [...],
  clip_analyses: [...],
  aggregation_trace: { objective_status, cvs_status, grade },
  evidence_candidates: N,
  final_evidence: M
}
```
