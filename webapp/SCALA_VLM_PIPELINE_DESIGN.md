# SCALA AI VLM-First Pipeline 总体设计

## 1. 项目背景与目标

将现有基于 CV/heuristic 的手术训练评估系统升级为 **VLM-first, phase-aware, key-clip-driven** 的评估流水线。

### 1.1 核心理念

- **Phase 分段**：继续由 CV（state JSON）提供
- **Clip 选择**：由 VLM 从候选 clips 中选出关键 clips
- **评估打分**：基于 VLM 对关键 clips 的深度分析，而非全 phase 平均
- **Evidence**：finding 驱动，不再首中尾均匀采样

### 1.2 7 个 Phase

| phase_id | 中文 |
|----------|------|
| Preparation | 准备 |
| CalotTriangleDissection | Calot 三角解剖 |
| ClippingCutting | 夹闭与切断 |
| GallbladderDissection | 胆囊剥离 |
| GallbladderPackaging | 胆囊打包 |
| CleaningCoagulation | 冲洗与止血 |
| GallbladderRetraction | 胆囊牵引 |

---

## 2. 总体架构

```
Video
  ↓
Phase Segmentation (CV: state JSON per-frame phase)
  ↓
Phase Clip Generator (按 stride 生成候选 clips)
  ↓
Phase Key Clip Selector (VLM 选出 3–5 个关键 clips)
  ↓
Phase Clip Analyzer (VLM 分析每个关键 clip)
  ↓
Phase Assessment Aggregator (按 role 加权聚合)
  ↓
Finding-driven Evidence Selector (由 findings 驱动选 evidence)
  ↓
Phase/Case Report Builder
```

---

## 3. 各模块职责

### 3.1 Phase Clip Generator

**职责**：将每个 phase 的 [start_ts, end_ts] 切分成候选 clips。

| 输入 | 输出 |
|------|------|
| phaseInfo: { phase_id, start_ts, end_ts } | PhaseClip[] |
| clipDuration: 2–4s, stride: 1–2s, frameInterval: 0.4s | |

**错误回退**：phase 太短时合并为单 clip，或 stride 自动缩小。

---

### 3.2 Phase Key Clip Selector

**职责**：从候选 clips 中选出 3–5 个最关键 clips，并标注 role。

| 输入 | 输出 |
|------|------|
| phaseId, candidateClips, phaseObjective | SelectedClip[] |
| analyzer: VLM or mock | 每 clip 有 role, importance |

**Clip roles**：best_exposure, risk_moment, meaningful_progress, stalled_or_ineffective, result_state, transition

**错误回退**：VLM 失败时回退到 heuristic（early/mid/late + max 3 clips）。

---

### 3.3 Phase Clip Analyzer

**职责**：对每个 selected clip 做 clip-level 结构化评估。

| 输入 | 输出 |
|------|------|
| clip, phaseMeta, clipRole | ClipAnalysis |
| frames[], timestamps | |

**错误回退**：mock analyzer 返回默认中等分数，confidence 低。

---

### 3.4 Phase Assessment Aggregator

**职责**：按 clip role 加权，聚合为 phase-level 评估。

| 输入 | 输出 |
|------|------|
| selectedClips[], clipAnalyses[] | PhaseAssessment |
| phaseObjective | |

**Policy**：risk clip 对 safety 权重大；result clip 对 objective 达成权重大；bleeding/unsafe 触发 hard cap。

---

### 3.5 Finding-driven Evidence Selector

**职责**：由 findings 驱动选 evidence，不再按 clip 平均分配。

| 输入 | 输出 |
|------|------|
| phaseAssessment, selectedClips, clipAnalyses | EvidenceItem[] |
| maxEvidence: 20 | |

**排序**：safety/bleeding 优先 → objective 相关 → 去重 → cap。

---

### 3.6 Phase/Case Report Builder

**职责**：生成因果闭环的 report，每 phase 包含 objective、selected clips、judgment、findings、evidence、recommendations。

---

## 4. Phase-by-Phase 评估设计表

### 4.1 Preparation

| 维度 | 内容 |
|------|------|
| **Phase Objective** | 建立初始暴露、视野稳定、为后续操作创造条件 |
| **Key Clip Types** | first_exposure, visibility_setup, traction_initiation, danger_if_premature |
| **Metrics** | exposure_initiation (1–5), visibility_stability (1–5), safety (1–5) |
| **Findings** | good_exposure_start, premature_energy, poor_initial_view |
| **Recommendations** | Practice systematic trocar and camera placement; establish clear view before proceeding |

### 4.2 CalotTriangleDissection (CTD) — 最高优先级

| 维度 | 内容 |
|------|------|
| **Phase Objective** | 建立 Critical View of Safety (CVS)：cystic duct、cystic artery 清晰暴露，Calot 三角解剖完成 |
| **Key Clip Types** | first_structure_exposure, cvs_progression, cvs_achieved, risk_moment, bleeding_event, stalled_dissection |
| **CVS Scoring** | cvs_status: achieved \| partial \| not_achieved; exposure_quality; plane_correctness; structure_identification; safety_risk |
| **Metrics** | exposure_quality (1–5), technical_control (1–5), safety (1–5), cvs_status |
| **Findings** | cvs_achieved, cvs_partial, cvs_not_achieved, unsafe_maneuver, bleeding_controlled, dissection_stalled |
| **Recommendations** | Ensure cystic duct and artery clearly identified before clipping; maintain blunt dissection plane |

### 4.3 ClippingCutting

| 维度 | 内容 |
|------|------|
| **Phase Objective** | 在 CVS 建立前提下安全夹闭、切断 |
| **Key Clip Types** | pre_clip_check, clip_application, cut_moment, bleeding_after_cut |
| **Metrics** | pre_clip_visibility (1–5), clip_placement (1–5), safety (1–5) |
| **Findings** | proper_clip_sequence, premature_cut, bleeding_post_clip |
| **Recommendations** | Verify CVS before clipping; apply clips at safe distance from CBD |

### 4.4 GallbladderDissection

| 维度 | 内容 |
|------|------|
| **Phase Objective** | 正确剥离平面、连续、有效 traction/counter-traction |
| **Key Clip Types** | plane_progression, traction_coordination, bleeding_onset, stalled_dissection |
| **Metrics** | plane_quality (1–5), traction_effectiveness (1–5), efficiency (1–5) |
| **Findings** | correct_plane, wrong_plane, good_traction, repeated_attempts, bleeding |
| **Recommendations** | Maintain correct dissection plane; use traction-counter-traction effectively |

### 4.5 GallbladderPackaging

| 维度 | 内容 |
|------|------|
| **Phase Objective** | 完整打包、无胆汁/碎片污染、安全取出 |
| **Key Clip Types** | packaging_moment, extraction_prep, contamination_risk |
| **Metrics** | packaging_quality (1–5), contamination_risk (1–5) |
| **Findings** | complete_packaging, bile_leak, fragment_risk |
| **Recommendations** | Ensure bag integrity; avoid bile spillage during extraction |

### 4.6 CleaningCoagulation

| 维度 | 内容 |
|------|------|
| **Phase Objective** | 彻底清理、有效止血、达到结束前安全状态 |
| **Key Clip Types** | hemostasis_moment, residual_bleeding, cleaning_complete |
| **Metrics** | hemostasis_quality (1–5), field_cleanliness (1–5) |
| **Findings** | adequate_hemostasis, residual_bleeding, clean_field |
| **Recommendations** | Achieve complete hemostasis before closure; irrigate and inspect |

### 4.7 GallbladderRetraction

| 维度 | 内容 |
|------|------|
| **Phase Objective** | 稳定牵引、辅助暴露、无额外风险 |
| **Key Clip Types** | retraction_moment, exposure_improvement, ineffective_pull |
| **Metrics** | retraction_effectiveness (1–5), exposure_辅助 (1–5) |
| **Findings** | good_retraction, ineffective_traction, additional_risk |
| **Recommendations** | Use steady traction to improve exposure; avoid excessive force |

---

## 5. 数据结构定义

### PhaseClip

```ts
interface PhaseClip {
  clip_id: string;
  phase_id: string;
  start_t: number;
  end_t: number;
  t_center: number;
  duration: number;
  frames?: { t: number; imageData?: string }[];
}
```

### SelectedClip

```ts
interface SelectedClip {
  clip: PhaseClip;
  role: 'best_exposure' | 'risk_moment' | 'meaningful_progress' | 'stalled_or_ineffective' | 'result_state' | 'transition';
  importance: number;
  reason: string;
}
```

### ClipAnalysis

```ts
interface ClipAnalysis {
  clip_id: string;
  clip_role: string;
  summary: string;
  scores: {
    exposure_quality?: number;
    progression_quality?: number;
    technical_control?: number;
    safety_risk: 'low' | 'moderate' | 'high';
    bleeding_severity: 'none' | 'mild' | 'moderate' | 'severe';
  };
  phase_objective_relevance: 'high' | 'medium' | 'low';
  findings: { type: string; severity: string; description: string }[];
  key_moments: { timestamp: number; label: string; reason: string }[];
  recommended_evidence_frames: { timestamp: number; reason: string }[];
  confidence: number;
}
```

### PhaseAssessment

```ts
interface PhaseAssessment {
  phase_id: string;
  objective_assessment: { status: 'achieved' | 'partial' | 'not_achieved'; reason: string };
  scores: Record<string, number>;
  overall_phase_grade: string;
  overall_phase_summary: string;
  findings: any[];
  recommended_evidence: any[];
  recommendations: string[];
  cvs_assessment?: { status: string; reason: string }; // CTD only
}
```

### EvidenceItem

```ts
interface EvidenceItem {
  phase_id: string;
  clip_id: string;
  timestamp: number;
  evidence_type: 'negative' | 'positive' | 'transition';
  supports_finding: string;
  reason: string;
  importance: number;
  frame_index?: number;
}
```

---

## 6. 实现顺序建议

1. **MVP 1**：Phase Clip Generator + phase config + mock selector/analyzer
2. **MVP 2**：Phase Assessment Aggregator + Finding-driven Evidence Selector
3. **MVP 3**：整合到 phase-scoring-service，替换现有流水线入口
4. **VLM 接入**：真实 VLM API 替换 mock selector 和 analyzer
5. **Report 重构**：按新结构更新 report-template

---

## 7. Failure Fallback 策略

| 环节 | Fallback |
|------|----------|
| Clip Generator | phase 太短 → 单 clip |
| Key Clip Selector | VLM 失败 → early/mid/late 3 clips |
| Clip Analyzer | VLM 失败 → mock 中等分数，confidence=0.5 |
| Aggregator | 无 clip → 默认 B 级，finding="Insufficient data" |
| Evidence Selector | 无 finding → 从 key_moments 选最多 5 条 |

---

## 8. Policy Layer（轻量）

- `bleeding_severity === 'severe'` → safety cap ≤ 2
- `safety_risk === 'high'` 且多 clip → overall_phase_grade cap C
- `objective_assessment.status === 'not_achieved'`（CTD）→ 该 phase 最高 B-
- `cvs_status === 'not_achieved'`（CTD）→ 单独标注，recommendation 强制包含 CVS 相关

---

## 9. 启用 VLM Pipeline

在浏览器 Console 或 training-main.js 中设置：

```javascript
window.USE_VLM_PIPELINE = true;
```

然后刷新页面。Add Phase 时将使用新流水线（Clip Generator → Key Clip Selector → Clip Analyzer → Aggregator → Evidence Selector）。

当前默认使用 **mock/heuristic** analyzer；接入真实 VLM 时：

```javascript
// 接入真实 VLM clip 分析
PhaseClipAnalyzer.setAnalyzer(async ({ clip, phaseMeta, clipRole, captureFrame }) => {
  const frames = clip.frames?.map(f => f.imageData).filter(Boolean) || [];
  const timestamps = clip.frames?.map(f => f.t) || [clip.t_center];
  if (frames.length === 0 && captureFrame) {
    for (let t = clip.start_t; t <= clip.end_t; t += 0.4) {
      const r = await captureFrame(t);
      frames.push(r?.imageData); timestamps.push(t);
    }
  }
  const res = await fetch('/api/vlm/analyze-clip', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ frames, timestamps, metadata: { phase_id: phaseMeta.phase_id, clip_role: clipRole } })
  });
  const data = await res.json();
  return {
    clip_id: clip.clip_id,
    clip_role: clipRole,
    summary: data.rationale,
    scores: {
      exposure_quality: data.visibility_score,
      progression_quality: data.efficiency_hint,
      technical_control: data.safety_score,
      safety_risk: data.safety_concern ? 'high' : 'low',
      bleeding_severity: data.bleeding_hint === 'bleeding_complication' ? 'severe' : data.bleeding_hint === 'controlled_bleeding' ? 'mild' : 'none'
    },
    phase_objective_relevance: 'medium',
    findings: [],
    key_moments: Object.entries(data.key_frames || {}).filter(([,v]) => v?.t).map(([k,v]) => ({ timestamp: v.t, label: k, reason: v.rationale })),
    recommended_evidence_frames: Object.entries(data.key_frames || {}).filter(([,v]) => v?.t).map(([k,v]) => ({ timestamp: v.t, reason: v.rationale })),
    confidence: 0.85,
    scoring_source: 'VLM'
  };
});

// Key Clip Selector 可增加 VLM 选 clip 的 API（需后端 /api/vlm/select-key-clips）
// PhaseKeyClipSelector.setSelectorAnalyzer(...);
```

---

## 10. Report 重构建议

每 phase 的 report section 建议结构：

1. **Phase Title + Time Range**
2. **Objective**（从 PhaseObjectives 读取）
3. **Final Judgment**（overall_phase_grade + overall_phase_summary）
4. **CVS Assessment**（仅 CTD：achieved/partial/not_achieved + reason）
5. **Scoring Summary**（visibility, safety, efficiency）
6. **What Went Well / What to Improve**（由 generatePhaseFindings 或 assessment.findings 推导）
7. **Key Findings**（assessment.findings 列表）
8. **Evidence Gallery**（每条 evidence 标注 supports_finding）
9. **Recommendations**（assessment.recommendations）

在 report-template.js 的 generatePhaseSections 中，对 CalotTriangleDissection 可增加：

```html
${phase.phase_id_internal === 'CalotTriangleDissection' && phase.assessment?.cvs_assessment ? `
  <div class="cvs-assessment-box">
    <h4>Critical View of Safety (CVS)</h4>
    <p><strong>Status:</strong> ${phase.assessment.cvs_assessment.status}</p>
    <p>${phase.assessment.cvs_assessment.reason}</p>
  </div>
` : ''}
```
