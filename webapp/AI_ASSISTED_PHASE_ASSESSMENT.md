# AI-Assisted Phase Assessment System

## Overview

This system transforms the manual Phase Assessment workflow into an AI-assisted, auto-filled experience driven by surgical state JSON data.

## Architecture

### 1. Phase Scoring Service (`phase-scoring-service.js`)

**Purpose**: Core AI logic for phase detection, scoring, and evidence selection.

**How Phase Detection Works**:
- Reads current video timestamp
- Looks up corresponding frame in state JSON (`_demo_state.json`)
- Extracts phase label from frame data
- Finds phase segment boundaries by scanning for continuous phase regions

**How Scoring Works**:
```
Rule-based approach using JSON signals:

1. Visibility Score (1-5):
   - Count visible anatomical structures per frame
   - Average across phase segment
   - Map to 1-5 scale

2. Safety Score (1-5):
   - Check instrument proximity to critical structures
   - Compute safety ratio (safe moments / total moments)
   - Scale to 1-5

3. Efficiency Score (1-5):
   - Compare phase duration vs expected duration
   - Shorter = better efficiency
   - Scale to 1-5

4. Bleeding Detection (yes/no):
   - Search for bleeding markers in frame data
   - Check notes for blood-related keywords
```

**How Evidence Selection Works**:
```
Auto-select 2-6 representative frames:

1. Best Visibility Frame:
   - Find frame with maximum visible structures

2. Critical Structure Frame:
   - For Calot: cystic duct + cystic artery visible
   - Fallback: middle frame of segment

3. Instrument Interaction Frame:
   - Frame with active instrument manipulation

4. Bleeding Frame (if applicable):
   - Frame with bleeding_detected flag
```

**Optional LLM Layer**:
- Can be added for complex reasoning
- Would provide natural language rationale
- Must use structured JSON output with confidence scores

### 2. User Workflow

```
Old Manual Flow:
1. Click "Add Phase"
2. Manually enter phase name
3. Manually score each metric (1-5)
4. Manually add evidence frames one-by-one
5. Submit

New AI-Assisted Flow:
1. Click "Add Phase" → AUTO-DETECTS phase at current timestamp
2. System AUTO-SCORES all metrics with confidence
3. System AUTO-SELECTS 2-6 evidence frames
4. User reviews AI suggestions (shown as bar charts)
5. [Optional] Click "Edit Manually" to override
6. Submit → phase marked as "scored" ✓
7. [After 1+ submissions] Click "Generate Report"
```

### 3. UI Components

**Auto Assessment View** (`displayAutoScoringForm`):
- AI badge + confidence indicator
- Score visualizations (horizontal bars)
- Numeric scores (e.g., 4/5)
- Auto-generated notes
- "Edit Manually" button

**Manual Override Mode** (`switchToManualMode`):
- Pre-filled with AI values
- Clickable score buttons (1-5)
- Radio buttons for bleeding (yes/no)
- Editable notes textarea
- "Revert to AI" button

**Evidence Display** (`displayEvidence`):
- Thumbnail placeholders (with timestamps)
- Metric tags (visibility, safety, bleeding, etc.)
- Rationale text
- Remove button (× on hover)
- Click to jump video to timestamp

### 4. Data Models

```javascript
PhaseSegment {
    phase_id: string,           // e.g., "phase_1706123456789"
    phase_name: string,         // e.g., "Calot Triangle Dissection"
    phase_id_internal: string,  // e.g., "CalotTriangleDissection"
    start_time: number,         // seconds
    end_time: number,           // seconds
    color: string,              // hex color
    confidence: number,         // 0-1
    status: 'draft'|'submitted',
    assessment: PhaseAssessment,
    evidence: EvidenceItem[],
    created_at: timestamp,
    submitted_at: timestamp?
}

PhaseAssessment {
    visibility: 1..5,
    safety: 1..5,
    efficiency: 1..5,
    bleeding: 'yes'|'no',
    notes: string,
    rationale: {
        summary: string,
        details: string
    },
    confidence: number,
    is_manual_override: boolean
}

EvidenceItem {
    ts: number,                 // timestamp
    frame_index: number,
    metric_tags: string[],      // ['visibility', 'safety']
    rationale: string           // "Peak anatomical visibility"
}

Report {
    generated_at: ISO timestamp,
    case_id: string,
    case_name: string,
    video_duration: number,
    phases: ReportPhase[],
    overall_summary: {
        total_phases: number,
        avg_visibility: string,
        avg_safety: string,
        avg_efficiency: string,
        bleeding_events: number,
        overall_grade: 'A'|'B+'|'B'|'C+'|'C'|'D'|'F'
    },
    recommendations: Recommendation[]
}
```

### 5. Report Generation

**Process**:
1. Collect all submitted phases
2. Compute overall averages (visibility, safety, efficiency)
3. Count bleeding events
4. Calculate overall grade (A-F scale)
5. Generate training recommendations based on scores
6. Package into structured report

**Export Options**:
- **JSON**: Direct download of report object
- **PDF**: Print dialog (future: backend PDF generation API)

**Recommendation Logic**:
```
If avg_visibility < 3.5:
    → "Focus on maintaining clear surgical field"

If avg_safety < 3.5:
    → "Review critical structure identification"

If avg_efficiency < 3.0:
    → "Practice systematic dissection approach"

If bleeding_events > 0:
    → "Review hemostasis techniques"

Otherwise:
    → "Excellent performance"
```

## Implementation Notes

### Incremental Approach
- Changes added to existing codebase without major rewrites
- Backwards compatible with existing manual workflow
- New service layer (`phase-scoring-service.js`) cleanly separated

### Robustness
- Graceful fallback if state JSON missing fields
- "Insufficient data" rationale when scoring fails
- Silent skip if state file not found

### Future Enhancements
- Real frame thumbnail extraction (currently placeholders)
- LLM-based rationale generation
- Backend PDF generation API
- Multi-reviewer consensus scoring
- Historical trend tracking

## Usage

### Prerequisites
1. Video must be processed (segmentation complete)
2. State JSON must exist in `/llm/outputs/{videoName}_demo_state.json`
3. State JSON must contain per-frame `phase` labels

### Basic Usage
```javascript
// 1. Load video (automatically loads state data)
await loadVideo(jobId);

// 2. Click "Add Phase" at desired timestamp
// → System auto-detects, scores, selects evidence

// 3. Review AI suggestions

// 4. [Optional] Edit manually

// 5. Submit assessment

// 6. Repeat for other phases

// 7. Generate report
generateReport();
```

### Customization

**Adjust Scoring Weights**:
Edit `phase-scoring-service.js` → `computeVisibilityScore()`, `computeSafetyScore()`, etc.

**Change Evidence Selection**:
Edit `phase-scoring-service.js` → `selectEvidenceFrames()`

**Modify Report Template**:
Edit `training-main.js` → `displayReportPreview()`

## Testing

1. Load a test video: `video01_0-1min`
2. Ensure state JSON exists
3. Play video to Calot Triangle Dissection phase
4. Click "Add Phase"
5. Verify:
   - Phase name = "Calot Triangle Dissection"
   - Scores shown as bars
   - Evidence frames listed (2-6 items)
   - Can switch to manual mode
6. Submit
7. Verify timeline shows ✓ checkmark
8. Click "Generate Report"
9. Verify report preview displays
10. Export JSON

## Files Modified/Created

**Created**:
- `phase-scoring-service.js` - AI scoring engine

**Modified**:
- `training.html` - Added script import
- `training-main.js` - Updated addPhase, submitScore, added report functions
- `training-styles.css` - Added assessment UI styles

**Not Modified** (backwards compatible):
- Existing manual scoring flow still works
- Existing phase timeline rendering preserved
- No breaking changes to data persistence

## Known Limitations

1. **Frame thumbnails**: Currently placeholders (need video frame extraction)
2. **PDF export**: Uses browser print (need backend service)
3. **LLM rationale**: Not implemented (can be added)
4. **Multi-video reports**: Not supported yet
5. **Phase editing**: Once submitted, cannot edit (future: unlock feature)

## Support

For questions or issues:
1. Check browser console for error messages
2. Verify state JSON format matches expected schema
3. Check that phase labels in JSON match expected values
4. Review this documentation for implementation details
