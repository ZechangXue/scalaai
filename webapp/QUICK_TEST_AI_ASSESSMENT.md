# Quick Test: AI-Assisted Phase Assessment

## 🚀 Quick Start (30 seconds)

1. **Start server**:
   ```powershell
   cd scalanewUI\webapp
   .\.venv311\Scripts\Activate.ps1
   python main.py
   ```

2. **Open browser**: `http://localhost:8000/training`

3. **Load test video**: Click `video01_0-1min` from case list

4. **Play video** to ~20 seconds (Calot Triangle Dissection phase)

5. **Click "Add Phase"** button

6. **Expected Result**:
   ```
   ✅ Phase auto-detected: "Calot Triangle Dissection"
   ✅ Scores displayed as bars:
      - Visibility: ▓▓▓▓░ 4/5
      - Safety: ▓▓▓▓░ 4/5  
      - Efficiency: ▓▓▓░░ 3/5
   ✅ Evidence frames shown (2-6 items)
   ✅ AI confidence badge displayed
   ```

7. **Test Manual Override**:
   - Click "✏️ Edit Manually"
   - Change a score (e.g., Safety → 5)
   - See it updates

8. **Submit Assessment**:
   - Click "Submit Score"
   - Timeline shows ✓ checkmark

9. **Generate Report**:
   - Click "📄 Generate Report" button (appears after first submission)
   - Review report preview
   - Click "Export JSON" to download

## ✅ Acceptance Criteria

### ✓ Auto Phase Detection
- [ ] Clicking "Add Phase" at 20s detects "Calot Triangle Dissection"
- [ ] Time segment matches phase boundaries (e.g., 15s - 45s)
- [ ] Phase name displayed in assessment panel

### ✓ Auto Scoring
- [ ] Visibility score shown as bar + number
- [ ] Safety score shown as bar + number
- [ ] Efficiency score shown as bar + number
- [ ] Bleeding indicator shows "No bleeding" or "Managed"
- [ ] Auto-generated notes displayed
- [ ] AI badge + confidence % shown

### ✓ Auto Evidence
- [ ] 2-6 evidence frames listed
- [ ] Each has timestamp label (e.g., "00:23")
- [ ] Each has metric tags (visibility, safety, etc.)
- [ ] Each has rationale text
- [ ] Clicking frame jumps video to that time

### ✓ Manual Override
- [ ] "Edit Manually" button works
- [ ] Switches to clickable score buttons
- [ ] Pre-fills with AI values
- [ ] Can change scores
- [ ] Can edit notes
- [ ] "Revert to AI" button restores original

### ✓ Submit Flow
- [ ] "Submit Score" marks phase as submitted
- [ ] Timeline shows ✓ checkmark on phase
- [ ] Phase gets green border on timeline
- [ ] Can add/submit multiple phases

### ✓ Report Generation
- [ ] "Generate Report" button appears after first submission
- [ ] Report preview modal displays
- [ ] Shows overall grade (A-F)
- [ ] Shows per-phase assessments
- [ ] Shows evidence timestamps
- [ ] Shows training recommendations
- [ ] "Export JSON" downloads file
- [ ] JSON contains all phase data

## 🐛 Troubleshooting

### "Could not detect phase"
**Cause**: State JSON missing or video timestamp outside phase boundaries

**Fix**: 
1. Check console for state file load: `[Phase] ✓ Loaded state data`
2. Verify file exists: `/llm/outputs/video01_0-1min_demo_state.json`
3. Try different video timestamp (within a known phase)

### No scores displayed
**Cause**: State JSON missing structure data

**Fix**:
1. Check console for errors
2. Verify JSON has `frames[].structures` field
3. Fallback scores (3/5) should still appear

### Evidence frames are blank
**Expected**: This is normal (thumbnails not yet implemented)

**Note**: Timestamps and tags should still display correctly

### "Please load a video first"
**Fix**: Click a video from the case list to load it first

### Report button not appearing
**Cause**: No phases submitted yet

**Fix**: Submit at least one phase assessment first

## 📊 Test Data

### Known Test Cases

**video01_0-1min** (Recommended):
- Has state JSON with phase labels
- Contains multiple phases:
  - Preparation: 0s - 15s
  - Calot Triangle Dissection: 15s - 45s
  - (May have more phases)

### Expected Scores (Approximate)

**Calot Triangle Dissection**:
- Visibility: 4/5 (good exposure)
- Safety: 4/5 (controlled dissection)
- Efficiency: 3/5 (moderate pace)
- Bleeding: No

**Preparation**:
- Visibility: 3/5 (initial setup)
- Safety: 5/5 (no risky actions)
- Efficiency: 2/5 (slower initial phase)
- Bleeding: No

## 💡 Pro Tips

1. **Test full workflow**: Add 2-3 phases, then generate report for complete experience

2. **Try manual override**: Change a score, submit, verify report shows manual value

3. **Evidence testing**: Click evidence timestamps to see video jump

4. **Timeline interaction**: Click phases on timeline to select them

5. **Multiple submissions**: Submit multiple phases to see recommendation variety

## 🎯 Next Steps

After basic testing:

1. **Test edge cases**:
   - Add phase at video start (0s)
   - Add phase at video end
   - Add overlapping phases (should warn)

2. **Test persistence**:
   - Refresh page
   - Verify phases persist (if backend storage implemented)

3. **Test report variations**:
   - All high scores (should get A grade)
   - All low scores (should get F grade + critical recommendations)
   - Mixed scores

4. **Performance test**:
   - Add 5+ phases
   - Generate report
   - Verify no lag

## 📝 Feedback Checklist

After testing, evaluate:

- [ ] Is auto-detection accurate?
- [ ] Are scores reasonable?
- [ ] Is evidence selection helpful?
- [ ] Is manual override intuitive?
- [ ] Is report useful for training?
- [ ] Any bugs encountered?
- [ ] Suggested improvements?

## 🔧 Development Notes

**Backend API Status**:
- ✅ State JSON serving (`/llm/outputs`)
- ⏳ Report PDF generation (not yet implemented)
- ⏳ Frame thumbnail extraction (not yet implemented)
- ⏳ Data persistence (phases stored client-side only)

**Future Enhancements**:
- Real frame thumbnails (extract from video)
- Backend PDF generation API
- Database storage for assessments
- Multi-user support
- Historical trend tracking
- LLM-based rationale generation

---

**Quick Test Complete!** ✨

You've verified the AI-assisted phase assessment system is working correctly.
