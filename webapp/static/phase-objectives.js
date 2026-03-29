/**
 * Phase Objectives Configuration (Rich Schema)
 * Each phase: objective (primary_goal, success_criteria, failure_modes, grading_priority), key clips, findings
 * CTD explicitly centered on Critical View of Safety (CVS)
 * @module PhaseObjectives
 */

(function (global) {
    'use strict';

    const PHASE_OBJECTIVES = {
        Preparation: {
            phase_id: 'Preparation',
            phase_name: 'Preparation',
            objective: {
                primary_goal: 'Establish initial exposure, stable visualization, and safe conditions for subsequent dissection.',
                success_criteria: [
                    'Systematic trocar placement and adequate working space',
                    'Initial gallbladder exposure with stable camera view',
                    'Clear anatomical landmarks visible for orientation',
                    'No premature energy use before exposure'
                ],
                failure_modes: [
                    'Poor initial exposure hinders subsequent steps',
                    'Unstable camera or inadequate working space',
                    'Premature energy application before clear anatomy',
                    'Occluded or ambiguous view at phase end'
                ],
                grading_priority: ['exposure_initiation', 'visibility_stability', 'safety']
            },
            key_clip_types: ['first_exposure', 'visibility_setup', 'traction_initiation', 'danger_if_premature'],
            max_key_clips: 4,
            metrics: ['exposure_initiation', 'visibility_stability', 'safety'],
            findings: ['good_exposure_start', 'premature_energy', 'poor_initial_view'],
            recommendation_templates: {
                good: 'Systematic trocar placement and initial exposure established.',
                improve: 'Practice systematic trocar and camera placement; establish clear view before energy use.'
            }
        },
        CalotTriangleDissection: {
            phase_id: 'CalotTriangleDissection',
            phase_name: 'Calot Triangle Dissection',
            cvs_metrics: true,
            objective: {
                primary_goal: 'Safe progression toward and achievement of Critical View of Safety (CVS) before clipping. The hepatocystic triangle must be adequately cleared with reliable identification of only two structures (cystic duct, cystic artery) entering the gallbladder.',
                success_criteria: [
                    'Adequate clearance of hepatocystic triangle',
                    'Sufficient lower gallbladder separation from liver bed',
                    'Reliable appearance of only two structures entering the gallbladder (cystic duct and cystic artery)',
                    'Safe blunt dissection with minimal bleeding',
                    'No energy or clipping before CVS criteria are met'
                ],
                failure_modes: [
                    'Unsafe progression before reliable structural identification',
                    'Incomplete clearance of Calot triangle',
                    'Persistent ambiguous anatomy—cannot distinguish duct from artery',
                    'Bleeding or poor exposure obscuring safe assessment',
                    'Premature clipping without CVS',
                    'Dangerous proximity of energy source to critical structures under poor visibility'
                ],
                grading_priority: ['cvs_status', 'safety', 'exposure_quality', 'technical_control', 'progression']
            },
            key_clip_types: ['first_structure_exposure', 'cvs_progression', 'cvs_achieved', 'risk_moment', 'bleeding_event', 'stalled_dissection'],
            max_key_clips: 5,
            metrics: ['exposure_quality', 'technical_control', 'safety', 'cvs_status'],
            cvs_findings: [
                'cvs_achieved',
                'cvs_partial_clearance',
                'cystic_duct_clearly_seen',
                'cystic_artery_clearly_seen',
                'only_two_structures',
                'cvs_not_achieved_ambiguous_anatomy',
                'cvs_not_achieved_incomplete_clearance',
                'cvs_not_achieved_premature_progression',
                'unsafe_maneuver_near_structures',
                'bleeding_controlled',
                'bleeding_obscuring_assessment',
                'dissection_stalled',
                'good_exposure_progression'
            ],
            findings: ['cvs_achieved', 'cvs_partial', 'cvs_not_achieved', 'unsafe_maneuver', 'bleeding_controlled', 'dissection_stalled'],
            recommendation_templates: {
                cvs_achieved: 'CVS established appropriately. Continue safe dissection technique.',
                cvs_partial: 'Ensure cystic duct and artery are clearly identified before clipping. Complete hepatocystic triangle clearance.',
                cvs_not_achieved: 'Critical View of Safety not achieved. Do not clip until structures are clearly exposed. Practice blunt dissection and systematic clearance.'
            }
        },
        ClippingCutting: {
            phase_id: 'ClippingCutting',
            phase_name: 'Clipping and Cutting',
            objective: {
                primary_goal: 'Safely clip and cut cystic duct and artery only after CVS is established, with proper clip placement and controlled cutting.',
                success_criteria: [
                    'Clipping performed only after CVS confirmed',
                    'Clips applied at safe distance from CBD',
                    'Clean cut without unintended tissue injury',
                    'No significant bleeding after cut'
                ],
                failure_modes: [
                    'Premature clipping without CVS',
                    'Clips too close to CBD or common hepatic duct',
                    'Uncontrolled bleeding after cut',
                    'Incomplete or misplaced clips'
                ],
                grading_priority: ['pre_clip_visibility', 'safety', 'clip_placement']
            },
            key_clip_types: ['pre_clip_check', 'clip_application', 'cut_moment', 'bleeding_after_cut'],
            max_key_clips: 4,
            metrics: ['pre_clip_visibility', 'clip_placement', 'safety'],
            findings: ['proper_clip_sequence', 'premature_cut', 'bleeding_post_clip'],
            recommendation_templates: {
                good: 'Proper clip sequence and safe cutting.',
                improve: 'Verify CVS before clipping; apply clips at safe distance from CBD.'
            }
        },
        GallbladderDissection: {
            phase_id: 'GallbladderDissection',
            phase_name: 'Gallbladder Dissection',
            objective: {
                primary_goal: 'Maintain correct dissection plane between gallbladder and liver, with continuous progression and effective traction-counter-traction.',
                success_criteria: [
                    'Correct plane between gallbladder and liver bed',
                    'Continuous progression without repeated futile attempts',
                    'Effective traction-counter-traction coordination',
                    'Minimal bleeding or controlled hemostasis'
                ],
                failure_modes: [
                    'Wrong plane (liver or gallbladder perforation)',
                    'Stalled dissection with repeated ineffective attempts',
                    'Poor traction leading to tissue trauma',
                    'Significant bleeding obscuring field'
                ],
                grading_priority: ['plane_quality', 'traction_effectiveness', 'efficiency']
            },
            key_clip_types: ['plane_progression', 'traction_coordination', 'bleeding_onset', 'stalled_dissection'],
            max_key_clips: 4,
            metrics: ['plane_quality', 'traction_effectiveness', 'efficiency'],
            findings: ['correct_plane', 'wrong_plane', 'good_traction', 'repeated_attempts', 'bleeding'],
            recommendation_templates: {
                good: 'Correct plane and effective traction.',
                improve: 'Maintain correct dissection plane; use traction-counter-traction effectively.'
            }
        },
        GallbladderPackaging: {
            phase_id: 'GallbladderPackaging',
            phase_name: 'Gallbladder Packaging',
            objective: {
                primary_goal: 'Complete packaging of gallbladder without bile or fragment contamination, ensuring safe extraction.',
                success_criteria: [
                    'Intact bag deployment around specimen',
                    'No bile spillage during packaging',
                    'No fragment loss or contamination',
                    'Smooth extraction without port site trauma'
                ],
                failure_modes: [
                    'Bile leak during packaging',
                    'Bag perforation or incomplete enclosure',
                    'Fragment spillage',
                    'Traumatic extraction'
                ],
                grading_priority: ['packaging_quality', 'contamination_risk']
            },
            key_clip_types: ['packaging_moment', 'extraction_prep', 'contamination_risk'],
            max_key_clips: 3,
            metrics: ['packaging_quality', 'contamination_risk'],
            findings: ['complete_packaging', 'bile_leak', 'fragment_risk'],
            recommendation_templates: {
                good: 'Complete packaging without contamination.',
                improve: 'Ensure bag integrity; avoid bile spillage during extraction.'
            }
        },
        CleaningCoagulation: {
            phase_id: 'CleaningCoagulation',
            phase_name: 'Cleaning and Coagulation',
            objective: {
                primary_goal: 'Thorough hemostasis, clean field, and safe state before closure.',
                success_criteria: [
                    'Complete hemostasis achieved',
                    'No residual bleeding',
                    'Irrigated and inspected field',
                    'Safe to close'
                ],
                failure_modes: [
                    'Residual bleeding at closure',
                    'Incomplete hemostasis',
                    'Obscured field preventing adequate inspection'
                ],
                grading_priority: ['hemostasis_quality', 'field_cleanliness']
            },
            key_clip_types: ['hemostasis_moment', 'residual_bleeding', 'cleaning_complete'],
            max_key_clips: 4,
            metrics: ['hemostasis_quality', 'field_cleanliness'],
            findings: ['adequate_hemostasis', 'residual_bleeding', 'clean_field'],
            recommendation_templates: {
                good: 'Adequate hemostasis and clean field.',
                improve: 'Achieve complete hemostasis before closure; irrigate and inspect.'
            }
        },
        GallbladderRetraction: {
            phase_id: 'GallbladderRetraction',
            phase_name: 'Gallbladder Retraction',
            objective: {
                primary_goal: 'Stable traction with improved exposure, no additional risk from excessive force.',
                success_criteria: [
                    'Effective retraction improves exposure',
                    'Steady traction without tissue damage',
                    'No excessive force causing injury'
                ],
                failure_modes: [
                    'Ineffective traction with poor exposure',
                    'Excessive force causing tissue avulsion',
                    'Unstable retraction hindering dissection'
                ],
                grading_priority: ['retraction_effectiveness', 'exposure_contribution']
            },
            key_clip_types: ['retraction_moment', 'exposure_improvement', 'ineffective_pull'],
            max_key_clips: 3,
            metrics: ['retraction_effectiveness', 'exposure_contribution'],
            findings: ['good_retraction', 'ineffective_traction', 'additional_risk'],
            recommendation_templates: {
                good: 'Effective traction for exposure.',
                improve: 'Use steady traction to improve exposure; avoid excessive force.'
            }
        }
    };

    function getPhaseObjective(phaseId) {
        const key = phaseId === 'preparation' ? 'Preparation' : phaseId;
        return PHASE_OBJECTIVES[key] || PHASE_OBJECTIVES.Preparation;
    }

    function getObjectiveDescription(phaseId) {
        const obj = getPhaseObjective(phaseId);
        const o = obj?.objective;
        if (o && typeof o === 'object') return o.primary_goal || obj.objective;
        return obj?.objective || '';
    }

    function getClipRolesForPhase(phaseId) {
        const obj = getPhaseObjective(phaseId);
        return obj?.key_clip_types || ['best_exposure', 'risk_moment', 'meaningful_progress', 'result_state'];
    }

    function getMaxKeyClips(phaseId) {
        const obj = getPhaseObjective(phaseId);
        return obj?.max_key_clips ?? 5;
    }

    function getGradingPriority(phaseId) {
        const obj = getPhaseObjective(phaseId);
        const o = obj?.objective;
        if (o && Array.isArray(o.grading_priority)) return o.grading_priority;
        return obj?.metrics || [];
    }

    global.PhaseObjectives = {
        PHASE_OBJECTIVES,
        getPhaseObjective,
        getObjectiveDescription,
        getClipRolesForPhase,
        getMaxKeyClips,
        getGradingPriority
    };
})(typeof window !== 'undefined' ? window : globalThis);
