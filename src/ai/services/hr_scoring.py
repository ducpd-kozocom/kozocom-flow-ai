# ============================================================
# src/ai/services/hr_scoring.py
# HR-Style Scoring Engine with Weighted Logic
# ============================================================

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScoringWeights:
    """Configurable scoring weights for HR evaluation."""
    skill_match: float = 0.40
    experience_relevance: float = 0.30
    role_similarity: float = 0.20
    stability_signals: float = 0.10


@dataclass
class ScoreBreakdown:
    """Detailed breakdown of candidate score."""
    skill_match_score: float = 0.0
    experience_score: float = 0.0
    role_similarity_score: float = 0.0
    stability_score: float = 0.0
    red_flag_penalty: float = 0.0
    final_score: float = 0.0
    
    # Details for explanation
    matched_required_skills: list[str] = field(default_factory=list)
    matched_nice_to_have_skills: list[str] = field(default_factory=list)
    missing_required_skills: list[str] = field(default_factory=list)
    red_flags: list[dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_match_score": round(self.skill_match_score, 2),
            "experience_score": round(self.experience_score, 2),
            "role_similarity_score": round(self.role_similarity_score, 2),
            "stability_score": round(self.stability_score, 2),
            "red_flag_penalty": round(self.red_flag_penalty, 2),
            "final_score": round(self.final_score, 2),
            "matched_required_skills": self.matched_required_skills,
            "matched_nice_to_have_skills": self.matched_nice_to_have_skills,
            "missing_required_skills": self.missing_required_skills,
            "red_flags": self.red_flags,
        }


class HRScoringEngine:
    """
    HR-style scoring engine that evaluates candidates against job requirements.
    
    Scoring Criteria:
    - Skill Match (40%): Coverage of required vs nice-to-have skills
    - Experience Relevance (30%): Years experience vs job requirements
    - Role Similarity (20%): Semantic similarity between past and target roles
    - Stability Signals (10%): Job duration and career progression analysis
    """
    
    def __init__(self, weights: ScoringWeights | None = None):
        self.weights = weights or ScoringWeights()
    
    def score_candidate(
        self,
        candidate: dict[str, Any],
        job_requirements: dict[str, Any],
        role_similarity_score: float = 0.0
    ) -> ScoreBreakdown:
        """
        Calculate comprehensive HR score for a candidate.
        
        Args:
            candidate: Candidate data with skills, experience, work_history
            job_requirements: Job description with required_skills, nice_to_have_skills, etc.
            role_similarity_score: Pre-calculated semantic similarity (0-1)
            
        Returns:
            ScoreBreakdown with detailed scoring components
        """
        breakdown = ScoreBreakdown()
        
        # 1. Skill Match Score (0-100)
        breakdown.skill_match_score = self._calculate_skill_match(
            candidate, job_requirements, breakdown
        )
        
        # 2. Experience Relevance Score (0-100)
        breakdown.experience_score = self._calculate_experience_score(
            candidate, job_requirements
        )
        
        # 3. Role Similarity Score (0-100)
        breakdown.role_similarity_score = role_similarity_score * 100
        
        # 4. Stability Signals Score (0-100)
        breakdown.stability_score = self._calculate_stability_score(
            candidate, breakdown
        )
        
        # 5. Calculate weighted score before penalties
        weighted_score = (
            breakdown.skill_match_score * self.weights.skill_match +
            breakdown.experience_score * self.weights.experience_relevance +
            breakdown.role_similarity_score * self.weights.role_similarity +
            breakdown.stability_score * self.weights.stability_signals
        )
        
        # 6. Apply red flag penalties
        breakdown.red_flag_penalty = sum(
            rf.get("penalty", 0) for rf in breakdown.red_flags
        )
        
        # Final score (clamped to 0-100)
        breakdown.final_score = max(0, min(100, weighted_score - breakdown.red_flag_penalty))
        
        return breakdown
    
    def _calculate_skill_match(
        self,
        candidate: dict[str, Any],
        job_requirements: dict[str, Any],
        breakdown: ScoreBreakdown
    ) -> float:
        """Calculate skill match score with required vs nice-to-have weighting."""
        candidate_skills = set(
            s.lower().strip() for s in (candidate.get("skills") or [])
        )
        required_skills = set(
            s.lower().strip() for s in (job_requirements.get("required_skills") or [])
        )
        nice_to_have_skills = set(
            s.lower().strip() for s in (job_requirements.get("nice_to_have_skills") or [])
        )
        
        # Find matches
        matched_required = candidate_skills & required_skills
        matched_nice = candidate_skills & nice_to_have_skills
        missing_required = required_skills - candidate_skills
        
        # Store for explanation
        breakdown.matched_required_skills = list(matched_required)
        breakdown.matched_nice_to_have_skills = list(matched_nice)
        breakdown.missing_required_skills = list(missing_required)
        
        # Calculate score: required skills worth 80%, nice-to-have worth 20%
        required_score = 0.0
        if required_skills:
            required_score = (len(matched_required) / len(required_skills)) * 80
        else:
            required_score = 80  # No required skills = full credit
        
        nice_score = 0.0
        if nice_to_have_skills:
            nice_score = (len(matched_nice) / len(nice_to_have_skills)) * 20
        
        return required_score + nice_score
    
    def _calculate_experience_score(
        self,
        candidate: dict[str, Any],
        job_requirements: dict[str, Any]
    ) -> float:
        """Calculate experience relevance score."""
        candidate_years = candidate.get("years_experience") or 0
        min_years = job_requirements.get("min_years_experience") or 0
        max_years = job_requirements.get("max_years_experience")
        
        if candidate_years < min_years:
            # Under-qualified: proportional score
            if min_years > 0:
                return (candidate_years / min_years) * 70
            return 70
        
        if max_years and candidate_years > max_years:
            # Potential overqualification penalty applied in stability
            return 85  # Still good but not perfect
        
        # Within range: full score
        return 100
    
    def _calculate_stability_score(
        self,
        candidate: dict[str, Any],
        breakdown: ScoreBreakdown
    ) -> float:
        """Calculate stability score based on work history patterns."""
        work_history = candidate.get("work_history") or []
        
        if not work_history:
            return 70  # No history = neutral score
        
        score = 100.0
        short_tenure_count = 0
        total_positions = len(work_history)
        
        for job in work_history:
            duration = job.get("duration_months") or 0
            
            # Red flag: job duration < 6 months
            if duration > 0 and duration < 6:
                short_tenure_count += 1
                breakdown.red_flags.append({
                    "type": "short_tenure",
                    "description": f"Short tenure at {job.get('company', 'Unknown')}: {duration} months",
                    "penalty": 5
                })
        
        # Red flag: frequent job changes (more than 50% of jobs < 1 year)
        if total_positions >= 3:
            short_jobs = sum(
                1 for j in work_history 
                if (j.get("duration_months") or 0) < 12
            )
            if short_jobs / total_positions > 0.5:
                breakdown.red_flags.append({
                    "type": "frequent_job_changes",
                    "description": f"Frequent job changes: {short_jobs}/{total_positions} positions < 1 year",
                    "penalty": 5
                })
        
        # Deduct points for short tenures (separate from penalties)
        stability_deduction = min(30, short_tenure_count * 10)
        
        return max(50, score - stability_deduction)
    
    def detect_skill_mismatch(
        self,
        candidate: dict[str, Any],
        job_requirements: dict[str, Any],
        breakdown: ScoreBreakdown
    ) -> None:
        """Detect critical skill mismatches."""
        required_skills = set(
            s.lower().strip() for s in (job_requirements.get("required_skills") or [])
        )
        if not required_skills:
            return
        
        # If missing more than 50% of required skills, it's a mismatch
        if len(breakdown.missing_required_skills) > len(required_skills) * 0.5:
            breakdown.red_flags.append({
                "type": "skill_mismatch",
                "description": f"Missing majority of required skills: {', '.join(breakdown.missing_required_skills)}",
                "penalty": 10
            })
    
    def detect_overqualification(
        self,
        candidate: dict[str, Any],
        job_requirements: dict[str, Any],
        breakdown: ScoreBreakdown
    ) -> None:
        """Detect potential overqualification."""
        candidate_years = candidate.get("years_experience") or 0
        max_years = job_requirements.get("max_years_experience")
        
        if max_years and candidate_years > max_years * 1.5:
            breakdown.red_flags.append({
                "type": "overqualification",
                "description": f"Significantly overqualified: {candidate_years} years (max: {max_years})",
                "penalty": 8
            })
