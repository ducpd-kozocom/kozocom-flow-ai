# ============================================================
# src/ai/services/hr_scoring.py
# HR-Style Scoring Engine with Strict Domain Matching
# ============================================================

from dataclasses import dataclass, field
from typing import Any


# Domain/Industry skill categories for mismatch detection
DOMAIN_SKILL_CATEGORIES = {
    "tech": {
        "keywords": ["software", "developer", "engineer", "programming", "coding", "tech", "it", "data", "devops", "backend", "frontend", "fullstack", "mobile", "web"],
        "skills": ["python", "javascript", "java", "c++", "react", "nodejs", "sql", "aws", "docker", "kubernetes", "git", "api", "database", "cloud", "ai", "ml", "html", "css"]
    },
    "fitness": {
        "keywords": ["trainer", "fitness", "gym", "coach", "personal trainer", "sports", "athletic", "yoga", "pilates", "crossfit"],
        "skills": ["nutrition", "cpr", "first aid", "weight training", "cardio", "strength training", "flexibility", "body composition", "exercise science"]
    },
    "healthcare": {
        "keywords": ["nurse", "doctor", "medical", "healthcare", "hospital", "clinical", "patient", "pharmacy", "dental"],
        "skills": ["patient care", "medical records", "hipaa", "clinical", "diagnosis", "medication", "treatment", "vital signs"]
    },
    "finance": {
        "keywords": ["accountant", "finance", "banking", "financial", "investment", "trading", "audit", "tax"],
        "skills": ["accounting", "excel", "financial analysis", "bookkeeping", "budgeting", "forecasting", "gaap", "tax preparation"]
    },
    "marketing": {
        "keywords": ["marketing", "sales", "brand", "advertising", "digital marketing", "seo", "social media", "content"],
        "skills": ["seo", "google analytics", "facebook ads", "content marketing", "copywriting", "email marketing", "crm", "hubspot"]
    },
    "design": {
        "keywords": ["designer", "graphic", "ui", "ux", "creative", "art director", "visual"],
        "skills": ["figma", "photoshop", "illustrator", "sketch", "adobe", "ui design", "ux design", "wireframing", "prototyping"]
    }
}


@dataclass
class ScoringWeights:
    """Configurable scoring weights for HR evaluation."""
    skill_match: float = 0.35
    experience_relevance: float = 0.25
    role_similarity: float = 0.25
    domain_match: float = 0.15  # New: domain/industry matching


@dataclass
class ScoreBreakdown:
    """Detailed breakdown of candidate score."""
    skill_match_score: float = 0.0
    experience_score: float = 0.0
    role_similarity_score: float = 0.0
    domain_match_score: float = 0.0  # New
    stability_score: float = 0.0
    red_flag_penalty: float = 0.0
    final_score: float = 0.0
    recommendation: str = "not_recommended"  # New: clear recommendation
    
    # Details for explanation
    matched_required_skills: list[str] = field(default_factory=list)
    matched_nice_to_have_skills: list[str] = field(default_factory=list)
    missing_required_skills: list[str] = field(default_factory=list)
    job_domain: str = ""
    candidate_domain: str = ""
    red_flags: list[dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_match_score": round(self.skill_match_score, 2),
            "experience_score": round(self.experience_score, 2),
            "role_similarity_score": round(self.role_similarity_score, 2),
            "domain_match_score": round(self.domain_match_score, 2),
            "stability_score": round(self.stability_score, 2),
            "red_flag_penalty": round(self.red_flag_penalty, 2),
            "final_score": round(self.final_score, 2),
            "recommendation": self.recommendation,
            "matched_required_skills": self.matched_required_skills,
            "matched_nice_to_have_skills": self.matched_nice_to_have_skills,
            "missing_required_skills": self.missing_required_skills,
            "job_domain": self.job_domain,
            "candidate_domain": self.candidate_domain,
            "red_flags": self.red_flags,
        }


class HRScoringEngine:
    """
    HR-style scoring engine with strict domain matching.
    
    Scoring Criteria:
    - Skill Match (35%): Coverage of required vs nice-to-have skills
    - Experience Relevance (25%): Years experience vs job requirements
    - Role Similarity (25%): Semantic similarity between past and target roles
    - Domain Match (15%): Industry/domain alignment
    
    Red Flags trigger automatic score reductions.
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
        """
        breakdown = ScoreBreakdown()
        
        # 0. Detect domains first (for mismatch detection)
        job_title = job_requirements.get("title") or ""
        job_desc = job_requirements.get("description") or ""
        job_skills = job_requirements.get("required_skills") or []
        job_domain = self._detect_domain(f"{job_title} {job_desc}", job_skills)
        
        candidate_role = candidate.get("current_role") or ""
        candidate_summary = candidate.get("summary") or ""
        candidate_skills = candidate.get("skills") or []
        candidate_domain = self._detect_domain(f"{candidate_role} {candidate_summary}", candidate_skills)
        breakdown.job_domain = job_domain
        breakdown.candidate_domain = candidate_domain
        
        # 1. Domain Match Score - STRICT
        breakdown.domain_match_score = self._calculate_domain_match(
            job_domain, candidate_domain, breakdown
        )
        
        # 2. Skill Match Score (0-100)
        breakdown.skill_match_score = self._calculate_skill_match(
            candidate, job_requirements, breakdown
        )
        
        # 3. Experience Relevance Score (0-100)
        breakdown.experience_score = self._calculate_experience_score(
            candidate, job_requirements
        )
        
        # 4. Role Similarity Score (0-100)
        breakdown.role_similarity_score = role_similarity_score * 100
        
        # 5. Stability Signals Score (0-100)
        breakdown.stability_score = self._calculate_stability_score(
            candidate, breakdown
        )
        
        # 6. Detect additional red flags
        self._detect_skill_mismatch(candidate, job_requirements, breakdown)
        self._detect_overqualification(candidate, job_requirements, breakdown)
        self._detect_domain_mismatch(job_domain, candidate_domain, breakdown)
        
        # 7. Calculate weighted score before penalties
        weighted_score = (
            breakdown.skill_match_score * self.weights.skill_match +
            breakdown.experience_score * self.weights.experience_relevance +
            breakdown.role_similarity_score * self.weights.role_similarity +
            breakdown.domain_match_score * self.weights.domain_match
        )
        
        # 8. Apply red flag penalties
        breakdown.red_flag_penalty = sum(
            rf.get("penalty", 0) for rf in breakdown.red_flags
        )
        
        # Final score (clamped to 0-100)
        breakdown.final_score = max(0, min(100, weighted_score - breakdown.red_flag_penalty))
        
        # 9. Set recommendation based on score
        breakdown.recommendation = self._get_recommendation(breakdown.final_score, breakdown)
        
        return breakdown
    
    def _detect_domain(self, text: str, skills: list[str]) -> str:
        """Detect the domain/industry based on text and skills."""
        text_lower = text.lower()
        skills_lower = [s.lower() for s in skills]
        
        domain_scores = {}
        for domain, config in DOMAIN_SKILL_CATEGORIES.items():
            score = 0
            # Check keywords in text
            for keyword in config["keywords"]:
                if keyword in text_lower:
                    score += 2
            # Check domain skills
            for skill in config["skills"]:
                if skill in skills_lower or any(skill in s for s in skills_lower):
                    score += 1
            domain_scores[domain] = score
        
        # Return domain with highest score, or "general" if no clear match
        if domain_scores:
            best_domain = max(domain_scores, key=domain_scores.get)
            if domain_scores[best_domain] >= 3:
                return best_domain
        return "general"
    
    def _calculate_domain_match(
        self,
        job_domain: str,
        candidate_domain: str,
        breakdown: ScoreBreakdown
    ) -> float:
        """Calculate domain match score. Very strict for mismatches."""
        if job_domain == candidate_domain:
            return 100.0
        
        # Both are "general" - neutral
        if job_domain == "general" and candidate_domain == "general":
            return 70.0
        
        # One is general, one is specific - partial match
        if job_domain == "general" or candidate_domain == "general":
            return 50.0
        
        # Different specific domains - severe mismatch
        return 10.0  # Very low score for domain mismatch
    
    def _calculate_skill_match(
        self,
        candidate: dict[str, Any],
        job_requirements: dict[str, Any],
        breakdown: ScoreBreakdown
    ) -> float:
        """Calculate skill match score with strict required skill checking."""
        candidate_skills = set(
            s.lower().strip() for s in (candidate.get("skills") or [])
        )
        required_skills = set(
            s.lower().strip() for s in (job_requirements.get("required_skills") or [])
        )
        nice_to_have_skills = set(
            s.lower().strip() for s in (job_requirements.get("nice_to_have_skills") or [])
        )
        
        # Find matches (with fuzzy matching for partial skill names)
        matched_required = set()
        matched_nice = set()
        
        for req_skill in required_skills:
            for cand_skill in candidate_skills:
                if req_skill in cand_skill or cand_skill in req_skill:
                    matched_required.add(req_skill)
                    break
        
        for nice_skill in nice_to_have_skills:
            for cand_skill in candidate_skills:
                if nice_skill in cand_skill or cand_skill in nice_skill:
                    matched_nice.add(nice_skill)
                    break
        
        missing_required = required_skills - matched_required
        
        # Store for explanation
        breakdown.matched_required_skills = list(matched_required)
        breakdown.matched_nice_to_have_skills = list(matched_nice)
        breakdown.missing_required_skills = list(missing_required)
        
        # STRICT scoring: required skills are critical
        if not required_skills:
            # No required skills specified - lower confidence
            return 50.0  # Don't give full score without requirements
        
        required_match_ratio = len(matched_required) / len(required_skills)
        
        # If matching < 30% of required skills, score is very low
        if required_match_ratio < 0.30:
            return 20.0
        
        # If matching < 50% of required skills, score is low
        if required_match_ratio < 0.50:
            return 40.0
        
        # Calculate proportional score
        required_score = required_match_ratio * 80
        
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
            if min_years > 0:
                ratio = candidate_years / min_years
                # More aggressive penalty for under-experience
                if ratio < 0.5:
                    return 30.0
                return ratio * 70
            return 70
        
        if max_years and candidate_years > max_years:
            return 85
        
        return 100
    
    def _calculate_stability_score(
        self,
        candidate: dict[str, Any],
        breakdown: ScoreBreakdown
    ) -> float:
        """Calculate stability score based on work history patterns."""
        # Check for work history in different locations
        work_history = (
            candidate.get("work_history") or 
            candidate.get("experiences") or 
            []
        )
        
        if not work_history:
            return 60  # No history = lower neutral score
        
        score = 100.0
        short_tenure_count = 0
        total_positions = len(work_history)
        
        for job in work_history:
            duration = job.get("duration_months") or 0
            
            if duration > 0 and duration < 6:
                short_tenure_count += 1
                breakdown.red_flags.append({
                    "type": "short_tenure",
                    "description": f"Short tenure at {job.get('company', 'Unknown')}: {duration} months",
                    "penalty": 5
                })
        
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
        
        stability_deduction = min(30, short_tenure_count * 10)
        return max(50, score - stability_deduction)
    
    def _detect_skill_mismatch(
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
        missing_ratio = len(breakdown.missing_required_skills) / len(required_skills)
        if missing_ratio > 0.5:
            breakdown.red_flags.append({
                "type": "skill_mismatch",
                "description": f"Missing {int(missing_ratio*100)}% of required skills: {', '.join(breakdown.missing_required_skills[:5])}",
                "penalty": 15  # Increased penalty
            })
    
    def _detect_overqualification(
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
    
    def _detect_domain_mismatch(
        self,
        job_domain: str,
        candidate_domain: str,
        breakdown: ScoreBreakdown
    ) -> None:
        """Detect and flag domain/industry mismatch."""
        if (job_domain != "general" and 
            candidate_domain != "general" and 
            job_domain != candidate_domain):
            breakdown.red_flags.append({
                "type": "domain_mismatch",
                "description": f"Career domain mismatch: Job is '{job_domain}', candidate background is '{candidate_domain}'",
                "penalty": 20  # Severe penalty for domain mismatch
            })
    
    def _get_recommendation(self, score: float, breakdown: ScoreBreakdown) -> str:
        """Generate recommendation based on score and flags."""
        # Check for critical disqualifiers
        has_domain_mismatch = any(
            rf["type"] == "domain_mismatch" for rf in breakdown.red_flags
        )
        has_major_skill_gap = any(
            rf["type"] == "skill_mismatch" for rf in breakdown.red_flags
        )
        
        if has_domain_mismatch:
            return "not_recommended"
        
        if has_major_skill_gap and score < 60:
            return "not_recommended"
        
        if score >= 80:
            return "strongly_recommended"
        elif score >= 65:
            return "recommended"
        elif score >= 50:
            return "consider"
        else:
            return "not_recommended"
