# ============================================================
# src/ai/services/explanation_generator.py
# Human-Readable Explanation Generator for HR Scores
# ============================================================

from typing import Any

from src.ai.services.hr_scoring import ScoreBreakdown


class ExplanationGenerator:
    """Generate human-readable explanations for HR scoring decisions."""
    
    @staticmethod
    def generate_recommendation(score: float) -> str:
        """Generate recommendation category based on score."""
        if score >= 80:
            return "Strong Match"
        elif score >= 65:
            return "Good Fit"
        elif score >= 50:
            return "Potential"
        else:
            return "Not Recommended"
    
    @staticmethod
    def generate_explanation(
        candidate_name: str,
        job_title: str,
        breakdown: ScoreBreakdown
    ) -> dict[str, Any]:
        """
        Generate comprehensive explanation for a candidate's score.
        
        Returns:
            Dictionary with summary, strengths, concerns, and detailed breakdown
        """
        recommendation = ExplanationGenerator.generate_recommendation(breakdown.final_score)
        
        # Build strengths list
        strengths = []
        if breakdown.skill_match_score >= 70:
            if breakdown.matched_required_skills:
                strengths.append(
                    f"Strong skill match: {', '.join(breakdown.matched_required_skills[:5])}"
                )
        if breakdown.experience_score >= 80:
            strengths.append("Experience level meets requirements")
        if breakdown.role_similarity_score >= 70:
            strengths.append("Previous roles align well with target position")
        if breakdown.stability_score >= 80:
            strengths.append("Good career stability and progression")
        if breakdown.matched_nice_to_have_skills:
            strengths.append(
                f"Bonus skills: {', '.join(breakdown.matched_nice_to_have_skills[:3])}"
            )
        
        # Build concerns list
        concerns = []
        if breakdown.missing_required_skills:
            concerns.append(
                f"Missing required skills: {', '.join(breakdown.missing_required_skills[:5])}"
            )
        if breakdown.experience_score < 70:
            concerns.append("Experience may be insufficient for the role")
        if breakdown.stability_score < 70:
            concerns.append("Career stability concerns based on work history")
        
        # Add red flag descriptions
        for rf in breakdown.red_flags:
            concerns.append(f"⚠️ {rf['description']}")
        
        # Generate summary
        summary = ExplanationGenerator._generate_summary(
            candidate_name, job_title, recommendation, breakdown
        )
        
        return {
            "candidate_name": candidate_name,
            "job_title": job_title,
            "recommendation": recommendation,
            "final_score": round(breakdown.final_score, 1),
            "summary": summary,
            "strengths": strengths,
            "concerns": concerns,
            "score_breakdown": {
                "skill_match": f"{breakdown.skill_match_score:.1f}/100 (40% weight)",
                "experience": f"{breakdown.experience_score:.1f}/100 (30% weight)",
                "role_similarity": f"{breakdown.role_similarity_score:.1f}/100 (20% weight)",
                "stability": f"{breakdown.stability_score:.1f}/100 (10% weight)",
                "penalties_applied": f"-{breakdown.red_flag_penalty:.1f} points",
            }
        }
    
    @staticmethod
    def _generate_summary(
        candidate_name: str,
        job_title: str,
        recommendation: str,
        breakdown: ScoreBreakdown
    ) -> str:
        """Generate a brief summary paragraph."""
        if recommendation == "Strong Match":
            return (
                f"{candidate_name} is a strong match for the {job_title} position. "
                f"The candidate demonstrates excellent skill alignment and appropriate "
                f"experience level with a stable career history."
            )
        elif recommendation == "Good Fit":
            return (
                f"{candidate_name} is a good fit for the {job_title} position. "
                f"While there may be minor gaps, the overall profile shows strong potential."
            )
        elif recommendation == "Potential":
            issues = []
            if breakdown.missing_required_skills:
                issues.append("skill gaps")
            if breakdown.stability_score < 70:
                issues.append("stability concerns")
            if breakdown.experience_score < 70:
                issues.append("experience level")
            issue_text = " and ".join(issues) if issues else "some areas"
            return (
                f"{candidate_name} shows potential for the {job_title} position but has "
                f"{issue_text} that may need consideration."
            )
        else:
            return (
                f"{candidate_name} may not be the best fit for the {job_title} position "
                f"based on the current requirements. Consider for alternative roles."
            )
    
    @staticmethod
    def generate_csv_row(
        candidate: dict[str, Any],
        job_title: str,
        breakdown: ScoreBreakdown
    ) -> dict[str, Any]:
        """Generate a flattened row for CSV export."""
        recommendation = ExplanationGenerator.generate_recommendation(breakdown.final_score)
        
        return {
            "Candidate Name": candidate.get("name", "Unknown"),
            "Email": candidate.get("email", ""),
            "Phone": candidate.get("phone", ""),
            "Current Role": candidate.get("current_role", ""),
            "Years Experience": candidate.get("years_experience", ""),
            "Target Position": job_title,
            "Final Score": round(breakdown.final_score, 1),
            "Recommendation": recommendation,
            "Skill Match Score": round(breakdown.skill_match_score, 1),
            "Experience Score": round(breakdown.experience_score, 1),
            "Role Similarity Score": round(breakdown.role_similarity_score, 1),
            "Stability Score": round(breakdown.stability_score, 1),
            "Red Flag Penalties": round(breakdown.red_flag_penalty, 1),
            "Matched Required Skills": ", ".join(breakdown.matched_required_skills),
            "Missing Required Skills": ", ".join(breakdown.missing_required_skills),
            "Matched Nice-To-Have": ", ".join(breakdown.matched_nice_to_have_skills),
            "Red Flags": "; ".join(rf["description"] for rf in breakdown.red_flags),
        }
