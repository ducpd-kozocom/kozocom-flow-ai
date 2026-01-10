# ============================================================
# src/ai/services/csv_filter.py
# CSV Filtering Service for HR-Style Candidate Ranking
# ============================================================

import csv
import io
from typing import Any

from src.ai.services.hr_scoring import HRScoringEngine, ScoringWeights, ScoreBreakdown
from src.ai.services.explanation_generator import ExplanationGenerator


class CSVFilterService:
    """
    Service for filtering candidates against job requirements
    and generating ranked CSV exports.
    """
    
    def __init__(
        self,
        weights: ScoringWeights | None = None,
        embedder: Any | None = None
    ):
        self.scoring_engine = HRScoringEngine(weights)
        self.embedder = embedder
        self.explanation_generator = ExplanationGenerator()
    
    async def filter_candidates(
        self,
        candidates: list[dict[str, Any]],
        job_requirements: dict[str, Any],
        min_score: float = 0.0,
        include_explanations: bool = True
    ) -> list[dict[str, Any]]:
        """
        Filter and score candidates against job requirements.
        
        Args:
            candidates: List of candidate dictionaries
            job_requirements: Job description with requirements
            min_score: Minimum score threshold (0-100)
            include_explanations: Whether to include detailed explanations
            
        Returns:
            List of scored candidates, sorted by score descending
        """
        job_title = job_requirements.get("title", "Target Position")
        results = []
        
        for candidate in candidates:
            # Calculate role similarity if embedder is available
            role_similarity = 0.0
            if self.embedder and candidate.get("current_role"):
                role_similarity = await self._calculate_role_similarity(
                    candidate.get("current_role", ""),
                    candidate.get("work_history", []),
                    job_title
                )
            
            # Score the candidate
            breakdown = self.scoring_engine.score_candidate(
                candidate, job_requirements, role_similarity
            )
            
            # Apply additional red flag checks
            self.scoring_engine.detect_skill_mismatch(
                candidate, job_requirements, breakdown
            )
            self.scoring_engine.detect_overqualification(
                candidate, job_requirements, breakdown
            )
            
            # Recalculate final score after additional penalties
            breakdown.red_flag_penalty = sum(
                rf.get("penalty", 0) for rf in breakdown.red_flags
            )
            weighted_score = (
                breakdown.skill_match_score * self.scoring_engine.weights.skill_match +
                breakdown.experience_score * self.scoring_engine.weights.experience_relevance +
                breakdown.role_similarity_score * self.scoring_engine.weights.role_similarity +
                breakdown.stability_score * self.scoring_engine.weights.stability_signals
            )
            breakdown.final_score = max(0, min(100, weighted_score - breakdown.red_flag_penalty))
            
            # Skip if below threshold
            if breakdown.final_score < min_score:
                continue
            
            result = {
                "candidate": candidate,
                "score_breakdown": breakdown,
                "final_score": breakdown.final_score,
            }
            
            if include_explanations:
                result["explanation"] = ExplanationGenerator.generate_explanation(
                    candidate.get("name", "Unknown"),
                    job_title,
                    breakdown
                )
            
            results.append(result)
        
        # Sort by final score descending
        results.sort(key=lambda x: x["final_score"], reverse=True)
        
        return results
    
    async def _calculate_role_similarity(
        self,
        current_role: str,
        work_history: list[dict],
        target_role: str
    ) -> float:
        """Calculate semantic similarity between candidate roles and target role."""
        if not self.embedder:
            return 0.5  # Default neutral score
        
        try:
            # Combine current and past roles for embedding
            roles = [current_role]
            for job in work_history[:3]:  # Top 3 most recent
                if job.get("role"):
                    roles.append(job["role"])
            
            candidate_text = " | ".join(roles)
            
            # Get embeddings
            candidate_embedding = await self.embedder.embed_text(candidate_text)
            target_embedding = await self.embedder.embed_text(target_role)
            
            # Calculate cosine similarity
            similarity = self._cosine_similarity(candidate_embedding, target_embedding)
            return max(0, min(1, similarity))
        except Exception:
            return 0.5
    
    @staticmethod
    def _cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def generate_csv(
        self,
        results: list[dict[str, Any]],
        job_title: str
    ) -> str:
        """
        Generate CSV content from filtered results.
        
        Returns:
            CSV content as a string
        """
        if not results:
            return ""
        
        output = io.StringIO()
        
        # Define columns
        fieldnames = [
            "Rank",
            "Candidate Name",
            "Email",
            "Phone",
            "Current Role",
            "Years Experience",
            "Target Position",
            "Final Score",
            "Recommendation",
            "Skill Match Score",
            "Experience Score",
            "Role Similarity Score",
            "Stability Score",
            "Red Flag Penalties",
            "Matched Required Skills",
            "Missing Required Skills",
            "Matched Nice-To-Have",
            "Red Flags",
        ]
        
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        
        for rank, result in enumerate(results, 1):
            candidate = result["candidate"]
            breakdown = result["score_breakdown"]
            
            row = ExplanationGenerator.generate_csv_row(candidate, job_title, breakdown)
            row["Rank"] = rank
            writer.writerow(row)
        
        return output.getvalue()
    
    def score_single_candidate(
        self,
        candidate: dict[str, Any],
        job_requirements: dict[str, Any]
    ) -> ScoreBreakdown:
        """Score a single candidate without async operations."""
        breakdown = self.scoring_engine.score_candidate(
            candidate, job_requirements, role_similarity_score=0.5
        )
        
        self.scoring_engine.detect_skill_mismatch(
            candidate, job_requirements, breakdown
        )
        self.scoring_engine.detect_overqualification(
            candidate, job_requirements, breakdown
        )
        
        # Recalculate final score
        breakdown.red_flag_penalty = sum(
            rf.get("penalty", 0) for rf in breakdown.red_flags
        )
        weighted_score = (
            breakdown.skill_match_score * self.scoring_engine.weights.skill_match +
            breakdown.experience_score * self.scoring_engine.weights.experience_relevance +
            breakdown.role_similarity_score * self.scoring_engine.weights.role_similarity +
            breakdown.stability_score * self.scoring_engine.weights.stability_signals
        )
        breakdown.final_score = max(0, min(100, weighted_score - breakdown.red_flag_penalty))
        
        return breakdown
