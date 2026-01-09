# ============================================================
# src/ai/services/pdf.py
# PDF Text Extraction Service
# ============================================================

from io import BytesIO
from typing import BinaryIO

from pypdf import PdfReader


class PDFExtractor:
    """Service for extracting text from PDF files."""

    def extract_text(self, file: BinaryIO | bytes) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            file: PDF file as bytes or file-like object
        
        Returns:
            Extracted text content
        """
        try:
            # Handle bytes input
            if isinstance(file, bytes):
                file = BytesIO(file)
            
            reader = PdfReader(file)
            text_parts = []
            
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            
            full_text = "\n\n".join(text_parts)
            return full_text.strip()
            
        except Exception as e:
            raise ValueError(f"Failed to extract text from PDF: {e}")

    def extract_texts(self, files: list[tuple[str, BinaryIO | bytes]]) -> list[dict]:
        """
        Extract text from multiple PDF files.
        
        Args:
            files: List of (filename, file_content) tuples
        
        Returns:
            List of {filename, text, success, error} dicts
        """
        results = []
        
        for filename, file_content in files:
            try:
                text = self.extract_text(file_content)
                results.append({
                    "filename": filename,
                    "text": text,
                    "success": True,
                    "error": None
                })
            except Exception as e:
                results.append({
                    "filename": filename,
                    "text": "",
                    "success": False,
                    "error": str(e)
                })
        
        return results


def extract_candidate_name(text: str, filename: str) -> str:
    """
    Try to extract candidate name from CV text.
    Falls back to filename if not found.
    """
    # Simple heuristic: first non-empty line is often the name
    lines = text.strip().split("\n")
    for line in lines[:5]:  # Check first 5 lines
        line = line.strip()
        # Skip common headers
        if line and len(line) < 50 and not any(x in line.lower() for x in [
            "resume", "cv", "curriculum", "contact", "email", "phone", "address"
        ]):
            return line
    
    # Fallback to filename without extension
    return filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
