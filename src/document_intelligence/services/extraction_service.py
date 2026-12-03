from pathlib import Path

import pymupdf


class DocumentExtractionError(Exception):
    """Raised when document text extraction fails."""


class ExtractionService:
    """Extract text from supported document formats."""

    def extract_text(self, file_path: str | Path) -> str:
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")

        extension = path.suffix.lower()

        if extension == ".pdf":
            text = self._extract_pdf(path)
        elif extension == ".txt":
            text = self._extract_txt(path)
        else:
            raise DocumentExtractionError(
                f"Unsupported file format: {extension}"
            )

        if not text.strip():
            raise DocumentExtractionError(
                "The document contains no extractable text."
            )

        return text.strip()

    @staticmethod
    def _extract_pdf(path: Path) -> str:
        try:
            with pymupdf.open(path) as document:
                if document.needs_pass:
                    raise DocumentExtractionError(
                        "Password-protected PDFs are not supported."
                    )

                pages = [
                    page.get_text("text")
                    for page in document
                ]

                return "\n\n".join(pages)

        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise DocumentExtractionError(
                f"Could not extract text from PDF: {exc}"
            ) from exc

    @staticmethod
    def _extract_txt(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentExtractionError(
                "TXT file must use UTF-8 encoding."
            ) from exc
