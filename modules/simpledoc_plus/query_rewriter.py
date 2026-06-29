"""
Query Rewriter: generates focused search queries from verifier feedback.

Key difference from CAAR's generate_subqueries():
- Outputs short SEARCH TERMS (2-8 words), not natural language questions
- Uses missing_info from FeedbackVerifier as concrete guidance
- Excludes terms found in already-searched pages to reduce overlap
"""

from __future__ import annotations

import json
import re
from typing import Any

from modules.simpledoc_plus.verifier import STOPWORDS, _tokenize


class QueryRewriter:
    """Generate focused search queries targeting missing information."""

    def __init__(self, args) -> None:
        self.llm_client = None  # set via set_client()
        self.model_name = str(
            getattr(args, "fb_rewriter_model", None)
            or getattr(args, "retrieval_model", "zcjgpt3")
        )
        self.prompt_file = str(
            getattr(args, "fb_rewriter_prompt_file", "prompts/query_rewriter_prompt.txt")
        )
        self.max_queries = int(getattr(args, "fb_max_subqueries", 3))
        self.timeout = float(getattr(args, "retrieval_timeout", 60.0))

    def set_client(self, client) -> None:
        self.llm_client = client

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rewrite(
        self,
        original_question: str,
        missing_info: str,
        failed_pages: list[int],
        page_summaries: dict[Any, Any] | None = None,
        all_accumulated_pages: list[int] | None = None,
    ) -> list[str]:
        """Generate 1-3 focused search queries from missing info feedback.

        Args:
            original_question: The user's original question.
            missing_info: FeedbackVerifier's missing_info string.
            failed_pages: Pages already searched in the current round.
            page_summaries: Full page summary dict (for context extraction).
            all_accumulated_pages: All pages seen across rounds (to avoid).

        Returns:
            List of focused query strings (max 3, may be empty).
        """
        missing_info = str(missing_info or "").strip()
        if not missing_info:
            return self._fallback_queries(original_question, "")

        # Collect terms to avoid (from already-searched pages)
        avoid_terms = self._extract_terms_from_pages(
            failed_pages, all_accumulated_pages, page_summaries
        )

        # LLM-based rewriting
        if self.llm_client is not None:
            queries = self._llm_rewrite(
                original_question, missing_info, failed_pages,
                avoid_terms, page_summaries,
            )
            if queries:
                return queries[: self.max_queries]

        # Fallback
        return self._fallback_queries(original_question, missing_info)

    # ------------------------------------------------------------------
    # LLM-based rewriting
    # ------------------------------------------------------------------

    def _llm_rewrite(
        self,
        original_question: str,
        missing_info: str,
        failed_pages: list[int],
        avoid_terms: set[str],
        page_summaries: dict[Any, Any] | None,
    ) -> list[str]:
        """Call the LLM to generate focused queries."""
        prompt = self._build_prompt(
            original_question, missing_info, failed_pages, avoid_terms, page_summaries,
        )

        try:
            create_kwargs: dict[str, Any] = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 512,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
            if self.timeout is not None:
                create_kwargs["timeout"] = self.timeout

            response = self.llm_client.create(**create_kwargs)
            content = response.choices[0].message.content
        except Exception as exc:
            print(f"  [QueryRewriter] LLM call failed: {exc}")
            return []

        if not content:
            return []

        # Strip "Thinking Process:" prefix (zcjgpt3 is a reasoning model)
        content = self._strip_thinking(content)

        return self._parse_response(content)

    def _build_prompt(
        self,
        original_question: str,
        missing_info: str,
        failed_pages: list[int],
        avoid_terms: set[str],
        page_summaries: dict[Any, Any] | None,
    ) -> str:
        """Build the rewrite prompt."""
        try:
            with open(self.prompt_file, "r", encoding="utf-8") as f:
                template = f.read()
        except FileNotFoundError:
            template = self._default_prompt_template()

        # Format failed pages context
        failed_lines = []
        if failed_pages:
            failed_lines.append(f"Pages searched this round: {failed_pages}")
        if avoid_terms:
            failed_lines.append(
                f"Terms already found in searched pages (AVOID these): "
                f"{', '.join(sorted(avoid_terms)[:30])}"
            )
        failed_context = "\n".join(failed_lines) if failed_lines else "(no pages searched yet)"

        return template.format(
            ORIGINAL_QUESTION=original_question,
            MISSING_INFO=missing_info,
            FAILED_PAGES_CONTEXT=failed_context,
        )

    @staticmethod
    def _strip_thinking(text: str) -> str:
        """Remove reasoning/thinking blocks that some LLMs prepend."""
        json_start = text.rfind('\n{')
        if json_start >= 0:
            candidate = text[json_start + 1:]
            if candidate.strip().startswith('{'):
                return candidate.strip()
        import re
        text = re.sub(r'^Thinking Process:.*?(?=\n\{|\Z)', '', text, flags=re.DOTALL)
        return text.strip()

    def _parse_response(self, raw_text: str) -> list[str]:
        """Parse the LLM's JSON response."""
        text = raw_text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*\n?", "", text)
            text = re.sub(r"\n?```\s*$", "", text)

        try:
            parsed = json.loads(text)
            queries = parsed.get("focused_queries", [])
            return [str(q).strip() for q in queries if str(q).strip()]
        except json.JSONDecodeError:
            return []

    # ------------------------------------------------------------------
    # Term extraction for overlap avoidance
    # ------------------------------------------------------------------

    def _extract_terms_from_pages(
        self,
        failed_pages: list[int],
        all_accumulated: list[int] | None,
        page_summaries: dict[Any, Any] | None,
    ) -> set[str]:
        """Extract key terms from already-searched pages to avoid in new queries."""
        terms: set[str] = set()
        pages_to_check = list(failed_pages or [])
        if all_accumulated:
            for p in all_accumulated:
                if p not in pages_to_check:
                    pages_to_check.append(p)

        if not page_summaries:
            return terms

        for p in pages_to_check[:20]:  # cap to avoid over-filtering
            try:
                pkey = str(int(p))
            except (ValueError, TypeError):
                pkey = str(p)

            val = page_summaries.get(pkey, page_summaries.get(p, ""))
            if isinstance(val, dict):
                text = str(val.get("summary", ""))
            else:
                text = str(val or "")

            tokens = _tokenize(text)
            # Keep longer, distinctive terms (>= 4 chars — proper nouns, technical terms)
            for t in tokens:
                if len(t) >= 4 and t not in STOPWORDS:
                    terms.add(t)

        return terms

    # ------------------------------------------------------------------
    # Fallback queries
    # ------------------------------------------------------------------

    def _fallback_queries(self, question: str, missing_info: str) -> list[str]:
        """Rule-based query generation when LLM is unavailable."""
        queries = []

        # Extract entities (capitalized phrases) from missing_info and question
        entities = set()
        for text in [missing_info, question]:
            for m in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text):
                entities.add(m.lower().strip())
            for m in re.findall(r"\b[A-Z]{2,}\b", text):
                entities.add(m.lower().strip())

        # Extract numbers and dates
        numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", missing_info + " " + question))

        # Extract meaningful keywords (not stopwords, >= 4 chars)
        all_text = f"{question} {missing_info}"
        tokens = _tokenize(all_text)
        keywords = []
        seen = set()
        for t in tokens:
            if len(t) >= 4 and t not in STOPWORDS and t not in seen:
                seen.add(t)
                keywords.append(t)

        # Query 1: main entities + numbers
        parts = list(entities)[:3] + list(numbers)[:2]
        if parts:
            queries.append(" ".join(parts))

        # Query 2: keywords chunked
        if keywords:
            for i in range(0, min(len(keywords), 9), 3):
                chunk = " ".join(keywords[i:i + 3])
                if len(chunk) > 8:
                    queries.append(chunk)

        # Query 3: original question as-is (trimmed)
        q = question.strip()
        if len(q) > 40:
            # Use first meaningful sentence
            q = re.sub(r"[?.!].*", "", q)
        queries.append(q)

        # Deduplicate and filter
        result = []
        seen_q = set()
        for q in queries:
            q = q.strip()
            if q and len(q) >= 5 and q not in seen_q:
                seen_q.add(q)
                result.append(q)

        return result[: self.max_queries]

    # ------------------------------------------------------------------
    # Default prompt
    # ------------------------------------------------------------------

    @staticmethod
    def _default_prompt_template() -> str:
        return """Generate focused search queries for document retrieval.

Original question: {ORIGINAL_QUESTION}
Missing information: {MISSING_INFO}
Context about already-searched pages: {FAILED_PAGES_CONTEXT}

Generate 1-3 short, specific search queries (2-8 words each).
Return JSON: {{"focused_queries": ["query1", "query2"]}}"""
