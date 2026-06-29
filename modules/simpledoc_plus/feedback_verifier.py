"""
Feedback Verifier: LLM-driven structured feedback for QA answer quality.

Unlike PostHocVerifier (keyword-overlap based), this verifier uses a text LLM
(zcjgpt3) to semantically judge whether the evidence supports the answer, and
if not, outputs structured feedback: what's missing, which pages might help.
"""

from __future__ import annotations

import json
import re
from typing import Any

from modules.simpledoc_plus.verifier import (
    PostHocVerifier,
    _normalize_pages,
    _to_page_scores,
    _to_page_summaries,
)


class FeedbackVerifier:
    """LLM-based verifier that produces structured feedback JSON.

    Output schema:
        {
            "status": "Success" | "Retry" | "Fail",
            "confidence": float (0.0-1.0),
            "missing_info": str (specific missing info for Retry),
            "potential_pages": [int] (pages that might help),
            "reasoning": str (1-3 sentence explanation)
        }
    """

    def __init__(self, args) -> None:
        self.enabled = bool(getattr(args, "enable_verifier", True))
        self.llm_client = None  # set via set_client()
        self.model_name = str(
            getattr(args, "fb_verifier_model", None)
            or getattr(args, "retrieval_model", "zcjgpt3")
        )
        self.prompt_file = str(
            getattr(args, "fb_verifier_prompt_file", "prompts/feedback_verifier_prompt.txt")
        )
        self.max_retry = int(getattr(args, "fb_max_iter", 2))
        self.timeout = float(getattr(args, "retrieval_timeout", 60.0))
        self.temperature = 0.2
        # Number exemption gate
        self.enable_number_exemption = bool(getattr(args, "fb_number_exemption", False))
        # Fallback to rule-based PostHocVerifier when LLM is unavailable
        self._fallback_verifier = PostHocVerifier(args)
        # Stats
        self.exemption_count = 0

    def set_client(self, client) -> None:
        """Set the LLM client (zcjgpt3). Called after init by the pipeline."""
        self.llm_client = client

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def verify(
        self,
        question: str,
        candidate_answer: str,
        qa_response_type: str = "answer",
        qa_input_pages: list[Any] | None = None,
        page_summaries: dict[Any, Any] | None = None,
        document_summary: str = "",
        failed_pages_per_round: list[list[int]] | None = None,
    ) -> dict[str, Any]:
        """Main entry point: evaluate QA answer and return structured feedback.

        Returns a dict matching the FeedbackResult schema.
        """
        answer_text = str(candidate_answer or "").strip()
        response_type = str(qa_response_type or "").lower()
        pages = _normalize_pages(qa_input_pages)
        summary_map = _to_page_summaries(page_summaries)

        # If verifier is disabled, always return Success
        if not self.enabled:
            return {
                "status": "Success",
                "confidence": 1.0,
                "missing_info": "",
                "potential_pages": [],
                "reasoning": "Verifier disabled — accepting answer as-is.",
            }

        # Quick rule-based pre-check for obvious cases
        quick = self._quick_check(answer_text, response_type, pages, failed_pages_per_round)
        if quick is not None:
            return self._apply_number_exemption(quick, answer_text, pages, summary_map)

        # LLM-based verification
        if self.llm_client is not None:
            result = self._llm_verify(
                question, answer_text, response_type, pages,
                summary_map, document_summary, failed_pages_per_round,
            )
            if result is not None:
                return self._apply_number_exemption(result, answer_text, pages, summary_map)

        # Fallback: rule-based heuristic
        result = self._rule_verify(
            question, answer_text, response_type, pages,
            summary_map, document_summary,
        )
        return self._apply_number_exemption(result, answer_text, pages, summary_map)

    def should_continue(self, result: dict, iteration: int) -> bool:
        """Decide whether the feedback loop should continue."""
        status = str(result.get("status", "Success"))
        if status == "Success" or status == "Fail":
            return False
        if iteration >= self.max_retry:
            return False
        return True

    # ------------------------------------------------------------------
    # Number exemption gate
    # ------------------------------------------------------------------

    def _should_exempt_from_retry(
        self, answer: str, pages: list[int], summary_map: dict
    ) -> bool:
        """If answer contains a number found in any retrieved page's text → exempt."""
        numbers = re.findall(r'\b\d+\.?\d*\b', answer)
        if not numbers:
            return False

        for num in numbers:
            for p in pages:
                page_text = str(summary_map.get(p, summary_map.get(str(p), "")))
                if num in page_text:
                    return True

        return False

    def _apply_number_exemption(
        self, result: dict, answer_text: str, pages: list[int], summary_map: dict
    ) -> dict:
        """If enabled and result is Retry, check number exemption before returning."""
        if not self.enable_number_exemption:
            return result
        if result.get("status") != "Retry":
            return result
        if self._should_exempt_from_retry(answer_text, pages, summary_map):
            self.exemption_count += 1
            return {
                "status": "Success",
                "confidence": 0.85,
                "missing_info": "",
                "potential_pages": [],
                "reasoning": (result.get("reasoning", "") or "") + " [Number exemption: answer number found in page text, overrode Retry → Success]",
                "number_exemption": True,
            }
        return result

    # ------------------------------------------------------------------
    # Quick pre-checks
    # ------------------------------------------------------------------

    def _quick_check(
        self, answer_text: str, response_type: str, pages: list[int],
        failed_pages_per_round: list[list[int]] | None = None,
    ) -> dict | None:
        """Return a result for obvious cases, or None to proceed to full check."""
        prior_rounds = len(failed_pages_per_round or [])
        # No pages at all → Fail
        if not pages:
            return {
                "status": "Fail",
                "confidence": 0.95,
                "missing_info": "",
                "potential_pages": [],
                "reasoning": "No pages were provided to the VLM.",
            }
        # VLM explicitly abstained or returned no response
        if response_type in ("not_answerable", "no_pages", "no_response"):
            # After multiple rounds with different pages, mark as Fail
            if prior_rounds >= 2:
                prior_pages = set()
                for rnd in failed_pages_per_round[:-1]:  # exclude current round
                    prior_pages.update(rnd)
                current_pages = set(pages)
                if not current_pages.issubset(prior_pages):
                    return {
                        "status": "Fail",
                        "confidence": 0.85,
                        "missing_info": f"VLM could not answer after {prior_rounds} retrieval rounds with different pages.",
                        "potential_pages": [],
                        "reasoning": f"VLM returned '{response_type}' across multiple rounds despite different evidence pages. The document likely does not contain this information.",
                    }
            return {
                "status": "Retry",
                "confidence": 0.3,
                "missing_info": "VLM could not produce an answer from the provided pages. Need more relevant evidence pages.",
                "potential_pages": [],
                "reasoning": f"VLM returned response type '{response_type}'. Different or additional pages may help.",
            }
        # Empty answer → Retry
        if not answer_text or len(answer_text) < 5:
            return {
                "status": "Retry",
                "confidence": 0.2,
                "missing_info": "VLM produced an empty or near-empty answer. The retrieved pages likely lack relevant content.",
                "potential_pages": [],
                "reasoning": "Answer is too short to be meaningful.",
            }
        return None

    # ------------------------------------------------------------------
    # LLM-based verification
    # ------------------------------------------------------------------

    def _llm_verify(
        self,
        question: str,
        answer_text: str,
        response_type: str,
        pages: list[int],
        summary_map: dict[int, str],
        document_summary: str,
        failed_pages_per_round: list[list[int]] | None,
    ) -> dict | None:
        """Call the LLM to verify the answer. Returns None on failure."""
        prompt = self._build_prompt(
            question, answer_text, response_type, pages,
            summary_map, document_summary, failed_pages_per_round,
        )

        try:
            create_kwargs: dict[str, Any] = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": 1024,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
            if self.timeout is not None:
                create_kwargs["timeout"] = self.timeout

            response = self.llm_client.create(**create_kwargs)
            content = response.choices[0].message.content
        except Exception as exc:
            print(f"  [FeedbackVerifier] LLM call failed: {exc}")
            return None

        if not content:
            return None

        # Strip "Thinking Process:" prefix (zcjgpt3 is a reasoning model)
        content = self._strip_thinking(content)

        return self._parse_response(content, pages)

    @staticmethod
    def _strip_thinking(text: str) -> str:
        """Remove reasoning/thinking blocks that some LLMs prepend."""
        # Pattern: "Thinking Process:\n\n1. ..." before the actual JSON
        # Look for the last occurrence of a JSON object in the text
        # Find all {...} candidates and use the last one (most likely the answer)
        json_start = text.rfind('\n{')
        if json_start >= 0:
            candidate = text[json_start + 1:]
            # Verify it looks like JSON
            if candidate.strip().startswith('{'):
                return candidate.strip()
        # Alternative: strip known thinking markers
        import re
        # Remove "Thinking Process:" block (common in zcjgpt3)
        text = re.sub(r'^Thinking Process:.*?(?=\n\{|\Z)', '', text, flags=re.DOTALL)
        return text.strip()

    def _build_prompt(
        self,
        question: str,
        answer_text: str,
        response_type: str,
        pages: list[int],
        summary_map: dict[int, str],
        document_summary: str,
        failed_pages_per_round: list[list[int]] | None,
    ) -> str:
        """Build the verification prompt."""
        try:
            with open(self.prompt_file, "r", encoding="utf-8") as f:
                template = f.read()
        except FileNotFoundError:
            template = self._default_prompt_template()

        # Format page summaries
        page_lines = []
        for p in pages:
            summary = summary_map.get(p, "")
            if summary:
                page_lines.append(f"Page {p}: {summary}")
        page_text = "\n".join(page_lines) if page_lines else "(no page summaries available)"

        # Format previously failed pages
        if failed_pages_per_round and any(failed_pages_per_round):
            all_failed = set()
            for rnd_list in failed_pages_per_round:
                all_failed.update(rnd_list)
            failed_text = ", ".join(str(p) for p in sorted(all_failed))
        else:
            failed_text = "(none — this is the first round)"

        return template.format(
            QUESTION=question,
            ANSWER=answer_text,
            RESPONSE_TYPE=response_type,
            DOCUMENT_SUMMARY=document_summary or "(no document summary available)",
            PAGE_SUMMARIES=page_text,
            PREVIOUS_FAILED_PAGES=failed_text,
        )

    def _parse_response(self, raw_text: str, pages: list[int]) -> dict | None:
        """Parse the LLM's JSON response. Returns None if unparseable."""
        text = raw_text.strip()

        # Remove markdown fences if present
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*\n?", "", text)
            text = re.sub(r"\n?```\s*$", "", text)

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Try to extract JSON object from text
            m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group())
                except json.JSONDecodeError:
                    return None
            else:
                return None

        status = str(parsed.get("status", "Retry"))
        if status not in ("Success", "Retry", "Fail"):
            status = "Retry"

        confidence = float(parsed.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))

        missing_info = str(parsed.get("missing_info", ""))

        raw_pages = parsed.get("potential_pages", [])
        if isinstance(raw_pages, list):
            potential_pages = []
            for p in raw_pages:
                try:
                    potential_pages.append(int(p))
                except (ValueError, TypeError):
                    continue
        else:
            potential_pages = []

        reasoning = str(parsed.get("reasoning", ""))

        return {
            "status": status,
            "confidence": confidence,
            "missing_info": missing_info,
            "potential_pages": potential_pages,
            "reasoning": reasoning,
        }

    # ------------------------------------------------------------------
    # Rule-based fallback
    # ------------------------------------------------------------------

    def _rule_verify(
        self,
        question: str,
        answer_text: str,
        response_type: str,
        pages: list[int],
        summary_map: dict[int, str],
        document_summary: str,
    ) -> dict:
        """Fallback to the old PostHocVerifier signals when LLM is unavailable."""
        decision = self._fallback_verifier.decide(
            question=question,
            qa_candidate_answer=answer_text,
            qa_response_type=response_type,
            qa_input_pages=pages,
            page_summaries=summary_map,
            document_summary=document_summary,
        )

        label = str(decision.get("final_decision_label", "answerable"))
        scores = decision.get("verifier_scores", {})
        signals = decision.get("verifier_signals", {})

        if label == "answerable":
            status = "Success"
            confidence = scores.get("answerable_score", 0.7)
            missing_info = ""
        elif label == "insufficient":
            status = "Retry"
            confidence = 1.0 - scores.get("insufficient_score", 0.5)
            # Build missing_info from signals
            gaps = []
            if signals.get("keyword_coverage", 1.0) < 0.5:
                gaps.append("low keyword coverage in evidence pages")
            if signals.get("entity_hit", 1.0) < 0.4:
                gaps.append("question entities not found in evidence")
            if signals.get("qa_abstain_hint"):
                gaps.append("VLM indicated answer not found in provided pages")
            missing_info = "; ".join(gaps) if gaps else "Evidence may be insufficient for this question."
        else:
            status = "Fail"
            confidence = scores.get("conflict_score", 0.8)
            missing_info = ""

        return {
            "status": status,
            "confidence": round(confidence, 4),
            "missing_info": missing_info,
            "potential_pages": [],
            "reasoning": f"Rule-based fallback: decision={label}",
        }

    # ------------------------------------------------------------------
    # Default prompt (if prompt file not found)
    # ------------------------------------------------------------------

    @staticmethod
    def _default_prompt_template() -> str:
        return """Judge whether the VLM answer is supported by evidence.

Question: {QUESTION}
Answer: {ANSWER}
Response type: {RESPONSE_TYPE}
Document summary: {DOCUMENT_SUMMARY}
Evidence pages: {PAGE_SUMMARIES}
Previously failed pages: {PREVIOUS_FAILED_PAGES}

Return JSON: {{"status":"Success|Retry|Fail","confidence":0.0-1.0,"missing_info":"...","potential_pages":[],"reasoning":"..."}}"""
