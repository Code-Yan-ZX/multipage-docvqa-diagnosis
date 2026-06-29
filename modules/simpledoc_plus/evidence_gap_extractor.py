"""
Evidence Gap Extractor: extracts structured evidence gaps from verifier feedback.

Converts natural-language verifier missing_info into structured gap representation
that retrieval_intent_generator can use to produce targeted keyword queries.
"""

from __future__ import annotations

import json
import re
from typing import Any


class EvidenceGapExtractor:
    """Extract structured evidence gaps from verifier output.

    Input: original question, current answer, retrieved pages, verifier output
    Output: {"known_entities": [...], "missing_relation": "...", "missing_type": "..."}
    """

    def __init__(self, args) -> None:
        self.llm_client = None
        self.model_name = str(
            getattr(args, "retrieval_model", "Qwen/Qwen3-VL-8B-Instruct")
        )
        self.prompt_file = str(
            getattr(args, "megr_gap_extractor_prompt_file",
                     "prompts/evidence_gap_extractor_prompt.txt")
        )
        self.timeout = float(getattr(args, "retrieval_timeout", 120.0))

    def set_client(self, client) -> None:
        self.llm_client = client

    def extract(
        self,
        question: str,
        answer: str,
        retrieved_pages: list[int],
        verifier_output: dict[str, Any],
    ) -> dict[str, Any]:
        """Extract structured evidence gap from verifier feedback.

        Returns a dict with keys: known_entities, missing_relation, missing_type.
        """
        status = str(verifier_output.get("status", ""))
        missing_info = str(verifier_output.get("missing_info", ""))
        reasoning = str(verifier_output.get("reasoning", ""))

        if status != "Retry" or not missing_info:
            return {
                "known_entities": [],
                "missing_relation": "",
                "missing_type": "",
                "raw_gap": missing_info,
            }

        # Try LLM-based extraction
        if self.llm_client is not None:
            result = self._llm_extract(question, answer, missing_info, reasoning)
            if result is not None:
                return result

        # Fallback: rule-based extraction
        return self._rule_extract(question, answer, missing_info, reasoning)

    # ------------------------------------------------------------------
    # LLM-based extraction
    # ------------------------------------------------------------------

    def _llm_extract(
        self,
        question: str,
        answer: str,
        missing_info: str,
        reasoning: str,
    ) -> dict[str, Any] | None:
        prompt = self._build_prompt(question, answer, missing_info, reasoning)

        try:
            create_kwargs: dict[str, Any] = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 512,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
            if self.timeout is not None:
                create_kwargs["timeout"] = self.timeout

            response = self.llm_client.create(**create_kwargs)
            content = response.choices[0].message.content
        except Exception as exc:
            print(f"  [EvidenceGapExtractor] LLM call failed: {exc}")
            return None

        if not content:
            return None

        content = self._strip_thinking(content)
        return self._parse_response(content)

    def _build_prompt(
        self,
        question: str,
        answer: str,
        missing_info: str,
        reasoning: str,
    ) -> str:
        try:
            with open(self.prompt_file, "r", encoding="utf-8") as f:
                template = f.read()
        except FileNotFoundError:
            template = self._default_prompt_template()

        return template.format(
            QUESTION=question,
            ANSWER=answer,
            MISSING_INFO=missing_info,
            REASONING=reasoning,
        )

    @staticmethod
    def _strip_thinking(text: str) -> str:
        json_start = text.rfind('\n{')
        if json_start >= 0:
            candidate = text[json_start + 1:]
            if candidate.strip().startswith('{'):
                return candidate.strip()
        text = re.sub(r'^Thinking Process:.*?(?=\n\{|\Z)', '', text, flags=re.DOTALL)
        return text.strip()

    def _parse_response(self, raw_text: str) -> dict[str, Any] | None:
        text = raw_text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*\n?", "", text)
            text = re.sub(r"\n?```\s*$", "", text)

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group())
                except json.JSONDecodeError:
                    return None
            else:
                return None

        known_entities = parsed.get("known_entities", [])
        if isinstance(known_entities, str):
            known_entities = [e.strip() for e in known_entities.split(",") if e.strip()]
        known_entities = [str(e) for e in known_entities if e]

        missing_relation = str(parsed.get("missing_relation", "")).strip()
        missing_type = str(parsed.get("missing_type", "")).strip()

        return {
            "known_entities": known_entities,
            "missing_relation": missing_relation,
            "missing_type": missing_type,
        }

    # ------------------------------------------------------------------
    # Rule-based fallback
    # ------------------------------------------------------------------

    def _rule_extract(
        self,
        question: str,
        answer: str,
        missing_info: str,
        reasoning: str,
    ) -> dict[str, Any]:
        """Extract structured gaps from missing_info using regex heuristics."""
        combined = f"{missing_info} {reasoning} {question}"

        # Extract known entities: capitalized phrases, proper nouns
        _COMMON_WORDS = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "of", "in", "to", "for", "with", "on", "at", "by", "from",
            "and", "or", "not", "but", "this", "that", "it", "its",
            "has", "have", "had", "do", "does", "did", "will", "would",
            "can", "could", "should", "may", "might", "they", "them",
            "their", "what", "when", "where", "which", "who", "how",
            "why", "whom", "whose", "after", "before", "during", "while",
            "about", "above", "below", "between", "through", "under",
            "also", "than", "then", "just", "only", "very", "much",
            "many", "some", "any", "each", "every", "all", "both",
            "few", "more", "most", "other", "such", "need", "please",
            "there", "here", "into", "over", "however", "therefore",
        }
        known_entities: list[str] = []
        # Capitalized single words (proper nouns in mid-sentence)
        for m in re.findall(r"\b(?:[A-Z][a-z]{2,})\b", combined):
            word = m.strip()
            if word.lower() not in _COMMON_WORDS:
                known_entities.append(word)
        # Capitalized multi-word phrases
        for m in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", combined):
            known_entities.append(m.strip())
        # Acronyms
        for m in re.findall(r"\b[A-Z]{2,}\b", combined):
            known_entities.append(m.strip())

        # Deduplicate
        seen = set()
        known_entities = [e for e in known_entities if e.lower() not in seen and not seen.add(e.lower())]

        # Extract missing relation from missing_info text
        missing_relation = ""
        rel_patterns = [
            r"(?:missing|lack(?:ing)?|need(?:s|ed)?|without)\s+(?:the\s+)?(?:information\s+(?:about|on|of)\s+)?([^.,;]+?)(?:\s+(?:to\s+answer|for\s+the|in\s+the|from\s+the)|$)",
            r"(?:find|locate|retrieve|search\s+for)\s+([^.,;]+)",
            r"(?:need|require)\s+(?:to\s+find|information\s+about)\s+([^.,;]+)",
        ]
        for pat in rel_patterns:
            m = re.search(pat, missing_info, re.IGNORECASE)
            if m:
                missing_relation = m.group(1).strip()
                # Truncate at reasonable length
                if len(missing_relation) > 100:
                    missing_relation = missing_relation[:100]
                break

        # Fallback: use first meaningful noun phrase from missing_info
        if not missing_relation and missing_info:
            # Take first 60 chars as relation description
            missing_relation = missing_info[:100].strip()

        # Extract missing_type (score-based: count matches, pick highest)
        type_patterns = [
            (r"\b(person|people|individual|founder|ceo|author|director|chairman|president|executive|manager|employee)\b", "person"),
            (r"\b(number|amount|revenue|budget|cost|price|percentage|figure|total|earnings|statistics|financial|data)\b", "number"),
            (r"\b(date|year|month|day|timeline|when|period|deadline|schedule|quarter|annual|fiscal)\b", "date"),
            (r"\b(location|place|city|country|region|address|headquarters|office|site)\b", "location"),
            (r"\b(organization|company|institution|agency|department|subsidiary|division|corporate)\b", "organization"),
            (r"\b(event|incident|meeting|conference|agreement|summit|announcement|launch|merger|ceremony)\b", "event"),
            (r"\b(definition|concept|term|process|method|procedure|framework|approach|specification|methodology)\b", "concept"),
        ]
        lower_text = combined.lower()
        type_scores: dict[str, int] = {}
        for pat, ptype in type_patterns:
            matches = re.findall(pat, lower_text)
            if matches:
                type_scores[ptype] = len(matches)
        if type_scores:
            missing_type = max(type_scores, key=lambda k: type_scores[k])
        else:
            missing_type = ""

        return {
            "known_entities": known_entities[:5],
            "missing_relation": missing_relation,
            "missing_type": missing_type,
        }

    # ------------------------------------------------------------------
    # Default prompt
    # ------------------------------------------------------------------

    @staticmethod
    def _default_prompt_template() -> str:
        return """Analyze the following QA verification feedback and extract structured information about what evidence is missing.

Question: {QUESTION}
Current Answer: {ANSWER}
Missing Info: {MISSING_INFO}
Verifier Reasoning: {REASONING}

Extract the following structured representation of the evidence gap:
- known_entities: list of named entities (people, orgs, products) mentioned in the question that are known
- missing_relation: what relationship or property about these entities is missing (e.g., "founder", "revenue for 2020", "location of headquarters")
- missing_type: the category of missing information ("person", "date", "number", "location", "organization", "event", "concept")

Return ONLY valid JSON:
{{"known_entities": ["Entity1"], "missing_relation": "relation description", "missing_type": "category"}}"""
