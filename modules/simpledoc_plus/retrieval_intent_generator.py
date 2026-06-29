"""
Retrieval Intent Generator: generates keyword-style retrieval queries from evidence gaps.

Unlike QueryRewriter (which works from raw missing_info strings), this module takes
structured EvidenceGapExtractor output and produces targeted keyword search queries
suitable for document page retrieval.

Output: SHORT keyword queries (2-8 words), NOT natural language questions.
"""

from __future__ import annotations

import json
import re
from typing import Any


class RetrievalIntentGenerator:
    """Generate keyword-style retrieval queries from structured evidence gaps.

    Input: structured gap dict from EvidenceGapExtractor
    Output: list of keyword-style query strings (max 3)
    """

    def __init__(self, args) -> None:
        self.llm_client = None
        self.model_name = str(
            getattr(args, "retrieval_model", "Qwen/Qwen3-VL-8B-Instruct")
        )
        self.prompt_file = str(
            getattr(args, "megr_intent_generator_prompt_file",
                     "prompts/retrieval_intent_generator_prompt.txt")
        )
        self.max_queries = int(getattr(args, "fb_max_subqueries", 3))
        self.timeout = float(getattr(args, "retrieval_timeout", 120.0))

    def set_client(self, client) -> None:
        self.llm_client = client

    def generate(
        self,
        original_question: str,
        evidence_gap: dict[str, Any],
    ) -> list[str]:
        """Generate keyword-style retrieval queries from evidence gap.

        Args:
            original_question: The user's original question.
            evidence_gap: Structured gap dict with known_entities, missing_relation,
                          missing_type.

        Returns:
            List of keyword-style query strings (max 3).
        """
        known_entities = evidence_gap.get("known_entities", []) or []
        missing_relation = str(evidence_gap.get("missing_relation", "")).strip()
        missing_type = str(evidence_gap.get("missing_type", "")).strip()

        if not known_entities and not missing_relation:
            return self._fallback_queries(original_question)

        # Try LLM-based generation
        if self.llm_client is not None:
            queries = self._llm_generate(
                original_question, known_entities,
                missing_relation, missing_type,
            )
            if queries:
                return queries[: self.max_queries]

        # Fallback: rule-based generation
        return self._rule_generate(
            original_question, known_entities,
            missing_relation, missing_type,
        )[: self.max_queries]

    # ------------------------------------------------------------------
    # LLM-based generation
    # ------------------------------------------------------------------

    def _llm_generate(
        self,
        original_question: str,
        known_entities: list[str],
        missing_relation: str,
        missing_type: str,
    ) -> list[str]:
        prompt = self._build_prompt(
            original_question, known_entities, missing_relation, missing_type,
        )

        try:
            create_kwargs: dict[str, Any] = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 256,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
            if self.timeout is not None:
                create_kwargs["timeout"] = self.timeout

            response = self.llm_client.create(**create_kwargs)
            content = response.choices[0].message.content
        except Exception as exc:
            print(f"  [RetrievalIntentGenerator] LLM call failed: {exc}")
            return []

        if not content:
            return []

        content = self._strip_thinking(content)
        return self._parse_response(content)

    def _build_prompt(
        self,
        original_question: str,
        known_entities: list[str],
        missing_relation: str,
        missing_type: str,
    ) -> str:
        try:
            with open(self.prompt_file, "r", encoding="utf-8") as f:
                template = f.read()
        except FileNotFoundError:
            template = self._default_prompt_template()

        entities_str = ", ".join(known_entities) if known_entities else "(none detected)"
        relation_str = missing_relation or "(none detected)"
        type_str = missing_type or "(unknown)"

        return template.format(
            ORIGINAL_QUESTION=original_question,
            KNOWN_ENTITIES=entities_str,
            MISSING_RELATION=relation_str,
            MISSING_TYPE=type_str,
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

    def _parse_response(self, raw_text: str) -> list[str]:
        text = raw_text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*\n?", "", text)
            text = re.sub(r"\n?```\s*$", "", text)

        try:
            parsed = json.loads(text)
            queries = parsed.get("retrieval_queries", [])
            return [str(q).strip() for q in queries if str(q).strip()]
        except json.JSONDecodeError:
            return []

    # ------------------------------------------------------------------
    # Rule-based fallback generation
    # ------------------------------------------------------------------

    def _rule_generate(
        self,
        original_question: str,
        known_entities: list[str],
        missing_relation: str,
        missing_type: str,
    ) -> list[str]:
        """Generate keyword queries heuristically from structured gap info."""
        queries: list[str] = []

        entities = known_entities[:3]  # Use up to 3 entities
        entity_str = " ".join(entities) if entities else ""

        # Strategy 1: entity + relation
        if entity_str and missing_relation:
            # Extract key terms from missing_relation (shorten it)
            rel_keywords = self._extract_key_terms(missing_relation)
            if rel_keywords:
                queries.append(f"{entity_str} {rel_keywords}")
            else:
                queries.append(f"{entity_str} {missing_relation[:50]}")

        # Strategy 2: entity + type-based expansion
        if entity_str and missing_type:
            type_expansions = self._get_type_expansions(missing_type, missing_relation)
            for exp in type_expansions[:2]:
                q = f"{entity_str} {exp}"
                if q not in queries:
                    queries.append(q)

        # Strategy 3: broader query using relation keywords
        if missing_relation and len(queries) < 2:
            rel_keywords = self._extract_key_terms(missing_relation)
            if rel_keywords:
                queries.append(rel_keywords)

        # Strategy 4: extract key phrases from original question
        if len(queries) < self.max_queries:
            q_keywords = self._extract_question_keywords(original_question)
            if q_keywords:
                queries.append(q_keywords)

        # Strategy 5: original question keywords as fallback
        if not queries:
            queries.append(original_question.strip()[:80])

        # Clean: remove question marks, truncate long queries
        cleaned = []
        seen = set()
        for q in queries:
            q = q.strip().rstrip("?").strip()
            q = re.sub(r"\s+", " ", q)
            if q and len(q) >= 5 and q.lower() not in seen:
                seen.add(q.lower())
                cleaned.append(q)

        return cleaned[: self.max_queries]

    @staticmethod
    def _extract_key_terms(text: str) -> str:
        """Extract key content terms from a phrase, dropping function words."""
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "of", "in", "to", "for", "with", "on", "at", "by", "from",
            "and", "or", "not", "but", "this", "that", "it", "its",
            "about", "need", "find", "missing", "information", "data",
            "which", "would", "could", "should", "may", "might", "can",
            "has", "have", "had", "do", "does", "did",
        }
        terms = [t for t in text.lower().split()
                 if t not in stopwords and len(t) > 2]
        return " ".join(terms[:6])

    @staticmethod
    def _extract_question_keywords(question: str) -> str:
        """Extract content keywords from question."""
        stopwords = {
            "what", "when", "where", "which", "who", "whom", "whose",
            "why", "how", "the", "a", "an", "is", "are", "was", "were",
            "be", "been", "of", "in", "to", "for", "with", "on", "at",
            "by", "from", "and", "or", "not", "but", "this", "that",
            "it", "its", "does", "do", "did", "has", "have", "had",
        }
        tokens = re.findall(r"[a-zA-Z0-9]+", question.lower())
        keywords = [t for t in tokens if t not in stopwords and len(t) > 2]
        return " ".join(keywords[:6])

    @staticmethod
    def _get_type_expansions(missing_type: str, missing_relation: str) -> list[str]:
        """Generate type-specific keyword expansions."""
        expansions: dict[str, list[str]] = {
            "person": ["founder", "CEO", "director", "chairman", "president",
                        "board members", "leadership team", "executive"],
            "date": ["timeline", "schedule", "deadline", "date", "year",
                      "fiscal year", "quarterly", "annual"],
            "number": ["revenue", "budget", "amount", "total", "figure",
                        "financial data", "statistics", "earnings"],
            "location": ["headquarters", "office", "address", "location",
                          "based in", "headquarters in", "registered office"],
            "organization": ["company", "subsidiary", "division", "department",
                              "organization chart", "corporate structure"],
            "event": ["conference", "meeting", "agreement", "summit",
                       "announcement", "launch", "merger"],
            "concept": ["definition", "overview", "methodology", "process",
                         "framework", "approach", "specification"],
        }

        candidates = expansions.get(missing_type, ["details", "information", "overview"])

        # Prioritize expansions that overlap with missing_relation
        rel_lower = missing_relation.lower()
        scored = []
        for c in candidates:
            score = 0
            if c in rel_lower:
                score += 3
            if any(w in rel_lower for w in c.split()):
                score += 1
            scored.append((score, c))

        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored]

    # ------------------------------------------------------------------
    # Fallback (no gap info)
    # ------------------------------------------------------------------

    def _fallback_queries(self, question: str) -> list[str]:
        """Generate fallback queries when no gap info is available."""
        keywords = self._extract_question_keywords(question)
        queries = [keywords] if keywords else []
        queries.append(question.strip()[:80])
        return queries[: self.max_queries]

    # ------------------------------------------------------------------
    # Default prompt
    # ------------------------------------------------------------------

    @staticmethod
    def _default_prompt_template() -> str:
        return """Generate focused keyword search queries for document page retrieval.

Original question: {ORIGINAL_QUESTION}
Known entities: {KNOWN_ENTITIES}
Missing relation: {MISSING_RELATION}
Missing info type: {MISSING_TYPE}

Generate 3 short keyword-style search queries (2-8 words each).
Rules:
- Use keywords, NOT natural language questions
- Combine known entities with the missing relation
- Generate diverse queries targeting different aspects
- DO NOT use question words (who, what, when, where, why, how)

Return ONLY valid JSON:
{{"retrieval_queries": ["keyword query 1", "keyword query 2", "keyword query 3"]}}"""
