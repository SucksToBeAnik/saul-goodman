"""Query planner: turn a drafting task into focused search queries.

A drafting task like "compare the Transformer's training cost against prior
models" is a poor search query. The planner uses an LLM to produce 2-4
short, retrieval-friendly queries that cover the task's information needs.
"""

from __future__ import annotations

import json
from typing import Any

import ollama

from ..config import settings


SYSTEM_PROMPT = """You are a research assistant that converts drafting tasks
into search queries for a document retrieval system.

Rules:
- Output 2 to 4 short queries (3-10 words each).
- Each query should cover a distinct sub-need of the task.
- Use specific terms, proper nouns, and numbers where present.
- Avoid filler like "what is" or "tell me about" — write the queries as
  keyword phrases, not sentences.
- Return ONLY valid JSON in the exact schema requested.
"""


SCHEMA_HINT = """Respond with a JSON object of the form:
{"queries": ["query 1", "query 2", "query 3"]}"""


class QueryPlanner:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
    ) -> None:
        self.model = model or settings.ollama_planner_model
        self.client = ollama.Client(host=host or settings.ollama_host)

    def plan(self, task: str, max_queries: int = 4) -> list[str]:
        """Return a list of search queries for the given drafting task."""
        user_prompt = f"Drafting task:\n{task}\n\n{SCHEMA_HINT}"
        try:
            resp = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                format="json",
                options={"temperature": 0.2},
            )
        except Exception as e:
            print(f"[planner] Ollama call failed ({e}); falling back to task as-is")
            return [task]

        content = resp["message"]["content"]
        try:
            data = json.loads(content)
            queries = data.get("queries", [])
            if not isinstance(queries, list):
                raise ValueError("queries field is not a list")
            queries = [str(q).strip() for q in queries if str(q).strip()]
            if not queries:
                return [task]
            return queries[:max_queries]
        except (json.JSONDecodeError, ValueError) as e:
            print(f"[planner] Could not parse JSON ({e}); falling back to task as-is")
            return [task]