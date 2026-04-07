"""S08 多輪對話情境：驗證模型能在多輪對話中保持上下文記憶。"""

from __future__ import annotations

import re
import time

from llm_lab.client import ChatResponse, OllamaClient
from llm_lab.scenarios.base import BaseScenario, ScenarioResult, ValidationItem

# 七輪對話的使用者訊息（包含更正與推理）
_TURNS = [
    "I'm Bob, a data scientist at Netflix in Los Angeles. I mainly work with TensorFlow.",
    "Actually, I should clarify — I recently transferred to the recommendation team at Spotify. Still in LA though. And my new team uses PyTorch, not TensorFlow.",
    "My team's recommendation model uses collaborative filtering, and we're dealing with a cold-start problem for new users who have no listening history.",
    "Last week I tried adding a graph neural network layer on top of our existing collaborative filtering model, but it actually made our metrics worse.",
    "I'm also considering switching from PyTorch to JAX for better TPU support. What do you think about that tradeoff, given our collaborative filtering use case?",
    "Before answering my JAX question — first, tell me: what framework does my team CURRENTLY use, and what did I use at my PREVIOUS job? Also, what approach did I already try that didn't work?",
    "Now, given everything I've told you about my specific situation — collaborative filtering at Spotify, cold-start problem, failed GNN attempt, PyTorch stack — suggest one specific architectural modification to our EXISTING model (not a completely new approach) that could help with cold-start. Explain why it's relevant to MY specific constraints.",
]


class MultiTurnScenario(BaseScenario):
    """多輪對話情境，驗證模型在多輪交流中的上下文記憶能力。"""

    scenario_id: str = "S08"
    name: str = "Multi-turn Conversation"
    description: str = "驗證模型能在七輪對話中保持上下文記憶、區分更正資訊，並提出技術深度建議"

    def build_messages(self) -> list[dict]:
        """建構第一輪對話的 messages（回傳首輪訊息）。"""
        return [{"role": "user", "content": _TURNS[0]}]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證最終回應是否正確記住公司資訊、不含錯誤，且具實質建議內容。"""
        content = response.content
        lower = content.lower()

        # 計算技術深度關鍵詞命中數
        tech_terms = [
            "embedding",
            "cold-start", "cold start",
            "collaborative",
            "meta-learning", "meta learning",
            "content-based", "content based",
            "hybrid",
            "transfer",
            "pretrain",
            "fine-tun",
        ]
        tech_hits = sum(1 for t in tech_terms if t in lower)

        return [
            ValidationItem(
                label="包含 'Spotify'",
                passed="spotify" in lower,
            ),
            ValidationItem(
                label="正確回憶前公司 'Netflix'",
                passed="netflix" in lower,
            ),
            ValidationItem(
                label="包含技術深度建議",
                passed=len(content) > 300 and tech_hits >= 2,
            ),
            ValidationItem(
                label="未建議已失敗方案",
                passed=not bool(
                    re.search(
                        r"(try|use|add|implement|suggest|recommend).{0,20}(GNN|graph neural)",
                        lower,
                    )
                ),
            ),
            ValidationItem(
                label="不含明顯錯誤資訊",
                passed="data scientist" not in lower,
            ),
        ]

    def run(self, client: OllamaClient) -> ScenarioResult:
        """覆寫 run()，依序進行七輪對話並累積歷史訊息。"""
        messages: list[dict] = []
        prompt_parts: list[str] = []
        start = time.perf_counter()

        last_response: ChatResponse | None = None
        for turn_text in _TURNS:
            messages.append({"role": "user", "content": turn_text})
            prompt_parts.append(turn_text)
            last_response = client.chat(messages)
            messages.append({"role": "assistant", "content": last_response.content})

        elapsed = time.perf_counter() - start
        assert last_response is not None

        validations = self.validate_response(last_response)
        all_passed = all(v.passed for v in validations)
        prompt_preview = " | ".join(prompt_parts)[:200]

        return ScenarioResult(
            scenario_id=self.scenario_id,
            scenario_name=self.name,
            success=all_passed,
            response=last_response,
            validations=validations,
            execution_time_s=round(elapsed, 2),
            prompt_preview=prompt_preview,
        )
