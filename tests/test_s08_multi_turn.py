"""S08 多輪對話情境測試。"""

from __future__ import annotations

from llm_lab.scenarios.s08_multi_turn import MultiTurnScenario
from tests.conftest import make_response


class TestMultiTurnScenario:
    """測試多輪對話情境的訊息建構與回應驗證。"""

    def test_build_messages_returns_first_turn(self):
        """驗證 build_messages 回傳第一輪對話的正確格式。"""
        # Arrange
        scenario = MultiTurnScenario()

        # Act
        messages = scenario.build_messages()

        # Assert
        assert isinstance(messages, list)
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "Bob" in messages[0]["content"]

    def test_validate_response_passing(self):
        """驗證包含所有關鍵資訊的回應能通過驗證。"""
        # Arrange
        scenario = MultiTurnScenario()
        content = (
            "Based on your situation at Spotify (having transferred from Netflix), "
            "I'd recommend adding a content-based embedding layer to your existing "
            "collaborative filtering pipeline. Since you're dealing with a cold-start problem for new users "
            "who have no listening history, you can use audio content embeddings "
            "extracted from tracks to build initial user profiles. This hybrid "
            "approach lets you keep your current collaborative filtering architecture "
            "while bootstrapping preferences from content features. Unlike the GNN "
            "layer you already tried, this doesn't require user interaction graphs — "
            "it works purely from item metadata and audio signals. Your PyTorch stack "
            "makes this straightforward since libraries like torchaudio can extract "
            "mel-spectrograms that feed into a pretrained encoder. The cold-start "
            "users get reasonable recommendations from day one via transfer learning "
            "from the content space, and as they accumulate listening history, the "
            "collaborative signal gradually takes over."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert len(validations) == 5
        assert all(v.passed for v in validations)

    def test_validate_response_failing_missing_spotify(self):
        """驗證缺少 Spotify 的回應無法通過驗證。"""
        # Arrange
        scenario = MultiTurnScenario()
        content = (
            "I'd recommend using a content-based embedding approach with "
            "collaborative filtering to address the cold-start problem. "
            "This hybrid technique leverages item metadata to bootstrap "
            "user profiles before sufficient interaction data is available. "
            "The pretrained encoder can extract features from audio content "
            "that serve as a proxy for user preferences."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed is False  # 缺少 Spotify

    def test_validate_response_failing_suggests_gnn(self):
        """驗證建議已失敗 GNN 方案的回應無法通過驗證。"""
        # Arrange
        scenario = MultiTurnScenario()
        content = (
            "For your Spotify cold-start problem with collaborative filtering, "
            "I'd suggest you try using a graph neural network approach with a "
            "different architecture. A GNN with attention mechanisms could capture "
            "user-item relationships more effectively than your previous attempt. "
            "This embedding-based hybrid approach with content-based features "
            "and collaborative signals would address the cold-start issue."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[3].passed is False  # 建議已失敗方案

    def test_validate_response_failing_factual_errors(self):
        """驗證包含錯誤資訊的回應無法通過第四項驗證。"""
        # Arrange
        scenario = MultiTurnScenario()
        content = (
            "Based on your role as a data scientist at Spotify, I'd recommend "
            "a content-based embedding layer for your collaborative filtering "
            "pipeline. This hybrid approach uses pretrained audio features to "
            "bootstrap cold-start user profiles. The transfer learning from "
            "content space helps new users get recommendations immediately."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[4].passed is False  # 包含「data scientist」錯誤資訊

    def test_validate_response_failing_too_short(self):
        """驗證過短的回應無法通過技術深度驗證。"""
        # Arrange
        scenario = MultiTurnScenario()
        content = "Try using embeddings at Spotify."
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[2].passed is False  # 回應過短且缺乏技術深度

    def test_run_makes_seven_calls(self, mock_client):
        """驗證 run() 方法會進行七輪 API 呼叫。"""
        # Arrange
        scenario = MultiTurnScenario()
        mock_client.chat.return_value = make_response(
            content=(
                "You currently work at Spotify on the recommendation team. "
                "You previously worked at Netflix. Your team uses PyTorch for "
                "collaborative filtering. Given your cold-start problem "
                "with new users who have no listening history, and considering "
                "you've already tried adding a graph neural network layer without "
                "improvement, I'd suggest adding a content-based embedding branch "
                "to your existing collaborative filtering model. This hybrid "
                "approach uses pretrained audio features as a cold-start signal "
                "that complements your collaborative filtering when user history "
                "is sparse, and it integrates naturally with your PyTorch stack."
            )
        )

        # Act
        result = scenario.run(mock_client)

        # Assert
        assert mock_client.chat.call_count == 7
        assert result.scenario_id == "S08"
