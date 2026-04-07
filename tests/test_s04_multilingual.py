"""S04 多語言情境測試。"""

from __future__ import annotations

from conftest import make_response
from llm_lab.scenarios.s04_multilingual import MultilingualScenario


class TestBuildMessages:
    """測試 build_messages 方法。"""

    def test_returns_correct_format(self):
        # Arrange
        scenario = MultilingualScenario()

        # Act
        messages = scenario.build_messages()

        # Assert
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "繁體中文" in messages[0]["content"]
        assert "bug" in messages[0]["content"].lower()


class TestValidateResponse:
    """測試 validate_response 方法。"""

    def test_passing_response(self):
        # Arrange
        scenario = MultilingualScenario()
        content = (
            "繁體中文：\n"
            "每位資深開發者都知道這個儀式：你花了數小時追蹤一個 bug，"
            "結果發現只是少了一個分號——或者更糟，是迴圈邊界中潛伏的差一錯誤。"
            "堆疊追蹤指向第 42 行，但真正的罪魁禍首藏在三層函式呼叫之外。"
            "你加上策略性的 print 語句，啟動除錯工具，"
            "最終找出引發整個連鎖反應的錯誤 API 回應。\n\n"
            "日本語：\n"
            "経験豊富な開発者なら誰でもこの儀式を知っています。何時間もバグを追いかけた挙句、"
            "原因はセミコロンの欠落、あるいはもっと厄介なループ境界のオフバイワンエラーだったと気づくのです。"
            "スタックトレースは42行目を指していますが、真犯人は3つ先の関数呼び出しに潜んでいます。"
            "戦略的なprint文を追加し、デバッグツールを起動して、"
            "連鎖の原因となった欠陥のある API レスポンスをようやく特定します。\n\n"
            "한국어：\n"
            "숙련된 개발자라면 누구나 이 의식을 알고 있습니다. 몇 시간 동안 버그를 추적한 끝에 "
            "원인이 세미콜론 누락이거나, 더 나쁘게는 루프 경계에 숨어있는 오프바이원 오류임을 발견합니다. "
            "스택 트레이스는 42번째 줄을 가리키지만 진짜 범인은 세 단계 함수 호출 뒤에 숨어 있습니다. "
            "전략적인 print 문을 추가하고 디버깅 도구를 실행하여 "
            "전체 연쇄 반응을 시작한 잘못된 API 응답을 마침내 찾아냅니다."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert len(validations) == 6
        assert all(v.passed for v in validations)

    def test_failing_response_all_english(self):
        # Arrange
        scenario = MultilingualScenario()
        content = (
            "Every developer knows the debugging ritual. "
            "You spend hours hunting a bug and the stack trace points to line 42. "
            "You fire up the debugger and find the faulty API response."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert not validations[0].passed   # 無 CJK 字元
        assert not validations[1].passed   # 無假名
        assert not validations[2].passed   # 無韓文

    def test_failing_response_too_short(self):
        # Arrange — 回應過短（不到 200 字元）
        scenario = MultilingualScenario()
        content = "除錯。デバッグです。디버깅입니다."
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 有 CJK
        assert validations[1].passed       # 有假名
        assert validations[2].passed       # 有韓文
        assert not validations[3].passed   # 長度不足

    def test_failing_response_missing_tech_terms(self):
        # Arrange — 有三種語言但缺少技術術語
        scenario = MultilingualScenario()
        content = (
            "繁體中文：\n"
            "程式開發是一種需要耐心的工作。寫程式需要注意很多細節。"
            "這種技術可以應用在許多領域。\n\n"
            "日本語：\n"
            "プログラミングは忍耐を必要とする仕事です。コードを書くには多くの細部に注意が必要です。"
            "この技術は多くの分野に応用できます。\n\n"
            "한국어：\n"
            "프로그래밍은 인내가 필요한 작업입니다. 코드를 작성하려면 많은 세부 사항에 주의해야 합니다. "
            "이 기술은 많은 분야에 적용할 수 있습니다."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 有 CJK
        assert validations[1].passed       # 有假名
        assert validations[2].passed       # 有韓文
        assert not validations[4].passed   # 缺少技術術語

    def test_failing_response_wrong_core_translation(self):
        # Arrange — 韓文缺少 debugging 核心概念翻譯
        scenario = MultilingualScenario()
        content = (
            "繁體中文：\n"
            "資深開發者都知道除錯的儀式。堆疊追蹤指向第 42 行。"
            "啟動工具找出錯誤的 API 回應。\n\n"
            "日本語：\n"
            "経験豊富な開発者はデバッグの儀式を知っています。"
            "スタックトレースは42行目を指しています。API レスポンスを特定します。\n\n"
            "한국어：\n"
            "숙련된 개발자는 오류 수정 의식을 알고 있습니다. "
            "스택 추적은 42번째 줄을 가리킵니다. API 응답을 찾아냅니다."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 有 CJK
        assert validations[1].passed       # 有假名
        assert validations[2].passed       # 有韓文
        assert not validations[5].passed   # 核心概念翻譯錯誤（韓文用了오류 수정 而非 디버깅）
