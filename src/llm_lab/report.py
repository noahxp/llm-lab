"""Markdown 報告產生器。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from llm_lab.config import Settings
from llm_lab.scenarios.base import ScenarioResult


def generate_report(
    results: list[ScenarioResult],
    settings: Settings,
    output_dir: Path | None = None,
) -> Path:
    """根據執行結果產生 Markdown 報告並寫入檔案。"""
    output_dir = output_dir or Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    safe_model = settings.model_name.replace(":", "-")
    filename = f"{safe_model}_report_{now.strftime('%Y-%m-%d_%H%M%S')}.md"
    filepath = output_dir / filename

    passed = sum(1 for r in results if r.success)
    total = len(results)
    total_time = sum(r.execution_time_s for r in results)
    pass_rate = f"{passed}/{total} ({passed / total * 100:.1f}%)" if total else "N/A"

    lines: list[str] = []
    lines.append("# LLM 測試報告\n")
    lines.append(f"- **模型**：{settings.model_name}")
    lines.append(f"- **端點**：{settings.ollama_base_url}")
    lines.append(f"- **時間**：{now.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **通過率**：{pass_rate}")
    lines.append(f"- **總耗時**：{total_time:.1f}s")
    lines.append("")

    # 總覽表格
    lines.append("## 總覽\n")
    lines.append("| # | 情境 | 狀態 | 耗時 | 驗證 |")
    lines.append("|---|------|------|------|------|")
    for r in results:
        status = "PASS" if r.success else "FAIL"
        validation_summary = f"{sum(1 for v in r.validations if v.passed)}/{len(r.validations)}"
        lines.append(
            f"| {r.scenario_id} | {r.scenario_name} | {status} "
            f"| {r.execution_time_s:.1f}s | {validation_summary} |"
        )
    lines.append("")

    # 各情境詳細結果
    for r in results:
        status = "PASS" if r.success else "FAIL"
        lines.append(f"---\n\n## {r.scenario_id} {r.scenario_name}\n")
        lines.append(f"**狀態**: {status} | **耗時**: {r.execution_time_s:.1f}s\n")

        lines.append("### Prompt\n")
        lines.append(f"> {r.prompt_preview}\n")

        lines.append("### 回應\n")
        # 處理多行回應，每行加 > 前綴
        for line in r.response.content.split("\n"):
            lines.append(f"> {line}")
        lines.append("")

        lines.append("### 驗證結果\n")
        for v in r.validations:
            icon = "PASS" if v.passed else "FAIL"
            lines.append(f"- [{icon}] {v.label}")
        lines.append("")

    content = "\n".join(lines)
    filepath.write_text(content, encoding="utf-8")
    return filepath
