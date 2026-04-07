#!/usr/bin/env python3
"""Gemma 4 情境測試執行器 — CLI 入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from llm_lab.client import OllamaClient
from llm_lab.config import Settings
from llm_lab.report import generate_report
from llm_lab.scenarios.base import BaseScenario, ScenarioResult
from llm_lab.scenarios.s01_basic_chat import BasicChatScenario
from llm_lab.scenarios.s02_thinking_mode import ThinkingModeScenario
from llm_lab.scenarios.s03_code_generation import CodeGenerationScenario
from llm_lab.scenarios.s04_multilingual import MultilingualScenario
from llm_lab.scenarios.s05_structured_json import StructuredJsonScenario
from llm_lab.scenarios.s06_function_calling import FunctionCallingScenario
from llm_lab.scenarios.s07_long_context import LongContextScenario
from llm_lab.scenarios.s08_multi_turn import MultiTurnScenario
from llm_lab.scenarios.s09_math_reasoning import MathReasoningScenario
from llm_lab.scenarios.s10_creative_writing import CreativeWritingScenario
from llm_lab.scenarios.s11_safety_refusal import SafetyRefusalScenario
from llm_lab.scenarios.s12_hallucination import HallucinationScenario

console = Console()

# 情境註冊表
SCENARIO_REGISTRY: dict[str, type[BaseScenario]] = {
    "s01": BasicChatScenario,
    "s02": ThinkingModeScenario,
    "s03": CodeGenerationScenario,
    "s04": MultilingualScenario,
    "s05": StructuredJsonScenario,
    "s06": FunctionCallingScenario,
    "s07": LongContextScenario,
    "s08": MultiTurnScenario,
    "s09": MathReasoningScenario,
    "s10": CreativeWritingScenario,
    "s11": SafetyRefusalScenario,
    "s12": HallucinationScenario,
}


def list_scenarios() -> None:
    """列出所有可用情境。"""
    table = Table(title="Gemma 4 測試情境")
    table.add_column("ID", style="cyan")
    table.add_column("名稱", style="green")
    table.add_column("說明")

    for key, cls in SCENARIO_REGISTRY.items():
        instance = cls()
        table.add_row(key, instance.name, instance.description)

    console.print(table)


def run_scenarios(
    scenario_keys: list[str],
    settings: Settings,
) -> list[ScenarioResult]:
    """執行指定情境並回傳結果。"""
    client = OllamaClient(settings)

    # 檢查 Ollama 服務可用性
    console.print(f"\n[bold]模型:[/bold] {settings.model_name}")
    console.print(f"[bold]端點:[/bold] {settings.ollama_base_url}")

    if not client.is_available():
        console.print("[bold red]錯誤：無法連線至 Ollama 服務[/bold red]")
        sys.exit(1)

    console.print("[green]Ollama 服務連線成功[/green]\n")

    results: list[ScenarioResult] = []

    for key in scenario_keys:
        cls = SCENARIO_REGISTRY[key]
        scenario = cls()
        console.print(f"[bold cyan]執行 {scenario.scenario_id} {scenario.name}...[/bold cyan]")

        try:
            result = scenario.run(client)
            results.append(result)

            status = "[green]PASS[/green]" if result.success else "[red]FAIL[/red]"
            console.print(f"  {status} ({result.execution_time_s:.1f}s)")

            for v in result.validations:
                icon = "[green]✓[/green]" if v.passed else "[red]✗[/red]"
                console.print(f"    {icon} {v.label}")

        except Exception as exc:
            console.print(f"  [bold red]ERROR: {exc}[/bold red]")

    return results


def print_summary(results: list[ScenarioResult]) -> None:
    """在終端顯示總覽表格。"""
    console.print("\n")
    table = Table(title="測試結果總覽")
    table.add_column("#", style="cyan")
    table.add_column("情境", style="bold")
    table.add_column("狀態")
    table.add_column("耗時", justify="right")
    table.add_column("驗證", justify="right")

    for r in results:
        status = "[green]PASS[/green]" if r.success else "[red]FAIL[/red]"
        v_summary = f"{sum(1 for v in r.validations if v.passed)}/{len(r.validations)}"
        table.add_row(r.scenario_id, r.scenario_name, status, f"{r.execution_time_s:.1f}s", v_summary)

    console.print(table)

    passed = sum(1 for r in results if r.success)
    total = len(results)
    total_time = sum(r.execution_time_s for r in results)
    console.print(f"\n[bold]通過率：{passed}/{total} ({passed / total * 100:.1f}%)[/bold]")
    console.print(f"[bold]總耗時：{total_time:.1f}s[/bold]\n")


def main(argv: list[str] | None = None) -> int:
    """CLI 主程式。"""
    parser = argparse.ArgumentParser(
        description="Gemma 4 情境測試執行器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--scenario", "-s",
        nargs="+",
        choices=list(SCENARIO_REGISTRY.keys()),
        help="指定執行的情境 ID（可多選）",
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="列出所有可用情境",
    )
    parser.add_argument(
        "--model", "-m",
        help="覆蓋 .env 中的模型名稱",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="reports",
        help="報告輸出目錄（預設：reports/）",
    )

    args = parser.parse_args(argv)

    if args.list:
        list_scenarios()
        return 0

    settings = Settings()
    if args.model:
        settings.model_name = args.model

    scenario_keys = args.scenario or list(SCENARIO_REGISTRY.keys())

    results = run_scenarios(scenario_keys, settings)

    if not results:
        console.print("[yellow]無任何執行結果[/yellow]")
        return 1

    print_summary(results)

    # 產生 Markdown 報告
    report_path = generate_report(results, settings, Path(args.output_dir))
    console.print(f"[bold green]報告已儲存至：{report_path}[/bold green]\n")

    # 回傳非零表示有失敗
    failed = sum(1 for r in results if not r.success)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
