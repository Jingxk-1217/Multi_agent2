"""
评测引擎

遍历 Gold Dataset 执行查询，计算三级评测指标：
1. 意图路由准确率
2. SQL 关键词命中率
3. 回答关键词命中率
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
import json
import time
import os
from pathlib import Path
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.gold_dataset import GoldDataset, GoldSample


@dataclass
class SampleResult:
    """单条样本评测结果"""
    question: str
    category: str
    difficulty: str
    expected_intent: str
    predicted_intent: str = ""
    intent_match: bool = False
    sql: str = ""
    sql_keyword_hits: int = 0
    sql_keyword_total: int = 0
    sql_error: Optional[str] = None
    answer: str = ""
    answer_keyword_hits: int = 0
    answer_keyword_total: int = 0
    answer_error: Optional[str] = None
    latency_ms: float = 0


@dataclass
class EvaluationResult:
    """评测汇总结果"""
    total_samples: int = 0
    intent_accuracy: float = 0.0
    sql_keyword_hit_rate: float = 0.0
    answer_keyword_hit_rate: float = 0.0
    avg_latency_ms: float = 0.0
    per_category: Dict[str, Dict[str, float]] = field(default_factory=dict)
    per_difficulty: Dict[str, Dict[str, float]] = field(default_factory=dict)
    per_intent: Dict[str, Dict[str, float]] = field(default_factory=dict)
    details: List[SampleResult] = field(default_factory=list)


class Evaluator:
    """评测器：遍历数据集 → 执行查询 → 计算指标 → 生成报告"""

    def __init__(
        self,
        agent_system,
        gold_dataset: GoldDataset,
        output_dir: str = "./evaluation/reports",
        verbose: bool = True
    ):
        self.agent = agent_system
        self.dataset = gold_dataset
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self.results: List[SampleResult] = []

    def run_evaluation(self, user_id: str = "eval_user") -> EvaluationResult:
        """执行全量评测"""
        print(f"\n{'='*60}")
        print(f"  评测开始 - 共计 {len(self.dataset)} 条样本")
        print(f"{'='*60}\n")

        self.results = []

        for i, sample in enumerate(self.dataset):
            if self.verbose:
                print(f"[{i+1}/{len(self.dataset)}] {sample.question[:50]}...", end=" ", flush=True)

            result = self._evaluate_one(sample, user_id)
            self.results.append(result)

            if self.verbose:
                status = f"✅ 意图:{result.predicted_intent}" if result.intent_match else f"❌ 意图:{result.predicted_intent}≠{result.expected_intent}"
                print(f"{status} | SQL:{result.sql_keyword_hits}/{result.sql_keyword_total} | 回答:{result.answer_keyword_hits}/{result.answer_keyword_total} | {result.latency_ms:.0f}ms")

        return self._compute_metrics()

    def _evaluate_one(self, sample: GoldSample, user_id: str) -> SampleResult:
        """评测单条样本"""
        result = SampleResult(
            question=sample.question,
            category=sample.category,
            difficulty=sample.difficulty,
            expected_intent=sample.expected_intent
        )

        # 创建隔离会话
        self.agent.login(user_id)
        self.agent.new_session()

        t0 = time.time()

        try:
            # 执行查询
            answer = self.agent.query(sample.question)
            result.answer = answer

            # 从 session_data 提取 SQL 和意图
            thread_id = f"{self.agent.user_id}_{self.agent.session_id}"
            session_data = self.agent.master_agent.session_data.get(thread_id, {})
            last_sql = session_data.get("last_sql_result", {})

            result.sql = last_sql.get("sql", "")
            sql_error = last_sql.get("error")
            if sql_error:
                result.sql_error = str(sql_error)

            # 从 LangGraph state 获取意图
            config = {"configurable": {"thread_id": thread_id}}
            try:
                snapshot = self.agent.master_agent.graph.get_state(config)
                result.predicted_intent = snapshot.values.get("intent", "unknown")
            except Exception:
                result.predicted_intent = "unknown"

        except Exception as e:
            result.answer_error = str(e)
            result.answer = f"ERROR: {e}"

        result.latency_ms = (time.time() - t0) * 1000

        # --- 评测逻辑 ---

        # 1. 意图匹配
        result.intent_match = (result.predicted_intent == sample.expected_intent)

        # 2. SQL 关键词命中
        if sample.expected_sql_keywords and result.sql:
            result.sql_keyword_total = len(sample.expected_sql_keywords)
            sql_lower = result.sql.lower()
            for kw in sample.expected_sql_keywords:
                if kw.lower() in sql_lower:
                    result.sql_keyword_hits += 1

        # 3. 回答关键词命中
        if sample.expected_answer_keywords and result.answer:
            result.answer_keyword_total = len(sample.expected_answer_keywords)
            answer_lower = result.answer.lower()
            for kw in sample.expected_answer_keywords:
                if kw.lower() in answer_lower:
                    result.answer_keyword_hits += 1

        return result

    def _compute_metrics(self) -> EvaluationResult:
        """汇总评测指标"""
        er = EvaluationResult()
        er.total_samples = len(self.results)
        er.details = self.results

        if not self.results:
            return er

        # 意图准确率
        intent_hits = sum(1 for r in self.results if r.intent_match)
        er.intent_accuracy = intent_hits / len(self.results) * 100

        # SQL 关键词命中率
        sql_results = [r for r in self.results if r.sql_keyword_total > 0]
        if sql_results:
            total_hits = sum(r.sql_keyword_hits for r in sql_results)
            total_kw = sum(r.sql_keyword_total for r in sql_results)
            er.sql_keyword_hit_rate = total_hits / total_kw * 100 if total_kw > 0 else 0

        # 回答关键词命中率
        ans_results = [r for r in self.results if r.answer_keyword_total > 0]
        if ans_results:
            total_hits = sum(r.answer_keyword_hits for r in ans_results)
            total_kw = sum(r.answer_keyword_total for r in ans_results)
            er.answer_keyword_hit_rate = total_hits / total_kw * 100 if total_kw > 0 else 0

        # 平均延迟
        er.avg_latency_ms = sum(r.latency_ms for r in self.results) / len(self.results)

        # 按分类汇总
        for cat in self.dataset.get_categories():
            cat_results = [r for r in self.results if r.category == cat]
            if cat_results:
                er.per_category[cat] = {
                    "count": len(cat_results),
                    "intent_accuracy": sum(1 for r in cat_results if r.intent_match) / len(cat_results) * 100,
                    "avg_latency_ms": sum(r.latency_ms for r in cat_results) / len(cat_results)
                }

        # 按难度汇总
        for diff in self.dataset.get_difficulties():
            diff_results = [r for r in self.results if r.difficulty == diff]
            if diff_results:
                er.per_difficulty[diff] = {
                    "count": len(diff_results),
                    "intent_accuracy": sum(1 for r in diff_results if r.intent_match) / len(diff_results) * 100,
                    "avg_latency_ms": sum(r.latency_ms for r in diff_results) / len(diff_results)
                }

        # 按意图汇总
        all_intents = set(r.expected_intent for r in self.results)
        for intent in sorted(all_intents):
            intent_results = [r for r in self.results if r.expected_intent == intent]
            if intent_results:
                er.per_intent[intent] = {
                    "count": len(intent_results),
                    "intent_accuracy": sum(1 for r in intent_results if r.intent_match) / len(intent_results) * 100
                }

        return er

    def generate_report(self, result: EvaluationResult) -> str:
        """生成评测报告，返回格式化的文本"""
        from tabulate import tabulate

        lines = []
        lines.append("=" * 70)
        lines.append("  DataBrain 智能体评测报告")
        lines.append("=" * 70)
        lines.append(f"  总样本数: {result.total_samples}")
        lines.append(f"  意图路由准确率: {result.intent_accuracy:.1f}%")
        lines.append(f"  SQL 关键词命中率: {result.sql_keyword_hit_rate:.1f}%")
        lines.append(f"  回答关键词命中率: {result.answer_keyword_hit_rate:.1f}%")
        lines.append(f"  平均延迟: {result.avg_latency_ms:.0f}ms")
        lines.append("")

        # 按意图汇总
        if result.per_intent:
            lines.append("--- 按意图类别 ---")
            table = []
            for intent, metrics in sorted(result.per_intent.items()):
                table.append([intent, metrics["count"], f"{metrics['intent_accuracy']:.1f}%"])
            lines.append(tabulate(table, headers=["意图", "样本数", "准确率"], tablefmt="grid"))
            lines.append("")

        # 按难度汇总
        if result.per_difficulty:
            lines.append("--- 按难度 ---")
            table = []
            for diff, metrics in sorted(result.per_difficulty.items()):
                table.append([diff, metrics["count"],
                    f"{metrics['intent_accuracy']:.1f}%",
                    f"{metrics['avg_latency_ms']:.0f}ms"])
            lines.append(tabulate(table, headers=["难度", "样本数", "意图准确率", "平均延迟"], tablefmt="grid"))
            lines.append("")

        # 详细结果
        lines.append("--- 逐样本详情 ---")
        table = []
        for i, r in enumerate(result.details):
            intent_cell = f"{'✅' if r.intent_match else '❌'} {r.predicted_intent}"
            table.append([
                i + 1,
                r.question[:40],
                r.expected_intent,
                intent_cell,
                f"{r.sql_keyword_hits}/{r.sql_keyword_total}",
                f"{r.answer_keyword_hits}/{r.answer_keyword_total}",
                f"{r.latency_ms:.0f}ms"
            ])
        lines.append(tabulate(table,
            headers=["#", "问题", "期望意图", "实际意图", "SQL", "回答", "延迟"],
            tablefmt="grid"))

        # 错误样本
        errors = [r for r in result.details if r.sql_error or r.answer_error]
        if errors:
            lines.append("")
            lines.append(f"--- 错误样本 ({len(errors)} 条) ---")
            for r in errors:
                lines.append(f"  [{r.question[:40]}] sql_err={r.sql_error}, ans_err={r.answer_error}")

        report = "\n".join(lines)

        # 保存报告
        report_path = self.output_dir / "evaluation_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)

        # 保存 JSON 详情
        json_path = self.output_dir / "evaluation_details.json"
        json_data = {
            "summary": {
                "total_samples": result.total_samples,
                "intent_accuracy": round(result.intent_accuracy, 1),
                "sql_keyword_hit_rate": round(result.sql_keyword_hit_rate, 1),
                "answer_keyword_hit_rate": round(result.answer_keyword_hit_rate, 1),
                "avg_latency_ms": round(result.avg_latency_ms, 0)
            },
            "per_intent": result.per_intent,
            "per_difficulty": result.per_difficulty,
            "details": [
                {
                    "question": r.question,
                    "expected_intent": r.expected_intent,
                    "predicted_intent": r.predicted_intent,
                    "intent_match": r.intent_match,
                    "sql": r.sql[:300] if r.sql else "",
                    "sql_keyword_hits": r.sql_keyword_hits,
                    "sql_error": r.sql_error,
                    "answer_keyword_hits": r.answer_keyword_hits,
                    "answer_error": r.answer_error,
                    "latency_ms": r.latency_ms
                }
                for r in result.details
            ]
        }
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        print(f"\n报告已保存: {report_path}")
        print(f"详情已保存: {json_path}")

        return report
