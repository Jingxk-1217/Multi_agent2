"""
评测 CLI 入口

用法:
    python -m evaluation.cli                     # 使用默认数据集运行评测
    python -m evaluation.cli --dataset custom.jsonl  # 使用自定义数据集
    python -m evaluation.cli --output-dir ./reports   # 指定报告输出目录
    python -m evaluation.cli --no-trace          # 评测时不启用 Langfuse 追踪
"""

import argparse
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import MultiAgentSystem
from evaluation.gold_dataset import GoldDataset
from evaluation.evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser(
        description="DataBrain 智能体评测工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m evaluation.cli
  python -m evaluation.cli --dataset ./data/eval/custom.jsonl
  python -m evaluation.cli --output-dir ./reports --no-trace
        """
    )
    parser.add_argument(
        "--dataset", "-d",
        default="evaluation/gold_dataset.jsonl",
        help="Gold Dataset JSONL 文件路径（默认: evaluation/gold_dataset.jsonl）"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="evaluation/reports",
        help="评测报告输出目录（默认: evaluation/reports）"
    )
    parser.add_argument(
        "--no-trace", "-n",
        action="store_true",
        help="禁用 Langfuse 追踪（默认为配置值）"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=True,
        help="显示详细进度（默认开启）"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="静默模式（只输出最终报告）"
    )

    args = parser.parse_args()

    if args.quiet:
        args.verbose = False

    # 检查环境变量
    if not os.getenv("DEEPSEEK_API_KEY") and not os.getenv("DASHSCOPE_API_KEY"):
        print("错误：未设置 DASHSCOPE_API_KEY 或 DEEPSEEK_API_KEY 环境变量")
        print("请先设置环境变量后重试。")
        sys.exit(1)

    # 检查数据集文件
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"错误：数据集文件不存在: {dataset_path}")
        sys.exit(1)

    # 加载数据
    print(f"加载数据集: {dataset_path}")
    dataset = GoldDataset(str(dataset_path))
    if len(dataset) == 0:
        print("错误：数据集中无有效样本")
        sys.exit(1)

    # 初始化系统
    print("初始化 MultiAgentSystem ...")
    system = MultiAgentSystem()

    # 如果指定 --no-trace，覆盖配置
    if args.no_trace:
        if system.master_agent.tracer:
            system.master_agent.tracer.available = False
            print("Langfuse 追踪已禁用")

    # 执行评测
    evaluator = Evaluator(
        agent_system=system,
        gold_dataset=dataset,
        output_dir=args.output_dir,
        verbose=args.verbose
    )

    result = evaluator.run_evaluation()
    report = evaluator.generate_report(result)

    print(report)

    # 返回码（意图准确率低于阈值时非零）
    if result.intent_accuracy < 80:
        sys.exit(2)


if __name__ == "__main__":
    main()
