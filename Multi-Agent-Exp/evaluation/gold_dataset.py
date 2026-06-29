"""
Gold Dataset 评测数据集

加载 JSONL 格式的评测样本，每条样本定义：
- question: 用户问题
- expected_intent: 期望的意图路由
- expected_sql_keywords: SQL 中应包含的关键词（用于松散校验）
- expected_answer_keywords: 回答中应包含的关键概念
- category: 场景分类
- difficulty: 难度等级
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass
class GoldSample:
    """一条评测样本"""
    question: str
    expected_intent: str           # simple_answer / sql_only / analysis_only / sql_and_analysis / web_search / search_and_sql
    expected_sql_keywords: List[str] = field(default_factory=list)
    expected_answer_keywords: List[str] = field(default_factory=list)
    category: str = "general"      # simple_query / complex_analysis / web_search / comparison
    difficulty: str = "medium"     # easy / medium / hard

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "expected_intent": self.expected_intent,
            "expected_sql_keywords": self.expected_sql_keywords,
            "expected_answer_keywords": self.expected_answer_keywords,
            "category": self.category,
            "difficulty": self.difficulty
        }


class GoldDataset:
    """Gold 评测数据集"""

    VALID_INTENTS = {
        "simple_answer", "sql_only", "analysis_only",
        "sql_and_analysis", "web_search", "search_and_sql"
    }

    def __init__(self, path: str):
        self.path = Path(path)
        self.samples: List[GoldSample] = self._load()

    def _load(self) -> List[GoldSample]:
        if not self.path.exists():
            print(f"[GoldDataset] 数据集文件不存在: {self.path}")
            return []

        samples = []
        with open(self.path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                try:
                    data = json.loads(line)
                    sample = GoldSample(
                        question=data["question"],
                        expected_intent=data.get("expected_intent", "sql_only"),
                        expected_sql_keywords=data.get("expected_sql_keywords", []),
                        expected_answer_keywords=data.get("expected_answer_keywords", []),
                        category=data.get("category", "general"),
                        difficulty=data.get("difficulty", "medium")
                    )
                    # 验证意图值
                    if sample.expected_intent not in self.VALID_INTENTS:
                        print(f"[GoldDataset] 第{line_num}行意图值无效: {sample.expected_intent}")
                        continue
                    samples.append(sample)
                except json.JSONDecodeError as e:
                    print(f"[GoldDataset] 第{line_num}行 JSON 解析失败: {e}")
                except KeyError as e:
                    print(f"[GoldDataset] 第{line_num}行缺少字段: {e}")

        print(f"[GoldDataset] 加载完成: {len(samples)} 条样本")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    def get_by_category(self, category: str) -> List[GoldSample]:
        return [s for s in self.samples if s.category == category]

    def get_by_difficulty(self, difficulty: str) -> List[GoldSample]:
        return [s for s in self.samples if s.difficulty == difficulty]

    def get_categories(self) -> List[str]:
        return sorted(set(s.category for s in self.samples))

    def get_difficulties(self) -> List[str]:
        return sorted(set(s.difficulty for s in self.samples))
