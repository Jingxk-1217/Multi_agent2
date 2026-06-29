"""
Langfuse 全链路追踪模块

提供非阻塞的 Agent 执行追踪能力，覆盖"意图识别 → SQL 生成 → 最终回答"全链路。
初始化失败或发送异常时静默降级，不影响 Agent 主流程。
"""

from typing import Dict, Optional, Any
import time


class LangfuseTracer:
    """Langfuse 追踪器

    所有 log_* 方法均为非阻塞，内部 try/except 确保追踪失败不影响主流程。
    通过 self.available 属性判断追踪是否可用。
    """

    def __init__(self, config: Dict[str, Any]):
        self.available = False
        self._config = config
        self._client = None

        if not config or not config.get("enabled", False):
            return

        try:
            import langfuse
            public_key = config.get("public_key", "")
            secret_key = config.get("secret_key", "")
            host = config.get("host", "https://cloud.langfuse.com")

            if not public_key or not secret_key:
                print("[Langfuse] 未配置 API Key，追踪不可用")
                return
            if public_key.startswith("${") or secret_key.startswith("${"):
                print("[Langfuse] API Key 为环境变量占位符，追踪不可用")
                return

            self._client = langfuse.Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=host
            )
            self.available = True
            print(f"[Langfuse] 追踪已启用: {host}")
        except ImportError:
            print("[Langfuse] langfuse 未安装，追踪不可用: pip install langfuse")
        except Exception as e:
            print(f"[Langfuse] 初始化失败，追踪不可用: {e}")

    def trace_agent_query(
        self,
        user_id: str,
        question: str,
        thread_id: str = "default"
    ) -> Optional[Dict[str, Any]]:
        """创建 Agent 查询 trace

        Returns:
            包含 trace id 的字典，或 None（追踪不可用时）
        """
        if not self.available or not self._client:
            return None
        try:
            trace = self._client.trace(
                name="agent_query",
                user_id=user_id,
                session_id=thread_id,
                input={"question": question},
                metadata={"thread_id": thread_id}
            )
            return {"id": trace.id}
        except Exception as e:
            print(f"[Langfuse] 创建 trace 失败: {e}")
            return None

    def log_intent(
        self,
        trace_id: str,
        intent: str,
        raw_response: str = "",
        latency_ms: float = 0
    ):
        """记录意图识别结果"""
        if not self.available or not self._client or not trace_id:
            return
        try:
            span = self._client.span(
                trace_id=trace_id,
                name="intent_recognition",
                input={"raw_response": raw_response[:500]},
                output={"intent": intent},
                metadata={"latency_ms": latency_ms}
            )
            span.end()
        except Exception:
            pass

    def log_sql_generation(
        self,
        trace_id: str,
        question: str,
        sql: str,
        schema: str = "",
        retry_count: int = 0,
        success: bool = True,
        latency_ms: float = 0
    ):
        """记录 SQL 生成与纠错"""
        if not self.available or not self._client or not trace_id:
            return
        try:
            span = self._client.span(
                trace_id=trace_id,
                name="sql_generation",
                input={"question": question, "schema": schema[:500]},
                output={"sql": sql, "success": success},
                metadata={
                    "retry_count": retry_count,
                    "latency_ms": latency_ms,
                    "success": success
                }
            )
            span.end()
        except Exception:
            pass

    def log_analysis(
        self,
        trace_id: str,
        analysis_text: str = "",
        chart_generated: bool = False,
        latency_ms: float = 0
    ):
        """记录数据分析结果"""
        if not self.available or not self._client or not trace_id:
            return
        try:
            span = self._client.span(
                trace_id=trace_id,
                name="data_analysis",
                output={"analysis_preview": analysis_text[:300] if analysis_text else ""},
                metadata={"chart_generated": chart_generated, "latency_ms": latency_ms}
            )
            span.end()
        except Exception:
            pass

    def log_search(
        self,
        trace_id: str,
        question: str,
        sources_count: int = 0,
        latency_ms: float = 0
    ):
        """记录联网搜索结果"""
        if not self.available or not self._client or not trace_id:
            return
        try:
            span = self._client.span(
                trace_id=trace_id,
                name="web_search",
                input={"question": question},
                metadata={"sources_count": sources_count, "latency_ms": latency_ms}
            )
            span.end()
        except Exception:
            pass

    def log_answer(
        self,
        trace_id: str,
        final_answer: str,
        latency_ms: float = 0
    ):
        """记录最终回答"""
        if not self.available or not self._client or not trace_id:
            return
        try:
            span = self._client.span(
                trace_id=trace_id,
                name="final_answer",
                output={"answer_preview": final_answer[:500]},
                metadata={"total_latency_ms": latency_ms}
            )
            span.end()
        except Exception:
            pass

    def log_error(
        self,
        trace_id: str,
        node: str,
        error: str
    ):
        """记录错误"""
        if not self.available or not self._client or not trace_id:
            return
        try:
            span = self._client.span(
                trace_id=trace_id,
                name=f"error_{node}",
                output={"error": error[:1000]},
                level="ERROR"
            )
            span.end()
        except Exception:
            pass

    def flush(self):
        """强制刷新待发送的追踪数据"""
        if not self.available or not self._client:
            return
        try:
            self._client.flush()
        except Exception:
            pass
