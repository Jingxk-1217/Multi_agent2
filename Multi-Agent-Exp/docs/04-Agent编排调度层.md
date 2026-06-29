# 04 - Agent 编排调度层（MasterAgent）

## 4.1 定位

本项目的调度核心是 **MasterAgent**（不是独立的主控进程），它运行在 Flask 进程内，基于 LangGraph StateGraph 实现 Agent 工作流的编排、状态管理和子 Agent 协调。

**与 Host/Runner 分离架构的本质差异**：本项目采用**单进程同调模型**——Agent 编排、子 Agent 调用、LLM 推理、数据访问全在同一个 Python 进程中完成。调度不是在进程级别（spawn Runner），而是在**图节点级别**（add_node + conditional_edges）。

```
Flask 进程（单进程）
  └── MasterAgent（编排调度）
        ├── StateGraph 节点路由（7 个节点 + 条件边）
        ├── SqliteSaver 状态持久化
        ├── Session Data 跨节点数据传递
        └── 子 Agent 直接方法调用（非进程间通信）
```

**与参考架构的对比**：

| 维度 | 参考（Host/Runner 分离） | 本项目（单进程同调） |
|------|-------------------------|---------------------|
| 调度粒度 | 进程级（spawn Runner） | 图节点级（conditional_edges） |
| 并发模型 | 队列 + 槽位控制 | Flask 多线程（每请求一个线程） |
| 进程隔离 | 每任务独立子进程 | 无（同进程内) |
| 状态持久化 | Host SQLite 手动写入 | SqliteSaver 自动 checkpoint |
| IPC 通信 | 文件 IPC | MCP stdio_client（仅 SQL Server） |
| 任务队列 | GroupQueue | 无（依赖 Flask 线程池） |
| 定时任务 | TaskScheduler cron/interval | 无（评测为手动触发） |

---

## 4.2 技术选型

| 维度 | 技术选型 |
|------|----------|
| 图编排引擎 | LangGraph StateGraph |
| 状态持久化 | SqliteSaver（LangGraph checkpointer） |
| 节点定义 | Python 方法（`_intent_node`, `_call_sql_node` 等） |
| 路由机制 | `add_conditional_edges` + 路由函数 `_route_after_intent` |
| 跨节点数据传递 | `MasterAgentState` TypedDict + `session_data` dict |
| 流式事件推送 | Python Generator（`yield SSE event`） |
| 子 Agent 通信 | Python 方法调用（同步，返回值结构化 Dict） |
| 外部服务调用 | MCP stdio_client（SQL Server） / HTTP（LLM API、Tavily） |

---

## 4.3 核心调度模块

| 模块 | 文件 | 行数 | 职责 |
|------|------|------|------|
| StateGraph 工作流 | `agents/master_agent.py::_build_graph()` | ~45 | 定义 7 个处理节点 + 条件路由边 |
| 意图路由 | `agents/master_agent.py::_intent_node()` + `_route_after_intent()` | ~55 | 6 种意图识别 + 路由分发 + 优雅降级 |
| 查询执行（阻塞） | `agents/master_agent.py::query()` | ~60 | 完整工作流调用 + Langfuse 追踪埋点 |
| 流式执行 | `agents/master_agent.py::stream_query()` | ~200 | 手动编排节点执行 + SSE 事件生成 |
| 会话数据管理 | `agents/master_agent.py::session_data` | dict | 跨节点缓存：SQL 结果、分析结果 |
| 对话历史压缩 | `agents/master_agent.py::_get_conversation_history()` | ~35 | 超阈值自动触发 LLM 摘要 |
| 记忆提取 | `agents/master_agent.py::_extract_and_save_memory()` | ~20 | 轮次 ≥6 时提取偏好/知识 |

---

## 4.4 StateGraph 图编排

### 4.4.1 图结构

```
                     ┌─────────────┐
                     │   intent    │  入口节点
                     │  识别节点   │
                     └──────┬──────┘
                            │
                   ┌────────┴────────┐
                   │ 条件路由        │
                   │ _route_after_   │
                   │ intent()        │
                   └────────┬────────┘
                            │
        ┌───────┬───────┬───┴───┬───────┬───────┐
        ▼       ▼       ▼       ▼       ▼       ▼
   simple   call_   call_   call_   call_   call_
   _answer  sql     analysis both   web     search
        │    │       │       │    search   _and_sql
        │    │       │       │       │       │
        │    └───────┴───────┴───────┴───────┘
        │                    │
        ▼                    ▼
      [END]            summarize
                       汇总节点
                          │
                          ▼
                        [END]
```

### 4.4.2 代码实现

```python
def _build_graph(self) -> StateGraph:
    workflow = StateGraph(MasterAgentState)

    # 注册 7 个处理节点
    workflow.add_node("intent", self._intent_node)
    workflow.add_node("simple_answer", self._simple_answer_node)
    workflow.add_node("call_sql", self._call_sql_node)
    workflow.add_node("call_analysis", self._call_analysis_node)
    workflow.add_node("call_both", self._call_both_node)
    workflow.add_node("call_web_search", self._call_web_search_node)
    workflow.add_node("call_search_and_sql", self._call_search_and_sql_node)
    workflow.add_node("summarize", self._summarize_node)

    workflow.set_entry_point("intent")

    # 条件路由：6 种意图 → 6 条路径
    workflow.add_conditional_edges(
        "intent",
        self._route_after_intent,
        {
            "simple_answer": "simple_answer",
            "sql_only": "call_sql",
            "analysis_only": "call_analysis",
            "sql_and_analysis": "call_both",
            "web_search": "call_web_search",
            "search_and_sql": "call_search_and_sql"
        }
    )

    # 所有执行路径汇聚到 summarize
    workflow.add_edge("simple_answer", END)
    workflow.add_edge("call_sql", "summarize")
    workflow.add_edge("call_analysis", "summarize")
    workflow.add_edge("call_both", "summarize")
    workflow.add_edge("call_web_search", "summarize")
    workflow.add_edge("call_search_and_sql", "summarize")
    workflow.add_edge("summarize", END)

    return workflow.compile(checkpointer=self.memory)
```

### 4.4.3 节点职责矩阵

| 节点 | 触发意图 | 调用子 Agent | 写入 State | 读取 State |
|------|---------|-------------|-----------|-----------|
| `intent` | 全部 | LLM（意图识别） | `intent`, `metadata.intent_response` | `user_question`, `messages` |
| `simple_answer` | simple_answer | 无（硬编码回复） | `final_answer` | `user_question` |
| `call_sql` | sql_only | SQLQueryAgent | `sql_result`, `metadata.sql_result` | `user_question` |
| `call_analysis` | analysis_only | DataAnalysisAgent | `analysis_result` | `sql_result.data`, `session_data` |
| `call_both` | sql_and_analysis | SQL + Analysis（串行） | `sql_result`, `analysis_result` | `user_question` |
| `call_web_search` | web_search | WebSearchAgent | `search_result` | `user_question` |
| `call_search_and_sql` | search_and_sql | SQL + Search（串行） | `sql_result`, `search_result` | `user_question` |
| `summarize` | sql_only ~ search_and_sql | LLM（汇总生成） | `final_answer` | 所有 result 字段 |

---

## 4.5 两种执行模式

### 4.5.1 阻塞模式（query）

```python
def query(self, question, thread_id, user_id):
    # 1. 构造初始状态
    initial_state = {"messages": [...], "user_question": question, ...}

    # 2. 调用 LangGraph（自动走完整张图、自动 checkpoint）
    config = {"configurable": {"thread_id": thread_id}}
    final_state = self.graph.invoke(initial_state, config)

    # 3. 提取最终回答
    answer = final_state.get("final_answer")

    # 4. 记忆提取 + Langfuse 追踪
    return answer
```

**特点**：调用方阻塞等待完整结果；适合 CLI 和非实时场景。

### 4.5.2 流式模式（stream_query）

```python
def stream_query(self, question, thread_id, user_id):
    # yield SSE: status
    # → 手动执行意图识别 → yield SSE: intent
    # → 根据意图手动调用对应子 Agent
    #   → yield SSE: sql / sources / chart
    # → LLM 流式汇总
    #   → for chunk in llm.stream(prompt):
    #       yield SSE: chunk（状态机过滤 <think>）
    # → yield SSE: done
    # → SqliteSaver 保存 + 记忆提取
```

**特点**：绕过 `graph.invoke()` 的黑盒执行，改为**手动编排节点 + 流式产出事件**，在每个节点执行间隙插入 SSE 推送。这是本项目与纯 LangGraph 用法的最大差异点。

### 4.5.3 为什么 stream_query 不走 graph.stream()？

LangGraph 内置的 `graph.stream()` 是在每个节点完成后推送状态变更，但粒度太粗——无法在 LLM 流式输出阶段逐 token 推送。本项目的 SSE 体验要求"打字机效果"，所以选择手动编排：

- 意图识别节点：直接用 `self.llm.invoke()`（非流式，因为只需一个意图标签）
- 子 Agent 执行：直接调用方法，在结果返回后 yield SQL/chart 事件
- LLM 汇总：用 `self.llm.stream()` 逐 token yield chunk

---

## 4.6 会话与状态管理

### 4.6.1 SqliteSaver 持久化机制

```python
# 每次 graph.invoke() / graph.update_state() 自动持久化
config = {"configurable": {"thread_id": f"{user_id}_{session_id}"}}

# 写入
self.graph.invoke(initial_state, config)      # 自动 checkpoint
self.graph.update_state(config, {"messages": new_messages})  # 手动更新

# 读取
snapshot = self.graph.get_state(config)        # 恢复历史状态
```

- **持久化内容**：完整的 `MasterAgentState`（messages、intent、sql_result 等）
- **隔离键**：`thread_id = "{user_id}_{session_id}"`，不同用户不同会话完全隔离
- **重启恢复**：SqliteSaver 基于 SQLite 文件，服务重启后对话历史不丢失

### 4.6.2 session_data 跨节点缓存

```python
self.session_data: Dict[str, Dict] = {}

# call_sql 节点：保存查询结果
self.session_data[thread_id]["last_sql_result"] = sql_result

# call_analysis 节点：读取历史查询结果
data_to_analyze = self.session_data[thread_id].get("last_sql_result", {})

# call_search_and_sql 节点：保存搜索结果
self.session_data[thread_id]["last_search_result"] = search_result
```

**用途**：当用户连续提问时（如先查数据、再说"分析一下"），`analysis_only` 意图需要读取上一轮的 SQL 结果。`session_data` 在内存中缓存，补充 StateGraph 的单次调用边界。

### 4.6.3 状态生命周期

```
用户登录 → system.login(user_id)
    ├── 创建 session_id (UUID)
    └── 加载长期记忆

首次查询 → graph.invoke(state, config)
    ├── SqliteSaver 创建新 thread 记录
    └── 执行完整工作流

后续查询 → graph.invoke(state, config)
    ├── SqliteSaver 读取历史 messages
    ├── 意图识别注入对话历史
    └── 追加新 messages 到 checkpoint

新会话 → system.new_session()
    ├── 新 session_id（新 thread）
    ├── 旧 thread 的 checkpoint 保留在 SQLite
    └── session_data 清空，长期记忆不受影响

服务重启 → 重新登录 + 复用已有 thread_id
    └── SqliteSaver 从 SQLite 恢复历史
```

---

## 4.7 路由降级策略

### 4.7.1 降级触发条件

```python
def _route_after_intent(self, state):
    intent = state.get("intent", "simple_answer")

    # search_and_sql / web_search 意图 → 但搜索不可用 → 降级
    if intent in ("web_search", "search_and_sql") and not self.search_agent.available:
        state["final_answer"] = "联网搜索功能暂未启用。请配置 TAVILY_API_KEY..."
        return "simple_answer"

    return intent
```

### 4.7.2 全链路降级表

| 降级场景 | 原始行为 | 降级行为 | 用户感知 |
|---------|---------|---------|---------|
| Tavily 未配置 | web_search / search_and_sql | simple_answer + 提示配置 | "请配置 TAVILY_API_KEY" |
| Chroma 不可用 | 向量语义检索 | SQLite LIKE 关键词匹配 | 无感知（召回稍差） |
| Embedding 模型加载失败 | 文本向量化 | VectorStore 不可用，回退 LIKE | 无感知 |
| Langfuse 不可用 | 全链路追踪 | 所有 log_* 变 no-op | 无感知 |
| LLM 意图识别失败 | 6 种意图路由 | simple_answer 兜底 | 得到通用回复 |

---

## 4.8 子 Agent 通信契约

### 4.8.1 通信方式

本项目中 Agent 之间**不走 MCP、不走 HTTP、不走消息队列**，而是通过 Python 方法调用 + TypedDict 状态字段：

```
MasterAgent._call_sql_node(state)
    │
    ├── sql_result = self.sql_agent.query(question)
    │       └── 返回：{"sql": "...", "data": "[...]", "error": None, "retry_count": 0}
    │
    └── state["sql_result"] = sql_result

MasterAgent._call_analysis_node(state)
    │
    ├── data = state["sql_result"]["data"]
    ├── analysis_result = self.analysis_agent.analyze(data, question)
    │       └── 返回：{"analysis": "...", "chart": {...}, "error": None}
    │
    └── state["analysis_result"] = analysis_result
```

### 4.8.2 契约规范化

每个子 Agent 的返回值都是结构化 Dict，包含固定的三个字段：

| 子 Agent | 方法 | 返回 Dict 结构 |
|----------|------|---------------|
| SQLQueryAgent | `query(question) → Dict` | `{sql, data, error, retry_count}` |
| DataAnalysisAgent | `analyze(data, context) → Dict` | `{analysis, chart, error}` |
| WebSearchAgent | `search(question) → Dict` | `{answer, sources, error}` |
| WebSearchAgent | `search_and_compare(question, sql_data) → Dict` | `{answer, sources, error}` |

所有 Dict 通过 `state["sql_result"]` / `state["analysis_result"]` / `state["search_result"]` 在节点间传递。`summarize` 节点统一消费这三个字段。

### 4.8.3 仅有的进程间通信：MCP SQL Server

```python
# SQLQueryAgent._execute_sql_via_mcp()
async with stdio_client(server_params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool("execute_sql", arguments={"sql": sql})
        return result.content[0].text
```

这是项目中唯一的子进程通信——SQL Server 通过 FastMCP 注册 `execute_sql` 工具，Agent 通过 MCP stdio_client 调用。选择 MCP 而非直接 import sqlite3 的原因：解耦数据访问层，未来可替换为 MySQL/PostgreSQL MCP Server 而 Agent 端零改动。

---

## 4.9 对话历史压缩

### 4.9.1 压缩阈值与算法

```
消息数 ≤ 10 条 + token ≤ 1000 → 保留原始对话历史
消息数 > 10 条 或 token > 1000 → 调用 LLM 生成 ≤300 字摘要
压缩失败                        → 取最近 20 行对话
```

```python
def _get_conversation_history(self, state):
    messages = state.get("messages", [])
    if len(messages) <= 1:
        return ""

    history_text = self._format_messages(messages[:-1])

    if len(messages) <= 11:
        return history_text

    estimated_tokens = len(history_text) / 2.5
    if estimated_tokens <= self.short_term_max_tokens:
        return history_text

    return self._compress_history_with_llm(history_text)
```

### 4.9.2 摘要质量保障

LLM 摘要 prompt 明确要求保留四类信息：
1. 关键事实和数据（查询的部门、员工、数据结果）
2. 用户关注点和偏好
3. 重要的上下文信息
4. 不超过 300 字

---

## 4.10 缺失能力说明（诚实标注）

以下能力在当前项目中**未实现**，标注为可选改进方向：

| 能力 | 状态 | 说明 |
|------|------|------|
| 并发任务队列 | ❌ 未实现 | 依赖 Flask 默认线程池，无槽位控制和优先级 |
| 定时任务调度 | ❌ 未实现 | 评测为手动 `python -m evaluation.cli` 触发 |
| 任务状态机（Pending→Running→Done） | ❌ 未实现 | 无显式任务生命周期管理 |
| Agent 进程隔离 | ❌ 未实现 | 所有 Agent 在同一进程，无 sandbox 隔离 |
| 确认/回写机制 | ❌ 未实现 | 无人工确认环节，查询结果直接返回 |
| SSE replay（断线重连） | ❌ 未实现 | 事件无序号，断线后无法重放 |
| 监控与告警 | ❌ 未实现 | 无耗时/错误率监控 |

**设计原因**：本项目定位是个人/小团队使用的数据查询工具，而非企业级多租户平台。单进程同调的简单性在 100 用户以下场景中收益大于损失。如果未来需要多租户高并发，最直接的改造方向是"引入任务队列 + Agent 进程隔离"，但当前的 StateGraph 编排逻辑可以完全保留。
