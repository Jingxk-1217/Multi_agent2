# 05 - 子 Agent 执行层

## 5.1 定位

本项目的执行层由**三个子 Agent 组成**，它们不是独立进程，而是由 MasterAgent 通过 Python 方法调用直接驱动的功能模块。每个子 Agent 负责一项单一、明确的能力，返回结构化 Dict。

**与参考架构（Agent Runner 子进程）的核心差异**：

| 维度 | 参考（Agent Runner 子进程） | 本项目（子 Agent 方法调用） |
|------|---------------------------|---------------------------|
| 启动方式 | Host spawn 子进程 | MasterAgent 直接实例化 |
| 通信方式 | stdin/stdout + OUTPUT_START/END 协议 | Python 方法调用，返回 Dict |
| 隔离级别 | 独立进程，独立 HOME | 同进程，无 sandbox |
| Agent SDK | Claude Agent SDK → CLI 子进程 | LangChain ChatOpenAI 直接调用 API |
| MCP 角色 | CLI 启动 MCP Server | SQL Agent 通过 stdio_client 调用 MCP |
| 会话管理 | SDK/CLI 内部管理 | LangGraph SqliteSaver 管理 |
| 工具调用 | Claude tool_use → MCP | 代码显式调用（非 LLM 自主选择工具） |

```
MasterAgent（编排层）
    │
    ├── Python 方法调用 ──► SQLQueryAgent
    │                        └── MCP stdio_client ──► FastMCP SQL Server（子进程）
    │
    ├── Python 方法调用 ──► DataAnalysisAgent
    │                        └── LLM 调用 ──► DeepSeek API
    │
    └── Python 方法调用 ──► WebSearchAgent
                             ├── TavilySearch ──► Tavily API
                             └── LLM 调用 ──► DeepSeek API
```

---

## 5.2 技术选型

| 维度 | 技术选型 |
|------|----------|
| Agent 调用 | Python 方法调用（同步） |
| LLM 推理 | LangChain ChatOpenAI（DeepSeek API） |
| NL2SQL | Few-shot Prompt + Reflection 纠错 |
| SQL 执行 | MCP stdio_client → FastMCP SQL Server（唯一子进程） |
| 数据分析 | LLM 统计洞察 + ECharts 图表配置生成 |
| 联网搜索 | TavilySearch（langchain-tavily 封装） |
| 搜索+SQL 联合 | 串行调用 SQL + Tavily → LLM 联合分析 |

---

## 5.3 三个子 Agent 概览

| 子 Agent | 文件 | 行数 | 核心能力 | 外部依赖 |
|----------|------|------|---------|---------|
| SQLQueryAgent | `agents/sql_agent.py` | ~235 | NL2SQL 生成、Reflection 自纠错、MCP 执行 | DeepSeek API, MCP SQL Server |
| DataAnalysisAgent | `agents/analysis_agent.py` | ~185 | 数据洞察、图表类型选择、ECharts 配置生成 | DeepSeek API |
| WebSearchAgent | `agents/search_agent.py` | ~220 | Tavily 搜索、多格式兼容、搜索+SQL 联合对比 | Tavily API, DeepSeek API |

---

## 5.4 SQLQueryAgent — NL2SQL + 自纠错

### 5.4.1 执行流程

```
用户问题
    │
    ▼
┌─────────────────┐
│ _generate_sql() │  ① Few-shot Prompt 生成 SQL
│  读取 Schema    │     - 3 个 Few-shot 示例
│  注入示例       │     - 完整表结构描述
└────────┬────────┘
         │ sql
         ▼
┌─────────────────┐
│ _clean_sql()    │  ② SQL 清洗
│  移除 ``` 标记  │     - 去除 markdown 包裹
│  移除前缀       │     - 去除 "SQL：" 等前缀
└────────┬────────┘
         │ cleaned sql
         ▼
┌──────────────────────────────┐
│ _execute_sql_via_mcp(sql)    │  ③ MCP 执行
│  async with stdio_client:    │     - 启动 FastMCP 子进程
│    session.call_tool(        │     - 调用 execute_sql 工具
│      "execute_sql", sql)     │     - 返回 JSON 结果
└────────┬─────────────────────┘
         │
    ┌────┴────┐
    │ 成功？   │
    └────┬────┘
  失败   │   成功
    ▼    │    ▼
┌──────────────────┐  ┌──────────┐
│ _correct_sql()   │  │ 返回结果  │
│ 错误回灌 LLM      │  └──────────┘
│ Schema + 原SQL   │
│ + 错误信息       │
│ + 常见错误清单   │
└────────┬─────────┘
         │ corrected sql
         │ (retry_count + 1)
         ▼
   重试（最多 3 次）
```

### 5.4.2 Reflection 纠错 Prompt 设计

```python
prompt = f"""你是SQL专家，需要修复出错的SQL。第{attempt}次修复。

数据库Schema：{schema}
用户问题：{question}
出错的SQL：{original_sql}
错误信息：{error_msg}

常见错误类型：
- 表名/列名拼写 → 对照Schema
- 语法错误 → 检查SQL语法
- 数据类型不匹配 → 检查字段类型
- 缺少JOIN条件 → 补充关联条件

直接返回修复后的SQL，不要解释。"""
```

**为什么有效**：LLM 从数据库报错原文（如 `no such column: salary`）中能精准定位问题，比盲目的"重新生成"有效得多。常见错误清单相当于给 LLM 一个排查 checklist。

### 5.4.3 MCP 调用细节

```python
async def _execute_sql_via_mcp(self, sql):
    mcp_script = Path(__file__).parent.parent / "mcp_sql_server.py"
    server_params = StdioServerParameters(
        command=sys.executable,    # python
        args=[str(mcp_script)]     # mcp_sql_server.py
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("execute_sql", arguments={"sql": sql})
            return result.content[0].text
```

每次查询都会启动一个新的 MCP 子进程，查询完成后自动释放。`_run_async()` 包装处理了已有事件循环（httpx/openai）的兼容问题。

### 5.4.4 返回结构

```python
{
    "sql": "SELECT d.dept_name, AVG(s.base_salary + s.bonus) ...",
    "data": "[{\"dept_name\": \"研发部\", \"avg_salary\": 20854}, ...]",
    "error": None,
    "retry_count": 0   # 0=首次成功, 1/2/3=经过纠错
}
```

---

## 5.5 DataAnalysisAgent — 分析 + 图表

### 5.5.1 执行流程

```
查询结果 JSON
    │
    ▼
┌─────────────────────┐
│ _parse_data()       │  ① 解析 JSON
└────────┬────────────┘
         │ parsed data
         ▼
┌──────────────────────┐
│ _prepare_data_summary│  ② 生成数据摘要
│ · 记录数             │     - 统计数值字段
│ · 数值字段统计       │       (min/max/avg)
│ · 数据示例           │     - 展示前3条
└────────┬─────────────┘
         │ summary
         ▼
    ┌────┴──────────────┐
    │                    │
    ▼                    ▼
┌──────────────┐  ┌──────────────────┐
│ 文字分析     │  │ _should_generate │  ③ 图表判定
│ LLM 生成：   │  │ _chart()         │     - ≥2 条记录
│ · 数据概览   │  │                  │     - 含数值字段
│ · 关键发现   │  └────────┬─────────┘
│ · 趋势分析   │           │ true
│ · 异常检测   │           ▼
│ · 洞察建议   │  ┌──────────────────┐
└──────────────┘  │ _generate_chart_ │  ④ 图表配置
                  │ config()         │     LLM 自主选图
                  │ LLM 生成：       │     bar/line/pie
                  │ ECharts option   │     最多传20条数据
                  └──────────────────┘
```

### 5.5.2 图表类型选择策略

```python
# 图表配置 prompt 关键指令
"""选择最适合的图表类型：
   - 柱状图(bar)：分类对比（各部门薪资）
   - 折线图(line)：趋势变化（月度变化）
   - 饼图(pie)：占比分布（部门人数占比）

   只返回纯JSON，不要代码块标记"""
```

LLM 根据数据特征自主决策，不硬编码规则。失败时返回 `None`，不影响文字分析结果。

### 5.5.3 返回结构

```python
{
    "analysis": "### 数据概览\n研发部共12名员工...\n### 关键发现\n...",
    "chart": {                          # 仅当数据适合可视化时
        "title": {"text": "各部门平均薪资"},
        "xAxis": {"data": ["研发部", "产品部", "设计部"]},
        "series": [{"type": "bar", "data": [20854, 23176, 21514]}]
    },
    "error": None
}
```

---

## 5.6 WebSearchAgent — 搜索 + 联合对比

### 5.6.1 优雅降级设计

```python
def _init_search_tool(self, api_key):
    effective_key = api_key or os.getenv("TAVILY_API_KEY", "")
    if not effective_key or effective_key.startswith("${"):
        print("[DeepSearch] 未配置 TAVILY_API_KEY，联网搜索功能不可用。")
        return  # self.available 保持 False

    try:
        os.environ["TAVILY_API_KEY"] = effective_key
        from langchain_tavily import TavilySearch
        self.search_tool = TavilySearch(max_results=5)
        self.available = True
    except Exception as e:
        print(f"[DeepSearch] 初始化失败: {e}")
```

**关键**：初始化失败时 `self.available = False`，MasterAgent 的路由函数检测到不可用后自动降级为 `simple_answer`，系统零报错。

### 5.6.2 两种搜索模式

| 模式 | 方法 | 输入 | 输出 | 适用场景 |
|------|------|------|------|---------|
| 纯搜索 | `search(question)` | 问题文本 | `{answer, sources, error}` | "Python 最新版本" |
| 联合对比 | `search_and_compare(question, sql_data)` | 问题 + 内部数据 JSON | `{answer, sources, error}` | "内部薪资 vs 行业水平" |

### 5.6.3 多格式兼容

Tavily API 返回值格式不统一（新旧版本差异），`_invoke_search()` 统一处理：

```python
# 新版返回 dict（含 "results" 列表）
if isinstance(invoke_result, dict):
    results = invoke_result.get("results", [])

# tuple (content_str, artifact_list)
elif isinstance(invoke_result, tuple) and len(invoke_result) == 2:
    content_str, artifact = invoke_result

# list of dicts
elif isinstance(invoke_result, list):
    ...

# 纯字符串
elif isinstance(invoke_result, str):
    ...
```

### 5.6.4 联合分析 Prompt 设计

```python
"""你是数据分析专家，将行业外部数据与公司内部数据进行对比分析。

【行业/外部数据（联网搜索）】{search_results}
【公司内部数据（数据库查询）】{sql_results}

请进行深度对比分析：
1. 内外部数据概况：简述两个来源的关键数字
2. 对比分析：公司数据与行业数据的差距或优势
3. 亮点与问题：公司在行业中的位置
4. 建议：基于对比结果的可操作建议

请结构化呈现，突出对比结论。"""
```

---

## 5.7 子 Agent 间通信契约

### 5.7.1 调用模式

本项目中子 Agent 之间不直接通信，全部通过 MasterAgent 中转：

```
MasterAgent
    │
    ├── call_both 节点：
    │     ① sql_result = self.sql_agent.query(question)
    │     ② state["sql_result"] = sql_result
    │     ③ analysis_result = self.analysis_agent.analyze(sql_result["data"], question)
    │     ④ state["analysis_result"] = analysis_result
    │
    └── call_search_and_sql 节点：
          ① sql_result = self.sql_agent.query(question)
          ② state["sql_result"] = sql_result
          ③ search_result = self.search_agent.search_and_compare(question, sql_result["data"])
          ④ state["search_result"] = search_result
```

### 5.7.2 契约对比

| 维度 | 本项目 | 参考（结构化 Finding） |
|------|--------|----------------------|
| 输出格式 | Dict: `{sql, data, error}` | JSON Finding: `{severity, file, line, issue, confidence}` |
| 精度要求 | 数据查询结果（容忍空） | 诊断结论（需要置信度） |
| 并发模式 | 串行（先 SQL 后分析） | 并行 Worker + 串行 Leader |
| 聚合方式 | summarize 节点 LLM 汇总 | Leader Agent 去重/排序/聚合 |

**为什么本项目不是并行**：数据查询场景有强依赖——分析需要 SQL 结果、联合对比需要 SQL 结果。SQL 失败时分析没有意义，并行反而浪费 API 调用。

---

## 5.8 仅有的子进程：MCP SQL Server

```python
# mcp_sql_server.py
mcp = FastMCP("sql-query-server")

@mcp.tool()
def execute_sql(sql: str) -> str:
    """执行SQL查询，返回JSON格式的查询结果"""
    return _execute_sqlite(sql)
```

这是项目中唯一以子进程形式运行的外部服务，选择 MCP 协议的原因：
1. **解耦数据源**：新增 MySQL/PostgreSQL 只需新写一个 MCP Server，Agent 端零改动
2. **安全隔离**：SQL 执行在独立进程中，即使崩溃不影响 Agent 主进程
3. **标准化接口**：`call_tool("execute_sql", {"sql": "..."})` 是 MCP 标准协议，工具可发现、可描述

### SQL Server 的安全限制

- 仅执行 SELECT 查询（工具描述中隐含约束）
- 错误信息不暴露数据库路径和内部结构
- 连接在查询完成后立即关闭

---

## 5.9 缺失能力说明

| 能力 | 状态 | 说明 |
|------|------|------|
| Agent 进程隔离 | ❌ | 三个子 Agent 同进程运行 |
| 工具自主选择（tool_use） | ❌ | LLM 不自主调用工具，代码显式编排 |
| 子 Agent 并行执行 | ❌ | 有强依赖（分析需要 SQL 结果） |
| 结构化 Finding + 置信度 | 部分 | Analysis 有统计数字但无置信度评分 |
| 写操作确认机制 | ❌ | 无写操作（系统只读） |
| MCP 多 Server | 1 个 | 仅 SQL Server |

**设计取舍**：本项目场景是"自然语言 → 数据查询 → 分析展示"，不是"AI 自主编程调试"。不需要 Agent 自主决定调用哪个工具，因为流程是固定的。工具自主选择（function calling）在本场景中增加延迟和不确定性，没有实际收益。
