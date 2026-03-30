# Understand-Search-Answer

基于 **LangGraph** 的搜索问答工作流，将复杂任务分解为理解、搜索、回答三个阶段，实现智能化的信息检索与答案生成。

## 核心思想

LangGraph 是 LangChain 生态中的图状态框架，通过**有向图**的方式组织 Agent 工作流程。每个节点代表一个处理步骤，每条边定义执行顺序和数据流向。

```
用户提问 → 理解查询 → 网络搜索 → 生成答案 → 返回结果
              ↓           ↓          ↓
            LLM分析    Tavily API   LLM整合
```

## 工作流程

### 1. 理解查询（Understand Query）

LLM 分析用户原始问题，理解真实意图，并生成优化的搜索关键词。

```
用户问题 → LLM分析 → 需求总结 + 搜索关键词
```

### 2. 网络搜索（ Tavily Search）

使用 Tavily API 执行真实网络搜索，获取相关结果和摘要。

```
搜索词 → Tavily API → 搜索结果 + AI摘要
```

### 3. 生成答案（Generate Answer）

基于搜索结果，LLM 整合信息生成准确、条理清晰的最终答案。

```
搜索结果 + 用户问题 → LLM整合 → 最终答案
```

## LangGraph 核心概念

### 状态（State）

使用 `TypedDict` 定义共享状态，包含执行过程中的所有数据：

```python
class SearchState(TypedDict):
    messages: Annotated[list, add_messages]  # 消息历史（自动追加）
    user_query: str      # LLM 理解后的用户需求
    search_query: str    # 优化后的搜索关键词
    search_results: str  # 搜索返回的结果
    final_answer: str    # 最终答案
    step: str            # 当前步骤标记
```

### 节点（Nodes）

节点是执行特定任务的函数，接收当前状态，返回状态更新：

```python
def understand_query_node(state: SearchState) -> dict:
    # 处理查询理解
    return {"user_query": ..., "search_query": ...}
```

### 边（Edges）

边定义节点之间的连接关系：

- **固定边**：顺序执行，如 `understand → search → answer`
- **条件边**：根据状态动态路由，如循环执行或条件退出

### 检查点（Checkpoint）

使用 `InMemorySaver` 实现状态持久化，支持多轮对话和断点恢复。

## 项目结构

```
understand-search-answer/
├── answer.py       # 主工作流：理解-搜索-回答
├── State.py        # 状态定义（SearchState, AgentState）
├── Nodes.py        # 节点示例：planner_node, executor_node
├── Edges.py        # 边定义：条件路由函数
├── main.py         # 示例：planner-executor 工作流
└── llm_cli.py      # LLM 接口封装
```

## 快速运行

```bash
pip install langchain-core langgraph tavily-python anthropic dotenv
export LLM_API_KEY=your_key
export TAVILY_API_KEY=your_key
export LLM_MODEL_ID=your_model
export LLM_BASE_URL=https://api.minimaxi.com/anthropic
python answer.py
```

## 思考

### LangGraph 的优势

**状态驱动的流程控制**

与传统的线性流程不同，LangGraph 通过共享状态在节点间传递数据，节点可以读取和修改状态，实现灵活的数据流控制。

**条件路由**

通过条件边实现动态分支，节点可以根据当前状态决定下一步走向，支持循环、条件判断等复杂逻辑。

**可视化与调试**

图结构清晰展示了工作流的执行路径，便于理解和调试 Agent 行为。

**持久化支持**

检查点机制使得长时间运行的任务可以中断和恢复，支持多轮会话和状态回溯。

### 与 LangChain Agent 的区别

| 维度 | LangChain Agent | LangGraph |
|------|-----------------|-----------|
| 流程定义 | 基于 Tool + Agent 抽象 | 基于图结构（节点+边） |
| 状态管理 | Agent 的内部状态 | 显式的共享状态对象 |
| 循环控制 | 需要特殊处理 | 原生支持条件循环 |
| 适用场景 | 工具调用型任务 | 复杂多阶段工作流 |
