import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from tavily import TavilyClient
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from llm_cli import LLM          # 自定义 Anthropic LangChain 封装
from State import SearchState    # 状态定义

# ── 初始化 ────────────────────────────────────────────────────────────
load_dotenv()

llm = LLM(temperature=0.5)                                   # 使用 .env 中的环境变量
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# ── 节点定义 ──────────────────────────────────────────────────────────

def understand_query_node(state: SearchState) -> dict:
    """步骤1：理解用户查询并生成搜索关键词"""
    user_message = state["messages"][-1].content

    understand_prompt = f"""分析用户的查询："{user_message}"
请完成两个任务：
1. 简洁总结用户想要了解什么
2. 生成最适合搜索引擎的关键词（中英文均可，要精准）

格式：
理解：[用户需求总结]
搜索词：[最佳搜索关键词]"""

    response = llm.invoke([HumanMessage(content=understand_prompt)])
    response_text = response.content

    # 解析 LLM 输出，提取搜索关键词
    search_query = user_message  # 默认使用原始查询
    if "搜索词：" in response_text:
        search_query = response_text.split("搜索词：")[1].strip()

    display_text = response_text.replace("\n", "  ")
    print(f"💡 理解阶段: 我理解您的需求：{display_text}")

    return {
        "user_query": response_text,
        "search_query": search_query,
        "step": "understood",
        "messages": [AIMessage(content=f"我将为您搜索：{search_query}")],
    }


def tavily_search_node(state: SearchState) -> dict:
    """步骤2：使用 Tavily API 进行真实网络搜索"""
    search_query = state["search_query"]
    try:
        print(f"🔍 正在搜索: {search_query}")
        response = tavily_client.search(
            query=search_query,
            search_depth="basic",
            max_results=5,
            include_answer=True,
        )

        # ── 格式化搜索结果 ───────────────────────────────────────────
        parts = []

        # Tavily 有时会直接提供一个 answer 摘要
        if response.get("answer"):
            parts.append(f"【摘要】\n{response['answer']}\n")

        # 逐条整理搜索结果
        results = response.get("results", [])
        for i, item in enumerate(results, start=1):
            title   = item.get("title", "无标题")
            url     = item.get("url", "")
            content = item.get("content", "").strip()
            parts.append(f"[{i}] {title}\n来源：{url}\n{content}\n")

        search_results = "\n".join(parts) if parts else "未找到相关结果。"
        # ─────────────────────────────────────────────────────────────

        return {
            "search_results": search_results,
            "step": "searched",
            "messages": [AIMessage(content="✅ 搜索完成！正在整理答案...")],
        }

    except Exception as e:
        print(f"❌ 搜索失败: {e}")
        return {
            "search_results": f"搜索失败：{e}",
            "step": "search_failed",
            "messages": [AIMessage(content="❌ 搜索遇到问题，将基于自身知识作答...")],
        }


def generate_answer_node(state: SearchState) -> dict:
    """步骤3：基于搜索结果生成最终答案"""
    if state["step"] == "search_failed":
        # 搜索失败时回退到 LLM 自身知识
        fallback_prompt = (
            f"搜索API暂时不可用，请基于您的知识回答用户的问题：\n"
            f"用户问题：{state['user_query']}"
        )
        response = llm.invoke([HumanMessage(content=fallback_prompt)])
    else:
        answer_prompt = f"""基于以下搜索结果为用户提供完整、准确的答案：

用户问题：{state['user_query']}

搜索结果：
{state['search_results']}

请综合搜索结果，提供准确、有用的回答。如果有多个来源，请适当整合，回答要条理清晰。"""
        response = llm.invoke([HumanMessage(content=answer_prompt)])

    return {
        "final_answer": response.content,
        "step": "completed",
        "messages": [AIMessage(content=response.content)],
    }


# ── 图构建 ────────────────────────────────────────────────────────────

def create_search_assistant():
    workflow = StateGraph(SearchState)

    workflow.add_node("understand", understand_query_node)
    workflow.add_node("search",     tavily_search_node)
    workflow.add_node("answer",     generate_answer_node)

    workflow.add_edge(START,        "understand")
    workflow.add_edge("understand", "search")
    workflow.add_edge("search",     "answer")
    workflow.add_edge("answer",     END)

    memory = InMemorySaver()
    app = workflow.compile(checkpointer=memory)
    return app


# ── 快速测试入口 ──────────────────────────────────────────────────────

if __name__ == "__main__":
    app = create_search_assistant()

    config = {"configurable": {"thread_id": "demo-1"}}
    query  = "明天我要去北京，天气怎么样？有合适的景点吗？"

    print(f"\n{'='*50}")
    print(f"用户提问：{query}")
    print(f"{'='*50}\n")

    result = app.invoke(
        {"messages": [HumanMessage(content=query)]},
        config=config,
    )

    print(f"\n{'='*50}")
    print("最终答案：")
    print(result["final_answer"])
    print(f"{'='*50}\n")