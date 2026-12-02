"""RAG 流水线 —— 用 LangGraph 编排"检索 → 评估 → 重写 → 再检索"的流程。

【LangGraph 是什么】
    LangChain 家族里做"流程编排"的库。把每一步写成一个函数（节点），再用边把它们连成一张图，
    运行时沿着图依次执行。可以理解成一个轻量的工作流引擎 / 状态机。

【本项目的图结构】

        retrieve_initial     初次检索：原始问题 → 召回 / 合并 / 精排
                 │
                 ▼
        grade_documents      相关性评估：让 LLM 判断"检索到的内容和问题相关吗？"
                 │
        ┌────────┴───────┐
      相关(yes)        不相关(no)
        │                  │
        ▼                  ▼
       END          rewrite_question    查询重写：选一种扩展策略，生成更好的查询
    (直接去回答)           │
                           ▼
                 retrieve_expanded      二次检索：用重写后的查询再检索一遍
                           │
                           ▼
                          END

    说明：图里没有"生成回答"这个节点。图跑完后，最终结果在 state 的 docs / context 里，
    由调用方（Agent，见 tools.search_knowledge_base）把它们交给 LLM 生成回答。

【节点之间怎么传数据】
    所有节点共用一个"状态字典"（RAGState）。每个节点：读入完整 state → 返回一个"要更新的字段子集"。
    LangGraph 负责把返回的字段合并回 state，再传给下一个节点。

【Python / LangChain 写法说明】
    TypedDict                   给字典声明字段类型。RAGState 相当于一个"所有字段都可空的 DTO"
    Literal["a", "b"]           取值只能是这几个字符串之一，相当于枚举
    BaseModel + Field           pydantic 数据模型，用来约束 LLM 的输出格式
    with_structured_output(类)  让 LLM 按这个类的结构输出，直接拿到一个对象
                                （相当于让 LLM 返回 JSON 并自动反序列化成对象）
    lambda state: ...           匿名函数，相当于 Java 的 state -> ...
"""
from typing import Literal, TypedDict, List, Optional
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

from rag_utils import (
    retrieve_documents,
    step_back_expand,
    generate_hypothetical_document,
    dedupe_documents,
    retrieval_trace_fields,
    merge_retrieval_trace,
)
# emit_rag_step：把检索进度实时推给前端（显示"正在检索知识库..."这类提示）
from tools import emit_rag_step

load_dotenv()

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")
# 做相关性评估用的模型（可以和主模型不同），默认 gpt-4.1
GRADE_MODEL = os.getenv("GRADE_MODEL", "gpt-4.1")

# 两个 LLM 实例的缓存：先置空，第一次用到时才创建（懒加载）
_grader_model = None
_router_model = None


def _get_grader_model():
    """获取"相关性评估"用的 LLM 实例（懒加载）。没配 Key 或模型名时返回 None。"""
    global _grader_model
    if not API_KEY or not GRADE_MODEL:
        return None
    if _grader_model is None:
        _grader_model = init_chat_model(
            model=GRADE_MODEL,
            model_provider="openai",      # 走 OpenAI 兼容接口（base_url 指向实际的服务地址）
            api_key=API_KEY,
            base_url=BASE_URL,
            temperature=0,                # 评估要稳定，温度设为 0
            stream_usage=True,
        )
    return _grader_model


def _get_router_model():
    """获取"重写策略选择"用的 LLM 实例（懒加载）。没配 Key 或模型名时返回 None。"""
    global _router_model
    if not API_KEY or not MODEL:
        return None
    if _router_model is None:
        _router_model = init_chat_model(
            model=MODEL,
            model_provider="openai",
            api_key=API_KEY,
            base_url=BASE_URL,
            temperature=0,
            stream_usage=True,
        )
    return _router_model


# 相关性评估的提示词模板。{context} 和 {question} 是占位符，用的时候 str.format(...) 填入
GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n "
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."
)


class GradeDocuments(BaseModel):
    """Grade documents using a binary score for relevance check."""

    # Field(description=...)：告诉 LLM 这个字段该填什么（描述会随请求发给模型）
    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )


class RewriteStrategy(BaseModel):
    """Choose a query expansion strategy."""

    strategy: Literal["step_back", "hyde", "complex"]


# 整张图共用的状态结构。每个字段都对应流程中的某个中间结果
class RAGState(TypedDict):
    question: str                            # 用户原始问题
    query: str                               # 当前用于检索的查询
    context: str                             # 检索结果拼成的上下文文本（最终交给 LLM）
    docs: List[dict]                         # 检索到的块
    route: Optional[str]                     # 评估后的走向：generate_answer / rewrite_question
    expansion_type: Optional[str]            # 查询扩展策略：step_back / hyde / complex
    expanded_query: Optional[str]            # Step-back 扩展后的查询
    step_back_question: Optional[str]        # 退步问题
    step_back_answer: Optional[str]          # 退步问题的答案
    hypothetical_doc: Optional[str]          # HyDE 生成的假设性文档
    rag_trace: Optional[dict]                # 检索过程的追踪信息（最终返回给前端展示）


def _format_docs(docs: List[dict]) -> str:
    """把检索到的块拼成一段文本，每块形如"[序号] 文件名 (Page 页码):\\n正文"，块之间用分隔线隔开。"""
    if not docs:
        return ""
    chunks = []
    # enumerate(docs, 1)：遍历时带上从 1 开始的序号
    for i, doc in enumerate(docs, 1):
        source = doc.get("filename", "Unknown")
        page = doc.get("page_number", "N/A")
        text = doc.get("text", "")
        chunks.append(f"[{i}] {source} (Page {page}):\n{text}")
    return "\n\n---\n\n".join(chunks)


# ==================== 节点 1：初次检索 ====================
def retrieve_initial(state: RAGState) -> RAGState:
    """用用户原始问题做一次完整检索（召回 → 合并 → 精排）"""
    query = state["question"]
    emit_rag_step("🔍", "正在检索知识库...", f"查询: {query[:50]}")
    # top_k=5：最终要 5 个片段
    retrieved = retrieve_documents(query, top_k=5)
    results = retrieved.get("docs", [])
    retrieve_meta = retrieved.get("meta", {})
    context = _format_docs(results)
    # 下面几行把检索内部的统计信息推给前端展示
    emit_rag_step(
        "🧱",
        "三级分块检索",
        (
            f"叶子层 L{retrieve_meta.get('leaf_retrieve_level', 3)} 召回，"
            f"候选 {retrieve_meta.get('candidate_k', 0)}"
        ),
    )
    emit_rag_step(
        "🧩",
        "Auto-merging 合并",
        (
            f"启用: {bool(retrieve_meta.get('auto_merge_enabled'))}，"
            f"应用: {bool(retrieve_meta.get('auto_merge_applied'))}，"
            f"替换片段: {retrieve_meta.get('auto_merge_replaced_chunks', 0)}"
        ),
    )
    emit_rag_step("✅", f"检索完成，找到 {len(results)} 个片段", f"模式: {retrieve_meta.get('retrieval_mode', 'hybrid')}")
    # 记录追踪信息。**retrieval_trace_fields(...) 把检索指标展开并进这个字典
    rag_trace = {
        "tool_used": True,
        "tool_name": "search_knowledge_base",
        "query": query,
        "expanded_query": query,
        "retrieved_chunks": results,
        "initial_retrieved_chunks": results,
        "retrieval_stage": "initial",
        **retrieval_trace_fields(retrieve_meta),
    }
    # 只返回"要更新的字段"，LangGraph 会把它们合并进 state
    return {
        "query": query,
        "docs": results,
        "context": context,
        "rag_trace": rag_trace,
    }


# ==================== 节点 2：相关性评估 ====================
def grade_documents_node(state: RAGState) -> RAGState:
    """让 LLM 判断检索结果和问题是否相关，决定后面走哪条路（门控）"""
    grader = _get_grader_model()
    emit_rag_step("📊", "正在评估文档相关性...")
    if not grader:
        # 没有评估模型：无法判断，保守起见一律走"重写查询"这条路
        grade_update = {
            "grade_score": "unknown",
            "grade_route": "rewrite_question",
            "rewrite_needed": True,
        }
        rag_trace = state.get("rag_trace", {}) or {}
        rag_trace.update(grade_update)
        return {"route": "rewrite_question", "rag_trace": rag_trace}
    question = state["question"]
    context = state.get("context", "")
    # 把问题和检索到的上下文填进提示词模板
    prompt = GRADE_PROMPT.format(question=question, context=context)
    # with_structured_output(GradeDocuments)：让 LLM 按 GradeDocuments 的结构回答，直接拿到对象
    response = grader.with_structured_output(GradeDocuments).invoke(
        [{"role": "user", "content": prompt}]
    )
    # .strip().lower()：去掉首尾空白并转小写，方便比较
    score = (response.binary_score or "").strip().lower()
    route = "generate_answer" if score == "yes" else "rewrite_question"
    if route == "generate_answer":
        emit_rag_step("✅", "文档相关性评估通过", f"评分: {score}")
    else:
        emit_rag_step("⚠️", "文档相关性不足，将重写查询", f"评分: {score}")
    grade_update = {
        "grade_score": score,
        "grade_route": route,
        "rewrite_needed": route == "rewrite_question",
    }
    rag_trace = state.get("rag_trace", {}) or {}
    rag_trace.update(grade_update)
    return {"route": route, "rag_trace": rag_trace}


# ==================== 节点 3：查询重写 ====================
def rewrite_question_node(state: RAGState) -> RAGState:
    """选择一种查询扩展策略，并生成对应的扩展结果。

    三种策略：
        step_back  退步提问：把具体问题抽象成一般原理
        hyde       假设性文档：让 LLM 先写一段"理想答案"
        complex    复杂问题：两种都做
    """
    question = state["question"]
    emit_rag_step("✏️", "正在重写查询...")
    router = _get_router_model()
    # 默认策略。没有路由模型、或路由模型出错时，都用它
    strategy = "step_back"
    if router:
        prompt = (
            "请根据用户问题选择最合适的查询扩展策略，仅输出策略名。\n"
            "- step_back：包含具体名称、日期、代码等细节，需要先理解通用概念的问题。\n"
            "- hyde：模糊、概念性、需要解释或定义的问题。\n"
            "- complex：多步骤、需要分解或综合多种信息的复杂问题。\n"
            f"用户问题：{question}"
        )
        try:
            decision = router.with_structured_output(RewriteStrategy).invoke(
                [{"role": "user", "content": prompt}]
            )
            strategy = decision.strategy
        except Exception:
            strategy = "step_back"

    expanded_query = question
    step_back_question = ""
    step_back_answer = ""
    hypothetical_doc = ""

    # step_back 和 complex 都需要"退步提问"
    if strategy in ("step_back", "complex"):
        emit_rag_step("🧠", f"使用策略: {strategy}", "生成退步问题")
        step_back = step_back_expand(question)
        step_back_question = step_back.get("step_back_question", "")
        step_back_answer = step_back.get("step_back_answer", "")
        expanded_query = step_back.get("expanded_query", question)

    # hyde 和 complex 都需要"假设性文档"
    if strategy in ("hyde", "complex"):
        emit_rag_step("📝", "HyDE 假设性文档生成中...")
        hypothetical_doc = generate_hypothetical_document(question)

    rag_trace = state.get("rag_trace", {}) or {}
    rag_trace.update({
        "rewrite_strategy": strategy,
        "rewrite_query": expanded_query,
    })

    return {
        "expansion_type": strategy,
        "expanded_query": expanded_query,
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "hypothetical_doc": hypothetical_doc,
        "rag_trace": rag_trace,
    }


# ==================== 节点 4：二次检索 ====================
def retrieve_expanded(state: RAGState) -> RAGState:
    """用扩展后的查询再检索一遍。complex 策略会走两路（HyDE + Step-back），然后合并去重。"""
    strategy = state.get("expansion_type") or "step_back"
    emit_rag_step("🔄", "使用扩展查询重新检索...", f"策略: {strategy}")
    results: List[dict] = []
    rerank_errors = []
    retrieval_trace: dict = {}

    # 第一路：用"假设性文档"检索
    if strategy in ("hyde", "complex"):
        # state 里已有就直接用，没有就现生成
        hypothetical_doc = state.get("hypothetical_doc") or generate_hypothetical_document(state["question"])
        retrieved_hyde = retrieve_documents(hypothetical_doc, top_k=5)
        results.extend(retrieved_hyde.get("docs", []))
        hyde_meta = retrieved_hyde.get("meta", {})
        emit_rag_step(
            "🧱",
            "HyDE 三级检索",
            (
                f"L{hyde_meta.get('leaf_retrieve_level', 3)} 召回，"
                f"候选 {hyde_meta.get('candidate_k', 0)}，"
                f"合并替换 {hyde_meta.get('auto_merge_replaced_chunks', 0)}"
            ),
        )
        if hyde_meta.get("rerank_error"):
            rerank_errors.append(f"hyde:{hyde_meta.get('rerank_error')}")
        retrieval_trace = merge_retrieval_trace(retrieval_trace, hyde_meta)

    # 第二路：用"退步扩展查询"检索
    if strategy in ("step_back", "complex"):
        expanded_query = state.get("expanded_query") or state["question"]
        retrieved_stepback = retrieve_documents(expanded_query, top_k=5)
        results.extend(retrieved_stepback.get("docs", []))
        step_meta = retrieved_stepback.get("meta", {})
        emit_rag_step(
            "🧱",
            "Step-back 三级检索",
            (
                f"L{step_meta.get('leaf_retrieve_level', 3)} 召回，"
                f"候选 {step_meta.get('candidate_k', 0)}，"
                f"合并替换 {step_meta.get('auto_merge_replaced_chunks', 0)}"
            ),
        )
        if step_meta.get("rerank_error"):
            rerank_errors.append(f"step_back:{step_meta.get('rerank_error')}")
        retrieval_trace = merge_retrieval_trace(retrieval_trace, step_meta)

    # 多路结果按 chunk_id 去重
    deduped = dedupe_documents(results)

    # 扩展阶段可能合并了多路召回（如 hyde + step_back），
    # 这里统一重排展示名次，避免出现 1,2,3,4,5,4,5 这类重复名次。
    for idx, item in enumerate(deduped, 1):
        item["rrf_rank"] = idx

    context = _format_docs(deduped)
    emit_rag_step("✅", f"扩展检索完成，共 {len(deduped)} 个片段")
    rag_trace = state.get("rag_trace", {}) or {}
    # 注意：**retrieval_trace 写在最后，它里面的同名键会覆盖前面显式写的键
    rag_trace.update({
        "expanded_query": state.get("expanded_query") or state["question"],
        "step_back_question": state.get("step_back_question", ""),
        "step_back_answer": state.get("step_back_answer", ""),
        "hypothetical_doc": state.get("hypothetical_doc", ""),
        "expansion_type": strategy,
        "retrieved_chunks": deduped,
        "expanded_retrieved_chunks": deduped,
        "retrieval_stage": "expanded",
        "rerank_error": "; ".join(rerank_errors) if rerank_errors else retrieval_trace.get("rerank_error"),
        **retrieval_trace,
    })
    return {"docs": deduped, "context": context, "rag_trace": rag_trace}


# ==================== 组装图 ====================
def build_rag_graph():
    """把四个节点连成一张图，并编译成可执行对象"""
    # 创建一个以 RAGState 为状态结构的图
    graph = StateGraph(RAGState)
    # 注册四个节点：名字 → 处理函数
    graph.add_node("retrieve_initial", retrieve_initial)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_question", rewrite_question_node)
    graph.add_node("retrieve_expanded", retrieve_expanded)

    # 入口
    graph.set_entry_point("retrieve_initial")
    # 固定边：retrieve_initial 执行完一定去 grade_documents
    graph.add_edge("retrieve_initial", "grade_documents")
    # 条件边：根据 state["route"] 的值决定下一个节点
    graph.add_conditional_edges(
        "grade_documents",
        lambda state: state.get("route"),          # 取路由值
        {                                         # 路由值 → 目标节点
            "generate_answer": END,               # 相关：流程结束（END 是 LangGraph 的结束标记）
            "rewrite_question": "rewrite_question",  # 不相关：去重写
        },
    )
    graph.add_edge("rewrite_question", "retrieve_expanded")
    graph.add_edge("retrieve_expanded", END)
    # compile() 做校验并返回可执行的图
    return graph.compile()


# 模块加载时就把图建好，之后反复使用
rag_graph = build_rag_graph()


def run_rag_graph(question: str) -> dict:
    """运行 RAG 图。传入问题，返回跑完后的完整 state（含 docs / context / rag_trace）。"""
    return rag_graph.invoke({
        "question": question,
        "query": question,
        "context": "",
        "docs": [],
        "route": None,
        "expansion_type": None,
        "expanded_query": None,
        "step_back_question": None,
        "step_back_answer": None,
        "hypothetical_doc": None,
        "rag_trace": None,
    })
