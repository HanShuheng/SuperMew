"""检索工具箱 —— RAG "召回 → 合并 → 精排" 流水线的具体实现，外加两种查询扩展（Step-back / HyDE）。

【这个文件在整体里的位置】
    rag_pipeline.py 负责"流程编排"（先做什么、再做什么）；
    本文件负责"每一步具体怎么做"。关系相当于 Controller 和 Service。

【一次检索的流水线】（入口 retrieve_documents）
    ① 召回 recall      把查询向量化，调 Milvus 混合检索，取回 candidate_k 条 L3 叶子块
    ② 合并 auto-merge  同一父块下被召回的子块数达到阈值时，用父块替换这些子块（_auto_merge_candidates）
    ③ 精排 rerank      调用 Jina Rerank 服务重新打分，截取 top_k 条（_rerank_documents）
    没有配置 rerank 时，第 ③ 步退化为"按召回分数排序"。

【为什么要"候选池"而不是直接取 top_k】
    召回阶段多取一些（candidate_k，默认 top_k × 3），合并和精排才有发挥空间。
    精排模型比向量相似度更准，但它只能对"已经召回的候选"排序，召回时漏掉的救不回来。

【两种查询扩展】（供 rag_pipeline 在"初次检索相关性不足"时使用）
    Step-back（退步提问）：把具体问题抽象成更一般的问题，先答出一般原理，再带着原理去检索。
    HyDE（假设性文档）  ：让 LLM 先"编"一段理想中的答案，再用这段答案去检索
                         （因为"答案"和"文档"的表述风格更接近，而"问题"往往很短）。

【几个 Python 写法说明】（给 Java 背景的读者）
    `global x`            要在函数内给模块级变量赋值必须先声明，否则会被当成局部变量
    `defaultdict(list)`   相当于 map.computeIfAbsent(key, k -> new ArrayList<>())
    `return a, b`         函数可以返回多个值（元组），Java 里得封装成 Pair / record
    `f"{x}"`              f-string 字符串模板，相当于字符串拼接 "x = " + x
    `{"a": 1, **d}`       字典解包：把 d 的所有键值对展开并进前面的字典（同名键以后面的为准）
"""
from collections import defaultdict
from typing import List, Tuple, Dict, Any, Optional
import os
import json
import requests
from dotenv import load_dotenv

from milvus_client import MilvusManager
from embedding import embedding_service as _embedding_service
from parent_chunk_store import ParentChunkStore
from langchain.chat_models import init_chat_model

load_dotenv()

# ---- 配置：全部来自环境变量（.env），没配就用默认值 ----
ARK_API_KEY = os.getenv("ARK_API_KEY")                    # LLM 服务的 API Key
MODEL = os.getenv("MODEL")                                # LLM 模型名
BASE_URL = os.getenv("BASE_URL")                          # LLM 服务地址（OpenAI 兼容接口）
RERANK_MODEL = os.getenv("RERANK_MODEL")                  # 精排模型名
RERANK_BINDING_HOST = os.getenv("RERANK_BINDING_HOST")    # 精排服务地址
RERANK_API_KEY = os.getenv("RERANK_API_KEY")              # 精排服务 Key
# Auto-merging 开关：默认开启，只有显式配置成 "false" 才关闭
AUTO_MERGE_ENABLED = os.getenv("AUTO_MERGE_ENABLED", "true").lower() != "false"
# 合并阈值：同一个父块下被召回的子块数 >= 该值时，才用父块替换子块（默认 2）
AUTO_MERGE_THRESHOLD = int(os.getenv("AUTO_MERGE_THRESHOLD", "2"))
# 从第几层召回：默认 3，即只检索 L3 叶子块
LEAF_RETRIEVE_LEVEL = int(os.getenv("LEAF_RETRIEVE_LEVEL", "3"))


def _read_positive_int_env(name: str, default: int) -> int:
    """读一个正整数环境变量：没配用默认值；配了非法值（非整数）也回退默认值；最小为 1。"""
    try:
        return max(int(os.getenv(name, str(default))), 1)
    except ValueError:
        return default


# 候选池倍数：未配置固定候选数时，候选池 = top_k × 该倍数
RETRIEVAL_CANDIDATE_MULTIPLIER = _read_positive_int_env("RETRIEVAL_CANDIDATE_MULTIPLIER", 3)
# 固定候选数（原始字符串，用的时候再解析）
_RETRIEVAL_CANDIDATE_K_RAW = os.getenv("RETRIEVAL_CANDIDATE_K", "").strip()

# 需要写入 rag_trace 的"检索指标"字段名清单（见 retrieval_trace_fields）
RETRIEVAL_TRACE_FIELDS = (
    "retrieval_pipeline",
    "retrieval_mode",
    "candidate_k",
    "candidate_k_source",
    "candidate_k_config_error",
    "retrieval_candidate_multiplier",
    "retrieval_top_k",
    "leaf_retrieve_level",
    "recall_count",
    "post_merge_candidate_count",
    "candidate_count",
    "auto_merge_enabled",
    "auto_merge_applied",
    "auto_merge_threshold",
    "auto_merge_replaced_chunks",
    "auto_merge_steps",
    "rerank_enabled",
    "rerank_applied",
    "rerank_model",
    "rerank_endpoint",
    "rerank_error",
)

# 全局初始化检索依赖（与 api 共用 embedding_service，保证 BM25 状态一致）
_milvus_manager = MilvusManager()
_parent_chunk_store = ParentChunkStore()

# "退步提问 / HyDE" 用的 LLM 实例缓存。先置空，第一次用到时才创建（见 _get_stepback_model）
_stepback_model = None


def resolve_candidate_k(top_k: int) -> Tuple[int, Dict[str, Any]]:
    """解析 Milvus 候选池大小；RETRIEVAL_CANDIDATE_K 优先，否则 top_k × multiplier。

    :return: (候选池大小, 配置来源信息)。配置来源信息会写进 rag_trace，方便排查。
    """
    if _RETRIEVAL_CANDIDATE_K_RAW:
        try:
            # 配了固定候选数就用它；但至少不能少于 top_k
            candidate_k = max(int(_RETRIEVAL_CANDIDATE_K_RAW), top_k)
        except ValueError:
            # 配置值不是合法整数：退回倍数模式，并在 trace 里记下配置错误
            candidate_k = max(top_k * RETRIEVAL_CANDIDATE_MULTIPLIER, top_k)
            return candidate_k, {
                "candidate_k_source": "multiplier",
                "retrieval_candidate_multiplier": RETRIEVAL_CANDIDATE_MULTIPLIER,
                "candidate_k_config_error": "invalid RETRIEVAL_CANDIDATE_K",
            }
        return candidate_k, {
            "candidate_k_source": "env",
            "retrieval_candidate_multiplier": RETRIEVAL_CANDIDATE_MULTIPLIER,
        }
    # 没配固定候选数：用倍数
    candidate_k = max(top_k * RETRIEVAL_CANDIDATE_MULTIPLIER, top_k)
    return candidate_k, {
        "candidate_k_source": "multiplier",
        "retrieval_candidate_multiplier": RETRIEVAL_CANDIDATE_MULTIPLIER,
    }


def retrieval_trace_fields(meta: Dict[str, Any]) -> Dict[str, Any]:
    """从 retrieve meta 提取应写入 rag_trace 的检索字段。"""
    return {key: meta[key] for key in RETRIEVAL_TRACE_FIELDS if key in meta and meta[key] is not None}


def merge_retrieval_trace(accumulated: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """合并多路检索 trace（扩展召回）；计数类字段累加，配置类字段保留首次。"""
    incoming = retrieval_trace_fields(meta)
    if not accumulated:
        return incoming
    # 这些是"数量"，多路之间应该相加
    additive = {
        "recall_count",
        "post_merge_candidate_count",
        "auto_merge_replaced_chunks",
        "auto_merge_steps",
    }
    merged = dict(accumulated)
    for key, value in incoming.items():
        if key in additive:
            merged[key] = int(merged.get(key) or 0) + int(value or 0)
        elif key == "auto_merge_applied":
            # 布尔值：任意一路发生过就算发生过
            merged[key] = bool(merged.get(key)) or bool(value)
        else:
            # 其余字段（配置、模型名等）保留第一次出现的值
            merged.setdefault(key, value)
    return merged


def _get_rerank_endpoint() -> str:
    """拼出精排接口的完整地址：保证以 /v1/rerank 结尾。没配 host 则返回空串。"""
    if not RERANK_BINDING_HOST:
        return ""
    host = RERANK_BINDING_HOST.strip().rstrip("/")
    return host if host.endswith("/v1/rerank") else f"{host}/v1/rerank"


def _effective_score(doc: dict) -> Optional[float]:
    """精排分优先，否则用召回分；用于合并聚合与合并后重排。"""
    rerank_score = doc.get("rerank_score")
    if rerank_score is not None:
        return float(rerank_score)
    score = doc.get("score")
    if score is not None:
        return float(score)
    return None


def _merge_rank_score_into(target: dict, source: dict) -> None:
    """把 source（重复块 / 被合并的子块）的分数并进 target：保留两者中的较高分。

    只要任意一方带精排分（rerank_score），就合并到 rerank_score；否则合并到普通分 score。
    """
    incoming = _effective_score(source)
    if incoming is None:
        return
    uses_rerank = source.get("rerank_score") is not None or target.get("rerank_score") is not None
    if uses_rerank:
        existing = target.get("rerank_score")
        if existing is None:
            target["rerank_score"] = incoming
        else:
            target["rerank_score"] = max(float(existing), incoming)
        return
    existing = target.get("score")
    if existing is None:
        target["score"] = incoming
    else:
        target["score"] = max(float(existing), incoming)


def _merge_to_parent_level(docs: List[dict], threshold: int = 2) -> Tuple[List[dict], int]:
    """向上合并一层：同一父块下被召回的子块数 >= threshold 时，用父块替换这些子块。

    :param docs: 召回的块列表（保持原顺序）
    :param threshold: 合并阈值
    :return: (合并后的块列表, 被父块替换掉的子块数)

    示意（threshold=2）：
        合并前：[L3-a, L3-b, L3-c, L3-d]      其中 a、b 的父亲都是 L2-P
        合并后：[L2-P,      L3-c, L3-d]      L2-P 出现在它第一个子块的位置，分数取子块中的最高分
    """
    # 第一步：按 parent_chunk_id 给所有块分组
    groups: Dict[str, List[dict]] = defaultdict(list)
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if parent_id:
            groups[parent_id].append(doc)

    # 第二步：找出"子块数达到阈值"的父块 id
    merge_parent_ids = [parent_id for parent_id, children in groups.items() if len(children) >= threshold]
    if not merge_parent_ids:
        return docs, 0

    # 第三步：从父块存储取出这些父块的正文
    parent_docs = _parent_chunk_store.get_documents_by_ids(merge_parent_ids)
    parent_map = {item.get("chunk_id", ""): item for item in parent_docs if item.get("chunk_id")}

    # 第四步：遍历原列表，把被合并父块的子块替换成父块
    merged_docs: List[dict] = []
    parent_slot: Dict[str, int] = {}   # 父块 id → 它在 merged_docs 里的下标
    merged_count = 0
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        # 父块不需要合并（或父块正文找不到）：原样保留
        if not parent_id or parent_id not in parent_map:
            merged_docs.append(doc)
            continue

        # 这个父块之前已经放进结果里了：当前子块不再单独保留，只把它的分数并进去
        if parent_id in parent_slot:
            existing = merged_docs[parent_slot[parent_id]]
            _merge_rank_score_into(existing, doc)
            merged_count += 1
            continue

        # 这个父块的第一个子块：用"父块"顶替它的位置
        # dict(...) 是浅拷贝，避免改到存储里的原对象
        parent_doc = dict(parent_map[parent_id])
        _merge_rank_score_into(parent_doc, doc)
        parent_doc["merged_from_children"] = True
        parent_doc["merged_child_count"] = len(groups[parent_id])
        parent_slot[parent_id] = len(merged_docs)
        merged_docs.append(parent_doc)
        merged_count += 1

    return merged_docs, merged_count


def _empty_merge_meta() -> Dict[str, Any]:
    """生成一份"未发生合并"的默认统计"""
    return {
        "auto_merge_enabled": AUTO_MERGE_ENABLED,
        "auto_merge_applied": False,
        "auto_merge_threshold": AUTO_MERGE_THRESHOLD,
        "auto_merge_replaced_chunks": 0,
        "auto_merge_steps": 0,
        "post_merge_candidate_count": 0,
    }


def _auto_merge_candidates(docs: List[dict]) -> Tuple[List[dict], Dict[str, Any]]:
    """在完整召回候选上执行 L3→L2→L1 合并；不改变顺序，精排由后续步骤负责。

    :return: (合并后的块列表, 合并统计信息)
    """
    meta = _empty_merge_meta()
    meta["post_merge_candidate_count"] = len(docs)
    if not AUTO_MERGE_ENABLED or not docs:
        return docs, meta

    # 第一次：L3 叶子块 → L2 父块
    merged_docs, merged_count_l3_l2 = _merge_to_parent_level(docs, threshold=AUTO_MERGE_THRESHOLD)
    # 第二次：L2 父块 → L1 根块。上一步放进来的 L2 块自带 parent_chunk_id（指向 L1），
    # 所以如果同一个 L1 下有多个 L2 被召回，这一步会继续合并成 L1
    merged_docs, merged_count_l2_l1 = _merge_to_parent_level(merged_docs, threshold=AUTO_MERGE_THRESHOLD)

    replaced_count = merged_count_l3_l2 + merged_count_l2_l1
    meta.update({
        "auto_merge_applied": replaced_count > 0,
        "auto_merge_replaced_chunks": replaced_count,
        "auto_merge_steps": int(merged_count_l3_l2 > 0) + int(merged_count_l2_l1 > 0),
        "post_merge_candidate_count": len(merged_docs),
    })
    return merged_docs, meta


def _sort_by_rank_score(docs: List[dict]) -> List[dict]:
    """按有效分数（精排分优先）从高到低排序"""
    # key 指定排序依据；reverse=True 表示降序。`_effective_score(item) or 0.0` 表示没有分数就按 0 处理
    return sorted(docs, key=lambda item: _effective_score(item) or 0.0, reverse=True)


def dedupe_documents(docs: List[dict]) -> List[dict]:
    """按 chunk_id 去重；重复项保留更高 rank 分（rerank_score 优先）。

    保持首次出现的顺序；by_key 存内容，order 存顺序。
    """
    by_key: Dict[str, dict] = {}
    order: List[str] = []
    for item in docs:
        chunk_id = (item.get("chunk_id") or "").strip()
        # 没有 chunk_id 时退化成用"文件名|页码|正文"当 key
        key = chunk_id or f"{item.get('filename')}|{item.get('page_number')}|{item.get('text')}"
        if key not in by_key:
            by_key[key] = item
            order.append(key)
            continue
        # 重复项：只把分数并进已存在的那个
        _merge_rank_score_into(by_key[key], item)
    return [by_key[key] for key in order]


def _rerank_documents(query: str, docs: List[dict], top_k: int) -> Tuple[List[dict], Dict[str, Any]]:
    """对候选块做精排并截取 top_k。

    :return: (最终结果, 精排统计信息)。精排未配置或调用失败时自动降级为"按召回分排序"，不中断流程。
    """
    # 给每个候选记下它当前的名次（从 1 开始），精排后名次变化一目了然
    docs_with_rank = [{**doc, "rrf_rank": i} for i, doc in enumerate(docs, 1)]
    # 三个配置都齐全才算启用了精排
    meta: Dict[str, Any] = {
        "rerank_enabled": bool(RERANK_MODEL and RERANK_API_KEY and RERANK_BINDING_HOST),
        "rerank_applied": False,
        "rerank_model": RERANK_MODEL,
        "rerank_endpoint": _get_rerank_endpoint(),
        "rerank_error": None,
        "candidate_count": len(docs_with_rank),
    }
    # 没有候选，或没启用精排：直接按召回分排序截取
    if not docs_with_rank or not meta["rerank_enabled"]:
        return _sort_by_rank_score(docs_with_rank)[:top_k], meta

    # 调用精排服务的请求体
    payload = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": [doc.get("text", "") for doc in docs_with_rank],
        "top_n": min(top_k, len(docs_with_rank)),
        "return_documents": False,
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {RERANK_API_KEY}",
    }
    try:
        meta["rerank_applied"] = True
        # timeout=15：超过 15 秒算失败
        response = requests.post(
            meta["rerank_endpoint"],
            headers=headers,
            json=payload,
            timeout=15,
        )
        if response.status_code >= 400:
            # 服务端返回错误：记下原因，降级
            meta["rerank_error"] = f"HTTP {response.status_code}: {response.text}"
            return _sort_by_rank_score(docs_with_rank)[:top_k], meta

        # 返回格式：{"results": [{"index": 候选下标, "relevance_score": 相关度分}, ...]}，已按分数排好
        items = response.json().get("results", [])
        reranked = []
        for item in items:
            idx = item.get("index")
            # 校验下标合法，防止越界
            if isinstance(idx, int) and 0 <= idx < len(docs_with_rank):
                doc = dict(docs_with_rank[idx])
                score = item.get("relevance_score")
                if score is not None:
                    doc["rerank_score"] = score
                reranked.append(doc)

        if reranked:
            return reranked[:top_k], meta

        # 服务返回了空结果：降级
        meta["rerank_error"] = "empty_rerank_results"
        return _sort_by_rank_score(docs_with_rank)[:top_k], meta
    # 网络异常 / JSON 解析失败 / 返回格式不对：都走这里，记下原因，降级
    except (requests.RequestException, json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
        meta["rerank_error"] = str(e)
        return _sort_by_rank_score(docs_with_rank)[:top_k], meta


def _get_stepback_model():
    """获取"退步提问 / HyDE"用的 LLM 实例（懒加载：第一次调用才创建，之后复用）。"""
    global _stepback_model
    # 没配 Key 或模型名：返回 None，调用方会退化为"不做扩展"
    if not ARK_API_KEY or not MODEL:
        return None
    if _stepback_model is None:
        _stepback_model = init_chat_model(
            model=MODEL,
            model_provider="openai",
            api_key=ARK_API_KEY,
            base_url=BASE_URL,
            temperature=0.2,
        )
    return _stepback_model


def _generate_step_back_question(query: str) -> str:
    """让 LLM 把具体问题抽象成"退步问题"。失败返回空串。"""
    model = _get_stepback_model()
    if not model:
        return ""
    prompt = (
        "请将用户的具体问题抽象成更高层次、更概括的‘退步问题’，"
        "用于探寻背后的通用原理或核心概念。只输出退步问题一句话，不要解释。\n"
        f"用户问题：{query}"
    )
    try:
        # model.invoke(prompt) 发一次请求；.content 是 LLM 回复的文本
        return (model.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def _answer_step_back_question(step_back_question: str) -> str:
    """让 LLM 简要回答"退步问题"（给出通用原理）。失败返回空串。"""
    model = _get_stepback_model()
    if not model or not step_back_question:
        return ""
    prompt = (
        "请简要回答以下退步问题，提供通用原理/背景知识，"
        "控制在120字以内。只输出答案，不要列出推理过程。\n"
        f"退步问题：{step_back_question}"
    )
    try:
        return (model.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def generate_hypothetical_document(query: str) -> str:
    """HyDE：让 LLM 生成一段"假设性文档"（理想答案的样子）。失败返回空串。"""
    model = _get_stepback_model()
    if not model:
        return ""
    prompt = (
        "请基于用户问题生成一段‘假设性文档’，内容应像真实资料片段，"
        "用于帮助检索相关信息。文档可以包含合理推测，但需与问题语义相关。"
        "只输出文档正文，不要标题或解释。\n"
        f"用户问题：{query}"
    )
    try:
        return (model.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def step_back_expand(query: str) -> dict:
    """Step-back 查询扩展：生成退步问题和它的答案，拼成一条扩展查询。"""
    step_back_question = _generate_step_back_question(query)
    step_back_answer = _answer_step_back_question(step_back_question)
    if step_back_question or step_back_answer:
        # 扩展查询 = 原问题 + 退步问题 + 退步问题的答案
        expanded_query = (
            f"{query}\n\n"
            f"退步问题：{step_back_question}\n"
            f"退步问题答案：{step_back_answer}"
        )
    else:
        expanded_query = query
    return {
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "expanded_query": expanded_query,
    }


def _finalize_retrieval(
    query: str,
    retrieved: List[dict],
    top_k: int,
    retrieval_mode: str,
    candidate_k: int,
    candidate_config: Dict[str, Any],
) -> Dict[str, Any]:
    """生产流水线：召回候选 → Auto-merge → Rerank 截断 top_k。

    :return: {"docs": 最终结果, "meta": 本次检索的统计信息（写进 rag_trace 用）}
    """
    # ② 合并：子块 → 父块
    candidates, merge_meta = _auto_merge_candidates(retrieved)
    # ③ 精排：重新打分并截断到 top_k
    final_docs, rerank_meta = _rerank_documents(query=query, docs=candidates, top_k=top_k)
    # 把三类信息合并成一份 meta（后面的字典解包会覆盖前面的同名键）
    meta = {
        **rerank_meta,
        **merge_meta,
        **candidate_config,
        "retrieval_mode": retrieval_mode,
        "retrieval_pipeline": "recall_merge_rerank",
        "candidate_k": candidate_k,
        "retrieval_top_k": top_k,
        "leaf_retrieve_level": LEAF_RETRIEVE_LEVEL,
        "recall_count": len(retrieved),
    }
    return {"docs": final_docs, "meta": meta}


def retrieve_documents(query: str, top_k: int = 5) -> Dict[str, Any]:
    """检索入口：执行一次完整的"召回 → 合并 → 精排"。

    :param query: 查询文本
    :param top_k: 最终返回的片段数
    :return: {"docs": 检索结果列表, "meta": 统计信息}

    三级容错：混合检索失败 → 降级为纯稠密检索 → 再失败 → 返回空结果（记 retrieval_mode=failed）。
    """
    # 候选池大小
    candidate_k, candidate_config = resolve_candidate_k(top_k)
    # 只检索指定层级（默认 L3 叶子块）
    filter_expr = f"chunk_level == {LEAF_RETRIEVE_LEVEL}"
    try:
        # ① 把查询文本向量化（稠密 + 稀疏）。注意入参是列表，所以取 [0]
        dense_embeddings = _embedding_service.get_embeddings([query])
        dense_embedding = dense_embeddings[0]
        sparse_embedding = _embedding_service.get_sparse_embedding(query)

        # ② 混合检索，取回 candidate_k 条候选
        retrieved = _milvus_manager.hybrid_retrieve(
            dense_embedding=dense_embedding,
            sparse_embedding=sparse_embedding,
            top_k=candidate_k,
            filter_expr=filter_expr,
        )
        # ③ 合并 + 精排
        return _finalize_retrieval(
            query=query,
            retrieved=retrieved,
            top_k=top_k,
            retrieval_mode="hybrid",
            candidate_k=candidate_k,
            candidate_config=candidate_config,
        )
    except Exception:
        # 混合检索的任何环节出错，都走这里：降级为只用稠密向量检索
        try:
            dense_embeddings = _embedding_service.get_embeddings([query])
            dense_embedding = dense_embeddings[0]
            retrieved = _milvus_manager.dense_retrieve(
                dense_embedding=dense_embedding,
                top_k=candidate_k,
                filter_expr=filter_expr,
            )
            return _finalize_retrieval(
                query=query,
                retrieved=retrieved,
                top_k=top_k,
                retrieval_mode="dense_fallback",
                candidate_k=candidate_k,
                candidate_config=candidate_config,
            )
        except Exception:
            # 降级也失败：返回空结果，并带上一份说明失败原因的统计信息
            return {
                "docs": [],
                "meta": {
                    "rerank_enabled": bool(RERANK_MODEL and RERANK_API_KEY and RERANK_BINDING_HOST),
                    "rerank_applied": False,
                    "rerank_model": RERANK_MODEL,
                    "rerank_endpoint": _get_rerank_endpoint(),
                    "rerank_error": "retrieve_failed",
                    "retrieval_mode": "failed",
                    "retrieval_pipeline": "recall_merge_rerank",
                    "candidate_k": candidate_k,
                    **candidate_config,
                    "retrieval_top_k": top_k,
                    "leaf_retrieve_level": LEAF_RETRIEVE_LEVEL,
                    "recall_count": 0,
                    **_empty_merge_meta(),
                    "candidate_count": 0,
                },
            }
