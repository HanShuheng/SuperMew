"""数据模型层 —— 接口的请求/响应结构（相当于 Java 里的 DTO / POJO）。

全部继承 pydantic.BaseModel，作用有三：
    1. FastAPI 自动校验入参（类型不对直接返回 422，不用手写校验代码）
    2. 自动做 JSON ↔ Python 对象的双向序列化
    3. 自动生成接口文档（访问 /docs 可以看到）

Python 类型写法速查（对照 Java）：
    str / int / float / bool          基本类型
    Optional[str] = None              字段可选、默认为空，相当于 Java 的 @Nullable String
    str | int                         联合类型：可以是 str 也可以是 int（Java 没有对应写法）
    List[RetrievedChunk]              相当于 List<RetrievedChunk>
    字段名: 类型 = 默认值              声明字段（pydantic 会自动收集进模型）
"""
from pydantic import BaseModel
from typing import Optional, List


class ChatRequest(BaseModel):
    """对话请求体：POST /chat 和 /chat/stream 的入参"""
    message: str                                    # 用户输入的问题
    user_id: Optional[str] = "default_user"         # 用户标识，不传则用默认值
    session_id: Optional[str] = "default_session"   # 会话标识（同一会话共享聊天历史）


class RetrievedChunk(BaseModel):
    """被召回的一个知识块（检索结果里的一条）"""
    filename: str                               # 来源文件名
    page_number: Optional[str | int] = None      # 来源页码
    text: Optional[str] = None                   # 块的正文内容
    score: Optional[float] = None                # 召回阶段得分（Milvus 混合检索/RRF 分数）
    rrf_rank: Optional[int] = None               # 融合后的名次（1 起）
    rerank_score: Optional[float] = None         # 精排阶段得分（Jina Rerank 返回，没有精排则为空）


class RagTrace(BaseModel):
    """RAG 检索过程的追踪信息 —— 把流水线每一步的中间结果都记下来，便于调试和前端展示。

    字段很多，按流水线阶段分组理解：
        【检索】  tool_used / tool_name / query / retrieval_mode / retrieval_pipeline / retrieval_stage
        【召回】  candidate_k / recall_count / leaf_retrieve_level / retrieved_chunks
        【合并】  auto_merge_* 系列字段
        【精排】  rerank_* 系列字段
        【评分】  grade_score / grade_route / rewrite_needed
        【重写】  rewrite_strategy / rewrite_query / expanded_query / step_back_* / hypothetical_doc
    """
    # ---- 是否走了检索、走了哪个工具 ----
    tool_used: bool
    tool_name: str
    # ---- 查询相关 ----
    query: Optional[str] = None                   # 用户原始问题
    expanded_query: Optional[str] = None          # 重写后的查询（二次检索用）
    step_back_question: Optional[str] = None      # Step-back 退步问题
    step_back_answer: Optional[str] = None        # 退步问题的回答（通用原理）
    expansion_type: Optional[str] = None          # 查询扩展策略：step_back / hyde / complex
    hypothetical_doc: Optional[str] = None        # HyDE 生成的假设性文档
    retrieval_stage: Optional[str] = None         # 检索阶段：initial（初次）/ expanded（二次）
    # ---- 相关性评分（门控）----
    grade_score: Optional[str] = None             # 评分结果：yes / no
    grade_route: Optional[str] = None             # 评分后的路由：generate_answer / rewrite_question
    rewrite_needed: Optional[bool] = None         # 是否需要重写查询
    # ---- 查询重写 ----
    rewrite_strategy: Optional[str] = None
    rewrite_query: Optional[str] = None
    # ---- 精排（Rerank）----
    rerank_enabled: Optional[bool] = None         # 是否配置了精排服务
    rerank_applied: Optional[bool] = None         # 本次是否真的执行了精排
    rerank_model: Optional[str] = None
    rerank_endpoint: Optional[str] = None
    rerank_error: Optional[str] = None            # 精排失败原因（失败会自动降级，不阻断流程）
    # ---- 召回 ----
    retrieval_mode: Optional[str] = None          # hybrid（混合）/ dense_fallback（降级）/ failed
    retrieval_pipeline: Optional[str] = None      # 流水线名称：recall_merge_rerank
    candidate_k: Optional[int] = None             # 候选池大小（召回多少条参与后续合并和精排）
    candidate_k_source: Optional[str] = None      # candidate_k 的来源：env（环境变量）/ multiplier（倍数计算）
    candidate_k_config_error: Optional[str] = None
    retrieval_candidate_multiplier: Optional[int] = None
    retrieval_top_k: Optional[int] = None         # 最终返回条数
    recall_count: Optional[int] = None            # 实际召回条数
    post_merge_candidate_count: Optional[int] = None  # 合并后的候选数
    candidate_count: Optional[int] = None         # 送入精排的候选数
    leaf_retrieve_level: Optional[int] = None     # 从第几层召回（默认 3，即叶子层）
    # ---- Auto-merging（自动合并子块→父块）----
    auto_merge_enabled: Optional[bool] = None
    auto_merge_applied: Optional[bool] = None     # 本次是否真的发生了合并
    auto_merge_threshold: Optional[int] = None    # 合并阈值：同一父块下被召回的子块数 >= 阈值才合并
    auto_merge_replaced_chunks: Optional[int] = None  # 因合并而被替换掉的子块数
    auto_merge_steps: Optional[int] = None        # 发生合并的层数（0/1/2）
    # ---- 各阶段实际召回的块 ----
    retrieved_chunks: Optional[List[RetrievedChunk]] = None          # 最终交给 LLM 的块
    initial_retrieved_chunks: Optional[List[RetrievedChunk]] = None  # 初次检索的结果
    expanded_retrieved_chunks: Optional[List[RetrievedChunk]] = None # 二次（扩展）检索的结果


class ChatResponse(BaseModel):
    """对话响应体：POST /chat 的出参"""
    response: str
    rag_trace: Optional[RagTrace] = None


class MessageInfo(BaseModel):
    """历史消息（会话回放用）"""
    type: str                                    # 消息类型：human（用户）/ ai（模型）/ system（系统）
    content: str
    timestamp: str
    rag_trace: Optional[RagTrace] = None         # 这条 AI 消息对应的检索过程


class SessionMessagesResponse(BaseModel):
    """GET /sessions/{user_id}/{session_id} 的出参"""
    messages: List[MessageInfo]


class SessionInfo(BaseModel):
    """会话摘要（会话列表里的一条）"""
    session_id: str
    updated_at: str
    message_count: int


class SessionListResponse(BaseModel):
    """GET /sessions/{user_id} 的出参"""
    sessions: List[SessionInfo]


class SessionDeleteResponse(BaseModel):
    """DELETE /sessions/{user_id}/{session_id} 的出参"""
    session_id: str
    message: str


class DocumentInfo(BaseModel):
    """已上传文档的信息"""
    filename: str
    file_type: str
    chunk_count: int                            # 该文件被切成的叶子块数量
    uploaded_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    """GET /documents 的出参"""
    documents: List[DocumentInfo]


class DocumentUploadResponse(BaseModel):
    """POST /documents/upload 的出参"""
    filename: str
    chunks_processed: int                       # 实际处理的叶子块数
    message: str


class DocumentDeleteResponse(BaseModel):
    """DELETE /documents/{filename} 的出参"""
    filename: str
    chunks_deleted: int
    message: str
