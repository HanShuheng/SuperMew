"""接口层（相当于 Java Spring 里的 Controller 层）—— 定义所有 HTTP 路由。

本文件定义的接口一览：
    会话管理
        GET    /sessions/{user_id}/{session_id}   获取某会话的全部消息（历史回放）
        GET    /sessions/{user_id}                获取某用户的会话列表
        DELETE /sessions/{user_id}/{session_id}   删除某会话
    对话
        POST   /chat                              同步对话（等完整结果再返回）
        POST   /chat/stream                       流式对话（SSE，前端实际用的是这个）
    文档管理
        GET    /documents                         已上传文档列表
        POST   /documents/upload                  上传文档 → 分块 → 向量化 → 入库
        DELETE /documents/{filename}              删除文档在向量库中的数据

路由函数里大量出现的 `await`：FastAPI 的异步写法。
简单理解成 Java 里的"异步 Servlet"——遇到 IO 等待时把线程让出去，不用干等。
"""
import re
import os
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse

# schemas.py 里是接口的请求/响应数据结构（相当于 Java 的 DTO），FastAPI 据此自动做参数校验和 JSON 序列化
from schemas import (
    ChatRequest,
    ChatResponse,
    SessionListResponse,
    SessionInfo,
    SessionMessagesResponse,
    MessageInfo,
    SessionDeleteResponse,
    DocumentListResponse,
    DocumentInfo,
    DocumentUploadResponse,
    DocumentDeleteResponse,
)
# 注意：这里 import 的 agent / embedding 模块在加载时会初始化 LLM 和 Embedding 模型，
# 所以服务启动慢（要加载 bge-m3）是正常现象。
from agent import chat_with_agent, chat_with_agent_stream, storage
from document_loader import DocumentLoader
from parent_chunk_store import ParentChunkStore
from milvus_writer import MilvusWriter
from milvus_client import MilvusManager
from embedding import embedding_service

# 路径常量：BASE_DIR = backend/，DATA_DIR = 项目根/data/，UPLOAD_DIR = data/documents/（上传文件落盘处）
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
UPLOAD_DIR = DATA_DIR / "documents"

# ---- 服务对象：模块加载时创建一次，全进程共用（相当于 Spring 的单例 Bean）----
loader = DocumentLoader()                # 文档解析 + 三级分块
parent_chunk_store = ParentChunkStore()  # 父块存储（本地 JSON）
milvus_manager = MilvusManager()         # Milvus 连接管理
# 向量化写入服务：注入共享的 embedding_service（保证 BM25 词表全局唯一）和 milvus 连接
milvus_writer = MilvusWriter(embedding_service=embedding_service, milvus_manager=milvus_manager)

# APIRouter：路由集合。app.py 里通过 app.include_router(router) 把它挂到应用上
router = APIRouter()


def _remove_bm25_stats_for_filename(filename: str) -> None:
    """删除 Milvus 中该文件对应 chunk 前，先从持久化 BM25 统计中扣减。

    为什么要先做这一步：BM25 的统计（总文档数、词的文档频率）存在本地 bm25_state.json，
    与 Milvus 里的向量是分开存的。如果只删 Milvus 不扣减统计，IDF 计算就会失真。
    所以删除顺序必须是：先查出旧 chunk 文本 → 扣减统计 → 再删 Milvus 数据。
    """
    # 按文件名查出该文件在 Milvus 里的所有行，只要 text 字段
    rows = milvus_manager.query_all(
        filter_expr=f'filename == "{filename}"',
        output_fields=["text"],
    )
    texts = [r.get("text") or "" for r in rows]
    embedding_service.increment_remove_documents(texts)


@router.get("/sessions/{user_id}/{session_id}", response_model=SessionMessagesResponse)
async def get_session_messages(user_id: str, session_id: str):
    """获取指定会话的所有消息"""
    try:
        # 直接读底层的会话存储（数据结构见 agent.py 的 ConversationStorage）
        data = storage._load()
        if user_id not in data or session_id not in data[user_id]:
            return SessionMessagesResponse(messages=[])

        session_data = data[user_id][session_id]
        messages = []
        # 把存储里的字典逐条转成 MessageInfo 响应对象
        for msg_data in session_data.get("messages", []):
            messages.append(MessageInfo(
                type=msg_data["type"],
                content=msg_data["content"],
                timestamp=msg_data["timestamp"],
                rag_trace=msg_data.get("rag_trace")
            ))

        return SessionMessagesResponse(messages=messages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions/{user_id}", response_model=SessionListResponse)
async def list_sessions(user_id: str):
    """获取用户的所有会话列表"""
    try:
        data = storage._load()
        if user_id not in data:
            return SessionListResponse(sessions=[])

        sessions = []
        for session_id, session_data in data[user_id].items():
            sessions.append(SessionInfo(
                session_id=session_id,
                updated_at=session_data.get("updated_at", ""),
                message_count=len(session_data.get("messages", []))
            ))

        # 按更新时间倒序排列（最新会话排在最前）
        sessions.sort(key=lambda x: x.updated_at, reverse=True)
        return SessionListResponse(sessions=sessions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/sessions/{user_id}/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(user_id: str, session_id: str):
    """删除指定会话"""
    try:
        deleted = storage.delete_session(user_id, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionDeleteResponse(session_id=session_id, message="成功删除会话")
    except HTTPException:
        # HTTPException 是我们自己抛的业务异常，原样向上抛，别被下面的 500 兜底逻辑吞掉
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """同步对话：等 Agent 完整跑完再一次性返回（调试用，前端实际用的是下面的流式接口）"""
    try:
        resp = chat_with_agent(request.message, request.user_id, request.session_id)
        if isinstance(resp, dict):
            return ChatResponse(**resp)
        return ChatResponse(response=resp)
    except Exception as e:
        # 统一异常处理：从异常信息里正则提取上游模型服务的 HTTP 状态码（形如 "Error code: 429"），
        # 原样透传给前端，让调用方知道是限流/鉴权问题而不是服务器内部错误。
        message = str(e)
        match = re.search(r"Error code:\s*(\d{3})", message)
        if match:
            code = int(match.group(1))
            if code == 429:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "上游模型服务触发限流/额度限制（429）。请检查账号额度/模型状态。\n"
                        f"原始错误：{message}"
                    ),
                )
            if code in (401, 403):
                raise HTTPException(status_code=code, detail=message)
            raise HTTPException(status_code=code, detail=message)
        raise HTTPException(status_code=500, detail=message)


@router.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    """流式对话（SSE）：前端实际使用的接口。

    SSE（Server-Sent Events）格式：每条消息形如 "data: {...}\\n\\n"，以空行分隔。
    事件类型有三种：content（回答文本片段）、rag_step（检索进度，用于前端显示检索过程）、trace（检索详情）。
    """
    # 生成器函数：每 yield 一行，FastAPI 就立刻推给浏览器，实现打字机效果
    async def event_generator():
        try:
            # chat_with_agent_stream 已经生成了 SSE 格式的字符串 (data: {...}\n\n)
            async for chunk in chat_with_agent_stream(
                request.message,
                request.user_id,
                request.session_id
            ):
                yield chunk
        except Exception as e:
            error_data = {"type": "error", "content": str(e)}
            # 出错时也以 SSE 格式返回，保证前端解析逻辑统一
            yield f"data: {json.dumps(error_data)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            # 禁止缓存 + 保持长连接；X-Accel-Buffering: no 是告诉 Nginx 别缓冲，否则打字机效果会失效
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    """获取已上传的文档列表"""
    try:
        # 确保 Milvus 里的 collection（相当于 MySQL 的表）存在，不存在就建
        milvus_manager.init_collection()

        # 查出所有行的 filename / file_type（最多 10000 条）
        results = milvus_manager.query(
            output_fields=["filename", "file_type"],
            limit=10000,
        )

        # 按文件名分组统计每个文件有多少个 chunk（相当于 SQL 的 GROUP BY filename）
        file_stats = {}
        for item in results:
            filename = item.get("filename", "")
            file_type = item.get("file_type", "")
            if filename not in file_stats:
                file_stats[filename] = {
                    "filename": filename,
                    "file_type": file_type,
                    "chunk_count": 0
                }
            file_stats[filename]["chunk_count"] += 1

        # **stats 是"字典解包"：把字典的键值对直接作为关键字参数传给构造函数
        documents = [DocumentInfo(**stats) for stats in file_stats.values()]
        return DocumentListResponse(documents=documents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {str(e)}")


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """上传文档并进行embedding（文档入库的完整流程，建议对照 README 的"文档入库链路"阅读）"""
    try:
        filename = file.filename
        file_lower = filename.lower()
        # 后缀白名单校验
        if not (file_lower.endswith(".pdf") or file_lower.endswith((".docx", ".doc")) or file_lower.endswith((".xlsx", ".xls"))):
            raise HTTPException(status_code=400, detail="仅支持 PDF、Word 和 Excel 文档")

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        milvus_manager.init_collection()

        # Milvus 过滤表达式，相当于 SQL：WHERE filename = 'xxx'
        delete_expr = f'filename == "{filename}"'

        # ---- 同名文件覆盖上传：先清理旧数据（三处各自独立，互不影响，任何一步失败都不阻断上传）----
        try:
            _remove_bm25_stats_for_filename(filename)  # 1) 扣减 BM25 统计
        except Exception:
            pass
        try:
            milvus_manager.delete(delete_expr)         # 2) 删除 Milvus 里的旧向量
        except Exception:
            pass
        try:
            parent_chunk_store.delete_by_filename(filename)  # 3) 删除本地父块存储里的旧父块
        except Exception:
            pass

        # 把上传文件写到 data/documents/ 下
        file_path = UPLOAD_DIR / filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # 解析 + 三级分块（实现见 document_loader.py）
        try:
            new_docs = loader.load_document(str(file_path), filename)
        except Exception as doc_err:
            raise HTTPException(status_code=500, detail=f"文档处理失败: {doc_err}")

        if not new_docs:
            raise HTTPException(status_code=500, detail="文档处理失败，未能提取内容")

        # 按层级拆分：L1/L2 是父块 → 存本地 JSON；L3 是叶子块 → 向量化后存 Milvus
        parent_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) in (1, 2)]
        leaf_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 3]
        if not leaf_docs:
            raise HTTPException(status_code=500, detail="文档处理失败，未生成可检索叶子分块")

        parent_chunk_store.upsert_documents(parent_docs)
        milvus_writer.write_documents(leaf_docs)

        return DocumentUploadResponse(
            filename=filename,
            chunks_processed=len(leaf_docs),
            message=(
                f"成功上传并处理 {filename}，叶子分块 {len(leaf_docs)} 个，"
                f"父级分块 {len(parent_docs)} 个（存入docstore）"
            ),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档上传失败: {str(e)}")


@router.delete("/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_document(filename: str):
    """删除文档在 Milvus 中的向量（保留本地文件）"""
    try:
        milvus_manager.init_collection()

        delete_expr = f'filename == "{filename}"'
        # 和覆盖上传同理：先扣减 BM25 统计，再删 Milvus 数据，最后删父块
        _remove_bm25_stats_for_filename(filename)
        result = milvus_manager.delete(delete_expr)
        parent_chunk_store.delete_by_filename(filename)

        return DocumentDeleteResponse(
            filename=filename,
            chunks_deleted=result.get("delete_count", 0) if isinstance(result, dict) else 0,
            message=f"成功删除文档 {filename} 的向量数据（本地文件已保留）",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {str(e)}")
