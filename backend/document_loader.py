"""文档加载和分片服务 —— RAG 入库链路的第一步：把文件解析成文本，再切成三级分块。

【为什么要分块】
    LLM 的输入长度有限，而且向量检索的精度和块的大小强相关：
        块太大 → 向量被"稀释"，检索不精准
        块太小 → 召回的信息碎片化，LLM 拿不到完整上下文
    本项目的解法是"父子分块（Parent-Child Chunking）"：同一份文本切三种粒度。

【三级分块结构】（以默认参数 chunk_size=500 为例）
    L1 根块  约 1200 字  ─┐  存入 data/parent_chunks.json（父块存储）
      └─ L2 中间块 约 600 字 ─┘
           └─ L3 叶子块 约 300 字 ── 向量化后存入 Milvus（唯一被检索的层）

    检索时只搜 L3（小而精准），命中后可以顺着 parent_chunk_id 向上找到更大的父块，
    给 LLM 提供完整上下文。这就是检索阶段"Auto-merging"的基础。

【每个分块记录的层级指针】（后面 Auto-merging 全靠它们）
    chunk_id        自己的唯一标识，格式：文件名::p页码::l层级::序号
    parent_chunk_id 上一层父亲是谁（L1 没有父亲，为空字符串）
    root_chunk_id   顶层祖先（指向所属的 L1）
    chunk_level     层级 1 / 2 / 3

【调用链】
    api.upload_document → DocumentLoader.load_document → _split_page_to_three_levels
"""
import os
from typing import Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredExcelLoader


class DocumentLoader:
    """文档加载和分片服务"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        # 保留原有参数以兼容外部调用；默认启用三层滑动窗口分块。
        # 三层的"大小 / 重叠"由传入参数推导：L1 最大、L3 最小（约 1200 / 600 / 300 字）。
        level_1_size = max(1200, chunk_size * 2)
        level_1_overlap = max(240, chunk_overlap * 2)
        level_2_size = max(600, chunk_size)
        level_2_overlap = max(120, chunk_overlap)
        level_3_size = max(300, chunk_size // 2)
        level_3_overlap = max(60, chunk_overlap // 2)

        # RecursiveCharacterTextSplitter：LangChain 的递归字符切分器。
        # 切分逻辑：按 separators 列表从头到尾依次尝试——先按段落（空行）切，切完还超长
        # 就按换行切，再按句号切……最后 "" 表示逐字符硬切兜底。
        # 好处是尽量在自然语义边界断开，避免把一句话从中间腰斩。
        # 注意这里用的是中文标点（。！？，、），是针对中文文档做的适配。
        # chunk_overlap：相邻块之间的重叠字数。防止关键句正好卡在边界上被切成两半。
        # add_start_index=True：在元数据里记录每块在原文中的起始位置。
        self._splitter_level_1 = RecursiveCharacterTextSplitter(
            chunk_size=level_1_size,
            chunk_overlap=level_1_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""],
        )
        self._splitter_level_2 = RecursiveCharacterTextSplitter(
            chunk_size=level_2_size,
            chunk_overlap=level_2_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""],
        )
        self._splitter_level_3 = RecursiveCharacterTextSplitter(
            chunk_size=level_3_size,
            chunk_overlap=level_3_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""],
        )

    @staticmethod
    def _build_chunk_id(filename: str, page_number: int, level: int, index: int) -> str:
        """生成块的唯一标识：文件名::p页码::l层级::序号，例如 test.pdf::p0::l3::7"""
        return f"{filename}::p{page_number}::l{level}::{index}"

    def _split_page_to_three_levels(
        self,
        text: str,
        base_doc: Dict,
        page_global_chunk_idx: int,
    ) -> List[Dict]:
        """把一页文本切成三级分块，返回所有层级的块（扁平列表，靠 chunk_level 区分）。

        采用"套娃式"切分：先把整页切成 L1 → 对每个 L1 的文本切成 L2 → 对每个 L2 的文本切成 L3。
        注意：L2 之间有 overlap，所以子块和父块的边界不是严格对齐的（L3 可能横跨两个 L2 的重叠区）。

        :param text: 这一页的正文
        :param base_doc: 公共元数据（文件名、路径、类型、页码），每块都会带上
        :param page_global_chunk_idx: 全局块序号的起始值（保证整篇文档的 chunk_idx 连续递增）
        """
        if not text:
            return []

        root_chunks: List[Dict] = []
        page_number = int(base_doc.get("page_number", 0))
        filename = base_doc["filename"]

        # 第一轮：整页 → L1
        level_1_docs = self._splitter_level_1.create_documents([text], [base_doc])
        # 三个计数器分别给每层的块编号（每页从 0 开始）
        level_1_counter = 0
        level_2_counter = 0
        level_3_counter = 0

        for level_1_doc in level_1_docs:
            level_1_text = (level_1_doc.page_content or "").strip()
            if not level_1_text:
                continue
            level_1_id = self._build_chunk_id(filename, page_number, 1, level_1_counter)
            level_1_counter += 1

            level_1_chunk = {
                **base_doc,                         # 把公共元数据展开进来
                "text": level_1_text,
                "chunk_id": level_1_id,
                "parent_chunk_id": "",              # L1 是根，没有父亲
                "root_chunk_id": level_1_id,        # 根块的父亲就是自己
                "chunk_level": 1,
                "chunk_idx": page_global_chunk_idx,
            }
            page_global_chunk_idx += 1
            root_chunks.append(level_1_chunk)

            # 第二轮：L1 文本 → L2
            level_2_docs = self._splitter_level_2.create_documents([level_1_text], [base_doc])
            for level_2_doc in level_2_docs:
                level_2_text = (level_2_doc.page_content or "").strip()
                if not level_2_text:
                    continue
                level_2_id = self._build_chunk_id(filename, page_number, 2, level_2_counter)
                level_2_counter += 1

                level_2_chunk = {
                    **base_doc,
                    "text": level_2_text,
                    "chunk_id": level_2_id,
                    "parent_chunk_id": level_1_id,  # 父亲是所属的 L1
                    "root_chunk_id": level_1_id,
                    "chunk_level": 2,
                    "chunk_idx": page_global_chunk_idx,
                }
                page_global_chunk_idx += 1
                root_chunks.append(level_2_chunk)

                # 第三轮：L2 文本 → L3
                level_3_docs = self._splitter_level_3.create_documents([level_2_text], [base_doc])
                for level_3_doc in level_3_docs:
                    level_3_text = (level_3_doc.page_content or "").strip()
                    if not level_3_text:
                        continue
                    level_3_id = self._build_chunk_id(filename, page_number, 3, level_3_counter)
                    level_3_counter += 1
                    root_chunks.append({
                        **base_doc,
                        "text": level_3_text,
                        "chunk_id": level_3_id,
                        "parent_chunk_id": level_2_id,  # 叶子块的父亲是所属的 L2
                        "root_chunk_id": level_1_id,
                        "chunk_level": 3,
                        "chunk_idx": page_global_chunk_idx,
                    })
                    page_global_chunk_idx += 1

        return root_chunks

    def load_document(self, file_path: str, filename: str) -> list[dict]:
        """
        加载单个文档并分片
        :param file_path: 文件路径
        :param filename: 文件名
        :return: 分片后的文档列表（每项是 dict，含 text / chunk_id / chunk_level 等字段）
        """
        file_lower = filename.lower()

        # 按扩展名选择对应的解析器（PDF / Word / Excel）
        if file_lower.endswith(".pdf"):
            doc_type = "PDF"
            loader = PyPDFLoader(file_path)
        elif file_lower.endswith((".docx", ".doc")):
            doc_type = "Word"
            loader = Docx2txtLoader(file_path)
        elif file_lower.endswith((".xlsx", ".xls")):
            doc_type = "Excel"
            loader = UnstructuredExcelLoader(file_path)
        else:
            raise ValueError(f"不支持的文件类型: {filename}")

        try:
            # loader.load() 返回 Document 对象列表：PDF 按页一个 Document，Word/Excel 整个文件一个
            raw_docs = loader.load()
            documents = []
            page_global_chunk_idx = 0
            for doc in raw_docs:
                # 公共元数据：每个分块都会继承
                base_doc = {
                    "filename": filename,
                    "file_path": file_path,
                    "file_type": doc_type,
                    "page_number": doc.metadata.get("page", 0),
                }
                page_chunks = self._split_page_to_three_levels(
                    text=(doc.page_content or "").strip(),
                    base_doc=base_doc,
                    page_global_chunk_idx=page_global_chunk_idx,
                )
                page_global_chunk_idx += len(page_chunks)
                documents.extend(page_chunks)
            return documents
        except Exception as e:
            # 把所有异常统一包装，附加上下文信息（raise ... from e 能保留原始异常链，这里没写，可改进）
            raise Exception(f"处理文档失败: {str(e)}")

    def load_documents_from_folder(self, folder_path: str) -> list[dict]:
        """
        从文件夹加载所有文档并分片
        :param folder_path: 文件夹路径
        :return: 所有分片后的文档列表
        """
        all_documents = []

        for filename in os.listdir(folder_path):
            file_lower = filename.lower()
            if not (file_lower.endswith(".pdf") or file_lower.endswith((".docx", ".doc")) or file_lower.endswith((".xlsx", ".xls"))):
                continue

            file_path = os.path.join(folder_path, filename)
            try:
                documents = self.load_document(file_path, filename)
                all_documents.extend(documents)
            except Exception:
                continue  # 单个文件失败不影响其他文件，跳过继续

        return all_documents
