"""父级分块文档存储（用于 Auto-merging Retriever）

【作用】
    存放 L1 / L2 父块的正文。Milvus 里只有 L3 叶子块的向量，
    检索命中叶子块后，如果要"向上合并成更大的父块"，就来这里按 chunk_id 取父块正文。
    用 MySQL 类比：这是 Milvus 主表旁边的一张"从表"，chunk_id 是关联键。

【存储方式】
    一个本地 JSON 文件（默认 data/parent_chunks.json），结构：
        {
            "文件名::p页码::l层级::序号": { "text": ..., "filename": ..., "chunk_level": ..., ... },
            ...
        }
    key 是 chunk_id，value 是父块的完整信息。
    每次读写都是"整文件读入 / 整文件写回"，数据量大了会成为瓶颈（可以换成 SQLite 或 Milvus 的标量字段）。
"""
import json
from pathlib import Path
from typing import Dict, List


class ParentChunkStore:
    """基于本地 JSON 的父级分块存储。"""

    def __init__(self, store_path: Path | None = None):
        base_dir = Path(__file__).resolve().parent
        # 存储文件路径：默认 <项目根>/data/parent_chunks.json
        self.store_path = store_path or (base_dir.parent / "data" / "parent_chunks.json")
        # 确保目录存在（exist_ok=True：目录已存在也不报错）
        self.store_path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> Dict[str, dict]:
        """读取整个存储文件，返回 {chunk_id: 父块信息}。文件不存在或损坏时返回空字典。"""
        if not self.store_path.exists():
            return {}
        try:
            with open(self.store_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
            return {}
        except Exception:
            # 任何读取异常都当作空存储，不让程序崩溃
            return {}

    def _save(self, data: Dict[str, dict]) -> None:
        """把整个存储写回磁盘（先写临时文件再替换，防止写一半损坏文件）"""
        tmp_path = self.store_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            # ensure_ascii=False：中文原样保存，不转成 \\uXXXX
            json.dump(data, f, ensure_ascii=False)
        # replace 是原子操作：要么完整替换成功，要么保持旧文件
        tmp_path.replace(self.store_path)

    def upsert_documents(self, docs: List[dict]) -> int:
        """写入/更新父级分块，返回写入条数。

        upsert = update + insert：chunk_id 已存在就覆盖，不存在就新增。
        """
        if not docs:
            return 0

        store = self._load()
        upserted = 0
        for doc in docs:
            chunk_id = (doc.get("chunk_id") or "").strip()
            if not chunk_id:
                continue  # 没有 id 的脏数据跳过
            # 只保存需要的字段，组成一条扁平的记录
            store[chunk_id] = {
                "text": doc.get("text", ""),
                "filename": doc.get("filename", ""),
                "file_type": doc.get("file_type", ""),
                "file_path": doc.get("file_path", ""),
                "page_number": doc.get("page_number", 0),
                "chunk_id": chunk_id,
                "parent_chunk_id": doc.get("parent_chunk_id", ""),
                "root_chunk_id": doc.get("root_chunk_id", ""),
                "chunk_level": int(doc.get("chunk_level", 0) or 0),
                "chunk_idx": int(doc.get("chunk_idx", 0) or 0),
            }
            upserted += 1

        self._save(store)
        return upserted

    def get_documents_by_ids(self, chunk_ids: List[str]) -> List[dict]:
        """按 chunk_id 批量取父块。不存在的 id 会被静默跳过。"""
        if not chunk_ids:
            return []
        store = self._load()
        # 列表推导式：遍历 id，只保留 store 里存在的
        return [store[item] for item in chunk_ids if item in store]

    def delete_by_filename(self, filename: str) -> int:
        """按文件名删除父级分块，返回删除条数。"""
        if not filename:
            return 0

        store = self._load()
        before = len(store)
        # 字典推导式：只保留 filename 不等于目标值的记录（相当于过滤后重建）
        filtered = {
            key: value for key, value in store.items()
            if value.get("filename") != filename
        }
        deleted = before - len(filtered)
        if deleted > 0:
            self._save(filtered)
        return deleted
