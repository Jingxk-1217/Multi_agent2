"""
向量存储模块 — Chroma + Embedding 语义检索

提供 EmbeddingProvider（统一 embedding 接口）和 VectorStore（Chroma collection 管理）。
当初始化失败或搜索异常时自动降级，不影响主流程。
"""

from typing import List, Dict, Optional, Any
import os


class EmbeddingProvider:
    """统一的 Embedding 接口

    支持两种模式：
    - 本地模式：sentence-transformers（离线、免费、CPU 友好）
    - 远程模式：OpenAI 兼容 /embeddings 接口
    """

    def __init__(self, config: Dict[str, Any]):
        self._config = config
        self._model = None

    def _lazy_init(self):
        """延迟加载模型（首次调用 embed 时才加载，避免启动阻塞）"""
        if self._model is not None:
            return

        use_local = self._config.get("use_local_embeddings", True)
        if use_local:
            model_name = self._config.get("embedding_model", "all-MiniLM-L6-v2")
            print(f"[Embedding] 加载本地模型: {model_name} ...")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
            print(f"[Embedding] 本地模型加载完成")
        else:
            api_base = self._config.get("embedding_api_base", "")
            api_key = self._config.get("embedding_api_key", "")
            model_name = self._config.get("embedding_model_name", "text-embedding-3-small")
            print(f"[Embedding] 使用远程 embedding: {model_name}")
            from langchain_openai import OpenAIEmbeddings
            self._model = OpenAIEmbeddings(
                model=model_name,
                openai_api_key=api_key,
                openai_api_base=api_base,
            )

    def embed(self, texts: List[str]) -> List[List[float]]:
        """批量文本 → 向量"""
        self._lazy_init()
        if isinstance(texts, str):
            texts = [texts]
        if hasattr(self._model, 'encode'):
            # sentence-transformers
            return self._model.encode(texts, normalize_embeddings=True).tolist()
        else:
            # langchain_openai embeddings
            return [self._model.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        """单条查询文本 → 向量"""
        return self.embed([text])[0]


class VectorStore:
    """Chroma 向量存储

    以 SQLite 为数据源，Chroma 为检索层。knowledge_id 作为 document ID 保证幂等。
    初始化失败或操作异常时静默降级，所有方法返回安全默认值。
    """

    def __init__(self, config: Dict[str, Any], embedding_provider: EmbeddingProvider):
        self._config = config
        self._embedding = embedding_provider
        self._collection = None
        self._available = False

        try:
            import chromadb
            persist_path = config.get("chroma_persist_path", "./data/chroma_db")
            os.makedirs(persist_path, exist_ok=True)

            self._client = chromadb.PersistentClient(path=persist_path)
            self._collection = self._client.get_or_create_collection(
                name="user_knowledge",
                metadata={"hnsw:space": "cosine"}
            )
            self._available = True
            print(f"[VectorStore] Chroma 初始化完成: {persist_path}")
        except Exception as e:
            print(f"[VectorStore] 初始化失败，向量检索不可用: {e}")
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def add_knowledge(
        self,
        knowledge_id: int,
        content: str,
        user_id: str,
        metadata: Optional[Dict] = None
    ) -> bool:
        """索引一条知识到 Chroma

        Args:
            knowledge_id: SQLite 中的 knowledge_id（用作 Chroma doc id）
            content: 知识内容文本
            user_id: 用户 ID
            metadata: 额外元数据（category, confidence 等）
        """
        if not self._available:
            return False
        try:
            embedding = self._embedding.embed_query(content)
            self._collection.upsert(
                ids=[str(knowledge_id)],
                embeddings=[embedding],
                documents=[content],
                metadatas=[{"user_id": user_id, **(metadata or {})}]
            )
            return True
        except Exception as e:
            print(f"[VectorStore] 索引知识失败 (id={knowledge_id}): {e}")
            return False

    def search(
        self,
        query: str,
        user_id: str,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """语义检索相关知识

        Args:
            query: 查询文本
            user_id: 用户 ID（按用户过滤）
            top_k: 返回数量（默认取配置值）

        Returns:
            [{content, category, confidence, knowledge_id}, ...]
        """
        if not self._available:
            return []

        top_k = top_k or self._config.get("top_k", 5)
        threshold = self._config.get("similarity_threshold", 0.5)

        try:
            query_embedding = self._embedding.embed_query(query)
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where={"user_id": user_id},
                include=["documents", "metadatas", "distances"]
            )

            items = []
            if results and results.get("documents") and results["documents"][0]:
                for i, doc in enumerate(results["documents"][0]):
                    dist = results["distances"][0][i] if results.get("distances") else 0
                    meta = results["metadatas"][0][i] if results.get("metadatas") else {}
                    # cosine 距离 → 相似度（0→1=完全相同, 2→-1=完全相反）
                    similarity = 1 - (dist / 2)

                    if similarity >= threshold:
                        items.append({
                            "content": doc,
                            "category": meta.get("category", "其他"),
                            "confidence": meta.get("confidence", 0.8),
                            "knowledge_id": int(results["ids"][0][i]) if results.get("ids") else None,
                            "similarity": round(similarity, 3)
                        })

            return items
        except Exception as e:
            print(f"[VectorStore] 搜索失败: {e}")
            return []

    def delete_knowledge(self, knowledge_id: int) -> bool:
        """从 Chroma 删除一条知识（同步删除）"""
        if not self._available:
            return False
        try:
            self._collection.delete(ids=[str(knowledge_id)])
            return True
        except Exception as e:
            print(f"[VectorStore] 删除向量失败 (id={knowledge_id}): {e}")
            return False

    def sync_from_sqlite(self, long_term_memory) -> int:
        """从 SQLite 全量同步到 Chroma（幂等，用 knowledge_id 做 dedup）

        Args:
            long_term_memory: LongTermMemory 实例

        Returns:
            同步的条目数
        """
        if not self._available:
            return 0

        try:
            all_knowledge = long_term_memory.get_all_knowledge(limit=10000)
            if not all_knowledge:
                return 0

            ids = []
            embeddings = []
            documents = []
            metadatas = []

            for k in all_knowledge:
                content = k.get("content", "")
                if not content:
                    continue
                emb = self._embedding.embed_query(content)
                ids.append(str(k["knowledge_id"]))
                embeddings.append(emb)
                documents.append(content)
                metadatas.append({
                    "user_id": k.get("user_id", ""),
                    "category": k.get("category", "其他"),
                    "confidence": k.get("confidence", 0.8)
                })

            if ids:
                self._collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=metadatas
                )

            print(f"[VectorStore] 同步完成: {len(ids)} 条知识索引")
            return len(ids)
        except Exception as e:
            print(f"[VectorStore] 同步失败: {e}")
            return 0
