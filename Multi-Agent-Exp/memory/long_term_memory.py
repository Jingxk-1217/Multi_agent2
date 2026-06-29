"""
长期记忆管理器

负责用户偏好、知识的存储、检索和更新。
支持 Chroma 向量检索 + SQLite 关键词匹配双模检索。
"""

import sqlite3
from datetime import datetime
from typing import Dict, List, Optional, Any
from pathlib import Path


class LongTermMemory:
    """长期记忆管理器 - 跨会话持久化用户信息"""

    def __init__(self, memory_db_path: str = "./data/long_term_memory.db",
                 vector_config: Optional[Dict[str, Any]] = None):
        """初始化长期记忆管理器

        Args:
            memory_db_path: 长期记忆数据库路径
            vector_config: Chroma 向量检索配置（None 时仅使用关键词匹配）
        """
        self.db_path = memory_db_path
        self._ensure_database()
        self.vector_store = None
        if vector_config and vector_config.get("enabled", False):
            try:
                from memory.vector_store import EmbeddingProvider, VectorStore
                embedding_provider = EmbeddingProvider(vector_config)
                self.vector_store = VectorStore(vector_config, embedding_provider)
                if self.vector_store.available:
                    synced = self.vector_store.sync_from_sqlite(self)
                    print(f"[LongTermMemory] 向量检索已启用，已同步 {synced} 条")
            except Exception as e:
                print(f"[LongTermMemory] 向量存储初始化失败，回退到关键词匹配: {e}")
                self.vector_store = None

    def _ensure_database(self):
        """确保数据库文件存在，如果不存在则初始化"""
        if not Path(self.db_path).exists():
            from data.init_memory_db import init_memory_database
            init_memory_database(self.db_path)

    def _get_connection(self) -> sqlite3.Connection:
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # 返回字典形式的结果
        return conn

    # ==================== 用户管理 ====================

    def get_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        """获取用户概况"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT user_id, created_at, last_active
            FROM users
            WHERE user_id = ?
        """, (user_id,))

        row = cursor.fetchone()
        conn.close()

        if row:
            return dict(row)
        return None

    def create_or_update_user(self, user_id: str) -> bool:
        """创建或更新用户记录"""
        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                INSERT INTO users (user_id, created_at, last_active)
                VALUES (?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    last_active = CURRENT_TIMESTAMP
            """, (user_id,))

            conn.commit()
            return True
        except Exception as e:
            print(f"创建/更新用户失败: {e}")
            return False
        finally:
            conn.close()

    def update_user_activity(self, user_id: str) -> bool:
        """更新用户最后活跃时间"""
        return self.create_or_update_user(user_id)

    # ==================== 用户偏好管理 ====================

    def save_preference(self, user_id: str, key: str, value: str) -> bool:
        """保存用户偏好"""
        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            self.create_or_update_user(user_id)

            cursor.execute("""
                INSERT INTO user_preferences (user_id, key, value, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id, key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = CURRENT_TIMESTAMP
            """, (user_id, key, value))

            conn.commit()
            return True
        except Exception as e:
            print(f"保存偏好失败: {e}")
            return False
        finally:
            conn.close()

    def get_preference(self, user_id: str, key: str, default: Optional[str] = None) -> Optional[str]:
        """获取用户偏好"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT value
            FROM user_preferences
            WHERE user_id = ? AND key = ?
        """, (user_id, key))

        row = cursor.fetchone()
        conn.close()

        if row:
            return row["value"]
        return default

    def get_all_preferences(self, user_id: str) -> Dict[str, str]:
        """获取用户的所有偏好"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT key, value
            FROM user_preferences
            WHERE user_id = ?
        """, (user_id,))

        rows = cursor.fetchall()
        conn.close()

        return {row["key"]: row["value"] for row in rows}

    # ==================== 用户知识管理 ====================

    def save_knowledge(self, user_id: str, category: str, content: str,
                       confidence: float = 0.8) -> bool:
        """保存用户知识，同时索引到 Chroma 向量存储"""
        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            self.create_or_update_user(user_id)

            cursor.execute("""
                INSERT INTO user_knowledge (user_id, category, content, confidence, created_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (user_id, category, content, confidence))

            conn.commit()
            knowledge_id = cursor.lastrowid

            # 同步索引到 Chroma 向量存储
            if self.vector_store:
                try:
                    self.vector_store.add_knowledge(
                        knowledge_id=knowledge_id,
                        content=content,
                        user_id=user_id,
                        metadata={"category": category, "confidence": confidence}
                    )
                except Exception as e:
                    print(f"[LongTermMemory] 向量索引知识失败 (不影响SQLite存储): {e}")

            return True
        except Exception as e:
            print(f"保存知识失败: {e}")
            return False
        finally:
            conn.close()

    def get_knowledge_by_category(self, user_id: str, category: str,
                                  limit: int = 10) -> List[Dict[str, Any]]:
        """按分类获取用户知识"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT knowledge_id, category, content, confidence, created_at
            FROM user_knowledge
            WHERE user_id = ? AND category = ?
            ORDER BY created_at DESC
            LIMIT ?
        """, (user_id, category, limit))

        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def get_relevant_knowledge(self, user_id: str, query: str,
                               top_k: int = 3) -> List[Dict[str, Any]]:
        """检索与查询相关的用户知识

        优先使用 Chroma 语义检索，失败或不可用时回退到关键词匹配。
        """
        # 优先使用 Chroma 向量检索（语义匹配）
        if self.vector_store:
            try:
                vector_top_k = self.vector_store._config.get("top_k", top_k)
                results = self.vector_store.search(query, user_id, vector_top_k)
                if results:
                    return results[:top_k]
            except Exception as e:
                print(f"[LongTermMemory] 向量检索失败，回退到关键词匹配: {e}")

        # 回退到 LIKE 关键词匹配
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT knowledge_id, category, content, confidence, created_at
            FROM user_knowledge
            WHERE user_id = ? AND content LIKE ?
            ORDER BY confidence DESC, created_at DESC
            LIMIT ?
        """, (user_id, f"%{query}%", top_k))

        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def get_all_knowledge(self, user_id: str = None, limit: int = 50) -> List[Dict[str, Any]]:
        """获取所有用户知识

        Args:
            user_id: 用户ID（None 时返回所有用户的知识）
            limit: 返回数量限制
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        if user_id:
            cursor.execute("""
                SELECT k.knowledge_id, k.user_id, k.category, k.content,
                       k.confidence, k.created_at
                FROM user_knowledge k
                WHERE k.user_id = ?
                ORDER BY k.created_at DESC
                LIMIT ?
            """, (user_id, limit))
        else:
            cursor.execute("""
                SELECT k.knowledge_id, k.user_id, k.category, k.content,
                       k.confidence, k.created_at
                FROM user_knowledge k
                ORDER BY k.created_at DESC
                LIMIT ?
            """, (limit,))

        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    # ==================== 工具方法 ====================

    def delete_preference(self, user_id: str, key: str) -> bool:
        """删除用户偏好"""
        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                DELETE FROM user_preferences
                WHERE user_id = ? AND key = ?
            """, (user_id, key))

            conn.commit()
            return True
        except Exception as e:
            print(f"删除偏好失败: {e}")
            return False
        finally:
            conn.close()

    def delete_knowledge(self, knowledge_id: int) -> bool:
        """删除指定知识，同步删除 Chroma 向量"""
        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                DELETE FROM user_knowledge
                WHERE knowledge_id = ?
            """, (knowledge_id,))

            conn.commit()

            # 同步删除 Chroma 向量
            if self.vector_store:
                try:
                    self.vector_store.delete_knowledge(knowledge_id)
                except Exception as e:
                    print(f"[LongTermMemory] 删除向量知识失败 (不影响SQLite): {e}")

            return True
        except Exception as e:
            print(f"删除知识失败: {e}")
            return False
        finally:
            conn.close()
