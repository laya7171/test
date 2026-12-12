import os
from psycopg_pool import AsyncConnectionPool


class RdbmsMemoryService:
    def __init__(self, dsn: str | None = None):
        self.dsn = dsn or os.getenv(
            "DATABASE_URL",
            "postgresql://postgres:postgres@localhost:5432/rag_db",
        )
        self.pool = AsyncConnectionPool(conninfo=self.dsn, open=False)

    async def init_db(self):
        """Open the connection pool and create the table + index if missing."""
        await self.pool.open()
        async with self.pool.connection() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id SERIAL PRIMARY KEY,
                    user_id VARCHAR(128) NOT NULL,
                    role VARCHAR(20) NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chat_user_time
                ON chat_messages (user_id, created_at DESC);
            """)

    async def close_db(self):
        await self.pool.close()

    async def add_turn(self, user_id: str, user_msg: str, clean_answer: str):
        """Persist both the user prompt and assistant reply in one transaction."""
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    "INSERT INTO chat_messages (user_id, role, content) VALUES (%s, %s, %s)",
                    (user_id, "user", user_msg),
                )
                await conn.execute(
                    "INSERT INTO chat_messages (user_id, role, content) VALUES (%s, %s, %s)",
                    (user_id, "assistant", clean_answer),
                )

    async def get_recent_history(self, user_id: str, limit: int = 10) -> list[dict]:
        """Fetch the last `limit` messages for a user, ordered oldest -> newest."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT role, content
                FROM (
                    SELECT id, role, content, created_at
                    FROM chat_messages
                    WHERE user_id = %s
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                ) sub
                ORDER BY created_at ASC, id ASC;
                """,
                (user_id, limit),
            )
            rows = await cur.fetchall()
            return [{"role": row[0], "content": row[1]} for row in rows]
