import sqlite3
from uuid import uuid4

MAX_MEMORY_STORAGE_BYTES = 100 * 1024 * 1024
MAX_DATABASE_BYTES = 48 * 1024 * 1024
MAX_DATABASE_PAGES = MAX_DATABASE_BYTES // 4096
MAX_AUXILIARY_BYTES = 4 * 1024 * 1024

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class MemoryRepository:
    def __init__(self, database_path: Path):
        self.database_path = Path(database_path).resolve()

        if MAX_DATABASE_PAGES * 4096 != MAX_DATABASE_BYTES:
            raise RuntimeError("Configuración de cuota SQLite inválida.")

    def _check_storage_budget(
        self,
        transaction_active: bool = False,
    ) -> None:
        """Comprueba la cuota de almacenamiento de memoria."""

        directory = self.database_path.parent

        if not directory.exists():
            raise RuntimeError("El directorio de memoria no existe.")

        database_bytes = 0
        auxiliary_bytes = 0
        total_bytes = 0

        for path in directory.iterdir():
            if not path.is_file():
                continue

            size = path.stat().st_size
            total_bytes += size

            if path == self.database_path:
                database_bytes = size
            else:
                auxiliary_bytes += size

        if database_bytes > MAX_DATABASE_BYTES:
            raise RuntimeError(
                "Memoria llena: la base de datos supera su límite."
            )

        if transaction_active:
            if total_bytes > MAX_MEMORY_STORAGE_BYTES:
                raise RuntimeError(
                    "Memoria llena: se alcanzaría la cuota máxima "
                    "de 100 MiB."
                )
        elif auxiliary_bytes > MAX_AUXILIARY_BYTES:
            raise RuntimeError(
                "Memoria llena: se ha superado el presupuesto "
                "auxiliar previo a la escritura."
            )

    @contextmanager
    def _connect(
        self,
        write: bool = False,
    ) -> Iterator[sqlite3.Connection]:

        connection = sqlite3.connect(
            self.database_path,
            timeout=10,
        )

        connection.row_factory = sqlite3.Row

        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = DELETE")
            connection.execute("PRAGMA temp_store = MEMORY")

            connection.execute(
                f"PRAGMA max_page_count = {MAX_DATABASE_PAGES}"
            )

            if write:
                connection.execute("BEGIN IMMEDIATE")
                self._check_storage_budget()

                try:
                    yield connection
                    self._check_storage_budget(
                        transaction_active=True
                    )
                    connection.commit()

                except Exception:
                    connection.rollback()
                    raise

            else:
                with connection:
                    yield connection

        finally:
            connection.close()

    def initialize(self) -> None:
        """Inicializa el esquema respetando la cuota de almacenamiento."""

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        statements = [
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                category TEXT NOT NULL,
                importance INTEGER NOT NULL
                    CHECK (importance BETWEEN 1 AND 5),
                source TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT,
                objectives TEXT,
                technologies TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                reason TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (project_id)
                    REFERENCES projects(id)
                    ON DELETE SET NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER,
                title TEXT NOT NULL,
                description TEXT,
                priority INTEGER NOT NULL DEFAULT 3
                    CHECK (priority BETWEEN 1 AND 5),
                status TEXT NOT NULL DEFAULT 'pending',
                due_date TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (project_id)
                    REFERENCES projects(id)
                    ON DELETE SET NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_memories_category
                ON memories(category)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_decisions_project
                ON decisions(project_id)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_tasks_project_status
                ON tasks(project_id, status)
            """,
        ]

        with self._connect(write=True) as connection:
            for statement in statements:
                connection.execute(statement)



    def initialize_sessions(self) -> None:
        """Crea el esquema de sesiones sin modificar las tablas existentes."""

        statements = [
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                is_active INTEGER NOT NULL DEFAULT 0
                    CHECK (is_active IN (0, 1))
            )
            """,
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_one_active
            ON sessions(is_active)
            WHERE is_active = 1
            """,
        ]

        with self._connect(write=True) as connection:
            for statement in statements:
                connection.execute(statement)

    def get_active_session(self) -> str | None:
        """Devuelve el identificador de la sesión activa, si existe."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT session_id
                FROM sessions
                WHERE is_active = 1
                LIMIT 1
                """
            ).fetchone()

            return row["session_id"] if row else None

    def create_session(self) -> str:
        """Crea una sesión y desactiva la anterior en una transacción."""

        session_id = str(uuid4())

        with self._connect(write=True) as connection:
            connection.execute(
                """
                UPDATE sessions
                SET is_active = 0,
                    updated_at = CURRENT_TIMESTAMP
                WHERE is_active = 1
                """
            )

            connection.execute(
                """
                INSERT INTO sessions (session_id, is_active)
                VALUES (?, 1)
                """,
                (session_id,),
            )

        return session_id

    def save_memory(
        self,
        content: str,
        category: str,
        importance: int = 3,
        source: str | None = None,
    ) -> int:
        if not content or not content.strip():
            raise ValueError("El contenido no puede estar vacío.")

        if not category or not category.strip():
            raise ValueError("La categoría no puede estar vacía.")

        if not 1 <= importance <= 5:
            raise ValueError("La importancia debe estar entre 1 y 5.")

        with self._connect(write=True) as connection:
            cursor = connection.execute(
                """
                INSERT INTO memories
                    (content, category, importance, source)
                VALUES (?, ?, ?, ?)
                """,
                (
                    content.strip(),
                    category.strip(),
                    importance,
                    source,
                ),
            )

            return cursor.lastrowid

    def get_memory(self, memory_id: int) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()

            return dict(row) if row else None

    def list_memories(
        self,
        category: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        if limit < 1:
            raise ValueError("El límite debe ser mayor que cero.")

        with self._connect() as connection:
            if category:
                rows = connection.execute(
                    """
                    SELECT * FROM memories
                    WHERE category = ?
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (category, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM memories
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

            return [dict(row) for row in rows]

    def search_memories(
        self,
        query: str,
        limit: int = 20,
    ) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("La búsqueda no puede estar vacía.")

        if limit < 1:
            raise ValueError("El límite debe ser mayor que cero.")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM memories
                WHERE content LIKE ?
                ORDER BY importance DESC, updated_at DESC
                LIMIT ?
                """,
                (f"%{query.strip()}%", limit),
            ).fetchall()

            return [dict(row) for row in rows]

    def update_memory(
        self,
        memory_id: int,
        content: str | None = None,
        category: str | None = None,
        importance: int | None = None,
        source: str | None = None,
    ) -> bool:
        updates = {}

        if content is not None:
            if not content.strip():
                raise ValueError("El contenido no puede estar vacío.")
            updates["content"] = content.strip()

        if category is not None:
            if not category.strip():
                raise ValueError("La categoría no puede estar vacía.")
            updates["category"] = category.strip()

        if importance is not None:
            if not 1 <= importance <= 5:
                raise ValueError("La importancia debe estar entre 1 y 5.")
            updates["importance"] = importance

        if source is not None:
            updates["source"] = source

        if not updates:
            raise ValueError("No hay campos que actualizar.")

        assignments = ", ".join(
            f"{field} = ?" for field in updates
        )

        values = list(updates.values())
        values.extend([memory_id])

        with self._connect(write=True) as connection:
            cursor = connection.execute(
                f"""
                UPDATE memories
                SET {assignments}, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                values,
            )

            return cursor.rowcount > 0

    def delete_memory(self, memory_id: int) -> bool:
        with self._connect(write=True) as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE id = ?",
                (memory_id,),
            )

            return cursor.rowcount > 0
