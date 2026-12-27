from asistente.database.repository import MemoryRepository

class MemoryManager:
    def __init__(self, repository: MemoryRepository):
        self.repository = repository

    def remember(
        self,
        content: str,
        category: str,
        importance: int = 3,
        source: str | None = None,
    ) -> int:
        if not content or not content.strip():
            raise ValueError("El recuerdo no puede estar vacío.")

        existing = self.repository.search_memories(
            content.strip(),
            limit=10,
        )

        for memory in existing:
            if memory["content"].casefold() == content.strip().casefold():
                return memory["id"]

        return self.repository.save_memory(
            content=content,
            category=category,
            importance=importance,
            source=source,
        )

    def recall(self, memory_id: int) -> dict | None:
        return self.repository.get_memory(memory_id)

    def retrieve_context(
        self,
        query: str,
        limit: int = 10,
    ) -> list[dict]:
        if not query or not query.strip():
            return []

        return self.repository.search_memories(
            query=query.strip(),
            limit=limit,
        )

    def list_memories(
        self,
        category: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        return self.repository.list_memories(
            category=category,
            limit=limit,
        )

    def update(
        self,
        memory_id: int,
        content: str | None = None,
        category: str | None = None,
        importance: int | None = None,
        source: str | None = None,
    ) -> bool:
        return self.repository.update_memory(
            memory_id=memory_id,
            content=content,
            category=category,
            importance=importance,
            source=source,
        )

    def forget(self, memory_id: int) -> bool:
        return self.repository.delete_memory(memory_id)
