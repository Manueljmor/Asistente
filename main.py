from asistente.config.settings import load_settings
from asistente.ai.client import AIClient
from asistente.core.assistant import Assistant
from asistente.database.repository import MemoryRepository
from asistente.memory.manager import MemoryManager


def main():
    settings = load_settings()
    ai_client = AIClient(settings)
    memory_repository = MemoryRepository(settings.database_path)
    memory_manager = MemoryManager(memory_repository)

    try:
        assistant = Assistant(ai_client, memory_manager)

        print("=" * 50)
        print("ASISTENTE PERSONAL")
        print("NVIDIA NIM")
        print("Escribe /salir para terminar.")
        print("=" * 50)

        while True:
            try:
                message = input("\nTú: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nCerrando asistente.")
                break

            if not message:
                continue

            if message.lower() == "/salir":
                print("Cerrando asistente.")
                break

            try:
                response = assistant.respond(message)
                print(f"\nAsistente: {response}")

            except Exception as error:
                print(f"\nError al generar respuesta: {error}")

    finally:
        ai_client.close()


if __name__ == "__main__":
    main()
