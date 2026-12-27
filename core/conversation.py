from uuid import UUID, uuid4


class Conversation:
    """Gestiona sesiones de conversación temporales en memoria."""

    def __init__(self, max_messages: int = 20):
        if not isinstance(max_messages, int) or isinstance(max_messages, bool) or max_messages <= 0:
            raise ValueError("max_messages debe ser un entero positivo.")

        self.max_messages = max_messages
        self.sessions: dict[str, list[dict[str, str]]] = {}

    def create_session(self) -> str:
        """Crea una sesión independiente."""
        session_id = str(uuid4())
        self.sessions[session_id] = []
        return session_id

    def restore_session(self, session_id: str) -> None:
        """Registra en RAM una sesión persistida, sin recuperar mensajes."""

        if not isinstance(session_id, str):
            raise ValueError("El identificador de sesión debe ser texto.")

        try:
            parsed_id = UUID(session_id)
        except (ValueError, AttributeError):
            raise ValueError("El identificador de sesión no es un UUID válido.")

        if str(parsed_id) != session_id:
            raise ValueError("El UUID debe estar en formato canónico.")

        if session_id in self.sessions:
            raise ValueError("La sesión ya existe en memoria.")

        self.sessions[session_id] = []

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Añade un mensaje y mantiene intercambios completos."""

        if session_id not in self.sessions:
            raise KeyError("La sesión no existe.")

        if role not in ("user", "assistant"):
            raise ValueError("El rol debe ser 'user' o 'assistant'.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("El contenido del mensaje no puede estar vacío.")

        history = self.sessions[session_id]

        if role == "user":
            if history and history[-1]["role"] == "user":
                raise ValueError(
                    "No puede añadirse otro mensaje de usuario sin respuesta previa."
                )

        elif not history or history[-1]["role"] != "user":
            raise ValueError(
                "La respuesta del asistente debe corresponder a un mensaje de usuario."
            )

        history.append({
            "role": role,
            "content": content.strip(),
        })

        # Recortar únicamente después de completar un intercambio.
        if role == "assistant":
            while len(history) > self.max_messages:
                if (
                    len(history) >= 2
                    and history[0]["role"] == "user"
                    and history[1]["role"] == "assistant"
                ):
                    del history[:2]
                else:
                    raise RuntimeError(
                        "El historial ha perdido la integridad de sus intercambios."
                    )


    def get_messages(self, session_id: str) -> list[dict[str, str]]:
        """Devuelve una copia del historial."""
        if session_id not in self.sessions:
            raise KeyError("La sesión no existe.")

        return [message.copy() for message in self.sessions[session_id]]

    def clear_session(self, session_id: str) -> None:
        """Vacía el historial sin eliminar la sesión."""
        if session_id not in self.sessions:
            raise KeyError("La sesión no existe.")

        self.sessions[session_id].clear()

    def delete_session(self, session_id: str) -> None:
        """Elimina una sesión y todo su historial."""
        if session_id not in self.sessions:
            raise KeyError("La sesión no existe.")

        del self.sessions[session_id]
