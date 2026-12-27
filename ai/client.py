import time

from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
)

from asistente.config.settings import Settings


MAX_ROUNDS = 2
PAUSE_BETWEEN_ROUNDS = 2.0

RECOVERABLE_STATUS_CODES = {
    404, 408, 409, 429, 500, 502, 503, 504
}

FATAL_STATUS_CODES = {
    400, 401, 403
}


class AIClient:
    def __init__(self, settings: Settings):
        self.settings = settings

        if not settings.models:
            raise ValueError("Debe existir al menos un modelo configurado.")

        self.models = tuple(settings.models)
        self.model = self.models[0]
        self.last_successful_model = None

        self.client = OpenAI(
            api_key=settings.nvidia_api_key,
            base_url=settings.nvidia_base_url,
            timeout=120.0,
            max_retries=0,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
    ) -> str:
        """Genera una respuesta a partir de un mensaje de usuario."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("El prompt no puede estar vacío.")

        return self.generate_messages(
            messages=[
                {
                    "role": "user",
                    "content": prompt.strip(),
                }
            ],
            max_tokens=max_tokens,
        )

    def generate_messages(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
    ) -> str:
        """Genera respuestas con failover de hasta dos vueltas."""

        if not isinstance(messages, list) or not messages:
            raise ValueError("La lista de mensajes no puede estar vacía.")

        valid_roles = {"system", "user", "assistant"}

        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError(
                    f"El mensaje {index} debe ser un diccionario."
                )

            role = message.get("role")
            content = message.get("content")

            if role not in valid_roles:
                raise ValueError(
                    f"Rol no válido en el mensaje {index}: {role!r}."
                )

            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"El contenido del mensaje {index} no puede estar vacío."
                )

        formatted_messages = [
            {
                "role": message["role"],
                "content": message["content"].strip(),
            }
            for message in messages
        ]

        token_limit = (
            max_tokens
            if max_tokens is not None
            else self.settings.max_tokens
        )

        if not isinstance(token_limit, int) or token_limit <= 0:
            raise ValueError("max_tokens debe ser un entero positivo.")

        failures = []

        for round_number in range(1, MAX_ROUNDS + 1):

            if round_number > 1:
                print(
                    f"[AIClient] Iniciando segunda vuelta. "
                    f"Pausa: {PAUSE_BETWEEN_ROUNDS:.1f}s"
                )
                time.sleep(PAUSE_BETWEEN_ROUNDS)

            print(
                f"[AIClient] Vuelta {round_number}/{MAX_ROUNDS}"
            )

            for model in self.models:
                start_time = time.monotonic()

                print(
                    f"[AIClient] Intentando modelo: {model} "
                    f"(vuelta {round_number})"
                )

                try:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=formatted_messages,
                        max_tokens=token_limit,
                        temperature=self.settings.temperature,
                    )

                    latency = time.monotonic() - start_time

                    if not response.choices:
                        detail = "NVIDIA devolvió choices vacío."
                        failures.append(
                            f"{model} [vuelta {round_number}]: {detail}"
                        )
                        print(
                            f"[AIClient] FALLO | {model} | "
                            f"{latency:.2f}s | {detail}"
                        )
                        continue

                    choice = response.choices[0]
                    content = choice.message.content
                    finish_reason = choice.finish_reason

                    if finish_reason == "length":
                        detail = (
                            "Generación incompleta: "
                            "se alcanzó el límite de tokens."
                        )
                        failures.append(
                            f"{model} [vuelta {round_number}]: {detail}"
                        )
                        print(
                            f"[AIClient] FALLO | {model} | "
                            f"{latency:.2f}s | {detail}"
                        )
                        continue

                    if not isinstance(content, str) or not content.strip():
                        detail = (
                            f"Respuesta vacía. "
                            f"finish_reason={finish_reason!r}"
                        )
                        failures.append(
                            f"{model} [vuelta {round_number}]: {detail}"
                        )
                        print(
                            f"[AIClient] FALLO | {model} | "
                            f"{latency:.2f}s | {detail}"
                        )
                        continue

                    self.model = model
                    self.last_successful_model = model

                    print(
                        f"[AIClient] ÉXITO | Modelo: {model} | "
                        f"Vuelta: {round_number} | "
                        f"Latencia: {latency:.2f}s | "
                        f"Tokens: {token_limit}"
                    )

                    return content.strip()

                except APIStatusError as exc:
                    latency = time.monotonic() - start_time
                    status_code = exc.status_code

                    detail = (
                        f"HTTP {status_code}: "
                        f"{str(exc.body)[:500]}"
                    )

                    failures.append(
                        f"{model} [vuelta {round_number}]: {detail}"
                    )

                    print(
                        f"[AIClient] ERROR | Modelo: {model} | "
                        f"HTTP: {status_code} | "
                        f"Latencia: {latency:.2f}s"
                    )

                    if status_code in FATAL_STATUS_CODES:
                        raise RuntimeError(
                            "Error no recuperable de NVIDIA. "
                            f"Modelo: {model}. {detail}"
                        ) from exc

                    if status_code not in RECOVERABLE_STATUS_CODES:
                        raise RuntimeError(
                            "Código HTTP no clasificado como recuperable. "
                            f"Modelo: {model}. {detail}"
                        ) from exc

                except (APIConnectionError, APITimeoutError) as exc:
                    latency = time.monotonic() - start_time

                    detail = type(exc).__name__

                    failures.append(
                        f"{model} [vuelta {round_number}]: {detail}"
                    )

                    print(
                        f"[AIClient] ERROR DE CONEXIÓN | "
                        f"Modelo: {model} | "
                        f"Tipo: {detail} | "
                        f"Latencia: {latency:.2f}s"
                    )

        details = "; ".join(failures)

        raise RuntimeError(
            f"Todos los modelos NVIDIA han fallado "
            f"tras {MAX_ROUNDS} vueltas. "
            f"Detalle: {details}"
        )

    def close(self) -> None:
        self.client.close()
