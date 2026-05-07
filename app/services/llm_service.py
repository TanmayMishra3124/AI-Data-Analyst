import time
from typing import Tuple

import requests
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class LLMService:

    def __init__(self) -> None:
        self.base_url: str = settings.OLLAMA_BASE_URL
        self.model: str = settings.MODEL_NAME
        self._client: ChatOllama | None = None

    def _get_client(self) -> ChatOllama:
        if self._client is None:
            self._client = ChatOllama(
                model=self.model,
                base_url=self.base_url,
                temperature=0.3,  # lower = more consistent outputs
                num_predict=512,  # cap token output for speed on local hardware
            )
            logger.info(f"ChatOllama client initialised: {self.model} @ {self.base_url}")
        return self._client

    def is_available(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return resp.status_code == 200
        except Exception:
            return False

    def ask(self, system_prompt: str, user_prompt: str) -> Tuple[str, float]:
        if not self.is_available():
            raise RuntimeError("Ollama server is not reachable.")

        client = self._get_client()
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        t_start = time.perf_counter()
        response = client.invoke(messages)
        elapsed = round(time.perf_counter() - t_start, 2)

        answer = response.content.strip()
        logger.info(f"LLM response in {elapsed}s | {len(answer)} chars")
        return answer, elapsed


llm_service = LLMService()
