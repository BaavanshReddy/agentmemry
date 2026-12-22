"""
llm.py: talk to a language model running on this computer through Ollama.

Diary text is only sent to an Ollama server on this machine, and only to models
that run there. Ollama also offers cloud models, which look local but forward
the prompt to a remote server; those are refused.
"""

import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2"


class ModelUnavailable(Exception):
    """Ollama is not running, or the model cannot be used."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class LocalModel:
    def __init__(self, model: str = DEFAULT_MODEL, url: str = DEFAULT_URL, timeout: float = 120):
        if urlparse(url).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError(f"the diary only talks to a model on this computer, not {url}")
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout
        # No proxies and no redirects: either could carry the text elsewhere.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
        self._checked = False

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise ModelUnavailable(
                    f"Ollama does not have {self.model}. Get it with: ollama pull {self.model}"
                ) from error
            raise ModelUnavailable(f"Ollama returned an error: {error}") from error
        except OSError as error:
            raise ModelUnavailable(f"could not reach Ollama at {self.url}") from error

    def _check_runs_locally(self):
        """Ask Ollama about the model before sending it any diary text."""
        if self._checked:
            return
        info = self._post("/api/show", {"model": self.model})
        if self.model.endswith("cloud") or info.get("remote_host") or info.get("remote_model"):
            raise ModelUnavailable(f"{self.model} runs in the cloud; pick a model that runs locally")
        self._checked = True

    def reply(self, system: str, prompt: str) -> str:
        self._check_runs_locally()
        answer = self._post(
            "/api/chat",
            {
                "model": self.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        return answer["message"]["content"].strip()
