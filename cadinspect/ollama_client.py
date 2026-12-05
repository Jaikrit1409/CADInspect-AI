"""Sequential, loopback-only Ollama API client using the standard library."""

import base64
from dataclasses import asdict, dataclass
import json
import math
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class OllamaError(RuntimeError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class InferenceSettings:
    temperature: float = 0
    num_ctx: int = 4096
    num_predict: int = 256
    seed: int = 42

    def __post_init__(self):
        if (not math.isfinite(self.temperature) or self.temperature < 0
                or self.num_ctx < 1 or self.num_predict < 1):
            raise ValueError("Invalid generation settings")


@dataclass(frozen=True)
class ModelInfo:
    name: str
    digest: str
    server_version: str
    capabilities: tuple[str, ...]
    quantization: str | None
    parameter_size: str | None


class OllamaClient:
    def __init__(self, endpoint="http://localhost:11434", timeout=120.0):
        parsed = urlsplit(endpoint)
        if (parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ("", "/") or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Use a plain HTTP loopback endpoint and a positive finite timeout")
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())
        self._inference_lock = Lock()

    def _request(self, path, payload=None):
        request = Request(self.endpoint + path,
                          data=json.dumps(payload).encode() if payload is not None else None,
                          headers={"Content-Type": "application/json", "Accept": "application/json"})
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                value = json.load(response)
        except HTTPError as error:
            detail = error.read(1024).decode("utf-8", errors="replace")
            raise OllamaError("http_error", f"{path}: HTTP {error.code}: {detail}") from error
        except (TimeoutError, URLError, OSError) as error:
            reason = getattr(error, "reason", error)
            code = "timeout" if isinstance(reason, TimeoutError) else "unavailable"
            raise OllamaError(code, f"{path}: {reason}") from error
        except (ValueError, UnicodeError) as error:
            raise OllamaError("invalid_api_response", f"{path}: response is not JSON") from error
        if not isinstance(value, dict) or value.get("error"):
            raise OllamaError("invalid_api_response", f"{path}: unexpected response {str(value)[:400]}")
        return value

    def verify_model(self, model: str) -> ModelInfo:
        version = self._request("/api/version").get("version")
        entries = self._request("/api/tags").get("models")
        if not isinstance(version, str) or not isinstance(entries, list):
            raise OllamaError("invalid_api_response", "Missing version or model list")
        installed = next((item for item in entries if isinstance(item, dict)
                          and model in (item.get("name"), item.get("model"))), None)
        if installed is None:
            raise OllamaError("model_unavailable", f"{model!r} is not installed locally")
        digest = installed.get("digest")
        if not isinstance(digest, str) or not digest:
            raise OllamaError("invalid_api_response", "Installed model digest is unavailable")
        show = self._request("/api/show", {"model": model})
        capabilities = show.get("capabilities")
        if not isinstance(capabilities, list) or "vision" not in capabilities:
            raise OllamaError("not_vision_model", f"{model!r} does not advertise vision")
        details = show.get("details") or {}
        return ModelInfo(model, digest, version, tuple(capabilities), details.get("quantization_level"),
                         details.get("parameter_size"))

    def running_models(self):
        return self._request("/api/ps").get("models", [])

    def generate(self, model, prompt, images, schema, settings):
        payload = {
            "model": model, "prompt": prompt, "stream": False, "format": schema,
            "images": [base64.b64encode(data).decode("ascii") for data in images],
            "options": asdict(settings), "keep_alive": "5m", "think": False,
        }
        with self._inference_lock:
            result = self._request("/api/generate", payload)
        if result.get("done") is not True or not isinstance(result.get("response"), str):
            raise OllamaError("invalid_api_response", "Expected a finished non-streaming generation")
        return result
