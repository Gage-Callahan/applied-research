"""Model backends behind one interface: deterministic mocks and real APIs.

The mocks exist so the harness runs for anyone, with no key and no network. They are what CI
runs. They read the answer key, so their scores describe the harness and nothing else.

A provider separates two kinds of failure. Something the model or service did on one item
(a timeout, a refusal) is data and is returned. Something wrong with the setup (a bad key, an
unknown model) raises `ConfigurationError`, because scoring it would report a model at 0%
that was never reached.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any, Literal


class ConfigurationError(RuntimeError):
    """The run is set up wrongly. Stop; do not score."""


@dataclass(frozen=True)
class Completion:
    """One call, with everything needed to audit it later."""

    text: str
    latency_ms: float  # wall clock, including retries and the waits between them
    prompt_tokens: int
    completion_tokens: int  # as billed: includes hidden reasoning where a model does any
    error: str | None = None
    model_version: str | None = None  # the model the API says answered
    retries: int = 0
    stop_reason: str | None = None
    refused: bool = False
    truncated: bool = False
    request_id: str | None = None
    request_ms: float | None = None  # the successful request alone, where it can be separated


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens. `source` says where the figures came from and when."""

    input_per_mtok: float
    output_per_mtok: float
    source: str = ""

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_per_mtok + completion_tokens * self.output_per_mtok
        ) / 1_000_000


class Provider(ABC):
    name: str
    pricing: Pricing
    # Only a mock may see the ground truth. The harness leaves it out of the prompt otherwise.
    reads_answer_key: bool = False

    @abstractmethod
    def complete(self, prompt: str, *, max_tokens: int = 4096) -> Completion: ...

    def settings(self) -> dict[str, Any]:
        """Request settings worth recording with a run."""
        return {}


class MockProvider(Provider):
    """Deterministic stand-in with configurable failure modes.

    The failure rates are chosen, not measured from any real model. Keeping them tunable
    means the scoring and taxonomy code can be tested against known ground truth
    — which is the same argument as the synthetic series in project 01.
    """

    reads_answer_key = True

    def __init__(
        self,
        name: str = "mock-baseline",
        *,
        seed: int = 0,
        accuracy: float = 0.72,
        json_failure_rate: float = 0.06,
        omission_rate: float = 0.08,
        hallucination_rate: float = 0.05,
        base_latency_ms: float = 240.0,
    ) -> None:
        self.name = name
        self.pricing = Pricing(0.0, 0.0)
        self.seed = seed
        self.accuracy = accuracy
        self.json_failure_rate = json_failure_rate
        self.omission_rate = omission_rate
        self.hallucination_rate = hallucination_rate
        self.base_latency_ms = base_latency_ms

    def complete(self, prompt: str, *, max_tokens: int = 4096) -> Completion:
        rng = random.Random(f"{self.seed}:{self.name}:{prompt}")
        truth = self._recover_truth(prompt)
        latency = self.base_latency_ms * (0.6 + rng.random() * 1.6)

        if rng.random() < self.json_failure_rate:
            return Completion(
                "Sure! Here's the extraction:\n" + json.dumps(truth)[:-4],
                latency, 420, 90,
            )

        out: dict[str, object] = {}
        for field, value in truth.items():
            r = rng.random()
            if r < self.omission_rate:
                continue
            if r < self.omission_rate + self.hallucination_rate:
                out[field] = "unknown" if rng.random() < 0.5 else f"{value}X"
                continue
            out[field] = value if rng.random() < self.accuracy else self._corrupt(value, rng)
        return Completion(json.dumps(out), latency, 420, 90)

    @staticmethod
    def _corrupt(value: object, rng: random.Random) -> object:
        s = str(value)
        if not s:
            return s
        if rng.random() < 0.5:
            return s.upper() if s.islower() else s.lower()
        return s[: max(1, len(s) - 2)]

    @staticmethod
    def _recover_truth(prompt: str) -> dict[str, str]:
        """The mock reads the answer key embedded in the prompt by the harness.

        This is deliberate and it is flagged loudly: the mock is a *plumbing* test, not a
        capability test. Its numbers are meaningless as model comparisons and the report
        marks them as such.
        """
        m = re.search(r"<!--truth:(.*?)-->", prompt, flags=re.S)
        return json.loads(m.group(1)) if m else {}


class AnthropicProvider(Provider):
    """Claude models through the official SDK.

    No server-side fallback model is configured: if the requested model refuses, the refusal is
    recorded. Letting another model answer would credit its work to the wrong row.
    """

    def __init__(
        self,
        model: str,
        *,
        pricing: Pricing,
        effort: Literal["low", "medium", "high"] = "low",
        transport: Any = None,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ConfigurationError("install the `real` extra to call Anthropic") from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ConfigurationError("ANTHROPIC_API_KEY is not set")
        self._sdk = anthropic
        self._attempts = 0
        # The SDK retries by itself. Counting requests on the wire is the only way to know how
        # often it did when the call finally fails. `transport` lets tests replace the network.
        self._client = anthropic.Anthropic(
            max_retries=4,
            timeout=120.0,
            http_client=anthropic.DefaultHttpxClient(
                event_hooks={"request": [self._count]}, transport=transport
            ),
        )
        self.name = self.model = model
        self.pricing = pricing
        self.effort = effort

    def _count(self, _request: object) -> None:
        self._attempts += 1

    def settings(self) -> dict[str, Any]:
        return {"effort": self.effort, "max_retries": 4}

    def complete(self, prompt: str, *, max_tokens: int = 4096) -> Completion:
        sdk = self._sdk
        self._attempts = 0
        start = time.perf_counter()

        def elapsed() -> float:
            return (time.perf_counter() - start) * 1000

        try:
            raw = self._client.messages.with_raw_response.create(
                model=self.model,
                max_tokens=max_tokens,
                output_config={"effort": self.effort},
                messages=[{"role": "user", "content": prompt}],
            )
        except (
            sdk.BadRequestError,
            sdk.AuthenticationError,
            sdk.PermissionDeniedError,
            sdk.NotFoundError,
        ) as exc:
            raise ConfigurationError(f"{self.model}: {exc}") from exc
        except sdk.APIStatusError as exc:
            return self._failed(elapsed(), f"HTTP {exc.status_code}")
        except sdk.APIConnectionError as exc:
            return self._failed(elapsed(), type(exc).__name__)

        latency = elapsed()
        message = raw.parse()
        refused = message.stop_reason == "refusal"
        return Completion(
            text="".join(b.text for b in message.content if b.type == "text"),
            latency_ms=latency,
            prompt_tokens=message.usage.input_tokens,
            completion_tokens=message.usage.output_tokens,
            error="refusal" if refused else None,
            model_version=message.model,
            retries=self._attempts - 1,
            stop_reason=message.stop_reason,
            refused=refused,
            truncated=message.stop_reason == "max_tokens",
            request_id=raw.headers.get("request-id"),
        )

    def _failed(self, latency_ms: float, error: str) -> Completion:
        return Completion("", latency_ms, 0, 0, error, retries=max(self._attempts - 1, 0))


# Worth retrying: the same request may succeed a moment later.
_TRANSIENT = {408, 409, 429, 500, 502, 503, 504, 529}


@dataclass
class OpenAICompatibleProvider(Provider):
    """Any `/chat/completions` endpoint: OpenAI, Groq, Gemini's compatible API, or Ollama.

    `body` is merged into each request, because endpoints disagree on which settings they
    accept (`max_tokens` or `max_completion_tokens`, whether `temperature` is allowed).
    """

    model: str
    pricing: Pricing
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    max_tokens_field: str = "max_tokens"
    body: dict[str, Any] = dc_field(default_factory=dict)
    max_retries: int = 8
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        self.name = self.model
        self._key = os.environ.get(self.api_key_env, "")
        if not self._key:
            raise ConfigurationError(f"{self.api_key_env} is not set")

    def settings(self) -> dict[str, Any]:
        return {"base_url": self.base_url, "max_retries": self.max_retries, **self.body}

    def _post(self, payload: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._key}",
                "User-Agent": "agent-eval",
            },
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read()), response.headers.get("x-request-id")

    def complete(self, prompt: str, *, max_tokens: int = 4096) -> Completion:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            self.max_tokens_field: max_tokens,
            **self.body,
        }
        start = time.perf_counter()
        retries = 0
        while True:
            wait = float(2**retries)
            sent = time.perf_counter()
            try:
                data, request_id = self._post(payload)
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:400]
                # OpenAI reports an empty account as 429, the same status as a rate limit.
                # Retrying cannot help, and scoring it would publish an unpaid bill as 0%.
                if exc.code not in _TRANSIENT or "insufficient_quota" in detail:
                    raise ConfigurationError(f"{self.model}: HTTP {exc.code} {detail}") from exc
                error = f"HTTP {exc.code}"
                after = exc.headers.get("retry-after", "")
                wait = min(float(after), 60.0) if after.replace(".", "", 1).isdigit() else wait
            except (urllib.error.URLError, TimeoutError) as exc:
                error = type(exc).__name__
            if retries == self.max_retries:
                elapsed = (time.perf_counter() - start) * 1000
                return Completion("", elapsed, 0, 0, error, retries=retries)
            self.sleep(wait)
            retries += 1

        done = time.perf_counter()
        choice, usage = data["choices"][0], data["usage"]
        reason = choice.get("finish_reason")
        refused = bool(choice["message"].get("refusal")) or reason == "content_filter"
        return Completion(
            text=choice["message"].get("content") or "",
            latency_ms=(done - start) * 1000,
            request_ms=(done - sent) * 1000,
            prompt_tokens=int(usage["prompt_tokens"]),
            completion_tokens=int(usage["completion_tokens"]),
            error="refusal" if refused else None,
            model_version=data.get("model"),
            retries=retries,
            stop_reason=reason,
            refused=refused,
            truncated=reason == "length",
            request_id=request_id or data.get("id"),
        )


def mock_providers() -> list[Provider]:
    """Three mocks with different characteristics, enough to exercise the report."""
    return [
        MockProvider("mock-small", seed=1, accuracy=0.61, json_failure_rate=0.11,
                     base_latency_ms=120),
        MockProvider("mock-baseline", seed=2, accuracy=0.72, json_failure_rate=0.06,
                     base_latency_ms=240),
        MockProvider("mock-large", seed=3, accuracy=0.86, json_failure_rate=0.02,
                     base_latency_ms=900),
    ]
