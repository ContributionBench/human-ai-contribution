"""Fixed text API destinations and strictly separated credentials."""

from . import anthropic, gemini
from .hosted import MODELS, OpenAI, _Metered, _send

_ADAPTERS = {"anthropic": anthropic, "gemini": gemini}
PROVIDERS = {
    "openai": MODELS,
    **{key: tuple(module.RATES) for key, module in _ADAPTERS.items()},
}
ALL_MODELS = tuple(model for models in PROVIDERS.values() for model in models)


class Messages(_Metered):
    """Paid text requests to Anthropic or Google, with no credential fallback."""

    max_input = 32_000
    framing = 256

    def __init__(self, provider, model, *, budget, max_tokens=None, effort=None):
        if provider not in _ADAPTERS or model not in PROVIDERS[provider]:
            raise ValueError("Select a supported provider and matching model.")
        if effort is not None:
            raise ValueError("--effort is available for OpenAI models only.")
        super().__init__(model, budget, None)
        self.provider = provider
        self.adapter = _ADAPTERS[provider]
        self.key_name = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}[
            provider
        ]
        self._in_rate, self._out_rate = self.adapter.RATES[model]
        self.effort = None
        self.max_tokens = 1024 if max_tokens is None else max_tokens
        if type(self.max_tokens) is not int or not 16 <= self.max_tokens <= 65_536:
            raise ValueError("Use a token cap between 16 and 65536 for this provider.")

    def _request(self, prompt, key):
        request = self.adapter.build(self.model, prompt, self.max_tokens, key)
        return _send(request, self.provider)

    def _settle(self, response, reservation):
        answer, incoming, outgoing = self.adapter.parse(self.model, response)
        usage = self._charge(incoming, outgoing, 0, reservation)
        return {**usage, "answer": answer}


def client_for(provider, model, **options):
    if model not in PROVIDERS.get(provider, ()):
        raise ValueError(
            "Provider/model mismatch. Explicitly select --provider openai, anthropic or gemini with its model."
        )
    if provider == "openai":
        return OpenAI(model, **options)
    return Messages(provider, model, **options)


def validate_settings(model, settings):
    # Reuse the provider's own validation without accessing any credentials.
    # In v1 we cannot reconstruct how answers were generated.
    if settings is None:
        return
    if (
        not isinstance(settings, dict)
        or settings.keys() != {"provider", "effort", "max_tokens"}
        or not isinstance(settings["provider"], str)
        or type(settings["max_tokens"]) is not int
        or (
            settings["provider"] == "openai" and not isinstance(settings["effort"], str)
        )
    ):
        raise ValueError("Invalid saved API settings.")
    client_for(
        settings["provider"],
        model,
        budget=1,
        effort=settings["effort"],
        max_tokens=settings["max_tokens"],
    )
