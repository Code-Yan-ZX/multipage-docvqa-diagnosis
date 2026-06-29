import os as _os
from openai import OpenAI
from openai.types.chat import ChatCompletion
from autogen import OpenAIWrapper, LLMConfig


class _ChatResponseWrapper:
    """Wrap OpenAI ChatCompletion to provide a .content shortcut (autogen compat)."""

    def __init__(self, completion: ChatCompletion):
        self._completion = completion
        self.choices = completion.choices

    @property
    def content(self):
        return self.choices[0].message.content or ""


class _OpenAICompatWrapper:
    """Drop-in replacement for autogen's OpenAIWrapper (used by feedback loop)."""

    _model: str

    def __init__(self, *, config_list, **kwargs):
        cfg = config_list[0]
        for key in ("ALL_PROXY", "all_proxy"):
            _os.environ.pop(key, None)
        client_kwargs = {
            "api_key": cfg["api_key"],
            "base_url": cfg["base_url"],
        }
        if "timeout" in cfg:
            client_kwargs["timeout"] = cfg["timeout"]
        self._client = OpenAI(**client_kwargs)
        self._model = cfg.get("model", "")

    def create(self, **kwargs):
        resp = self._client.chat.completions.create(**kwargs)
        return _ChatResponseWrapper(resp)


class _ClientWrapper:
    """Thin wrapper for initialize_client() — takes args object instead of config_list."""

    def __init__(self, client: OpenAI):
        self._client = client

    def create(self, **kwargs):
        resp = self._client.chat.completions.create(**kwargs)
        return _ChatResponseWrapper(resp)


def initialize_client(args, base_url=None, model_name=None):
    """Initialize the OpenAI client wrapper with the config list."""
    # httpx (used by openai SDK) does not support socks:// proxies.
    # Strip ALL_PROXY to avoid crashes when talking to local servers.
    for _key in ("ALL_PROXY", "all_proxy"):
        _os.environ.pop(_key, None)

    api_key = ""
    try:
        with open(args.api_key_file, 'r') as f:
            api_key = f.read().strip()
    except Exception as e:
        print(f"Error reading API key file: {e}")
        return None

    config_list = [
        {
            "model": model_name if model_name else args.model,
            "base_url": base_url if base_url else args.base_url,
            "api_key": api_key,
            "api_type": "openai",
            "price": [0.08/1000, 0.24/1000]
        }
    ]

    return OpenAIWrapper(config_list=config_list, cache_seed=args.cache_seed)
