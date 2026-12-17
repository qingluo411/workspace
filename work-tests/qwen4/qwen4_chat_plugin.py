"""vLLM imports this opt-in plugin in both the API process and EngineCore."""

from vllm_cl.qwen4.native_chat import install

install()
