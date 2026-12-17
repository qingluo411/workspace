"""Run the loopback API. Stop the idle output reader before closing IPC."""

from functools import wraps


def before_shutdown(original, cancel):
    @wraps(original)
    def shutdown(client, timeout=None):
        # Once all requests have drained the output reader can stop.
        # The stock drain path tears IPC down before cancelling
        # the reader, which can report EngineDeadError after a clean worker exit.
        # Never cancel an output reader needed to drain an active request.
        handler = getattr(client, "output_handler", None)
        if (
            timeout is not None
            and timeout > 0
            and handler is not None
            and not handler.done()
            and client.get_num_unfinished_requests() == 0
        ):
            cancel(handler)
            print("Qwen4 idle output reader cancelled before shutdown", flush=True)
        return original(client, timeout=timeout)

    return shutdown


if __name__ == "__main__":
    import os

    if os.getenv("Q_NATIVE_CHAT") == "1":
        from vllm_cl.qwen4.native_chat import install

        install()

    from vllm.entrypoints.cli.main import main
    from vllm.utils.async_utils import cancel_task_threadsafe
    from vllm.v1.engine.async_llm import AsyncLLM

    AsyncLLM.shutdown = before_shutdown(AsyncLLM.shutdown, cancel_task_threadsafe)
    main()
