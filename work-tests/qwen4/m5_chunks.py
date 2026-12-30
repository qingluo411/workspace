"""No-prefix synchronous scheduling experiment. No reference or prompt data."""


def aligned_count(start, available, prompt, cap):
    """Non-final prefill ends at an absolute 64-token boundary.

    A short residual budget may defer a request, but a fresh step must always
    fit an entire chunk. Generated history is replayed one token at a time.
    """
    if min(start, available, prompt) < 0 or cap < 64 or cap % 64:
        raise ValueError("invalid GDN prefill bounds")
    if start >= prompt:
        return min(available, 1)
    end = min(start + min(available, cap), prompt)
    if end < prompt:
        end -= end % 64
    return max(0, end - start)


def settings(alignment, budget, slots):
    if alignment not in ("mixed", "fixed") or slots < 1:
        raise ValueError("expected mixed or fixed alignment and positive slots")
    # Leave one decode slot per other sequence. Never shrink the last chunk
    # based on how many neighbours happened to finish in this step.
    cap = (budget - slots + 1) // 64 * 64
    if cap < 64:
        raise ValueError("insufficient budget for GDN chunk and active decodes")
    return {
        "scheduler_cls": "replay_scheduler."
        + (
            "AlignedMixedScheduler" if alignment == "mixed" else "AlignedFixedScheduler"
        ),
        "long_prefill_token_threshold": cap,
    }
