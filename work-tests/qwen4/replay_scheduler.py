"""Experimental no-prefix scheduler for reproducing prompt/decode boundaries."""

from vllm_cl.qwen4.scheduler import Qwen4Scheduler


class ReplayScheduler(Qwen4Scheduler):
    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        if self.num_prefill_lookahead > 1 or self.num_spec_tokens:
            raise ValueError("Qwen4 replay schedule requires speculation disabled")
        allowed = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        # Prompt tokens were chunked; already returned output tokens must be
        # replayed one at a time, including the first after the prompt boundary.
        remaining = request.num_prompt_tokens - num_computed_tokens
        return min(allowed, max(1, remaining))


class BoundedReplayScheduler(ReplayScheduler):
    """Keep the same chunk cap even when the request is the only one left."""

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        cap = self.scheduler_config.long_prefill_token_threshold
        if cap < 1:
            raise ValueError("Strict Qwen4 replay needs a positive prefill cap")
        return super()._reserve_prefill_lookahead(
            request, num_computed_tokens, min(cap, num_new_tokens)
        )


class AlignedFixedScheduler(BoundedReplayScheduler):
    """One newly admitted prompt, fixed cap, simultaneous decodes."""

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        from m5_chunks import aligned_count

        n = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens
        )
        return aligned_count(
            num_computed_tokens,
            n,
            request.num_prompt_tokens,
            self.scheduler_config.long_prefill_token_threshold,
        )


class AlignedMixedScheduler(AlignedFixedScheduler):
    """Keep V1 continuous admission to isolate the alignment effect."""

    def schedule(self, throttle_prefills=False):
        from vllm.v1.core.sched.scheduler import Scheduler

        return Scheduler.schedule(self, throttle_prefills=throttle_prefills)
