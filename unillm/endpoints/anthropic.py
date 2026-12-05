from .utils import (
    register_litellm_model_info,
    register_model_alias_map,
)

provider = "anthropic"
models = {
    "claude-4.5-sonnet": "anthropic/claude-sonnet-4-5-20250929",
    "claude-4.5-haiku": "anthropic/claude-haiku-4-5-20251001",
    "claude-4.5-opus": "anthropic/claude-opus-4-5-20251101",
    "claude-4.6-opus": "anthropic/claude-opus-4-6",
    "claude-4.6-sonnet": "anthropic/claude-sonnet-4-6",
    "claude-4.8-opus": "anthropic/claude-opus-4-8",
    "claude-opus-5": "anthropic/claude-opus-5",
    "claude-fable-5": "anthropic/claude-fable-5",
    "claude-sonnet-5": "anthropic/claude-sonnet-5",
}

CONTEXT_1M_BETA = "context-1m-2025-08-07"
CONTEXT_1M_MODELS = {
    "anthropic/claude-sonnet-4-5-20250929",
    "anthropic/claude-opus-4-6",
    "anthropic/claude-sonnet-4-6",
    "anthropic/claude-opus-4-8",
    models["claude-4.5-sonnet"],
    models["claude-4.6-opus"],
    models["claude-4.6-sonnet"],
    models["claude-4.8-opus"],
}

ADAPTIVE_THINKING_MODELS = {
    "anthropic/claude-opus-4-8",
    models["claude-4.8-opus"],
    "anthropic/claude-opus-5",
    models["claude-opus-5"],
    "anthropic/claude-fable-5",
    models["claude-fable-5"],
    "anthropic/claude-sonnet-5",
    models["claude-sonnet-5"],
}

# Models (Opus 4.7 generation onwards) that return a 400 error when
# temperature/top_p/top_k are set to any non-default value. Requests to these
# models must omit sampling parameters entirely.
SAMPLING_PARAMS_REJECTED_MODELS = {
    "anthropic/claude-opus-4-8",
    models["claude-4.8-opus"],
    "anthropic/claude-opus-5",
    models["claude-opus-5"],
    "anthropic/claude-fable-5",
    models["claude-fable-5"],
    "anthropic/claude-sonnet-5",
    models["claude-sonnet-5"],
}

# Models whose safety classifiers can decline a request. A refusal arrives as
# a successful response with stop_reason "refusal" (surfaced by litellm as
# finish_reason "content_filter"), not an HTTP error. Anthropic's guidance is
# that a refused request can usually be served by another Claude model, so
# each classifier-gated model maps to the fallback used for a one-shot retry.
REFUSAL_FALLBACK_MODELS = {
    "anthropic/claude-opus-5": "anthropic/claude-opus-4-8",
    "anthropic/claude-fable-5": "anthropic/claude-opus-4-8",
}

register_model_alias_map(provider, models)
register_litellm_model_info(
    {
        "anthropic/claude-opus-4-6": {
            "litellm_provider": provider,
            "mode": "chat",
            "max_input_tokens": 1_000_000,
            "input_cost_per_token": 5.00 / 1_000_000,
            "output_cost_per_token": 25.00 / 1_000_000,
        },
        "anthropic/claude-sonnet-4-6": {
            "litellm_provider": provider,
            "mode": "chat",
            "max_input_tokens": 1_000_000,
            "input_cost_per_token": 3.00 / 1_000_000,
            "output_cost_per_token": 15.00 / 1_000_000,
        },
        "anthropic/claude-opus-4-8": {
            "litellm_provider": provider,
            "mode": "chat",
            "max_input_tokens": 1_000_000,
            "input_cost_per_token": 5.00 / 1_000_000,
            "output_cost_per_token": 25.00 / 1_000_000,
        },
        # Claude Opus 5: 1M context by default (no beta header), adaptive
        # thinking with effort control, same rates as Opus 4.8. The cache
        # rates are set here because the cost map bundled with LiteLLM has no
        # entry for the model.
        "anthropic/claude-opus-5": {
            "litellm_provider": provider,
            "mode": "chat",
            "max_input_tokens": 1_000_000,
            "max_output_tokens": 128_000,
            "input_cost_per_token": 5.00 / 1_000_000,
            "output_cost_per_token": 25.00 / 1_000_000,
            "cache_creation_input_token_cost": 6.25 / 1_000_000,
            "cache_creation_input_token_cost_above_1hr": 10.00 / 1_000_000,
            "cache_read_input_token_cost": 0.50 / 1_000_000,
        },
        # Claude Fable 5: 1M context by default (no beta header), adaptive
        # thinking is the only thinking mode.
        "anthropic/claude-fable-5": {
            "litellm_provider": provider,
            "mode": "chat",
            "max_input_tokens": 1_000_000,
            "max_output_tokens": 128_000,
            "input_cost_per_token": 10.00 / 1_000_000,
            "output_cost_per_token": 50.00 / 1_000_000,
        },
        # Claude Sonnet 5: 1M context by default, adaptive thinking on by
        # default. $2/$10 is its standard rate: the increase to $3/$15
        # announced for September 1, 2026 was cancelled.
        "anthropic/claude-sonnet-5": {
            "litellm_provider": provider,
            "mode": "chat",
            "max_input_tokens": 1_000_000,
            "max_output_tokens": 128_000,
            "input_cost_per_token": 2.00 / 1_000_000,
            "output_cost_per_token": 10.00 / 1_000_000,
        },
    },
)
