"""Cost computation using LiteLLM's pricing data."""

import logging
import re
from typing import Optional, Union

import litellm

_LOGGER = logging.getLogger(__name__)


def _normalize_model_name(model: str) -> str:
    """
    Normalize model name for LiteLLM lookup.

    Strips the @provider suffix used by unify/unillm
    (e.g. 'claude-opus-5@anthropic' -> 'claude-opus-5').

    Args:
        model: The model identifier, possibly with @provider suffix.

    Returns:
        The model name without provider suffix.
    """
    if "@" in model:
        return model.rsplit("@", 1)[0]
    return model


def _is_openrouter_model(model: str) -> bool:
    """Return whether *model* is an OpenRouter transport or ``*@openrouter`` endpoint."""

    if model.endswith("@openrouter"):
        return True
    return model.startswith("openrouter/")


def extract_openrouter_usage_cost(usage: Union[dict, object, None]) -> Optional[float]:
    """Return what an OpenRouter generation cost (USD), from OpenRouter's own reporting, when it says.

    ``usage.cost`` is what OpenRouter charged its own account. On a
    bring-your-own-key request (``usage.is_byok``) that is only OpenRouter's fee,
    often nothing, while the provider bills the caller's own key for the
    inference, which OpenRouter reports as
    ``usage.cost_details.upstream_inference_cost``, so the generation cost the
    two together. A bring-your-own-key request that reports no upstream figure
    returns ``None``, so that the price map costs it rather than the fee alone
    passing for the whole.
    """

    if usage is None:
        return None
    cost = _usd(_get_nested_attr(usage, "cost", default=None))
    if cost is None or not _get_nested_attr(usage, "is_byok", default=False):
        return cost
    upstream = _usd(
        _get_nested_attr(
            usage,
            "cost_details",
            "upstream_inference_cost",
            default=None,
        ),
    )
    return None if upstream is None else cost + upstream


def _usd(value: object) -> Optional[float]:
    """A reported amount as a float, or ``None`` when it is missing, unreadable or negative."""

    if value is None:
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    return amount if amount >= 0 else None


def _get_model_info(model: str) -> dict:
    """
    Get model pricing info from LiteLLM.

    Args:
        model: The model identifier (may include @provider suffix which will be stripped).

    Returns:
        The model info dict from LiteLLM.

    Raises:
        ValueError: If the model is not found in LiteLLM's pricing data.
    """
    from .endpoints.utils import (
        ensure_endpoints_imported,
        get_model_alias,
        get_transport_model_alias,
        openrouter_model,
    )

    ensure_endpoints_imported()
    candidates: list[str] = []
    if "@" in model:
        try:
            candidates.append(get_model_alias(model))
            candidates.append(get_transport_model_alias(model))
        except ValueError:
            candidates.append(_normalize_model_name(model))
            if model.endswith("@openrouter"):
                candidates.append(openrouter_model(_normalize_model_name(model)))
    else:
        candidates.append(model)
        if model.startswith("openrouter/"):
            pass
        elif "/" in model:
            candidates.append(openrouter_model(model))

    last_error: Exception | None = None
    for candidate in dict.fromkeys(candidates):
        try:
            return litellm.get_model_info(candidate)
        except Exception as e:
            last_error = e

    # Fall back to OpenRouter catalog snapshot pricing when LiteLLM is missing
    # the model (common for the long tail of *@openrouter endpoints).
    if _is_openrouter_model(model):
        from .openrouter_catalog import catalog_pricing_as_litellm_info

        model_id = _normalize_model_name(model)
        if model_id.startswith("openrouter/"):
            model_id = model_id[len("openrouter/") :]
        catalog_info = catalog_pricing_as_litellm_info(model_id)
        if catalog_info is not None:
            return catalog_info

    raise ValueError(f"Could not find pricing info for model '{model}': {last_error}")


_TIER_RE = re.compile(r"^(.+)_above_(\d+)k?_tokens$")


def _get_tiered_rate(
    model_info: dict,
    base_key: str,
    prompt_tokens: int,
) -> tuple[float, int | None]:
    """Return the effective per-token rate, accounting for tier thresholds.

    LiteLLM encodes tiered pricing as ``{base_key}_above_{N}k_tokens``
    (e.g. ``input_cost_per_token_above_200k_tokens``).  If the prompt
    exceeds a tier threshold *and* a higher rate is defined for that tier,
    the higher rate applies.  When multiple tiers exist, the highest
    applicable threshold wins.
    """
    base_rate = model_info.get(base_key, 0)
    best_threshold = None
    best_rate = None
    for key, value in model_info.items():
        if value is None:
            continue
        m = _TIER_RE.match(key)
        if m and m.group(1) == base_key:
            threshold = int(m.group(2)) * 1_000
            if prompt_tokens > threshold:
                if best_threshold is None or threshold > best_threshold:
                    best_threshold = threshold
                    best_rate = value
    if best_rate is not None:
        return best_rate, best_threshold
    return base_rate, None


def _get_cache_read_rate(
    model_info: dict,
    prompt_tokens: int,
) -> tuple[float, int | None]:
    """Return the cache-read prompt token rate when the provider exposes one."""

    for base_key in (
        "cache_read_input_token_cost",
        "input_cost_per_token_cache_hit",
    ):
        if model_info.get(base_key) is not None:
            return _get_tiered_rate(model_info, base_key, prompt_tokens)
    return 0, None


def _get_cache_write_rates(
    model_info: dict,
    prompt_tokens: int,
) -> tuple[float, float] | None:
    """Return the cache-write rates for the five-minute and one-hour TTLs.

    LiteLLM keeps the five-minute rate as ``cache_creation_input_token_cost``
    and, for a model that prices the one-hour TTL apart (Claude: 2x input
    against 1.25x), the one-hour rate as
    ``cache_creation_input_token_cost_above_1hr``. A model with no one-hour
    rate charges its one write rate for either TTL.

    None when no write price is set. A zero rate counts as unpriced: the
    OpenRouter catalog writes 0 for a model with no separate write price
    (DeepSeek, for one), whose writes are billed as ordinary input.
    """

    if not model_info.get("cache_creation_input_token_cost"):
        return None
    five_minute, _ = _get_tiered_rate(
        model_info,
        "cache_creation_input_token_cost",
        prompt_tokens,
    )
    if not model_info.get("cache_creation_input_token_cost_above_1hr"):
        return five_minute, five_minute
    one_hour, _ = _get_tiered_rate(
        model_info,
        "cache_creation_input_token_cost_above_1hr",
        prompt_tokens,
    )
    return five_minute, one_hour


def _cache_token_counts(usage: Union[dict, object]) -> tuple[int, int, int]:
    """Return the prompt tokens a provider reports as read from cache, written
    to it, and written to it with the five-minute TTL.

    The counts are already inside ``prompt_tokens``, and the five-minute
    writes inside the writes. Reads arrive as
    ``prompt_tokens_details.cached_tokens`` (OpenAI, OpenRouter, and Anthropic
    as LiteLLM maps it) or Anthropic's ``cache_read_input_tokens``. Writes
    arrive as ``prompt_tokens_details.cache_write_tokens`` (OpenRouter),
    ``prompt_tokens_details.cache_creation_tokens`` or
    ``cache_creation_input_tokens`` (Anthropic, as LiteLLM maps it).

    Anthropic splits its writes by TTL, which LiteLLM maps to
    ``prompt_tokens_details.cache_creation_token_details``. Writes reported
    without that split are one-hour writes, the TTL of every breakpoint
    unillm places, so only the five-minute count is returned.
    """
    read = _get_nested_attr(
        usage,
        "prompt_tokens_details",
        "cached_tokens",
    ) or _get_nested_attr(usage, "cache_read_input_tokens")
    write = (
        _get_nested_attr(usage, "prompt_tokens_details", "cache_write_tokens")
        or _get_nested_attr(usage, "prompt_tokens_details", "cache_creation_tokens")
        or _get_nested_attr(usage, "cache_creation_input_tokens")
    )
    write_5m = _get_nested_attr(
        usage,
        "prompt_tokens_details",
        "cache_creation_token_details",
        "ephemeral_5m_input_tokens",
    )
    return read, write, write_5m


def _compute_text_token_cost(
    model_info: dict,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_5m_tokens: int = 0,
) -> float:
    """Compute text token cost with tiered long-context pricing.

    Some providers charge higher rates when the prompt exceeds a threshold
    (e.g. Anthropic at 200k tokens).  This function discovers tier
    boundaries from the model_info keys automatically.

    Cache reads and writes are both part of ``prompt_tokens``. Reads are
    billed at the cache-read rate. Writes are billed at the model's
    cache-write rates (``_get_cache_write_rates``), ``cache_write_5m_tokens``
    of them at the five-minute rate and the rest at the one-hour rate, and
    stay in the ordinary input when the model has none.
    """
    cached_tokens = max(0, min(cached_tokens, prompt_tokens))
    cache_write_rates = _get_cache_write_rates(model_info, prompt_tokens)
    if cache_write_rates is None:
        cache_write_tokens, cache_write_rates = 0, (0, 0)
    cache_write_tokens = max(0, min(cache_write_tokens, prompt_tokens - cached_tokens))
    cache_write_5m_tokens = max(0, min(cache_write_5m_tokens, cache_write_tokens))
    billable_input_tokens = prompt_tokens - cached_tokens - cache_write_tokens

    input_rate = model_info.get("input_cost_per_token", 0)
    input_rate_tier, input_threshold = _get_tiered_rate(
        model_info,
        "input_cost_per_token",
        prompt_tokens,
    )
    cache_read_rate, _ = _get_cache_read_rate(model_info, prompt_tokens)
    output_rate_tier, _ = _get_tiered_rate(
        model_info,
        "output_cost_per_token",
        prompt_tokens,
    )

    if input_threshold is not None and billable_input_tokens:
        threshold_tokens = min(input_threshold, billable_input_tokens)
        input_cost = (
            threshold_tokens * input_rate
            + max(0, billable_input_tokens - input_threshold) * input_rate_tier
        )
    else:
        input_cost = billable_input_tokens * input_rate

    cache_read_cost = cached_tokens * cache_read_rate
    five_minute_rate, one_hour_rate = cache_write_rates
    cache_write_cost = (
        cache_write_5m_tokens * five_minute_rate
        + (cache_write_tokens - cache_write_5m_tokens) * one_hour_rate
    )

    output_cost = completion_tokens * output_rate_tier

    return input_cost + cache_read_cost + cache_write_cost + output_cost


def compute_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_5m_tokens: int = 0,
) -> float:
    """
    Compute the cost of an LLM request using LiteLLM's pricing data.

    Args:
        model: The model identifier (e.g., 'gpt-4o', 'claude-3-5-sonnet-20241022').
        prompt_tokens: Number of input/prompt tokens, cache reads and writes
            included.
        completion_tokens: Number of output/completion tokens.
        cached_tokens: Prompt tokens read from the provider's cache.
        cache_write_tokens: Prompt tokens written to the provider's cache,
            priced at the one-hour write rate where the model has one.
        cache_write_5m_tokens: Those of ``cache_write_tokens`` written with
            the five-minute TTL, priced at the five-minute write rate.

    Returns:
        The cost in USD.

    Raises:
        ValueError: If the model is not found in LiteLLM's pricing data.
    """
    model_info = _get_model_info(model)
    return _compute_text_token_cost(
        model_info,
        prompt_tokens,
        completion_tokens,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        cache_write_5m_tokens=cache_write_5m_tokens,
    )


def compute_cost_from_response(
    model: str,
    response: Union[dict, object],
) -> Optional[float]:
    """
    Compute cost from a ChatCompletion response object.

    Prices the response's ``usage`` with ``compute_full_cost_from_usage``, so
    an OpenRouter transport's charged ``usage.cost`` wins where present.

    Args:
        model: The model identifier.
        response: The ChatCompletion response (either a dict or object with usage attr).

    Returns:
        The cost in USD, or None if usage information is unavailable.
    """
    if isinstance(response, dict):
        usage = response.get("usage")
    else:
        usage = getattr(response, "usage", None)
    if not usage:
        return None

    prompt_tokens = _get_nested_attr(usage, "prompt_tokens")
    completion_tokens = _get_nested_attr(usage, "completion_tokens")
    charged = (
        _is_openrouter_model(model) and extract_openrouter_usage_cost(usage) is not None
    )
    if prompt_tokens == 0 and completion_tokens == 0 and not charged:
        return None

    try:
        return compute_full_cost_from_usage(model, usage)
    except ValueError:
        # The generation consumed tokens and the provider charged for it, so an
        # absent price is a gap in accounting rather than a free call. Callers
        # treat ``None`` as "nothing to record", which would silently write off
        # real spend, so make the omission loud enough to be noticed and fixed.
        _LOGGER.error(
            "No pricing available for %r; %d prompt and %d completion tokens "
            "were charged by the provider but cannot be costed.",
            model,
            prompt_tokens,
            completion_tokens,
        )
        return None


def _extract_usage_from_response(response: Union[dict, object]) -> Optional[dict]:
    """
    Extract usage dict from a response object.

    Handles both object responses (with .usage attribute) and dict responses.

    Args:
        response: The API response.

    Returns:
        The usage dict, or None if not available.
    """
    if hasattr(response, "usage"):
        usage = response.usage
        if usage is None:
            return None
        # Convert object to dict if needed
        if hasattr(usage, "model_dump"):
            return usage.model_dump()
        elif hasattr(usage, "__dict__"):
            return dict(usage.__dict__)
        elif isinstance(usage, dict):
            return usage
        return None
    elif isinstance(response, dict):
        return response.get("usage")
    return None


def _get_nested_attr(obj: Union[dict, object], *keys, default=0):
    """
    Get a nested attribute from a dict or object.

    Args:
        obj: The object or dict to traverse.
        *keys: The keys/attributes to traverse.
        default: Default value if not found.

    Returns:
        The value at the nested path, or default.
    """
    current = obj
    for key in keys:
        if current is None:
            return default
        if isinstance(current, dict):
            current = current.get(key)
        elif hasattr(current, key):
            current = getattr(current, key, None)
        else:
            return default
    return current if current is not None else default


def compute_full_cost_from_usage(model: str, usage: Union[dict, object]) -> float:
    """
    Compute the full cost from a usage object, including audio tokens.

    Supports both standard chat completion usage (prompt_tokens, completion_tokens)
    and Realtime API usage (input_token_details.audio_tokens, etc.).

    For OpenRouter, what it reports the generation cost (``usage.cost``, with the
    upstream inference on a bring-your-own-key request, as
    :func:`extract_openrouter_usage_cost` reads it) is preferred over anything
    derived from the price map. This is the figure users are billed,
    so reconstructing it leaves them paying an estimate: the map is missing cache
    rates for some models, carries no cache-creation rate at all, and goes stale
    whenever a provider reprices. Reading the charge instead makes every discount
    and premium reach the account by construction rather than by our arithmetic
    keeping up. The computation below remains the fallback, and the only path for
    providers that do not report a cost.

    Args:
        model: The model identifier.
        usage: The usage object/dict from an API response.

    Returns:
        The cost in USD.

    Raises:
        ValueError: If the model is not found in LiteLLM's pricing data.
    """
    if _is_openrouter_model(model):
        reported = extract_openrouter_usage_cost(usage)
        if reported is not None:
            return reported

    model_info = _get_model_info(model)

    # Get pricing info
    input_cost_per_token = model_info.get("input_cost_per_token", 0)
    output_cost_per_token = model_info.get("output_cost_per_token", 0)
    input_cost_per_audio_token = model_info.get("input_cost_per_audio_token", 0)
    output_cost_per_audio_token = model_info.get("output_cost_per_audio_token", 0)

    # Try to get detailed token breakdown (Realtime API format)
    input_text_tokens = _get_nested_attr(usage, "input_token_details", "text_tokens")
    input_audio_tokens = _get_nested_attr(usage, "input_token_details", "audio_tokens")
    output_text_tokens = _get_nested_attr(usage, "output_token_details", "text_tokens")
    output_audio_tokens = _get_nested_attr(
        usage,
        "output_token_details",
        "audio_tokens",
    )

    has_detailed_breakdown = (
        input_text_tokens > 0
        or input_audio_tokens > 0
        or output_text_tokens > 0
        or output_audio_tokens > 0
    )

    if has_detailed_breakdown:
        # Use detailed breakdown for accurate audio billing
        text_cost = (input_text_tokens * input_cost_per_token) + (
            output_text_tokens * output_cost_per_token
        )
        audio_cost = (input_audio_tokens * input_cost_per_audio_token) + (
            output_audio_tokens * output_cost_per_audio_token
        )
        return text_cost + audio_cost

    # Fall back to standard chat completion format (prompt_tokens/completion_tokens)
    prompt_tokens = _get_nested_attr(usage, "prompt_tokens")
    completion_tokens = _get_nested_attr(usage, "completion_tokens")

    # Also try input_tokens/output_tokens (alternative format)
    if prompt_tokens == 0 and completion_tokens == 0:
        prompt_tokens = _get_nested_attr(usage, "input_tokens")
        completion_tokens = _get_nested_attr(usage, "output_tokens")

    cached_tokens, cache_write_tokens, cache_write_5m_tokens = _cache_token_counts(
        usage,
    )

    return _compute_text_token_cost(
        model_info,
        prompt_tokens,
        completion_tokens,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        cache_write_5m_tokens=cache_write_5m_tokens,
    )
