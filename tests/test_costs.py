"""Tests for the cost computation module."""

import pytest
from unittest.mock import patch

import litellm

from unillm.costs import (
    _normalize_model_name,
    compute_cost,
    compute_cost_from_response,
    compute_full_cost_from_usage,
)
from unillm.endpoints import (
    anthropic,
    deepseek,
    minimax,
    moonshotai,
    openrouter,
    zai,
)


class TestNormalizeModelName:
    """Tests for the _normalize_model_name function."""

    def test_strips_provider_suffix(self):
        """Test that @provider suffix is stripped."""
        assert _normalize_model_name("openai/gpt-5.5@openrouter") == "openai/gpt-5.5"
        assert _normalize_model_name("openai/gpt-4o@openrouter") == "openai/gpt-4o"
        assert (
            _normalize_model_name("claude-3-5-sonnet@anthropic") == "claude-3-5-sonnet"
        )

    def test_preserves_model_without_suffix(self):
        """Test that models without @provider are unchanged."""
        assert _normalize_model_name("gpt-5.2") == "gpt-5.2"
        assert _normalize_model_name("gpt-4o") == "gpt-4o"
        assert (
            _normalize_model_name("claude-3-5-sonnet-20241022")
            == "claude-3-5-sonnet-20241022"
        )

    def test_handles_empty_string(self):
        """Test that empty string is handled."""
        assert _normalize_model_name("") == ""

    def test_handles_multiple_at_symbols(self):
        """Test that only the final @provider suffix is stripped (rsplit)."""
        # OpenRouter ids use '/', not '@'; if multiple '@' appear, keep the
        # model portion left of the final provider suffix.
        assert _normalize_model_name("model@provider@extra") == "model@provider"
        assert _normalize_model_name("openai/gpt-4o@openrouter") == "openai/gpt-4o"


class TestComputeCostWithProviderSuffix:
    """Tests for cost computation with @provider suffix (unify/unillm format)."""

    def test_compute_cost_with_openrouter_suffix(self):
        """The @openrouter suffix costs the same as its transport model."""
        cost_with_suffix = compute_cost(
            "openai/gpt-5.5@openrouter",
            prompt_tokens=1000,
            completion_tokens=500,
        )
        cost_without_suffix = compute_cost(
            "openrouter/openai/gpt-5.5",
            prompt_tokens=1000,
            completion_tokens=500,
        )

        assert cost_with_suffix == cost_without_suffix
        assert cost_with_suffix > 0

    def test_compute_cost_with_anthropic_suffix(self):
        """Test that claude model with @anthropic suffix works."""
        cost_with_suffix = compute_cost(
            "claude-sonnet-4-6@anthropic",
            prompt_tokens=1000,
            completion_tokens=500,
        )
        cost_without_suffix = compute_cost(
            "claude-sonnet-4-6",
            prompt_tokens=1000,
            completion_tokens=500,
        )

        assert cost_with_suffix == cost_without_suffix
        assert cost_with_suffix > 0

    def test_compute_cost_from_response_with_suffix(self):
        """Test compute_cost_from_response with @provider suffix."""
        response = {
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
            },
        }
        cost = compute_cost_from_response("openai/gpt-5.5@openrouter", response)

        assert cost is not None
        assert cost > 0

    def test_compute_full_cost_with_suffix(self):
        """Test compute_full_cost_from_usage with @provider suffix."""
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
        }
        cost = compute_full_cost_from_usage("openai/gpt-5.5@openrouter", usage)

        assert cost > 0


class TestCostPrefersReportedCharge:
    """``compute_full_cost_from_usage`` is the figure users are billed."""

    USAGE = {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "cost": 0.001234,
    }

    def test_openrouter_reported_cost_is_used_verbatim(self):
        """The charge OpenRouter reports is billed as-is, not recomputed."""
        assert (
            compute_full_cost_from_usage("openai/gpt-5.5@openrouter", self.USAGE)
            == 0.001234
        )
        assert (
            compute_full_cost_from_usage("openrouter/openai/gpt-5.5", self.USAGE)
            == 0.001234
        )

    def test_a_bring_your_own_key_generation_costs_its_upstream_inference_too(self):
        """On a BYOK key ``usage.cost`` is OpenRouter's fee alone, often nothing,
        while the provider bills the caller's own key for the inference."""
        usage = {
            "prompt_tokens": 13,
            "completion_tokens": 4,
            "cost": 0,
            "is_byok": True,
            "cost_details": {"upstream_inference_cost": 3.3e-06},
        }
        with_fee = {**usage, "cost": 1e-06}
        model = "openrouter/openai/gpt-5.5"
        assert compute_full_cost_from_usage(model, usage) == 3.3e-06
        assert compute_full_cost_from_usage(model, with_fee) == pytest.approx(4.3e-06)

    def test_a_bring_your_own_key_generation_with_no_upstream_figure_is_priced(self):
        """The fee alone never passes for the whole: the price map costs it."""
        tokens = {"prompt_tokens": 1000, "completion_tokens": 500}
        byok = {**tokens, "cost": 0, "is_byok": True}
        model = "openrouter/openai/gpt-5.5"
        priced = compute_full_cost_from_usage(model, tokens)
        assert compute_full_cost_from_usage(model, byok) == priced > 0

    def test_reported_cost_wins_over_the_price_map(self):
        """A reported charge is authoritative even when the map disagrees."""
        recomputed = compute_full_cost_from_usage(
            "openai/gpt-5.5@openrouter",
            {k: v for k, v in self.USAGE.items() if k != "cost"},
        )
        assert recomputed != pytest.approx(0.001234)
        assert (
            compute_full_cost_from_usage("openai/gpt-5.5@openrouter", self.USAGE)
            == 0.001234
        )

    def test_reported_cost_carries_discounts_the_map_cannot_price(self):
        """Cache savings reach the account even with no cache rate to apply.

        A model whose pricing carries no cache-read rate would otherwise bill
        cached tokens at zero, handing over more than the provider discounted.
        """
        usage = {
            "prompt_tokens": 100_000,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 90_000},
            "cost": 0.05,
        }
        assert compute_full_cost_from_usage("openrouter/some/unmapped", usage) == 0.05

    def test_falls_back_to_the_price_map_without_a_reported_cost(self):
        """Providers that report no cost keep the derived figure."""
        usage = {"prompt_tokens": 1000, "completion_tokens": 500}
        assert compute_full_cost_from_usage("openai/gpt-5.5@openrouter", usage) > 0

    def test_non_openrouter_models_ignore_a_reported_cost(self):
        """``usage.cost`` is an OpenRouter contract, so it is not read elsewhere."""
        derived = compute_full_cost_from_usage("gpt-4o", {**self.USAGE})
        assert derived != pytest.approx(0.001234)


class TestComputeCost:
    """Tests for the compute_cost function."""

    def test_compute_cost_gpt4o(self):
        """Test cost computation for gpt-4o model."""
        # gpt-4o: input=$2.50/M, output=$10.00/M
        cost = compute_cost("gpt-4o", prompt_tokens=1000, completion_tokens=500)

        # Expected: (1000 * 2.5e-6) + (500 * 1e-5) = 0.0025 + 0.005 = 0.0075
        assert abs(cost - 0.0075) < 1e-9

    def test_compute_cost_zero_tokens(self):
        """Test cost computation with zero tokens."""
        cost = compute_cost("gpt-4o", prompt_tokens=0, completion_tokens=0)
        assert cost == 0

    def test_compute_cost_unknown_model(self):
        """Test that unknown models raise ValueError."""
        with pytest.raises(ValueError, match="Could not find pricing info"):
            compute_cost(
                "non-existent-model-xyz-12345",
                prompt_tokens=100,
                completion_tokens=50,
            )


class TestComputeCostFromResponse:
    """Tests for the compute_cost_from_response function."""

    def test_from_response_dict(self):
        """Test cost computation from a dict response."""
        response = {
            "id": "chatcmpl-123",
            "model": "gpt-4o",
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
            },
        }
        cost = compute_cost_from_response("gpt-4o", response)

        # Expected: (1000 * 2.5e-6) + (500 * 1e-5) = 0.0075
        assert cost is not None
        assert abs(cost - 0.0075) < 1e-9

    def test_from_response_object(self):
        """Test cost computation from an object with usage attribute."""

        class MockUsage:
            prompt_tokens = 2000
            completion_tokens = 1000

        class MockResponse:
            usage = MockUsage()

        cost = compute_cost_from_response("gpt-4o", MockResponse())

        # Expected: (2000 * 2.5e-6) + (1000 * 1e-5) = 0.005 + 0.01 = 0.015
        assert cost is not None
        assert abs(cost - 0.015) < 1e-9

    def test_from_response_missing_usage(self):
        """Test that missing usage returns None."""
        response = {"id": "chatcmpl-123", "model": "gpt-4o"}
        cost = compute_cost_from_response("gpt-4o", response)
        assert cost is None

    def test_from_response_empty_usage(self):
        """Test that empty usage returns None."""
        response = {"id": "chatcmpl-123", "model": "gpt-4o", "usage": {}}
        cost = compute_cost_from_response("gpt-4o", response)
        assert cost is None

    def test_from_response_zero_tokens(self):
        """Test that zero tokens returns None."""
        response = {
            "id": "chatcmpl-123",
            "model": "gpt-4o",
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
            },
        }
        cost = compute_cost_from_response("gpt-4o", response)
        assert cost is None

    def test_from_response_unknown_model_returns_none(self):
        """Test that unknown models return None instead of raising."""
        response = {
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
            },
        }
        # Should return None, not raise ValueError
        cost = compute_cost_from_response("non-existent-model-xyz-12345", response)
        assert cost is None

    def test_from_response_unknown_model_with_suffix_returns_none(self):
        """Test that unknown models with @provider suffix return None."""
        response = {
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
            },
        }
        cost = compute_cost_from_response("non-existent-model@anthropic", response)
        assert cost is None

    def test_from_response_uses_cached_prompt_token_pricing(self):
        """Cached prompt tokens should use LiteLLM's cache-read token rate."""
        response = {
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 900},
            },
        }

        cost = compute_cost_from_response("deepseek/deepseek-v4-pro", response)

        assert cost is not None
        expected = (
            100 * (0.435 / 1_000_000)
            + 900 * (0.003625 / 1_000_000)
            + 100 * (0.87 / 1_000_000)
        )
        assert abs(cost - expected) < 1e-12


class TestSupportedModelPricingCoverage:
    """Supported endpoint aliases should resolve to priced LiteLLM model entries."""

    PROVIDERS = {
        "anthropic": anthropic.models,
        "deepseek": deepseek.models,
        "minimax": minimax.models,
        "moonshotai": moonshotai.models,
        "openrouter": openrouter.models,
        "zai": zai.models,
    }

    @pytest.mark.parametrize(
        ("provider", "model", "provider_model"),
        [
            (provider, model, provider_model)
            for provider, models in PROVIDERS.items()
            for model, provider_model in models.items()
        ],
    )
    def test_litellm_has_pricing_for_supported_model(
        self,
        provider,
        model,
        provider_model,
    ):
        info = litellm.get_model_info(provider_model)

        assert info.get("input_cost_per_token"), f"{model}@{provider} lacks input price"
        assert info.get(
            "output_cost_per_token",
        ), f"{model}@{provider} lacks output price"


class TestRegisteredClaudePrices:
    """The Claude prices unillm registers itself, as Anthropic lists them."""

    def test_sonnet_5_at_its_standard_rate(self):
        """$2/M input and $10/M output, the increase to $3/$15 having been cancelled."""
        cost = compute_cost(
            "claude-sonnet-5@anthropic",
            prompt_tokens=1000,
            completion_tokens=1000,
        )
        assert cost == pytest.approx(1000 * 2e-6 + 1000 * 1e-5, rel=1e-12)

    def test_opus_5_cache_reads_and_writes(self):
        """$0.50/M reads, $6.25/M five-minute writes and $10/M one-hour writes."""
        cost = compute_cost(
            "claude-opus-5@anthropic",
            prompt_tokens=3000,
            completion_tokens=0,
            cached_tokens=1000,
            cache_write_tokens=2000,
            cache_write_5m_tokens=1000,
        )
        assert cost == pytest.approx(
            1000 * 5e-7 + 1000 * 6.25e-6 + 1000 * 1e-5,
            rel=1e-12,
        )


class TestTieredLongContextPricing:
    """Tests for tiered pricing when prompts exceed a token threshold.

    Some providers charge higher rates for input/output tokens when the prompt
    exceeds a threshold (e.g. 200k tokens):
      - Input:  2x standard rate for tokens above the threshold
      - Output: 1.5x standard rate when prompt exceeds the threshold

    LiteLLM provides these rates as `input_cost_per_token_above_{N}k_tokens`
    and `output_cost_per_token_above_{N}k_tokens`. Our cost functions must
    use them for accurate billing.

    These tests use a fake model info dict to avoid depending on any real
    model's pricing data staying stable in LiteLLM.
    """

    FAKE_MODEL = "fake-tiered-model"
    FAKE_MODEL_INFO = {
        "input_cost_per_token": 1e-6,  # $1/M
        "output_cost_per_token": 2e-6,  # $2/M
        "input_cost_per_token_above_200k_tokens": 4e-6,  # $4/M
        "output_cost_per_token_above_200k_tokens": 8e-6,  # $8/M
    }

    @pytest.fixture(autouse=True)
    def _patch_model_info(self):
        with patch(
            "unillm.costs._get_model_info",
            return_value=self.FAKE_MODEL_INFO,
        ):
            yield

    @property
    def input_rate(self):
        return self.FAKE_MODEL_INFO["input_cost_per_token"]

    @property
    def output_rate(self):
        return self.FAKE_MODEL_INFO["output_cost_per_token"]

    @property
    def input_rate_tiered(self):
        return self.FAKE_MODEL_INFO["input_cost_per_token_above_200k_tokens"]

    @property
    def output_rate_tiered(self):
        return self.FAKE_MODEL_INFO["output_cost_per_token_above_200k_tokens"]

    def test_compute_cost_applies_tiered_input_pricing(self):
        """Input tokens above 200k should be billed at the higher rate."""
        cost = compute_cost(
            self.FAKE_MODEL,
            prompt_tokens=300_000,
            completion_tokens=0,
        )
        expected = (200_000 * self.input_rate) + (100_000 * self.input_rate_tiered)
        assert abs(cost - expected) < 1e-9, (
            f"Expected ${expected:.4f} (tiered) but got ${cost:.4f} "
            f"(flat rate would give ${300_000 * self.input_rate:.4f})"
        )

    def test_compute_cost_applies_tiered_output_pricing(self):
        """Output tokens should be billed at the higher rate when prompt > 200k."""
        cost = compute_cost(
            self.FAKE_MODEL,
            prompt_tokens=250_000,
            completion_tokens=10_000,
        )
        expected = (
            (200_000 * self.input_rate)
            + (50_000 * self.input_rate_tiered)
            + (10_000 * self.output_rate_tiered)
        )
        assert (
            abs(cost - expected) < 1e-9
        ), f"Expected ${expected:.4f} (tiered) but got ${cost:.4f}"

    def test_compute_cost_no_tiered_pricing_under_200k(self):
        """Requests under 200k should use standard rates only."""
        cost = compute_cost(
            self.FAKE_MODEL,
            prompt_tokens=150_000,
            completion_tokens=5_000,
        )
        expected = (150_000 * self.input_rate) + (5_000 * self.output_rate)
        assert abs(cost - expected) < 1e-9

    def test_compute_full_cost_tiered_pricing(self):
        """compute_full_cost_from_usage should also apply tiered pricing."""
        usage = {
            "prompt_tokens": 300_000,
            "completion_tokens": 10_000,
        }
        cost = compute_full_cost_from_usage(self.FAKE_MODEL, usage)
        expected = (
            (200_000 * self.input_rate)
            + (100_000 * self.input_rate_tiered)
            + (10_000 * self.output_rate_tiered)
        )
        assert (
            abs(cost - expected) < 1e-9
        ), f"Expected ${expected:.4f} (tiered) but got ${cost:.4f}"


class TestCacheWritePricing:
    """Cache-write tokens are billed at the model's cache-write rate.

    Writing a prefix to cache costs more than reading it as plain input
    (1.25x input for Anthropic's 5-minute cache and for GPT-5.6), and the
    written tokens are already counted in ``prompt_tokens``. Each case prices
    a 1,000-token prompt: 600 read from cache, 300 written to it, 100 plain.
    """

    MODEL = "fake-caching-model"
    RATES = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_read_input_token_cost": 1e-7,
        "cache_creation_input_token_cost": 1.25e-6,
    }
    PRICED = 100 * 1e-6 + 600 * 1e-7 + 300 * 1.25e-6 + 10 * 2e-6
    # The same prompt with the 300 written tokens billed as plain input.
    UNPRICED = 400 * 1e-6 + 600 * 1e-7 + 10 * 2e-6

    OPENROUTER_USAGE = {
        "prompt_tokens": 1000,
        "completion_tokens": 10,
        "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 300},
    }

    @pytest.fixture
    def rates(self):
        rates = dict(self.RATES)
        with patch("unillm.costs._get_model_info", return_value=rates):
            yield rates

    def test_openrouter_cache_write_tokens(self, rates):
        usage = self.OPENROUTER_USAGE
        assert compute_full_cost_from_usage(self.MODEL, usage) == pytest.approx(
            self.PRICED,
            rel=1e-12,
        )
        assert compute_cost_from_response(
            self.MODEL,
            {"usage": usage},
        ) == pytest.approx(self.PRICED, rel=1e-12)

    def test_anthropic_usage_as_litellm_maps_it(self, rates):
        """LiteLLM folds Anthropic's cache counts into ``prompt_tokens``."""
        usage = litellm.Usage(
            prompt_tokens=1000,
            completion_tokens=10,
            cache_read_input_tokens=600,
            cache_creation_input_tokens=300,
        )
        assert compute_full_cost_from_usage(self.MODEL, usage) == pytest.approx(
            self.PRICED,
            rel=1e-12,
        )

    def test_anthropic_cache_creation_tokens_detail_alone(self, rates):
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "prompt_tokens_details": {
                "cached_tokens": 600,
                "cache_creation_tokens": 300,
            },
        }
        assert compute_full_cost_from_usage(self.MODEL, usage) == pytest.approx(
            self.PRICED,
            rel=1e-12,
        )

    def test_compute_cost_takes_the_counts_directly(self, rates):
        cost = compute_cost(
            self.MODEL,
            prompt_tokens=1000,
            completion_tokens=10,
            cached_tokens=600,
            cache_write_tokens=300,
        )
        assert cost == pytest.approx(self.PRICED, rel=1e-12)

    def test_without_a_write_field_the_cost_is_unchanged(self, rates):
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 600},
        }
        assert compute_full_cost_from_usage(self.MODEL, usage) == (
            400 * 1e-6 + 600 * 1e-7 + 10 * 2e-6
        )

    @pytest.mark.parametrize("unpriced", [None, 0.0])
    def test_writes_stay_plain_input_when_the_model_prices_none(
        self,
        rates,
        unpriced,
    ):
        """No rate, or the catalog's 0 for "no separate price", is not free."""
        rates["cache_creation_input_token_cost"] = unpriced
        assert compute_full_cost_from_usage(
            self.MODEL,
            self.OPENROUTER_USAGE,
        ) == pytest.approx(self.UNPRICED, rel=1e-12)

    def test_openrouter_charged_cost_still_wins(self, rates):
        usage = {**self.OPENROUTER_USAGE, "cost": 0.000777}
        assert compute_full_cost_from_usage("openrouter/fake/model", usage) == 0.000777
        assert (
            compute_cost_from_response("openrouter/fake/model", {"usage": usage})
            == 0.000777
        )

    def test_long_context_write_rate(self, rates):
        rates["input_cost_per_token_above_200k_tokens"] = 2e-6
        rates["cache_creation_input_token_cost_above_200k_tokens"] = 2.5e-6
        cost = compute_cost(
            self.MODEL,
            prompt_tokens=300_000,
            completion_tokens=0,
            cache_write_tokens=100_000,
        )
        assert cost == pytest.approx(
            200_000 * 1e-6 + 100_000 * 2.5e-6,
            rel=1e-12,
        )

    def test_priced_from_the_bundled_map(self):
        """Claude Opus 4.8 writes for an hour at $10/M against $5/M plain input."""
        usage = litellm.Usage(
            prompt_tokens=1000,
            completion_tokens=0,
            cache_creation_input_tokens=1000,
        )
        assert compute_full_cost_from_usage(
            "claude-4.8-opus@anthropic",
            usage,
        ) == pytest.approx(1000 * 1e-5, rel=1e-12)


class TestCacheWriteTTL:
    """Each cache write is billed at the rate of the TTL it was written with.

    Claude bills a one-hour write at 2x input and a five-minute write at
    1.25x, which LiteLLM keeps as ``cache_creation_input_token_cost_above_1hr``
    and ``cache_creation_input_token_cost``. Anthropic's usage splits the
    writes by TTL; writes reported without the split are one-hour writes, the
    TTL of every breakpoint unillm places. Each case prices a 1,000-token
    prompt: 600 read from cache, 300 written to it, 100 plain.
    """

    MODEL = "fake-claude-model"
    RATES = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_read_input_token_cost": 1e-7,
        "cache_creation_input_token_cost": 1.25e-6,
        "cache_creation_input_token_cost_above_1hr": 2e-6,
    }
    UNWRITTEN = 100 * 1e-6 + 600 * 1e-7 + 10 * 2e-6

    @pytest.fixture
    def rates(self):
        rates = dict(self.RATES)
        with patch("unillm.costs._get_model_info", return_value=rates):
            yield rates

    @staticmethod
    def anthropic_usage(five_minute: int, one_hour: int) -> litellm.Usage:
        """An Anthropic reply's usage, as LiteLLM maps it."""
        return litellm.AnthropicConfig().calculate_usage(
            usage_object={
                "input_tokens": 100,
                "cache_read_input_tokens": 600,
                "cache_creation_input_tokens": five_minute + one_hour,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": five_minute,
                    "ephemeral_1h_input_tokens": one_hour,
                },
                "output_tokens": 10,
            },
            reasoning_content=None,
        )

    def assert_priced(self, usage, expected: float) -> None:
        assert compute_full_cost_from_usage(self.MODEL, usage) == pytest.approx(
            expected,
            rel=1e-12,
        )
        assert compute_cost_from_response(
            self.MODEL,
            {"usage": usage},
        ) == pytest.approx(expected, rel=1e-12)

    def test_one_hour_writes(self, rates):
        self.assert_priced(
            self.anthropic_usage(five_minute=0, one_hour=300),
            self.UNWRITTEN + 300 * 2e-6,
        )

    def test_five_minute_writes(self, rates):
        """A caller's own five-minute breakpoint is billed at 1.25x input."""
        self.assert_priced(
            self.anthropic_usage(five_minute=300, one_hour=0),
            self.UNWRITTEN + 300 * 1.25e-6,
        )

    def test_writes_split_by_ttl(self, rates):
        self.assert_priced(
            self.anthropic_usage(five_minute=100, one_hour=200),
            self.UNWRITTEN + 100 * 1.25e-6 + 200 * 2e-6,
        )

    def test_writes_without_a_split_are_one_hour_writes(self, rates):
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 300},
        }
        self.assert_priced(usage, self.UNWRITTEN + 300 * 2e-6)

    def test_compute_cost_takes_the_split_directly(self, rates):
        cost = compute_cost(
            self.MODEL,
            prompt_tokens=1000,
            completion_tokens=10,
            cached_tokens=600,
            cache_write_tokens=300,
            cache_write_5m_tokens=100,
        )
        assert cost == pytest.approx(
            self.UNWRITTEN + 100 * 1.25e-6 + 200 * 2e-6,
            rel=1e-12,
        )

    def test_long_context_rates_of_both_ttls(self, rates):
        rates["cache_creation_input_token_cost_above_200k_tokens"] = 2.5e-6
        rates["cache_creation_input_token_cost_above_1hr_above_200k_tokens"] = 4e-6
        cost = compute_cost(
            self.MODEL,
            prompt_tokens=300_000,
            completion_tokens=0,
            cache_write_tokens=300_000,
            cache_write_5m_tokens=100_000,
        )
        assert cost == pytest.approx(
            100_000 * 2.5e-6 + 200_000 * 4e-6,
            rel=1e-12,
        )

    def test_priced_from_the_bundled_map(self):
        """Claude Opus 4.8: $10/M for one-hour writes, $6.25/M for five-minute ones."""
        usage = self.anthropic_usage(five_minute=100, one_hour=200)
        assert compute_full_cost_from_usage(
            "claude-4.8-opus@anthropic",
            usage,
        ) == pytest.approx(
            100 * 5e-6 + 600 * 5e-7 + 100 * 6.25e-6 + 200 * 1e-5 + 10 * 2.5e-5,
            rel=1e-12,
        )


class TestComputeFullCostFromUsage:
    """Tests for compute_full_cost_from_usage with audio tokens."""

    def test_standard_chat_completion_usage(self):
        """Test with standard prompt_tokens/completion_tokens format."""
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "total_tokens": 1500,
        }
        cost = compute_full_cost_from_usage("gpt-4o", usage)

        # gpt-4o: input=$2.50/M, output=$10.00/M
        # Expected: (1000 * 2.5e-6) + (500 * 1e-5) = 0.0075
        assert abs(cost - 0.0075) < 1e-9

    def test_realtime_api_usage_with_audio_tokens(self):
        """Test with Realtime API format including audio tokens."""
        usage = {
            "total_tokens": 275,
            "input_tokens": 127,
            "output_tokens": 148,
            "input_token_details": {
                "text_tokens": 100,
                "audio_tokens": 27,
            },
            "output_token_details": {
                "text_tokens": 48,
                "audio_tokens": 100,
            },
        }
        cost = compute_full_cost_from_usage("gpt-realtime-1.5", usage)

        # gpt-realtime-1.5:
        # text: input=$4/M, output=$16/M
        # audio: input=$32/M, output=$64/M
        # Expected:
        #   text: (100 * 4e-6) + (48 * 1.6e-5) = 0.0004 + 0.000768 = 0.001168
        #   audio: (27 * 3.2e-5) + (100 * 6.4e-5) = 0.000864 + 0.0064 = 0.007264
        #   total: 0.001168 + 0.007264 = 0.008432
        assert abs(cost - 0.008432) < 1e-6

    def test_realtime_api_usage_audio_only(self):
        """Test Realtime API with only audio tokens."""
        usage = {
            "input_token_details": {
                "text_tokens": 0,
                "audio_tokens": 1000,
            },
            "output_token_details": {
                "text_tokens": 0,
                "audio_tokens": 500,
            },
        }
        cost = compute_full_cost_from_usage("gpt-realtime-1.5", usage)

        # audio: (1000 * 3.2e-5) + (500 * 6.4e-5) = 0.032 + 0.032 = 0.064
        assert abs(cost - 0.064) < 1e-9

    def test_input_output_tokens_format(self):
        """Test with input_tokens/output_tokens format (alternative to prompt/completion)."""
        usage = {
            "input_tokens": 2000,
            "output_tokens": 1000,
        }
        cost = compute_full_cost_from_usage("gpt-4o", usage)

        # gpt-4o: input=$2.50/M, output=$10.00/M
        # Expected: (2000 * 2.5e-6) + (1000 * 1e-5) = 0.005 + 0.01 = 0.015
        assert abs(cost - 0.015) < 1e-9

    def test_usage_as_object(self):
        """Test with usage as an object with attributes."""

        class MockTokenDetails:
            text_tokens = 50
            audio_tokens = 200

        class MockUsage:
            input_token_details = MockTokenDetails()
            output_token_details = MockTokenDetails()

        cost = compute_full_cost_from_usage("gpt-realtime-1.5", MockUsage())

        # text: (50 * 4e-6) + (50 * 1.6e-5) = 0.0002 + 0.0008 = 0.001
        # audio: (200 * 3.2e-5) + (200 * 6.4e-5) = 0.0064 + 0.0128 = 0.0192
        # total: 0.001 + 0.0192 = 0.0202
        assert abs(cost - 0.0202) < 1e-9

    def test_unknown_model_raises(self):
        """Test that unknown models raise ValueError."""
        usage = {"prompt_tokens": 100, "completion_tokens": 50}
        with pytest.raises(ValueError, match="Could not find pricing info"):
            compute_full_cost_from_usage("non-existent-model-xyz", usage)
