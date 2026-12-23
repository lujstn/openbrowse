"""Agent runner tests — model registry, provider routing, reasoning, LLM builder."""

import asyncio
import json
import types
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from openbrowse.agent.runner import (
    _THINKING_BUDGETS,
    _canonical_stored_effort,
    _completion_summary,
    _gated_done_output,
    _resolve_model,
    resolve_default_effort,
    valid_efforts,
    validate_effort,
)
from openbrowse.config import settings as app_settings


@pytest.fixture
async def runner_db(tmp_path, monkeypatch):
    from openbrowse.db.models import init_db

    test_settings = replace(
        app_settings,
        db_path=tmp_path / "test.db",
        data_dir=tmp_path / "data",
        profiles_dir=tmp_path / "data" / "profiles",
    )
    monkeypatch.setattr("openbrowse.config.settings", test_settings)
    monkeypatch.setattr("openbrowse.db.models.settings", test_settings)
    monkeypatch.setattr("openbrowse.agent.runner.settings", test_settings)
    (tmp_path / "data" / "profiles").mkdir(parents=True)
    await init_db()
    return test_settings


def _fake_settings(*, anthropic: str = "", openai: str = "") -> types.SimpleNamespace:
    return types.SimpleNamespace(
        anthropic_api_key=anthropic,
        openai_api_key=openai,
        default_model="claude-sonnet-5",
    )


def test_resolve_anthropic_dotted_and_dashed():
    assert _resolve_model("claude-sonnet-4.6") == ("anthropic", "claude-sonnet-4-6")
    assert _resolve_model("claude-sonnet-4-6") == ("anthropic", "claude-sonnet-4-6")


def test_resolve_sonnet5_and_opus48():
    assert _resolve_model("claude-sonnet-5") == ("anthropic", "claude-sonnet-5")
    assert _resolve_model("claude-opus-4.8") == ("anthropic", "claude-opus-4-8")
    assert _resolve_model("claude-opus-4-8") == ("anthropic", "claude-opus-4-8")


def test_resolve_openai_gpt56():
    assert _resolve_model("gpt-5.6-terra") == ("openai", "gpt-5.6-terra")
    assert _resolve_model("gpt-5-6-terra") == ("openai", "gpt-5.6-terra")
    assert _resolve_model("gpt-5.6-sol") == ("openai", "gpt-5.6-sol")
    assert _resolve_model("gpt-5-6-sol") == ("openai", "gpt-5.6-sol")
    assert _resolve_model("gpt-5.6-luna") == ("openai", "gpt-5.6-luna")
    assert _resolve_model("gpt-5-6-luna") == ("openai", "gpt-5.6-luna")


def test_resolve_accepts_either_version_punctuation():
    import openbrowse.agent.runner as runner

    for provider, model_ids in (
        ("anthropic", runner._ANTHROPIC_MODELS),
        ("openai", runner._OPENAI_MODELS),
    ):
        for model_id in model_ids:
            assert _resolve_model(model_id) == (provider, model_id)
            assert _resolve_model(model_id.replace(".", "-")) == (provider, model_id)

    for spelling, model_id in (
        ("claude-sonnet-4.6", "claude-sonnet-4-6"),
        ("claude-opus-4.8", "claude-opus-4-8"),
        ("claude-opus-4.7", "claude-opus-4-7"),
        ("claude-opus-4.6", "claude-opus-4-6"),
    ):
        assert _resolve_model(spelling) == ("anthropic", model_id)


def test_resolve_either_spelling_keeps_1m_suffix_working():
    assert _resolve_model("claude-opus-4.8[1m]") == ("anthropic", "claude-opus-4-8")
    assert _resolve_model("claude-opus-4-8[1m]") == ("anthropic", "claude-opus-4-8")


def test_resolve_unknown_models_rejected():
    for bad in (
        "gpt-4o",
        "o3-mini",
        "some-future-claude",
        "gpt-5.6",
        "gpt-5-6",
        "gpt.5.6.terra",
        "claude.sonnet.5",
        "",
    ):
        with pytest.raises(ValueError, match="not a valid model"):
            _resolve_model(bad)


def test_removed_aliases_rejected():
    for alias in ("bu", "bu-latest", "bu-ultra", "bu-mini", "bu-max"):
        with pytest.raises(ValueError, match="not a valid model"):
            _resolve_model(alias)


def test_model_warnings_removed():
    import openbrowse.agent.runner as runner

    assert not hasattr(runner, "_MODEL_WARNINGS")
    assert not hasattr(runner, "_ALWAYS_THINKING_NOTE")


def test_thinking_budget_map():
    assert _THINKING_BUDGETS == {"low": 2048, "medium": 8192, "high": 16384}


def test_build_llm_openai_missing_key(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(openai=""))
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        runner._build_llm("gpt-5.6-terra", "none")


def test_build_llm_anthropic_missing_key(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic=""))
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        runner._build_llm("claude-sonnet-5", "none")


def test_build_llm_adaptive_thinking(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    provider, model_id, llm = runner._build_llm("claude-opus-4.8", "high")
    assert (provider, model_id) == ("anthropic", "claude-opus-4-8")
    assert llm.thinking == {"type": "adaptive", "display": "summarized"}
    assert llm.output_config == {"effort": "high"}


def test_build_llm_budget_thinking_old_model(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    _, model_id, llm = runner._build_llm("claude-sonnet-4-6", "high")
    assert model_id == "claude-sonnet-4-6"
    assert llm.thinking == {"type": "enabled", "budget_tokens": 16384}
    assert llm.max_tokens == 16384 + 8192


def test_build_llm_anthropic_no_thinking_omits_temperature(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    _, _, llm = runner._build_llm("claude-sonnet-5", "none")
    assert llm.thinking == {"type": "disabled"}
    assert llm.temperature is None


def test_build_llm_openai_reasoning_effort(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(openai="sk-x"))
    provider, model_id, llm = runner._build_llm("gpt-5.6-terra", "medium")
    assert (provider, model_id) == ("openai", "gpt-5.6-terra")
    assert llm.reasoning_effort == "medium"


_ALWAYS_THINKING_CLAUDE = (
    "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5",
    "claude-mythos-5-2", "claude-mythos-5-1", "claude-mythos-5",
    "claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6", "claude-sonnet-5-5",
)
_ALWAYS_REASONING_GPT = (
    "gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-astra"
)


def test_resolve_fable_and_mythos():
    assert _resolve_model("claude-fable-5") == ("anthropic", "claude-fable-5")
    assert _resolve_model("claude-mythos-5") == ("anthropic", "claude-mythos-5")


def test_build_llm_always_thinking_models_reject_none(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    for model in ("claude-fable-5", "claude-mythos-5"):
        with pytest.raises(ValueError, match="reasoning cannot be disabled"):
            runner._build_llm(model, "none")
        _, _, llm = runner._build_llm(model, "high")
        assert llm.thinking == {"type": "adaptive", "display": "summarized"}
        assert llm.output_config == {"effort": "high"}


def test_always_thinking_models_are_registered():
    import openbrowse.agent.runner as runner

    for model in _ALWAYS_THINKING_CLAUDE:
        assert model in runner._ANTHROPIC_MODELS
        spec = runner._MODEL_REASONING[model]
        assert spec.can_disable is False
        assert "none" not in valid_efforts(model)


def test_every_model_is_priced():
    import openbrowse.agent.runner as runner
    from openbrowse.agent import cost

    for model_id in set(runner._ANTHROPIC_MODELS) | set(runner._OPENAI_MODELS):
        assert cost._lookup(model_id) is not None, model_id


def test_validate_effort_semantics():
    assert validate_effort("claude-sonnet-5", "HIGH") == "high"
    assert validate_effort("claude-sonnet-5", None) == "default"
    assert validate_effort("claude-sonnet-5", "") == "default"
    assert validate_effort("gpt-5.6-terra", "xhigh") == "xhigh"
    assert validate_effort("gpt-5.6-terra", "max") == "max"
    assert validate_effort("gpt-5.6-terra", "none") == "none"
    for model, bad in (
        ("claude-sonnet-5", "minimal"),
        ("claude-sonnet-5", "off"),
        ("claude-sonnet-4-6", "xhigh"),
        ("claude-sonnet-4-6", "max"),
        ("gpt-5.6-terra", "off"),
    ):
        with pytest.raises(ValueError, match="not a valid reasoning effort"):
            validate_effort(model, bad)
    for model in (*_ALWAYS_THINKING_CLAUDE, *_ALWAYS_REASONING_GPT):
        with pytest.raises(ValueError, match="reasoning cannot be disabled"):
            validate_effort(model, "none")
    for model in ("gpt-6.1-terra", "gpt-6-sol", "gpt-6-luna", "claude-haiku-5-5"):
        assert validate_effort(model, "none") == "none"


def test_canonical_stored_effort_maps_legacy_off():
    assert _canonical_stored_effort("off") == "none"
    assert _canonical_stored_effort("OFF") == "none"
    assert _canonical_stored_effort(None) == "default"
    assert _canonical_stored_effort("") == "default"
    assert _canonical_stored_effort("high") == "high"


def test_effort_when_unset_prefers_our_pick_over_the_providers():
    """resolve_default_effort documents what the provider does unprompted;
    effort_when_unset is what we actually send. They differ where a benchmark
    said so, and both doors into the app must use the latter."""
    from openbrowse.agent.runner import effort_when_unset, recommended_effort

    assert resolve_default_effort("gpt-5.6-terra") == "medium"
    assert recommended_effort("gpt-5.6-terra") == "none"
    assert effort_when_unset("gpt-5.6-terra") == "none"

    # no recommendation of our own, so the provider's default stands
    assert recommended_effort("claude-opus-4-8") is None
    assert effort_when_unset("claude-opus-4-8") == resolve_default_effort("claude-opus-4-8")

    # version punctuation and the [1m] suffix resolve to the same base model
    assert effort_when_unset("gpt-5-6-terra") == "none"
    assert effort_when_unset("claude-opus-4-8[1m]") == effort_when_unset("claude-opus-4-8")


def test_resolve_default_effort_per_generation():
    assert resolve_default_effort("claude-sonnet-5") == "high"
    assert resolve_default_effort("claude-opus-5") == "high"
    assert resolve_default_effort("claude-fable-5") == "high"
    assert resolve_default_effort("claude-opus-4-8") == "none"
    assert resolve_default_effort("claude-sonnet-4-6") == "none"
    assert resolve_default_effort("gpt-5.6-terra") == "medium"
    assert resolve_default_effort("gpt-5.6-sol") == "medium"
    assert resolve_default_effort("claude-opus-5-5") == "medium"
    for model in ("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"):
        assert resolve_default_effort(model) == "medium"
    for model in ("claude-sonnet-5-5", "claude-fable-5-2"):
        assert resolve_default_effort(model) == "high"
    for model in (*_ALWAYS_REASONING_GPT, "gpt-6.1-terra", "gpt-6-sol", "gpt-6-luna"):
        assert resolve_default_effort(model) == "medium"


def test_registry_covers_every_model():
    import openbrowse.agent.runner as runner

    all_ids = set(runner._ANTHROPIC_MODELS) | set(runner._OPENAI_MODELS)
    assert all_ids == set(runner._MODEL_REASONING)


def test_build_llm_wire_shapes(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x", openai="sk-x"))

    _, _, llm = runner._build_llm("claude-opus-5", "none")
    assert llm.thinking == {"type": "disabled"}
    _, _, llm = runner._build_llm("claude-sonnet-4-6", "none")
    assert llm.thinking == {"type": "disabled"}
    for model in ("claude-sonnet-5", "claude-opus-4-8", "claude-sonnet-4-6"):
        _, _, llm = runner._build_llm(model, "default")
        assert getattr(llm, "thinking", None) is None
        assert getattr(llm, "output_config", None) is None
    for model in _ALWAYS_THINKING_CLAUDE:
        _, _, llm = runner._build_llm(model, "default")
        assert llm.thinking == {"type": "adaptive", "display": "summarized"}
        assert getattr(llm, "output_config", None) is None
    _, _, llm = runner._build_llm("claude-sonnet-5", "max")
    assert llm.thinking == {"type": "adaptive", "display": "summarized"}
    assert llm.output_config == {"effort": "max"}

    _, _, llm = runner._build_llm("gpt-5.6-terra", "none")
    assert llm.reasoning_effort == "none"
    _, _, llm = runner._build_llm("gpt-5.6-terra", "default")
    assert llm.reasoning_effort is None
    _, _, llm = runner._build_llm("gpt-5.6-terra", "xhigh")
    assert llm.reasoning_effort == "xhigh"
    _, _, llm = runner._build_llm("gpt-5.6-terra", "max")
    assert llm.reasoning_effort == "max"


def test_build_llm_openai_output_budget_scales_with_effort(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(openai="sk-x"))
    for effort, budget in (
        ("none", 8192),
        ("default", 12288),
        ("low", 8192),
        ("medium", 12288),
        ("high", 16384),
        ("xhigh", 24576),
        ("max", 32768),
    ):
        _, _, llm = runner._build_llm("gpt-5.6-terra", effort)
        assert llm.max_completion_tokens == budget, effort


def test_build_llm_openai_timeout_scales_with_effort(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(openai="sk-x"))
    for effort, timeout in (
        ("none", 90),
        ("default", 90),
        ("low", 90),
        ("medium", 90),
        ("high", 300),
        ("xhigh", 480),
        ("max", 480),
    ):
        _, _, llm = runner._build_llm("gpt-5.6-terra", effort)
        assert llm.timeout == timeout, effort


def test_resolve_opus_1m_suffix_strips_to_base():
    assert _resolve_model("claude-opus-4-8[1m]") == ("anthropic", "claude-opus-4-8")
    assert _resolve_model("claude-opus-5") == ("anthropic", "claude-opus-5")


def test_build_llm_1m_sets_betas_and_stays_adaptive(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    provider, model_id, llm = runner._build_llm("claude-opus-4-8[1m]", "high")
    assert (provider, model_id) == ("anthropic", "claude-opus-4-8")
    assert llm.betas == [runner.ONE_M_BETA]
    assert llm.thinking == {"type": "adaptive", "display": "summarized"}


def test_build_llm_opus5_builds(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    provider, model_id, _ = runner._build_llm("claude-opus-5", "none")
    assert (provider, model_id) == ("anthropic", "claude-opus-5")


def test_resolve_new_generation_models():
    assert _resolve_model("claude-opus-5-5") == ("anthropic", "claude-opus-5-5")
    assert _resolve_model("claude-opus-5.5") == ("anthropic", "claude-opus-5-5")
    assert _resolve_model("gpt-6-astra") == ("openai", "gpt-6-astra")
    assert _resolve_model("gpt-6-sol") == ("openai", "gpt-6-sol")
    assert _resolve_model("gpt-6-luna") == ("openai", "gpt-6-luna")
    for asked in ("gpt-6.1-terra", "gpt-6-1-terra"):
        assert _resolve_model(asked) == ("openai", "gpt-6.1-terra")
    for asked in ("claude-haiku-5.5", "claude-haiku-5-5"):
        assert _resolve_model(asked) == ("anthropic", "claude-haiku-5-5")


def test_always_thinking_claude_models_never_force_tool_choice(monkeypatch):
    """From Opus 5.5 on, these answer a forced tool_choice with a 400, and
    browser-use forces one for structured output whenever no thinking config is
    set, so every effort, the unset one included, must reach the wire as auto."""
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    for model in _ALWAYS_THINKING_CLAUDE:
        for effort in ("default", "low", "medium", "high", "xhigh", "max"):
            _, _, llm = runner._build_llm(model, effort)
            assert llm._requires_auto_tool_choice(), (model, effort)
            assert llm.thinking["type"] == "adaptive", (model, effort)
        with pytest.raises(ValueError, match="reasoning cannot be disabled"):
            runner._build_llm(model, "none")
        _, _, llm = runner._build_llm(model, "medium")
        assert llm.thinking == {"type": "adaptive", "display": "summarized"}
        assert llm.output_config == {"effort": "medium"}


def test_haiku_5_5_wire_shapes(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    _, _, llm = runner._build_llm("claude-haiku-5-5", "none")
    assert llm.thinking == {"type": "disabled"}
    assert getattr(llm, "output_config", None) is None
    _, _, llm = runner._build_llm("claude-haiku-5-5", runner.effort_when_unset("claude-haiku-5-5"))
    assert llm.output_config == {"effort": "medium"}
    assert llm._requires_auto_tool_choice()


def test_gpt6_wire_shapes(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(openai="sk-x"))
    for model in _ALWAYS_REASONING_GPT:
        with pytest.raises(ValueError, match="reasoning cannot be disabled"):
            runner._build_llm(model, "none")
        _, _, llm = runner._build_llm(model, "low")
        assert llm.reasoning_effort == "low"
    for model in ("gpt-6.1-terra", "gpt-6-sol", "gpt-6-luna"):
        provider, model_id, llm = runner._build_llm(model, "none")
        assert (provider, model_id) == ("openai", model)
        assert llm.reasoning_effort == "none"


def test_north_star_preflight_keeps_always_thinking_models_legal(monkeypatch):
    """The pre-flight turns reasoning off where it can; where it cannot, it
    must pick the lowest valid level rather than an effort the model rejects,
    and leave room in max_tokens for the thinking."""
    import openbrowse.agent.runner as runner

    built: list[tuple] = []
    real = runner._build_llm

    def spy(model, effort):
        out = real(model, effort)
        built.append((model, effort, out[2]))
        return out

    async def fake_derive(llm, task):
        return task

    monkeypatch.setattr(
        runner, "settings", _fake_settings(anthropic="sk-ant-x", openai="sk-x")
    )
    monkeypatch.setattr(runner, "_build_llm", spy)
    monkeypatch.setattr(runner, "_derive_north_star", fake_derive)

    async def go():
        for model in ("claude-opus-5-5", "gpt-6-astra", "claude-sonnet-5", "gpt-6-sol"):
            task = runner._north_star_preflight(model, "Find the price.")
            assert task is not None
            await task

    asyncio.run(go())
    efforts = {model: effort for model, effort, _ in built}
    assert efforts == {
        "claude-opus-5-5": "low",
        "gpt-6-astra": "low",
        "claude-sonnet-5": "none",
        "gpt-6-sol": "none",
    }
    llms = {model: llm for model, _, llm in built}
    assert llms["claude-opus-5-5"].max_tokens == 4096
    assert llms["claude-sonnet-5"].max_tokens == 300


def _fallback_llm(monkeypatch, model="claude-opus-5-5", allowed=("claude-opus-5", "claude-opus-4-8")):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    monkeypatch.setattr(runner, "_ALLOWED_FALLBACKS", {})
    calls: list[str] = []

    async def retrieve(model_id, betas):
        calls.append(model_id)
        assert betas == [runner._FALLBACK_BETA]
        return types.SimpleNamespace(allowed_fallback_models=list(allowed))

    client = types.SimpleNamespace(
        beta=types.SimpleNamespace(models=types.SimpleNamespace(retrieve=retrieve))
    )
    _, _, llm = runner._build_llm(model, "medium")
    object.__setattr__(llm, "get_client", lambda: client)
    return runner, llm, calls


def test_refusal_fallback_goes_to_nearest_permitted_neighbour(monkeypatch):
    runner, llm, calls = _fallback_llm(monkeypatch)
    asyncio.run(llm._arm_fallbacks())
    assert llm.fallbacks == [{"model": "claude-opus-5"}]
    assert llm._get_betas_for_invoke() == [runner._FALLBACK_BETA]
    assert llm._get_extra_body_for_invoke()["fallbacks"] == [{"model": "claude-opus-5"}]
    asyncio.run(llm._arm_fallbacks())
    assert calls == ["claude-opus-5-5"]
    assert llm.fallbacks == [{"model": "claude-opus-5"}]


def test_refusal_fallback_skips_neighbours_the_api_does_not_permit(monkeypatch):
    _, llm, _ = _fallback_llm(
        monkeypatch, model="claude-fable-5-1", allowed=("claude-opus-5", "claude-opus-4-8")
    )
    asyncio.run(llm._arm_fallbacks())
    assert llm.fallbacks == [{"model": "claude-opus-5"}]


@pytest.mark.parametrize(
    ("model", "allowed", "target"),
    [
        ("claude-opus-5-6", ("claude-opus-4-8", "claude-opus-5", "claude-opus-5-5"), "claude-opus-5-5"),
        ("claude-fable-5-2", ("claude-fable-5-1", "claude-opus-4-8", "claude-opus-5"), "claude-fable-5-1"),
        ("claude-sonnet-5-6", ("claude-sonnet-5", "claude-sonnet-5-5"), "claude-sonnet-5-5"),
        ("claude-sonnet-5-5", ("claude-sonnet-5",), "claude-sonnet-5"),
    ],
)
def test_refusal_fallback_for_each_newer_model(monkeypatch, model, allowed, target):
    _, llm, _ = _fallback_llm(monkeypatch, model=model, allowed=allowed)
    asyncio.run(llm._arm_fallbacks())
    assert llm.fallbacks == [{"model": target}]


def test_refusal_fallback_off_when_nothing_is_permitted(monkeypatch):
    _, llm, _ = _fallback_llm(monkeypatch, allowed=())
    asyncio.run(llm._arm_fallbacks())
    assert llm.fallbacks is None
    assert llm._get_betas_for_invoke() is None


def test_refusal_fallback_lookup_failure_sends_no_fallback(monkeypatch):
    runner, llm, _ = _fallback_llm(monkeypatch)

    async def broken(model_id, betas):
        raise RuntimeError("models api down")

    object.__setattr__(
        llm,
        "get_client",
        lambda: types.SimpleNamespace(
            beta=types.SimpleNamespace(models=types.SimpleNamespace(retrieve=broken))
        ),
    )
    asyncio.run(llm._arm_fallbacks())
    assert llm.fallbacks is None


def test_models_without_classifiers_get_no_fallback(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant-x"))
    for model in ("claude-sonnet-5", "claude-mythos-5", "claude-opus-4-8"):
        _, _, llm = runner._build_llm(model, "high")
        asyncio.run(llm._arm_fallbacks())
        assert llm.fallbacks is None, model


def test_rejected_fallback_is_dropped_and_the_step_retried(monkeypatch):
    import anthropic

    runner, llm, _ = _fallback_llm(monkeypatch)
    asyncio.run(llm._arm_fallbacks())
    sent: list[dict] = []
    ok = types.SimpleNamespace(stop_reason="tool_use", content=[], usage=None)

    async def once(**params):
        sent.append(params)
        if len(sent) == 1:
            raise anthropic.BadRequestError(
                "fallbacks: claude-opus-5 is not a permitted fallback",
                response=httpx.Response(400, request=httpx.Request("POST", "https://x")),
                body=None,
            )
        return ok

    object.__setattr__(llm, "_create_message_once", once)
    got = asyncio.run(
        llm._create_message(
            model="claude-opus-5-5",
            betas=[runner._FALLBACK_BETA],
            extra_body={"fallbacks": [{"model": "claude-opus-5"}], "output_config": {"effort": "medium"}},
        )
    )
    assert got is ok
    assert "betas" not in sent[1]
    assert sent[1]["extra_body"] == {"output_config": {"effort": "medium"}}
    assert llm.fallbacks is None
    assert runner._ALLOWED_FALLBACKS["claude-opus-5-5"][1] == ()


def test_refusal_raises_a_named_provider_error(monkeypatch):
    from browser_use.llm.exceptions import ModelProviderError

    _, llm, _ = _fallback_llm(monkeypatch)

    async def once(**params):
        return types.SimpleNamespace(
            stop_reason="refusal",
            stop_details=types.SimpleNamespace(category="bio"),
            model="claude-opus-5",
            content=[],
        )

    object.__setattr__(llm, "_create_message_once", once)
    with pytest.raises(ModelProviderError, match=r"claude-opus-5 declined this step \(safety classifier: bio\)"):
        asyncio.run(llm._create_message(model="claude-opus-5-5"))


def test_fallback_served_usage_is_priced_at_the_serving_models_rates(monkeypatch):
    from anthropic.types import Message

    from openbrowse.agent import cost

    _, llm, _ = _fallback_llm(monkeypatch)
    message = Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "content": [
                {"type": "text", "text": "ok"},
            ],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 200,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "iterations": [
                    {"type": "message", "model": "claude-opus-5-5", "input_tokens": 1000,
                     "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
                    {"type": "fallback_message", "model": "claude-opus-5", "input_tokens": 1000,
                     "output_tokens": 200, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
                ],
            },
        }
    )
    usage = llm._get_usage(message)
    assert usage.served_cost_usd == pytest.approx((1000 * 5 + 200 * 25) / 1_000_000)
    assert cost.usage_cost("claude-opus-5-5", usage) == usage.served_cost_usd


def test_unfallen_usage_is_priced_normally(monkeypatch):
    from anthropic.types import Message

    _, llm, _ = _fallback_llm(monkeypatch)
    message = Message.model_validate(
        {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    )
    usage = llm._get_usage(message)
    assert not hasattr(usage, "served_cost_usd")


def _responses_llm(monkeypatch, effort="max"):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(openai="sk-x"))
    _, _, llm = runner._build_llm("gpt-5.6-terra", effort)
    return llm


def _messages():
    from browser_use.llm import SystemMessage, UserMessage

    return [SystemMessage(content="be helpful"), UserMessage(content="hello")]


def test_responses_request_shape_explicit_effort(monkeypatch):
    llm = _responses_llm(monkeypatch, "max")
    params = llm._build_request(_messages(), None)
    assert params["model"] == "gpt-5.6-terra"
    assert params["reasoning"] == {"effort": "max", "summary": "auto"}
    assert params["store"] is False
    assert params["max_output_tokens"] == 32768
    assert "tools" not in params
    assert "temperature" not in params
    assert "frequency_penalty" not in params


def test_responses_request_shape_default_omits_reasoning(monkeypatch):
    llm = _responses_llm(monkeypatch, "default")
    params = llm._build_request(_messages(), None)
    assert "reasoning" not in params
    assert params["store"] is False


def test_responses_request_appends_schema_to_system_prompt(monkeypatch):
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str

    llm = _responses_llm(monkeypatch, "low")
    params = llm._build_request(_messages(), Out)
    system = params["input"][0]
    assert system["role"] == "system"
    assert "<json_schema>" in str(system["content"])
    assert "text" not in params


def _fake_response(
    *,
    output_text="ok",
    status="completed",
    incomplete_reason=None,
    input_tokens=100,
    cached_tokens=40,
    output_tokens=20,
    reasoning_summary=None,
):
    output = []
    if reasoning_summary:
        output.append(
            types.SimpleNamespace(
                type="reasoning",
                summary=[types.SimpleNamespace(type="summary_text", text=reasoning_summary)],
            )
        )
    return types.SimpleNamespace(
        output_text=output_text,
        output=output,
        status=status,
        incomplete_details=(
            types.SimpleNamespace(reason=incomplete_reason) if incomplete_reason else None
        ),
        usage=types.SimpleNamespace(
            input_tokens=input_tokens,
            input_tokens_details=types.SimpleNamespace(cached_tokens=cached_tokens),
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )


def _patch_client(monkeypatch, llm, response):
    captured = {}

    class FakeResponses:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return response

    fake_client = types.SimpleNamespace(responses=FakeResponses())
    monkeypatch.setattr(type(llm), "get_client", lambda self: fake_client)
    return captured


async def test_responses_ainvoke_maps_usage(monkeypatch):
    llm = _responses_llm(monkeypatch, "medium")
    captured = _patch_client(monkeypatch, llm, _fake_response())
    result = await llm.ainvoke(_messages())
    assert result.completion == "ok"
    assert result.usage.prompt_tokens == 100
    assert result.usage.prompt_cached_tokens == 40
    assert result.usage.prompt_cache_creation_tokens is None
    assert result.usage.completion_tokens == 20
    assert captured["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert captured["store"] is False
    assert "tools" not in captured


async def test_responses_ainvoke_truncation_raises(monkeypatch):
    from browser_use.llm.exceptions import ModelOutputTruncatedError

    llm = _responses_llm(monkeypatch, "low")
    _patch_client(
        monkeypatch,
        llm,
        _fake_response(status="incomplete", incomplete_reason="max_output_tokens"),
    )
    with pytest.raises(ModelOutputTruncatedError):
        await llm.ainvoke(_messages())


async def test_responses_ainvoke_parses_structured_output(monkeypatch):
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str

    llm = _responses_llm(monkeypatch, "low")
    _patch_client(monkeypatch, llm, _fake_response(output_text='{"answer": "42"}'))
    result = await llm.ainvoke(_messages(), output_format=Out)
    assert result.completion.answer == "42"


def test_openai_llm_uses_prompt_schema_not_strict_response_format(monkeypatch):
    from openbrowse.agent import runner as runner_mod

    monkeypatch.setattr(
        runner_mod, "settings", types.SimpleNamespace(openai_api_key="test-key")
    )
    provider, model_id, llm = runner_mod._build_llm("gpt-5.6-terra", "none")
    assert provider == "openai"
    assert model_id == "gpt-5.6-terra"
    assert llm.add_schema_to_system_prompt is True
    assert llm.dont_force_structured_output is True
    assert llm.reasoning_effort == "none"


def _cached_state(url: str = "https://x.com/listings"):
    from browser_use.browser.views import BrowserStateSummary
    from browser_use.dom.views import SerializedDOMState

    return BrowserStateSummary(
        dom_state=SerializedDOMState(_root=None, selector_map={7: "node"}),
        url=url,
        title="Jobs",
        tabs=[],
    )


def _fake_session(cached):
    calls = {"full": 0}

    async def full_fetch(
        include_screenshot=True, cached=False, include_recent_events=False
    ):
        calls["full"] += 1
        return "FULL"

    session = types.SimpleNamespace(
        get_browser_state_summary=full_fetch,
        _cached_browser_state_summary=cached,
    )
    return session, calls


async def test_lean_state_serves_stub_once_then_full(monkeypatch):
    import openbrowse.agent.runner as runner_mod

    session, calls = _fake_session(_cached_state())

    async def fake_eval(sess, js):
        return "https://x.com/listings"

    monkeypatch.setattr(runner_mod, "_eval_js", fake_eval)
    flag = {"eligible": True}
    runner_mod._install_lean_state(session, flag)

    stub = await session.get_browser_state_summary()
    assert stub != "FULL"
    assert stub.state_error and "unchanged" in stub.state_error
    assert stub.screenshot is None
    assert stub.dom_state.selector_map == {7: "node"}
    assert stub.url == "https://x.com/listings"
    assert flag["eligible"] is False
    assert calls["full"] == 0

    assert await session.get_browser_state_summary() == "FULL"
    assert calls["full"] == 1


async def test_lean_state_falls_through_on_url_change(monkeypatch):
    import openbrowse.agent.runner as runner_mod

    session, calls = _fake_session(_cached_state("https://x.com/listings"))

    async def fake_eval(sess, js):
        return "https://x.com/other"

    monkeypatch.setattr(runner_mod, "_eval_js", fake_eval)
    flag = {"eligible": True}
    runner_mod._install_lean_state(session, flag)
    assert await session.get_browser_state_summary() == "FULL"
    assert calls["full"] == 1


async def test_lean_state_ineligible_passes_through(monkeypatch):
    import openbrowse.agent.runner as runner_mod

    session, calls = _fake_session(_cached_state())
    flag = {"eligible": False}
    runner_mod._install_lean_state(session, flag)
    assert await session.get_browser_state_summary() == "FULL"
    assert calls["full"] == 1


def test_lean_state_installs_on_real_browser_session():
    from browser_use import BrowserSession

    import openbrowse.agent.runner as runner_mod

    session = BrowserSession(cdp_url="http://127.0.0.1:1")
    runner_mod._install_lean_state(session, {"eligible": False})
    assert session.get_browser_state_summary is not BrowserSession.get_browser_state_summary


def test_store_only_actions_exclude_page_changers():
    from openbrowse.agent.runner import _STORE_ONLY_ACTIONS

    for name in ("update_items", "mark_absent", "read_pages", "run_code_file"):
        assert name in _STORE_ONLY_ACTIONS
    for name in ("click", "navigate", "go_to_url", "goto_tab", "open_tabs", "done"):
        assert name not in _STORE_ONLY_ACTIONS


def test_action_detail_and_category_for_new_actions():
    from openbrowse.agent.runner import _category_for

    assert _category_for("read_pages") == "read"
    assert _category_for("update_items") == "schema"
    assert _category_for("mark_absent") == "schema"


def test_card_order_puts_action_directly_after_thinking():
    from openbrowse.agent.runner import _CARD_ORDER

    assert _CARD_ORDER[0] == "thinking"
    assert _CARD_ORDER[1] == "action"


def _missing_action_exc():
    return ValueError(
        "1 validation error for CardedAgentOutput\naction\n  Field required "
        "[type=missing, input_value={'thinking': 'x'}, input_type=dict]"
    )


async def test_missing_action_retries_twice_then_succeeds(monkeypatch):
    from browser_use import ChatAnthropic

    from openbrowse.agent.runner import _RepairingChatAnthropic

    calls: list[list] = []

    async def fake_ainvoke(self, messages, output_format=None, **kwargs):
        calls.append(list(messages))
        if len(calls) < 3:
            raise _missing_action_exc()
        return "ok"

    monkeypatch.setattr(ChatAnthropic, "ainvoke", fake_ainvoke)
    llm = _RepairingChatAnthropic(model="claude-sonnet-5", api_key="k")
    result = await llm.ainvoke(["msg"], output_format=dict)
    assert result == "ok"
    assert len(calls) == 3
    assert len(calls[1]) == 2 and len(calls[2]) == 3
    assert "no executable" in calls[1][1].content
    assert "minimal prose" in calls[2][2].content


async def test_missing_action_three_failures_raises_short_error(monkeypatch):
    import pytest as _pytest

    from browser_use import ChatAnthropic

    from openbrowse.agent.runner import _RepairingChatAnthropic

    async def fake_ainvoke(self, messages, output_format=None, **kwargs):
        raise _missing_action_exc()

    monkeypatch.setattr(ChatAnthropic, "ainvoke", fake_ainvoke)
    llm = _RepairingChatAnthropic(model="claude-sonnet-5", api_key="k")
    with _pytest.raises(ValueError) as exc:
        await llm.ainvoke(["msg"], output_format=dict)
    text = str(exc.value)
    assert "abandoned" in text
    assert "validation error" not in text
    assert len(text) < 400


def test_responses_request_omits_summary_at_none(monkeypatch):
    llm = _responses_llm(monkeypatch, "none")
    params = llm._build_request(_messages(), None)
    assert params["reasoning"] == {"effort": "none"}


async def test_responses_ainvoke_captures_reasoning_summary(monkeypatch):
    llm = _responses_llm(monkeypatch, "high")
    _patch_client(
        monkeypatch, llm, _fake_response(reasoning_summary="**Plan** figure out the page")
    )
    result = await llm.ainvoke(_messages())
    assert result.completion == "ok"
    assert llm._last_model_reasoning == "**Plan** figure out the page"


async def test_responses_summary_400_falls_back_and_remembers(monkeypatch):
    llm = _responses_llm(monkeypatch, "medium")
    from openai import APIStatusError
    import httpx

    calls = []

    class FakeResponses:
        async def create(self, **kwargs):
            calls.append(kwargs)
            if "summary" in (kwargs.get("reasoning") or {}):
                raise APIStatusError(
                    "reasoning.summary requires org verification",
                    response=httpx.Response(
                        400, request=httpx.Request("POST", "http://x")
                    ),
                    body=None,
                )
            return _fake_response()

    fake_client = types.SimpleNamespace(responses=FakeResponses())
    monkeypatch.setattr(type(llm), "get_client", lambda self: fake_client)
    result = await llm.ainvoke(_messages())
    assert result.completion == "ok"
    assert llm._summary_unsupported is True
    assert len(calls) == 2 and "summary" not in calls[1]["reasoning"]
    calls.clear()
    await llm.ainvoke(_messages())
    assert len(calls) == 1 and "summary" not in calls[0]["reasoning"]


async def test_responses_tolerant_parse_handles_trailing_prose(monkeypatch):
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str

    llm = _responses_llm(monkeypatch, "low")
    for text in (
        '{"answer": "42"} And that is my final answer.',
        'Here you go:\n```json\n{"answer": "42"}\n```',
        '{"answer": "42"}{"echo": true}',
    ):
        _patch_client(monkeypatch, llm, _fake_response(output_text=text))
        result = await llm.ainvoke(_messages(), output_format=Out)
        assert result.completion.answer == "42", text


async def test_responses_tolerant_parse_still_raises_on_junk(monkeypatch):
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str

    llm = _responses_llm(monkeypatch, "low")
    _patch_client(monkeypatch, llm, _fake_response(output_text="no json here at all"))
    with pytest.raises(Exception):
        await llm.ainvoke(_messages(), output_format=Out)


def _missing_action_response(n_failures: int):
    good = '{"action": "click"}'
    bad = '{"thinking": "x"}'
    state = {"calls": 0}

    def next_text():
        state["calls"] += 1
        return bad if state["calls"] <= n_failures else good

    return state, next_text


async def test_responses_action_repair_retries_then_succeeds(monkeypatch):
    from pydantic import BaseModel, Field

    class Out(BaseModel):
        action: str = Field(...)

    llm = _responses_llm(monkeypatch, "low")
    state, next_text = _missing_action_response(2)
    sent_messages = []

    class FakeResponses:
        async def create(self, **kwargs):
            sent_messages.append(kwargs["input"])
            return _fake_response(output_text=next_text())

    fake_client = types.SimpleNamespace(responses=FakeResponses())
    monkeypatch.setattr(type(llm), "get_client", lambda self: fake_client)
    result = await llm.ainvoke(_messages(), output_format=Out)
    assert result.completion.action == "click"
    assert state["calls"] == 3
    assert len(sent_messages[1]) == 3 and len(sent_messages[2]) == 4


async def test_responses_action_repair_three_failures_short_error(monkeypatch):
    from pydantic import BaseModel, Field

    class Out(BaseModel):
        action: str = Field(...)

    llm = _responses_llm(monkeypatch, "low")
    _, next_text = _missing_action_response(99)

    class FakeResponses:
        async def create(self, **kwargs):
            return _fake_response(output_text=next_text())

    fake_client = types.SimpleNamespace(responses=FakeResponses())
    monkeypatch.setattr(type(llm), "get_client", lambda self: fake_client)
    with pytest.raises(ValueError) as exc:
        await llm.ainvoke(_messages(), output_format=Out)
    text = str(exc.value)
    assert "abandoned" in text and len(text) < 400


async def test_responses_streaming_pushes_reasoning_to_activity(monkeypatch):
    import openbrowse.agent.runner as runner_mod

    llm = _responses_llm(monkeypatch, "high")
    llm._activity_session = "sess-1"
    pushes: list[dict] = []
    monkeypatch.setattr(
        runner_mod,
        "set_activity",
        lambda sid, label, step=None, spin=False, stream=None, seconds=None, kind=None: pushes.append(
            {"label": label, "spin": spin, "stream": stream}
        ),
    )

    final = _fake_response(reasoning_summary="thinking about the page layout")

    class FakeStream:
        def __init__(self):
            self._events = [
                types.SimpleNamespace(
                    type="response.reasoning_summary_text.delta", delta="thinking about "
                ),
                types.SimpleNamespace(
                    type="response.reasoning_summary_text.delta", delta="the page layout"
                ),
                types.SimpleNamespace(type="response.output_text.delta", delta="ok"),
            ]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def __aiter__(self):
            self._it = iter(self._events)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration:
                raise StopAsyncIteration

        async def get_final_response(self):
            return final

    class FakeResponses:
        def stream(self, **kwargs):
            return FakeStream()

    fake_client = types.SimpleNamespace(responses=FakeResponses())
    monkeypatch.setattr(type(llm), "get_client", lambda self: fake_client)
    result = await llm.ainvoke(_messages())
    assert result.completion == "ok"
    assert llm._last_model_reasoning == "thinking about the page layout"
    assert any((p["stream"] or "").startswith("thinking about") for p in pushes)
    assert all(p["label"] == "Thinking" for p in pushes if p["stream"])


async def test_anthropic_drain_stream_pushes_thinking_to_activity(monkeypatch):
    import openbrowse.agent.runner as runner_mod
    from openbrowse.agent.runner import _RepairingChatAnthropic

    llm = _RepairingChatAnthropic(model="claude-sonnet-5", api_key="k")
    llm._activity_session = "sess-2"
    pushes: list[dict] = []
    monkeypatch.setattr(
        runner_mod,
        "set_activity",
        lambda sid, label, step=None, spin=False, stream=None, seconds=None, kind=None: pushes.append(
            {"label": label, "spin": spin, "stream": stream}
        ),
    )

    events = [
        types.SimpleNamespace(
            type="content_block_delta",
            delta=types.SimpleNamespace(type="thinking_delta", thinking="checking the "),
        ),
        types.SimpleNamespace(
            type="content_block_delta",
            delta=types.SimpleNamespace(type="thinking_delta", thinking="listing panel"),
        ),
    ]

    class FakeStream:
        def __aiter__(self):
            self._it = iter(events)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration:
                raise StopAsyncIteration

        async def get_final_message(self):
            return "final"

    assert await llm._drain_stream(FakeStream()) == "final"
    assert any((p["stream"] or "").startswith("checking the") for p in pushes)
    assert all(p["label"] == "Thinking" for p in pushes if p["stream"])


async def test_responses_streaming_stream_field_grows_monotonically_and_unsliced(
    monkeypatch,
):
    import openbrowse.agent.runner as runner_mod

    llm = _responses_llm(monkeypatch, "high")
    llm._activity_session = "sess-3"
    pushes: list[str] = []
    monkeypatch.setattr(
        runner_mod,
        "set_activity",
        lambda sid, label, step=None, spin=False, stream=None, seconds=None, kind=None: (
            pushes.append(stream) if stream is not None else None
        ),
    )

    chunk = "checking the accessibility tree for interactive elements and scoring candidates "
    chunks = [chunk] * 6
    final = _fake_response(reasoning_summary="".join(chunks))

    class FakeStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def __aiter__(self):
            self._it = iter(chunks)
            return self

        async def __anext__(self):
            try:
                delta = next(self._it)
            except StopIteration:
                raise StopAsyncIteration
            await asyncio.sleep(0.2)
            return types.SimpleNamespace(
                type="response.reasoning_summary_text.delta", delta=delta
            )

        async def get_final_response(self):
            return final

    class FakeResponses:
        def stream(self, **kwargs):
            return FakeStream()

    fake_client = types.SimpleNamespace(responses=FakeResponses())
    monkeypatch.setattr(type(llm), "get_client", lambda self: fake_client)

    await llm.ainvoke(_messages())

    assert len(pushes) >= 3
    for earlier, later in zip(pushes, pushes[1:]):
        assert later.startswith(earlier)
        assert len(later) >= len(earlier)
    assert len(pushes[-2]) > 140
    assert pushes[-2].startswith("checking the accessibility")
    assert pushes[-1] == "".join(chunks).strip()


def _review_history(done: bool, verdict, reason: str = "needs work", steps: int = 1):
    import types as _t

    judgement = None
    if verdict is not None:
        judgement = _t.SimpleNamespace(
            verdict=verdict, failure_reason=reason, reasoning=""
        )
    step = _t.SimpleNamespace(result=[_t.SimpleNamespace(judgement=judgement)])
    return _t.SimpleNamespace(
        history=[step] * steps,
        is_done=lambda: done,
        is_successful=lambda: done,
    )


class _ReviewStore:
    def __init__(self) -> None:
        from openbrowse.agent.schema import json_schema_to_pydantic

        self.value = "v1"
        self.output_model = json_schema_to_pydantic(
            {"type": "object", "properties": {"title": {"type": "string"}}}, "Review"
        )
        self.item_model = None

    def read_output(self) -> str:
        return self.value


async def test_run_with_review_loops_until_reviewer_passes(monkeypatch) -> None:
    import types as _t

    from openbrowse.agent import runner as runner_mod

    events: list[str] = []

    async def fake_create_message(**kwargs):
        events.append(kwargs.get("summary") or "")

    monkeypatch.setattr(runner_mod.crud, "create_message", fake_create_message)

    histories = [
        _review_history(True, False, "fix the empty fields", steps=1),
        _review_history(True, True, steps=2),
    ]
    tasks: list[str] = []
    agent = _t.SimpleNamespace(add_new_task=lambda msg: tasks.append(msg))
    store = _ReviewStore()

    async def run_agent():
        return histories.pop(0)

    final = await runner_mod._run_with_review(agent, store, "sid", run_agent)
    assert final.is_successful() is True
    assert len(tasks) == 1
    assert "fix the empty fields" in tasks[0]
    assert "you may reply via done" in tasks[0]
    assert events == ["fix the empty fields"]


async def test_run_with_review_stops_once_the_output_stops_changing(
    monkeypatch,
) -> None:
    """An agent told twice that changed nothing is not going to change anything;
    each further round costs a continuation turn and a judge call for nothing."""
    import types as _t

    from openbrowse.agent import runner as runner_mod

    events: list[str] = []

    async def fake_create_message(**kwargs):
        events.append(kwargs.get("summary") or "")

    monkeypatch.setattr(runner_mod.crud, "create_message", fake_create_message)

    histories = [
        _review_history(True, False, "round 1", steps=1),
        _review_history(True, False, "round 2", steps=2),
        _review_history(True, False, "round 3", steps=3),
        _review_history(True, False, "round 4", steps=4),
    ]
    tasks: list[str] = []
    agent = _t.SimpleNamespace(add_new_task=lambda msg: tasks.append(msg))
    store = _ReviewStore()

    async def run_agent():
        return histories.pop(0)

    await runner_mod._run_with_review(agent, store, "sid", run_agent)
    assert len(tasks) == runner_mod._MAX_REVIEW_JUSTIFICATIONS
    assert "you may reply via done" in tasks[0]
    assert "your replies are used up" in tasks[1]
    assert any("left the output unchanged again" in e for e in events)
    assert histories, "the loop should not have spent every canned round"


async def test_run_with_review_keeps_going_while_the_output_moves(monkeypatch) -> None:
    import types as _t

    from openbrowse.agent import runner as runner_mod

    async def fake_create_message(**kwargs):
        return None

    monkeypatch.setattr(runner_mod.crud, "create_message", fake_create_message)

    histories = [
        _review_history(True, False, "round 1", steps=1),
        _review_history(True, False, "round 2", steps=2),
        _review_history(True, False, "round 3", steps=3),
        _review_history(True, False, "round 4", steps=4),
    ]
    tasks: list[str] = []
    agent = _t.SimpleNamespace(add_new_task=lambda msg: tasks.append(msg))
    store = _ReviewStore()

    async def run_agent():
        store.value += "!"
        return histories.pop(0)

    await runner_mod._run_with_review(agent, store, "sid", run_agent)
    assert len(tasks) == runner_mod._MAX_REVIEW_ROUNDS


async def test_run_with_review_stops_when_the_demand_names_no_schema_field(
    monkeypatch,
) -> None:
    """The finsmes failure: the judge demanded an `extra` array the schema has no
    field for, and three rounds plus a Sonnet escalation were spent on it."""
    import types as _t

    from openbrowse.agent import runner as runner_mod

    events: list[str] = []

    async def fake_create_message(**kwargs):
        events.append(kwargs.get("summary") or "")

    monkeypatch.setattr(runner_mod.crud, "create_message", fake_create_message)

    histories = [
        _review_history(True, False, "The output omitted the required `extra` array"),
        _review_history(True, True, steps=2),
    ]
    tasks: list[str] = []
    agent = _t.SimpleNamespace(add_new_task=lambda msg: tasks.append(msg))
    store = _ReviewStore()

    async def run_agent():
        return histories.pop(0)

    await runner_mod._run_with_review(agent, store, "sid", run_agent)
    assert tasks == []
    assert any("no field for" in e for e in events)


async def test_unsatisfiable_demand_ignores_unquoted_prose() -> None:
    from openbrowse.agent import runner as runner_mod

    store = _ReviewStore()
    assert runner_mod._unsatisfiable_demand("the extra detail is missing", store) is None
    assert runner_mod._unsatisfiable_demand("`title` is wrong", store) is None
    assert runner_mod._unsatisfiable_demand("needs an `extra` array", store) == "extra"


async def test_run_with_review_skips_failed_or_passing_runs(monkeypatch) -> None:
    import types as _t

    from openbrowse.agent import runner as runner_mod

    called: list[str] = []

    async def fake_create_message(**kwargs):
        called.append("event")

    monkeypatch.setattr(runner_mod.crud, "create_message", fake_create_message)
    agent = _t.SimpleNamespace(add_new_task=lambda msg: called.append("task"))

    async def run_pass():
        return _review_history(True, True)

    await runner_mod._run_with_review(agent, None, "sid", run_pass)

    async def run_failed():
        return _review_history(False, False)

    await runner_mod._run_with_review(agent, None, "sid", run_failed)
    assert called == []


async def test_run_with_review_stops_when_round_adds_no_steps(monkeypatch) -> None:
    import types as _t

    from openbrowse.agent import runner as runner_mod

    events: list[str] = []

    async def fake_create_message(**kwargs):
        events.append(kwargs.get("summary") or "")

    monkeypatch.setattr(runner_mod.crud, "create_message", fake_create_message)

    def dead_history():
        return _review_history(True, False, "still wrong")

    histories = [dead_history(), dead_history(), dead_history(), dead_history()]
    tasks: list[str] = []
    agent = _t.SimpleNamespace(add_new_task=lambda msg: tasks.append(msg))

    async def run_agent():
        return histories.pop(0)

    await runner_mod._run_with_review(agent, _ReviewStore(), "sid", run_agent)
    assert len(tasks) == 1
    assert any("no agent activity" in e for e in events)


def test_browser_sessions_keep_alive_for_review_rounds() -> None:
    import inspect

    from openbrowse.agent import runner as runner_mod

    src = inspect.getsource(runner_mod.run_agent_session)
    assert "browser_session.browser_profile.keep_alive = True" in src


async def test_invoke_repair_names_mistyped_arguments():
    from openbrowse.agent.runner import _invoke_with_action_repair

    calls = []

    async def fake_invoke(messages):
        calls.append(messages)
        if len(calls) == 1:
            raise ValueError(
                "1 validation error for AgentOutput\n"
                "action.0.read_pages.urls\n"
                "  Input should be a valid list [type=list_type]"
            )
        return "ok"

    result = await _invoke_with_action_repair(fake_invoke, [], object)
    assert result == "ok"
    correction = calls[1][-1].content
    assert "action.0.read_pages.urls" in correction
    assert "no executable" not in correction


def test_friendly_error_clips_to_first_sentence():
    from openbrowse.agent.runner import _friendly_error

    long = (
        "'[\"companyName\", \"companyUrl\"]' is not a schema field. Fields: "
        + ", ".join(f"field{i}" for i in range(40))
    )
    short = _friendly_error(long)
    assert short.endswith("…")
    assert len(short) < 160
    assert "is not a schema field" in short
    assert _friendly_error("tiny error") == "tiny error"


def test_reasoning_row_is_titled_by_how_long_it_took():
    """Half a sentence of thought is not a headline; the whole thought is a
    caret away in the card, so the row reports duration instead.
    """
    from openbrowse.agent.runner import _reasoned_title

    assert _reasoned_title(4.23) == "Reasoned for 4.2s"
    assert _reasoned_title(21.6) == "Reasoned for 21.6s"
    assert _reasoned_title(34.7) == "Reasoned for 34.7s"
    assert _reasoned_title(63) == "Reasoned for 1m 3s"
    assert _reasoned_title(None) == "Reasoned"
    assert _reasoned_title(0) == "Reasoned"
    for value in (4.23, 63, None):
        assert "…" not in _reasoned_title(value)


def test_action_detail_humanises_bare_steps():
    from openbrowse.agent.runner import _action_detail

    class _Act:
        def __init__(self, payload):
            self._p = payload

        def model_dump(self, exclude_none=False):
            return self._p

    detail, _ = _action_detail([_Act({"read_pages": {}})])
    assert detail == "Read every page from the saved link set"
    detail, _ = _action_detail([_Act({"read_file": {"file_name": "rows_draft.json"}})])
    assert detail == "Read saved file rows_draft.json"
    detail, _ = _action_detail([_Act({"add_items_from_file": {"name": "rows.json"}})])
    assert detail == "Add output rows from rows.json"
    detail, _ = _action_detail([_Act({"read_output": {}})])
    assert detail == "Check the output built so far"


def test_captcha_claims_are_corrected_in_the_system_prompt() -> None:
    from openbrowse.agent.runner import (
        _STALE_CAPTCHA_CLAIM_RE,
        _captcha_corrected_system_prompt,
    )

    llm = types.SimpleNamespace(model="claude-sonnet-5")
    corrected, hits = _captcha_corrected_system_prompt(llm, 8, solving_available=True)

    assert corrected is not None
    assert hits >= 4
    assert "Do not attempt to solve CAPTCHAs manually" not in corrected
    assert "solve_captcha" in corrected
    assert "non-CAPTCHA verification wall" in corrected
    assert "email/verification wall" not in corrected
    assert _STALE_CAPTCHA_CLAIM_RE.search(corrected) is None


def test_the_prompt_is_corrected_when_nothing_can_solve_a_captcha() -> None:
    """Without a solver the stock prompt is more dangerous, not less: it tells the
    model a solve is coming that never will."""
    from openbrowse.agent.runner import (
        _STALE_CAPTCHA_CLAIM_RE,
        _captcha_corrected_system_prompt,
    )

    llm = types.SimpleNamespace(model="claude-sonnet-5")
    corrected, hits = _captcha_corrected_system_prompt(llm, 8, solving_available=False)

    assert corrected is not None and hits >= 4
    assert "cannot be solved in this session" in corrected
    assert "solve_captcha" not in corrected
    assert _STALE_CAPTCHA_CLAIM_RE.search(corrected) is None


def test_a_half_corrected_prompt_is_not_read_as_a_clean_one() -> None:
    """A claim reworded upstream leaves the literals half matched; what survived has
    to be read off the result, not inferred from the number that matched."""
    from unittest.mock import patch

    from openbrowse.agent.runner import (
        _STALE_CAPTCHA_CLAIM_RE,
        _captcha_corrected_system_prompt,
    )

    reworded = (
        "CAPTCHAs are handled automatically.\n"
        "Any CAPTCHA you meet gets resolved for you automatically."
    )
    llm = types.SimpleNamespace(model="claude-sonnet-5")
    with patch("browser_use.agent.prompts.SystemPrompt") as system_prompt:
        system_prompt.return_value.get_system_message.return_value = (
            types.SimpleNamespace(content=reworded)
        )
        corrected, hits = _captcha_corrected_system_prompt(
            llm, 8, solving_available=True
        )

    assert hits == 1
    assert _STALE_CAPTCHA_CLAIM_RE.search(corrected) is not None


def test_the_rebuilt_prompt_mirrors_the_agents_own_template_choice() -> None:
    """The Agent parses replies against the schema its template describes, so a
    rebuild that guesses these two can install a prompt for the wrong schema."""
    from unittest.mock import patch

    from openbrowse.agent.runner import _captcha_corrected_system_prompt

    llm = types.SimpleNamespace(model="claude-sonnet-5")
    with patch("browser_use.agent.prompts.SystemPrompt") as system_prompt:
        system_prompt.return_value.get_system_message.return_value = (
            types.SimpleNamespace(content="no claims here")
        )
        _captcha_corrected_system_prompt(
            llm, 8, solving_available=True, use_thinking=False, flash_mode=True
        )

    kwargs = system_prompt.call_args.kwargs
    assert kwargs["use_thinking"] is False
    assert kwargs["flash_mode"] is True


def test_captcha_correction_survives_an_unbuildable_prompt() -> None:
    from unittest.mock import patch

    from openbrowse.agent.runner import _captcha_corrected_system_prompt

    llm = types.SimpleNamespace(model="claude-sonnet-5")
    with patch(
        "browser_use.agent.prompts.SystemPrompt", side_effect=RuntimeError("gone")
    ):
        corrected, hits = _captcha_corrected_system_prompt(
            llm, 8, solving_available=True
        )

    assert corrected is None
    assert hits == 0


def test_a_failed_run_does_not_paste_its_result_into_the_session_row() -> None:
    """The completion summary is copied to sessions.last_step_summary, which the
    sessions list renders as a one-line headline for every row."""
    from openbrowse.agent.runner import _completion_summary

    summary = _completion_summary(
        is_successful=False,
        is_done=True,
        raw_success=False,
        schema_valid=True,
        stopped=False,
        done_text="x" * 40_000,
        recovered_errors=0,
    )

    assert summary.startswith("Task failed: ")
    assert len(summary) < 200


def _fake_history(*, is_done: bool, final_result: str = ""):
    return types.SimpleNamespace(
        is_done=lambda: is_done,
        final_result=lambda: final_result,
    )


def test_gated_done_output_empty_when_run_never_reached_done():
    history = _fake_history(is_done=False, final_result="Searched Bing for 'X'")
    assert _gated_done_output(history) == ""


def test_gated_done_output_returns_final_result_when_done():
    history = _fake_history(is_done=True, final_result="the extracted answer")
    assert _gated_done_output(history) == "the extracted answer"


def test_completion_summary_success_notes_recovered_errors():
    summary = _completion_summary(
        is_successful=True,
        is_done=True,
        raw_success=True,
        schema_valid=True,
        stopped=False,
        done_text="all good",
        recovered_errors=2,
    )
    assert summary == "Task completed successfully (recovered from 2 transient errors)"


def test_completion_summary_agent_reported_failure_surfaces_done_text():
    summary = _completion_summary(
        is_successful=False,
        is_done=True,
        raw_success=False,
        schema_valid=True,
        stopped=False,
        done_text="Could not find the requested item",
        recovered_errors=0,
    )
    assert summary == "Task failed: Could not find the requested item"


def test_completion_summary_agent_reported_failure_without_done_text():
    summary = _completion_summary(
        is_successful=False,
        is_done=True,
        raw_success=False,
        schema_valid=True,
        stopped=False,
        done_text="",
        recovered_errors=0,
    )
    assert summary == "Task failed"


def test_completion_summary_stopped_before_done():
    summary = _completion_summary(
        is_successful=False,
        is_done=False,
        raw_success=False,
        schema_valid=True,
        stopped=True,
        done_text="",
        recovered_errors=0,
    )
    assert summary == "Task failed: stopped before the goal was reached"


def test_completion_summary_ran_out_of_steps():
    summary = _completion_summary(
        is_successful=False,
        is_done=False,
        raw_success=False,
        schema_valid=True,
        stopped=False,
        done_text="",
        recovered_errors=0,
    )
    assert summary == "Task failed: ran out of steps before the goal was reached"


def test_completion_summary_schema_mismatch():
    summary = _completion_summary(
        is_successful=False,
        is_done=True,
        raw_success=True,
        schema_valid=False,
        stopped=False,
        done_text="the raw text",
        recovered_errors=0,
    )
    assert summary == "Task finished but the result did not match the requested schema"


def test_on_step_end_reports_stop_not_timeout_when_agent_was_stopped():
    import inspect

    from openbrowse.agent import runner as runner_mod

    src = inspect.getsource(runner_mod.run_agent_session)
    assert "Cancelled by stop request" in src
    assert "Step timed out and was cancelled before completing" in src
    assert 'getattr(agent_instance.state, "stopped", False)' in src


def test_the_no_solver_extension_offers_no_action_that_is_not_there() -> None:
    from openbrowse.agent.runner import _CAPTCHA_EXTENSION, _CAPTCHA_UNAVAILABLE_EXTENSION

    assert "solve_captcha" in _CAPTCHA_EXTENSION
    assert "solve_captcha" not in _CAPTCHA_UNAVAILABLE_EXTENSION
    assert "none can be solved in this session" in _CAPTCHA_UNAVAILABLE_EXTENSION


def test_solver_instructions_cover_interactive_puzzles_before_manual_input() -> None:
    from openbrowse.agent.captcha.tools import _SOLVE_DESCRIPTION
    from openbrowse.agent.runner import _CAPTCHA_EXTENSION

    for text in (_SOLVE_DESCRIPTION, _CAPTCHA_EXTENSION):
        assert "authorised" in text
        assert "slider" in text
        assert "image grid" in text
        assert "before" in text
    assert "never click tiles or drag" in _SOLVE_DESCRIPTION


def test_every_stale_captcha_claim_has_a_replacement_for_both_modes() -> None:
    """The three tables are zipped, and zip would silently drop the tail of any
    claim left without a replacement."""
    from openbrowse.agent.runner import (
        _SOLVING_REPLACEMENTS,
        _STALE_CAPTCHA_CLAIMS,
        _UNSOLVABLE_REPLACEMENTS,
    )

    assert len(_SOLVING_REPLACEMENTS) == len(_STALE_CAPTCHA_CLAIMS)
    assert len(_UNSOLVABLE_REPLACEMENTS) == len(_STALE_CAPTCHA_CLAIMS)


_SALVAGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items", "indexPageUrl"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "url"],
                "properties": {
                    "title": {"type": "string"},
                    "url": {"type": "string"},
                },
            },
        },
        "indexPageUrl": {"type": "string"},
    },
}


def _salvage_parts(*, complete: bool):
    from openbrowse.agent.output_store import OutputStore
    from openbrowse.agent.schema import json_schema_to_pydantic

    model = json_schema_to_pydantic(_SALVAGE_SCHEMA, "TaskOutput")
    store = OutputStore(model)
    store.add_item({"title": "Engineer", "url": "https://example.com/1"})
    if complete:
        store.set_field("indexPageUrl", "https://example.com/jobs")
    return store, model


def _agent_with_result(text: str | None):
    file = types.SimpleNamespace(read=lambda: text)
    fs = types.SimpleNamespace(get_file=lambda name: file if text is not None else None)
    return types.SimpleNamespace(file_system=fs)


def test_budget_salvage_keeps_a_complete_store_as_a_success():
    from openbrowse.agent.runner import _budget_salvage

    store, model = _salvage_parts(complete=True)
    output, is_successful = _budget_salvage(_agent_with_result(None), store, model)

    assert is_successful is True
    assert json.loads(output)["items"][0]["title"] == "Engineer"


def test_budget_salvage_keeps_a_store_missing_a_required_field_but_calls_it_a_failure():
    """A missing required field is not the requested shape, so nothing was
    delivered — the partial answer is still kept for the caller to look at."""
    from openbrowse.agent.runner import _budget_salvage

    store, model = _salvage_parts(complete=False)
    output, is_successful = _budget_salvage(_agent_with_result(None), store, model)

    assert is_successful is False
    assert json.loads(output)["items"][0]["url"] == "https://example.com/1"


def test_budget_salvage_falls_back_to_result_json_when_the_store_is_empty():
    from openbrowse.agent.output_store import OutputStore
    from openbrowse.agent.runner import _budget_salvage
    from openbrowse.agent.schema import json_schema_to_pydantic

    model = json_schema_to_pydantic(_SALVAGE_SCHEMA, "TaskOutput")
    empty = OutputStore(model)
    text = json.dumps({"items": [], "indexPageUrl": "https://example.com/jobs"})

    output, is_successful = _budget_salvage(_agent_with_result(text), empty, model)

    assert output == text
    assert is_successful is True


def test_budget_salvage_reports_nothing_when_there_is_nothing_to_keep():
    from openbrowse.agent.output_store import OutputStore
    from openbrowse.agent.runner import _budget_salvage
    from openbrowse.agent.schema import json_schema_to_pydantic

    model = json_schema_to_pydantic(_SALVAGE_SCHEMA, "TaskOutput")
    empty = OutputStore(model)

    assert _budget_salvage(_agent_with_result(None), empty, model) == ("", False)


def test_budget_salvage_never_claims_success_without_a_schema():
    """With no schema there is no contract to have delivered, so a run cut short
    by its cap cannot claim it met one."""
    from openbrowse.agent.runner import _budget_salvage

    output, is_successful = _budget_salvage(_agent_with_result("some prose"), None, None)

    assert output == "some prose"
    assert is_successful is False


async def test_live_reasoning_stream_clips_where_the_persisted_row_clips(monkeypatch):
    """A live card longer than the row that replaces it would visibly shrink at
    handoff, so both clip at the same character.
    """
    import openbrowse.agent.runner as runner_mod
    from openbrowse.agent.runner import _REASONING_MAX_CHARS

    llm = _responses_llm(monkeypatch, "high")
    llm._activity_session = "sess-cap"
    pushes: list[str] = []
    monkeypatch.setattr(
        runner_mod,
        "set_activity",
        lambda sid, label, step=None, spin=False, stream=None, seconds=None, kind=None: (
            pushes.append(stream) if stream is not None else None
        ),
    )

    chunk = "reasoning about the page " * 40
    chunks = [chunk] * 16
    whole = "".join(chunks)
    assert len(whole) > _REASONING_MAX_CHARS * 2, "the fixture must outgrow the cap"
    final = _fake_response(reasoning_summary=whole)

    class FakeStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def __aiter__(self):
            self._it = iter(chunks)
            return self

        async def __anext__(self):
            try:
                delta = next(self._it)
            except StopIteration:
                raise StopAsyncIteration
            await asyncio.sleep(0.2)
            return types.SimpleNamespace(
                type="response.reasoning_summary_text.delta", delta=delta
            )

        async def get_final_response(self):
            return final

    class FakeStreamHost:
        def stream(self, **kwargs):
            return FakeStream()

    monkeypatch.setattr(
        type(llm),
        "get_client",
        lambda self: types.SimpleNamespace(responses=FakeStreamHost()),
    )

    await llm.ainvoke(_messages())

    settled = " ".join(whole.split())[:_REASONING_MAX_CHARS]
    assert pushes, "reasoning must reach the feed"
    for push in pushes:
        assert len(push) <= _REASONING_MAX_CHARS, "a live push outgrew the persisted row"
        assert settled.startswith(push), "the live card must be a head slice, never a tail"
    assert pushes[-1] == settled, "the last live card must match the row that replaces it"


async def test_thinking_block_announces_itself_before_any_delta_arrives(monkeypatch):
    """Adaptive thinking can open a block then stay silent, so the feed has to
    say it is thinking on the block, not on the first token.
    """
    import openbrowse.agent.runner as runner_mod
    from openbrowse.agent.runner import _REASONING_LABEL, _RepairingChatAnthropic

    llm = _RepairingChatAnthropic(model="claude-sonnet-5", api_key="k")
    llm._activity_session = "sess-silent"
    pushes: list[dict] = []
    monkeypatch.setattr(
        runner_mod,
        "set_activity",
        lambda sid, label, step=None, spin=False, stream=None, seconds=None, kind=None: pushes.append(
            {"label": label, "spin": spin, "stream": stream}
        ),
    )

    events = [
        types.SimpleNamespace(
            type="content_block_start",
            content_block=types.SimpleNamespace(type="thinking"),
        )
    ]

    class FakeStream:
        def __aiter__(self):
            self._it = iter(events)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration:
                raise StopAsyncIteration

        async def get_final_message(self):
            return "final"

    assert await llm._drain_stream(FakeStream()) == "final"
    assert pushes == [{"label": _REASONING_LABEL, "spin": True, "stream": None}]


def test_the_live_reasoning_label_carries_no_emoji():
    """The live surface shows a shimmering label and a timer; an emoji standing
    in for a spinner is what that surface replaced.
    """
    from openbrowse.agent.runner import _REASONING_LABEL

    assert _REASONING_LABEL == "Thinking"
    assert not any(ord(c) > 0x2000 for c in _REASONING_LABEL)


async def test_reasoning_row_records_how_long_the_thought_took(monkeypatch):
    """The live surface says "Thought for 4.2s"; reopening the session later
    should say the same thing, so the elapsed time rides on the stored row.
    """
    import openbrowse.agent.runner as runner_mod

    llm = _responses_llm(monkeypatch, "high")
    llm._activity_session = "sess-duration"
    pushes: list[dict] = []
    monkeypatch.setattr(
        runner_mod,
        "set_activity",
        lambda sid, label, step=None, spin=False, stream=None, seconds=None, kind=None: pushes.append(
            {"label": label, "stream": stream, "seconds": seconds}
        ),
    )

    chunks = ["weighing the ", "options on this page "] * 3
    final = _fake_response(reasoning_summary="".join(chunks))

    class FakeStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def __aiter__(self):
            self._it = iter(chunks)
            return self

        async def __anext__(self):
            try:
                delta = next(self._it)
            except StopIteration:
                raise StopAsyncIteration
            await asyncio.sleep(0.05)
            return types.SimpleNamespace(
                type="response.reasoning_summary_text.delta", delta=delta
            )

        async def get_final_response(self):
            return final

    class FakeResponses:
        def stream(self, **kwargs):
            return FakeStream()

    monkeypatch.setattr(
        type(llm), "get_client", lambda self: types.SimpleNamespace(responses=FakeResponses())
    )

    await llm.ainvoke(_messages())

    assert llm._last_reasoning_seconds is not None, "the thought was never timed"
    assert llm._last_reasoning_seconds > 0
    settle = [p for p in pushes if p["seconds"] is not None]
    assert settle, "the settle push must carry the measured elapsed time"
    assert settle[-1]["seconds"] == llm._last_reasoning_seconds


async def test_thinking_declares_itself_so_only_thought_shimmers(monkeypatch):
    """The dashboard spins a phase that acts and shimmers a phase that thinks, so
    every push has to say which it is.
    """
    import openbrowse.agent.runner as runner_mod
    from openbrowse.agent.runner import _REASONING_LABEL, _RepairingChatAnthropic

    llm = _RepairingChatAnthropic(model="claude-sonnet-5", api_key="k")
    llm._activity_session = "sess-kind"
    pushes: list[dict] = []
    monkeypatch.setattr(
        runner_mod,
        "set_activity",
        lambda sid, label, step=None, spin=False, stream=None, seconds=None, kind=None: (
            pushes.append({"label": label, "spin": spin, "kind": kind})
        ),
    )

    events = [
        types.SimpleNamespace(
            type="content_block_start",
            content_block=types.SimpleNamespace(type="thinking"),
        ),
        types.SimpleNamespace(
            type="content_block_delta",
            delta=types.SimpleNamespace(type="thinking_delta", thinking="weighing it up"),
        ),
    ]

    class FakeStream:
        def __aiter__(self):
            self._it = iter(events)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration:
                raise StopAsyncIteration

        async def get_final_message(self):
            return "final"

    await llm._drain_stream(FakeStream())

    assert pushes, "thinking must reach the feed"
    for push in pushes:
        assert push["label"] == _REASONING_LABEL
        assert push["kind"] == "reasoning", f"an unmarked thought would spin: {push}"


def test_every_acting_phase_says_it_is_working():
    """A phase that acts without spin renders as a still label, which reads as a
    stalled agent rather than a busy one.
    """
    import re

    from openbrowse.agent import runner

    src = Path(runner.__file__).read_text()
    for label in ("Running actions", "Preparing next step"):
        calls = re.findall(r"set_activity\([^)]*" + re.escape(label) + r"[^)]*\)", src)
        assert calls, f"expected {label} to still be pushed"
        for call in calls:
            assert "spin=True" in call, f"{label} would render as a stalled agent: {call}"


def test_failure_info_classifies_provider_rate_limit():
    from openbrowse.agent.runner import _failure_info
    from browser_use.llm.exceptions import ModelRateLimitError

    assert _failure_info(ModelRateLimitError(message="slow down", model="x")) == (
        "provider_rate_limit",
        429,
        "error",
    )


def test_failure_info_classifies_provider_server_error():
    from openbrowse.agent.runner import _failure_info
    from browser_use.llm.exceptions import ModelProviderError

    assert _failure_info(
        ModelProviderError(message="upstream broke", status_code=503, model="x")
    ) == ("provider_server_error", 503, "error")


def test_failure_info_classifies_provider_timeout():
    from openbrowse.agent.runner import _failure_info
    from browser_use.llm.exceptions import ModelProviderError

    assert _failure_info(
        ModelProviderError(message="request timed out", model="x")
    ) == ("provider_timeout", 502, "error")


def test_failure_info_classifies_budget_and_session_timeouts():
    from openbrowse.agent.runner import BudgetExceededError, _failure_info

    assert _failure_info(BudgetExceededError("cap hit")) == (
        "budget_exceeded",
        None,
        "stopped",
    )
    assert _failure_info(TimeoutError("step timed out")) == (
        "session_timeout",
        None,
        "timed_out",
    )


def test_failure_info_falls_back_to_agent_failure():
    from openbrowse.agent.runner import _failure_info

    assert _failure_info(RuntimeError("boom")) == ("agent_failure", None, "error")


def test_failure_info_preserves_provider_connection_errors():
    from openbrowse.agent.runner import _failure_info
    from browser_use.llm.exceptions import ModelProviderError
    from openai import APIConnectionError

    request = httpx.Request("GET", "https://api.openai.com/v1/responses")
    try:
        raise APIConnectionError(request=request)
    except APIConnectionError as cause:
        try:
            raise ModelProviderError(message=str(cause), model="gpt-5.6-terra") from cause
        except ModelProviderError as wrapped:
            assert _failure_info(wrapped) == (
                "provider_connection_error",
                None,
                "error",
            )


async def test_llm_setup_failure_records_agent_failure(runner_db, monkeypatch):
    from openbrowse.agent import runner
    from openbrowse.db import crud

    session = await crud.create_session(
        task="a task",
        output_schema={"type": "object"},
        max_cost_usd=2,
    )

    def _boom(*_args, **_kwargs):
        raise ValueError("OPENAI_API_KEY is required")

    monkeypatch.setattr(runner, "_build_llm", _boom)

    await runner.run_agent_session(session["id"])

    stored = await crud.get_session(session["id"])
    assert stored["status"] == "error"
    assert stored["failure_kind"] == "agent_failure"
    assert stored["failure_status_code"] is None


def test_recommended_efforts_match_the_readme_that_claims_to_define_them():
    """This table decides what an omitted reasoningEffort actually runs at, and
    its comment says it mirrors the README. Nothing checked that, and it drifted:
    opus-5 sat at none while the benchmark table it cites showed medium winning
    on steps, time, tokens and cost alike."""
    import pathlib
    import re

    from openbrowse.agent.runner import _RECOMMENDED_EFFORT

    readme = (pathlib.Path(__file__).resolve().parent.parent / "README.md").read_text()
    section = readme.split("### Recommended models", 1)[1].split("\n## ", 1)[0]
    published = {
        model: effort
        for model, effort in re.findall(
            r'`([a-z0-9.\-]+) \{ "reasoningEffort": "([a-z]+)" \}`', section
        )
    }

    assert published, "could not parse any recommendation out of the README"
    assert published == _RECOMMENDED_EFFORT, (
        f"README publishes {published}, code applies {_RECOMMENDED_EFFORT}"
    )


def test_begin_extension_names_the_url_instead_of_recalling_it() -> None:
    from openbrowse.agent import runner as runner_mod

    named = runner_mod._begin_extension("https://www.arize.com")
    assert "https://www.arize.com" in named
    assert "recall" not in named
    assert runner_mod._begin_extension(None) == runner_mod._BEGIN_EXTENSION
    assert runner_mod._begin_extension("") == runner_mod._BEGIN_EXTENSION


async def test_teardown_survives_a_cancel_landing_inside_it():
    from openbrowse.agent.runner import _run_to_completion

    released = asyncio.Event()

    async def teardown() -> None:
        await asyncio.sleep(0.05)
        released.set()

    async def worker() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await _run_to_completion(teardown(), "test teardown")
            raise

    task = asyncio.create_task(worker())
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert released.is_set()


def test_a_full_host_reports_as_transient_not_as_a_session_failure():
    from openbrowse.agent.runner import _failure_info
    from openbrowse.browser.factory import NoDisplayCapacityError

    kind, status_code, status = _failure_info(NoDisplayCapacityError("host full"))
    assert (kind, status_code, status) == ("no_display_capacity", 503, "timed_out")


def test_review_message_points_a_store_run_at_the_store_tools() -> None:
    from openbrowse.agent.runner import _review_message

    with_store = _review_message("event.url is wrong", 2, uses_store=True)
    assert "set_field, update_item or update_items" in with_store
    assert "changes nothing that is delivered" in with_store
    assert "set_field" not in _review_message("event.url is wrong", 2)


def test_streamed_fallback_keeps_the_per_attempt_billing_record(monkeypatch):
    _, llm, _ = _fallback_llm(monkeypatch)
    iterations = [{"type": "fallback_message", "model": "claude-opus-5", "output_tokens": 3}]
    final = types.SimpleNamespace(usage=types.SimpleNamespace(output_tokens=3))

    class _Stream:
        def __aiter__(self):
            async def gen():
                yield types.SimpleNamespace(type="message_start")
                yield types.SimpleNamespace(
                    type="message_delta",
                    usage=types.SimpleNamespace(iterations=iterations),
                )

            return gen()

        async def get_final_message(self):
            return final

    got = asyncio.run(llm._drain_stream(_Stream()))
    assert got.usage.iterations == iterations


def test_failed_fallback_lookup_is_retried_once_the_short_ttl_lapses(monkeypatch):
    runner, llm, calls = _fallback_llm(monkeypatch, allowed=())
    clock = [1000.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    asyncio.run(llm._arm_fallbacks())
    asyncio.run(llm._arm_fallbacks())
    assert calls == ["claude-opus-5-5"]
    clock[0] += runner._ALLOWED_FALLBACKS_RETRY_S + 1
    asyncio.run(llm._arm_fallbacks())
    assert calls == ["claude-opus-5-5", "claude-opus-5-5"]


def test_a_whole_model_call_gets_more_time_at_higher_effort():
    from openbrowse.agent.runner import llm_call_timeout

    assert [llm_call_timeout(e) for e in ("none", "default", "low", "medium")] == [180] * 4
    assert llm_call_timeout("high") == 300
    assert llm_call_timeout("max") == 480
    assert llm_call_timeout(None) == 180


def test_a_step_always_outlasts_its_model_call_and_a_capped_sandbox_script():
    from openbrowse.agent.runner import _SANDBOX_CAP_S, llm_call_timeout, step_timeout

    for effort in ("none", "medium", "high", "max", None):
        assert step_timeout(effort) > llm_call_timeout(effort) + _SANDBOX_CAP_S


def test_an_anthropic_call_at_high_effort_is_not_cut_at_three_minutes(monkeypatch):
    import openbrowse.agent.runner as runner

    monkeypatch.setattr(runner, "settings", _fake_settings(anthropic="sk-ant"))
    _, _, llm = runner._build_llm("claude-opus-5-5", "high")
    assert llm.timeout == 300


async def test_a_refusal_is_reported_as_a_refusal_not_a_parse_failure(monkeypatch):
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str

    llm = _responses_llm(monkeypatch, "max")
    response = _fake_response(output_text="")
    response.output = [
        types.SimpleNamespace(
            type="message",
            content=[types.SimpleNamespace(type="refusal", refusal="I can't help with that.")],
        )
    ]
    _patch_client(monkeypatch, llm, response)
    with pytest.raises(Exception) as caught:
        await llm.ainvoke(_messages(), output_format=Out)
    assert "declined this step: I can't help with that." in str(caught.value)


async def test_an_empty_reply_says_what_came_back_instead(monkeypatch):
    from pydantic import BaseModel

    class Out(BaseModel):
        answer: str

    llm = _responses_llm(monkeypatch, "max")
    response = _fake_response(output_text="", status="incomplete", incomplete_reason="content_filter")
    response.output = [types.SimpleNamespace(type="reasoning", summary=[])]
    _patch_client(monkeypatch, llm, response)
    with pytest.raises(Exception) as caught:
        await llm.ainvoke(_messages(), output_format=Out)
    message = str(caught.value)
    assert "returned no answer text" in message
    assert "reason=content_filter" in message and "output=reasoning" in message


async def test_openai_cache_writes_reach_the_cost(monkeypatch):
    llm = _responses_llm(monkeypatch, "medium")
    response = _fake_response()
    response.usage.input_tokens_details.cache_write_tokens = 30
    _patch_client(monkeypatch, llm, response)
    result = await llm.ainvoke(_messages())
    assert result.usage.prompt_cache_creation_tokens == 30


async def test_overlapping_truncated_replies_restore_the_original_limits(monkeypatch):
    from browser_use import ChatAnthropic
    from browser_use.llm.exceptions import ModelOutputTruncatedError

    from openbrowse.agent import runner

    llm = runner._RepairingChatAnthropic(model="claude-sonnet-5", api_key="k", max_tokens=16384)
    limits = (llm.max_tokens, llm.timeout)
    seen = []

    async def fake(self, messages, output_format=None, **_):
        if messages not in seen:
            seen.append(messages)
            raise ModelOutputTruncatedError(message="cut", model="claude-sonnet-5")
        assert self.max_tokens == 64000 and self._force_stream
        await asyncio.sleep(messages[0])
        assert self.max_tokens == 64000 and self._force_stream
        return "ok"

    monkeypatch.setattr(ChatAnthropic, "ainvoke", fake)
    assert await asyncio.gather(llm.ainvoke([0.01]), llm.ainvoke([0.05])) == ["ok", "ok"]
    assert (llm.max_tokens, llm.timeout) == limits
    assert not llm._force_stream


async def test_a_stalled_fallback_lookup_gives_up_and_is_remembered(monkeypatch):
    from openbrowse.agent import runner

    monkeypatch.setattr(runner, "_ALLOWED_FALLBACKS_LOOKUP_S", 0.01)
    monkeypatch.setattr(runner, "_ALLOWED_FALLBACKS", {})
    calls = []

    async def retrieve(model_id, betas):
        calls.append(model_id)
        await asyncio.sleep(5)

    client = types.SimpleNamespace(
        beta=types.SimpleNamespace(models=types.SimpleNamespace(retrieve=retrieve))
    )
    assert await runner._allowed_fallbacks(client, "claude-opus-5-6") == ()
    assert await runner._allowed_fallbacks(client, "claude-opus-5-6") == ()
    assert calls == ["claude-opus-5-6"]


class _History:
    def __init__(self):
        self.entries = []

    def add_usage(self, model, usage):
        self.entries.append((model, usage))


def _counted(llm):
    from openbrowse.agent.runner import _UsageSink

    history = _History()
    llm._usage_sink = _UsageSink()
    llm._usage_sink.attach(history)
    return history.entries


async def test_a_truncated_openai_reply_is_still_counted(monkeypatch):
    from browser_use.llm.exceptions import ModelOutputTruncatedError

    llm = _responses_llm(monkeypatch, "medium")
    _patch_client(
        monkeypatch, llm, _fake_response(status="incomplete", incomplete_reason="max_output_tokens")
    )
    counted = _counted(llm)
    with pytest.raises(ModelOutputTruncatedError):
        await llm.ainvoke(_messages())
    assert [(m, u.completion_tokens) for m, u in counted] == [(llm.model, 20)]


async def test_a_returned_openai_reply_is_left_for_browser_use_to_count(monkeypatch):
    llm = _responses_llm(monkeypatch, "medium")
    _patch_client(monkeypatch, llm, _fake_response())
    counted = _counted(llm)
    assert (await llm.ainvoke(_messages())).usage.completion_tokens == 20
    assert counted == []


class _Answer(BaseModel):
    text: str


def _anthropic_reply(text, output_tokens, stop_reason="tool_use", category=None):
    from anthropic.types import Message

    return Message.model_construct(
        id="m",
        type="message",
        role="assistant",
        model="claude-opus-5",
        content=[types.SimpleNamespace(type="tool_use", id="t", name="_Answer", input=text)],
        stop_reason=stop_reason,
        stop_details=types.SimpleNamespace(category=category),
        usage=types.SimpleNamespace(
            input_tokens=100,
            output_tokens=output_tokens,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            cache_creation=None,
            iterations=None,
            inference_geo=None,
            speed=None,
        ),
    )


def _anthropic_llm(monkeypatch, replies):
    from browser_use import ChatAnthropic

    from openbrowse.agent import runner

    llm = runner._RepairingChatAnthropic(model="claude-opus-5", api_key="k", max_tokens=8192)
    queue = list(replies)

    async def next_reply(self, **_):
        return queue.pop(0)

    async def no_fallbacks(self):
        return None

    monkeypatch.setattr(ChatAnthropic, "_create_message", next_reply)
    monkeypatch.setattr(runner._RepairingChatAnthropic, "_stream_message", next_reply)
    monkeypatch.setattr(runner._RepairingChatAnthropic, "_arm_fallbacks", no_fallbacks)
    return llm


async def test_a_truncated_claude_reply_is_counted_beside_its_retry(monkeypatch):
    llm = _anthropic_llm(
        monkeypatch, [_anthropic_reply({}, 8192, "max_tokens"), _anthropic_reply({"text": "whole"}, 30)]
    )
    counted = _counted(llm)
    result = await llm.ainvoke(_messages(), _Answer)
    assert result.completion.text == "whole" and result.usage.completion_tokens == 30
    assert [u.completion_tokens for _, u in counted] == [8192]


@pytest.mark.parametrize(("category", "usd"), [("cyber", 0.0), ("bio", 0.0005)])
async def test_a_refused_claude_step_is_counted_at_what_it_was_billed(monkeypatch, category, usd):
    from browser_use.llm.exceptions import ModelProviderError

    from openbrowse.agent import cost

    llm = _anthropic_llm(monkeypatch, [_anthropic_reply({}, 0, "refusal", category)])
    counted = _counted(llm)
    with pytest.raises(ModelProviderError):
        await llm.ainvoke(_messages())
    assert [round(cost.usage_cost(m, u), 6) for m, u in counted] == [usd]


async def test_overlapping_calls_keep_their_unreturned_replies_apart(monkeypatch):
    from openbrowse.agent import runner

    history = _History()
    sink = runner._UsageSink()
    sink.attach(history)
    llm = types.SimpleNamespace(model="m", _usage_sink=sink)

    async def call(replies, fails):
        with runner._counting_unreturned_replies(llm):
            for r in replies:
                runner._note_reply(r)
                await asyncio.sleep(0)
            if fails:
                raise TimeoutError

    await asyncio.gather(call([1, 2], False), call([3, 4], True), return_exceptions=True)
    assert sorted(u for _, u in history.entries) == [1, 3, 4]


async def test_the_goal_call_made_before_the_agent_exists_is_counted(monkeypatch):
    from openbrowse.agent import runner

    llm = _responses_llm(monkeypatch, "medium")
    _patch_client(monkeypatch, llm, _fake_response())
    llm._usage_sink = runner._UsageSink()
    assert await runner._derive_north_star(llm, "Find the price.") == "ok"
    history = _History()
    llm._usage_sink.attach(history)
    assert [u.completion_tokens for _, u in history.entries] == [20]


def test_claude_models_that_always_reason_have_no_thinking_field():
    from openbrowse.agent import runner

    for model in _ALWAYS_THINKING_CLAUDE:
        assert runner._wants_thinking_field(model) is False, model
    for model in ("claude-sonnet-5", "claude-haiku-5-5", "claude-opus-5", "gpt-6.2-sol", "gpt-5.6-terra"):
        assert runner._wants_thinking_field(model) is True, model


def test_corrections_never_ask_for_a_field_some_models_do_not_have():
    from openbrowse.agent import runner

    assert "thinking" not in runner._MISSING_ACTION_CORRECTION + runner._MISSING_ACTION_FINAL
