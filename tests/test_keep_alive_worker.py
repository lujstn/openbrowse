"""Tests for the keep-alive worker: one agent, one browser, many turns."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from openbrowse.agent import live
from openbrowse.agent import runner as runner_mod
from openbrowse.config import settings
from openbrowse.db import crud
from openbrowse.db.models import init_db


class _FakeHistory:
    def __init__(self, steps: list, answer: str, errors: list) -> None:
        self.history = steps
        self._answer = answer
        self._errors = errors

    def final_result(self) -> str:
        return self._answer

    def is_done(self) -> bool:
        return True

    def is_successful(self) -> bool:
        return True

    def errors(self) -> list:
        return self._errors


class _FakeAgent:
    """Stands in for browser-use's Agent: remembers every task it was given."""

    instances: list["_FakeAgent"] = []
    captcha_sink: list | None = None
    # opt-in, because the real hook writes cost to the row and can end the turn
    call_step_hook: bool = False

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.task = kwargs["task"]
        self.tasks = [kwargs["task"]]
        self.file_system = None
        self.token_cost_service = SimpleNamespace(usage_history=[])
        self.history = SimpleNamespace(history=[])
        self.state = SimpleNamespace(stopped=False)
        self.errors: list = []
        self.runs = 0
        self.step_caps: list[int] = []
        self.sink_at_start: list[list] = []
        _FakeAgent.instances.append(self)

    def add_new_task(self, text: str) -> None:
        self.task = text
        self.tasks.append(text)

    def stop(self) -> None:
        return None

    async def run(self, max_steps=500, on_step_start=None, on_step_end=None):
        self.runs += 1
        self.step_caps.append(max_steps)
        sink = _FakeAgent.captcha_sink
        if sink is not None:
            self.sink_at_start.append(list(sink))
            if self.runs == 1:
                sink.append(0.01)
        self.history.history.append(
            SimpleNamespace(
                result=[
                    SimpleNamespace(
                        judgement=None,
                        error=None,
                        extracted_content=None,
                        long_term_memory=None,
                        is_done=False,
                        attachments=None,
                    )
                ],
                model_output=None,
            )
        )
        self.errors.append("boom" if self.runs == 1 else None)
        if _FakeAgent.call_step_hook and on_step_end is not None:
            await on_step_end(self)
        return _FakeHistory(self.history.history, f"answer {self.runs}", list(self.errors))


class _FakeBrowserSession:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.browser_profile = SimpleNamespace(keep_alive=False)
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True


@pytest.fixture(autouse=True)
async def worker_env(tmp_path, monkeypatch):
    test_settings = replace(
        settings,
        db_path=tmp_path / "test.db",
        data_dir=tmp_path / "data",
        profiles_dir=tmp_path / "data" / "profiles",
    )
    monkeypatch.setattr("openbrowse.config.settings", test_settings)
    monkeypatch.setattr("openbrowse.db.models.settings", test_settings)
    monkeypatch.setattr(runner_mod, "settings", test_settings)
    (tmp_path / "data" / "profiles").mkdir(parents=True)
    await init_db()

    _FakeAgent.instances.clear()
    _FakeAgent.captcha_sink = None
    _FakeAgent.call_step_hook = False
    slot = SimpleNamespace(display_num=10, novnc_port=6080, vnc_port=5910, cdp_port=9222)

    async def _allocate():
        return slot

    async def _noop(*args, **kwargs):
        return None

    async def _launch(_slot):
        return "ws://cdp"

    monkeypatch.setattr(
        runner_mod,
        "display_manager",
        SimpleNamespace(allocate=_allocate, release=_noop),
    )
    monkeypatch.setattr(runner_mod, "launch_chrome", _launch)
    monkeypatch.setattr(runner_mod, "stop_chrome", _noop)
    monkeypatch.setattr(runner_mod, "BrowserSession", _FakeBrowserSession)
    monkeypatch.setattr(runner_mod, "Agent", _FakeAgent)
    monkeypatch.setattr(runner_mod, "_install_lean_state", lambda *a, **k: None)
    monkeypatch.setattr(runner_mod, "_north_star_preflight", lambda *a, **k: None)
    monkeypatch.setattr(runner_mod, "TabManager", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(
        runner_mod,
        "Tools",
        lambda *a, **k: SimpleNamespace(
            registry=SimpleNamespace(registry=SimpleNamespace(actions={}))
        ),
    )
    monkeypatch.setattr(runner_mod, "CodeStreamObserver", lambda *a, **k: SimpleNamespace())

    async def _bridge(*args, **kwargs):
        return None

    monkeypatch.setattr(runner_mod, "install_captcha_bridge", _bridge)
    for name in (
        "register_fetch_tool",
        "register_code_tools",
        "register_paged_read_file",
        "register_clipboard_tools",
        "register_tab_tools",
        "register_output_store_tools",
        "register_completeness_gate",
        "register_output_guard_overrides",
        "register_search_page_flow",
    ):
        monkeypatch.setattr(runner_mod, name, lambda *a, **k: None)

    def _capture_captcha_sink(tools, cost_sink=None, progress=None):
        _FakeAgent.captcha_sink = cost_sink

    monkeypatch.setattr(runner_mod, "register_captcha_tools", _capture_captcha_sink)
    monkeypatch.setattr(
        runner_mod.system_metrics, "mark_baseline", lambda: ("ok", {"load1": 0, "cores": 4})
    )
    monkeypatch.setattr(
        runner_mod, "_build_llm", lambda model, effort: ("anthropic", "claude-sonnet-5", SimpleNamespace())
    )
    yield test_settings
    live._live.clear()


async def _wait_for(predicate, timeout: float = 3.0):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


async def _wait_for_status(session_id: str, want: str, timeout: float = 3.0) -> bool:
    """The row only turns 'idle' once the worker has parked, so waiting on the
    parked flag and reading the row in the same breath is a race a loaded runner
    loses. Wait for the thing actually being asserted."""
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        row = await crud.get_session(session_id)
        if row and row["status"] == want:
            return True
        await asyncio.sleep(0.01)
    return False


async def _summaries(session_id: str) -> list[str]:
    messages, _ = await crud.list_messages(session_id, limit=200)
    return [m["summary"] for m in messages]


async def _types(session_id: str) -> list[str]:
    messages, _ = await crud.list_messages(session_id, limit=200)
    return [m["type"] for m in messages]


async def test_follow_up_continues_the_same_agent_and_browser():
    session = await crud.create_session(task="Summarise the news", keep_alive=True)
    sid = session["id"]
    worker = asyncio.create_task(runner_mod.run_agent_session(sid))

    assert await _wait_for(lambda: live.is_parked(sid))
    assert await _wait_for_status(sid, "idle")
    first = await crud.get_session(sid)
    assert first["output"] == "answer 1"
    assert (await _types(sid)).count("planning") == 1

    assert live.deliver(sid, "Is he really PM?") == live.DELIVERED
    assert await _wait_for(lambda: len(_FakeAgent.instances[0].tasks) > 1)
    assert await _wait_for(lambda: live.is_parked(sid))

    # one agent, one browser, both turns
    assert len(_FakeAgent.instances) == 1
    agent = _FakeAgent.instances[0]
    assert agent.runs == 2
    assert "Is he really PM?" in agent.tasks[1]
    assert "browser is exactly as you left it" in agent.tasks[1]
    # each turn gets its own step allowance on top of what the session has spent
    assert agent.step_caps == [runner_mod._TURN_STEP_BUDGET, runner_mod._TURN_STEP_BUDGET + 1]
    assert (await _types(sid)).count("planning") == 1

    assert await _wait_for_status(sid, "idle")
    second = await crud.get_session(sid)
    assert second["output"] == "answer 2"
    assert second["title"] == "Summarise the news"

    await live.request_release(sid, "Stopped by test")
    await asyncio.wait_for(worker, timeout=3)
    assert (await crud.get_session(sid))["status"] == "stopped"
    assert "Stopped by test" in await _summaries(sid)


async def test_a_turn_is_not_blamed_for_the_previous_turns_errors():
    session = await crud.create_session(task="Summarise the news", keep_alive=True)
    sid = session["id"]
    worker = asyncio.create_task(runner_mod.run_agent_session(sid))

    assert await _wait_for(lambda: live.is_parked(sid))
    assert any("recovered from 1 transient error" in s for s in await _summaries(sid))

    live.deliver(sid, "and the second one?")
    assert await _wait_for(lambda: _FakeAgent.instances[0].runs == 2)
    assert await _wait_for(lambda: live.is_parked(sid))

    completions = [
        m["summary"]
        for m in (await crud.list_messages(sid, limit=200))[0]
        if m["type"] == "completion"
    ]
    assert completions[0] == "Task completed successfully (recovered from 1 transient error)"
    assert completions[1] == "Task completed successfully"

    await live.request_release(sid, "done")
    await asyncio.wait_for(worker, timeout=3)


async def test_a_plain_session_still_ends_after_one_task():
    session = await crud.create_session(task="Summarise the news", keep_alive=False)
    sid = session["id"]

    await asyncio.wait_for(runner_mod.run_agent_session(sid), timeout=3)

    final = await crud.get_session(sid)
    assert final["status"] == "stopped"
    assert final["output"] == "answer 1"
    assert live.is_live(sid) is False


async def test_stopping_mid_task_does_not_park_the_browser():
    session = await crud.create_session(task="Summarise the news", keep_alive=True)
    sid = session["id"]
    worker = asyncio.create_task(runner_mod.run_agent_session(sid))

    assert await _wait_for(lambda: live.is_live(sid))
    await live.request_release(sid, "Stopped from the dashboard", wait=False)
    await asyncio.wait_for(worker, timeout=3)

    assert (await crud.get_session(sid))["status"] == "stopped"
    assert live.is_live(sid) is False



async def test_wait_for_followup_returns_the_message():
    entry = live.register("s1", SimpleNamespace())
    entry.inbox.put_nowait("next thing")

    assert await runner_mod._wait_for_followup(entry, 0) == "next thing"


async def test_wait_for_followup_gives_up_when_released():
    entry = live.register("s1", SimpleNamespace())
    entry.release.set()

    assert await runner_mod._wait_for_followup(entry, 0) is None


async def test_wait_for_followup_keeps_a_message_that_raced_the_release():
    entry = live.register("s1", SimpleNamespace())
    entry.inbox.put_nowait("next thing")
    entry.release.set()

    assert await runner_mod._wait_for_followup(entry, 0) is None
    assert entry.inbox.get_nowait() == "next thing"


async def test_prepare_task_frames_a_follow_up_for_the_agent():
    session = await crud.create_session(task="t", keep_alive=True)
    clipboard: dict = {}
    review_state = {"round": 2, "snapshot": "old"}

    prompt = await runner_mod._prepare_task(
        session_id=session["id"],
        task="Is he really PM?",
        url_text="Is he really PM?",
        clipboard=clipboard,
        review_state=review_state,
        preflight=None,
        output_schema=None,
        output_model=None,
        preamble=runner_mod._CONTINUATION_PREFIX,
    )

    assert prompt.startswith(runner_mod._CONTINUATION_PREFIX)
    assert "Is he really PM?" in prompt
    assert prompt.rstrip().endswith("GOAL: Is he really PM?")
    assert clipboard["northStar"] == "Is he really PM?"
    assert review_state == {"round": 0, "snapshot": None}


async def test_a_turn_that_never_finished_is_reported_as_a_failure():
    """The completion line has to name the real ending, and an unfinished run must
    not have its last action mistaken for the answer."""
    session = await crud.create_session(task="Summarise the news", keep_alive=False)
    agent = _FakeAgent(task="Summarise the news")
    unfinished = _FakeHistory([SimpleNamespace(result=[])], "a page I opened", [])
    unfinished.is_done = lambda: False
    unfinished.is_successful = lambda: None

    await runner_mod._finalise_task(
        session_id=session["id"],
        agent=agent,
        history=unfinished,
        llm=SimpleNamespace(),
        store=None,
        output_model=None,
        output_schema=None,
        clipboard={},
        capsolver_costs=[],
        carried={"llm": 0.0, "capsolver": 0.0, "input_tokens": 0.0, "output_tokens": 0.0},
        steps_before=0,
        final_status="stopped",
    )

    stored = await crud.get_session(session["id"])
    assert stored["is_task_successful"] == 0
    assert stored["output"] == ""
    completions = [
        m["summary"]
        for m in (await crud.list_messages(session["id"], limit=50))[0]
        if m["type"] == "completion"
    ]
    assert completions == ["Task failed: ran out of steps before the goal was reached"]


async def test_a_stopped_turn_says_it_was_stopped():
    session = await crud.create_session(task="Summarise the news", keep_alive=False)
    agent = _FakeAgent(task="Summarise the news")
    agent.state.stopped = True
    unfinished = _FakeHistory([SimpleNamespace(result=[])], "", [])
    unfinished.is_done = lambda: False
    unfinished.is_successful = lambda: None

    await runner_mod._finalise_task(
        session_id=session["id"],
        agent=agent,
        history=unfinished,
        llm=SimpleNamespace(),
        store=None,
        output_model=None,
        output_schema=None,
        clipboard={},
        capsolver_costs=[],
        carried={"llm": 0.0, "capsolver": 0.0, "input_tokens": 0.0, "output_tokens": 0.0},
        steps_before=0,
        final_status="stopped",
    )

    completions = [
        m["summary"]
        for m in (await crud.list_messages(session["id"], limit=50))[0]
        if m["type"] == "completion"
    ]
    assert completions == ["Task failed: stopped before the goal was reached"]


async def test_captcha_spend_carries_over_but_each_turn_gets_its_own_allowance():
    """The solver stops spending once its own sink passes the cap, so a turn must
    start with an empty sink while the session's bill keeps every earlier solve."""
    session = await crud.create_session(task="Summarise the news", keep_alive=True)
    sid = session["id"]
    worker = asyncio.create_task(runner_mod.run_agent_session(sid))

    assert await _wait_for(lambda: live.is_parked(sid))
    assert (await crud.get_session(sid))["capsolver_cost_usd"] == 0.01

    live.deliver(sid, "and the second one?")
    assert await _wait_for(lambda: _FakeAgent.instances[0].runs == 2)
    assert await _wait_for(lambda: live.is_parked(sid))

    agent = _FakeAgent.instances[0]
    assert agent.sink_at_start == [[], []]
    assert (await crud.get_session(sid))["capsolver_cost_usd"] == 0.01

    await live.request_release(sid, "done")
    await asyncio.wait_for(worker, timeout=3)


async def test_a_fresh_worker_continues_the_session_bill_instead_of_restarting_it():
    """A follow-up dispatched after the previous worker went away builds a new
    agent with empty counters, so the totals it writes have to include what the
    session had already spent."""
    session = await crud.create_session(task="Summarise the news", keep_alive=True)
    agent = _FakeAgent(task="Summarise the news")
    finished = _FakeHistory([SimpleNamespace(result=[])], "done", [])

    await runner_mod._finalise_task(
        session_id=session["id"],
        agent=agent,
        history=finished,
        llm=SimpleNamespace(),
        store=None,
        output_model=None,
        output_schema=None,
        clipboard={},
        capsolver_costs=[0.01],
        carried={
            "llm": 1.25,
            "capsolver": 0.03,
            "input_tokens": 100.0,
            "output_tokens": 20.0,
        },
        steps_before=0,
        final_status=None,
    )

    stored = await crud.get_session(session["id"])
    assert stored["llm_cost_usd"] == 1.25
    assert stored["capsolver_cost_usd"] == 0.04
    assert stored["total_cost_usd"] == pytest.approx(1.29)
    assert stored["total_input_tokens"] == 100
    assert stored["total_output_tokens"] == 20


async def test_a_budget_written_while_parked_binds_the_very_next_turn():
    """The per-step check closes over the budget, so a pot topped up (or pinned)
    while the worker waits has to be read as the turn is accepted, not a turn later."""
    _FakeAgent.call_step_hook = True
    session = await crud.create_session(task="Summarise the news", keep_alive=True)
    sid = session["id"]
    worker = asyncio.create_task(runner_mod.run_agent_session(sid))
    assert await _wait_for(lambda: live.is_parked(sid))

    await crud.update_session(sid, max_cost_usd=0.005)
    live.deliver(sid, "and the second one?")

    await asyncio.wait_for(worker, timeout=3)
    stored = await crud.get_session(sid)
    assert stored["status"] == "idle"
    assert any("exceeded budget" in line for line in await _summaries(sid))


async def test_a_parked_session_gives_up_after_its_idle_timeout():
    """A browser left parked holds the display slot and its memory, so a session
    nobody comes back to has to close itself rather than wait for ever."""
    entry = live.register("s1", SimpleNamespace())

    assert await runner_mod._wait_for_followup(entry, 0.05) is None


async def test_an_idle_timeout_of_zero_waits_for_ever():
    entry = live.register("s1", SimpleNamespace())

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(runner_mod._wait_for_followup(entry, 0), timeout=0.15)


async def test_the_expiry_note_says_it_was_idle_rather_than_released():
    session = await crud.create_session(task="t", keep_alive=True)
    entry = live.register(session["id"], SimpleNamespace())

    await runner_mod._record_release(session["id"], entry)

    assert "Expired: no follow-up for" in (await _summaries(session["id"]))[-1]
    assert (await crud.get_session(session["id"]))["status"] == "stopped"


async def test_budget_stop_records_its_kind_and_keeps_the_accrued_cost(monkeypatch):
    class _CappedAgent(_FakeAgent):
        async def run(self, max_steps=500, on_step_start=None, on_step_end=None):
            await crud.update_session(
                self._session_id,
                total_input_tokens=900,
                total_output_tokens=120,
                llm_cost_usd=1.9,
                capsolver_cost_usd=0.15,
                total_cost_usd=2.05,
            )
            raise runner_mod.BudgetExceededError("Cost $2.05 exceeded budget $2.00")

    session = await crud.create_session(
        task="collect the records",
        output_schema={"type": "object", "properties": {"items": {"type": "array"}}},
        max_cost_usd=2,
    )
    sid = session["id"]

    def _capped(**kwargs):
        agent = _CappedAgent(**kwargs)
        agent._session_id = sid
        return agent

    monkeypatch.setattr(runner_mod, "Agent", _capped)

    await asyncio.wait_for(runner_mod.run_agent_session(sid), timeout=3)

    stored = await crud.get_session(sid)
    assert stored["status"] == "stopped"
    assert stored["failure_kind"] == "budget_exceeded"
    assert stored["failure_status_code"] is None
    assert stored["total_cost_usd"] == 2.05
    assert stored["llm_cost_usd"] == 1.9
    assert stored["capsolver_cost_usd"] == 0.15
    assert stored["total_input_tokens"] == 900
    assert stored["total_output_tokens"] == 120
    summaries = await _summaries(sid)
    assert any("Stopped:" in s for s in summaries)


async def test_successful_turn_clears_stale_failure_classification():
    session = await crud.create_session(task="Summarise the news")
    sid = session["id"]
    await crud.update_session(
        sid, failure_kind="provider_server_error", failure_status_code=503
    )

    await asyncio.wait_for(runner_mod.run_agent_session(sid), timeout=3)

    stored = await crud.get_session(sid)
    assert stored["failure_kind"] is None
    assert stored["failure_status_code"] is None


async def test_a_profile_is_restored_before_the_agent_attaches_and_written_back_after(
    worker_env, monkeypatch
):
    import json

    from openbrowse.profiles import store, sync
    from tests.fake_chrome import FakeChrome

    chrome = FakeChrome()
    order: list[str] = []

    async def open_fake(cdp_url):
        assert cdp_url == "ws://cdp"
        order.append("profile connects")
        return chrome

    class _OrderedSession(_FakeBrowserSession):
        def __init__(self, **kwargs) -> None:
            assert "storage_state" not in kwargs
            super().__init__(**kwargs)

        async def start(self) -> None:
            order.append(f"agent attaches with {len(chrome.cookies)} cookie(s) in the jar")
            chrome.site_sets_cookie("sid", "signed-in", ".shop.example")
            await super().start()

        async def stop(self) -> None:
            order.append("agent lets go")
            await super().stop()

    async def _stop_chrome(_slot):
        order.append("chrome stopped")

    monkeypatch.setattr(sync.CdpConnection, "open", staticmethod(open_fake))
    monkeypatch.setattr(runner_mod, "BrowserSession", _OrderedSession)
    monkeypatch.setattr(runner_mod, "stop_chrome", _stop_chrome)

    profile = await crud.create_profile(name="Shop")
    path = worker_env.data_dir / profile["storage_state_path"]
    store.save(
        path,
        store.ProfileData(
            {"cookies": [{"name": "old", "value": "1", "domain": ".shop.example", "path": "/"}]}
        ),
    )
    session = await crud.create_session(task="Check my basket", profile_id=profile["id"])
    await asyncio.wait_for(runner_mod.run_agent_session(session["id"]), timeout=5)

    assert order[:2] == ["profile connects", "agent attaches with 1 cookie(s) in the jar"]
    assert order[-2:] == ["agent lets go", "chrome stopped"]
    saved = {c["name"]: c["value"] for c in json.loads(path.read_text())["cookies"]}
    assert saved == {"old": "1", "sid": "signed-in"}
    assert any(s.startswith("Profile loaded in") for s in await _summaries(session["id"]))


@pytest.mark.parametrize(("model", "field"), [("claude-opus-5-6", False), ("claude-sonnet-5", True)])
async def test_the_agent_and_its_prompt_agree_on_the_thinking_field(monkeypatch, model, field):
    prompts = []
    monkeypatch.setattr(
        runner_mod, "_build_llm", lambda *_: ("anthropic", model, SimpleNamespace())
    )
    monkeypatch.setattr(
        runner_mod,
        "_captcha_corrected_system_prompt",
        lambda *a, **k: (prompts.append(k["use_thinking"]), (None, 0))[1],
    )
    session = await crud.create_session(task="Summarise the news", model=model)
    await runner_mod.run_agent_session(session["id"])
    assert _FakeAgent.instances[0].kwargs["use_thinking"] is field
    assert prompts == [field]
