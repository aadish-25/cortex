"""Connector settings (encrypted, .env fallback, on/off), the admin API helpers, and the Jira tools.
All HTTP is mocked: no real Jira/GitHub call, and no real secret appears in these tests."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.fernet import Fernet

from backend.core import secret_box
from backend.models.chat import PlanTask, PlanTaskType, ToolAction
from backend.models.enums import Role
from backend.services import executors
from backend.services.integrations import jira_tools
from backend.services.integrations.connector_store import ConnectorStore, connector_store
from backend.services.integrations.jira_service import JiraHTTPError, jira_service
from backend.services.integrations.jira_tools import (
    JIRA_TOOLS,
    AddCommentArgs,
    JiraToolError,
    SearchIssuesArgs,
    TransitionIssueArgs,
    build_jql,
)

KEY = Fernet.generate_key().decode()
FAKE_TOKEN = "fake-token-for-tests"


def _row(name, settings=None, secrets=None, enabled=True, key=KEY):
    return SimpleNamespace(
        name=name, enabled=enabled, settings_json=json.dumps(settings or {}),
        secrets_encrypted=secret_box.encrypt(secrets, key=key) if secrets else None, updated_at=None,
    )


@pytest.fixture
def store_rows():
    """Loads rows into the shared store for one test, then empties it again."""
    saved = connector_store._saved

    def load(*rows):
        with patch.object(secret_box.settings, "CONNECTOR_SECRETS_KEY", KEY):
            connector_store.load_rows(rows)

    yield load
    connector_store._saved = saved


def _user(role=Role.EMPLOYEE, dept="Finance"):
    return SimpleNamespace(id=None, role=role, department=dept, is_active=True, email="x@example.test", name="X")


# ---------- encryption ----------

def test_secret_box_round_trip_and_missing_key():
    token = secret_box.encrypt({"api_token": FAKE_TOKEN}, key=KEY)
    assert FAKE_TOKEN not in token
    assert secret_box.decrypt(token, key=KEY) == {"api_token": FAKE_TOKEN}
    with pytest.raises(secret_box.SecretKeyMissingError):
        secret_box.encrypt({"a": "b"}, key="")
    with pytest.raises(secret_box.SecretKeyMissingError):
        secret_box.decrypt(token, key=Fernet.generate_key().decode())


# ---------- store: saved wins, .env is the fallback ----------

def test_saved_value_wins_over_env_and_env_is_fallback():
    store = ConnectorStore()
    with patch.object(secret_box.settings, "CONNECTOR_SECRETS_KEY", KEY):
        store.load_rows([_row("jira", {"base_url": "https://saved.example"}, {"api_token": FAKE_TOKEN})])
    assert store.value("jira", "base_url", "https://env.example") == "https://saved.example"
    assert store.value("jira", "api_token", "") == FAKE_TOKEN
    assert store.value("jira", "email", "env@example.test") == "env@example.test"
    assert store.source("jira", "base_url", "https://env.example") == "saved"
    assert store.source("jira", "email", "env@example.test") == "env"
    assert store.source("github", "token", "") == "unset"


def test_unreadable_secrets_are_flagged_not_crashing():
    store = ConnectorStore()
    other_key = Fernet.generate_key().decode()
    with patch.object(secret_box.settings, "CONNECTOR_SECRETS_KEY", KEY):
        store.load_rows([_row("github", {}, {"token": FAKE_TOKEN}, key=other_key)])
    assert store.secrets_unreadable("github")
    assert store.value("github", "token", "") == ""


def test_services_read_saved_settings(store_rows):
    store_rows(
        _row("jira", {"base_url": "https://saved.atlassian.net/", "email": "bot@example.test",
                      "default_project": "ops"}, {"api_token": FAKE_TOKEN}),
        _row("github", {"repo": "acme/app"}, {"token": FAKE_TOKEN}),
    )
    from backend.services.executors.github import github_repo, github_token

    assert jira_service.base_url == "https://saved.atlassian.net"
    assert jira_service.is_configured
    assert jira_service.default_project_key == "OPS"
    assert (github_repo(), github_token()) == ("acme/app", FAKE_TOKEN)


def test_switched_off_connector_is_not_offered_or_usable(store_rows):
    store_rows(_row("drive", {}, None, enabled=False))
    assert "drive" not in executors.mentioned_connectors("@drive find the SRS")
    flags = {c["name"]: c for c in executors.available_connectors(_user(Role.ADMIN))}
    assert flags["drive"]["enabled"] is False and flags["drive"]["available"] is False


# ---------- admin API helpers ----------

def test_admin_info_never_contains_a_secret_value(store_rows):
    from backend.routers.connectors import _info

    store_rows(_row("jira", {"base_url": "https://saved.atlassian.net", "email": "bot@example.test"}, {"api_token": FAKE_TOKEN}))
    info = _info(executors.CONNECTORS["jira"])
    dumped = info.model_dump_json()
    assert FAKE_TOKEN not in dumped
    token_field = next(f for f in info.fields if f.key == "api_token")
    assert token_field.value is None and token_field.is_set and token_field.source == "saved"
    assert next(f for f in info.fields if f.key == "base_url").value == "https://saved.atlassian.net"


def test_admin_save_validation():
    from fastapi import HTTPException
    from backend.routers.connectors import ConnectorSaveRequest, _validate

    jira = executors.CONNECTORS["jira"]
    for body in (
        ConnectorSaveRequest(settings={"api_token": "x"}),          # secret sent as a plain setting
        ConnectorSaveRequest(secrets={"email": "x"}),                # plain field sent as a secret
        ConnectorSaveRequest(settings={"nope": "x"}),                # unknown field
        ConnectorSaveRequest(settings={"project_map": "{}"}),        # the old manual map is gone
        ConnectorSaveRequest(settings={"base_url": "ftp://x"}),      # not a URL
    ):
        with pytest.raises(HTTPException):
            _validate(jira, body)
    _validate(jira, ConnectorSaveRequest(settings={"base_url": "https://x.atlassian.net"}))


def test_every_connector_has_a_descriptor():
    for c in executors.CONNECTORS.values():
        assert c.fields and c.test is not None and c.label


def test_forms_ask_only_the_essentials():
    """Anything Cortex can work out itself is not asked; optional extras sit under Advanced."""
    shown = {name: [f.key for f in c.fields if not f.advanced] for name, c in executors.CONNECTORS.items()}
    advanced = {name: [f.key for f in c.fields if f.advanced] for name, c in executors.CONNECTORS.items()}
    assert shown == {"drive": ["api_key", "root_folder_id"], "github": ["token"], "jira": ["base_url", "email", "api_token"]}
    assert advanced == {"drive": ["oauth_token"], "github": ["repo"], "jira": ["default_project"]}
    assert not any(f.kind == "json" for c in executors.CONNECTORS.values() for f in c.fields)


def test_secrets_key_is_made_once_without_setup(tmp_path, monkeypatch):
    key_file = tmp_path / "secrets" / "connector.key"
    monkeypatch.setenv("CONNECTOR_SECRETS_KEY_FILE", str(key_file))
    monkeypatch.setattr(secret_box.settings, "CONNECTOR_SECRETS_KEY", "")
    token = secret_box.encrypt({"api_token": FAKE_TOKEN})
    first = key_file.read_text()
    assert secret_box.is_available() and secret_box.decrypt(token) == {"api_token": FAKE_TOKEN}
    assert key_file.read_text() == first  # reused, never remade
    monkeypatch.setattr(secret_box.settings, "CONNECTOR_SECRETS_KEY", KEY)  # .env key wins when set
    assert secret_box.decrypt(secret_box.encrypt({"a": "b"}), key=KEY) == {"a": "b"}


def test_drive_folder_link_is_read_as_its_id(store_rows):
    from backend.services.integrations.google_drive_service import google_drive_service

    store_rows(_row("drive", {"root_folder_id": "https://drive.google.com/drive/folders/1AbC-d_9?usp=sharing"}))
    assert google_drive_service.root_folder_id == "1AbC-d_9"


# ---------- Jira tools ----------

def test_registry_kinds_and_router_prompt():
    from backend.services.orchestration.router import _named_connectors_block

    assert {n for n, t in JIRA_TOOLS.items() if t.kind == "read"} == {"jira_list_projects", "jira_search_issues", "jira_get_issue"}
    assert {n for n, t in JIRA_TOOLS.items() if t.kind == "write"} == {"jira_create_issue", "jira_add_comment", "jira_transition_issue"}
    prompt = _named_connectors_block({"jira"})
    for name in JIRA_TOOLS:
        assert name in prompt


def test_jql_quotes_values_and_limits_spaces():
    jql = build_jql(SearchIssuesArgs(project="eng", status='Done"; DROP', assignee="me", text="login bug"), ["FNA"])
    assert 'project = "ENG"' in jql
    assert 'status = "Done\\"; DROP"' in jql
    assert "assignee = currentUser()" in jql
    assert 'project in ("FNA")' in jql
    assert jql.endswith("ORDER BY updated DESC")
    raw = build_jql(SearchIssuesArgs(jql="status = Open ORDER BY created ASC"), None)
    assert raw == "(status = Open) ORDER BY created ASC"
    with pytest.raises(JiraToolError):
        build_jql(SearchIssuesArgs(), [])


@pytest.mark.asyncio
async def test_search_pages_until_enough():
    pages = [
        {"issues": [{"key": "FNA-1", "fields": {"summary": "a", "status": {"name": "Open"}}}], "nextPageToken": "t2"},
        {"issues": [{"key": "FNA-2", "fields": {"summary": "b"}}], "isLast": True},
    ]
    call = AsyncMock(side_effect=pages)
    with patch.object(type(jira_service), "is_configured", new=property(lambda self: True)), \
         patch.object(jira_service, "_make_request", new=call):
        res = await jira_tools.search_issues(SearchIssuesArgs(max_results=5), _user())
    assert [i["key"] for i in res["issues"]] == ["FNA-1", "FNA-2"]
    assert call.await_args_list[1].kwargs["params"]["nextPageToken"] == "t2"


@pytest.mark.asyncio
@pytest.mark.parametrize("status,kind", [(401, "AUTH_FAILED"), (404, "NOT_FOUND"), (429, "RATE_LIMITED")])
async def test_http_failures_are_typed(status, kind):
    with patch.object(type(jira_service), "is_configured", new=property(lambda self: True)), \
         patch.object(jira_service, "_make_request", new=AsyncMock(side_effect=JiraHTTPError(status, "/x", "raw body"))):
        with pytest.raises(JiraToolError) as err:
            await jira_tools.search_issues(SearchIssuesArgs(), _user(Role.ADMIN))
    assert err.value.kind == kind
    assert "raw body" not in str(err.value)


@pytest.mark.asyncio
async def test_transition_picks_by_target_status_and_lists_options():
    transitions = {"transitions": [{"id": "31", "name": "Finish", "to": {"name": "Done"}}]}
    call = AsyncMock(side_effect=[transitions, {}])
    with patch.object(type(jira_service), "is_configured", new=property(lambda self: True)), \
         patch.object(jira_service, "_make_request", new=call):
        res = await jira_tools.transition_issue(TransitionIssueArgs(issue_key="FNA-3", to_status="done"), _user())
    assert res["to_status"] == "Done"
    assert call.await_args_list[1].kwargs["json_data"] == {"transition": {"id": "31"}}

    with patch.object(type(jira_service), "is_configured", new=property(lambda self: True)), \
         patch.object(jira_service, "_make_request", new=AsyncMock(return_value=transitions)):
        with pytest.raises(JiraToolError) as err:
            await jira_tools.transition_issue(TransitionIssueArgs(issue_key="FNA-3", to_status="Archived"), _user())
    assert err.value.kind == "NOT_FOUND" and "Done" in str(err.value)


@pytest.mark.asyncio
async def test_writes_check_the_users_space():
    with patch.object(type(jira_service), "is_configured", new=property(lambda self: True)), \
         patch.object(jira_service, "_make_request", new=AsyncMock()) as call:
        with pytest.raises(JiraToolError) as err:
            await jira_tools.add_comment(AddCommentArgs(issue_key="ENG-1", body="hi"), _user(dept="Finance"))
    assert err.value.kind == "FORBIDDEN"
    call.assert_not_awaited()


# ---------- chat wiring ----------

LLM = "backend.services.orchestration.router.llm_service"


@pytest.mark.asyncio
async def test_jira_comment_needs_a_jira_mention():
    from backend.services.orchestration.router import RouterDecision, RouterPart, route_message

    part = RouterPart(id=1, route=PlanTaskType.ACTION_WORKFLOW, query="comment 'done' on FNA-3",
                      tool_action=ToolAction.JIRA_ADD_COMMENT, jira_key="FNA-3")
    for message, expected in (("@jira comment done on FNA-3", PlanTaskType.ACTION_WORKFLOW),
                              ("comment done on FNA-3", PlanTaskType.INTERNAL_RAG)):
        with patch(f"{LLM}.is_configured", return_value=True), \
             patch(f"{LLM}.generate_structured", new=AsyncMock(return_value=RouterDecision(parts=[part]))):
            res = await route_message(message, user_role="Admin")
        assert res.plan.tasks[0].type == expected


@pytest.mark.asyncio
async def test_comment_becomes_a_draft_not_a_write():
    from backend.services.executors import action
    from backend.services.orchestration import action_engine as engine_mod

    draft = SimpleNamespace(title="Comment on FNA-3", draft_id="d1", ttl_seconds_remaining=900, project_key="FNA",
                            department="Finance", model_dump=lambda mode=None: {"title": "Comment on FNA-3"})
    create = AsyncMock(return_value=draft)
    ctx = MagicMock()
    with patch("backend.services.executors.jira.fill_args", new=AsyncMock(return_value=AddCommentArgs(issue_key="FNA-3", body="done"))), \
         patch.object(engine_mod.action_engine, "create_tool_draft", new=create), \
         patch.object(jira_service, "_make_request", new=AsyncMock()) as http:
        out, _ = await action.run(PlanTask(id=1, type=PlanTaskType.ACTION_WORKFLOW, query="comment done",
                                           tool_action=ToolAction.JIRA_ADD_COMMENT, jira_key="FNA-3"), ctx)
    assert out["status"] == "ACTION_DRAFT_PENDING"
    assert create.await_args.args[2] == "jira_add_comment"
    http.assert_not_awaited()


@pytest.mark.asyncio
async def test_confirm_runs_the_tool_with_the_edited_comment():
    from backend.models.action_draft import ActionDraft, ActionDraftPayload
    from backend.services.orchestration.action_engine import action_engine

    payload = ActionDraftPayload(department="Finance", project_key="FNA", title="Comment on FNA-3",
                                 description="edited text", domain_fields={"issue_key": "FNA-3", "body": "original"})
    draft = ActionDraft(user_id=__import__("uuid").uuid4(), action_type="JIRA_ADD_COMMENT", payload=payload.model_dump_json(),
                        expires_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc))
    session = MagicMock()
    session.commit, session.refresh = AsyncMock(), AsyncMock()
    run = AsyncMock(return_value={"status": "SUCCESS", "issue_key": "FNA-3", "url": "u"})
    with patch.dict(JIRA_TOOLS, {"jira_add_comment": JIRA_TOOLS["jira_add_comment"].__class__(
            "jira_add_comment", "write", "c", AddCommentArgs, run)}):
        resp = await action_engine._confirm_tool_draft(session, _user(), draft)
    assert run.await_args.args[0].body == "edited text"
    assert draft.is_committed and resp.jira_key == "FNA-3"


# ---------- Jira space worked out from Jira's own spaces ----------

SPACES = [{"key": "FIN", "name": "Money Matters", "description": "Budgets, audits, invoices"},
          {"key": "PPL", "name": "People", "description": ""}]


@pytest.fixture
def fresh_learned():
    saved = dict(jira_service._learned)
    jira_service._learned.clear()
    yield
    jira_service._learned.clear()
    jira_service._learned.update(saved)


@pytest.mark.asyncio
async def test_department_space_is_matched_from_jira_and_remembered(fresh_learned):
    from backend.services.integrations.jira_service import _SpaceMatch

    pick = AsyncMock(return_value=_SpaceMatch(project_key="fin"))
    with patch.object(jira_service, "live_projects", new=AsyncMock(return_value=SPACES)), \
         patch("backend.services.orchestration.llm_service.llm_service.is_configured", return_value=True), \
         patch("backend.services.orchestration.llm_service.llm_service.generate_structured", new=pick):
        assert (await jira_service.space_for_department("Finance"))[0] == "FIN"
        assert (await jira_service.space_for_department("finance"))[0] == "FIN"   # remembered
        assert (await jira_service.space_for_department("People"))[0] == "PPL"    # exact name, no LLM call
    assert pick.await_count == 1
    assert jira_service.can_read_project(_user(dept="Finance"), "FIN")


@pytest.mark.asyncio
async def test_unclear_department_offers_the_real_spaces(fresh_learned):
    from backend.services.integrations.jira_service import _SpaceMatch

    with patch.object(jira_service, "live_projects", new=AsyncMock(return_value=SPACES)), \
         patch("backend.services.orchestration.llm_service.llm_service.is_configured", return_value=True), \
         patch("backend.services.orchestration.llm_service.llm_service.generate_structured",
               new=AsyncMock(return_value=_SpaceMatch(project_key="NOPE"))):
        from backend.services.orchestration import action_engine as engine_mod
        key, note, choices = await engine_mod._space_for("Enterprise")
    assert key == "" and "Pick" in note
    assert [c["key"] for c in choices] == ["FIN", "PPL"]


@pytest.mark.asyncio
async def test_ticket_with_no_space_cannot_be_confirmed_until_one_is_picked(fresh_learned):
    import datetime as dt
    import uuid
    from backend.models.action_draft import ActionDraft, ActionDraftPayload
    from backend.services.orchestration.action_engine import ActionError, action_engine

    user = _user(Role.ADMIN)
    user.id = uuid.uuid4()
    payload = ActionDraftPayload(department="Enterprise", project_key="", title="t", description="d",
                                 routing_note="pick", space_choices=[{"key": "FIN", "name": "Money"}])
    draft = ActionDraft(user_id=user.id, payload=payload.model_dump_json(),
                        expires_at=dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=10))
    session = MagicMock()
    session.commit, session.refresh = AsyncMock(), AsyncMock()
    session.execute = AsyncMock(return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=draft)))
    with pytest.raises(ActionError):
        await action_engine.confirm_draft(session, user, draft.id)
    with pytest.raises(ActionError):
        await action_engine.update_draft(session, user, draft.id, project_key="ENG")  # not one of Jira's spaces
    resp = await action_engine.update_draft(session, user, draft.id, project_key="fin")
    assert (resp.project_key, resp.routing_note, resp.space_choices) == ("FIN", None, [])


# ---------- GitHub: token only, repositories found from it ----------

@pytest.mark.asyncio
async def test_github_repos_come_from_the_token_and_calls_stay_inside_them(store_rows, monkeypatch):
    from backend.services.executors import github

    store_rows(_row("github", {}, {"token": FAKE_TOKEN}))
    github._detected.clear()
    monkeypatch.setattr(github.settings, "GITHUB_DEFAULT_REPO", "")  # no repositories set anywhere
    resp = MagicMock(status_code=200, json=MagicMock(return_value=[{"full_name": "acme/api"}, {"full_name": "acme/web"}]))
    with patch.object(github, "_get", new=AsyncMock(return_value=resp)):
        assert await github.resolve_repos() == ["acme/api", "acme/web"]
    schema = {"properties": {"owner": {}, "repo": {}}}
    assert github._force_repo({"owner": "acme", "repo": "web"}, schema) == {"owner": "acme", "repo": "web"}
    assert github._force_repo({"owner": "evil", "repo": "x"}, schema) == {"owner": "acme", "repo": "api"}
    q = github._force_repo({"query": "repo:evil/x login bug"}, {"properties": {"query": {}}})["query"]
    assert q == "repo:acme/api repo:acme/web login bug"
    github._detected.clear()
