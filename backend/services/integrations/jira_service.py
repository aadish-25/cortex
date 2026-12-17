import asyncio
import base64
import itertools
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import httpx
from pydantic import BaseModel, Field

from backend.core.config import settings
from backend.services.integrations.connector_store import connector_store
from backend.core.logging_config import is_test_environment
from backend.core.rate_limiter import rate_limiter
from backend.models.enums import Role, TicketPriority, TicketTaxonomy

logger = logging.getLogger(__name__)

_MOCK_ISSUE_SEQ = itertools.count(901)
_MOCK_ISSUES_BY_TICKET_ID: Dict[str, Dict[str, Any]] = {}


def idempotency_label_for_ticket(ticket_id: str) -> str:
    """Builds a Jira-safe deterministic label encoding the internal Ticket UUID."""
    clean_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(ticket_id).strip().lower())
    return f"cortex-ticket-{clean_id}"

# Seed department -> space map: used only when Jira cannot be asked for its spaces. Normally the
# space is worked out from Jira's own project list (JiraService.space_for_department).
DEPARTMENT_PROJECT_MAP: Dict[str, str] = {
    "engineering": "ENG",
    "eng": "ENG",
    "it": "ENG",
    "information technology": "ENG",
    "hr": "HRSD",
    "human resources": "HRSD",
    "people": "HRSD",
    "people ops": "HRSD",
    "finance": "FNA",
    "accounts": "FNA",
    "billing": "FNA",
    "finops": "FNA",
}

class JiraHTTPError(RuntimeError):
    """Jira answered with an error status. `kind` is what the user/admin is told."""

    def __init__(self, status: int, path: str, body: str = ""):
        self.status = status
        self.kind = jira_failure_kind(status)
        # The body stays in the text because create_issue retries on field names in it; show users
        # JIRA_FAILURE_MESSAGES[kind], never str(exc).
        super().__init__(f"Jira API call to {path} failed (HTTP {status}): {body}")


JIRA_FAILURE_MESSAGES: Dict[str, str] = {
    "AUTH_FAILED": "Jira rejected the credentials (check the email and API token).",
    "FORBIDDEN": "The Jira account has no permission for this.",
    "NOT_FOUND": "Jira could not find that project, issue or transition.",
    "RATE_LIMITED": "Jira is rate limiting requests; try again in a minute.",
    "BAD_REQUEST": "Jira rejected the request (a field or value is not valid there).",
    "NOT_CONFIGURED": "Jira is not set up (base URL, email and API token are needed).",
    "UNREACHABLE": "Jira could not be reached.",
    "ERROR": "Jira returned an error.",
}


def jira_failure_kind(status: int) -> str:
    return {400: "BAD_REQUEST", 401: "AUTH_FAILED", 403: "FORBIDDEN", 404: "NOT_FOUND", 429: "RATE_LIMITED"}.get(status, "ERROR")


# Jira Cloud Standard Priority Names
JIRA_PRIORITY_MAP: Dict[TicketPriority, str] = {
    TicketPriority.CRITICAL: "Highest",
    TicketPriority.HIGH: "High",
    TicketPriority.MEDIUM: "Medium",
    TicketPriority.LOW: "Low",
}


def build_adf_description(
    title: str,
    description: str,
    requester_name: str,
    requester_email: str,
    department: str,
    taxonomy_tier: TicketTaxonomy,
    priority: TicketPriority,
    domain_fields: Optional[Dict[str, Any]] = None,
    ticket_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Constructs a compliant Atlassian Document Format (ADF) payload
    for Jira Cloud REST API v3.
    """
    content: List[Dict[str, Any]] = []

    # Header / Notice
    content.append({
        "type": "heading",
        "attrs": {"level": 3},
        "content": [{"type": "text", "text": "🤖 Cortex Operational Action Draft"}],
    })

    # Metadata Paragraph
    meta_elements = [
        {"type": "text", "text": "Requester: ", "marks": [{"type": "strong"}]},
        {"type": "text", "text": f"{requester_name} ({requester_email})\n"},
        {"type": "text", "text": "Department: ", "marks": [{"type": "strong"}]},
        {"type": "text", "text": f"{department}\n"},
        {"type": "text", "text": "Taxonomy Tier: ", "marks": [{"type": "strong"}]},
        {"type": "text", "text": f"{taxonomy_tier.value}\n"},
        {"type": "text", "text": "Priority: ", "marks": [{"type": "strong"}]},
        {"type": "text", "text": f"{priority.value}"},
    ]
    content.append({"type": "paragraph", "content": meta_elements})

    # Description Section
    content.append({
        "type": "heading",
        "attrs": {"level": 4},
        "content": [{"type": "text", "text": "Operational Details & Context"}],
    })
    content.append({
        "type": "paragraph",
        "content": [{"type": "text", "text": description or title}],
    })

    # Domain Fields Section (if any)
    if domain_fields:
        content.append({
            "type": "heading",
            "attrs": {"level": 4},
            "content": [{"type": "text", "text": "Domain Parameters"}],
        })
        list_items = []
        for key, val in domain_fields.items():
            clean_key = key.replace("_", " ").title()
            list_items.append({
                "type": "listItem",
                "content": [
                    {
                        "type": "paragraph",
                        "content": [
                            {"type": "text", "text": f"{clean_key}: ", "marks": [{"type": "strong"}]},
                            {"type": "text", "text": str(val)},
                        ],
                    }
                ],
            })
        content.append({"type": "bulletList", "content": list_items})

    # Footer
    footer_text = (
        f"— Auto-generated & confirmed via Cortex HITL ActionDraft Engine (Cortex-Ticket: {ticket_id})"
        if ticket_id
        else "— Auto-generated & confirmed via Cortex HITL ActionDraft Engine"
    )
    content.append({
        "type": "paragraph",
        "content": [
            {
                "type": "text",
                "text": footer_text,
                "marks": [{"type": "em"}],
            }
        ],
    })

    return {
        "type": "doc",
        "version": 1,
        "content": content,
    }


PROJECTS_CACHE_SECONDS = 600


class _SpaceMatch(BaseModel):
    project_key: Optional[str] = Field(default=None, description="A key from the list, or null")


class JiraService:
    """
    Production Async Jira Service Management (JSM) & Atlassian Cloud REST API v3 Client.
    Features:
      - Token-bucket rate limiting with 429 Retry-After inspection
      - Automatic department project key routing (ENG, HRSD, FNA)
      - Dynamic issue type discovery & fallback
      - Atlassian Document Format (ADF) description serialization
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        email: Optional[str] = None,
        token: Optional[str] = None,
    ) -> None:
        # Explicit arguments (tests) win; otherwise settings saved on the admin Connectors page,
        # then .env (see connector_store).
        self._base_url_override = base_url
        self._email_override = email
        self._token_override = token
        # Spaces read from Jira (short-lived) and department -> space matches worked out from them,
        # both per Jira site, so changing the site on the Connectors page starts afresh.
        self._projects_cache: Tuple[float, str, List[Dict[str, str]]] = (0.0, "", [])
        self._learned: Dict[Tuple[str, str], str] = {}

    @property
    def base_url(self) -> str:
        if self._base_url_override is not None:
            return self._base_url_override.rstrip("/")
        return str(connector_store.value("jira", "base_url", settings.JIRA_BASE_URL)).strip().rstrip("/")

    @property
    def email(self) -> str:
        if self._email_override is not None:
            return self._email_override.strip()
        return str(connector_store.value("jira", "email", settings.JIRA_API_EMAIL)).strip()

    @property
    def token(self) -> str:
        if self._token_override is not None:
            return self._token_override.strip()
        return str(connector_store.value("jira", "api_token", settings.JIRA_API_TOKEN)).strip()

    @property
    def _auth_header(self) -> Optional[str]:
        email, token = self.email, self.token
        if not (email and token):
            return None
        return f"Basic {base64.b64encode(f'{email}:{token}'.encode('utf-8')).decode('utf-8')}"

    @property
    def project_map(self) -> Dict[str, str]:
        """Department -> space: matches worked out from this Jira site's spaces, over the seed map."""
        learned = {dept: key for (site, dept), key in self._learned.items() if site == self.base_url}
        return {**DEPARTMENT_PROJECT_MAP, **learned}

    async def live_projects(self) -> List[Dict[str, str]]:
        """This Jira site's spaces (key, name, description), cached 10 minutes; [] when Jira can't be asked."""
        if not self.is_configured or (is_test_environment() and self._base_url_override is None):
            return []  # tests never ask the real Jira site from .env
        at, site, cached = self._projects_cache
        if site == self.base_url and cached and time.monotonic() - at < PROJECTS_CACHE_SECONDS:
            return cached
        projects: List[Dict[str, str]] = []
        try:
            start = 0
            while True:
                page = await self._make_request(
                    "GET", "/rest/api/3/project/search",
                    params={"expand": "description", "maxResults": 100, "startAt": start},
                )
                values = page.get("values", []) if isinstance(page, dict) else []
                projects += [
                    {"key": str(p.get("key") or "").upper(), "name": str(p.get("name") or ""),
                     "description": str(p.get("description") or "")[:200]}
                    for p in values if p.get("key")
                ]
                if page.get("isLast", True) or not values or len(projects) >= 500:
                    break
                start += len(values)
        except Exception as exc:
            logger.warning("Could not read the Jira space list: %s", type(exc).__name__)
            return cached if site == self.base_url else []
        self._projects_cache = (time.monotonic(), self.base_url, projects)
        return projects

    async def space_for_department(self, department: Optional[str]) -> Tuple[Optional[str], List[Dict[str, str]]]:
        """(space key, choices). The space this department's tickets go to, worked out from the spaces
        Jira reports: a space whose key or name is the department, else a small structured LLM pick
        among them. The result is remembered. When nothing clearly fits, the key is None and
        `choices` lists the real spaces so the user can pick on the draft card. When Jira can't be
        asked, the seed map answers (choices empty)."""
        norm = (department or "").strip().lower()
        projects = await self.live_projects()
        choices = [{"key": p["key"], "name": p["name"]} for p in projects]
        if not norm:
            return None, choices
        learned = self._learned.get((self.base_url, norm))
        if not projects:
            return learned or self.project_for_department(norm), []
        keys = {p["key"] for p in projects}
        if learned in keys:
            return learned, choices
        exact = [p["key"] for p in projects if norm in (p["key"].lower(), p["name"].strip().lower())]
        pick = exact[0] if len(exact) == 1 else await self._match_space(department or "", projects)
        if pick in keys:
            self._learned[(self.base_url, norm)] = pick
            return pick, choices
        return None, choices

    async def _match_space(self, department: str, projects: List[Dict[str, str]]) -> Optional[str]:
        from backend.services.orchestration.llm_service import llm_service

        if not llm_service.is_configured():
            return None
        listing = "\n".join(
            f"- {p['key']}: {p['name']}" + (f" ({p['description']})" if p["description"] else "") for p in projects[:150]
        )
        try:
            res = await llm_service.generate_structured(
                prompt=(
                    "Which Jira space holds the tickets of the department below? Pick a key from the list "
                    "only when that space clearly is this department's (same team or function, under any "
                    "name or abbreviation). If none clearly fits, or several could, answer null.\n"
                    f"Department: {department[:80]}\nSpaces:\n{listing}"
                ),
                response_model=_SpaceMatch,
                role="helper",
                temperature=0.0,
            )
        except Exception as exc:
            logger.warning("Space match for a department failed: %s", type(exc).__name__)
            return None
        key = (getattr(res, "project_key", None) or "").strip().upper()
        return key or None

    async def user_space(self, user: Any) -> Optional[str]:
        """The space of the user's own department (worked out once, then remembered)."""
        key, _ = await self.space_for_department(getattr(user, "department", "") or "")
        return key

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.email and self.token)

    def get_headers(self) -> Dict[str, str]:
        if not self._auth_header:
            raise ValueError("Jira credentials not configured. Please set JIRA_BASE_URL, JIRA_API_EMAIL, and JIRA_API_TOKEN.")
        return {
            "Authorization": self._auth_header,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def resolve_project_key(self, department: Optional[str]) -> str:
        """Resolves target Jira project key from department name."""
        if not department:
            return self.default_project_key
        dept_norm = department.strip().lower()
        return self.project_map.get(dept_norm, self.default_project_key)

    def project_for_department(self, department: Optional[str]) -> Optional[str]:
        """The Jira space mapped to a department, or None when none is ("Finance department" -> FNA).

        Unlike resolve_project_key this never falls back to the default space, so a caller can tell
        the user instead of quietly filing somewhere else.
        """
        dept_norm = (department or "").strip().lower()
        if not dept_norm:
            return None
        mapping = self.project_map
        if dept_norm in mapping:
            return mapping[dept_norm]
        # A department written with extra words ("finance team"): one word naming a mapped department.
        keys = {mapping[w] for w in re.split(r"[^a-z]+", dept_norm) if w in mapping}
        return keys.pop() if len(keys) == 1 else None

    @property
    def default_project_key(self) -> str:
        saved = str(connector_store.value("jira", "default_project", "") or "").strip().upper()
        return saved or settings.JIRA_DEFAULT_PROJECT_KEY or "ENG"

    def configured_spaces(self) -> List[Dict[str, Any]]:
        """The spaces Cortex files tickets into, from the department map: key -> departments."""
        spaces: Dict[str, List[str]] = {}
        for dept, key in self.project_map.items():
            spaces.setdefault(key, []).append(dept)
        default = self.default_project_key
        spaces.setdefault(default, [])
        return [
            {"key": key, "name": key, "departments": depts, "is_default": key == default}
            for key, depts in spaces.items()
        ]

    async def list_spaces(self, user: Any) -> Dict[str, Any]:
        """The Jira spaces (projects) Cortex can use, live from Jira when it answers, else the map.

        Read-only. Each space says which departments' tickets go there and whether this user may
        read its tickets (can_read_project), so nothing more is revealed than names and keys.
        """
        await self.user_space(user)
        configured = {s["key"]: s for s in self.configured_spaces()}
        source = "configured"
        spaces: List[Dict[str, Any]] = list(configured.values())
        if self.is_configured:
            try:
                live = await self.list_projects()
                if live:
                    source = "jira"
                    spaces = [
                        {
                            "key": str(p.get("key") or ""),
                            "name": str(p.get("name") or p.get("key") or ""),
                            "departments": configured.get(str(p.get("key") or ""), {}).get("departments", []),
                            "is_default": str(p.get("key") or "") == self.default_project_key,
                        }
                        for p in live if p.get("key")
                    ]
            except Exception as exc:
                logger.warning("Could not list Jira projects live; using the configured map: %s", exc)
        for space in spaces:
            space["can_read"] = self.can_read_project(user, space["key"])
        return {"status": "SUCCESS", "source": source, "spaces": spaces}

    def resolve_issue_type(self, taxonomy: TicketTaxonomy, available_types: Optional[List[str]] = None) -> str:
        """
        Maps universal taxonomy to the closest available Jira issue type in project.
        In Jira team-managed projects, standard types are 'Task' and 'Bug'.
        """
        types = [t.lower() for t in available_types] if available_types else ["task", "bug"]

        if taxonomy == TicketTaxonomy.INCIDENT:
            if "bug" in types:
                return "Bug"
            if "incident" in types:
                return "Incident"

        # Standard fallback is 'Task'
        for candidate in ["task", "service request", "it help", "support"]:
            if candidate in types:
                return candidate.title()

        return available_types[0] if available_types else "Task"

    async def _make_request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        """
        Executes rate-limited HTTP request to Atlassian REST API v3 with 429 retry backoff.
        """
        if not self.is_configured:
            raise RuntimeError("Jira client is not configured with valid credentials.")

        url = f"{self.base_url}{path}"
        headers = self.get_headers()

        for attempt in range(max_retries):
            # Token bucket rate limiting check
            acquired = await rate_limiter.acquire("jira", timeout=15.0)
            if not acquired:
                logger.warning("Jira rate limit acquisition timed out; retrying attempt %d", attempt + 1)
                await asyncio.sleep(1.0)

            try:
                async with httpx.AsyncClient(timeout=20.0) as client:
                    resp = await client.request(
                        method=method,
                        url=url,
                        headers=headers,
                        params=params,
                        json=json_data,
                    )

                    if resp.status_code == 429:
                        penalty = await rate_limiter.handle_upstream_rate_limit(
                            "jira",
                            headers=dict(resp.headers),
                        )
                        logger.warning("Jira returned 429 Too Many Requests. Backing off for %.2fs", penalty)
                        await asyncio.sleep(penalty)
                        continue

                    if resp.status_code in (200, 201):
                        return resp.json()
                    if resp.status_code == 204:
                        return {}

                    # Handle 400 or other errors
                    logger.error("Jira API error (HTTP %d) on %s: %s", resp.status_code, path, resp.text[:500])
                    raise JiraHTTPError(resp.status_code, path, resp.text)

            except httpx.RequestError as exc:
                logger.warning("HTTP connection error communicating with Jira: %s. Attempt %d/%d", exc, attempt + 1, max_retries)
                if attempt == max_retries - 1:
                    raise RuntimeError(f"Failed to connect to Jira at {url}: {exc}") from exc
                await asyncio.sleep(1.0 * (2 ** attempt))

        raise RuntimeError(f"Exceeded max retries calling Jira endpoint: {path}")

    async def get_myself(self) -> Dict[str, Any]:
        """Validates credentials and retrieves current authenticated Jira user."""
        return await self._make_request("GET", "/rest/api/3/myself")

    async def list_projects(self) -> List[Dict[str, Any]]:
        """Lists accessible projects in Jira instance."""
        res = await self._make_request("GET", "/rest/api/3/project")
        return res if isinstance(res, list) else []

    async def get_project_issue_types(self, project_key: str) -> List[str]:
        """Introspects available issue types for a target project."""
        try:
            meta = await self._make_request(
                "GET",
                "/rest/api/3/issue/createmeta",
                params={"projectKeys": project_key, "expand": "projects.issuetypes"},
            )
            projects = meta.get("projects", [])
            if projects:
                return [it.get("name") for it in projects[0].get("issuetypes", []) if it.get("name")]
        except Exception as e:
            logger.warning("Error fetching issue types for project %s: %s", project_key, e)
        return ["Task", "Bug"]

    async def find_issue_by_ticket_id(
        self,
        ticket_id: str,
        project_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Looks up an already-created Jira issue by deterministic Cortex ticket UUID tag."""
        safe_tid = re.sub(r"[^a-zA-Z0-9_-]", "", str(ticket_id).strip())
        if not safe_tid:
            return None

        label = idempotency_label_for_ticket(safe_tid)
        project_clause = f'project = "{project_key}" AND ' if project_key else ""
        primary_jql = f'{project_clause}(labels = "{label}" OR description ~ "{safe_tid}")'
        fallback_jql = f'{project_clause}description ~ "{safe_tid}"'

        async def _run_search(jql: str) -> Dict[str, Any]:
            params = {"jql": jql, "fields": "summary,labels,issuetype", "maxResults": 1}
            try:
                return await self._make_request("GET", "/rest/api/3/search/jql", params=params)
            except RuntimeError as exc:
                msg = str(exc)
                if "HTTP 404" in msg or "HTTP 410" in msg:
                    return await self._make_request("GET", "/rest/api/3/search", params=params)
                raise

        try:
            resp = await _run_search(primary_jql)
        except RuntimeError as exc:
            if "HTTP 400" in str(exc):
                resp = await _run_search(fallback_jql)
            else:
                raise

        issues = resp.get("issues") or []
        if not issues:
            return None
        issue = issues[0]
        issue_key = issue.get("key")
        if not issue_key:
            return None
        fields = issue.get("fields") or {}
        issue_type_obj = fields.get("issuetype") or {}
        return {
            "key": issue_key,
            "id": issue.get("id"),
            "url": f"{self.base_url}/browse/{issue_key}",
            "project_key": project_key or str(issue_key).split("-")[0],
            "issue_type": issue_type_obj.get("name", "Task") if isinstance(issue_type_obj, dict) else "Task",
            "idempotent_hit": True,
        }

    async def create_issue(
        self,
        department: str,
        title: str,
        description: str,
        requester_name: str,
        requester_email: str,
        taxonomy_tier: TicketTaxonomy = TicketTaxonomy.SERVICE_REQUEST,
        priority: TicketPriority = TicketPriority.MEDIUM,
        domain_fields: Optional[Dict[str, Any]] = None,
        project_key_override: Optional[str] = None,
        ticket_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Creates an issue in the appropriate Jira department queue using ADF formatting.
        When `ticket_id` is supplied, tags the issue and performs a pre-create JQL lookup
        so retries and crash recovery remain idempotent.
        """
        project_key = project_key_override or self.resolve_project_key(department)
        clean_ticket_id = str(ticket_id).strip() if ticket_id else None

        # In mock / test environment when credentials are dummy, return idempotent simulated response
        if is_test_environment() and (not self.is_configured or self.token == "mock_token"):
            if clean_ticket_id and clean_ticket_id in _MOCK_ISSUES_BY_TICKET_ID:
                return dict(_MOCK_ISSUES_BY_TICKET_ID[clean_ticket_id])
            seq = next(_MOCK_ISSUE_SEQ)
            mock_key = f"{project_key}-{seq}"
            mock_res = {
                "key": mock_key,
                "id": str(90000 + seq),
                "url": f"https://mock-jira.atlassian.net/browse/{mock_key}",
                "project_key": project_key,
                "issue_type": "Task",
            }
            if clean_ticket_id:
                _MOCK_ISSUES_BY_TICKET_ID[clean_ticket_id] = dict(mock_res)
            return mock_res

        if clean_ticket_id:
            existing_issue = await self.find_issue_by_ticket_id(clean_ticket_id, project_key=project_key)
            if existing_issue:
                logger.info(
                    "Found existing Jira ticket %s for ticket_id=%s; skipping duplicate create.",
                    existing_issue["key"],
                    clean_ticket_id,
                )
                return existing_issue

        available_types = await self.get_project_issue_types(project_key)
        issue_type_name = self.resolve_issue_type(taxonomy_tier, available_types)

        adf_description = build_adf_description(
            title=title,
            description=description,
            requester_name=requester_name,
            requester_email=requester_email,
            department=department,
            taxonomy_tier=taxonomy_tier,
            priority=priority,
            domain_fields=domain_fields,
            ticket_id=clean_ticket_id,
        )

        jira_priority_name = JIRA_PRIORITY_MAP.get(priority, "Medium")

        fields_payload: Dict[str, Any] = {
            "project": {"key": project_key},
            "summary": title,
            "description": adf_description,
            "issuetype": {"name": issue_type_name},
            "priority": {"name": jira_priority_name},
        }
        payload: Dict[str, Any] = {"fields": fields_payload}
        if clean_ticket_id:
            fields_payload["labels"] = [idempotency_label_for_ticket(clean_ticket_id)]
            payload["properties"] = [
                {"key": "cortex_ticket_id", "value": {"ticket_id": clean_ticket_id}}
            ]

        resp: Optional[Dict[str, Any]] = None
        last_exc: Optional[Exception] = None
        for attempt in range(2 if clean_ticket_id else 1):
            if attempt > 0 and clean_ticket_id:
                existing_after_err = await self.find_issue_by_ticket_id(clean_ticket_id, project_key=project_key)
                if existing_after_err:
                    return existing_after_err
            try:
                # Single-shot POST per loop iteration so transport failures trigger JQL lookup before retrying.
                for _ in range(4):
                    try:
                        resp = await self._make_request(
                            "POST",
                            "/rest/api/3/issue",
                            json_data=payload,
                            max_retries=1,
                        )
                        break
                    except RuntimeError as e:
                        err_lower = str(e).lower()
                        stripped = False
                        if "priority" in err_lower and "priority" in payload["fields"]:
                            logger.info("Retrying issue creation without priority field for project %s", project_key)
                            del payload["fields"]["priority"]
                            stripped = True
                        if "labels" in err_lower and "labels" in payload["fields"]:
                            logger.info("Retrying issue creation without labels field for project %s", project_key)
                            del payload["fields"]["labels"]
                            stripped = True
                        if "properties" in err_lower and "properties" in payload:
                            logger.info("Retrying issue creation without properties field for project %s", project_key)
                            del payload["properties"]
                            stripped = True
                        if not stripped:
                            raise
                if resp is not None:
                    break
            except RuntimeError as e:
                last_exc = e
                if not clean_ticket_id or attempt == 1:
                    raise

        if resp is None:
            raise last_exc or RuntimeError("Failed to create Jira issue")

        issue_key = resp.get("key")
        issue_id = resp.get("id")
        issue_url = f"{self.base_url}/browse/{issue_key}"

        logger.info(
            "Successfully created Jira ticket %s in project %s (%s)",
            issue_key,
            project_key,
            issue_url,
        )

        return {
            "key": issue_key,
            "id": issue_id,
            "url": issue_url,
            "project_key": project_key,
            "issue_type": issue_type_name,
        }

    async def get_issue(self, issue_key_or_id: str) -> Dict[str, Any]:
        """Retrieves ticket details and status from Jira."""
        if is_test_environment() and (not self.is_configured or self.token == "mock_token"):
            return {
                "key": issue_key_or_id,
                "fields": {
                    "summary": "Mock Issue Summary",
                    "status": {"name": "In Progress"},
                },
            }
        return await self._make_request("GET", f"/rest/api/3/issue/{issue_key_or_id}")

    def can_read_project(self, user: Any, project_key: str) -> bool:
        """
        Fail-closed read check: admins read everything; anyone else only reads the Jira project
        mapped to their own department. A project with no department mapping is denied.
        """
        if getattr(user, "role", None) == Role.ADMIN:
            return True
        user_project = self.project_for_department(getattr(user, "department", "") or "")
        return bool(user_project) and user_project == (project_key or "").strip().upper()

    async def get_issue_details(self, issue_key_or_id: str, user: Any) -> Dict[str, Any]:
        """
        Retrieves normalized summary, plain-text description, status, and project metadata for a
        Jira key, after checking that `user` may read that project (see can_read_project).
        """
        clean_key = (issue_key_or_id or "").strip().upper()
        if not clean_key:
            return {"status": "ERROR", "message": "Missing Jira ticket key."}

        await self.user_space(user)  # works out the user's own space once, for can_read_project
        # Refuse before calling Jira when the key's own project prefix is already off-limits.
        if not self.can_read_project(user, clean_key.split("-", 1)[0]):
            return {"status": "ACCESS_DENIED", "message": f"You do not have permission to view Jira ticket {clean_key}."}

        project_dept_map = {project: dept for dept, project in (("Engineering", "ENG"), ("HR", "HRSD"), ("Finance", "FNA"))}
        if not self.is_configured:
            if is_test_environment():
                raw = await self.get_issue(clean_key)
            else:
                return {"status": "ERROR", "message": "Jira Cloud credentials are not configured."}
        else:
            try:
                raw = await self.get_issue(clean_key)
            except Exception as exc:
                logger.warning("Jira get_issue_details(%s) failed: %s", clean_key, exc)
                return {
                    "status": "ERROR",
                    "message": f"Jira ticket {clean_key} could not be retrieved.",
                }

        fields = raw.get("fields") or {}
        summary = str(fields.get("summary") or "").strip()
        desc_text = extract_adf_text(fields.get("description"))
        status_name = str((fields.get("status") or {}).get("name") or "Unknown").strip()
        key = str(raw.get("key") or clean_key).strip().upper()
        project_key = str((fields.get("project") or {}).get("key") or key.split("-", 1)[0]).strip().upper()
        if not self.can_read_project(user, project_key):
            # The issue moved or the key was an alias: check the project Jira actually reports.
            return {"status": "ACCESS_DENIED", "message": f"You do not have permission to view Jira ticket {key}."}
        return {
            "status": "SUCCESS",
            "key": key,
            "summary": summary,
            "description": desc_text,
            "issue_status": status_name,
            "project_key": project_key,
            "department": project_dept_map.get(project_key),
            "url": f"{self.base_url}/browse/{key}" if self.base_url else "",
        }


def extract_adf_text(node: Any) -> str:
    """Recursively converts a Jira Atlassian Document Format (ADF) payload or string into plain text."""
    if not node:
        return ""
    if isinstance(node, str):
        return node.strip()
    if isinstance(node, list):
        parts = [extract_adf_text(item) for item in node]
        return "\n".join(p for p in parts if p)
    if isinstance(node, dict):
        node_type = node.get("type")
        if node_type == "text":
            return str(node.get("text") or "")
        if node_type == "hardBreak":
            return "\n"
        children = [extract_adf_text(child) for child in (node.get("content") or [])]
        sep = "" if node_type == "paragraph" else "\n"
        joined = sep.join(c for c in children if c)
        return joined.strip()
    return str(node).strip()


# Global singleton instance
jira_service = JiraService()
