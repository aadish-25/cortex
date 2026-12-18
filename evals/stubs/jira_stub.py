"""
Persistent SQLite-backed HTTP Jira Cloud REST v3 stub for Metric 4(b) fault injection.

Survives worker/process crashes across `confirm_draft` -> `drain_jira_outbox` so duplicate
issue creation after a pre-commit crash is accurately detected.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse


class PersistentJiraStubServer:
    """Thread-safe local HTTP stub implementing Jira Cloud v3 endpoints used by Cortex."""

    def __init__(self, db_path: Path, project_key: str = "ITSD") -> None:
        self.db_path = db_path
        self.project_key = project_key
        self._lock = threading.Lock()
        self._init_db()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.base_url: str = ""

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jira_issues (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    issue_key TEXT UNIQUE NOT NULL,
                    project_key TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    labels_json TEXT NOT NULL,
                    description_text TEXT NOT NULL,
                    ticket_tag TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def clear(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM jira_issues")
                conn.commit()
            finally:
                conn.close()

    def count_issues_for_ticket(self, ticket_id: str, summary: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                # Match either explicit ticket_id tag or identical summary (pre-fix baseline has no tag!)
                rows = conn.execute(
                    "SELECT issue_key FROM jira_issues WHERE ticket_tag = ? OR summary = ?",
                    (ticket_id, summary),
                ).fetchall()
                return len(rows)
            finally:
                conn.close()

    def _create_issue(self, body: Dict[str, Any]) -> Dict[str, Any]:
        fields = body.get("fields", {})
        summary = str(fields.get("summary") or "")
        proj = str((fields.get("project") or {}).get("key") or self.project_key)
        labels = list(fields.get("labels") or [])
        desc_str = json.dumps(fields.get("description") or "")

        ticket_tag = ""
        for lbl in labels:
            if str(lbl).startswith("cortex-ticket-"):
                ticket_tag = str(lbl).removeprefix("cortex-ticket-")
                break
        if not ticket_tag:
            m = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", desc_str, re.I)
            if m:
                ticket_tag = m.group(0)

        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "INSERT INTO jira_issues (issue_key, project_key, summary, labels_json, description_text, ticket_tag) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (f"TMP-{id(body)}", proj, summary, json.dumps(labels), desc_str, ticket_tag),
                )
                seq = cur.lastrowid or 0
                key = f"{proj}-{seq}"
                conn.execute("UPDATE jira_issues SET issue_key = ? WHERE seq = ?", (key, seq))
                conn.commit()
                return {"id": str(10000 + seq), "key": key, "self": f"{self.base_url}/rest/api/3/issue/{seq}"}
            finally:
                conn.close()

    def _search_jql(self, jql: str) -> Dict[str, Any]:
        # Extract ticket UUID or label from JQL query
        m_label = re.search(r'cortex-ticket-([0-9a-f-]+)', jql, re.I)
        m_uuid = re.search(r'([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})', jql, re.I)
        tid = m_label.group(1) if m_label else (m_uuid.group(1) if m_uuid else "")
        issues: List[Dict[str, Any]] = []
        if tid:
            with self._lock:
                conn = self._connect()
                try:
                    rows = conn.execute(
                        "SELECT seq, issue_key, summary, labels_json FROM jira_issues "
                        "WHERE ticket_tag = ? OR labels_json LIKE ? OR description_text LIKE ?",
                        (tid, f"%{tid}%", f"%{tid}%"),
                    ).fetchall()
                    for seq, key, summary, labels_json in rows:
                        issues.append({
                            "id": str(10000 + seq),
                            "key": key,
                            "fields": {
                                "summary": summary,
                                "labels": json.loads(labels_json),
                                "issuetype": {"name": "Task"},
                            },
                        })
                finally:
                    conn.close()
        return {"issues": issues, "total": len(issues)}

    def start(self) -> str:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: Any) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                if parsed.path == "/rest/api/3/myself":
                    self._send_json(200, {"accountId": "eval-jira-bot", "displayName": "Eval Jira Stub"})
                elif parsed.path == "/rest/api/3/project":
                    self._send_json(200, [{"key": stub.project_key, "name": "Cortex Eval Project"}])
                elif parsed.path == "/rest/api/3/issue/createmeta":
                    self._send_json(200, {
                        "projects": [{
                            "key": stub.project_key,
                            "issuetypes": [{"name": "Task"}, {"name": "Incident"}, {"name": "[System] Service request"}],
                        }]
                    })
                elif parsed.path in ("/rest/api/3/search/jql", "/rest/api/3/search"):
                    jql = (qs.get("jql") or [""])[0]
                    self._send_json(200, stub._search_jql(jql))
                else:
                    self._send_json(404, {"error": f"Unknown path {parsed.path}"})

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw)
                if parsed.path == "/rest/api/3/issue":
                    self._send_json(201, stub._create_issue(body))
                elif parsed.path in ("/rest/api/3/search/jql", "/rest/api/3/search"):
                    self._send_json(200, stub._search_jql(str(body.get("jql") or "")))
                else:
                    self._send_json(404, {"error": f"Unknown POST path {parsed.path}"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
