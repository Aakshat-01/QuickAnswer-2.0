"""FastAPI full-stack endpoint tests: auth, universal file upload, chats, isolation, and WebSocket."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.deps import reset_singletons
from shared.llm import LLMResult


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SECRET_KEY", "test-jwt-secret-key-with-at-least-32-bytes")
    monkeypatch.setenv("OWNER_EMAILS", "owner@example.com")
    reset_singletons()
    app = create_app()
    with TestClient(app) as tc:
        yield tc
    reset_singletons()


def _register_and_headers(client: TestClient, email: str, password: str = "Password123") -> dict[str, str]:
    res = client.post(
        "/api/auth/register",
        json={"email": email, "password": password, "name": email.split("@")[0]},
    )
    assert res.status_code == 200
    token = res.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_every_protected_route_requires_auth(client: TestClient):
    routes = [
        ("GET", "/api/auth/me"),
        ("GET", "/api/documents"),
        ("GET", "/api/documents/d1"),
        ("DELETE", "/api/documents/d1"),
        ("POST", "/api/chats"),
        ("GET", "/api/chats"),
        ("GET", "/api/chats/c1/messages"),
        ("DELETE", "/api/chats/c1"),
        ("GET", "/api/usage"),
        ("POST", "/api/eval/run"),
        ("GET", "/api/eval/runs/latest"),
    ]
    for method, path in routes:
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}"


def test_auth_register_login_and_file_upload_rag_flow(client: TestClient):
    headers_a = _register_and_headers(client, "alice@example.com")
    headers_b = _register_and_headers(client, "bob@example.com")

    # Login works
    login_res = client.post(
        "/api/auth/login", json={"email": "alice@example.com", "password": "Password123"}
    )
    assert login_res.status_code == 200
    assert login_res.json()["user"]["email"] == "alice@example.com"

    # Reject binary file
    bad = client.post(
        "/api/documents/upload",
        headers=headers_a,
        files={"file": ("image.png", b"\x89PNG\r\n\x1a\n", "image/png")},
    )
    assert bad.status_code == 400

    # Upload a markdown/text file and verify RAG ingestion + cross-user isolation + WebSocket chat
    with patch("shared.llm.LLMClient.embed_texts") as mock_embed_texts, patch(
        "shared.llm.LLMClient.embed_query"
    ) as mock_embed_query, patch("shared.llm.LLMClient.chat_completion") as mock_chat:
        mock_embed_texts.side_effect = lambda texts, batch_size=100: (
            np.ones((len(texts), 4), dtype=np.float32),
            "gemini-embedding-001",
        )
        mock_embed_query.return_value = np.ones((4,), dtype=np.float32)
        mock_chat.side_effect = [
            LLMResult(text='{"route": "DOC_QA", "reason": "doc"}', provider="groq", model="m"),
            LLMResult(
                text="The project budget limit is $0 using free tier [1].",
                provider="groq",
                model="m",
                prompt_tokens=50,
                completion_tokens=15,
            ),
            LLMResult(
                text='{"claims": [{"claim": "budget limit is $0", "chunkIndex": 1, "verdict": "PASS"}]}',
                provider="gemini",
                model="m",
            ),
        ]

        up = client.post(
            "/api/documents/upload",
            headers=headers_a,
            files={
                "file": (
                    "notes.md",
                    b"# QuickAnswer Policy\nThe project budget limit is $0 using free tier services only.\n",
                    "text/markdown",
                )
            },
        )
        assert up.status_code == 200
        doc_id = up.json()["documentId"]

        doc_detail = client.get(f"/api/documents/{doc_id}", headers=headers_a)
        assert doc_detail.status_code == 200
        assert doc_detail.json()["status"] == "READY"
        assert doc_detail.json()["chunkCount"] >= 1

        # Cross-user access blocked
        assert client.get(f"/api/documents/{doc_id}", headers=headers_b).status_code == 404

        # Create chat & ask over SSE POST /api/chats/{chat_id}/messages
        chat_res = client.post("/api/chats", headers=headers_a, json={"documentIds": [doc_id]})
        chat_id = chat_res.json()["chatId"]

        with client.stream(
            "POST",
            f"/api/chats/{chat_id}/messages",
            headers=headers_a,
            json={"question": "What is the project budget limit?"},
        ) as sse_res:
            assert sse_res.status_code == 200
            assert "text/event-stream" in sse_res.headers["content-type"]
            raw_sse = "".join(sse_res.iter_text())

        import json
        events = []
        for block in raw_sse.strip().split("\n\n"):
            for line in block.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))

        done_frame = events[-1]
        assert done_frame["type"] == "done"
        assert done_frame["agentRoute"] == "DOC_QA"
        assert len(done_frame["citations"]) == 1
        assert done_frame["citations"][0]["filename"] == "notes.md"

        msgs = client.get(f"/api/chats/{chat_id}/messages", headers=headers_a).json()["messages"]
        assert len(msgs) == 2
        assert msgs[1]["citations"][0]["section"] == "Lines 1-2"


def test_eval_owner_only_check(client: TestClient):
    user_headers = _register_and_headers(client, "user@example.com")
    owner_headers = _register_and_headers(client, "owner@example.com")

    assert client.post("/api/eval/run", headers=user_headers, json={"datasetVersion": "v1"}).status_code == 403
    with patch("api.routes_eval.run_evaluation"):
        res = client.post("/api/eval/run", headers=owner_headers, json={"datasetVersion": "v1"})
        assert res.status_code == 200
        assert res.json()["status"] == "RUNNING"


def test_upload_oversize_over_10mb_returns_400(client: TestClient):
    headers = _register_and_headers(client, "sizecheck@example.com")
    oversize_payload = b"a" * (10 * 1024 * 1024 + 1)
    res = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("big.txt", oversize_payload, "text/plain")},
    )
    assert res.status_code == 400
    assert "10 MB" in res.json()["error"]


def test_refresh_token_rotation_and_logout(client: TestClient):
    reg = client.post(
        "/api/auth/register",
        json={"email": "rotate@example.com", "password": "Password123", "name": "Rotate"},
    )
    assert reg.status_code == 200
    data = reg.json()
    assert data["expiresIn"] == 1800
    old_refresh = data["refreshToken"]
    assert old_refresh

    # First refresh rotates and returns a new refresh token
    ref1 = client.post("/api/auth/refresh", json={"refreshToken": old_refresh})
    assert ref1.status_code == 200
    new_refresh = ref1.json()["refreshToken"]
    assert new_refresh != old_refresh

    # Reusing the old rotated refresh token is rejected with 401 and revokes active tokens
    reused = client.post("/api/auth/refresh", json={"refreshToken": old_refresh})
    assert reused.status_code == 401
    revoked_new = client.post("/api/auth/refresh", json={"refreshToken": new_refresh})
    assert revoked_new.status_code == 401

    # Fresh login + logout invalidates the refresh token
    login = client.post(
        "/api/auth/login",
        json={"email": "rotate@example.com", "password": "Password123"},
    )
    assert login.status_code == 200
    rt = login.json()["refreshToken"]
    out = client.post("/api/auth/logout", json={"refreshToken": rt})
    assert out.status_code == 200
    assert client.post("/api/auth/refresh", json={"refreshToken": rt}).status_code == 401


def test_pdf_docx_csv_ready_scanned_pdf_failed_and_two_file_chat(client: TestClient):
    import io
    import json
    import zipfile
    from eval.sample_docs import build_minimal_pdf

    headers = _register_and_headers(client, "multidoc@example.com")

    valid_pdf = build_minimal_pdf(
        [
            "Project Orion uses PostgreSQL and FastAPI for backend APIs. " * 6,
            "Project Orion deploys with zero paid cloud services. " * 5,
        ]
    )
    scanned_pdf = build_minimal_pdf(["Scan"])

    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Project Zephyr uses React and TypeScript on the frontend.</w:t></w:r></w:p></w:body></w:document>",
        )

    csv_bytes = b"service,owner\nBilling,Alice\nSearch,Bob\n"

    with patch("shared.llm.LLMClient.chat_completion") as mock_chat:
        up_pdf = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("orion.pdf", valid_pdf, "application/pdf")},
        )
        up_docx = client.post(
            "/api/documents/upload",
            headers=headers,
            files={
                "file": (
                    "zephyr.docx",
                    docx_buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        up_csv = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("owners.csv", csv_bytes, "text/csv")},
        )
        up_scan = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("scan.pdf", scanned_pdf, "application/pdf")},
        )

        pdf_id = up_pdf.json()["documentId"]
        docx_id = up_docx.json()["documentId"]
        csv_id = up_csv.json()["documentId"]
        scan_id = up_scan.json()["documentId"]

        d_pdf = client.get(f"/api/documents/{pdf_id}", headers=headers).json()
        d_docx = client.get(f"/api/documents/{docx_id}", headers=headers).json()
        d_csv = client.get(f"/api/documents/{csv_id}", headers=headers).json()
        d_scan = client.get(f"/api/documents/{scan_id}", headers=headers).json()

        assert d_pdf["status"] == "READY" and d_pdf["pages"] == 2 and d_pdf["chunkCount"] >= 2
        assert d_docx["status"] == "READY" and d_docx["chunkCount"] >= 1
        assert d_csv["status"] == "READY" and d_csv["chunkCount"] >= 1
        assert d_scan["status"] == "FAILED"
        assert "scanned" in (d_scan["error"] or "").lower()

        # Chat with 2 attached files (PDF + DOCX), plus follow-up and unanswerable refusal
        chat_id = client.post(
            "/api/chats", headers=headers, json={"documentIds": [pdf_id, docx_id]}
        ).json()["chatId"]

        mock_chat.side_effect = [
            LLMResult(text='{"route": "DOC_QA", "reason": "docs"}', provider="groq", model="m"),
            LLMResult(
                text="Orion uses FastAPI [1] and Zephyr uses React [2].",
                provider="groq",
                model="m",
            ),
            LLMResult(
                text='{"claims": [{"claim": "Orion uses FastAPI", "chunkIndex": 1, "verdict": "PASS"}, {"claim": "Zephyr uses React", "chunkIndex": 2, "verdict": "PASS"}]}',
                provider="gemini",
                model="m",
            ),
            # Follow-up turn: rewrite + router + answer + validator judge
            LLMResult(text="What frontend stack does Project Zephyr use?", provider="groq", model="m"),
            LLMResult(text='{"route": "DOC_QA", "reason": "docs"}', provider="groq", model="m"),
            LLMResult(text="Zephyr uses React and TypeScript [1].", provider="groq", model="m"),
            LLMResult(
                text='{"claims": [{"claim": "Zephyr uses React and TypeScript", "chunkIndex": 1, "verdict": "PASS"}]}',
                provider="gemini",
                model="m",
            ),
            # Unanswerable turn: rewrite + router (DocAgent refuses without calling LLM)
            LLMResult(text="quantum entanglement superconductivity neutrino flux", provider="groq", model="m"),
            LLMResult(text='{"route": "DOC_QA", "reason": "docs"}', provider="groq", model="m"),
        ]

        with client.stream(
            "POST",
            f"/api/chats/{chat_id}/messages",
            headers=headers,
            json={"question": "Compare Orion backend and Zephyr frontend"},
        ) as s1:
            raw1 = "".join(s1.iter_text())
        events1 = [
            json.loads(line[6:])
            for block in raw1.strip().split("\n\n")
            for line in block.splitlines()
            if line.startswith("data: ")
        ]
        done1 = events1[-1]
        assert done1["type"] == "done"
        assert {c["filename"] for c in done1["citations"]} == {"orion.pdf", "zephyr.docx"}

        with client.stream(
            "POST",
            f"/api/chats/{chat_id}/messages",
            headers=headers,
            json={"question": "What about its frontend?"},
        ) as s2:
            raw2 = "".join(s2.iter_text())
        events2 = [
            json.loads(line[6:])
            for block in raw2.strip().split("\n\n")
            for line in block.splitlines()
            if line.startswith("data: ")
        ]
        assert "React" in events2[-1]["text"]

        # Unanswerable query (nothing clears 0.30 similarity floor -> honest refusal without LLM)
        with client.stream(
            "POST",
            f"/api/chats/{chat_id}/messages",
            headers=headers,
            json={"question": "quantum entanglement superconductivity neutrino flux"},
        ) as s3:
            raw3 = "".join(s3.iter_text())
        events3 = [
            json.loads(line[6:])
            for block in raw3.strip().split("\n\n")
            for line in block.splitlines()
            if line.startswith("data: ")
        ]
        assert "could not find" in events3[-1]["text"].lower()
        assert events3[-1]["citations"] == []

