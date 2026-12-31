import json
from pathlib import Path

import craton_server
from craton_v2 import __version__


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_omni_dashboard_v2_html_js_and_csp_safety():
    client = craton_server.app.test_client()
    r = client.get("/")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert 'role="tablist"' in html
    assert 'role="tabpanel"' in html
    assert "Proof &amp; Ponder" in html
    assert "Conjecture Sandbox" in html
    assert "https://fonts.googleapis.com" not in html  # zero external CDN leak

    csp = r.headers.get("Content-Security-Policy", "")
    assert "script-src 'self'" in csp and "'unsafe-inline'" not in csp
    assert r.headers.get("Cross-Origin-Resource-Policy") == "same-origin"
    assert "Permissions-Policy" in r.headers

    js_src = (REPO_ROOT / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js_src
    assert "/api/chat/stream" in js_src
    assert "/api/v1/public/benchmarks" in js_src
    assert "/api/v1/public/memory/search" in js_src


def test_public_benchmarks_memory_search_and_sse_streaming():
    client = craton_server.app.test_client()

    rb = client.get("/api/v1/public/benchmarks")
    assert rb.status_code == 200
    bdata = rb.get_json()
    assert bdata["version"] == __version__
    assert bdata["shootout"] is not None
    assert bdata["kaggle_eval_card"] is not None
    assert bdata["cross_world_transfer"] is not None

    # Populate one verified episode through SSE stream
    rs = client.post("/api/chat/stream", json={"message": "/bridge EVAL (3 + 4) * 5"})
    assert rs.status_code == 200
    assert rs.mimetype == "text/event-stream"
    stream_body = rs.get_data(as_text=True)
    assert "event: stage" in stream_body
    assert "event: delta" in stream_body
    assert "event: done" in stream_body
    assert "VERIFIED [SYMPY]" in stream_body

    rm = client.post("/api/v1/public/memory/search", json={"query": "EVAL (3 + 4) * 5", "top_k": 3})
    assert rm.status_code == 200
    mdata = rm.get_json()
    assert mdata["total_episodes"] >= 1
    assert any("35" in str(h.get("solution", "")) for h in mdata["hits"])


def test_release_docs_container_configs_and_notebook_valid():
    for rel in (
        "docs/ARCHITECTURE.md",
        "docs/LEADERBOARD.md",
        "MODEL_CARD.md",
        "Dockerfile",
        ".dockerignore",
        "docker-compose.yml",
        "deploy/cloudrun.yaml",
        "deploy/hf_spaces/README.md",
        "deploy/vercel.json",
        "notebooks/craton_v2_quickstart.ipynb",
    ):
        p = REPO_ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty release artifact: {rel}"

    # Validate vercel.json and notebook JSON + Python cell syntax
    json.loads((REPO_ROOT / "deploy" / "vercel.json").read_text(encoding="utf-8"))
    nb = json.loads((REPO_ROOT / "notebooks" / "craton_v2_quickstart.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            filtered = "\n".join(ln for ln in code.splitlines() if not ln.lstrip().startswith(("!", "%")))
            compile(filtered, f"quickstart_cell_{idx}.py", "exec")
