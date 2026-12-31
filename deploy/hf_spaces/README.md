---
title: Craton v2 Omni-Dashboard
emoji: "🧠"
colorFrom: cyan
colorTo: indigo
sdk: docker
app_port: 8080
pinned: false
---

# Craton v2 — Hugging Face Spaces Deployment

This Space runs the hardened **Craton v2 (`v1.0.0`)** Docker image (`Dockerfile`) serving:
- Omni-Dashboard v2 (live SSE streaming, Proof Tree & Ponder visualizer, VSA/MDL explorer, Conjecture Sandbox, inline SVG benchmark charts)
- Sandboxed Math World (`AST + SymPy`) & Code World (`gcc -std=c11 -Wall -Wextra -Werror` + AST-allowlisted Python)

## Secrets to Configure in Space Settings
- `CRATON_ADMIN_TOKEN`: Strong random Bearer token protecting `POST /api/admin/evolve`, `POST /api/admin/save`, `/evolve`, and `/verify-code`.

## Local Self-Host Equivalent
```bash
CRATON_ADMIN_TOKEN="$(openssl rand -hex 24)" docker compose up --build
```
