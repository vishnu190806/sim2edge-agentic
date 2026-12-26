# Sim2Edge-Agentic — Persistent Engineering Constitution

## Hardware & OS Constraints (Hard Limits)
- Host: Acer Predator Helios Neo 16 (PHN16-72), i9-14900HX, RTX 4070 Laptop (8 GB VRAM, SM 8.9), 16 GB DDR5 RAM.
- OS: Bare-metal Fedora KDE Plasma (200 GB Btrfs root; keeping all project data on native Linux Btrfs).
- VRAM ceiling: Total concurrent System 1 + System 2 must stay <= 6.5 GB VRAM.
- RAM ceiling: Total active stack must stay <= 10.5 GB RAM.
- Storage layout (STRICT):
  - HOT (Linux Btrfs, repo-local): git repo, `.venv`, SQLite WAL databases (LangGraph checkpoints, Phoenix, batch telemetry), Qdrant HNSW indexes. NEVER place hot/SQLite/Qdrant paths on any NTFS mount (e.g., `/mnt/win` or `/mnt/win_data`).
  - COLD (Linux Btrfs, `~/.cache/sim2edge_cold`, overridable via `SIM2EDGE_COLD_DIR`): GGUF weights, Hugging Face caches, `mujoco_menagerie` UR5e, Anomaly-ShapeNet `.obj` meshes, raw NASA/MIL PDFs, Real-IAD offline subsets.
- Containers: Use rootless `podman` / `podman compose`. Never assume Docker Desktop.
- Python toolchain: Python 3.12 + `uv` (`pyproject.toml` + `uv.lock`). Never use bare `pip install`.

## Audited Late-2026 Tech Stack (DO NOT Substitute Deprecated or Copyleft Tools)

### System 1 — Edge Reflex Loop (Target <= 10 ms/frame)
- Simulator: MuJoCo (`mujoco_menagerie` UR5e, BSD-3-Clause). Run inference/eval in a SINGLE `MUJOCO_GL=egl` process (NEVER spawn parallel EGL workers — triggers Linux NVIDIA Issue #3444 deadlock). Train RL on a vectorized CPU analytic visibility/glare proxy.
- Differential IK & Safety: `mink>=1.5.0` (Apache 2.0, `daqp` solver) with `FrameTask`, `PostureTask`, `ConfigurationLimit`, `VelocityLimit`, and `CollisionAvoidanceLimit`.
- Segmentation: `RF-DETR-Seg-Nano` (Apache 2.0) exported to TensorRT 10 FP16. NEVER use Ultralytics YOLO11/YOLO26 (AGPL-3.0 copyleft).
- Anomaly Detection: Anomalib `>=2.9.0` `EfficientAd` (size `S`, Apache 2.0) with mandatory `batch_size=1` and v2 `ImageBatch` API (`.pred_score`, `.pred_label`, `.anomaly_map`), compiled to TensorRT 10 FP16. Do not use `Patchcore` as the online model.
- Active-Vision RL: Stable-Baselines3 SAC on a 24-dim state vector outputting spherical deltas `(d_theta, d_phi, d_r)` aimed at the ROI.
- 3D Assets: `Anomaly-ShapeNet` (CC BY 4.0) + procedural metallic PCB MJCF + Poly Haven CC0 PBR/HDRI. NEVER bundle MVTec AD (CC BY-NC-SA 4.0) in the app.

### System 2 — Cognitive Multi-Agent Quality Crew
- Local VLM: `llama.cpp` (`llama-server`) serving `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` + `mmproj-Qwen3.5-4B-BF16.gguf` (`-ctk q8_0 -ctv q8_0 -fa on --jinja -c 8192`). Screen-share fallback: `Qwen3-VL-4B-Instruct`. NEVER use `Qwen2.5-VL-7B` (overflows 8 GB VRAM with mmproj).
- Hybrid RAG: Qdrant v1.21 (rootless Podman) + FastEmbed CPU ONNX `BAAI/bge-base-en-v1.5` (NEVER `bge-m3` on CPU) + server-side `Qdrant/bm25` (`Modifier.IDF`) + `FusionQuery(Fusion.RRF)`. Keep chunks <= 512 tokens.
- RAG Corpus: Strictly U.S. Public-Domain standards (`NASA-STD-8739.1B`, `8739.4A`, `8739.6B`, NASA Workmanship Pictorial Reference, `MIL-HDBK-1916`, NIST/SEMATECH e-Handbook). NEVER ingest copyrighted IPC-A-610 or ISO PDFs.
- Orchestration: Build `src/sim2edge/baselines/raw_react.py` first, then explicit LangGraph v1 `StateGraph` (`TypedDict` state) Supervisor returning `Command[Literal[...]]` + `langchain.agents.create_agent` workers + bounded Critic rubric node (max 2 revisions). NEVER use deprecated `create_react_agent`, `AgentStatePydantic`, or unmaintained `langgraph-supervisor`.
- Persistence & HITL: `langgraph-checkpoint-sqlite>=3.1.2` (`AsyncSqliteSaver` + `AsyncSqliteStore`) with `chmod 600` on SQLite DB files; enforce LangGraph `interrupt()` / `Command(resume=...)` before any `quarantine_lot` or `halt_conveyor_line` call.
- MCP: FastMCP stateless Streamable HTTP (`/mcp`) with explicit `ToolAnnotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`). Prefer `langchain[mcp]>=1.4.0` (`MCPAdapter`); fallback to `langchain-mcp-adapters` (`MultiServerMCPClient`, `transport="http"`) if beta conflicts occur.
- 4-Layer Guardrails (NO Colang / NeMo Guardrails):
  1. Mink QP kinematic + collision limits.
  2. Visual Prompt-Injection Shield: OCR + `Horizon-Labs/prompt-injection-guard-small` pinned to `revision="v2.7.2"` (Q8 ONNX CPU, Apache 2.0). Run STRICTLY on untrusted OCR text extracted from camera frames—NEVER on internal SOPs or MCP tool schemas.
  3. FastMCP `ToolAnnotations` + `sqlglot` read-only `SELECT` AST validator + HITL `interrupt()`.
  4. `llama-server` GBNF JSON schema + Pydantic v2 strict validation + Critic rubric.
- Observability: Arize Phoenix v15 (`arizephoenix/phoenix:15.1.0-nonroot`, rootless Podman) + OpenInference LangChain & MCP instrumentation.
- Evals & CI: `ragas>=0.4.4` using `ragas.metrics.collections` with async `await metric.ascore(...)` and `llm_factory` (NEVER `ragas.evaluate()` on v0.4 collections). Set explicit `ALLOW_LOCAL_FILE_ACCESS` + `ALLOWED_IMAGE_BASE_DIR` for CVE-2026-6587. Rate-limit Groq free-tier external judge (`openai/gpt-oss-120b` / `qwen/qwen3.8-27b`) to <= 10 RPM / 100 RPD using `asyncio.Semaphore(1)` + 6.5s pacing + `retry-after` backoff, or split across Groq + Cerebras.

## Coding & Verification Standards
- Strict typing (`mypy` / `ruff`), Pydantic v2 models at every boundary, deterministic seeds (`seed=42`) in tests/evals.
- Never silently swallow errors or mock away hardware/API checks without labeling them clearly in tests.
- Every task must end with runnable `uv run pytest` verification and zero lint errors (`uv run ruff check .`).

## Git & Commit Discipline (Mandatory)
- Use Conventional Commits (`feat(scope):`, `fix(scope):`, `test(scope):`, `refactor(scope):`, `docs:`, `chore:`).
- Keep commits atomic and scoped to one verified milestone. Never dump unrelated changes into one giant commit.
- NEVER commit secrets (`.env`, API keys), model binaries (`*.gguf`, `*.onnx`, `*.engine`, `*.pt`), SQLite databases (`*.db*`), datasets, or `.venv/`.
- Before committing, ALWAYS verify `git status`, `uv run ruff check .`, and `uv run pytest -q` pass with zero errors.
- Do NOT run `git push` unless explicitly instructed in the prompt; stop after committing cleanly so the user can review `git log -1 --stat` and push.
