# Diabetes Risk Assessment Assistant

An educational Agentic AI application built with **LangGraph** that dynamically selects between a **Machine Learning classification model**, a **ChromaDB vector database**, and a **Neo4j knowledge graph** inside an iteration-bounded agent loop (maximum 5 iterations per turn) to provide grounded diabetes risk estimates and educational health information.

> **Medical Disclaimer:** This application is for **educational purposes only**. It is **not** a medical device, clinical diagnostic tool, or treatment advisor. ML risk thresholds are not clinically validated. Always consult a qualified healthcare professional for medical advice, diagnosis, or treatment.

---

## System Architecture

The editable [full system diagram](architecture_diagram.mmd) covers the CLI, environment configuration, Groq and Gemini, the LangGraph agent, the tool wrappers, all three data tools, and the persistent Neo4j Compose service.

The [internal LangGraph diagram](Agent/graph_structure.mmd) is generated from the compiled graph. It shows only the `llm`, `tools`, and `limit_final` nodes and their routing. It does not show the CLI, provider clients, Python tool implementations, or external database services. The full architecture describes how those pieces connect around the graph; the internal diagram describes the graph's state transitions.

### How the Agent Loop Works
1. **CLI (`main.py`)** accepts user input, preserves conversation `history` across turns, and invokes `run_agent()` from [`Agent/graph.py`](Agent/graph.py).
2. **LLM Node (`Agent/nodes.py`)** runs the configured primary LLM (`ChatGroq` by default) with Gemini as a runtime fallback for transient network, timeout, rate-limit, and server errors. Authentication, permission, invalid-model, and malformed-request errors are returned without failover. The model decides dynamically whether to call one or more tools, ask for missing measurements (`[ASK_USER]`), or return a grounded final answer.
3. **Conditional Routing (`route_after_llm`)** stops early if no tools are requested; otherwise routes to **`tools_node`** (`Tool_Layer/tool_node.py`).
4. **Tool Execution (`Tool_Layer/agent_tools.py`)** validates inputs, executes the requested tool(s), logs each step via `Tool_Layer/iteration_logger.py`, and returns unified JSON (`{"status": "success" | "error", ...}`).
5. **Iteration Guard (`route_after_tools`)** allows up to **5 iterations** per turn; if iteration 5 completes with tool calls, `limit_final_node` produces a grounded summary of what was found and what remains unresolved.

---

## Technology Stack

- **Orchestration:** Python, `langgraph`, `langchain-core`, `pydantic`
- **LLM Providers:** Groq (`langchain-groq`), Google Gemini (`langchain-google-genai`), `python-dotenv`
- **ML Classification:** `scikit-learn`, `xgboost`, `pandas`, `numpy`, `joblib`
- **Vector Database:** `chromadb`, `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Graph Database:** `neo4j` (Bolt / AuraDB)

---

## Repository Structure

```text
Diabetes/
├── main.py                              # Terminal CLI chat interface (Member 6)
├── requirements.txt                     # Unified project dependencies
├── .env.example                         # Environment configuration template (Member 6)
├── architecture_diagram.mmd             # Full system architecture Mermaid source (Member 6)
├── README.md                            # Project documentation (Member 6)
├── Agent/                               # LangGraph agent core & LLM config (Members 4 & 6)
│   ├── graph.py                         # StateGraph definition, run_agent(), export_graph_structure()
│   ├── nodes.py                         # llm_node, tools_node, limit_final_node, conditional routers
│   ├── state.py                         # AgentState schema & MAX_ITERATIONS = 5
│   ├── llm_config.py                    # Groq primary + Gemini fallback configuration (Member 6)
│   ├── system_prompt.txt                # Grounded assistant & safety instructions (Member 6)
│   ├── graph_structure.mmd              # Exported LangGraph node-edge Mermaid diagram
│   ├── test_agent_mock.py               # Mocked LangGraph test suite
│   ├── try_agent.py                     # Earlier developer CLI helper
│   ├── run_log_mock_tools.txt           # Mocked agent test log
│   └── logs/iteration_log_real_tools.txt
├── Tool_Layer/                          # LangChain tool wrappers & logger (Member 5)
│   ├── agent_tools.py                   # predict_diabetes_risk, search_documents, query_graph
│   ├── tool_node.py                     # Safe tool executor & Pydantic ValidationError handler
│   ├── iteration_logger.py              # Iteration console + file logger
│   ├── mock_tools.py                    # Development mock tools
│   ├── test_tool_node.py                # Tool node standalone test
│   └── logs/iteration_log.txt
├── data/                                # ML classification tool (Member 1)
│   ├── diabetes.csv                     # Training dataset
│   ├── train_model.py                   # Balanced XGBoost training pipeline
│   ├── ml_tool.py                       # predict_diabetes_risk(patient_data)
│   ├── model.joblib                     # Trained Balanced XGBoost pipeline
│   ├── feature_schema.json              # Feature names, class labels, risk thresholds
│   ├── test_ml_tool.py                  # ML standalone test
│   └── standalone_run_log.txt
├── ChromaDB/                            # Vector database tool (Member 2)
│   ├── source_docs/                     # 10 curated NIDDK/WHO/CDC markdown files
│   ├── sources.md                       # Document register and safety notes
│   ├── build_vectordb.py                # Chunker, embedder, persistent ChromaDB builder
│   ├── vector_tool.py                   # search_diabetes_knowledge()
│   ├── chroma_db/                       # Persisted ChromaDB SQLite + HNSW index
│   ├── standalone_run.py                # Vector DB verification script
│   └── standalone_run.log
├── Neo4j/                               # Knowledge graph tool (Member 3)
│   ├── data/nodes.csv                   # 28 entities (Condition, Symptom, RiskFactor, Test)
│   ├── data/relationships.csv           # 53 relationships
│   ├── setup_graph.py                   # Idempotent MERGE loader script
│   ├── graph_tool.py                    # query_graph(entity_name)
│   ├── graph_vocabulary.json            # Valid graph entity names by label
│   ├── schema.md / schema.png           # Graph schema documentation
│   └── logs/graph_tool_run_log.txt
├── scripts/
│   ├── configure_env.py                 # Hidden local credential setup
│   ├── start_neo4j.ps1 / stop_neo4j.ps1 # Persistent local Neo4j controls
│   ├── check_neo4j.py / check_neo4j.ps1 # Authenticated readiness check
│   ├── verify_llm_providers.py           # Live provider and tool-call checks
│   └── run_demo_conversations.py        # Runs 6 scenarios and writes timestamped logs
├── tests/
│   └── test_member6_integration.py      # Unit & integration tests for Member 6 components
└── logs/
    ├── demo_conversations.log           # Historical six-scenario transcript
    ├── demo_conversations_<run>.log     # Timestamped current run or preflight status
    └── real_agent_tools_<run>.*         # Real-tool agent results and iteration trace
```

---

## Prerequisites

- **Python:** 3.10+ (verified here with Python 3.14.4)
- **API keys:** Groq is required for the default primary. A Google Gemini key enables fallback. To use Gemini as primary, set `PRIMARY_PROVIDER=gemini` and configure `GOOGLE_API_KEY` (or `GEMINI_API_KEY`).
- **Docker Desktop:** Required for the persistent local Neo4j service.
- **Neo4j:** Neo4j 5.26 Community runs locally through Docker Compose at `bolt://localhost:7687`.

---

## Installation

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install project dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. *(Optional, only if rebuilding ChromaDB from `ChromaDB/source_docs/`)*:
   ```powershell
   python ChromaDB/build_vectordb.py
   ```
   > **Note:** On the first run of ChromaDB search, `sentence-transformers` downloads `all-MiniLM-L6-v2` from HuggingFace into the local cache (`~/.cache/huggingface`). Once cached, you can set `HF_HUB_OFFLINE=1` to run offline without hub network checks.
4. Configure local settings and start the persistent Neo4j service. The utility prompts for provider keys with hidden input. Press Enter when a key is unavailable; its value remains unset. For a new database it generates and stores a strong Neo4j password without displaying it:
   ```powershell
   python scripts/configure_env.py
   .\scripts\start_neo4j.ps1
   .\scripts\check_neo4j.ps1
   ```
   `docker-compose.yml` pins Neo4j 5.26 Community, binds Browser and Bolt to localhost ports 7474 and 7687, and uses named persistent volumes for `/data` and `/logs`. Its `unless-stopped` policy restarts the container when Docker Desktop starts. Existing containers and volumes are reused; the scripts do not remove them.
5. Seed or update the graph from the repository root. `MERGE` keeps repeated runs idempotent and existing graph data is preserved:
   ```powershell
   python Neo4j/setup_graph.py
   ```
   Confirm the real graph query:
   ```powershell
   python -c "from Neo4j.graph_tool import query_graph; import json; print(json.dumps(query_graph('Prediabetes'), indent=2))"
   ```
   Stop and restart without deleting its container or volume:
   ```powershell
   .\scripts\stop_neo4j.ps1
   .\scripts\start_neo4j.ps1
   ```

---

## Environment Setup & LLM Provider Configuration

1. Run the local setup utility from a terminal:
   ```powershell
   python scripts/configure_env.py
   ```
   It creates the root `.env`, preserves existing settings, prompts for `GROQ_API_KEY` and `GOOGLE_API_KEY`/`GEMINI_API_KEY` using hidden input, and never prints entered values. Leave either prompt blank if that key is unavailable. The utility leaves missing keys unset, reports which live tests are blocked, and does not modify unrelated process environment variables. On Windows it restricts `.env` access to the current account when `icacls` is available. `.env` is gitignored and must never be committed.
2. The default provider settings written to `.env` are:
   ```env
   PRIMARY_PROVIDER=groq
   PRIMARY_MODEL=openai/gpt-oss-20b
   FALLBACK_PROVIDER=gemini
   FALLBACK_MODEL=gemini-3.5-flash-lite
   GOOGLE_GENAI_USE_VERTEXAI=false
   GOOGLE_CLOUD_PROJECT=

   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   ```
   The utility writes API key and database password values locally without displaying them. If a project database or volume already exists but its password is missing from `.env`, the utility prompts locally for the existing password and does not replace it.

### How [`Agent/llm_config.py`](Agent/llm_config.py) Works
- **`get_primary_llm()`** builds the configured primary provider (default: `ChatGroq` using `PRIMARY_MODEL`).
- **`get_fallback_llm()`** builds the configured fallback provider (default: `ChatGoogleGenerativeAI` using `FALLBACK_MODEL`; set `FALLBACK_PROVIDER=none` to disable).
- **`get_llms()`** returns `(primary, fallback)` for Member 4's `build_graph()`:
  - With the default configuration, Groq is primary and Gemini is attached via `.with_fallbacks(...)` in `Agent/graph.py` for transient connection, timeout, rate-limit, and server errors.
  - Authentication, permission, invalid-model, and malformed-request errors do not trigger failover. The error is surfaced without logging provider exception details or credentials.
  - A missing primary key is a configuration error and stops initialization even when the fallback key exists. Set `PRIMARY_PROVIDER=none` explicitly to use only the configured fallback.
  - A missing fallback key emits a warning and leaves the primary active, with runtime failover unavailable.
  - If no selected provider can initialize, `get_llms()` raises a safe error naming the missing key setting without including key values.
- **`get_llm(temperature=None, tools=None)`** returns a single runnable model with optional tool binding and automatic fallback chaining.
- **Vertex AI Express Mode note:** Keep `GOOGLE_GENAI_USE_VERTEXAI=false` for standard Google AI Studio keys; set `GOOGLE_GENAI_USE_VERTEXAI=true` (and `GOOGLE_CLOUD_PROJECT` if required) only if explicitly targeting Vertex AI.
- The configured Groq model, `openai/gpt-oss-20b`, is currently listed by Groq as supporting local tool use. Google documents the configured Gemini model ID, `gemini-3.5-flash-lite`. These are capability and model-catalog checks; only the live provider verifier can confirm access for a particular account. See the [Groq model capability page](https://console.groq.com/docs/model/openai/gpt-oss-20b), [Groq local tool-use docs](https://console.groq.com/docs/tool-use/overview), and [Google Gemini model/pricing catalog](https://ai.google.dev/gemini-api/docs/pricing).

### Persistent Neo4j controls

Run these from PowerShell at the repository root:

```powershell
.\scripts\start_neo4j.ps1
.\scripts\check_neo4j.ps1
python Neo4j/setup_graph.py
.\scripts\stop_neo4j.ps1
```

`start_neo4j.ps1` starts Docker Desktop if needed, reuses a healthy `diabetes-neo4j` container, starts an existing stopped container without recreating it, and waits for an authenticated readiness query. `stop_neo4j.ps1` stops the container only. It does not delete containers or volumes. The data volume is named `diabetes_neo4j_data`.

---

## Running the Application

Start the interactive CLI chat interface from the repository root:

```powershell
.\.venv\Scripts\python.exe main.py
```

### CLI Commands
- Type any diabetes question or synthetic measurements and press **Enter**
- `/help` — show available commands
- `/reset` — clear conversation history and start a fresh session ID
- `exit` or `quit` — exit the CLI

---

## Running Tests & Demo Scenarios

Run the Member 6 integration tests (LLM config, prompt validation, CLI behavior, M4/M5 wiring):
```powershell
.\.venv\Scripts\python.exe tests/test_member6_integration.py
```

Run Member 4's mocked agent suite (no API keys or databases required):
```powershell
.\.venv\Scripts\python.exe Agent/test_agent_mock.py
```

Run Member 1's ML tool test:
```powershell
Push-Location data; ..\.venv\Scripts\python.exe test_ml_tool.py; Pop-Location
```

Run the ChromaDB standalone checks:
```powershell
Push-Location ChromaDB; ..\.venv\Scripts\python.exe standalone_run.py; Pop-Location
```

Run the Neo4j connectivity check and live provider checks:
```powershell
.\scripts\check_neo4j.ps1
python scripts/verify_llm_providers.py
```

Run all 6 scenarios through the configured LLM and save a new timestamped transcript and iteration log. Historical logs are never overwritten:
```powershell
python scripts/run_demo_conversations.py
```

The provider check exercises plain invocation, a local function-call round trip, and a simulated transient-primary failure followed by a live Gemini call when its key is configured. It reports missing credentials as `BLOCKED`, not as a pass.

---

## Tool Descriptions

| Tool Name (`Tool_Layer/agent_tools.py`) | Underlying Module | Purpose & Inputs |
|---|---|---|
| `predict_diabetes_risk` | [`data/ml_tool.py`](data/ml_tool.py) | Balanced XGBoost classifier returning `risk_level` (`Low`, `Moderate`, `High`), `probability`, and `predicted_class`. Requires all 8 numeric measurements (`pregnancies`, `glucose`, `blood_pressure`, `skin_thickness`, `insulin`, `bmi`, `diabetes_pedigree_function`, `age`). |
| `search_documents` | [`ChromaDB/vector_tool.py`](ChromaDB/vector_tool.py) | Semantic search over 10 curated NIDDK, WHO, and CDC documents with optional `topic` filter (`diabetes_basics`, `diabetes_types`, `symptoms`, `risk_factors`, `prevention`, `screening`, `diagnostic_tests`, `prediabetes`, `complications`) and cosine distance threshold `0.75`. |
| `query_graph` | [`Neo4j/graph_tool.py`](Neo4j/graph_tool.py) | Queries Neo4j for `Condition`, `Symptom`, `RiskFactor`, and `Test` entities and their `HAS_SYMPTOM`, `HAS_RISK_FACTOR`, `DIAGNOSED_BY`, and `CAN_LEAD_TO` relationships; returns `available_names` if an entity is not found. |

---

## Example Conversations

The saved six-scenario transcript and iteration log at `2026-12-07 13:42` are historical and were preserved. The latest live demo run is from `2026-12-07 15:37`; all six scenarios completed successfully with Groq selected, and the detailed run records are:
- [`logs/demo_conversations.log`](logs/demo_conversations.log) (historical run)
- [`logs/demo_iteration_log.txt`](logs/demo_iteration_log.txt) (historical run)
- [`logs/demo_conversations_20261207_153728_433143.log`](logs/demo_conversations_20261207_153728_433143.log) (latest six-scenario run: tool names, inputs, outputs, providers, iteration counts, and final responses)
- [`logs/demo_iteration_20261207_153728_433143.log`](logs/demo_iteration_20261207_153728_433143.log) (latest per-iteration tool and response trace)
- [`Tool_Layer/logs/iteration_log.txt`](Tool_Layer/logs/iteration_log.txt) (interactive CLI tool calls and results)
- [`logs/final_tool_agent_checks.log`](logs/final_tool_agent_checks.log) (real ML and ChromaDB tools through LangGraph with a scripted LLM)
- [`logs/final_neo4j_agent_verification.log`](logs/final_neo4j_agent_verification.log) (an earlier temporary Neo4j test run)
- [`logs/real_agent_tools_20261207_145937_549997.json`](logs/real_agent_tools_20261207_145937_549997.json) (real ML, ChromaDB, and persistent Neo4j tools through the compiled LangGraph agent with a scripted LLM; includes tool names, inputs, outputs, iteration counts, and final responses)
- [`logs/real_agent_tools_iterations_20261207_145937_549997.log`](logs/real_agent_tools_iterations_20261207_145937_549997.log) (iteration log for that run; includes the five-iteration boundary check)
- [`logs/demo_conversations_20261207_150300_552543.log`](logs/demo_conversations_20261207_150300_552543.log) (an earlier preflight before provider keys were configured; superseded by the successful 15:37 run)

The live six-scenario run completed in 15 total LLM iterations across seven user turns. Scenario 4 selected all three tools and finished in 4/5 iterations. Scenario 5 asked for missing values and then continued with the follow-up. Scenario 6 handled an invalid glucose value by returning the validation error and asking for a correction. The separate scripted-model boundary check completed exactly 5 tool iterations and returned `limit_reached`.

The live provider checks passed for Groq and Gemini plain invocations and tool-calling round trips. A simulated transient primary connection failure also successfully fell back to a live Gemini call. The failover trigger was simulated; a real outage of Groq was not induced.

Latest demo scenarios:
1. **ML Classification:** Synthetic 8-feature profile -> `predict_diabetes_risk` (`High`, `0.773`, `Positive`, 2/5 iterations).
2. **ChromaDB Retrieval:** A1C test question -> `search_documents` (`topic="diagnostic_tests"`, NIDDK ranges, 2/5 iterations).
3. **Neo4j Graph Query:** Prediabetes relationships -> `query_graph("Prediabetes")` (live persistent database, 2/5 iterations).
4. **Multi-Tool Synthesis:** Combined risk prediction, Type 2 Diabetes graph query, and prevention document retrieval (all three tools, 4/5 iterations).
5. **Missing Information (Multi-Turn):** Partial input (`glucose=135`, `age=44`) triggers `ask_user` (`1/5`), followed by user supplying the remaining values and receiving an ML estimate (2/5 iterations).
6. **Invalid Input / Tool Error:** Out-of-range `glucose=900` returns validation error `glucose=900.0 is outside the valid range 40-500.` and the agent asks the user for a corrected value without crashing.

---

## Known Limitations

- **Clinical Validity:** ML probability cutoffs (`<0.30` Low, `0.30–0.60` Moderate, `>=0.60` High in [`data/feature_schema.json`](data/feature_schema.json)) are **not clinically validated**, and the Pima-style model is trained on a small historical dataset (`data/diabetes.csv`).
- **Neo4j Service Dependency:** `query_graph` requires an active Neo4j database loaded via `Neo4j/setup_graph.py` and matching credentials in `.env`. With no password configured it returns a configuration error; when the database is stopped it returns a connection error, and the agent can use `search_documents` or report the unavailable service.
- **XGBoost Serialization Warning:** Loading `data/model.joblib` under `xgboost==3.4.1` prints a harmless backward-compatibility `UserWarning` on stderr; predictions work accurately (`0.773`, `0.464`, `0.434`, `0.555`).
- **Offline Embedding Cache:** ChromaDB uses `all-MiniLM-L6-v2`; the first query/build requires internet access to download weights unless already cached locally.
- **Provider credentials:** Live Groq and Gemini calls require keys in the local environment or ignored `.env`. The latest saved verification passed with locally configured keys; no key values are stored in the logs. Missing or invalid primary configuration is surfaced and is not silently replaced by the fallback. Set `PRIMARY_PROVIDER=gemini` or `PRIMARY_PROVIDER=none` to select Gemini intentionally.

## Troubleshooting

- **Live LLM check is blocked:** Run `python scripts/configure_env.py` in a local PowerShell terminal and enter the key at the hidden prompt. A key left blank remains unset. The default primary requires Groq; choose `PRIMARY_PROVIDER=gemini` to make Gemini primary intentionally.
- **401, permission, or invalid-model error:** Correct that provider's local key, account access, or model setting. These configuration errors do not activate fallback.
- **Neo4j authentication failure:** `NEO4J_AUTH` sets credentials only when the named data volume is first initialized. Existing database credentials are stored with that data and are not changed by Compose. Keep the original password in `.env`; do not remove or recreate the volume to fix a login problem.
- **Neo4j port conflict:** Check whether another service is already using localhost ports 7474 or 7687 before starting the Compose service.
- **ChromaDB model unavailable offline:** The first query needs the `all-MiniLM-L6-v2` model cache. Run once with network access, then set `HF_HUB_OFFLINE=1` for offline use.
- **No API key in the local environment:** `scripts/verify_llm_providers.py` and the demo runner report the blocked status and do not claim a successful live execution.

## Medical Disclaimer

This project is for educational use only. Its risk estimates and retrieved material are not a diagnosis or treatment recommendation. Consult a qualified healthcare professional for medical advice.
