# MINER
### Intelligent Data Mining & Research Assistant

![Status](https://img.shields.io/badge/Status-Active_Development-2563EB?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)
![LLM](https://img.shields.io/badge/Powered_by-LLMs-8A2BE2?style=flat-square)

**MINER** is an agentic data mining and research assistant that combines Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), web search, and a deterministic data mining engine.

It transforms natural-language analytical objectives and raw datasets into structured statistical analyses, machine learning experiments, interactive dashboards, and context-grounded explanations.

Rather than relying on an LLM to perform calculations itself, MINER uses specialized agents to plan, execute, evaluate, and communicate analytical workflows through dedicated tools.

---

## Overview

MINER brings together three major capabilities:

- **Intelligent Research:** Combines knowledge retrieval and web search to provide context-grounded information.
- **Automated Data Mining:** Converts natural-language objectives into executable statistical and machine learning pipelines.
- **Interactive Analytics:** Generates dynamic dashboards from completed analytical results.

The system follows a tool-augmented architecture in which language models coordinate analytical tasks while deterministic Python tools handle actual data processing and computation.

## Graphical User Interface

MINER includes a browser-based chat interface for interacting with the system without manually executing CLI commands.

Launch the local interface:

```powershell
.\.venv\Scripts\python.exe .\run_miner_web.py
```

Open:

**http://127.0.0.1:8765**

### Chat-based interaction

Interact with MINER through a conversational interface. Provide analytical objectives, attach CSV or Excel datasets, and follow up on generated results within the same conversation.

### Multi-model configuration

MINER supports independently configurable models for different responsibilities.

| Model Role | Responsibility |
|---|---|
| Main Agent | Understands objectives, coordinates workflows, and interprets results. |
| Data Mining Agent | Plans and executes data mining operations through available tools. |
| Dashboard Agent | Generates interactive visualizations from completed analysis results. |

Each role can use a locally installed Ollama model or an OpenAI-compatible API provider.

Configure the model ID, API base URL, optional API key, and JSON mode through Settings.

### Automated dashboard generation

Each new analysis generates an interactive dashboard by default.

The Dashboard Agent receives a presentation brief and completed mining results, then generates the HTML, CSS, and JavaScript required to visualize the analysis.

Dashboards are rendered directly inside the chat using a sandboxed iframe.

MINER provides:

- Interactive visualizations using a locally bundled Chart.js library.
- A consistent chat-inspired visual palette.
- Isolated dashboard execution.
- Restricted external resources and network requests.
- Dashboard previews alongside analytical results.

If dashboard generation fails, the underlying analysis and its results remain available.

### Execution monitoring

The Activity panel provides execution timing across different processing phases, allowing users to inspect how long individual stages take.

---

## Architecture

MINER uses a modular, tool-augmented agentic architecture.

```mermaid
flowchart TD
    A["User Input / Dataset"] --> B["Main Agent"]
    B --> C["Context & Research"]
    C --> D["RAG"]
    C --> E["Web Search"]
    B --> F["Dataset Profiling"]
    F --> G["Data Mining Agent"]
    G --> H["Deterministic Python Tools"]
    H --> I["Statistical & ML Results"]
    I --> J["Dashboard Agent"]
    J --> K["Interactive Dashboard"]
    I --> L["Main Agent"]
    L --> M["Context-Grounded Response"]
```

### Core components

**1. Main Agent**

The coordinating intelligence of MINER.

It interprets user objectives, maintains analytical context, coordinates specialized components, and communicates the results.

**2. Retrieval-Augmented Generation (RAG)**

Retrieves relevant external knowledge to supplement the model's existing knowledge and provide context for knowledge-intensive tasks.

**3. Web Search**

Provides access to external information when the analytical task requires current or additional research context.

**4. Data Mining Engine**

A deterministic Python execution layer responsible for actual analytical computation.

It supports structured data profiling, statistical analysis, machine learning experiments, and result evaluation.

**5. Dashboard Generation**

Transforms completed analytical results into interactive visual representations using model-generated frontend code.

---

## Data Mining Capabilities

MINER uses a structured execution engine rather than relying on unconstrained LLM-generated calculations.

The workflow begins by profiling an uploaded dataset. The Main Agent uses the resulting profile and conversation context to prepare instructions for the Data Mining Agent.

The mining agent then plans and executes operations through available Python tools.

Depending on the task, workflows can include:

- Dataset profiling and descriptive statistics.
- Data cleaning and preprocessing.
- Exploratory data analysis.
- Statistical comparisons and aggregations.
- Supervised machine learning.
- Candidate model evaluation.
- Training and validation metrics.
- Held-out test evaluation where applicable.

The execution engine records tool operations, resolved arguments, outputs, evaluation results, and execution attempts.

This provides an inspectable record of what MINER actually executed.

---

## Installation

### Requirements

- Python 3.12
- Windows, Linux, or macOS
- An installed Ollama model or an OpenAI-compatible API endpoint
- Internet connectivity when using remote providers or web retrieval

### 1. Clone the repository

```powershell
git clone https://github.com/HamdanTariq26/MINER.git
cd MINER
```

### 2. Create a virtual environment

```powershell
py -3.12 -m venv .venv
```

### 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Running MINER

### Option 1: Graphical Interface

Start the local chat application:

```powershell
.\.venv\Scripts\python.exe .\run_miner_web.py
```

Navigate to:

http://127.0.0.1:8765

Configure your models through Settings and start interacting with MINER.

### Option 2: Command Line Interface

MINER also provides a CLI for executing analytical workflows directly.

#### Local Ollama

Install and start Ollama, then use an available local model.

```powershell
.\.venv\Scripts\python.exe .\run_miner_cli.py "C:\Data\sample.csv" `
  --goal "Compare the baseline and two classifiers for the target column churn."
```

The default model is:

```text
qwen3.8:27b-q4_K_M
```

You can override it with `--model`.

#### OpenAI-compatible API

MINER supports OpenAI-compatible Chat Completions endpoints.

```powershell
.\.venv\Scripts\python.exe .\run_miner_cli.py "C:\Data\sample.csv" `
  --goal "Compare monthly totals and explain what changed." `
  --api-base-url https://api.openai.com/v1 `
  --model YOUR_MODEL_ID
```

The CLI reads `MINER_API_KEY` or securely prompts for the provider's API key.

Add `--api-json-mode` when the selected provider and model support JSON mode.

#### MarkhorGate

MINER can also connect to MarkhorGate, a separately hosted model gateway.

```powershell
$gateway = "https://YOUR_GATEWAY_URL"

.\.venv\Scripts\python.exe .\run_miner_cli.py "C:\Data\sample.csv" `
  --goal "Compare the baseline and two classifiers for the target column churn." `
  --gateway-url $gateway `
  --model YOUR_MARKHORGATE_MODEL_ID
```

The CLI reads `MINER_GATEWAY_API_KEY` or prompts for the API key without echoing it.

---

## CLI Arguments

| Argument | Description | Default |
|---|---|---|
| `dataset` | Path to CSV or XLSX dataset | Interactive prompt |
| `--goal TEXT` | Natural-language analytical objective | Interactive prompt |
| `--model ID` | Model identifier | `qwen3.8:27b-q4_K_M` |
| `--gateway-url URL` | MarkhorGate endpoint | Local Ollama |
| `--api-base-url URL` | OpenAI-compatible endpoint | Local Ollama |
| `--api-json-mode` | Enable provider JSON mode | Off |
| `--target-unit UNIT` | Unit for supervised reports | Unspecified |
| `--max-turns N` | Maximum model tool turns | `8` |
| `-h`, `--help` | Display CLI help | — |

---

## Analytical Results & Execution Artifacts

Every CLI execution generates a dedicated run directory:

```text
miner_runs/
└── RUN_ID/
    └── result.json
```

The result file contains:

- Ordered execution operations.
- Resolved tool arguments.
- Complete tool outputs.
- Attempt identifiers and evaluations.
- Candidate model evaluations.
- Training and validation metrics.
- Held-out test evaluations when applicable.
- Attempt history, including tool failures.
- Selected attempt identifiers.

Use `selected_attempt_id` to identify the primary result and `attempt_history` to inspect execution attempts.

This makes analytical runs inspectable and provides a record of how the system arrived at its results.

---

## Dashboard Development

MINER also supports independent dashboard generation from previously completed analytical runs.

```powershell
.\.venv\Scripts\python.exe .\run_dashboard_cli.py `
  ".\miner_runs\RUN_ID\result.json" `
  --brief "Show the most useful comparisons and distributions."
```

Open the generated `dashboard.html` in a browser.

By default, the Dashboard Agent generates the HTML, CSS, and JavaScript.

The dashboard wrapper supplies successful mining results inside a sandboxed iframe with an opaque origin. External resources and network requests are blocked.

For application integration, the dashboard generation interfaces are available in:

```python
from src.dashboard.codegen import (
    generate_dashboard_code,
    render_code_preview
)
```

The project also provides a fixed chart-rendering workflow using `--mode spec` and `plan_dashboard`.

---

## Configuration & Data Privacy

MINER stores local application settings, uploads, and run artifacts in:

```text
.miner-chat/
```

This directory is ignored by Git.

- Chat history is stored in the browser.
- On Windows, saved API keys are protected using Windows DPAPI under the current Windows account.
- On other platforms, API keys remain in memory until the server stops.
- Local Ollama inference keeps model requests on the local machine.
- Remote model providers receive the prompts and relevant analytical context required for execution.
- Uploaded datasets and analytical processing are handled locally by MINER's Python engine.

When using remote providers, review their data handling and privacy policies before submitting sensitive datasets.

---

## Examples & Documentation

For dataset-specific prompts, example commands, and reference analytical results, see:

[**MINER Examples →**](example/README.md)

---

## Project Status

<sub>Active Development · Experimental Research Project</sub>

MINER is an evolving project exploring the intersection of agentic AI, retrieval-augmented generation, automated data mining, and interactive analytical interfaces.

Features, supported tools, and internal architecture may evolve as development progresses.

---

## License

Distributed under the [Apache License 2.0](LICENSE).

---

**Built to make data mining more accessible through intelligent systems.**

[GitHub Repository](https://github.com/HamdanTariq26/MINER)
