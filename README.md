# Sidekick — Autonomous Agentic AI Coworker

<p align="center">
  <strong>From natural-language instructions to verified, multi-step execution.</strong>
</p>

<p align="center">
  An extensible agentic AI application built with Python, LangChain, LangGraph, and the Model Context Protocol (MCP).
</p>

---

## Overview

**Sidekick** is an autonomous AI coworker designed to do more than answer questions. It accepts a task and its success criteria, plans and performs the work using connected tools, evaluates the outcome, and iterates when the result is incomplete.

A user can delegate a workflow such as:

> Research recent developments in generative AI, gather useful information, write a report to the workspace, verify that the file was created, and notify me when the task is complete.

Sidekick coordinates the steps through an agent execution loop. It can use browser automation, web search, knowledge lookup, filesystem operations, and notifications. For configured sensitive actions, it can pause execution and request human approval before proceeding.

**The engineering question behind Sidekick:**

How can an LLM-based agent reliably execute a multi-step task while remaining observable, recoverable, and under human control?

## The Problem Sidekick Solves

A conventional chatbot typically returns a response and leaves the user to carry out the next steps. Real-world workflows often require several actions across different tools:

- Find and inspect information from multiple sources.
- Navigate websites and interact with browser pages.
- Create, update, and verify files.
- Coordinate dependent steps rather than treating each prompt as an isolated question.
- Recover when a tool fails or the result does not meet the requested outcome.
- Require approval before selected actions with external side effects.

Sidekick brings these capabilities into one agentic workflow. It combines tool use with task-level evaluation, bounded retries, checkpoint-backed execution, and human approval gates.

## Key Capabilities

- **Autonomous task execution:** Converts natural-language instructions into multi-step workflows.
- **Tool orchestration through MCP:** Connects external capabilities using the Model Context Protocol.
- **Browser automation:** Uses Playwright MCP to interact with websites and inspect browser state.
- **Web research:** Integrates Google Serper search and Wikipedia lookup.
- **Filesystem operations:** Reads and writes files within the configured sandbox workspace.
- **Evaluator-driven quality control:** A separate LLM evaluator checks results against user-defined success criteria.
- **Feedback-driven retries:** Uses evaluator feedback to improve incomplete results, with a bounded retry mechanism.
- **Human-in-the-Loop (HITL):** Interrupts configured sensitive tool calls and waits for user approval or rejection.
- **Stateful execution:** Uses LangGraph checkpointing to preserve workflow state across interrupt/resume cycles.
- **Execution middleware:** Implements PII detection, tool-error handling, task-list support, and model-call limits.
- **Interactive supervision:** Provides a Gradio interface for task submission, progress monitoring, and approval.

---

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Gradio Interface]
    UI --> ORCH[Sidekick Orchestration Layer]

    ORCH --> WORKER[Worker Agent<br/>LangChain create_agent]
    WORKER <--> TOOLS[Tool Integration Layer]

    TOOLS <--> MCP1[Playwright MCP]
    TOOLS <--> MCP2[Filesystem MCP]
    TOOLS --> SEARCH[Google Serper]
    TOOLS --> WIKI[Wikipedia]
    TOOLS --> PUSH[Pushover Notification]

    WORKER --> RESULT[Execution Result]
    RESULT --> EVAL[Evaluator<br/>Pydantic Structured Output]
    EVAL --> DECISION{Success Criteria Met?}

    DECISION -->|No, retries remain| FEEDBACK[Evaluator Feedback]
    FEEDBACK --> WORKER

    DECISION -->|Yes| DONE[Final Result]
    DECISION -->|User input needed / limit reached| UI

    WORKER --> HITL{Protected Tool Call?}
    HITL -->|Yes| INTERRUPT[LangGraph Interrupt]
    INTERRUPT --> CHECKPOINT[Checkpointed State]
    CHECKPOINT --> APPROVAL[Human Approval in Gradio]

    APPROVAL -->|Approve| RESUME[Resume Same Thread]
    APPROVAL -->|Reject| STOP[Reject Action]

    RESUME --> WORKER
```

## Architecture Components

| Component | Responsibility |
|---|---|
| Gradio Interface | Task submission, conversation display, TODO tracking, and approval controls |
| Sidekick Orchestrator | Coordinates worker execution, evaluation, retries, and workflow state |
| Worker Agent | Plans and executes tasks using the LLM and registered tools |
| Evaluator | Evaluates execution results against user-defined success criteria |
| MCP Integration Layer | Manages MCP connections and integrates external tools |
| Playwright MCP | Browser automation and website interaction |
| Filesystem MCP | Scoped file operations inside the sandbox |
| Google Serper | Web search and information retrieval |
| Wikipedia | Knowledge lookup |
| Pushover | External push notifications |
| Middleware | PII detection, error handling, HITL, and model-call limits |
| LangGraph Checkpointer | Saves workflow state for interrupt/resume operations |

---

## How Sidekick Works

Sidekick follows a **Worker–Evaluator architecture**.

### 1. Task Submission

The user provides:

- A task describing the desired outcome.
- Success criteria defining what successful completion means.

Example:

**Task:**

Research three recent developments in Generative AI, save a report in `genai_updates.md`, and notify me.

**Success Criteria:**

- Research three relevant developments.
- Include useful information and sources.
- Save the report in the sandbox.
- Verify that the file was created.
- Send a notification only after approval.

### 2. Worker Agent Execution

The worker agent is created using LangChain's `create_agent`.

It interprets the request, determines the next steps, and selects appropriate tools.

The agent follows an iterative execution cycle:

1. Understand the task.
2. Determine the next action.
3. Select an appropriate tool.
4. Execute the tool.
5. Observe the tool result.
6. Continue until the task is ready for evaluation.

### 3. MCP Tool Integration

Sidekick uses the Model Context Protocol to connect the agent with external capabilities.

Configured MCP servers:

- **Playwright MCP:** Browser automation and website interaction.
- **Filesystem MCP:** File operations within the configured sandbox directory.

Additional tools are integrated directly into the application:

- Google Serper for web search.
- Wikipedia for knowledge lookup.
- Pushover for notifications.
- Human-help tool for requesting user assistance.

MCP sessions are managed asynchronously using `AsyncExitStack`.

### 4. Evaluator Execution

After the worker completes an execution attempt, a separate evaluator checks the result.

The evaluator uses structured output validated through Pydantic.

Its output contains:

| Field | Description |
|---|---|
| `feedback` | Explains what is incomplete or needs improvement |
| `success_criteria_met` | Indicates whether the task satisfies the success criteria |
| `user_input_needed` | Indicates whether additional information is required from the user |

If the task is incomplete, the evaluator's feedback is passed back to the worker.

The worker then attempts to improve the result.

A maximum-attempt limit prevents unbounded retry loops and helps control model usage.

### 5. Human-in-the-Loop Approval

Sidekick implements Human-in-the-Loop workflows using LangGraph middleware.

Selected tools are configured to require approval before execution.

Workflow:

1. The agent attempts to call a protected tool.
2. HITL middleware intercepts the action.
3. LangGraph interrupts execution and saves the workflow state.
4. The Gradio interface displays the pending approval.
5. The user approves or rejects the action.
6. On approval, execution resumes from the saved checkpoint.

This provides human oversight for selected external actions without requiring the entire workflow to restart.

### 6. Stateful Execution and Checkpointing

LangGraph checkpointing preserves the workflow state.

Sidekick uses a thread identifier to associate execution with the correct checkpoint.

When a user approves a pending action, the application resumes the same thread using LangGraph's `Command(resume=...)` mechanism.

The current development implementation uses `InMemorySaver`.

For production deployments, a persistent checkpointer should be used so workflow state survives application restarts.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Asynchronous Programming | AsyncIO |
| Agent Framework | LangChain |
| Agent Orchestration | LangGraph |
| LLM | OpenAI GPT-5.4-mini |
| Tool Integration | Model Context Protocol (MCP) |
| MCP Integration | LangChain MCP Adapters |
| Browser Automation | Playwright MCP |
| Web Search | Google Serper |
| Knowledge Retrieval | Wikipedia |
| Structured Outputs | Pydantic |
| Workflow State | LangGraph Checkpointing |
| Safety Middleware | HumanInTheLoopMiddleware, PIIMiddleware |
| Custom Middleware | Tool Error Handling |
| User Interface | Gradio |
| Notifications | Pushover REST API |
| Configuration | python-dotenv |

---

## Project Structure

```text
Sidekick/
│
├── app.py
│   └── Gradio application and user interface
│
├── sidekick.py
│   └── Core orchestration logic
│       ├── Worker agent
│       ├── Evaluator
│       ├── Retry mechanism
│       ├── HITL interrupt/resume
│       └── Workflow state management
│
├── sidekick_tools.py
│   └── Tool definitions and MCP integration
│       ├── Google Serper
│       ├── Wikipedia
│       ├── Pushover
│       ├── Playwright MCP
│       └── Filesystem MCP
│
├── styles.py
│   └── UI styling
│
├── side_kit.py
│   └── Supporting project module
│
├── sandbox/
│   └── Agent-accessible workspace
│
├── .env
│   └── Environment variables and API credentials
│
├── .gitignore
│
├── requirements.txt
│
└── README.md
```

---

## Getting Started

### Prerequisites

Make sure you have the following installed:

- Python 3.12.x
- Node.js and npm/npx for Playwright MCP
- OpenAI API key
- Google Serper API key
- Pushover application token and user key (for notifications)

### 1. Clone the Repository

```bash
git clone https://github.com/mazharahmad2861/AI-Coworker

cd Sidekick
```

Replace the repository URL with your actual GitHub repository URL.

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv

.venv\Scripts\Activate.ps1
```

**Linux / macOS / WSL:**

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
OPENAI_API_KEY=your_openai_api_key

SERPER_API_KEY=your_serper_api_key

PUSHOVER_TOKEN=your_pushover_application_token

PUSHOVER_USER=your_pushover_user_key
```



### 5. Create the Sandbox Directory

```bash
mkdir sandbox
```

The filesystem MCP server uses this directory as its configured workspace root.

### 6. Run the Application

```bash
python app.py
```

Open the Gradio URL displayed in your terminal.

Typically:

```text
http://127.0.0.1:7860
```

To stop the application:

```text
Ctrl + C
```

---

## Example Usage

Try the following task to test the complete workflow:

```text
Research three recent developments in Generative AI.

Summarize each development with its source.

Save the report as genai_updates.md in the sandbox.

Verify that the file was created and contains the report.

Send me a Pushover notification when everything is complete.

Ask for approval before sending the notification.
```

### Expected Workflow

1. Sidekick researches the requested developments.
2. It collects and organizes the information.
3. It creates `genai_updates.md`.
4. It verifies the file operation.
5. The evaluator checks the result against the success criteria.
6. The notification tool triggers an approval request.
7. The Gradio interface displays the pending action.
8. The user approves the action.
9. Sidekick resumes execution and sends the notification.

---

## Reliability and Safety

Sidekick incorporates several mechanisms to make autonomous execution more controlled.

| Mechanism | Purpose |
|---|---|
| Bounded Retry Loop | Prevents unlimited execution attempts |
| Model Call Limit | Controls excessive LLM calls |
| Tool Error Middleware | Handles tool exceptions and returns useful error messages |
| PII Middleware | Applies configured handling to email and credit-card data |
| HITL Middleware | Requires human approval for selected tool actions |
| LangGraph Checkpointing | Preserves state during interrupted workflows |
| Filesystem Sandbox | Restricts filesystem MCP access to the configured workspace |

These mechanisms reduce specific classes of failure but do not guarantee that LLM-generated results are correct or that every external action is safe.

For critical workflows, model-based evaluation should be supplemented with deterministic verification.

---

## Engineering Challenges and Solutions

### 1. Reliable Multi-Step Execution

**Challenge:** LLM agents can stop after producing a partial result or fail to satisfy all task requirements.

**Solution:** Implemented a separate evaluator that checks execution results against explicit success criteria and provides feedback for bounded retries.

### 2. Human Approval Instead of Conversational Confirmation

**Challenge:** An agent may ask the user for approval in ordinary chat without triggering an actual execution interrupt.

**Solution:** Configured protected tool calls through LangGraph HITL middleware, allowing execution to pause at the tool boundary and resume after an explicit approval decision.

### 3. Maintaining Workflow State

**Challenge:** An interrupted task must continue from its previous execution state rather than restarting.

**Solution:** Used LangGraph checkpointing and consistent thread identifiers to support interrupt/resume workflows.

### 4. Managing External Tool Connections

**Challenge:** MCP tools require asynchronous connection and session management.

**Solution:** Used `AsyncExitStack` and persistent MCP sessions to manage the lifecycle of configured MCP servers.

### 5. Handling Tool Failures

**Challenge:** External tools may fail because of network issues, unavailable services, or invalid requests.

**Solution:** Implemented custom middleware to convert supported tool exceptions into structured tool messages that the agent can respond to.

---

## Current Limitations and Production Roadmap

Sidekick is currently a local, development-oriented application.

Potential improvements for production readiness:

- [ ] Replace `InMemorySaver` with persistent PostgreSQL-backed checkpointing.
- [ ] Introduce authentication and per-user sessions.
- [ ] Implement granular tool permissions and authorization.
- [ ] Add deterministic validation for important task outcomes.
- [ ] Implement idempotency to prevent duplicate external actions.
- [ ] Add timeout, retry, and rate-limit policies for external tools.
- [ ] Integrate observability using LangSmith or OpenTelemetry.
- [ ] Add structured logging, metrics, and cost monitoring.
- [ ] Containerize the application and MCP services using Docker.
- [ ] Introduce a FastAPI backend for scalable deployment.
- [ ] Add automated tests for worker execution, evaluator decisions, tool failures, HITL approval, rejection, and resume behavior.

---

## Key Engineering Concepts Demonstrated

This project demonstrates practical implementation of:

- Agentic AI and autonomous task execution.
- LLM tool calling and tool orchestration.
- Worker–Evaluator architecture.
- LLM-as-a-Judge and structured outputs.
- Feedback-driven execution and bounded retries.
- Model Context Protocol (MCP).
- Asynchronous programming and session management.
- LangGraph state management and checkpointing.
- Human-in-the-Loop approval workflows.
- Middleware-based safety and error handling.
- Browser automation and filesystem integration.
- Interactive agent supervision using Gradio.

---

## Contributing

Contributions, bug reports, and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Add tests where appropriate.
5. Submit a pull request describing your changes.

---

## Security

- Never commit API keys, tokens, `.env` files, or personal data.
- Keep filesystem access restricted to the intended workspace.
- Review tool permissions before enabling external side effects.
- Treat content retrieved from websites and external sources as untrusted input.
- Require human approval for sensitive operations.
- Validate important outcomes independently.

---

## License

Add an appropriate open-source license before publishing or accepting external contributions.

---

<p align="center">
  <strong>Sidekick — An Autonomous AI Coworker</strong>
  <br>
  <em>Plan. Execute. Evaluate. Improve.</em>
</p>
