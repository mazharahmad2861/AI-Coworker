
"""
The Sidekick: a create_agent worker wrapped in an evaluator loop.

Architecture:
- One LangChain create_agent worker
- Separate structured-output evaluator
- Application-level evaluation and retry loop
- LangGraph checkpointing
- Human-in-the-Loop approval
- MCP and custom tool integrations

Responsibilities:
- Execute user tasks
- Maintain a TODO plan
- Handle tool errors
- Pause before sensitive tool calls
- Resume after human approval
- Evaluate task completion
- Retry incomplete tasks
"""

import os
import uuid
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    TodoListMiddleware,
)

from langchain_core.messages import ToolMessage

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from sidekick_tools import get_all_tools


# ============================================================
# Configuration
# ============================================================

HERE = os.path.dirname(os.path.abspath(__file__))
SANDBOX = os.path.join(HERE, "sandbox")

ENV_PATH = os.path.join(HERE, ".env")

load_dotenv(
    dotenv_path=ENV_PATH,
    override=True,
)

MAX_ATTEMPTS = 3

WORKER_MODEL = "openai:gpt-5.4-mini"
EVALUATOR_MODEL = "gpt-5.4-mini"


# ============================================================
# Evaluator output
# ============================================================

class EvaluatorOutput(BaseModel):
    """Structured output returned by the evaluator."""

    feedback: str = Field(
        description="Feedback on the assistant's response"
    )

    success_criteria_met: bool = Field(
        description=(
            "Whether all user-defined success criteria "
            "have been satisfied"
        )
    )

    user_input_needed: bool = Field(
        description=(
            "True if the assistant needs clarification, "
            "human input, or is unable to continue"
        )
    )


# ============================================================
# Worker system prompt
# ============================================================

WORKER_PROMPT = """
You are Sidekick, a capable personal AI coworker.

Your responsibility is to complete the user's tasks,
not merely explain how they could be completed.

AVAILABLE CAPABILITIES

You have access to:
- A real web browser
- A sandbox filesystem
- Web search
- Wikipedia
- Push notifications
- Human assistance

GENERAL WORKING RULES

1. Understand the user's task and success criteria.
2. Break complex tasks into smaller steps.
3. Use available tools when necessary.
4. Verify important operations instead of assuming they succeeded.
5. Keep working until the success criteria are met
   or you genuinely need user input.
6. Never claim that an operation succeeded without
   evidence from the relevant tool response.

BROWSER INSTRUCTIONS

When using the browser:
- Navigate to the required page.
- Read the page using browser snapshots.
- Avoid unnecessary clicking.
- Dismiss cookie banners and popups when appropriate.

If you encounter:
- Login requirements
- CAPTCHA
- Two-factor authentication

Use request_human_help to ask the user to complete
the required action.

For flight searches, use Google Flights.

Go directly to:

https://www.google.com/travel/flights?q=...

FILESYSTEM INSTRUCTIONS

- Use the filesystem tools to create, read and update files.
- Save requested files inside the sandbox directory.
- Verify that important files exist after creating them.
- Preserve existing content when updating files.

WEB RESEARCH INSTRUCTIONS

- Use web search for current information.
- Prefer reliable and official sources.
- Do not invent facts or source URLs.
- Summarize research in a structured format.

IMPORTANT: HUMAN-IN-THE-LOOP APPROVAL

Some tools require actual human approval before execution.

The following tools require approval:
- send_push_notification
- request_human_help

When the user's task requires one of these tools:

1. Complete all preparation work first.
2. When ready, call the required tool directly.
3. Do NOT ask the user to approve through an ordinary
   conversational message.
4. Do NOT ask the user to type phrases such as
   "Approved to send the notification".
5. Allow HumanInTheLoopMiddleware to interrupt execution.
6. Wait for the approval decision through the application.
7. Continue after the application resumes execution.

The application handles the actual approval process.

Never claim that a protected tool was executed
unless its tool response confirms execution.

FINAL RESPONSE

When finished, clearly explain:
- What you completed
- Which files you created or updated
- Important findings
- Whether any action is still pending
"""


# ============================================================
# Middleware: Tool error recovery
# ============================================================

class TolerateToolErrors(AgentMiddleware):
    """
    Convert tool execution errors into ToolMessages.

    This allows the model to understand the error and
    potentially try another approach instead of terminating
    the entire agent execution.
    """

    async def awrap_tool_call(self, request, handler):

        try:

            return await handler(request)

        except Exception as error:

            print("\n========== TOOL ERROR ==========")
            print("Tool:", request.tool_call["name"])
            print("Error:", str(error))
            print("================================\n")

            return ToolMessage(
                content=(
                    f"Tool execution failed: {error}. "
                    "Understand the error and try another "
                    "approach if possible."
                ),
                tool_call_id=request.tool_call["id"],
            )


# ============================================================
# Sidekick
# ============================================================

class Sidekick:
    """
    Main Sidekick application.

    Responsibilities:
    - Initialize tools and MCP servers
    - Create the worker agent
    - Create the evaluator
    - Execute user tasks
    - Handle HITL interruptions
    - Resume paused executions
    - Evaluate results
    - Retry incomplete tasks
    """

    def __init__(self):

        self.sidekick_id = str(uuid.uuid4())

        # ----------------------------------------------------
        # LangGraph checkpointing
        # ----------------------------------------------------

        self.memory = InMemorySaver()

        # ----------------------------------------------------
        # Runtime objects
        # ----------------------------------------------------

        self.tools = None
        self.sessions = None

        self.worker = None
        self.evaluator = None

        # ----------------------------------------------------
        # Current task
        # ----------------------------------------------------

        self.task = ""
        self.success_criteria = ""

        self.attempts = 0

        # ----------------------------------------------------
        # HITL state
        # ----------------------------------------------------

        self.paused = False

        # Number of pending tool calls requiring approval.
        self.pending_actions = 0

        # Store descriptions for the Gradio interface.
        self.pending_action_details = []

        # ----------------------------------------------------
        # TODO plan
        # ----------------------------------------------------

        self.todos = []

    # ========================================================
    # Setup
    # ========================================================

    async def setup(self):
        """
        Initialize:
        - Sandbox
        - Tools
        - MCP sessions
        - Worker agent
        - Evaluator
        """

        print("\n========== SIDEKICK SETUP ==========")

        # Create sandbox directory.
        os.makedirs(
            SANDBOX,
            exist_ok=True,
        )

        # ----------------------------------------------------
        # Load tools and MCP sessions
        # ----------------------------------------------------

        self.tools, self.sessions = await get_all_tools(
            SANDBOX
        )

        tool_names = [
            tool.name
            for tool in self.tools
        ]

        print("\nRegistered tools:")

        for name in tool_names:
            print("-", name)

        # Verify HITL protected tools.
        required_hitl_tools = [
            "send_push_notification",
            "request_human_help",
        ]

        for name in required_hitl_tools:

            if name not in tool_names:

                print(
                    f"WARNING: HITL tool '{name}' "
                    "was not found in registered tools."
                )

        # ----------------------------------------------------
        # Create worker agent
        # ----------------------------------------------------

        self.worker = create_agent(

            model=WORKER_MODEL,

            tools=self.tools,

            system_prompt=(
                f"{WORKER_PROMPT}\n\n"
                f"Today is {datetime.now():%A %d %B %Y}."
            ),

            middleware=[

                # Recover from tool errors.
                TolerateToolErrors(),

                # Maintain task plan.
                TodoListMiddleware(),

                # Protect email information.
                PIIMiddleware(
                    "email"
                ),

                # Protect credit-card information
                # in both inputs and tool results.
                PIIMiddleware(
                    "credit_card",
                    apply_to_tool_results=True,
                ),

                # Prevent unlimited model calls.
                ModelCallLimitMiddleware(
                    run_limit=30
                ),

                # ------------------------------------------------
                # Human-in-the-Loop
                # ------------------------------------------------

                HumanInTheLoopMiddleware(

                    interrupt_on={

                        "send_push_notification": {
                            "allowed_decisions": [
                                "approve",
                                "reject",
                            ],
                            "description": (
                                "Review the Pushover notification "
                                "before sending it."
                            ),
                        },

                        "request_human_help": {
                            "allowed_decisions": [
                                "approve",
                                "reject",
                            ],
                            "description": (
                                "Review this request for "
                                "human assistance."
                            ),
                        },
                    },

                    # Default mode: one interrupt containing
                    # all protected tool calls in that model turn.
                    interrupt_mode="batched",
                ),
            ],

            # Required for resuming interrupted executions.
            checkpointer=self.memory,
        )

        # ----------------------------------------------------
        # Create evaluator
        # ----------------------------------------------------

        self.evaluator = (
            ChatOpenAI(
                model=EVALUATOR_MODEL
            )
            .with_structured_output(
                EvaluatorOutput
            )
        )

        print("\nSidekick setup completed.")
        print("Thread ID:", self.sidekick_id)
        print("===================================\n")

    # ========================================================
    # Evaluator
    # ========================================================

    async def evaluate(
        self,
        message: str,
        success_criteria: str,
        last_reply: str,
        tools_used: list[str],
    ) -> EvaluatorOutput:
        """
        Evaluate whether the worker satisfied
        the user's success criteria.
        """

        prompt = f"""
You are an independent evaluator.

Your job is to determine whether the worker completed
the user's task successfully.

USER REQUEST:
{message}

SUCCESS CRITERIA:
{success_criteria}

TOOLS CALLED:
{", ".join(tools_used) or "None"}

WORKER'S FINAL RESPONSE:
{last_reply}

EVALUATION RULES:

1. Check every success criterion individually.
2. Do not assume an operation succeeded merely because
   the worker claims it succeeded.
3. Use tool calls and their results as evidence.
4. If a required file was requested, check whether the
   worker has evidence that it was created.
5. If a notification was requested, check whether the
   notification tool was actually executed successfully.
6. Do not mark a pending approval as completed.
7. If some criteria remain incomplete, provide concrete
   feedback explaining what needs to be done.

Return:
- feedback
- success_criteria_met
- user_input_needed

Keep feedback brief and specific.
"""

        verdict = await self.evaluator.ainvoke(
            prompt
        )

        print("\n========== EVALUATOR ==========")
        print("Success:", verdict.success_criteria_met)
        print("Needs input:", verdict.user_input_needed)
        print("Feedback:", verdict.feedback)
        print("================================\n")

        return verdict

    # ========================================================
    # Run a new task
    # ========================================================

    async def run_turn(
        self,
        message: str,
        success_criteria: str,
        history: list,
    ) -> list:
        """
        Start a new task.
        """

        # Do not overwrite an execution that is awaiting approval.
        if self.paused:

            return history + [
                {
                    "role": "assistant",
                    "content": (
                        "A task is currently waiting for approval. "
                        "Please approve or reject the pending action "
                        "before starting another task."
                    ),
                }
            ]

        self.task = message

        self.success_criteria = (
            success_criteria
            or "The answer should be clear, correct and complete."
        )

        self.attempts = 0

        self.todos = []

        self.pending_actions = 0
        self.pending_action_details = []

        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"{message}\n\n"
                        f"Success criteria:\n"
                        f"{self.success_criteria}"
                    ),
                }
            ]
        }

        new_history = history + [
            {
                "role": "user",
                "content": message,
            }
        ]

        return await self._advance(
            payload,
            new_history,
        )

    # ========================================================
    # Resume after HITL approval
    # ========================================================

    async def resume(
        self,
        history: list,
    ) -> list:
        """
        Approve all currently pending actions and resume
        the same LangGraph execution.
        """

        if not self.paused:

            print(
                "Resume requested, but Sidekick "
                "is not currently paused."
            )

            return history + [
                {
                    "role": "assistant",
                    "content": (
                        "There is no pending approval to resume."
                    ),
                }
            ]

        if self.pending_actions <= 0:

            return history + [
                {
                    "role": "assistant",
                    "content": (
                        "No pending actions were found."
                    ),
                }
            ]

        print("\n========== HITL RESUME ==========")
        print("Approving actions:", self.pending_actions)
        print("Thread ID:", self.sidekick_id)
        print("=================================\n")

        # Batched mode requires one decision per pending action.
        payload = Command(
            resume={
                "decisions": [
                    {"type": "approve"}
                    for _ in range(self.pending_actions)
                ]
            }
        )

        return await self._advance(
            payload,
            history,
        )

    # ========================================================
    # Reject pending actions
    # ========================================================

    async def reject(
        self,
        history: list,
    ) -> list:
        """
        Reject all currently pending actions and resume
        the agent with rejection decisions.
        """

        if not self.paused or self.pending_actions <= 0:

            return history + [
                {
                    "role": "assistant",
                    "content": (
                        "There is no pending action to reject."
                    ),
                }
            ]

        print("\n========== HITL REJECTION ==========")

        payload = Command(
            resume={
                "decisions": [
                    {
                        "type": "reject",
                        "message": "The user rejected this action.",
                    }
                    for _ in range(self.pending_actions)
                ]
            }
        )

        return await self._advance(
            payload,
            history,
        )

    # ========================================================
    # Interrupt extraction
    # ========================================================

    @staticmethod
    def _get_interrupt_actions(result: dict) -> list:
        """
        Extract pending action requests from LangGraph's
        __interrupt__ state.

        Supports the HITLRequest object as well as
        dictionary-shaped values.
        """

        interrupts = result.get(
            "__interrupt__",
            (),
        )

        if not interrupts:
            return []

        actions = []

        for interrupt in interrupts:

            value = getattr(
                interrupt,
                "value",
                {},
            )

            if isinstance(value, dict):

                action_requests = value.get(
                    "action_requests",
                    [],
                )

            else:

                action_requests = getattr(
                    value,
                    "action_requests",
                    [],
                )

            actions.extend(
                action_requests
            )

        return actions

    # ========================================================
    # Advance worker execution
    # ========================================================

    async def _advance(
        self,
        payload: Any,
        history: list,
    ) -> list:
        """
        Execute the worker and manage:

        - Streaming
        - TODO updates
        - HITL interruptions
        - Evaluator
        - Retry mechanism
        """

        # Same thread ID must be used for initial execution
        # and every subsequent resume.
        config = {
            "configurable": {
                "thread_id": self.sidekick_id
            }
        }

        while True:

            result = None

            # ------------------------------------------------
            # Run worker
            # ------------------------------------------------

            print("\n========== WORKER EXECUTION ==========")

            async for state in self.worker.astream(
                payload,
                config=config,
                stream_mode="values",
            ):

                result = state

                # Update TODO plan.
                self.todos = state.get(
                    "todos",
                    self.todos,
                )

            if result is None:

                raise RuntimeError(
                    "Worker execution returned no state."
                )

            # ------------------------------------------------
            # HITL debugging
            # ------------------------------------------------

            print("\n========== HITL DEBUG ==========")

            print(
                "Result keys:",
                list(result.keys()),
            )

            print(
                "Thread ID:",
                self.sidekick_id,
            )

            # ------------------------------------------------
            # Check for HITL interruption
            # ------------------------------------------------

            actions = self._get_interrupt_actions(
                result
            )

            if actions:

                print("INTERRUPT DETECTED!")

                self.paused = True

                self.pending_actions = len(
                    actions
                )

                self.pending_action_details = actions

                print(
                    "Pending actions:",
                    self.pending_actions,
                )

                descriptions = []

                for index, action in enumerate(
                    actions,
                    start=1,
                ):

                    if isinstance(action, dict):

                        description = action.get(
                            "description",
                            "",
                        )

                        name = action.get(
                            "name",
                            "Unknown tool",
                        )

                        arguments = action.get(
                            "args",
                            {},
                        )

                    else:

                        description = getattr(
                            action,
                            "description",
                            "",
                        )

                        name = getattr(
                            action,
                            "name",
                            "Unknown tool",
                        )

                        arguments = getattr(
                            action,
                            "args",
                            {},
                        )

                    descriptions.append(
                        f"{index}. {description}\n"
                        f"Tool: {name}\n"
                        f"Arguments: {arguments}"
                    )

                description_text = "\n\n".join(
                    descriptions
                )

                print(description_text)

                print("================================\n")

                # Return to Gradio.
                # The UI will show the approval button
                # because self.paused is True.

                return history + [
                    {
                        "role": "assistant",
                        "content": (
                            "## Approval required\n\n"
                            "Sidekick wants to execute "
                            "the following action(s):\n\n"
                            f"{description_text}\n\n"
                            "Review the action and click "
                            "**Approve and continue** "
                            "in the application."
                        ),
                    }
                ]

            print("NO HITL INTERRUPT DETECTED")
            print("================================\n")

            # ------------------------------------------------
            # Worker completed
            # ------------------------------------------------

            self.paused = False

            self.pending_actions = 0
            self.pending_action_details = []

            messages = result.get(
                "messages",
                [],
            )

            if not messages:

                raise RuntimeError(
                    "Worker completed without returning messages."
                )

            last_message = messages[-1]

            reply = getattr(
                last_message,
                "content",
                "",
            )

            # ------------------------------------------------
            # Extract tools used
            # ------------------------------------------------

            tools_used = [
                call["name"]

                for message in messages

                for call in (
                    getattr(
                        message,
                        "tool_calls",
                        None,
                    )
                    or []
                )
            ]

            print("Tools used:", tools_used)

            # ------------------------------------------------
            # Evaluation
            # ------------------------------------------------

            self.attempts += 1

            verdict = await self.evaluate(
                self.task,
                self.success_criteria,
                str(reply),
                tools_used,
            )

            # ------------------------------------------------
            # Stop conditions
            # ------------------------------------------------

            if (
                verdict.success_criteria_met
                or verdict.user_input_needed
                or self.attempts >= MAX_ATTEMPTS
            ):

                print("\n========== TASK FINISHED ==========")
                print("Attempts:", self.attempts)
                print("Success:", verdict.success_criteria_met)
                print("===================================\n")

                return history + [
                    {
                        "role": "assistant",
                        "content": reply,
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"**Evaluator:** {verdict.feedback}"
                        ),
                    },
                ]

            # ------------------------------------------------
            # Retry
            # ------------------------------------------------

            print("\n========== RETRY ==========")
            print(
                "Attempt:",
                self.attempts,
                "of",
                MAX_ATTEMPTS,
            )
            print("Feedback:", verdict.feedback)
            print("============================\n")

            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Your previous attempt did not "
                            "meet all success criteria.\n\n"
                            "Evaluator feedback:\n"
                            f"{verdict.feedback}\n\n"
                            "Continue working on the original "
                            "task. Correct the missing items "
                            "and verify the results."
                        ),
                    }
                ]
            }

    # ========================================================
    # Cleanup
    # ========================================================

    def cleanup(self):
        """
        Shut down MCP sessions and release resources.
        """

        print("\nCleaning up Sidekick...")

        if self.sessions:

            self.sessions.stop()

            self.sessions = None

        self.paused = False

        self.pending_actions = 0
        self.pending_action_details = []

        print("Sidekick cleanup completed.")
