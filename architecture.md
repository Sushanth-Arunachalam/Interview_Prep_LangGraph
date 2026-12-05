# Architecture - Interview Prep Coach

## Overview

The graph checks the user's input with plain Python, understands the role, runs up to four specialist coaches in parallel, decides how much preparation is needed, and writes either a light practice plan or an intensive prep plan.

```mermaid
flowchart TD
    START([START]) --> validate_input
    validate_input -->|invalid input| fix_inputs --> END1([END])
    validate_input -->|valid| understand_role
    understand_role -->|conditional fan-out| technical_coach
    understand_role --> behavioral_coach
    understand_role --> company_coach
    understand_role --> questions_coach
    technical_coach --> decide_prep_level
    behavioral_coach --> decide_prep_level
    company_coach --> decide_prep_level
    questions_coach --> decide_prep_level
    decide_prep_level -->|light| light_practice_plan --> END2([END])
    decide_prep_level -->|intensive| intensive_prep_plan --> END2
```

## State (`InterviewState`, a Pydantic model)

| Field | Set by | Meaning |
|---|---|---|
| `role`, `company`, `background`, `days_until_interview`, `interview_type` | user | Inputs |
| `input_error` | `validate_input` | Empty when the input is fine |
| `profile` | `understand_role` | `RoleProfile`: seniority, key skills, strengths, gaps |
| `technical_report`, `behavioral_report` | skill coaches | `CoachReport` with a 1-10 readiness score |
| `company_report`, `questions_report` | notes coaches | `PrepNotes` with main points and tips |
| `prep_level`, `decision_reason` | `decide_prep_level` | `light` or `intensive`, and why |
| `final_plan` | a plan node or `fix_inputs` | The text shown to the user |
| `messages` | every node | Log of nodes that ran. `Annotated[list, operator.add]` appends instead of overwriting |

## Nodes

| Node | Uses LLM? | What it does |
|---|---|---|
| `validate_input` | No | Checks role, background length, days (0-365) and interview type |
| `fix_inputs` | No | Final node for bad input. Explains what to fix |
| `understand_role` | Yes (structured output) | Builds the `RoleProfile` |
| `technical_coach` | Yes (structured output) | Technical questions, readiness score |
| `behavioral_coach` | Yes (structured output) | STAR-style questions, readiness score |
| `company_coach` | Yes (structured output) | What to research about the company and role |
| `questions_coach` | Yes (structured output) | Smart questions to ask the interviewer |
| `decide_prep_level` | No | Fan-in. Picks light or intensive with `choose_prep_level` |
| `light_practice_plan` | Yes (text) | Calm 30-45 min/day plan |
| `intensive_prep_plan` | Yes (text) | Focused 60-120 min/day plan, weakest area first |

## Routing

1. **After `validate_input`** (`route_after_validation`): bad input goes to `fix_inputs`, which never calls the model. Good input continues to `understand_role`.
2. **After `understand_role`** (`route_to_coaches`): returns a **list** of nodes, so the graph fans out. `company_coach` and `questions_coach` always run. `technical_coach` runs for `technical` and `mixed`. `behavioral_coach` runs for `behavioral` and `mixed`.
3. **After `decide_prep_level`** (`route_after_decision`): goes to `intensive_prep_plan` or `light_practice_plan`.

## Decision rule (`choose_prep_level`)

Only the two scored areas (technical and behavioral) count. The plan is **intensive** if any of these is true:

- the lowest score is 3 or less
- the average score is below 6
- 3 or fewer days are left and the average is below 8

Otherwise the plan is **light**. A candidate who is very ready (average 8 or more) gets a light plan even with little time left. The thresholds are constants at the top of `interview_prep_graph.py`.

## Parallel execution and fan-in

All coaches started by the router run in the same step. Each writes to its own state field, so there are no write conflicts. The coaches each have a separate edge to `decide_prep_level` (not a list edge), so that node runs once after whichever coaches were started have finished. If it used a list edge it would wait for coaches that never started.

## Design choices

- **Plain-Python nodes where possible.** Validation, the decision and the failure route use no LLM, so they are fast, free and fully testable.
- **Structured output.** Coaches return Pydantic objects, not free text, so the decision node can use real numbers.
- **One place for model calls.** `ask_model` and `ask_text` are the only functions that call the LLM. `test_offline.py` replaces them with fakes and tests every route without an API key.

## Limitations

- Readiness scores are the model's estimate from a short background text, not a measurement.
- The tool does not browse the web. The company coach tells you what to research but does not research for you.
