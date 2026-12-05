# Interview Prep Coach - A LangGraph Parallel-Workflow Project

A LangGraph project that helps you prepare for a job interview. Up to four specialist coaches work in parallel, a decision node works out how much preparation you need, and the graph returns either a **light practice plan** or an **intensive prep plan** that fits the days you have left.

```
[Role + background + days left + interview type]
                    |
                    v
             validate_input ----(bad input)----> fix_inputs --> END
                    |
                    v
             understand_role
                    |
     conditional fan-out (depends on interview type)
                    |
      +--> technical_coach --------+
      +--> behavioral_coach -------+--> decide_prep_level
      +--> company_coach ----------+          |
      +--> questions_coach --------+      conditional
                                        /            \
                         light_practice_plan    intensive_prep_plan
                                  |                    |
                                 END                  END
```

## What This Project Does

You provide:

- the role you are interviewing for, such as `Data Analyst`
- the company (optional)
- how many days until the interview (0 means today)
- the interview type: `technical`, `behavioral` or `mixed`
- your background: skills, experience, projects

The graph then:

1. Checks your input with plain Python (no LLM). Bad input gets a clear message and the model is never called.
2. Understands the role and how your background fits it.
3. Runs the coaches in parallel:
   - **technical coach**: role-specific questions and a readiness score
   - **behavioral coach**: STAR-style questions and a readiness score
   - **company coach**: what to research about the company and role
   - **questions coach**: smart questions to ask the interviewer
4. Decides between a light and an intensive plan from your readiness scores and the days left.
5. Writes the plan, prints a full Markdown report and saves it to `outputs/`.

## LangGraph Concepts Covered

| Concept | Where It Appears |
|---|---|
| State | `InterviewState` Pydantic model |
| Nodes | `validate_input`, `fix_inputs`, `understand_role`, four coaches, `decide_prep_level`, two plan nodes |
| Conditional edges | `route_after_validation`, `route_after_decision` |
| Conditional fan-out | `route_to_coaches` returns a list of coaches to run |
| Parallel execution | The coaches run in the same step |
| Fan-in | All coaches flow into `decide_prep_level` |
| Structured output | `RoleProfile`, `CoachReport`, `PrepNotes` |
| Non-LLM nodes | Validation, the decision rule and the failure route are plain Python |
| Message accumulation | `messages: Annotated[list, operator.add]` |
| Streaming updates | `app.stream(..., stream_mode="updates")` shows progress as nodes finish |

## How the Decision Works

Only the two scored areas (technical and behavioral) count. The plan is **intensive** if:

- your weakest score is 3/10 or lower, or
- your average score is below 6/10, or
- 3 or fewer days are left and your average is below 8/10.

Otherwise it is **light**. These thresholds are constants at the top of `interview_prep_graph.py`, so you can tune them.

## Project Files

```
interview_prep_graph.py   Main LangGraph project
test_offline.py           Tests for every route (no API key needed)
architecture.md           Architecture explanation
architecture.drawio       Diagram source (open at app.diagrams.net)
requirements.txt          Python dependencies
.env.example              Example environment file
.gitignore                Ignored local files
outputs/                  Saved reports
```

## Setup

### 1. Create and activate a virtual environment

```
python -m venv .venv
```

If activation fails with an execution policy error on Windows, run this once:

```
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Windows:

```
.venv\Scripts\activate
```

macOS / Linux:

```
source .venv/bin/activate
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Configure your OpenAI API key

```
copy .env.example .env        (Windows)
cp .env.example .env          (macOS / Linux)
```

Edit `.env` and add your key:

```
OPENAI_API_KEY=sk-...
```

Never commit your real `.env` file.

### 4. Run the tests (optional, free)

```
python test_offline.py
```

All tests should print `PASS`. They replace the model with fakes, so they need no key and no internet.

### 5. Run the project

```
python interview_prep_graph.py
```

## Options

```
python interview_prep_graph.py --debug     # also show what each node returned
python interview_prep_graph.py --graph     # print the graph as Mermaid and exit
python interview_prep_graph.py --role "Data Analyst" --company "Acme" --days 5 --type mixed --background "Three years of SQL and Python reporting at a retail company."
```

## Expected Flow

Example input:

```
Target role: Data Analyst
Company: Acme Retail
Days until the interview: 5
Interview type: mixed
Background: Three years as a business analyst. Wrote SQL reports, built Power BI
dashboards, automated reports with Python pandas. Presented to sales leadership.
END
```

You will see one `[done]` line per node as it finishes, then the report:

1. Role snapshot (strengths and gaps)
2. Readiness table (technical and behavioral scores)
3. Each coach's sample questions, prep actions and tips
4. The final plan (light or intensive, day by day)
5. The message log showing which nodes ran

Try `--type technical` and notice that `behavioral_coach` does not run. Try `0` days, a blank role or a very short background to see the failure route.

## Code Walkthrough

| Step | What Happens |
|---|---|
| 1 | Define the Pydantic models and `InterviewState` |
| 2 | `ask_model` and `ask_text` are the only functions that call the LLM |
| 3 | Define the node functions |
| 4 | Define the three routing functions |
| 5 | Add nodes and edges in `build_graph()` |
| 6 | Compile the graph as `app` |
| 7 | `run_interview_prep()` streams the updates and merges them |
| 8 | `render_report()` builds the Markdown shown and saved |

## Important Note

This is a learning project. The plans and readiness scores come from an AI model working from a short description, so treat them as practice guidance, not a prediction of interview results.

## Key Takeaways

- State holds the data that travels through the graph.
- Nodes are normal Python functions that read state and return updates.
- A router that returns a list sends the graph down several branches at once.
- Fan-in uses separate edges, so the decision node runs once after the started branches finish.
- Not every node needs an LLM. Plain-Python nodes are faster, free and easy to test.
