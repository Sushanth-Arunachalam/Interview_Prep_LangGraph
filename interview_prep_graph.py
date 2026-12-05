"""Interview Prep Coach - a LangGraph parallel-workflow project.

Flow:
    START -> validate_input --(bad input)--> fix_inputs -> END
                  |
            understand_role
                  |   (conditional fan-out: which coaches run depends on interview type)
    technical_coach | behavioral_coach | company_coach | questions_coach   (parallel)
                  |   (fan-in)
            decide_prep_level
                  |-- light     --> light_practice_plan  -> END
                  |-- intensive --> intensive_prep_plan  -> END
"""
import argparse
import math
import operator
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, List, Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, field_validator

load_dotenv()

MODEL_NAME = "gpt-4.1-mini"
VALID_INTERVIEW_TYPES = ("technical", "behavioral", "mixed")
ALL_COACHES = ["technical_coach", "behavioral_coach", "company_coach", "questions_coach"]
MAX_DAYS = 365
MIN_BACKGROUND_CHARS = 20

# Decision thresholds (see choose_prep_level)
LOW_SCORE = 3        # any skill area at or below this -> intensive
AVG_THRESHOLD = 6    # average below this -> intensive
URGENT_DAYS = 3      # this few days or fewer ...
URGENT_AVG = 8       # ... and average below this -> intensive

AREA_TITLES = {
    "technical": "Technical coach",
    "behavioral": "Behavioral coach",
    "company": "Company research coach",
    "questions": "Questions-to-ask coach",
}


# ---------------------------------------------------------------------------
# Structured outputs (what the model must return) and graph state
# ---------------------------------------------------------------------------
class RoleProfile(BaseModel):
    """Output of understand_role."""

    role_title: str = Field(description="Clean job title")
    seniority: str = Field(description="One of: intern, junior, mid, senior, lead")
    key_skills: List[str] = Field(description="Skills this role is usually hired for")
    strengths: List[str] = Field(description="Strengths visible in the candidate's background")
    gaps: List[str] = Field(description="Likely gaps between the background and the role")
    summary: str = Field(description="Two sentences on how the candidate fits the role")


class CoachReport(BaseModel):
    """Output of the two SCORED coaches (technical and behavioral)."""

    area: str = Field(description="technical or behavioral")
    readiness: int = Field(description="1 (not ready) to 10 (fully ready)")
    sample_questions: List[str] = Field(description="4-5 realistic interview questions")
    prep_actions: List[str] = Field(description="3-4 concrete preparation actions")
    tip: str = Field(description="One short, practical tip")

    @field_validator("readiness")
    @classmethod
    def clamp_readiness(cls, value: int) -> int:
        return max(1, min(10, int(value)))


class PrepNotes(BaseModel):
    """Output of the two NOTES coaches (company research and questions to ask)."""

    area: str = Field(description="company or questions")
    main_points: List[str] = Field(description="5-6 key points for this area")
    tips: List[str] = Field(description="2-3 practical tips")


class InterviewState(BaseModel):
    # Inputs
    role: str = ""
    company: str = ""
    background: str = ""
    days_until_interview: int = 7
    interview_type: str = "mixed"
    # Validation
    input_error: str = ""
    # Understanding
    profile: Optional[RoleProfile] = None
    # Parallel coach outputs (a coach that did not run stays None)
    technical_report: Optional[CoachReport] = None
    behavioral_report: Optional[CoachReport] = None
    company_report: Optional[PrepNotes] = None
    questions_report: Optional[PrepNotes] = None
    # Decision
    prep_level: str = ""
    decision_reason: str = ""
    # Final output
    final_plan: str = ""
    # Log of which nodes ran (the reducer appends instead of overwriting)
    messages: Annotated[list, operator.add] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# The only two places the LLM is called (tests replace these two functions)
# ---------------------------------------------------------------------------
_llm = None


def get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model=MODEL_NAME, temperature=0.3)
    return _llm


def ask_model(schema, system: str, human: str):
    """Call the model and get back a validated Pydantic object."""
    chain = get_llm().with_structured_output(schema, method="function_calling")
    return chain.invoke([("system", system), ("human", human)])


def ask_text(system: str, human: str) -> str:
    """Call the model and get back plain text."""
    return get_llm().invoke([("system", system), ("human", human)]).content


# ---------------------------------------------------------------------------
# Helpers (pure Python, easy to test)
# ---------------------------------------------------------------------------
def candidate_context(state: InterviewState) -> str:
    lines = [f"Target role: {state.role}"]
    if state.company:
        lines.append(f"Company: {state.company}")
    lines.append(f"Days until the interview: {state.days_until_interview}")
    lines.append(f"Interview type: {state.interview_type}")
    lines.append(f"Candidate background: {state.background}")
    if state.profile:
        lines.append(f"Role profile: {state.profile.model_dump_json()}")
    return "\n".join(lines)


def reports_text(state: InterviewState) -> str:
    parts = []
    for area in ("technical", "behavioral", "company", "questions"):
        report = getattr(state, f"{area}_report")
        if report:
            parts.append(f"## {AREA_TITLES[area]}\n{report.model_dump_json()}")
    return "\n\n".join(parts)


def schedule_hint(days: int) -> str:
    """Tell the plan writer how to structure the schedule for the time available."""
    if days == 0:
        return "The interview is TODAY. Give a one-day, hour-by-hour checklist."
    if days <= 7:
        return (
            f"Give a day-by-day plan for each of the {days} day(s), "
            "plus a short checklist for the morning of the interview."
        )
    weeks = math.ceil(days / 7)
    if weeks <= 4:
        return f"Give a week-by-week plan for {weeks} week(s), with a short final-day checklist."
    return (
        f"The interview is {days} days away. Give a 4-phase plan, "
        "ending with a final-week checklist."
    )


def choose_prep_level(days: int, scores: List[int]):
    """Decide light vs intensive from readiness scores and time left."""
    if not scores:
        return "intensive", "No readiness scores were available, so intensive prep is the safe choice."
    average = sum(scores) / len(scores)
    lowest = min(scores)
    if lowest <= LOW_SCORE:
        return "intensive", f"Your weakest skill area scored {lowest}/10."
    if average < AVG_THRESHOLD:
        return "intensive", f"Average readiness is only {average:.1f}/10."
    if days <= URGENT_DAYS and average < URGENT_AVG:
        return "intensive", f"Only {days} day(s) left and average readiness is {average:.1f}/10."
    return "light", f"Average readiness is {average:.1f}/10 and you have {days} day(s) to polish."


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def validate_input(state: InterviewState) -> dict:
    """Plain-Python check (no LLM). Bad input never reaches the model."""
    errors = []
    role = state.role.strip()
    background = state.background.strip()
    interview_type = state.interview_type.strip().lower() or "mixed"

    if len(role) < 2:
        errors.append("Please enter the job role you are interviewing for.")
    if len(background) < MIN_BACKGROUND_CHARS:
        errors.append("Please describe your background in at least a sentence or two.")
    if state.days_until_interview < 0:
        errors.append("The interview date cannot be in the past (days must be 0 or more).")
    elif state.days_until_interview > MAX_DAYS:
        errors.append(f"The interview is more than {MAX_DAYS} days away. Come back closer to the date.")
    if interview_type not in VALID_INTERVIEW_TYPES:
        errors.append("Interview type must be technical, behavioral or mixed.")

    if errors:
        return {
            "input_error": "\n".join(errors),
            "messages": ["validate_input: invalid input -> fix_inputs"],
        }
    return {
        "input_error": "",
        "role": role,
        "company": state.company.strip(),
        "background": background,
        "interview_type": interview_type,
        "messages": ["validate_input: input OK"],
    }


def route_after_validation(state: InterviewState) -> str:
    return "fix_inputs" if state.input_error else "understand_role"


def fix_inputs(state: InterviewState) -> dict:
    """Final node for the bad-input route (no LLM)."""
    bullets = "\n".join(f"- {line}" for line in state.input_error.split("\n"))
    return {
        "final_plan": f"I could not build a plan yet. Please fix the following and try again:\n{bullets}",
        "messages": ["fix_inputs: explained what to fix"],
    }


def understand_role(state: InterviewState) -> dict:
    system = (
        "You are a senior hiring manager. Read the candidate's details and describe "
        "the role and how the candidate fits it. Use only the information given; "
        "if something is unknown, say so instead of guessing."
    )
    profile = ask_model(RoleProfile, system, candidate_context(state))
    return {
        "profile": profile,
        "messages": [f"understand_role: {profile.role_title} ({profile.seniority})"],
    }


def route_to_coaches(state: InterviewState) -> List[str]:
    """Conditional fan-out: return the list of coach nodes to run in parallel."""
    coaches = []
    if state.interview_type in ("technical", "mixed"):
        coaches.append("technical_coach")
    if state.interview_type in ("behavioral", "mixed"):
        coaches.append("behavioral_coach")
    coaches += ["company_coach", "questions_coach"]
    return coaches


def _skill_coach(state: InterviewState, area: str, focus: str) -> CoachReport:
    system = (
        f"You are an expert interview coach specialising in {area} questions.\n"
        f"AREA: {area}\n"
        f"{focus}\n"
        "Rate the candidate's CURRENT readiness from 1 (not ready) to 10 (fully ready), "
        "judging ONLY from the background given. Be honest and do not flatter.\n"
        "Give 4-5 realistic sample questions and 3-4 concrete prep actions that fit "
        "the time left before the interview."
    )
    report = ask_model(CoachReport, system, candidate_context(state))
    return report.model_copy(update={"area": area})


def _notes_coach(state: InterviewState, area: str, focus: str) -> PrepNotes:
    system = (
        f"You are an expert interview coach.\nAREA: {area}\n{focus}\n"
        "Give 5-6 main points and 2-3 practical tips. Keep each item to one sentence."
    )
    notes = ask_model(PrepNotes, system, candidate_context(state))
    return notes.model_copy(update={"area": area})


def technical_coach(state: InterviewState) -> dict:
    report = _skill_coach(
        state,
        "technical",
        "Focus on role-specific technical and problem-solving questions "
        "at the candidate's seniority level.",
    )
    return {
        "technical_report": report,
        "messages": [f"technical_coach: readiness {report.readiness}/10"],
    }


def behavioral_coach(state: InterviewState) -> dict:
    report = _skill_coach(
        state,
        "behavioral",
        "Focus on behavioral questions answered with the STAR method "
        "(Situation, Task, Action, Result). Judge readiness by how much real "
        "evidence (teamwork, conflict, ownership, results) the background shows.",
    )
    return {
        "behavioral_report": report,
        "messages": [f"behavioral_coach: readiness {report.readiness}/10"],
    }


def company_coach(state: InterviewState) -> dict:
    notes = _notes_coach(
        state,
        "company",
        "Focus on what to research about the company and the role, and how to "
        "connect the candidate's background to it. If no company was named, "
        "explain how to research any employer in this industry.",
    )
    return {"company_report": notes, "messages": ["company_coach: research notes ready"]}


def questions_coach(state: InterviewState) -> dict:
    notes = _notes_coach(
        state,
        "questions",
        "Focus on smart questions the candidate should ask the interviewer. "
        "main_points are the questions; tips say what to listen for in the answers.",
    )
    return {"questions_report": notes, "messages": ["questions_coach: questions ready"]}


def decide_prep_level(state: InterviewState) -> dict:
    """Fan-in node: runs once after every coach that was started has finished."""
    scores = [
        report.readiness
        for report in (state.technical_report, state.behavioral_report)
        if report is not None
    ]
    level, reason = choose_prep_level(state.days_until_interview, scores)
    return {
        "prep_level": level,
        "decision_reason": reason,
        "messages": [f"decide_prep_level: {level} ({reason})"],
    }


def route_after_decision(state: InterviewState) -> str:
    return "intensive_prep_plan" if state.prep_level == "intensive" else "light_practice_plan"


def _plan_human_message(state: InterviewState) -> str:
    return (
        f"{candidate_context(state)}\n\n"
        f"Why this plan type was chosen: {state.decision_reason}\n\n"
        f"Coach reports (JSON):\n{reports_text(state)}"
    )


def light_practice_plan(state: InterviewState) -> dict:
    system = (
        "PLAN TYPE: LIGHT PRACTICE PLAN.\n"
        "You are an interview coach. The candidate already has a solid base, so write a "
        "calm plan of about 30-45 minutes per day: review the key questions, practise "
        "2-3 spoken answers a day, and polish the weakest area.\n"
        f"{schedule_hint(state.days_until_interview)}\n"
        "Use clear headings and short bullets, stay under 450 words, and base everything "
        "on the coach reports. Do not invent facts about the candidate."
    )
    plan = ask_text(system, _plan_human_message(state))
    return {"final_plan": plan.strip(), "messages": ["light_practice_plan: plan written"]}


def intensive_prep_plan(state: InterviewState) -> dict:
    system = (
        "PLAN TYPE: INTENSIVE PREP PLAN.\n"
        "You are an interview coach. The candidate needs focused work, so write a "
        "demanding but realistic plan of about 60-120 minutes per day. Start with the "
        "weakest area, include timed mock answers or mock interviews, and prioritise the "
        "highest-impact topics first.\n"
        f"{schedule_hint(state.days_until_interview)}\n"
        "Use clear headings and short bullets, stay under 550 words, and base everything "
        "on the coach reports. Do not invent facts about the candidate."
    )
    plan = ask_text(system, _plan_human_message(state))
    return {"final_plan": plan.strip(), "messages": ["intensive_prep_plan: plan written"]}


# ---------------------------------------------------------------------------
# Build and compile the graph
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(InterviewState)

    graph.add_node("validate_input", validate_input)
    graph.add_node("fix_inputs", fix_inputs)
    graph.add_node("understand_role", understand_role)
    graph.add_node("technical_coach", technical_coach)
    graph.add_node("behavioral_coach", behavioral_coach)
    graph.add_node("company_coach", company_coach)
    graph.add_node("questions_coach", questions_coach)
    graph.add_node("decide_prep_level", decide_prep_level)
    graph.add_node("light_practice_plan", light_practice_plan)
    graph.add_node("intensive_prep_plan", intensive_prep_plan)

    graph.add_edge(START, "validate_input")
    graph.add_conditional_edges(
        "validate_input", route_after_validation, ["fix_inputs", "understand_role"]
    )
    graph.add_edge("fix_inputs", END)

    # Conditional fan-out: the router returns a LIST of nodes to run in parallel.
    graph.add_conditional_edges("understand_role", route_to_coaches, ALL_COACHES)

    # Fan-in: separate edges (not a list), so the decision node runs once
    # after whichever coaches were started have finished.
    for coach in ALL_COACHES:
        graph.add_edge(coach, "decide_prep_level")

    graph.add_conditional_edges(
        "decide_prep_level", route_after_decision, ["light_practice_plan", "intensive_prep_plan"]
    )
    graph.add_edge("light_practice_plan", END)
    graph.add_edge("intensive_prep_plan", END)
    return graph.compile()


app = build_graph()


# ---------------------------------------------------------------------------
# Running the graph and showing results
# ---------------------------------------------------------------------------
def run_interview_prep(role, background, days, interview_type="mixed", company="", on_update=None) -> dict:
    """Run the graph, streaming node updates, and return the merged final values."""
    initial = {
        "role": role,
        "company": company,
        "background": background,
        "days_until_interview": days,
        "interview_type": interview_type,
    }
    result = dict(initial)
    result["messages"] = []
    for chunk in app.stream(initial, stream_mode="updates"):
        for node, update in chunk.items():
            if not isinstance(update, dict):
                continue
            if on_update:
                on_update(node, update)
            for key, value in update.items():
                if key == "messages":
                    result["messages"].extend(value)
                else:
                    result[key] = value
    return result


def _bullets(items) -> List[str]:
    return [f"- {item}" for item in items]


def render_report(result: dict) -> str:
    """Turn the final values into a Markdown report (used for screen and file)."""
    if result.get("input_error"):
        return "# Interview prep: please fix your input\n\n" + result.get("final_plan", "")

    role = result.get("role", "")
    company = result.get("company", "")
    lines = [
        f"# Interview prep plan: {role}" + (f" at {company}" if company else ""),
        "",
        f"**Interview type:** {result.get('interview_type')}  |  "
        f"**Days left:** {result.get('days_until_interview')}  |  "
        f"**Plan:** {result.get('prep_level', '').upper()}",
        f"**Why:** {result.get('decision_reason', '')}",
        "",
    ]

    profile = result.get("profile")
    if profile:
        lines += [
            "## Role snapshot",
            profile.summary,
            "",
            "**Strengths:** " + ", ".join(profile.strengths),
            "**Gaps:** " + ", ".join(profile.gaps),
            "",
        ]

    skill_reports = [(a, result.get(f"{a}_report")) for a in ("technical", "behavioral")]
    skill_reports = [(a, r) for a, r in skill_reports if r]
    if skill_reports:
        lines += ["## Readiness", "", "| Area | Readiness |", "|---|---|"]
        lines += [f"| {AREA_TITLES[a]} | {r.readiness}/10 |" for a, r in skill_reports]
        lines.append("")
    for area, report in skill_reports:
        lines += [f"## {AREA_TITLES[area]}", "", "**Sample questions**", *_bullets(report.sample_questions)]
        lines += ["", "**Prep actions**", *_bullets(report.prep_actions), "", f"**Tip:** {report.tip}", ""]

    for area in ("company", "questions"):
        notes = result.get(f"{area}_report")
        if notes:
            lines += [f"## {AREA_TITLES[area]}", "", *_bullets(notes.main_points), ""]
            lines += ["**Tips**", *_bullets(notes.tips), ""]

    lines += ["## Your plan", "", result.get("final_plan", "")]
    return "\n".join(lines)


def save_report(report: str) -> Path:
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"interview_prep_{datetime.now():%Y%m%d_%H%M%S}.md"
    path.write_text(report, encoding="utf-8")
    return path


def show_progress(node: str, update: dict, debug: bool = False) -> None:
    print(f"  [done] {node}")
    if debug:
        compact = {
            key: (value.model_dump() if hasattr(value, "model_dump") else value)
            for key, value in update.items()
        }
        text = str(compact)
        print(f"         {text[:300]}{'...' if len(text) > 300 else ''}")


def run_once(role, background, days, interview_type, company, debug=False) -> None:
    print("\nRunning the graph...\n")
    result = run_interview_prep(
        role, background, days, interview_type, company,
        on_update=lambda node, update: show_progress(node, update, debug),
    )
    report = render_report(result)
    print("\n" + "=" * 60)
    print(report)
    print("=" * 60)
    print("Message log (which nodes ran):")
    for message in result["messages"]:
        print(f"  - {message}")
    if not result.get("input_error"):
        print(f"\nSaved to: {save_report(report)}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def read_background() -> str:
    print("Your background: skills, experience, projects.")
    print("Paste it, then type END on its own line:")
    lines = []
    while True:
        line = input()
        if line.strip() == "END":
            return " ".join(lines).strip()
        lines.append(line)


def interactive_loop(debug: bool) -> None:
    print("=" * 60)
    print("INTERVIEW PREP COACH (LangGraph + OpenAI)")
    print("Type 'quit' at the role prompt to exit.")
    print("=" * 60)
    while True:
        print()
        role = input("Target role (e.g. Data Analyst): ").strip()
        if role.lower() in {"quit", "exit", "q"}:
            break
        company = input("Company (optional, press Enter to skip): ").strip()
        while True:
            raw_days = input("Days until the interview (0 = today): ").strip()
            try:
                days = int(raw_days)
                break
            except ValueError:
                print("  Please enter a whole number, for example 5.")
        interview_type = input("Interview type: technical / behavioral / mixed [mixed]: ").strip()
        background = read_background()
        run_once(role, background, days, interview_type or "mixed", company, debug)
    print("Goodbye!")


def parse_args():
    parser = argparse.ArgumentParser(description="Interview Prep Coach (LangGraph)")
    parser.add_argument("--debug", action="store_true", help="show what each node returned")
    parser.add_argument("--graph", action="store_true", help="print the graph as Mermaid and exit")
    parser.add_argument("--role", help="run once without prompts (also needs --background and --days)")
    parser.add_argument("--company", default="")
    parser.add_argument("--background", default="")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--type", dest="interview_type", default="mixed",
                        choices=VALID_INTERVIEW_TYPES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.graph:
        print(app.get_graph().draw_mermaid())
        return
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    if args.role:
        run_once(args.role, args.background, args.days, args.interview_type, args.company, args.debug)
    else:
        interactive_loop(args.debug)


if __name__ == "__main__":
    main()
