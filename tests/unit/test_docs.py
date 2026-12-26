"""Keep the documentation consistent with the configuration it describes."""

from __future__ import annotations

import json
import re

import matplotlib
import pytest

from fraudguard.config import Project
from fraudguard.training_config import load_policy_config, load_training_config
from tests.conftest import ROOT


def test_data_dictionary_lists_every_column(project: Project) -> None:
    text = (ROOT / "docs" / "data_dictionary.md").read_text("utf-8")
    missing = [name for name in project.features.names if f"`{name}`" not in text]
    assert missing == []


def test_amendment_a1_matches_the_pre_registered_configs(project: Project) -> None:
    text = (ROOT / "docs" / "methodology" / "evaluation_protocol.md").read_text("utf-8")
    tuning = load_training_config(project).tuning
    policy = load_policy_config(project)
    assert "### 10.1 Amendment A1" in text
    assert "**No pruning:**" in text
    assert f"after {tuning.max_trials} completed trials" in text
    assert f"or {tuning.time_limit_minutes:g} minutes" in text
    assert f"at least {tuning.min_trials} trials" in text
    assert f"`r = {policy.assumptions.review_effectiveness.value:g}`" in text
    plan = (ROOT / "docs" / "plans" / "phase2_plan.md").read_text("utf-8")
    assert "(revision 5)" in plan


def test_amendment_a2_keeps_out_of_fold_calibration(project: Project) -> None:
    text = (ROOT / "docs" / "methodology" / "evaluation_protocol.md").read_text("utf-8")
    calibration = load_training_config(project).calibration
    assert "### 10.2 Amendment A2" in text
    assert calibration.folds == 5 and calibration.policy_fitting_uses == "out_of_fold"
    assert "historical\nbaseline with known selection leakage" in text


def test_the_resume_procedure_is_documented() -> None:
    """A1.12 and its procedure name the flags and every refusal the code can raise."""
    from fraudguard.models import journal

    protocol = (ROOT / "docs" / "methodology" / "evaluation_protocol.md").read_text("utf-8")
    assert "**A1.12 Safe resume of Stage B searches" in protocol
    assert "**A1.13 Code check before and after every Stage B trial" in protocol
    assert "**A1.14 Failed trials: stop and ask" in protocol
    assert "A1.1-A1.14" in protocol
    procedure = (ROOT / "docs" / "methodology" / "stage_b_resume.md").read_text("utf-8")
    for flag in ("--resume", "--rerun-memory-aborted", "--continue-after-failure", "--single-item"):
        assert flag in procedure
    for stop in ("TrialFailedError", "CodeChangedError"):  # stops during a run, exit code 3
        assert f"`{stop}`" in procedure
    refusals = [
        name
        for name, value in vars(journal).items()
        if isinstance(value, type) and issubclass(value, journal.JournalError)
    ]
    assert len(refusals) >= 9
    assert [name for name in refusals if f"`{name}`" not in procedure] == []


def test_protocol_matches_configured_splits(project: Project) -> None:
    text = (ROOT / "docs" / "methodology" / "evaluation_protocol.md").read_text("utf-8")
    splits = project.data.splits
    assert splits.train_months == (0, 1, 2, 3, 4) and "| 0-4 | Training |" in text
    assert splits.validation_months == (5,) and "| 5 | Validation |" in text
    assert splits.test_months == (6, 7) and "| 6-7 | Final test |" in text


PUBLIC_PAGES = (
    "README.md",
    "docs/model_card.md",
    "docs/running_the_pipeline.md",
    "docs/data_licence.md",
    "1_Data/README.md",
    "2_Notebook/README.md",
)
WALKTHROUGH = ROOT / "notebooks" / "fraudguard_walkthrough.ipynb"


def _final() -> dict:
    return json.loads((ROOT / "reports/final/final_evaluation.json").read_text("utf-8"))


def _shown(value: float, bounds: dict[str, float], form: str) -> tuple[str, str]:
    return f"{value:{form}}", f"[{bounds['low']:{form}}, {bounds['high']:{form}}]"


def test_the_readme_and_model_card_quote_the_final_report() -> None:
    result = _final()
    readme = (ROOT / "README.md").read_text("utf-8")
    card = (ROOT / "docs/model_card.md").read_text("utf-8")
    forms = {"recall_at_fpr": ".1%", "pr_auc": ".3f", "roc_auc": ".3f"}
    for name, model in result["models"].items():
        for key, form in forms.items():
            value, bounds = _shown(model[key], model["intervals"][key], form)
            assert re.search(rf"\**{re.escape(value)}\** {re.escape(bounds)}", readme), (name, key)
    champion = result["models"]["champion"]
    for key in forms:
        value, bounds = _shown(champion[key], champion["intervals"][key], ".4f")
        assert f"{value} {bounds}" in card
    young, old = result["fairness"]["at_5pct_fpr"]
    times = f"{old['fpr'] / young['fpr']:.1f} times as often"
    assert times in " ".join(readme.split()) and times in card
    policy, simple = result["policies"]["headline"], result["simple_baselines"]
    cost = policy["simulated_cost_per_1000"]
    saved = 1 - cost / simple["approve_all"]["simulated_cost_per_1000"]
    lead = 1 - cost / simple["review_top_share"]["simulated_cost_per_1000"]
    assert f"{saved:.0%} cheaper than approving everything" in readme
    assert f"{lead:.0%} cheaper than simply reviewing" in " ".join(readme.split())
    assert f"{policy['review_share']:.1%} of applications to review" in readme
    for text in (readme, card):
        assert "historical baseline with known selection leakage" in " ".join(text.split())


def test_the_invalid_claims_appear_only_as_a_correction() -> None:
    text = (ROOT / "README.md").read_text("utf-8")
    before, correction = text.split("## A correction")
    assert "0.97" not in before and "0.96" not in before
    assert "Both claims\nwere wrong" in correction


@pytest.mark.parametrize("page", PUBLIC_PAGES)
def test_every_local_link_leads_somewhere(page: str) -> None:
    path = ROOT / page
    for target in re.findall(r"\]\(([^)#\s]+)[^)]*\)", path.read_text("utf-8")):
        if not target.startswith("http"):
            assert (path.parent / target).exists(), target


def test_the_walkthrough_notebook_runs_and_is_stored_clean(monkeypatch) -> None:
    matplotlib.use("Agg")
    monkeypatch.chdir(WALKTHROUGH.parent)
    text = WALKTHROUGH.read_text("utf-8")
    assert "Users" not in text  # no path of the machine it was run on
    cells = json.loads(text)["cells"]
    namespace: dict = {}
    for cell in cells:
        source = "".join(cell["source"])
        for target in re.findall(r"\]\((\.\./[^)#\s]+)\)", source):
            assert (WALKTHROUGH.parent / target).exists(), target
        if cell["cell_type"] == "code":
            assert all(output["output_type"] != "error" for output in cell["outputs"])
            exec(compile(source, WALKTHROUGH.name, "exec"), namespace)
    matplotlib.pyplot.close("all")
    # The policy in the walkthrough is the frozen one.
    frozen = _final()["policies"]["headline"]
    assert namespace["limited"].review_from == pytest.approx(frozen["review_from"])
    assert namespace["limited"].decline_from == pytest.approx(frozen["decline_from"])


def test_the_committed_reports_hold_no_row_level_lists() -> None:
    """The dataset licence: aggregates only (docs/data_licence.md)."""

    def longest(value: object) -> int:
        if isinstance(value, dict):
            return max(map(longest, value.values()), default=0)
        if isinstance(value, list):
            return max(len(value), *map(longest, value)) if value else 0
        return 0

    for path in (ROOT / "reports").rglob("*.json"):
        assert longest(json.loads(path.read_text("utf-8"))) <= 200, path.name
