import json
from pathlib import Path

import pytest

from afterimage.speclab.corpus import Prompt
from afterimage.speclab.feedback_screen import other_campaign_ids, planner_split


def test_planner_restart_preserves_original_draw(tmp_path):
    prompts = [Prompt(f"{task}-{i}", str(task), f"Prompt {task}-{i}")
               for task in range(6) for i in range(40)]
    screen, confirm = planner_split(tmp_path, set(), prompts)
    ids = {"screen": [p.case_id for p in screen], "confirm": [p.case_id for p in confirm]}
    (tmp_path / "manifest.json").write_text(json.dumps(ids))
    unrelated = {p.case_id for p in prompts} - set(ids["screen"] + ids["confirm"])
    assert planner_split(tmp_path, unrelated, prompts) == (screen, confirm)
    with pytest.raises(ValueError, match=confirm[0].case_id):
        planner_split(tmp_path, {confirm[0].case_id}, prompts)


def test_prior_ids_cover_foreign_reservations_and_saved_references(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("results")
    for campaign in ("planner", "other"):
        directory = root / campaign
        directory.mkdir(parents=True)
        row = {"id": campaign + "-reserved", "prompt": campaign}
        (directory / "confirm-prompts.jsonl").write_text(json.dumps(row) + "\n")
        case = {"case_id": campaign + "-used", "prompt_token_ids": [1], "generated_token_ids": [2]}
        (directory / "screen-reference.json").write_text(json.dumps({"corpus": [case]}))
    assert other_campaign_ids(root, (root / "planner").resolve()) == {"other-reserved", "other-used"}
