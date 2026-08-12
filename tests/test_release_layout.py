from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"


def test_core_files_are_present() -> None:
    required = {
        "models_winner.py",
        "winner_repro_data.py",
        "train_winner_targeted.py",
        "train_winner_segloss.py",
        "infer_winner_targeted.py",
        "decoder_phase_correction.py",
        "eval_inpainted_region_seg_dice.py",
        "models_coarse_tissue_feedback.py",
        "models_gated.py",
        "train_stage2_combo.py",
        "train_stage2_spade.py",
    }
    assert required <= {path.name for path in CODE.glob("*.py")}


def test_all_python_sources_parse() -> None:
    paths = sorted(CODE.glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    assert paths
    for path in paths:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_release_excludes_internal_documents() -> None:
    forbidden = {"paper", "reviews", "notes", "camera_ready", "project_record"}
    relative_parts = {
        part.lower()
        for path in ROOT.rglob("*")
        for part in path.relative_to(ROOT).parts
    }
    assert forbidden.isdisjoint(relative_parts)
