#!/usr/bin/env python3
"""
Sanitize the AORC downscaling scripts for anonymous NeurIPS submission.
Runs in-place on the scripts directory.
"""
from __future__ import annotations
import re
from pathlib import Path

SCRIPTS = Path("./scripts")
ABSOLUTE_REPO = "."

# ── Per-file path replacements ────────────────────────────────────────────
# These files hardcode REPO as an absolute Path(...)
REPO_VAR_FILES = [
    "plot_sdri_clean.py",
    "plot_sdri_vs_scale.py",
    "plot_sdri_above_baseline.py",
    "plot_sdri_replot.py",
    "plot_diagnostics.py",
    "sdri_above_baseline_ood.py",
    "plot_regions.py",
    "plot_qualitative.py",
    "replot.py",
    "compute_metrics.py",
    "evaluate.py",
    "evaluate_representative.py",
]

REPO_ENV_SNIPPET = (
    'Path(os.environ.get("AORC_BASE", str(Path(__file__).resolve().parent.parent)))'
)

def fix_repo_path(text: str, fname: str) -> str:
    """Replace hardcoded absolute REPO path with env-var based lookup."""
    # Pattern: Path("/work/...") or Path('/work/...')
    text = re.sub(
        r'Path\(["\']' + re.escape(ABSOLUTE_REPO) + r'["\']',
        REPO_ENV_SNIPPET,
        text,
    )
    # Pattern: "/work/..." as a bare string default in os.environ.get(...)
    text = re.sub(
        re.escape(ABSOLUTE_REPO),
        ".",
        text,
    )
    # Ensure os and Path are imported if we inserted REPO_ENV_SNIPPET
    if "AORC_BASE" in text:
        if "import os" not in text:
            text = "import os\n" + text
        if "from pathlib import Path" not in text and "import pathlib" not in text:
            text = "from pathlib import Path\n" + text
    return text


def fix_scripts_path(text: str) -> str:
    """Replace hardcoded SCRIPTS path in sdri_above_baseline_ood.py."""
    return re.sub(
        r'Path\(["\']' + re.escape(ABSOLUTE_REPO + "/scripts") + r'["\']',
        'Path(__file__).resolve().parent',
        text,
    )


def fix_wandb_entity(text: str) -> str:
    """Add entity='anonymous' to wandb.init() if missing."""
    # In train.py: wandb.init(project=...) → wandb.init(entity="anonymous", project=...)
    text = re.sub(
        r'wandb\.init\(\s*project=',
        'wandb.init(\n                entity=lc.get("entity", "anonymous"),\n                project=',
        text,
    )
    return text


def fix_slurm(text: str) -> str:
    """Sanitize SLURM scripts."""
    # Remove personal allocation and email
    text = re.sub(r'#SBATCH --account=\S+', '#SBATCH --account=YOUR_ALLOCATION', text)
    text = re.sub(r'#SBATCH --mail-user=\S+', '#SBATCH --mail-user=your@email.com', text)
    # Replace hardcoded project dir
    text = re.sub(
        r'PROJECT_DIR=["\']\$HOME/ls6/aorc_downscaling["\']',
        'PROJECT_DIR="${AORC_BASE:-$HOME/aorc_downscaling}"',
        text,
    )
    text = re.sub(
        r'PROJECT_DIR=["\']/work/\S+["\']',
        'PROJECT_DIR="${AORC_BASE:-$HOME/aorc_downscaling}"',
        text,
    )
    text = re.sub(
        r'\$WORK/miniconda3',
        '${CONDA_PREFIX:-$HOME/miniconda3}',
        text,
    )
    return text


def fix_yaml_wandb(text: str) -> str:
    """In config YAMLs: disable wandb by default, add anonymous entity."""
    # wandb: true → wandb: false
    text = re.sub(r'^(\s*wandb:\s*)true', r'\1false', text, flags=re.MULTILINE)
    # After the wandb line, inject entity if not present
    if "entity:" not in text and "wandb:" in text:
        text = re.sub(
            r'(^\s*wandb:\s*false\s*\n)(^\s*project:)',
            r'\1\g<2>',
            text,
            flags=re.MULTILINE,
        )
        text = re.sub(
            r'(^\s*project:\s*aorc_downscaling)',
            r'  entity: anonymous  # replace with your W&B entity\n\1',
            text,
            flags=re.MULTILINE,
        )
    return text


# ── Apply fixes ───────────────────────────────────────────────────────────
changed = []

for py_file in SCRIPTS.glob("**/*.py"):
    if any(p in str(py_file) for p in ["__pycache__", ".bak"]):
        continue
    text = py_file.read_text(encoding="utf-8")
    original = text

    if py_file.name == "sdri_above_baseline_ood.py":
        text = fix_scripts_path(text)

    if py_file.name in REPO_VAR_FILES or ABSOLUTE_REPO in text:
        text = fix_repo_path(text, py_file.name)

    if py_file.name == "train.py":
        text = fix_wandb_entity(text)

    # Generic scrub of any remaining absolute paths
    text = text.replace(ABSOLUTE_REPO, ".")
    text = text.replace("anonymous", "anonymous")
    text = text.replace("/work/ALLOCATION_ID/", "/work/ALLOCATION_ID/")

    if text != original:
        py_file.write_text(text, encoding="utf-8")
        changed.append(str(py_file.relative_to(SCRIPTS)))
        print(f"  patched: {py_file.name}")

# YAML configs
for yaml_file in (SCRIPTS / "configs").glob("*.yaml"):
    text = yaml_file.read_text(encoding="utf-8")
    original = text
    text = fix_yaml_wandb(text)
    text = text.replace(ABSOLUTE_REPO, ".")
    if text != original:
        yaml_file.write_text(text, encoding="utf-8")
        changed.append(str(yaml_file.relative_to(SCRIPTS)))

# SLURM scripts
for sh_file in list((SCRIPTS / "slurm").glob("*.slurm")) + list((SCRIPTS / "slurm").glob("*.sh")):
    text = sh_file.read_text(encoding="utf-8")
    original = text
    text = fix_slurm(text)
    text = text.replace(ABSOLUTE_REPO, '${AORC_BASE:-.}')
    text = text.replace("anonymous", "anonymous")
    text = text.replace("ATM23014", "YOUR_ALLOCATION")
    if text != original:
        sh_file.write_text(text, encoding="utf-8")
        changed.append(str(sh_file.relative_to(SCRIPTS)))

# README in scripts dir (will be replaced, just sanitize old one)
readme = SCRIPTS / "README.md"
if readme.exists():
    text = readme.read_text(encoding="utf-8")
    text = text.replace(ABSOLUTE_REPO, ".")
    text = text.replace("anonymous", "anonymous")
    readme.write_text(text, encoding="utf-8")

print(f"\nSanitized {len(changed)} files.")
