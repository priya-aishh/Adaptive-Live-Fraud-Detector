"""Package the tested synthetic demo without source CSVs, secrets or local state."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
included = []
for folder in ("fraudshield", "web", "tests"):
    included.extend(p for p in (ROOT / folder).glob("*") if p.is_file() and p.suffix in (".py", ".html", ".css", ".js"))
for name in ("prepare_sparkov.py", "train.py", "evaluate_policy.py", "feedback_report.py", "offline_policy_experiment.py", "compare_models.py", "demo.py"):
    included.append(ROOT / "scripts" / name)
for name in ("xgboost.json", "isolation.joblib", "metadata.json", "policy_validation.json"):
    included.append(ROOT / "models" / name)
included.extend((ROOT / "requirements.txt", ROOT / "README.md"))
out = ROOT / "FraudShield_Colab_Bundle.zip"
with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=9) as archive:
    for path in sorted(included):
        archive.write(path, path.relative_to(ROOT))
print(f"{out} ({len(included)} files)")
