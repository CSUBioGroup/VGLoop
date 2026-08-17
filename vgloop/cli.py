from __future__ import annotations

import argparse
import json
from pathlib import Path

REQUIRED_PROFILE_KEYS = {
    "profile",
    "dataset",
    "genome",
    "contact_mode",
    "chromosomes",
    "paths",
    "features",
}

ACTIVE_PROFILES = {"mes_imputed"}
OPTIONAL_PROFILES = {"hpfc_raw"}


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_yaml(path: Path) -> dict:
    text = _read_text(path)
    if "INACTIVE_PROFILE:" in text:
        raise SystemExit(
            f"{path} is an inactive commented template. Copy it to a local YAML file, "
            "remove the INACTIVE_PROFILE marker, uncomment the hPFC settings, replace all data paths, "
            "and pass --allow-optional only if you intentionally want to run the hPFC raw workflow."
        )

    try:
        import yaml  # type: ignore
    except Exception:
        # Lightweight fallback for the bundled active profile template. Full YAML
        # support is provided by PyYAML in the released environment.
        data: dict[str, object] = {}
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].rstrip()
            if not line or line.startswith(" ") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip().replace("\ufeff", "")
            value = value.strip()
            data[key] = value if value else {}
        return data

    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config must be a YAML mapping: {path}")
    return data


def validate_config(path: Path, allow_optional: bool = False) -> dict:
    data = _load_yaml(path)
    missing = sorted(REQUIRED_PROFILE_KEYS - set(data))
    if missing:
        raise SystemExit(f"Config {path} is missing required keys: {', '.join(missing)}")

    profile = data.get("profile")
    if profile in OPTIONAL_PROFILES and not allow_optional:
        raise SystemExit(
            f"Profile '{profile}' is documented but inactive in the public default release. "
            "Use --allow-optional only after uncommenting a local hPFC config and replacing paths."
        )
    if profile not in ACTIVE_PROFILES | OPTIONAL_PROFILES:
        raise SystemExit(f"Unknown profile: {profile}")

    contact_mode = data.get("contact_mode")
    if contact_mode not in {"raw", "imputed"}:
        raise SystemExit("contact_mode must be either 'raw' or 'imputed'")
    return data


def smoke_test(repo_root: Path) -> None:
    required = [
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "environment.yml",
        "configs/mes_imputed.yaml",
        "configs/hpfc_raw.yaml",
        "vgloop/model.py",
        "vgloop/metrics.py",
        "docs/data_availability.md",
        "docs/hpfc_optional_workflow.md",
    ]
    missing = [item for item in required if not (repo_root / item).exists()]
    if missing:
        raise SystemExit("Smoke test failed; missing files: " + ", ".join(missing))
    print("VGLoop smoke test passed: active mES scaffold and optional hPFC notes are present.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="VGLoop public release draft CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate-config", help="Validate a YAML profile without running VGLoop")
    p_validate.add_argument("--config", required=True, type=Path)
    p_validate.add_argument(
        "--allow-optional",
        action="store_true",
        help="Allow documented inactive profiles after the user has uncommented a local config",
    )

    p_smoke = sub.add_parser("smoke-test", help="Run a no-data repository smoke test")
    p_smoke.add_argument("--dry-run", action="store_true", help="Reserved for compatibility; smoke-test is always no-data")

    for name in ["train", "predict"]:
        p = sub.add_parser(name, help=f"Prepare a {name} run from a YAML profile")
        p.add_argument("--config", required=True, type=Path)
        p.add_argument(
            "--allow-optional",
            action="store_true",
            help="Allow documented inactive profiles after the user has uncommented a local config",
        )
        p.add_argument("--execute", action="store_true", help="Reserved for future execution after data paths are populated")

    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]

    if args.command == "smoke-test":
        smoke_test(repo_root)
        return

    if args.command == "validate-config":
        data = validate_config(args.config, allow_optional=args.allow_optional)
        print(json.dumps({"status": "ok", "profile": data.get("profile"), "contact_mode": data.get("contact_mode")}, indent=2))
        return

    if args.command in {"train", "predict"}:
        data = validate_config(args.config, allow_optional=args.allow_optional)
        print(json.dumps({
            "status": "prepared",
            "command": args.command,
            "profile": data.get("profile"),
            "dataset": data.get("dataset"),
            "contact_mode": data.get("contact_mode"),
            "execute": bool(args.execute),
            "note": "The public default workflow is mes_imputed. hPFC raw is retained as a commented optional template and requires explicit reactivation."
        }, indent=2))
        return


if __name__ == "__main__":
    main()

