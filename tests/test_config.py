from pathlib import Path

import pytest
from pydantic import ValidationError

from recon.config import ModelConfig, RunSpec, derive_seed, load_model_config, load_run_spec


def test_example_run_spec_loads() -> None:
    spec = load_run_spec(Path("configs/run.example.yaml"))
    assert spec.models == Path("configs/models.yaml")
    assert spec.budgets.max_rounds == 3


def test_unknown_fields_and_bad_budgets_are_rejected() -> None:
    base = {"snapshot": "s", "seed": 1}
    with pytest.raises(ValidationError):
        RunSpec.model_validate(base | {"surprise": True})
    with pytest.raises(ValidationError):
        RunSpec.model_validate(base | {"budgets": {"max_rounds": 0}})
    with pytest.raises(ValidationError):
        RunSpec.model_validate(base | {"brief": {"allowed_families": ["astrology"]}})


def test_derived_seeds_are_stable_and_independent() -> None:
    assert derive_seed(7, "anonymizer") == derive_seed(7, "anonymizer")
    assert derive_seed(7, "anonymizer") != derive_seed(7, "holdout")
    assert derive_seed(7, "a") != derive_seed(8, "a")


def test_model_config_loads_and_env_switches_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_model_config(Path("configs/models.yaml"))
    assert config.profiles[config.primary].provider == "gemini"
    assert config.profiles[config.backup or ""].provider == "cloudflare"
    monkeypatch.setenv("RECON_PRIMARY_PROFILE", "cf-llama")
    monkeypatch.setenv("RECON_BACKUP_PROFILE", "none")
    switched = load_model_config(Path("configs/models.yaml"))
    assert (switched.primary, switched.backup) == ("cf-llama", None)
    with pytest.raises(ValidationError, match="unknown model profile"):
        ModelConfig.model_validate({"profiles": {}, "primary": "missing"})
