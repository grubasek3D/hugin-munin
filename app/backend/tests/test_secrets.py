"""Package 0.3 follow-up: where model keys come from (decision 2026-10-20)."""

import pytest

from hugin.core.config import ENV_FILE, Settings
from hugin.core.secrets import EnvSecrets, SecretFileExposedError, SecretSource

pytestmark = pytest.mark.unit

NAME = "HUGIN_TEST_MODEL_KEY"


@pytest.fixture(autouse=True)
def _no_ambient_key(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)


def env_file(tmp_path, text, mode=0o600):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


def test_default_file_is_the_backend_env_file():
    assert EnvSecrets().env_file == ENV_FILE
    assert ENV_FILE.name == ".env"
    assert ENV_FILE.parent.name == "backend"


def test_env_secrets_is_a_secret_source():
    source: SecretSource = EnvSecrets(None)
    assert source.get(NAME) is None


def test_environment_value(monkeypatch):
    monkeypatch.setenv(NAME, "from-env")
    assert EnvSecrets(None).get(NAME).get_secret_value() == "from-env"


def test_file_value(tmp_path):
    path = env_file(tmp_path, f"{NAME}=from-file\n")
    assert EnvSecrets(path).get(NAME).get_secret_value() == "from-file"


def test_environment_wins_over_the_file(monkeypatch, tmp_path):
    monkeypatch.setenv(NAME, "from-env")
    path = env_file(tmp_path, f"{NAME}=from-file\n")
    assert EnvSecrets(path).get(NAME).get_secret_value() == "from-env"


def test_empty_environment_value_falls_back_to_the_file(monkeypatch, tmp_path):
    monkeypatch.setenv(NAME, "")
    path = env_file(tmp_path, f"{NAME}=from-file\n")
    assert EnvSecrets(path).get(NAME).get_secret_value() == "from-file"


@pytest.mark.parametrize("text", [f"{NAME}=\n", f"# {NAME}=commented\n", "OTHER=x\n", ""])
def test_empty_or_absent_value_is_no_key(tmp_path, text):
    assert EnvSecrets(env_file(tmp_path, text)).get(NAME) is None


def test_missing_file_is_no_key(tmp_path):
    assert EnvSecrets(tmp_path / "absent.env").get(NAME) is None


def test_value_is_taken_verbatim(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    path = env_file(tmp_path, f"{NAME}='k$HOME${{HOME}}#1'\n")
    assert EnvSecrets(path).get(NAME).get_secret_value() == "k$HOME${HOME}#1"


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o620, 0o664])
def test_key_in_a_file_others_can_read_is_refused(tmp_path, mode):
    path = env_file(tmp_path, f"{NAME}=from-file\n", mode=mode)
    with pytest.raises(SecretFileExposedError, match="chmod 600") as caught:
        EnvSecrets(path).get(NAME)
    assert "from-file" not in str(caught.value)


def test_open_file_without_the_key_is_fine(tmp_path):
    # The committed placeholder copied with cp is 0664 and empty: no key, no complaint.
    path = env_file(tmp_path, f"{NAME}=\nHUGIN_ACTIVE_MODEL=x\n", mode=0o664)
    assert EnvSecrets(path).get(NAME) is None


def test_secret_value_does_not_show_in_repr(monkeypatch):
    monkeypatch.setenv(NAME, "do-not-print")
    value = EnvSecrets(None).get(NAME)
    assert "do-not-print" not in repr(value)
    assert "do-not-print" not in str(value)


def test_settings_ignore_a_key_in_the_env_file(tmp_path):
    """Settings refuse unknown HUGIN_ keys; a model key next to them is not one."""
    path = env_file(tmp_path, "LLAMA_API_KEY=x\nHUGIN_ACTIVE_MODEL=some-model\n")
    assert Settings(_env_file=path).active_model == "some-model"
