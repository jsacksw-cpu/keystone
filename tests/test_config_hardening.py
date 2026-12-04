"""Config loader hardening: unknown-key warnings, null resets, env casts, secret reprs."""

from __future__ import annotations

import logging
import socket
from pathlib import Path

import pytest

from keystone.brand import env_var
from keystone.config import Config, _as_bool, _merge_dict, detect_local_ip, load_config


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_unknown_yaml_keys_are_reported_with_dotted_paths(tmp_path: Path, caplog):
    path = _write(
        tmp_path,
        "max_qeueu_size: 12\n"
        "vision:\n  model: x\n  max_tokns: 5\n"
        "controller:\n  host: 192.0.2.10\n  bogus:\n    nested: 1\n",
    )
    with caplog.at_level(logging.WARNING, logger="keystone.config"):
        cfg = load_config(path, use_env=False)
    assert cfg.vision.model == "x"
    assert cfg.max_queue_size == 64
    [record] = [r for r in caplog.records if "unknown config key" in r.getMessage()]
    message = record.getMessage()
    for dotted in ("max_qeueu_size", "vision.max_tokns", "controller.bogus"):
        assert dotted in message
    assert "3 unknown" in message


def test_known_keys_do_not_warn(tmp_path: Path, caplog):
    path = _write(tmp_path, "vision:\n  model: y\ncontroller:\n  host: 192.0.2.10\n")
    with caplog.at_level(logging.WARNING, logger="keystone.config"):
        load_config(path, use_env=False)
    assert not [r for r in caplog.records if "unknown config key" in r.getMessage()]


def test_explicit_null_resets_leaf_to_default():
    cfg = Config()
    cfg.vision.model = "custom"
    cfg.controller.trusted_peers = ["192.0.2.0/24"]
    unknown = _merge_dict(cfg, {"vision": {"model": None}, "controller": {"trusted_peers": None}})
    assert unknown == []
    assert cfg.vision.model == Config().vision.model
    assert cfg.controller.trusted_peers == []


def test_null_section_is_reported_not_applied():
    cfg = Config()
    cfg.vision.model = "keep"
    assert _merge_dict(cfg, {"vision": None}) == ["vision"]
    assert cfg.vision.model == "keep"


@pytest.mark.parametrize("raw", ["1", "true", "YES", " on ", "y"])
def test_as_bool_true_spellings(raw):
    assert _as_bool(raw) is True


@pytest.mark.parametrize("raw", ["0", "false", "No", "off", "n", ""])
def test_as_bool_false_spellings(raw):
    assert _as_bool(raw) is False


@pytest.mark.parametrize("raw", ["falseish", "enabled", "2", "maybe"])
def test_as_bool_rejects_non_canonical(raw):
    with pytest.raises(ValueError, match="Invalid boolean"):
        _as_bool(raw)


def test_as_bool_passes_through_real_booleans():
    assert _as_bool(True) is True and _as_bool(False) is False


def test_env_cast_error_names_the_variable(monkeypatch):
    monkeypatch.delenv(env_var("CONFIG"), raising=False)
    monkeypatch.setenv(env_var("CONTROLLER_HOST"), "192.0.2.10")
    monkeypatch.setenv(env_var("WEB_PORT"), "abc")
    with pytest.raises(ValueError, match=r"KEYSTONE_WEB_PORT='abc'"):
        load_config(None)


def test_env_bool_typo_fails_loudly(monkeypatch):
    monkeypatch.delenv(env_var("CONFIG"), raising=False)
    monkeypatch.setenv(env_var("CONTROLLER_HOST"), "192.0.2.10")
    monkeypatch.setenv(env_var("DEVICE_ENABLED"), "falseish")
    with pytest.raises(ValueError, match="KEYSTONE_DEVICE_ENABLED"):
        load_config(None)


def test_new_tuning_env_vars(monkeypatch):
    monkeypatch.delenv(env_var("CONFIG"), raising=False)
    monkeypatch.setenv(env_var("CONTROLLER_HOST"), "192.0.2.10")
    monkeypatch.setenv(env_var("VISION_MAX_CONCURRENCY"), "3")
    monkeypatch.setenv(env_var("VISION_NUM_CTX"), "8192")
    monkeypatch.setenv(env_var("MAX_QUEUE_SIZE"), "128")
    monkeypatch.setenv(env_var("CAPTION_WINDOW_MS"), "20000")
    monkeypatch.setenv(env_var("MAX_VIDEO_DURATION_MS"), "90000")
    cfg = load_config(None)
    assert (cfg.vision.max_concurrency, cfg.vision.num_ctx) == (3, 8192)
    assert (cfg.max_queue_size, cfg.caption_window_ms, cfg.max_video_duration_ms) == (
        128,
        20000,
        90000,
    )


@pytest.mark.parametrize(
    "section,attr",
    [
        ("vision", "api_key"),
        ("stt", "api_key"),
        ("notifier", "mqtt_password"),
        ("device", "password"),
        ("aiport", "password"),
        ("controller", "api_key"),
    ],
)
def test_secrets_are_excluded_from_reprs(section, attr):
    cfg = Config()
    setattr(getattr(cfg, section), attr, "s3cret-value-9f8e")
    assert "s3cret-value-9f8e" not in repr(cfg)
    assert "s3cret-value-9f8e" not in repr(getattr(cfg, section))


def test_vision_provider_validated_at_load(tmp_path: Path):
    cfg = Config(state_dir=tmp_path)
    cfg.vision.provider = "olama"
    with pytest.raises(ValueError, match="vision.provider must be one of"):
        cfg.resolve_defaults()
    cfg.vision.provider = " OpenAI-Compatible "
    cfg.resolve_defaults()
    assert cfg.vision.provider == "openai-compatible"


def test_detect_local_ip_logs_loopback_fallback(monkeypatch, caplog):
    class _Sock:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def connect(self, addr):
            raise OSError("Network is unreachable")

    monkeypatch.setattr(socket, "socket", lambda *a, **k: _Sock())
    with caplog.at_level(logging.WARNING, logger="keystone.config"):
        assert detect_local_ip("192.0.2.1") == "127.0.0.1"
    [record] = caplog.records
    assert "127.0.0.1" in record.getMessage()
    assert env_var("DEVICE_ADVERTISE_IP") in record.getMessage()
