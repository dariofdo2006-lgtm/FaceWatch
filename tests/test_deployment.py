"""Smoke tests for Stage 12 deployment packaging and customer guides."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_and_compose_define_services_and_restart_policy() -> None:
    dockerfile = ROOT / "Dockerfile"
    compose_file = ROOT / "docker-compose.yml"
    assert dockerfile.is_file()
    assert compose_file.is_file()

    docker_text = dockerfile.read_text(encoding="utf-8")
    assert "requirements.txt" in docker_text
    assert "EXPOSE 8501" in docker_text

    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    services = compose["services"]
    assert "detector" in services
    assert "dashboard" in services
    assert services["detector"]["restart"] == "unless-stopped"
    assert services["dashboard"]["restart"] == "unless-stopped"
    assert "8501:8501" in services["dashboard"]["ports"]


def test_customer_documentation_guides_exist() -> None:
    required_docs = (
        ROOT / "README.md",
        ROOT / "docs" / "INSTALL.md",
        ROOT / "docs" / "CAMERA_SETUP.md",
        ROOT / "docs" / "BACKUP_RESTORE.md",
        ROOT / "docs" / "PRIVACY_CONSENT.md",
    )
    for doc in required_docs:
        assert doc.is_file(), f"Missing doc: {doc}"
        assert doc.stat().st_size > 200

    install_text = (ROOT / "docs" / "INSTALL.md").read_text(encoding="utf-8")
    assert "schtasks" in install_text
    assert "systemd" in install_text

    cam_text = (ROOT / "docs" / "CAMERA_SETUP.md").read_text(encoding="utf-8")
    assert "go2rtc" in cam_text
    assert "rtsp://" in cam_text
