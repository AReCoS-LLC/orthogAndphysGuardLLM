#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Cross-Client Free Plugin Installer for Orthog-PhysGuard.

Supports:
  - Claude Code      (`claude mcp add ...` or prints exact command)
  - Claude Desktop   (updates `claude_desktop_config.json` with backup)
  - Google Antigravity (copies full plugin bundle into `~/.gemini/config/plugins/orthog-physguard/`)
  - Gemini CLI       (updates `~/.gemini/settings.json` with backup)
  - OpenAI Codex CLI (appends `[mcp_servers.orthog_physguard]` to `~/.codex/config.toml` with backup)

Usage:
    python install.py --client antigravity
    python install.py --client claude-desktop
    python install.py --client gemini-cli
    python install.py --client codex
    python install.py --client all --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any, Dict

PLUGIN_DIR = Path(__file__).resolve().parent


def _python_mcp_entry() -> Dict[str, Any]:
    """Use the active Python interpreter so the plugin works even inside virtualenvs."""
    return {
        "command": sys.executable,
        "args": ["-m", "orthog_physguard", "mcp"],
    }


def _claude_desktop_config_path() -> Path:
    sys_name = platform.system()
    if sys_name == "Windows":
        appdata = os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))
        return Path(appdata) / "Claude" / "claude_desktop_config.json"
    if sys_name == "Darwin":
        return Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"


def _merge_json_mcp_server(path: Path, entry: Dict[str, Any], dry_run: bool) -> str:
    data: Dict[str, Any] = {}
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    servers = data.setdefault("mcpServers", {})
    servers["orthog-physguard"] = entry
    rendered = json.dumps(data, indent=2) + "\n"
    if dry_run:
        return f"[DRY-RUN] Would update {path} with mcpServers['orthog-physguard'] = {entry}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    path.write_text(rendered, encoding="utf-8")
    return f"Updated {path} (backup saved if file existed)."


def _install_antigravity(entry: Dict[str, Any], dry_run: bool) -> str:
    dest = Path.home() / ".gemini" / "config" / "plugins" / "orthog-physguard"
    if dry_run:
        return f"[DRY-RUN] Would copy Antigravity plugin bundle from {PLUGIN_DIR} to {dest}"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        PLUGIN_DIR,
        dest,
        ignore=shutil.ignore_patterns("clients", "install.py", "__pycache__", "*.pyc"),
    )
    (dest / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"orthog-physguard": entry}}, indent=2) + "\n",
        encoding="utf-8",
    )
    return f"Installed Antigravity plugin bundle to {dest}. Open Plugins/Customizations in Antigravity to verify it is enabled."


def _install_codex(entry: Dict[str, Any], dry_run: bool) -> str:
    cfg = Path.home() / ".codex" / "config.toml"
    cmd_escaped = str(entry["command"]).replace("\\", "\\\\")
    args_toml = ", ".join(f'"{a}"' for a in entry["args"])
    block = (
        "\n[mcp_servers.orthog_physguard]\n"
        f'command = "{cmd_escaped}"\n'
        f"args = [{args_toml}]\n"
    )
    if dry_run:
        return f"[DRY-RUN] Would add [mcp_servers.orthog_physguard] to {cfg}"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    existing = ""
    if cfg.is_file():
        existing = cfg.read_text(encoding="utf-8")
        if "[mcp_servers.orthog_physguard]" in existing:
            return f"{cfg} already contains [mcp_servers.orthog_physguard] (no changes made)."
        shutil.copy2(cfg, cfg.with_suffix(".toml.bak"))
    cfg.write_text(existing.rstrip() + "\n" + block, encoding="utf-8")
    return f"Added [mcp_servers.orthog_physguard] to {cfg} (backup saved if file existed)."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install the free Orthog-PhysGuard MCP plugin into Claude, Gemini (Antigravity/CLI), and Codex."
    )
    parser.add_argument(
        "--client",
        required=True,
        choices=("claude-code", "claude-desktop", "antigravity", "gemini-cli", "codex", "all"),
        help="Target AI client to configure.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned changes without modifying files.")
    args = parser.parse_args(argv)

    entry = _python_mcp_entry()
    targets = (
        ["claude-code", "claude-desktop", "antigravity", "gemini-cli", "codex"]
        if args.client == "all"
        else [args.client]
    )

    for target in targets:
        if target == "claude-code":
            print(
                "Claude Code CLI command:\n"
                f'  claude mcp add orthog-physguard -- "{entry["command"]}" -m orthog_physguard mcp'
            )
        elif target == "claude-desktop":
            print(_merge_json_mcp_server(_claude_desktop_config_path(), entry, args.dry_run))
        elif target == "antigravity":
            print(_install_antigravity(entry, args.dry_run))
        elif target == "gemini-cli":
            print(_merge_json_mcp_server(Path.home() / ".gemini" / "settings.json", entry, args.dry_run))
        elif target == "codex":
            print(_install_codex(entry, args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
