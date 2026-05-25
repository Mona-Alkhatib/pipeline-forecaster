from typer.testing import CliRunner

from forecaster.cli import app

runner = CliRunner()


def test_cli_help_lists_all_subcommands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("generate", "train", "promote", "eval", "serve", "ui", "retrain", "schedule"):
        assert cmd in result.stdout.lower()
