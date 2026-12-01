import hashlib
import json
import logging
import subprocess
import sys

import pytest
import yaml
from conftest import PUBLIC_TASKS, signal_blocks, write_submission

from primomics import cli, data
from primomics.evaluate import GENE_SPACE, score_all


@pytest.fixture(autouse=True)
def _info_logs(caplog):
    caplog.set_level(logging.INFO)


def test_download_lists_each_dataset_with_its_public_tasks(
    fake_hub, public_tasks, tmp_path, caplog
):
    code = cli.main(["download", "--modality", "bulk-rna", "--data-dir", str(tmp_path)])

    assert code == 0
    assert (tmp_path / "d901" / "expression.h5ad").exists()
    assert "up to date in" in caplog.text
    lines = caplog.text.splitlines()
    assert any("d901" in line and "t901" in line for line in lines)
    assert any("d902" in line and line.rstrip().endswith("-") for line in lines)


@pytest.mark.parametrize(
    ("options", "asked"),
    [([], data.DATA_REVISION), (["--revision", "main"], "main")],
)
def test_download_reads_the_board_commit_unless_told_otherwise(
    fake_hub, public_tasks, tmp_path, options, asked
):
    code = cli.main(
        ["download", "--modality", "bulk-rna", "--data-dir", str(tmp_path), *options]
    )

    assert code == 0
    assert fake_hub.requested[0] == asked


def test_download_parses_comma_separated_datasets(fake_hub, public_tasks, tmp_path):
    code = cli.main(
        [
            "download",
            "--modality",
            "bulk-rna",
            "--datasets",
            "d902, d901",
            "--data-dir",
            str(tmp_path),
        ]
    )

    assert code == 0
    assert (tmp_path / "d901").exists() and (tmp_path / "d902").exists()


def test_an_input_error_exits_with_1(fake_hub, public_tasks, tmp_path, caplog):
    code = cli.main(
        [
            "download",
            "--modality",
            "bulk-rna",
            "--datasets",
            "d999",
            "--data-dir",
            str(tmp_path),
        ]
    )

    assert code == 1
    assert "unknown dataset id" in caplog.text


def test_a_failure_on_our_side_exits_with_2(
    fake_hub, public_tasks, tmp_path, monkeypatch, caplog
):
    def offline(repo_id):
        raise ConnectionError("no network")

    monkeypatch.setattr(fake_hub, "dataset_info", offline)

    code = cli.main(["download", "--modality", "bulk-rna", "--data-dir", str(tmp_path)])

    assert code == 2
    assert "on our side" in caplog.text


def test_an_unexpected_error_exits_with_2(fake_hub, public_tasks, tmp_path, caplog):
    manifest = {"datasets": [{"id": "d901", "modality": "bulk RNA"}]}
    fake_hub.files["datasets.yaml"] = yaml.safe_dump(manifest).encode()

    code = cli.main(["download", "--modality", "bulk-rna", "--data-dir", str(tmp_path)])

    assert code == 2
    assert "KeyError: 'path'" in caplog.text


def test_errors_go_to_stderr(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    script = "import sys; from primomics.cli import main; sys.exit(main(sys.argv[1:]))"
    args = ["download", "--modality", "bulk-rna", "--data-dir", str(tmp_path)]

    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "on our side" in result.stderr
    assert result.stdout == ""


def test_a_missing_modality_is_an_argparse_error(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["download"])

    assert exit_info.value.code == 1
    assert "--modality" in capsys.readouterr().err


def _evaluate(submission, data_dir, *extra):
    return cli.main(
        [
            "evaluate",
            str(submission),
            "--modality",
            "bulk-rna",
            "--data-dir",
            str(data_dir),
            *extra,
        ]
    )


def test_evaluate_scores_public_tasks_and_validates_the_rest(
    public_tasks, local_data, tmp_path, caplog
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())
    output = tmp_path / "results.json"

    code = _evaluate(submission, local_data, "-o", str(output))

    assert code == 0
    report = json.loads(output.read_text())
    assert report["checks"] == {"d901": "ok", "d902": "ok"}
    assert [score["task_id"] for score in report["per_task"]] == ["t901"]
    assert report["per_task"][0]["score"] > 0.9
    assert len(report["per_task"][0]["repeat_scores"]) == 2
    assert report["n_scored"] == report["n_total"] == 1
    assert report["unlabelled"] == ["t905"]
    assert (
        report["submission"]["sha256"]
        == hashlib.sha256(submission.read_bytes()).hexdigest()
    )
    assert sorted(report["data"]["files"]) == [
        "d901/expression.h5ad",
        "d902/expression.h5ad",
        "datasets.yaml",
        "public_tasks/t901/labels.csv",
    ]
    assert "Scored 1 of 1 labelled public task(s)." in caplog.text
    assert "missing from the file" not in caplog.text
    assert "no local labels, not scored: ['t905']" in caplog.text
    assert "Validated, scored on submit: d902" in caplog.text


@pytest.mark.parametrize("cpus", ["2", "1"], ids=["workers", "one process"])
def test_evaluate_hides_the_scikit_learn_notices(
    public_tasks, local_data, tmp_path, monkeypatch, cpus
):
    monkeypatch.delenv("PYTHONWARNINGS", raising=False)
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", cpus)
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())
    script = (
        "import sys; from primomics import cli; cli.PUBLIC_TASKS = sys.argv[1]; "
        "sys.exit(cli.main(sys.argv[2:]))"
    )
    args = [
        "evaluate",
        str(submission),
        "--modality",
        "bulk-rna",
        "--data-dir",
        str(local_data),
    ]

    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "public_tasks.yaml"), *args],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Scored 1 of 1 labelled public task(s)." in result.stderr
    assert "FutureWarning" not in result.stderr


def test_evaluate_matches_score_all_on_the_same_files(
    public_tasks, local_data, tmp_path
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())
    output = tmp_path / "results.json"
    fetch_labels, _ = data.local_fetchers(local_data)
    expected = score_all(
        submission,
        datasets=data.local_manifest(local_data),
        tasks=[PUBLIC_TASKS[0]],
        fetch_labels=fetch_labels,
        modality="bulk-rna",
    )

    _evaluate(submission, local_data, "-o", str(output))

    report = json.loads(output.read_text())
    assert report["per_task"][0]["score"] == expected["per_task"][0].score


def test_evaluate_scores_gene_space_files_as_they_are(
    public_tasks, local_data, tmp_path
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())
    output = tmp_path / "results.json"
    fetch_labels, _ = data.local_fetchers(local_data)
    expected = score_all(
        submission,
        datasets=data.local_manifest(local_data),
        tasks=[PUBLIC_TASKS[0]],
        fetch_labels=fetch_labels,
        modality="bulk-rna",
        representation=GENE_SPACE,
    )

    _evaluate(submission, local_data, "--representation", GENE_SPACE, "-o", str(output))

    report = json.loads(output.read_text())
    assert report["representation"] == GENE_SPACE
    assert report["per_task"][0]["score"] == expected["per_task"][0].score


def test_evaluate_stops_before_scoring_when_a_dataset_fails(
    public_tasks, local_data, tmp_path, caplog
):
    blocks = signal_blocks()
    ids, matrix = blocks["d902"]
    blocks["d902"] = (ids[:5], matrix[:5])
    submission = write_submission(tmp_path / "sub.parquet", blocks)
    output = tmp_path / "results.json"

    code = _evaluate(submission, local_data, "-o", str(output))

    assert code == 1
    assert not output.exists()
    assert "5/10 samples missing" in caplog.text
    assert "fix these datasets" in caplog.text


def test_evaluate_without_data_asks_for_a_download(public_tasks, tmp_path, caplog):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    code = _evaluate(submission, tmp_path / "nothing")

    assert code == 1
    assert "run primo download first" in caplog.text


def test_evaluate_of_a_missing_file_is_the_users_error(
    public_tasks, local_data, tmp_path, caplog
):
    code = _evaluate(tmp_path / "typo.parquet", local_data)

    assert code == 1
    assert "cannot read" in caplog.text


@pytest.mark.parametrize(
    ("output", "reason"),
    [
        ("missing/results.json", "its folder does not exist"),
        ("results", "it is a folder"),
        ("read-only/results.json", "its folder is read-only"),
    ],
)
def test_evaluate_checks_the_output_path_before_scoring(
    public_tasks, local_data, tmp_path, caplog, output, reason
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())
    (tmp_path / "results").mkdir()
    (tmp_path / "read-only").mkdir()
    (tmp_path / "read-only").chmod(0o500)

    code = _evaluate(submission, local_data, "-o", str(tmp_path / output))

    (tmp_path / "read-only").chmod(0o700)
    assert code == 1
    assert reason in caplog.text
    assert "Scored" not in caplog.text


def test_evaluate_reports_an_output_it_cannot_write(
    public_tasks, local_data, tmp_path, caplog
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())
    output = tmp_path / "results.json"
    output.touch()
    output.chmod(0o400)

    code = _evaluate(submission, local_data, "-o", str(output))

    assert code == 1
    assert "cannot write" in caplog.text
    assert "Permission denied" in caplog.text


def test_evaluate_lists_the_datasets_missing_from_the_file(
    public_tasks, local_data, tmp_path, caplog
):
    blocks = signal_blocks()
    del blocks["d901"]
    submission = write_submission(tmp_path / "sub.parquet", blocks)

    code = _evaluate(submission, local_data)

    assert code == 0
    assert "their tasks count as missing on submit: d901" in caplog.text


def test_the_report_lists_only_the_files_of_the_datasets_in_the_file(
    public_tasks, local_data, tmp_path
):
    blocks = signal_blocks()
    del blocks["d901"]
    submission = write_submission(tmp_path / "sub.parquet", blocks)
    output = tmp_path / "results.json"

    _evaluate(submission, local_data, "-o", str(output))

    files = json.loads(output.read_text())["data"]["files"]
    assert sorted(files) == ["d902/expression.h5ad", "datasets.yaml"]


def test_the_spread_over_repeats_is_the_sample_sd():
    assert cli._sd((0.8, 0.9)) == "0.071"
    assert cli._sd((0.8,)) == "-"


@pytest.fixture
def logged_in(monkeypatch):
    monkeypatch.setattr(cli, "get_token", lambda: "hf_test")


METHOD = "An autoencoder trained on public bulk atlases, no PRIMO data."


def _submit(submission, data_dir, *extra):
    return cli.main(
        [
            "submit",
            str(submission),
            "--modality",
            "bulk-rna",
            "--model-name",
            "model-901",
            "--method-type",
            "representation",
            "--email",
            "me@example.org",
            "--institution",
            "Example University",
            "--notes",
            METHOD,
            "--data-dir",
            str(data_dir),
            *extra,
        ]
    )


def test_submit_sends_a_checked_file(
    fake_hub, fake_space, logged_in, public_tasks, local_data, tmp_path, caplog
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    code = _submit(submission, local_data, "--authors")

    assert code == 0
    [call] = fake_space.calls
    assert call["fields"]["submission_path"]["path"] == str(submission)
    assert call["fields"]["is_author_submission"] is True
    assert call["fields"]["institution"] == "Example University"
    assert call["fields"]["notes"] == METHOD
    assert call["fields"]["method_type"] == "representation"
    assert "scored and published" in caplog.text
    assert "Submission id: s-901" in caplog.text


def test_submit_dry_run_sends_nothing(
    fake_hub, fake_space, logged_in, public_tasks, local_data, tmp_path, caplog
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    code = _submit(submission, local_data, "--dry-run")

    assert code == 0
    assert fake_space.calls == []
    assert "ready to submit" in caplog.text


def test_submit_prints_the_reply_of_the_space_without_markdown(
    fake_hub, fake_space, logged_in, public_tasks, local_data, tmp_path, caplog
):
    fake_space.reply = {
        "status": "published",
        "message": "**model-901**: covered 2/2 datasets. So is `model-901 + HVG`.",
        "submission_id": "s-901",
    }
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    assert _submit(submission, local_data) == 0
    assert "model-901: covered 2/2 datasets. So is model-901 + HVG." in caplog.text


def test_submit_lists_the_datasets_missing_from_the_file(
    fake_hub, fake_space, logged_in, public_tasks, local_data, tmp_path, caplog
):
    blocks = signal_blocks()
    del blocks["d901"]
    submission = write_submission(tmp_path / "sub.parquet", blocks)

    code = _submit(submission, local_data, "--dry-run")

    assert code == 0
    assert "their tasks count as missing on submit: d901" in caplog.text


def test_submit_without_a_token_asks_for_a_login(
    fake_hub, fake_space, public_tasks, local_data, tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(cli, "get_token", lambda: None)
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    code = _submit(submission, local_data)

    assert code == 1
    assert fake_space.calls == []
    assert "hf auth login" in caplog.text


def test_submit_refuses_data_that_changed_on_the_hub(
    fake_hub, fake_space, logged_in, public_tasks, local_data, tmp_path, caplog
):
    fake_hub.hashes["d902/expression.h5ad"] = "a newer matrix"
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    code = _submit(submission, local_data)

    assert code == 1
    assert fake_space.calls == []
    assert "['d902'] changed on the Hub" in caplog.text


def test_submit_stops_on_a_failed_check(
    fake_hub, fake_space, logged_in, public_tasks, local_data, tmp_path
):
    blocks = signal_blocks()
    ids, matrix = blocks["d902"]
    blocks["d902"] = (ids[:5], matrix[:5])
    submission = write_submission(tmp_path / "sub.parquet", blocks)

    code = _submit(submission, local_data)

    assert code == 1
    assert fake_space.calls == []


INSTITUTION = ["--institution", "Example University"]
NOTES = ["--notes", METHOD]
METHOD_TYPE = ["--method-type", "baseline"]


def _parse_submit(*given):
    return cli.main(
        [
            "submit",
            "sub.parquet",
            "--modality",
            "bulk-rna",
            "--model-name",
            "model-901",
            "--email",
            "me@example.org",
            *given,
        ]
    )


@pytest.mark.parametrize(
    ("given", "missing"),
    [
        ([*METHOD_TYPE, *NOTES], "--institution"),
        ([*METHOD_TYPE, *INSTITUTION], "--notes"),
        ([*INSTITUTION, *NOTES], "--method-type"),
    ],
)
def test_submit_requires_an_institution_a_method_and_its_type(capsys, given, missing):
    with pytest.raises(SystemExit) as exit_info:
        _parse_submit(*given)

    assert exit_info.value.code == 1
    assert f"required: {missing}" in capsys.readouterr().err


def test_submit_takes_only_the_known_method_types(capsys):
    with pytest.raises(SystemExit) as exit_info:
        _parse_submit(*INSTITUTION, *NOTES, "--method-type", "foundation-model")

    assert exit_info.value.code == 1
    assert "invalid choice: 'foundation-model'" in capsys.readouterr().err


@pytest.mark.parametrize("method_type", cli.METHOD_TYPES)
def test_submit_sends_the_method_type(
    fake_hub,
    fake_space,
    logged_in,
    public_tasks,
    local_data,
    tmp_path,
    method_type,
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    code = _submit(submission, local_data, "--method-type", method_type)

    assert code == 0
    [call] = fake_space.calls
    assert call["fields"]["method_type"] == method_type


@pytest.mark.parametrize(
    ("option", "value", "error"),
    [
        ("--institution", " ", "--institution needs"),
        ("--institution", "n/a", "--institution needs"),
        ("--notes", "x" * (cli.MIN_METHOD_LENGTH - 1), "--notes is too short"),
    ],
)
def test_submit_refuses_an_empty_institution_or_a_short_method(
    fake_hub,
    fake_space,
    logged_in,
    public_tasks,
    local_data,
    tmp_path,
    caplog,
    option,
    value,
    error,
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    code = _submit(submission, local_data, option, value)

    assert code == 1
    assert fake_space.calls == []
    assert error in caplog.text


@pytest.mark.parametrize(
    ("option", "value", "field"),
    [
        ("--institution", "MIT", "institution"),
        ("--notes", "x" * cli.MIN_METHOD_LENGTH, "notes"),
    ],
)
def test_submit_takes_the_minimum_lengths(
    fake_hub,
    fake_space,
    logged_in,
    public_tasks,
    local_data,
    tmp_path,
    option,
    value,
    field,
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    code = _submit(submission, local_data, option, value)

    assert code == 0
    [call] = fake_space.calls
    assert call["fields"][field] == value


def test_submit_refuses_a_file_over_the_limit_of_the_space(
    fake_hub, logged_in, public_tasks, local_data, tmp_path, monkeypatch, caplog
):
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())
    monkeypatch.setattr(cli, "MAX_FILE_BYTES", submission.stat().st_size - 1)

    code = _submit(submission, local_data, "--dry-run")

    assert code == 1
    assert "the Space takes" in caplog.text


@pytest.mark.parametrize(("status", "code"), [("refused", 1), ("error", 2)])
def test_submit_maps_the_reply_of_the_space_to_an_exit_code(
    fake_hub,
    fake_space,
    logged_in,
    public_tasks,
    local_data,
    tmp_path,
    caplog,
    status,
    code,
):
    fake_space.reply = {
        "status": status,
        "message": "this model name belongs to another account",
        "submission_id": None,
    }
    submission = write_submission(tmp_path / "sub.parquet", signal_blocks())

    assert _submit(submission, local_data) == code
    assert "belongs to another account" in caplog.text
