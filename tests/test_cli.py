import pytest

from segment_gaussian.cli import doctor, main


def test_cli_help_lists_pipeline_stages(capsys):
    with pytest.raises(SystemExit) as result:
        main(["--help"])
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "prepare" in output and "sfm" in output and "train" in output


def test_cpu_doctor_does_not_claim_cuda_was_tested(capsys):
    doctor(cpu_only=True)
    assert "CUDA compilation and reconstruction remain UNTESTED" in capsys.readouterr().out


def test_prepare_cli_reports_missing_masks(toy_inputs, tmp_path, capsys):
    images, _, _, calibration = toy_inputs
    with pytest.raises(SystemExit) as result:
        main(["prepare", "--images", str(images), "--masks", str(tmp_path / "missing_masks"),
              "--calibration", str(calibration), "--output", str(tmp_path / "not_created")])
    assert result.value.code == 2
    assert "ERROR" in capsys.readouterr().err
    assert not (tmp_path / "not_created").exists()
