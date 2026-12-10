"""The hybrid's extra base settings (docs/PLAN_hybrid.md, amendment 1b)."""

import pytest

from nvc.evaluation import fair


def test_hardware_arms_use_one_qp_and_low_delay():
    for name, encoder in (("nvenc_lowlatency", "h264_nvenc"), ("qsv_lowdelay", "h264_qsv")):
        arm = fair.ARMS[name]
        args = arm.arguments(30)
        assert args[:2] == ["-c:v", encoder]
        assert arm.muxer == "h264" and arm.suffix == ".264"
        assert args[args.index("-i_qfactor") + 1] == "1" and args[args.index("-i_qoffset") + 1] == "0"
        assert args[-4:] == ["-bf", "0", "-g", "30"]
        assert not arm.headline
    assert "constqp" in fair.ARMS["nvenc_lowlatency"].arguments(30)
    assert fair.ARMS["qsv_lowdelay"].arguments(27)[fair.ARMS["qsv_lowdelay"].arguments(27).index("-q:v") + 1] == "27"


def test_cbr_arm_takes_kbit_per_second():
    args = fair.ARMS["nvenc_cbr"].arguments(2500)
    assert args[args.index("-b:v") + 1] == "2500k" and args[args.index("-maxrate") + 1] == "2500k"


def test_hardware_arms_refuse_lossless():
    with pytest.raises(ValueError):
        fair.ARMS["nvenc_lowlatency"].arguments(None, lossless=True)


def test_veryfast_arm_is_x264_low_delay():
    args = fair.ARMS["x264_veryfast_lowdelay"].arguments(30)
    assert args == ["-c:v", "libx264", "-preset", "veryfast", "-tune", "psnr", "-crf", "30",
                    "-bf", "0", "-g", "30"]
