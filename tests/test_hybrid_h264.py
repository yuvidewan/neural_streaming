"""The H.264 header reader used by the sender's level rule (docs/PLAN_hybrid.md, amendment 1a)."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from nvc.hybrid import h264

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def encode(args: list[str], frames: int = 30, size: str = "176x96") -> bytes:
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=30",
           "-frames:v", str(frames), "-pix_fmt", "yuv420p", *args, "-f", "h264", "-"]
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def ffprobe_types(stream: bytes) -> list[str]:
    out = subprocess.run(["ffprobe", "-v", "error", "-f", "h264", "-i", "-", "-show_entries",
                          "frame=pict_type", "-of", "csv=p=0"], input=stream, check=True,
                         capture_output=True).stdout.decode()
    return [line.strip().strip(",") for line in out.splitlines() if line.strip()]


def test_constant_qp_low_delay():
    stream = encode(["-c:v", "libx264", "-qp", "30", "-bf", "0",
                     "-x264-params", "ipratio=1:pbratio=1"])
    pics = h264.parse_stream(stream)
    assert len(pics) == 30
    assert pics[0].slice_type == "I"
    assert all(p.qp == 30 for p in pics)


def test_b_frames_come_out_in_display_order():
    stream = encode(["-c:v", "libx264", "-qp", "30", "-bf", "2", "-g", "12",
                     "-x264-params", "b-pyramid=none:scenecut=0"])
    pics = h264.parse_stream(stream)
    assert len(pics) == 30
    assert [p.slice_type for p in pics] == ffprobe_types(stream)
    qp = {t: {p.qp for p in pics if p.slice_type == t} for t in "IPB"}
    assert qp["P"] == {30}
    assert max(qp["I"]) < 30 < min(qp["B"])


def test_slices_are_averaged():
    stream = encode(["-c:v", "libx264", "-qp", "28", "-bf", "0", "-x264-params", "slices=4"])
    pics = h264.parse_stream(stream)
    assert len(pics) == 30
    assert all(p.slices == 4 for p in pics)
    assert all(p.qp == pics[1].qp for p in pics[1:])


def test_emulation_prevention_removed():
    assert h264.rbsp(bytes([0, 0, 3, 1, 0, 0, 3, 0])) == bytes([0, 0, 1, 0, 0, 0])


@pytest.mark.parametrize("encoder", ["h264_nvenc", "h264_qsv"])
def test_hardware_encoders(encoder):
    try:
        stream = encode(["-c:v", encoder, "-bf", "0", "-g", "30"], size="1280x720")
    except subprocess.CalledProcessError:
        pytest.skip(f"{encoder} not available")
    pics = h264.parse_stream(stream)
    assert len(pics) == 30
    assert [p.slice_type for p in pics] == ffprobe_types(stream)
    assert all(0 <= p.qp <= 51 for p in pics)
