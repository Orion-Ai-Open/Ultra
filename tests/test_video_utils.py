"""
Unit tests for video_utils.py - Video generation utility functions.
"""

import os
import sys
import numpy as np
import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from video_utils import (
    validate_video_params,
    calculate_video_duration,
    get_output_path,
    normalize_frame,
    build_model_path,
    get_model_filename,
    calculate_aspect_ratio,
    estimate_generation_time,
    validate_image_dimensions,
    clear_memory,
)


class TestValidateVideoParams:
    def test_valid_params(self):
        result = validate_video_params(512, 512, 49, 16)
        assert result["valid"] is True
        assert result["errors"] == []

    def test_invalid_width_zero(self):
        result = validate_video_params(0, 512, 49, 16)
        assert result["valid"] is False
        assert any("Width" in e for e in result["errors"])

    def test_invalid_width_negative(self):
        result = validate_video_params(-100, 512, 49, 16)
        assert result["valid"] is False

    def test_invalid_height_zero(self):
        result = validate_video_params(512, 0, 49, 16)
        assert result["valid"] is False
        assert any("Height" in e for e in result["errors"])

    def test_invalid_num_frames_zero(self):
        result = validate_video_params(512, 512, 0, 16)
        assert result["valid"] is False
        assert any("frames" in e for e in result["errors"])

    def test_invalid_fps_zero(self):
        result = validate_video_params(512, 512, 49, 0)
        assert result["valid"] is False
        assert any("FPS" in e for e in result["errors"])

    def test_invalid_fps_negative(self):
        result = validate_video_params(512, 512, 49, -1)
        assert result["valid"] is False

    def test_width_exceeds_maximum(self):
        result = validate_video_params(5000, 512, 49, 16)
        assert result["valid"] is False
        assert any("maximum" in e for e in result["errors"])

    def test_height_exceeds_maximum(self):
        result = validate_video_params(512, 5000, 49, 16)
        assert result["valid"] is False

    def test_frames_exceeds_maximum(self):
        result = validate_video_params(512, 512, 1001, 16)
        assert result["valid"] is False

    def test_non_integer_width(self):
        result = validate_video_params(512.5, 512, 49, 16)
        assert result["valid"] is False

    def test_float_fps_valid(self):
        result = validate_video_params(512, 512, 49, 16.5)
        assert result["valid"] is True

    def test_multiple_errors(self):
        result = validate_video_params(-1, -1, -1, -1)
        assert result["valid"] is False
        assert len(result["errors"]) >= 4

    def test_boundary_width_4096(self):
        result = validate_video_params(4096, 512, 49, 16)
        assert result["valid"] is True

    def test_boundary_frames_1000(self):
        result = validate_video_params(512, 512, 1000, 16)
        assert result["valid"] is True


class TestCalculateVideoDuration:
    def test_basic_calculation(self):
        assert calculate_video_duration(49, 16) == pytest.approx(3.0625)

    def test_one_second(self):
        assert calculate_video_duration(30, 30) == pytest.approx(1.0)

    def test_float_fps(self):
        assert calculate_video_duration(48, 24.0) == pytest.approx(2.0)

    def test_invalid_frames_zero(self):
        assert calculate_video_duration(0, 16) is None

    def test_invalid_frames_negative(self):
        assert calculate_video_duration(-10, 16) is None

    def test_invalid_fps_zero(self):
        assert calculate_video_duration(49, 0) is None

    def test_invalid_fps_negative(self):
        assert calculate_video_duration(49, -1) is None

    def test_string_input(self):
        assert calculate_video_duration("49", 16) is None

    def test_none_input(self):
        assert calculate_video_duration(None, 16) is None


class TestGetOutputPath:
    def test_default_extension(self):
        result = get_output_path("my_video")
        assert result == "/content/ComfyUI/output/my_video.mp4"

    def test_custom_extension(self):
        result = get_output_path("my_video", "webm")
        assert result == "/content/ComfyUI/output/my_video.webm"

    def test_extension_with_dot(self):
        result = get_output_path("my_video", ".webp")
        assert result == "/content/ComfyUI/output/my_video.webp"

    def test_custom_output_dir(self):
        result = get_output_path("my_video", "mp4", "/tmp/output")
        assert result == "/tmp/output/my_video.mp4"

    def test_empty_prefix_defaults(self):
        result = get_output_path("")
        assert result == "/content/ComfyUI/output/output.mp4"

    def test_none_prefix_defaults(self):
        result = get_output_path(None)
        assert result == "/content/ComfyUI/output/output.mp4"

    def test_empty_extension_defaults(self):
        result = get_output_path("test", "")
        assert result == "/content/ComfyUI/output/test.mp4"


class TestNormalizeFrame:
    def test_basic_normalization(self):
        frame = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
        result = normalize_frame(frame)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, [[[0, 127, 255]]])

    def test_clips_values_above_one(self):
        frame = np.array([[[1.5]]], dtype=np.float32)
        result = normalize_frame(frame)
        assert result[0][0][0] == 255

    def test_clips_values_below_zero(self):
        frame = np.array([[[-0.5]]], dtype=np.float32)
        result = normalize_frame(frame)
        assert result[0][0][0] == 0

    def test_none_input(self):
        assert normalize_frame(None) is None

    def test_non_array_input(self):
        assert normalize_frame([1, 2, 3]) is None

    def test_empty_array(self):
        assert normalize_frame(np.array([])) is None

    def test_all_zeros(self):
        frame = np.zeros((2, 2, 3), dtype=np.float32)
        result = normalize_frame(frame)
        np.testing.assert_array_equal(result, np.zeros((2, 2, 3), dtype=np.uint8))

    def test_all_ones(self):
        frame = np.ones((2, 2, 3), dtype=np.float32)
        result = normalize_frame(frame)
        expected = np.full((2, 2, 3), 255, dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)


class TestBuildModelPath:
    def test_basic_path(self):
        result = build_model_path("model.gguf")
        assert result == "/content/ComfyUI/models/unet/model.gguf"

    def test_custom_directory(self):
        result = build_model_path("model.gguf", "/custom/path")
        assert result == "/custom/path/model.gguf"

    def test_empty_model_name(self):
        assert build_model_path("") is None

    def test_none_model_name(self):
        assert build_model_path(None) is None


class TestGetModelFilename:
    def test_default_q4(self):
        result = get_model_filename()
        assert result == "wan2.1-i2v-14b-480p-Q4_0.gguf"

    def test_q4_explicit(self):
        result = get_model_filename(use_q6=False)
        assert result == "wan2.1-i2v-14b-480p-Q4_0.gguf"

    def test_q6(self):
        result = get_model_filename(use_q6=True)
        assert result == "wan2.1-i2v-14b-480p-Q6_K.gguf"


class TestCalculateAspectRatio:
    def test_square(self):
        assert calculate_aspect_ratio(512, 512) == (1, 1)

    def test_16_9(self):
        assert calculate_aspect_ratio(1920, 1080) == (16, 9)

    def test_4_3(self):
        assert calculate_aspect_ratio(1024, 768) == (4, 3)

    def test_portrait(self):
        assert calculate_aspect_ratio(480, 832) == (15, 26)

    def test_invalid_zero_width(self):
        assert calculate_aspect_ratio(0, 512) is None

    def test_invalid_negative(self):
        assert calculate_aspect_ratio(-1, 512) is None

    def test_non_integer(self):
        assert calculate_aspect_ratio(512.5, 512) is None

    def test_none_input(self):
        assert calculate_aspect_ratio(None, 512) is None


class TestEstimateGenerationTime:
    def test_basic_estimate(self):
        # 512x512, 49 frames, 20 steps, 0.5s/step
        result = estimate_generation_time(512, 512, 49, 20, 0.5)
        assert result == pytest.approx(490.0)  # 49 * 20 * 0.5 * 1.0

    def test_higher_resolution_takes_longer(self):
        time_512 = estimate_generation_time(512, 512, 49, 20, 0.5)
        time_1024 = estimate_generation_time(1024, 1024, 49, 20, 0.5)
        assert time_1024 > time_512

    def test_more_frames_takes_longer(self):
        time_33 = estimate_generation_time(512, 512, 33, 20, 0.5)
        time_49 = estimate_generation_time(512, 512, 49, 20, 0.5)
        assert time_49 > time_33

    def test_invalid_zero_width(self):
        assert estimate_generation_time(0, 512, 49, 20, 0.5) is None

    def test_invalid_negative_steps(self):
        assert estimate_generation_time(512, 512, 49, -1, 0.5) is None

    def test_invalid_string_input(self):
        assert estimate_generation_time("512", 512, 49, 20, 0.5) is None


class TestValidateImageDimensions:
    def test_valid_dimensions(self):
        result = validate_image_dimensions(512, 512)
        assert result["valid"] is True
        assert result["message"] == "OK"

    def test_too_small(self):
        result = validate_image_dimensions(32, 32)
        assert result["valid"] is False
        assert "at least" in result["message"]

    def test_too_large(self):
        result = validate_image_dimensions(3000, 512)
        assert result["valid"] is False
        assert "at most" in result["message"]

    def test_custom_min_size(self):
        result = validate_image_dimensions(100, 100, min_size=128)
        assert result["valid"] is False

    def test_custom_max_size(self):
        result = validate_image_dimensions(1024, 1024, max_size=512)
        assert result["valid"] is False

    def test_non_integer_dimensions(self):
        result = validate_image_dimensions(512.5, 512)
        assert result["valid"] is False
        assert "integers" in result["message"]

    def test_boundary_min(self):
        result = validate_image_dimensions(64, 64)
        assert result["valid"] is True

    def test_boundary_max(self):
        result = validate_image_dimensions(2048, 2048)
        assert result["valid"] is True


class TestClearMemory:
    def test_runs_without_error(self):
        # Should not raise even without GPU
        clear_memory()
