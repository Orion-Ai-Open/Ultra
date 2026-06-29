"""
Video utility functions extracted from the Wan2.1 I2V notebook for testability.
These functions handle video saving, memory management, and image processing.
"""

import os
import gc
import numpy as np

try:
    import torch
except ImportError:
    torch = None

try:
    import imageio
except ImportError:
    imageio = None


def clear_memory():
    """Clear GPU and CPU memory to free resources."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def validate_video_params(width, height, num_frames, fps):
    """
    Validate video generation parameters.

    Args:
        width: Video width in pixels.
        height: Video height in pixels.
        num_frames: Number of frames to generate.
        fps: Frames per second.

    Returns:
        dict with 'valid' boolean and 'errors' list.
    """
    errors = []

    if not isinstance(width, int) or width <= 0:
        errors.append("Width must be a positive integer")
    if not isinstance(height, int) or height <= 0:
        errors.append("Height must be a positive integer")
    if not isinstance(num_frames, int) or num_frames <= 0:
        errors.append("Number of frames must be a positive integer")
    if not isinstance(fps, (int, float)) or fps <= 0:
        errors.append("FPS must be a positive number")

    # Check reasonable bounds
    if isinstance(width, int) and width > 4096:
        errors.append("Width exceeds maximum of 4096")
    if isinstance(height, int) and height > 4096:
        errors.append("Height exceeds maximum of 4096")
    if isinstance(num_frames, int) and num_frames > 1000:
        errors.append("Number of frames exceeds maximum of 1000")

    return {"valid": len(errors) == 0, "errors": errors}


def calculate_video_duration(num_frames, fps):
    """
    Calculate the duration of a video in seconds.

    Args:
        num_frames: Number of frames.
        fps: Frames per second.

    Returns:
        Duration in seconds as a float, or None if invalid params.
    """
    if not isinstance(num_frames, (int, float)) or num_frames <= 0:
        return None
    if not isinstance(fps, (int, float)) or fps <= 0:
        return None
    return num_frames / fps


def get_output_path(filename_prefix, extension="mp4", output_dir="/content/ComfyUI/output"):
    """
    Generate the full output path for a video file.

    Args:
        filename_prefix: Base filename without extension.
        extension: File extension (default: mp4).
        output_dir: Output directory path.

    Returns:
        Full path string.
    """
    if not filename_prefix:
        filename_prefix = "output"
    if not extension:
        extension = "mp4"
    # Remove leading dot if present
    extension = extension.lstrip('.')
    return os.path.join(output_dir, f"{filename_prefix}.{extension}")


def normalize_frame(frame_data, target_dtype=np.uint8):
    """
    Normalize a frame's pixel values from [0, 1] float to [0, 255] uint8.

    Args:
        frame_data: numpy array with values in [0, 1].
        target_dtype: Target data type (default np.uint8).

    Returns:
        Normalized numpy array, or None if input is invalid.
    """
    if frame_data is None:
        return None
    if not isinstance(frame_data, np.ndarray):
        return None
    if frame_data.size == 0:
        return None

    # Clip to valid range and scale
    clipped = np.clip(frame_data, 0.0, 1.0)
    return (clipped * 255).astype(target_dtype)


def build_model_path(model_name, model_dir="/content/ComfyUI/models/unet"):
    """
    Build the full path to a model file.

    Args:
        model_name: Name of the model file.
        model_dir: Directory containing models.

    Returns:
        Full path to the model file, or None if model_name is empty.
    """
    if not model_name:
        return None
    return os.path.join(model_dir, model_name)


def get_model_filename(use_q6=False):
    """
    Get the model filename based on quantization preference.

    Args:
        use_q6: Whether to use Q6 quantization (True) or Q4 (False).

    Returns:
        Model filename string.
    """
    if use_q6:
        return "wan2.1-i2v-14b-480p-Q6_K.gguf"
    return "wan2.1-i2v-14b-480p-Q4_0.gguf"


def calculate_aspect_ratio(width, height):
    """
    Calculate the aspect ratio of dimensions.

    Args:
        width: Width in pixels.
        height: Height in pixels.

    Returns:
        Tuple of (ratio_width, ratio_height) in simplest form, or None if invalid.
    """
    if not isinstance(width, int) or not isinstance(height, int):
        return None
    if width <= 0 or height <= 0:
        return None

    from math import gcd
    divisor = gcd(width, height)
    return (width // divisor, height // divisor)


def estimate_generation_time(width, height, num_frames, steps, base_time_per_step=0.5):
    """
    Estimate video generation time based on parameters.
    This is a rough estimate based on observed benchmarks.

    Args:
        width: Video width.
        height: Video height.
        num_frames: Number of frames.
        steps: Number of diffusion steps.
        base_time_per_step: Base time per step in seconds (varies by GPU).

    Returns:
        Estimated time in seconds, or None if invalid params.
    """
    if any(not isinstance(v, (int, float)) or v <= 0
           for v in [width, height, num_frames, steps, base_time_per_step]):
        return None

    # Rough estimation: time scales with resolution, frames, and steps
    pixel_factor = (width * height) / (512 * 512)  # Relative to 512x512
    return num_frames * steps * base_time_per_step * pixel_factor


def validate_image_dimensions(width, height, min_size=64, max_size=2048):
    """
    Validate image dimensions for input images.

    Args:
        width: Image width.
        height: Image height.
        min_size: Minimum allowed dimension.
        max_size: Maximum allowed dimension.

    Returns:
        dict with 'valid' boolean and 'message' string.
    """
    if not isinstance(width, int) or not isinstance(height, int):
        return {"valid": False, "message": "Dimensions must be integers"}
    if width < min_size or height < min_size:
        return {"valid": False, "message": f"Dimensions must be at least {min_size}px"}
    if width > max_size or height > max_size:
        return {"valid": False, "message": f"Dimensions must be at most {max_size}px"}
    return {"valid": True, "message": "OK"}
