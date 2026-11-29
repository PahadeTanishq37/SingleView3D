"""Intel RealSense D455f camera acquisition and calibration package."""

from singleview3d.camera.calibration import (
    CalibrationData,
    CameraIntrinsics,
    intrinsics_from_rs,
    load_calibration_json,
    save_calibration_json,
)
from singleview3d.camera.exceptions import (
    CameraError,
    CameraNotFoundError,
    FrameAcquisitionError,
    UnsupportedStreamProfileError,
)
from singleview3d.camera.frames import RGBDFrame, build_rgbd_frame, validate_rgbd_frame
from singleview3d.camera.realsense import (
    DeviceInfo,
    RealSenseCamera,
    StreamProfileInfo,
    detect_realsense_devices,
    list_supported_profiles,
    select_d455f_device,
)

__all__ = [
    "CalibrationData",
    "CameraError",
    "CameraIntrinsics",
    "CameraNotFoundError",
    "DeviceInfo",
    "FrameAcquisitionError",
    "RGBDFrame",
    "RealSenseCamera",
    "StreamProfileInfo",
    "UnsupportedStreamProfileError",
    "build_rgbd_frame",
    "detect_realsense_devices",
    "intrinsics_from_rs",
    "list_supported_profiles",
    "load_calibration_json",
    "save_calibration_json",
    "select_d455f_device",
    "validate_rgbd_frame",
]
