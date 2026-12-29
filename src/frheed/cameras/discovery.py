"""Unified multi-backend camera discovery.

Gracefully handles missing Spinnaker SDKs or transient backend probing errors
without raising unhandled exceptions.
"""

import logging

from frheed.cameras import base, spinnaker, spinnaker_c, synthetic, usb_camera
from frheed.core import models

logger = logging.getLogger(__name__)


def discover_cameras(
    *,
    include_spinnaker: bool = True,
    include_usb: bool = True,
    include_synthetic: bool = False,
    spinnaker_lib: spinnaker_c.SpinnakerCLib | None = None,
    usb_max_index: int = usb_camera.DEFAULT_USB_MAX_INDEX,
    usb_capture_factory: usb_camera.CaptureFactory | None = None,
) -> list[models.CameraInfo]:
    """Discover cameras across enabled backends.

    Missing Spinnaker SDK libraries or transient backend probing errors are logged
    at DEBUG level and skipped rather than aborting discovery.

    Args:
        include_spinnaker: If True, probe connected Teledyne/FLIR Spinnaker cameras.
        include_usb: If True, probe OpenCV USB camera indices.
        include_synthetic: If True, include the built-in ``SyntheticRheedCamera``.
        spinnaker_lib: Optional pre-loaded ``SpinnakerCLib`` instance (for testing/DI).
        usb_max_index: Exclusive upper USB device index to probe (``0 .. usb_max_index - 1``).
        usb_capture_factory: Optional custom ``VideoCapture`` factory (for testing/DI).

    Returns:
        List of ``CameraInfo`` entries discovered across all enabled backends.
    """
    discovered: list[models.CameraInfo] = []

    if include_spinnaker:
        try:
            discovered.extend(spinnaker.discover_spinnaker_cameras(lib=spinnaker_lib))
        except (base.CameraError, OSError) as exc:
            logger.debug("Spinnaker camera discovery skipped: %s", exc)

    if include_usb:
        try:
            discovered.extend(
                usb_camera.discover_usb_cameras(
                    max_index=usb_max_index,
                    capture_factory=usb_capture_factory,
                )
            )
        except (base.CameraError, OSError) as exc:
            logger.debug("USB camera discovery skipped: %s", exc)

    if include_synthetic:
        discovered.append(synthetic.SyntheticRheedCamera().info)

    return discovered
