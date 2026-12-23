"""Shared pixel geometry for new and existing Zhiyujishi stereo videos."""

RESOLUTION = (1600, 900)


def center_crop(width, height):
    target_width, target_height = RESOLUTION
    if width < target_width or height < target_height:
        raise ValueError(f"Common valid stereo region is too small: {width}x{height}")
    # Keep offsets even so cropping a published YUV420 video preserves its chroma grid.
    return (width - target_width) // 4 * 2, (height - target_height) // 4 * 2


def crop_calibration(params, x, y):
    left, top, _, _ = params["crop_roi"]
    width, height = RESOLUTION
    params["crop_roi"] = [left + x, top + y, left + x + width, top + y + height]
    params["resolution"] = list(RESOLUTION)
    for key in ("P1", "P2"):
        projection = params[key]
        projection[0] = [value - x * z for value, z in zip(projection[0], projection[2])]
        projection[1] = [value - y * z for value, z in zip(projection[1], projection[2])]
    for row in params["Q"]:
        row[3] += x * row[0] + y * row[1]
