"""FFmpeg output settings for RGB dataset videos only."""
import subprocess


RGB_ARGS = (
    "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
    "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "0",
    "-movflags", "+faststart",
)


class RGBWriter:
    """Write OpenCV BGR frames to an RGB video via FFmpeg."""

    def __init__(self, path, fps, size):
        width, height = size
        if width % 2 or height % 2:
            raise ValueError(f"yuv420p requires even dimensions, got {width}x{height}")
        self.shape = (height, width, 3)
        self.process = subprocess.Popen([
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "pipe:0", "-an", *RGB_ARGS, str(path),
        ], stdin=subprocess.PIPE)

    def isOpened(self):
        return self.process.poll() is None

    def write(self, frame):
        if frame.shape != self.shape or frame.dtype != "uint8":
            raise ValueError(f"Expected uint8 BGR frame of shape {self.shape}")
        self.process.stdin.write(frame.tobytes())

    def release(self):
        try:
            self.process.stdin.close()
        finally:
            code = self.process.wait()
        if code:
            raise subprocess.CalledProcessError(code, self.process.args)
