"""ESP-Mosaico Low-Resolution Neuromorphic Camera Adapter & Zero-Backprop Retina Encoder.

Designed for direct Sim-to-Real drop-in parity between:
  - MuJoCo 4.0.0 offscreen wrist camera (`esp_mosaico_cam`, 32x32 RGB)
  - Real physical ESP-Mosaico (ESP32-class) camera strapped to the white SO-ARM100 wrist
    via MJPEG HTTP stream (`http://<ip>/stream`), snapshot URL, USB UVC, or serial JPEG.

100% PAULA+ALERM faithful:
  - 0% pretrained CNN / ViT / CLIP / ResNet backbones
  - 0% backpropagation / autograd, 0% GPU required
  - Converts raw 32x32 RGB frames into 89-D non-negative neuromorphic spike-rate drive in < 0.1 ms:
      [0..15]   4x4 ON temporal event-difference spikes  (ReLU(I_t - I_{t-1} - theta))
      [16..31]  4x4 OFF temporal event-difference spikes (ReLU(I_{t-1} - I_t - theta))
      [32..47]  4x4 Red-opponent color cells             (ReLU(R - 0.5*(G+B)))
      [48..63]  4x4 Blue-opponent color cells            (ReLU(B - 0.5*(R+G)))
      [64..79]  4x4 Yellow/Obstacle-opponent cells       (ReLU(0.5*(R+G) - B) * high_lum)
      [80..83]  4-quadrant retinal looming / expansion divergence cells
      [84]      Global object-fill / proximity looming signal
      [85..88]  Red & Blue visual azimuth/elevation foveation cells (cx_r, cy_r, cx_b, cy_b)
"""

from __future__ import annotations

import io
import time
import urllib.request
from typing import Any

import numpy as np


class NeuromorphicEventEncoder:
    """Zero-backprop, zero-CNN retinal ON/OFF event + color-opponent + looming encoder (< 0.1 ms)."""

    def __init__(
        self,
        event_thresh: float = 0.035,
        grid_size: int = 4,
    ) -> None:
        self.event_thresh = float(event_thresh)
        self.grid = int(grid_size)
        self.prev_gray: np.ndarray | None = None
        self.prev_fill: float = 0.0
        self.prev_quad_fill: np.ndarray = np.zeros(4, dtype=np.float32)

        # Precompute normalized [-1, +1] pixel coordinates for fast foveation centroid math
        self._coord_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_fill = 0.0
        self.prev_quad_fill = np.zeros(4, dtype=np.float32)

    def _get_coords(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        key = (h, w)
        if key not in self._coord_cache:
            xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            self._coord_cache[key] = (xs, ys)
        return self._coord_cache[key]

    def _pool_grid(self, img2d: np.ndarray) -> np.ndarray:
        h, w = img2d.shape
        g = self.grid
        bh, bw = max(1, h // g), max(1, w // g)
        cropped = img2d[: bh * g, : bw * g]
        return cropped.reshape(g, bh, g, bw).mean(axis=(1, 3)).reshape(-1).astype(np.float32)

    def encode(
        self,
        rgb_uint8: np.ndarray,
        *,
        blackout: bool = False,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Encode HxWx3 uint8 RGB frame into 89-D non-negative spike vector + diagnostic metrics."""
        if blackout:
            rgb = np.zeros((32, 32, 3), dtype=np.float32)
        else:
            rgb = rgb_uint8.astype(np.float32) * (1.0 / 255.0)
        h, w, _ = rgb.shape
        r, g_ch, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        gray = 0.299 * r + 0.587 * g_ch + 0.114 * b

        # 1. Temporal ON / OFF neuromorphic event spikes
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            on_map = np.zeros_like(gray)
            off_map = np.zeros_like(gray)
        else:
            diff = gray - self.prev_gray
            on_map = np.maximum(0.0, diff - self.event_thresh) * 5.0
            off_map = np.maximum(0.0, -diff - self.event_thresh) * 5.0
        self.prev_gray = gray

        on_grid = np.clip(self._pool_grid(on_map), 0.0, 2.5)
        off_grid = np.clip(self._pool_grid(off_map), 0.0, 2.5)

        # 2. Biologically plausible color-opponent retinal ganglion maps (R-G/B, B-R/G, Yellow)
        red_opp = np.clip((r - 0.5 * (g_ch + b) - 0.12) * 3.0, 0.0, 2.5)
        blue_opp = np.clip((b - 0.5 * (r + g_ch) - 0.12) * 3.0, 0.0, 2.5)
        # Yellow obstacle: high R and high G, low B
        yel_opp = np.clip((np.minimum(r, g_ch) - b - 0.15) * 3.0, 0.0, 2.5)

        red_grid = self._pool_grid(red_opp)
        blue_grid = self._pool_grid(blue_opp)
        yel_grid = self._pool_grid(yel_opp)

        # 3. Retinal looming / proximity expansion cells (tectal/SC-style optical expansion!)
        salience = np.clip(red_opp + blue_opp + yel_opp, 0.0, 2.0)
        hh, ww = h // 2, w // 2
        quad_fill = np.array(
            [
                float(salience[:hh, :ww].mean()),
                float(salience[:hh, ww:].mean()),
                float(salience[hh:, :ww].mean()),
                float(salience[hh:, ww:].mean()),
            ],
            dtype=np.float32,
        )
        # Positive rate of expansion across quadrants = optical looming!
        looming_quad = np.clip(np.maximum(0.0, quad_fill - self.prev_quad_fill) * 18.0, 0.0, 3.0)
        total_fill = float(salience.mean())
        looming_global = float(np.clip(max(0.0, total_fill - self.prev_fill) * 20.0 + 1.2 * total_fill, 0.0, 3.0))
        self.prev_quad_fill = quad_fill
        self.prev_fill = total_fill

        # 4. Retinotopic foveation centroids (mapped to [0, 1] positive rates for spiking input)
        xs, ys = self._get_coords(h, w)
        r_sum = float(red_opp.sum())
        b_sum = float(blue_opp.sum())
        y_sum = float(yel_opp.sum())
        cx_r = float((red_opp * xs).sum() / r_sum) if r_sum > 0.25 else 0.0
        cy_r = float((red_opp * ys).sum() / r_sum) if r_sum > 0.25 else 0.0
        cx_b = float((blue_opp * xs).sum() / b_sum) if b_sum > 0.25 else 0.0
        cy_b = float((blue_opp * ys).sum() / b_sum) if b_sum > 0.25 else 0.0

        fovea = np.array(
            [
                0.5 * (cx_r + 1.0) if r_sum > 0.25 else 0.0,
                0.5 * (cy_r + 1.0) if r_sum > 0.25 else 0.0,
                0.5 * (cx_b + 1.0) if b_sum > 0.25 else 0.0,
                0.5 * (cy_b + 1.0) if b_sum > 0.25 else 0.0,
            ],
            dtype=np.float32,
        )

        vec = np.concatenate(
            [
                on_grid,
                off_grid,
                red_grid,
                blue_grid,
                yel_grid,
                looming_quad,
                np.array([looming_global], dtype=np.float32),
                fovea,
            ]
        ).astype(np.float32)

        info = {
            "event_energy": float(on_grid.mean() + off_grid.mean()),
            "red_mass": float(red_opp.mean()),
            "blue_mass": float(blue_opp.mean()),
            "yellow_mass": float(yel_opp.mean()),
            "total_fill": total_fill,
            "looming_global": looming_global,
            "cx_red": cx_r,
            "cy_red": cy_r,
            "cx_blue": cx_b,
            "cy_blue": cy_b,
            "red_visible": float(r_sum > 0.25),
            "blue_visible": float(b_sum > 0.25),
            "yellow_visible": float(y_sum > 0.25),
        }
        return vec, info


def _decode_jpeg_to_rgb(jpg_bytes: bytes, target_hw: tuple[int, int] = (32, 32)) -> np.ndarray:
    """Decode JPEG bytes to resized HxWx3 uint8 RGB array using Pillow or cv2."""
    th, tw = target_hw
    try:
        from PIL import Image  # pylint: disable=import-outside-toplevel

        im = Image.open(io.BytesIO(jpg_bytes)).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    except ImportError:
        import cv2  # pylint: disable=import-outside-toplevel

        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("Failed to decode JPEG frame")
        resized = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


class ESPMosaicoCamera:
    """Unified camera interface for MuJoCo 4 wrist cam OR real physical ESP-Mosaico hardware.

    Supported sources:
      - source="mujoco":  renders `cam_name` from a MuJoCo 4 model/data pair via mujoco.Renderer.
      - source="mjpeg":   reads multipart MJPEG stream from `url` (e.g. http://192.168.4.1:81/stream).
      - source="http_jpg": polls single JPEG snapshot endpoint (e.g. http://192.168.4.1/capture).
      - source="uvc":     reads USB camera index via cv2.VideoCapture.
      - source="serial":  reads SOI/EOI (0xFFD8..0xFFD9) JPEG frames from a USB serial stream.
    """

    def __init__(
        self,
        source: str = "mujoco",
        *,
        size: tuple[int, int] = (32, 32),
        url: str = "http://192.168.4.1:81/stream",
        device_index: int = 0,
        serial_port: str | None = None,
        serial_baud: int = 921600,
        mj_model: Any = None,
        mj_data: Any = None,
        cam_name: str = "esp_mosaico_cam",
        timeout_s: float = 2.0,
    ) -> None:
        self.source = source
        self.size = (int(size[0]), int(size[1]))
        self.url = url
        self.device_index = device_index
        self.serial_port = serial_port
        self.serial_baud = serial_baud
        self.cam_name = cam_name
        self.timeout_s = float(timeout_s)
        self.encoder = NeuromorphicEventEncoder()

        self._mj_model = mj_model
        self._mj_data = mj_data
        self._mj_renderer: Any = None
        self._http_resp: Any = None
        self._http_buf = bytearray()
        self._uvc_cap: Any = None
        self._ser: Any = None

    def open(self) -> None:
        if self.source == "mujoco":
            import mujoco  # pylint: disable=import-outside-toplevel

            assert self._mj_model is not None and self._mj_data is not None
            self._mj_renderer = mujoco.Renderer(self._mj_model, height=self.size[0], width=self.size[1])
        elif self.source == "mjpeg":
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            self._http_resp = opener.open(self.url, timeout=self.timeout_s)
            self._http_buf = bytearray()
        elif self.source == "http_jpg":
            pass
        elif self.source == "uvc":
            import cv2  # pylint: disable=import-outside-toplevel

            self._uvc_cap = cv2.VideoCapture(self.device_index)
            if not self._uvc_cap.isOpened():
                raise RuntimeError(f"Failed to open UVC camera index {self.device_index}")
        elif self.source == "serial":
            import serial  # pylint: disable=import-outside-toplevel

            assert self.serial_port is not None
            self._ser = serial.Serial(self.serial_port, self.serial_baud, timeout=self.timeout_s)
            self._http_buf = bytearray()
        else:
            raise ValueError(f"Unsupported camera source: {self.source}")

    def read_frame(self) -> np.ndarray:
        """Return a single HxWx3 uint8 RGB frame."""
        if self.source == "mujoco":
            assert self._mj_renderer is not None
            self._mj_renderer.update_scene(self._mj_data, camera=self.cam_name)
            return self._mj_renderer.render()
        if self.source == "http_jpg":
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(self.url, timeout=self.timeout_s) as resp:
                return _decode_jpeg_to_rgb(resp.read(), self.size)
        if self.source in ("mjpeg", "serial"):
            stream = self._http_resp if self.source == "mjpeg" else self._ser
            assert stream is not None
            deadline = time.perf_counter() + self.timeout_s
            while time.perf_counter() < deadline:
                soi = self._http_buf.find(b"\xff\xd8")
                if soi != -1:
                    eoi = self._http_buf.find(b"\xff\xd9", soi + 2)
                    if eoi != -1:
                        jpg = bytes(self._http_buf[soi : eoi + 2])
                        del self._http_buf[: eoi + 2]
                        return _decode_jpeg_to_rgb(jpg, self.size)
                chunk = stream.read(2048)
                if not chunk:
                    time.sleep(0.002)
                    continue
                self._http_buf.extend(chunk)
            raise TimeoutError(f"Timed out waiting for JPEG frame from {self.source}")
        if self.source == "uvc":
            import cv2  # pylint: disable=import-outside-toplevel

            ok, bgr = self._uvc_cap.read()
            if not ok:
                raise RuntimeError("UVC frame read failed")
            resized = cv2.resize(bgr, (self.size[1], self.size[0]), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        raise RuntimeError(f"Invalid source {self.source}")

    def read_spikes(self, *, blackout: bool = False) -> tuple[np.ndarray, dict[str, float], np.ndarray]:
        """Capture frame and immediately encode into 89-D neuromorphic event+color+looming vector."""
        rgb = self.read_frame()
        vec, info = self.encoder.encode(rgb, blackout=blackout)
        return vec, info, rgb

    def close(self) -> None:
        if self._mj_renderer is not None:
            self._mj_renderer.close()
            self._mj_renderer = None
        if self._http_resp is not None:
            try:
                self._http_resp.close()
            except Exception:
                pass
            self._http_resp = None
        if self._uvc_cap is not None:
            self._uvc_cap.release()
            self._uvc_cap = None
        if self._ser is not None:
            self._ser.close()
            self._ser = None

    def __enter__(self) -> ESPMosaicoCamera:
        self.open()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
