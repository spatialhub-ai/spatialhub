"""Monocular depth-to-point-cloud streaming pipeline using spatialhub.core and GLFW."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import glfw
import moderngl
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spatialhub.core import (
    CudaGLBuffer,
    DeviceTensor,
    IOBindingRunner,
    Transform2D,
    resolve_model_path,
    write_gl_buffer,
)
from spatialhub.graphops import DepthUnprojector, ImagePreprocessor
from spatialhub.utils import load_image
from spatialhub.utils.constants import IMAGENET_MEAN, IMAGENET_STD

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "onnx_weight" / "static_fp16" / "da3_small.onnx"
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache"

_VERTEX_SHADER = """
#version 330
in vec3 in_position;
in vec2 in_uv;
uniform mat4 u_mvp;
out vec2 v_uv;
void main() {
    if (in_position.z <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
    } else {
        gl_Position = u_mvp * vec4(in_position, 1.0);
        gl_PointSize = 2.0;
    }
    v_uv = in_uv;
}
"""

_FRAGMENT_SHADER = """
#version 330
uniform sampler2D u_color_tex;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = vec4(texture(u_color_tex, v_uv).rgb, 1.0);
}
"""


def _perspective_matrix(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Build a 4x4 perspective projection matrix for OpenGL."""
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = (2.0 * far * near) / (near - far)
    proj[3, 2] = -1.0
    return proj


def _orbit_view_matrix(
    yaw_deg: float,
    pitch_deg: float,
    z_offset: float,
    pivot_z: float = 2.5,
) -> np.ndarray:
    """Build a 4x4 view matrix orbiting around `(0, 0, pivot_z)` in camera space."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    to_pivot = np.eye(4, dtype=np.float32)
    to_pivot[2, 3] = pivot_z
    from_pivot = np.eye(4, dtype=np.float32)
    from_pivot[2, 3] = -(pivot_z + z_offset)

    rot_y = np.array(
        [[cy, 0.0, sy, 0.0], [0.0, 1.0, 0.0, 0.0], [-sy, 0.0, cy, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rot_x = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, cp, -sp, 0.0], [0.0, sp, cp, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return from_pivot @ rot_x @ rot_y @ to_pivot @ cv_to_gl


class _ThreadedVideoSource:
    """Background-threaded OpenCV capture that keeps the latest RGB frame ready."""

    def __init__(self, source: int | str) -> None:
        if isinstance(source, int) and sys.platform == "win32":
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(source)
        else:
            self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")

        ok, frame_bgr = self.cap.read()
        if not ok:
            self.cap.release()
            raise RuntimeError(f"Failed to read initial frame from source: {source}")

        self._latest_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.source_hw = self._latest_rgb.shape[:2]
        self._lock = threading.Lock()
        self._stopped = False
        self._eof = False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stopped:
            ok, frame_bgr = self.cap.read()
            if not ok:
                self._eof = True
                break
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            with self._lock:
                self._latest_rgb = rgb

    def read(self) -> tuple[bool, np.ndarray]:
        """Return `(ok, latest_rgb_frame)` without blocking on camera I/O."""
        with self._lock:
            return (not self._eof), self._latest_rgb

    def release(self) -> None:
        """Stop reader thread and release VideoCapture."""
        self._stopped = True
        self._thread.join(timeout=1.0)
        self.cap.release()


class MonocularPointCloudStream:
    """Model-agnostic GPU depth-to-OpenGL point cloud pipeline."""

    def __init__(
        self,
        *,
        source_hw: tuple[int, int],
        intrinsics: np.ndarray,
        gl_context: moderngl.Context,
        model_path: Path = DEFAULT_MODEL_PATH,
        providers: str = "cuda",
        trt_cache_dir: Path | None = None,
        default_depth_hw: tuple[int, int] = (504, 504),
        z_min: float = 0.1,
        z_max: float = 20.0,
    ) -> None:
        """Initialize depth runner, GPU preprocessor, unprojector, and OpenGL buffers.

        Inspects the ONNX depth model's input/output metadata to adapt automatically
        to 4D `(1, 3, H, W)` or 5D `(1, 1, 3, H, W)` inputs, `float16`/`float32`
        dtypes, and optional camera metadata inputs (`extrinsics_in`, `intrinsics_in`).

        Args:
            source_hw: Input frame `(height, width)`.
            intrinsics: Camera intrinsic matrix `K` of shape `(3, 3)` at `source_hw`.
            gl_context: Active ModernGL context.
            model_path: Path to the depth estimation `.onnx` model.
            providers: Execution provider shorthand (`'cuda'`, `'tensorrt'`, `'cpu'`).
            trt_cache_dir: Optional TensorRT engine cache directory.
            default_depth_hw: Spatial `(H, W)` used if the ONNX model has dynamic spatial axes.
            z_min: Minimum valid depth in meters.
            z_max: Maximum valid depth in meters.
        """
        self.source_hw = (int(source_hw[0]), int(source_hw[1]))
        self.gl_context = gl_context

        use_cuda = providers in ("cuda", "tensorrt", "trt", "gpu")
        cuda_ep: str | tuple[str, dict[str, Any]] = (
            ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
            if use_cuda
            else "CPUExecutionProvider"
        )
        sub_providers: list[str | tuple[str, dict[str, Any]]] | str = (
            [cuda_ep, "CPUExecutionProvider"] if use_cuda else "cpu"
        )

        resolved_model = resolve_model_path(
            model_path=model_path,
            repo_id="SpatialHub/depth-anything-3-onnx",
            filename="da3_small.onnx",
        )
        depth_providers = self._resolve_depth_providers(providers, cuda_ep, sub_providers, trt_cache_dir)
        self.depth_runner = IOBindingRunner.from_model(resolved_model, providers=depth_providers)

        # inspect graph metadata so any monocular depth model works without code changes
        inputs_meta = self.depth_runner.session.get_inputs()
        outputs_meta = self.depth_runner.session.get_outputs()
        image_meta = next((m for m in inputs_meta if len(m.shape) in (4, 5)), inputs_meta[0])
        self._image_input_name = image_meta.name
        self._image_rank = len(image_meta.shape)
        self.model_dtype: type = np.float16 if image_meta.type == "tensor(float16)" else np.float32

        in_h, in_w = image_meta.shape[-2], image_meta.shape[-1]
        depth_h = int(in_h) if isinstance(in_h, int) else int(default_depth_hw[0])
        depth_w = int(in_w) if isinstance(in_w, int) else int(default_depth_hw[1])
        self.depth_hw = (depth_h, depth_w)

        depth_out_meta = next((m for m in outputs_meta if "depth" in m.name.lower()), outputs_meta[0])
        self._depth_output_name = depth_out_meta.name

        tf_depth = Transform2D.from_resize(self.source_hw, self.depth_hw)
        self.intrinsics_depth = tf_depth.transform_intrinsics(intrinsics)

        input_names = {m.name for m in inputs_meta}
        self._static_feeds: dict[str, DeviceTensor] = {}
        if "extrinsics_in" in input_names:
            self._static_feeds["extrinsics_in"] = DeviceTensor.from_numpy(
                np.eye(4, dtype=self.model_dtype).reshape(1, 1, 4, 4),
            )
        if "intrinsics_in" in input_names:
            self._static_feeds["intrinsics_in"] = DeviceTensor.from_numpy(
                self.intrinsics_depth.astype(self.model_dtype).reshape(1, 1, 3, 3),
            )

        self.depth_preproc = ImagePreprocessor(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
            pixel_scale=1.0 / 255.0,
            resize_hw=self.depth_hw,
            output_dtype=self.model_dtype,
            providers=sub_providers,
        )
        self.unprojector = DepthUnprojector(
            height=depth_h,
            width=depth_w,
            intrinsics=self.intrinsics_depth,
            z_min=z_min,
            z_max=z_max,
            flatten=True,
            input_dtype=self.model_dtype,
            providers=sub_providers,
        )

        num_points = depth_h * depth_w
        self.vbo = gl_context.buffer(reserve=num_points * 3 * 4)
        self.vertex_interop: CudaGLBuffer | None = None
        if use_cuda and CudaGLBuffer.is_supported(gl_context, device_id=0):
            self.vertex_interop = CudaGLBuffer(self.vbo, access="write_discard")

        # static normalized uv grid sampled in the fragment shader to avoid cpu resize
        u_coords = (np.arange(depth_w, dtype=np.float32) + 0.5) / float(depth_w)
        v_coords = (np.arange(depth_h, dtype=np.float32) + 0.5) / float(depth_h)
        gv, gu = np.meshgrid(v_coords, u_coords, indexing="ij")
        uv_grid = np.stack((gu, gv), axis=-1).reshape(-1, 2).astype(np.float32)
        self.uv_vbo = gl_context.buffer(uv_grid.tobytes())

        src_h, src_w = self.source_hw
        self.color_tex = gl_context.texture((src_w, src_h), 3)
        self.color_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.program = gl_context.program(vertex_shader=_VERTEX_SHADER, fragment_shader=_FRAGMENT_SHADER)
        self.program["u_color_tex"].value = 0
        self.vao = gl_context.vertex_array(
            self.program,
            [
                (self.vbo, "3f", "in_position"),
                (self.uv_vbo, "2f", "in_uv"),
            ],
        )

    @staticmethod
    def _resolve_depth_providers(
        providers: str,
        cuda_ep: str | tuple[str, dict[str, Any]],
        sub_providers: list[str | tuple[str, dict[str, Any]]] | str,
        trt_cache_dir: Path | None,
    ) -> Any:
        """Build the execution provider list for the depth inference session."""
        if providers in ("tensorrt", "trt"):
            opts: dict[str, Any] = {"trt_fp16_enable": True}
            if trt_cache_dir is not None:
                trt_cache_dir.mkdir(parents=True, exist_ok=True)
                opts["trt_engine_cache_enable"] = True
                opts["trt_engine_cache_path"] = str(trt_cache_dir)
            return [("TensorrtExecutionProvider", opts), cuda_ep, "CPUExecutionProvider"]
        return sub_providers

    def process_frame(self, image_rgb: np.ndarray) -> DeviceTensor:
        """Run depth estimation and GPU unprojection, updating OpenGL vertex/texture buffers."""
        normalized_rgb = self.depth_preproc.run(image_rgb, sync=False)
        depth_h, depth_w = self.depth_hw
        model_in = (
            normalized_rgb.view((1, 1, 3, depth_h, depth_w))
            if self._image_rank == 5
            else normalized_rgb
        )

        feeds = {self._image_input_name: model_in, **self._static_feeds}
        depth_out = self.depth_runner.run(feeds, sync=False)
        depth_grid = depth_out[self._depth_output_name].view((1, 1, depth_h, depth_w))
        points_3d = self.unprojector.run(depth_grid, sync=True)

        write_gl_buffer(self.vbo, points_3d, interop=self.vertex_interop)
        self.color_tex.write(np.ascontiguousarray(image_rgb, dtype=np.uint8).tobytes())
        return points_3d

    def render_to_screen(
        self,
        *,
        width: int,
        height: int,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        z_offset: float = 0.0,
    ) -> None:
        """Render the current OpenGL point cloud directly to the default screen framebuffer."""
        self.gl_context.screen.use()
        self.gl_context.viewport = (0, 0, width, height)
        self.gl_context.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        self.gl_context.clear(0.05, 0.06, 0.08, 1.0)

        self.color_tex.use(location=0)
        aspect = max(float(width) / max(float(height), 1.0), 1e-4)
        proj = _perspective_matrix(60.0, aspect, 0.05, 50.0)
        view = _orbit_view_matrix(yaw_deg, pitch_deg, z_offset)
        mvp = (proj @ view).T.astype(np.float32)
        self.program["u_mvp"].write(mvp.tobytes())
        self.vao.render(mode=moderngl.POINTS)

    def close(self) -> None:
        """Release CUDA-GL interop, OpenGL buffers, and ONNX Runtime runners."""
        if self.vertex_interop is not None:
            self.vertex_interop.release()
            self.vertex_interop = None
        for gl_obj in (self.vao, self.program, self.vbo, self.uv_vbo, self.color_tex):
            gl_obj.release()
        for tensor in self._static_feeds.values():
            tensor.release()
        self.depth_preproc.close()
        self.depth_runner.close()
        self.unprojector.close()

    def __enter__(self) -> MonocularPointCloudStream:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def main() -> None:
    """Run live depth-to-OpenGL point cloud streaming on a camera, video, or image."""
    parser = argparse.ArgumentParser(description="Monocular depth-to-point-cloud streaming pipeline")
    parser.add_argument(
        "--source",
        type=str,
        default=str(PROJECT_ROOT / "examples" / "assets" / "room_image.jpg"),
        help="Camera index (e.g. '0' or '1'), video path, or image path",
    )
    parser.add_argument(
        "--intrinsics",
        type=Path,
        default=PROJECT_ROOT / "examples" / "assets" / "room_intrinsics.npy",
        help="Path to (3, 3) camera intrinsics .npy file",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to depth .onnx model")
    parser.add_argument("--providers", type=str, default="cuda", help="cuda, tensorrt, or cpu")
    args = parser.parse_args()

    intrinsics = np.load(args.intrinsics).astype(np.float32)
    is_image = not args.source.isdigit() and Path(args.source).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")

    video_src: _ThreadedVideoSource | None = None
    static_rgb: np.ndarray | None = None
    if is_image:
        static_rgb = load_image(args.source)
        source_hw = static_rgb.shape[:2]
    else:
        src: int | str = int(args.source) if args.source.isdigit() else args.source
        video_src = _ThreadedVideoSource(src)
        source_hw = video_src.source_hw

    if not glfw.init():
        if video_src is not None:
            video_src.release()
        raise RuntimeError("Failed to initialize GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    window = glfw.create_window(960, 720, "Monocular Point-Cloud Stream", None, None)
    if not window:
        glfw.terminate()
        if video_src is not None:
            video_src.release()
        raise RuntimeError("Failed to create GLFW window")

    glfw.make_context_current(window)
    glfw.swap_interval(0)
    gl_ctx = moderngl.create_context()

    state = {"yaw": 0.0, "pitch": 0.0, "z_offset": 0.0, "dragging": False, "last_x": 0.0, "last_y": 0.0}

    def _mouse_button_cb(win: Any, button: int, action: int, mods: int) -> None:
        if button == glfw.MOUSE_BUTTON_LEFT:
            state["dragging"] = action == glfw.PRESS
            state["last_x"], state["last_y"] = glfw.get_cursor_pos(win)

    def _cursor_pos_cb(win: Any, xpos: float, ypos: float) -> None:
        if state["dragging"]:
            dx = xpos - state["last_x"]
            dy = ypos - state["last_y"]
            state["yaw"] += dx * 0.3
            state["pitch"] = max(-85.0, min(85.0, state["pitch"] + dy * 0.3))
            state["last_x"], state["last_y"] = xpos, ypos

    def _scroll_cb(win: Any, xoffset: float, yoffset: float) -> None:
        state["z_offset"] = max(-2.0, min(10.0, state["z_offset"] - yoffset * 0.25))

    def _key_cb(win: Any, key: int, scancode: int, action: int, mods: int) -> None:
        if action == glfw.PRESS and key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(win, True)

    glfw.set_mouse_button_callback(window, _mouse_button_cb)
    glfw.set_cursor_pos_callback(window, _cursor_pos_cb)
    glfw.set_scroll_callback(window, _scroll_cb)
    glfw.set_key_callback(window, _key_cb)

    trt_cache = DEFAULT_CACHE_DIR / "trt_monocular_stream" if args.providers in ("tensorrt", "trt") else None
    try:
        with MonocularPointCloudStream(
            source_hw=source_hw,
            intrinsics=intrinsics,
            gl_context=gl_ctx,
            model_path=args.model,
            providers=args.providers,
            trt_cache_dir=trt_cache,
        ) as pipe:
            logger.info(
                "MonocularPointCloudStream ready (depth_hw=%s, dtype=%s, cuda_gl_interop=%s)",
                pipe.depth_hw,
                np.dtype(pipe.model_dtype).name,
                pipe.vertex_interop is not None,
            )
            while not glfw.window_should_close(window):
                if static_rgb is not None:
                    frame_rgb = static_rgb
                else:
                    assert video_src is not None
                    ok, frame_rgb = video_src.read()
                    if not ok:
                        break

                t0 = time.perf_counter()
                pipe.process_frame(frame_rgb)
                fb_w, fb_h = glfw.get_framebuffer_size(window)
                pipe.render_to_screen(
                    width=fb_w,
                    height=fb_h,
                    yaw_deg=state["yaw"],
                    pitch_deg=state["pitch"],
                    z_offset=state["z_offset"],
                )
                glfw.swap_buffers(window)
                glfw.poll_events()

                dt_ms = (time.perf_counter() - t0) * 1000.0
                fps = 1000.0 / dt_ms if dt_ms > 0 else 0.0
                glfw.set_window_title(window, f"Monocular Point-Cloud Stream | {fps:.1f} FPS ({dt_ms:.1f} ms)")
    finally:
        if video_src is not None:
            video_src.release()
        gl_ctx.release()
        glfw.terminate()


if __name__ == "__main__":
    main()
