"""Run the LVM-Lite video demo on this machine's loopback interface."""

import argparse
import json
import secrets
import threading
import webbrowser
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

_MAX_BYTES = 64 * 1024 * 1024


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    sizes: list[Annotated[int, Field(ge=1, le=_MAX_BYTES)]] = Field(min_length=1, max_length=5)
    prompt_frames: int = Field(ge=1, le=5)
    new_frames: int = Field(ge=1, le=11)
    start: int = Field(ge=0, le=1_000_000)
    stride: int = Field(ge=1, le=100)
    seed: int = Field(ge=0, le=2**31 - 1)
    top_k: int = Field(ge=0, le=8192)
    temperature: float = Field(ge=0.05, le=3)
    fps: int = Field(ge=1, le=60)


def _suffix(header):
    if header.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return ".webp"
    if header.startswith(b"RIFF") and header[8:12] == b"AVI ":
        return ".avi"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return ".mkv"
    if header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide"):
        return ".mp4"
    raise HTTPException(
        400, "Use an MP4, MOV, AVI, WebM or MKV video, or JPEG, PNG or WebP frames."
    )


def _stage(folder, body, options):
    # The client sends one Blob, formed by concatenating files in displayed order.
    # No client filenames, filesystem paths or URLs enter the decoder.
    frames = folder / "frames"
    frames.mkdir()
    offset = 0
    for index, size in enumerate(options.sizes):
        content = memoryview(body)[offset : offset + size]
        offset += size
        suffix = _suffix(bytes(content[:12]))
        if suffix in (".mp4", ".avi", ".mkv"):
            if len(options.sizes) != 1:
                raise HTTPException(400, "Select one video or a sequence of images.")
            path = folder / ("source" + suffix)
            path.write_bytes(content)
            return path
        path = frames / f"{index:02d}{suffix}"
        path.write_bytes(content)
        try:
            with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as image:
                if image.width * image.height > 24_000_000:
                    raise HTTPException(400, "Each image must be 24 megapixels or smaller.")
                image.verify()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            raise HTTPException(400, f"Could not read image {index + 1}.") from None
    if options.prompt_frames != len(options.sizes) or options.start or options.stride != 1:
        raise HTTPException(400, "Use every supplied image once in the displayed order.")
    return frames


def _load(**kwargs):
    from .video import VideoGenerator

    return VideoGenerator(**kwargs)


def create_app(*, model="1b", device="auto", port=7860, factory=_load, **model_options):
    """Create a single-model app. The model loads on the first valid request."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    hosts = {f"{name}:{port}" if port != 80 else name for name in ("127.0.0.1", "localhost")}
    token = secrets.token_hex(32)
    nonce = secrets.token_hex(16)
    html = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
    html = html.replace("__NONCE__", nonce).replace("__TOKEN__", token)
    html = html.replace("__MODEL__", model.upper()).replace("__DEVICE__", device.upper())
    lock = threading.Lock()
    generator = None
    progress = {"stage": "idle"}

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host")
        origin = request.headers.get("origin")
        if host not in hosts or (origin and origin != f"http://{host}"):
            return Response(status_code=403)
        if request.url.path != "/" and not secrets.compare_digest(
            request.headers.get("x-lvm-token", "").encode(), token.encode()
        ):
            return Response(status_code=403)
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": (
                    f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; "
                    "connect-src 'self'; img-src blob: data:; media-src blob:; "
                    "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
                ),
            }
        )
        return response

    @app.get("/")
    async def home():
        return HTMLResponse(html)

    @app.get("/status")
    async def status():
        return progress

    def on_progress(done_tokens, total_tokens):
        nonlocal progress
        progress = {"stage": "sampling", "done": int(done_tokens), "total": int(total_tokens)}

    def render(body, options):
        nonlocal generator, progress
        with TemporaryDirectory(prefix="lvm-lite-") as temp:
            folder = Path(temp)
            prompt = _stage(folder, body, options)
            output = folder / "continuation.mp4"
            if generator is None:
                progress = {"stage": "loading"}
                try:
                    generator = factory(model=model, device=device, **model_options)
                except Exception as error:
                    raise HTTPException(
                        500,
                        f"Model loading failed ({type(error).__name__}). "
                        "Check your checkpoint paths, model access, device and video dependencies.",
                    ) from None
            progress = {"stage": "generating"}
            try:
                report = options.model_dump(exclude={"sizes"})
                record = generator.generate(
                    prompt=prompt,
                    output=output,
                    on_progress=on_progress,
                    **report,
                )
                progress = {"stage": "encoding"}
                # Publish only reproducibility metadata, never paths or credentials.
                fields = (
                    "model",
                    "device",
                    "backend",
                    "indices",
                    "replaced_tokens",
                    "torch",
                    "prompt_rgb_sha256",
                    "llm_sha256",
                    "vq_sha256",
                    "adapter_sha256",
                )
                report.update({key: record[key] for key in fields if key in record})
                return output.read_bytes(), json.dumps(report, allow_nan=False)
            except (ValueError, OSError) as error:
                raise HTTPException(
                    422,
                    f"Could not process the clip ({type(error).__name__}). "
                    "Check its format, start frame, stride and available frames.",
                ) from None
            except Exception as error:
                raise HTTPException(
                    500,
                    f"Generation failed ({type(error).__name__}). "
                    "Try a shorter continuation or check available memory and video dependencies.",
                ) from None

    @app.post("/generate")
    async def generate(request: Request):
        nonlocal progress
        try:
            size = int(request.headers.get("content-length", "0"))
            options = _Settings.model_validate_json(request.headers.get("x-lvm-settings", ""))
        except (ValidationError, ValueError):
            raise HTTPException(400, "Check the generation settings and try again.") from None
        if size > _MAX_BYTES:
            raise HTTPException(413, "Select at most 64 MiB of local media.")
        if sum(options.sizes) != size:
            raise HTTPException(400, "The supplied file sizes do not match the upload.")
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Another clip is in progress. Wait for it to finish.")
        try:
            progress = {"stage": "reading"}
            body = bytearray()
            async for part in request.stream():
                if len(body) + len(part) > size:
                    raise HTTPException(400, "The upload exceeded its declared length.")
                body.extend(part)
            if len(body) != size:
                raise HTTPException(400, "Incomplete upload. Please try again.")
            result, report = await run_in_threadpool(render, body, options)
            return Response(result, media_type="video/mp4", headers={"X-LVM-Run": report})
        finally:
            progress = {"stage": "idle"}
            lock.release()

    return app


def main(argv=None, *, prog=None):
    import uvicorn

    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--model", choices=["1b", "3b"], default="1b")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--backend", choices=["auto", "fast", "hf"], default="auto")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--llm-dir", type=Path)
    parser.add_argument("--vq-dir", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="Open the demo in your browser")
    options = vars(parser.parse_args(argv))
    launch = options.pop("open")
    port = options["port"]
    if not 1 <= port <= 65535:
        parser.error("--port must be between 1 and 65535")
    app = create_app(**options)
    url = f"http://127.0.0.1:{port}/"

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started:
                print(f"Open {url} locally. Press Ctrl+C to stop.", flush=True)
                if launch:
                    threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, proxy_headers=False)
    LocalServer(config).run()


if __name__ == "__main__":
    main()
