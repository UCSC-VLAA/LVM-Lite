# Continue a clip in your browser

Use the local demo to try LVM-Lite on a short video or an ordered sequence of images. The built-in example draws five stills of a ball in flight directly in the browser. It needs no dataset or sample download.

## Launch

From the project root, install the video and web dependencies in your Python environment. For the first run, prepare the 1B model with the checkpoint access described in the [README](../README.md).

```bash
python -m pip install -e '.[demo]'
python -m lvm_lite prepare --model 1b
python -m lvm_lite.demo --model 1b --device auto --offline --open
```

Open [127.0.0.1:7860](http://127.0.0.1:7860/) if the browser does not open automatically. The server loads the model when you submit the first prompt and keeps it in memory for the next clip. Press Ctrl+C in the terminal to stop it. If the port is busy, add `--port 7861` and use the address printed in the terminal.

For a machine with local exports, point to the matching model and VQ directories. This example uses the 3B model on CUDA.

```bash
python -m lvm_lite.demo --model 3b --device cuda --offline --open \
  --llm-dir /path/to/3b --vq-dir /path/to/vq
```

Use `--device cpu` to force CPU inference. The default `auto` chooses CUDA if available. To load a compatible adapter, add `--adapter /path/to/adapter.safetensors`. Keep `--offline` for local-only checkpoint loading. Without it, the model loader can contact Hugging Face.

## First prediction

1. Click **Try example**. The five numbered prompt frames appear in order.
2. Leave **New frames** at 1 and click **Generate**. This gives a quick end-to-end check. CPU inference can still take some time.
3. Watch the silent 256 × 256 preview. It includes the original prompt frames followed by the prediction.
4. Save **MP4** for playback and **JSON** for the settings, model and input hashes, frame indices, device and backend. Download both before replacing the prompt, generating again or reloading the tab.

For a 16-frame continuation, supply five prompt frames and choose 11 new frames. Benchmark evaluation requires the specified dataset and scoring pipeline. An MP4 preview uses lossy compression.

## Bring your own media

- **Video** accepts one MP4, MOV, AVI, MKV or WebM file. Start frame is zero-based. For three prompt frames, start 2 and stride 2, the model sees frames 2, 4 and 6. Some browsers cannot preview every codec the decoder can read.
- **Images** accepts one to five JPEG, PNG or WebP files. Check the displayed left-to-right order before generating. Each image can contain up to 24 million pixels.
- The total upload limit is 64 MiB. The model uses RGB frames resized to 256 × 256. Audio is ignored.
- Under **Sampling & playback**, keep the seed fixed when comparing settings. Top-k restricts sampling to the highest-ranked candidates, with 0 disabling the cutoff. Temperature controls randomness. FPS controls playback speed. Device, library versions and backend can affect the result even with the same seed.

The default fast decoder reports sampled tokens. With `--backend hf` the interface shows the current phase and elapsed time. One request runs at a time. Closing a tab may leave a generation in progress until it finishes.

## Local use

The server binds to IPv4 loopback only. It checks the Host and Origin headers and requires a per-session token for generation and progress requests. The interface uses local assets and never asks for account credentials. The server writes the uploaded media and result to a temporary directory and removes it after processing. Use trusted media on your own machine. This single-user app has no account system. Keep it off public networks and avoid forwarding the port or sharing it through a tunnel.
