# Qwen Local Agent

A Claude-Code-style local agent powered by [Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated](https://huggingface.co/Huihui-AI) (Q4_K_M GGUF) running on a Hugging Face ZeroGPU Space, with a local Python client that executes tools on your machine.

The local client speaks XML-style tool calls and runs a tool loop until the model emits `<tool name="finish">`.

## Architecture

```
┌──────────────┐     /chat_api      ┌─────────────────────────┐
│ agent.py     │ ─────────────────▶ │ HF Space (ZeroGPU)      │
│ agent_web.py │ ◀───────────────── │ llama-cpp-python + GGUF │
└──────────────┘    tool calls       └─────────────────────────┘
       │
       ▼ tool execution
┌────────────────────────────────────────────┐
│ bash | read | write | browser | vision     │
│  ↓                              ↓           │
│ subprocess              ┌──────────────┐    │
│ Playwright              │ Qwen3-VL     │    │
│                         │ HF Space     │    │
│                         └──────────────┘    │
└────────────────────────────────────────────┘
```

## Tools

| Tool | Action |
|---|---|
| `bash` | Run shell command (with confirmation) |
| `read` | Read a local file |
| `write` | Write a local file (with confirmation) |
| `browser` | Drive Chromium via Playwright (`goto`, `click`, `fill`, `text`, `screenshot`, `eval`) |
| `vision` | Send a screenshot to a Qwen3-VL Space and get a textual description |
| `finish` | Emit final answer |

## Quick start

### 1. Deploy the Space

The `space/` folder is what you upload to a private HF Space (ZeroGPU hardware).

```bash
huggingface-cli login
# Create a new private Space named e.g. "qwen-agent-api" (Gradio SDK, ZeroGPU)
# Then upload the contents of `space/`:
huggingface-cli upload <your-name>/qwen-agent-api space/ . --repo-type space
```

Add `HF_TOKEN` as a secret in the Space settings (a token that can read your private GGUF model).

### 2. Edit the model repo in `space/app.py`

Point `MODEL_REPO` and `MODEL_FILE` at your own GGUF.

### 3. Set your Space ID in agent.py

```python
SPACE_ID = "<your-name>/qwen-agent-api"
```

### 4. Install local deps

```bash
pip install gradio_client huggingface_hub gradio playwright
playwright install chromium
huggingface-cli login
```

### 5. Run

CLI:
```bash
python agent.py work     # session "work" — auto-saves to ./sessions/work.json
```

Web:
```bash
python agent_web.py
# opens http://127.0.0.1:7861
```

### REPL commands (CLI)

- `/save [name]` — save current session
- `/load <name>` — load a saved session
- `/new` — clear history
- `/list` — list saved sessions
- `/exit` — quit (auto-saves)

## Pinned versions (the painful ones)

The Space build needs these pins to avoid known incompatibilities with `gradio==4.44.x`:

```
huggingface_hub>=0.24,<1.0   # 1.0+ removed HfFolder
gradio==4.44.1               # 4.44.0 has a launch self-check bug on ZeroGPU
jinja2<3.1.4                 # 3.1.4+ broke gradio's template rendering
pydantic<2.11
starlette<0.47               # starlette 1.0 changed templating API
fastapi<0.116
```

## License

MIT
