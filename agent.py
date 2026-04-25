"""Local Qwen agent — multi-turn REPL with persistent memory.

Run:
  python agent.py             # new session
  python agent.py <name>      # load saved session by name (or create it)

In-REPL commands:
  /save [name]   save session (default: current name or 'default')
  /load <name>   load saved session
  /new           clear history (start fresh)
  /list          list saved sessions
  /history       show message count
  /exit          quit (auto-saves current session)
"""
import os
import re
import json
import sys
import subprocess
from pathlib import Path

from gradio_client import Client
from huggingface_hub import get_token

SPACE_ID = "jing96963/qwen-agent-api"
VISION_SPACE_ID = "prithivMLmods/Qwen3-VL-abliterated-MAX-Fast"
_browser = {"playwright": None, "browser": None, "page": None}
_vision_client = None


def vision_client():
    global _vision_client
    if _vision_client is None:
        _vision_client = Client(VISION_SPACE_ID, token=get_token(), verbose=False)
    return _vision_client


def run_vision(arg: str) -> str:
    """arg = 'path|prompt'  — describe image at path according to prompt.
       If path is empty, uses last browser screenshot at D:\\ue\\screenshot.png."""
    import base64
    path, _, prompt = arg.partition("|")
    path = path.strip() or r"D:\ue\screenshot.png"
    prompt = prompt.strip() or "Describe this image in detail. List all visible UI elements with their text labels."
    print(f"\n>>> vision: {path}\n    prompt: {prompt}")
    try:
        img = base64.b64encode(Path(path).read_bytes()).decode()
        out = vision_client().predict(
            text=prompt,
            image_b64=img,
            max_new_tokens_v=1024,
            temperature_v=0.7,
            top_p_v=0.9,
            top_k_v=50,
            repetition_penalty_v=1.1,
            gpu_timeout_v=60,
            api_name="/run_router",
        )
        return str(out)[:6000]
    except Exception as e:
        return f"ERROR: {e}"


def browser_page():
    if _browser["page"] is None:
        from playwright.sync_api import sync_playwright
        pw = sync_playwright().start()
        b = pw.chromium.launch(headless=False)
        ctx = b.new_context(viewport={"width": 1280, "height": 800})
        _browser["playwright"] = pw
        _browser["browser"] = b
        _browser["page"] = ctx.new_page()
    return _browser["page"]


def run_browser(arg: str) -> str:
    """arg formats:
       goto:URL
       click:SELECTOR
       fill:SELECTOR|TEXT
       text                — get visible page text
       screenshot          — save to D:\\ue\\screenshot.png and return path
       eval:JS_EXPR        — return result
    """
    try:
        page = browser_page()
        if arg.startswith("goto:"):
            page.goto(arg[5:], timeout=30000)
            return f"navigated to {page.url}"
        if arg.startswith("click:"):
            page.click(arg[6:], timeout=10000)
            return f"clicked {arg[6:]}"
        if arg.startswith("fill:"):
            sel, _, text = arg[5:].partition("|")
            page.fill(sel, text, timeout=10000)
            return f"filled {sel}"
        if arg == "text":
            return page.inner_text("body")[:6000]
        if arg == "screenshot":
            p = r"D:\ue\screenshot.png"
            page.screenshot(path=p, full_page=False)
            return f"saved {p}"
        if arg.startswith("eval:"):
            return str(page.evaluate(arg[5:]))[:4000]
        return f"unknown browser action: {arg}"
    except Exception as e:
        return f"ERROR: {e}"
SESSION_DIR = Path(r"D:\ue\sessions")
SESSION_DIR.mkdir(parents=True, exist_ok=True)
MAX_TOOL_ITER = 15
TEMPERATURE = 0.7
MAX_TOKENS = 2048

TOOL_RE = re.compile(
    r'<tool\s+name="(?P<name>[^"]+)">\s*<arg>(?P<arg>.*?)</arg>\s*(?:<content>(?P<content>.*?)</content>\s*)?</tool>',
    re.DOTALL,
)


def confirm(prompt: str) -> bool:
    try:
        return input(f"{prompt} [y/N]: ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def run_bash(cmd: str) -> str:
    print(f"\n>>> bash: {cmd}")
    if not confirm("execute?"):
        return "USER DECLINED"
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        out = (r.stdout or "") + (r.stderr or "")
        return out.strip()[:4000] or f"(exit {r.returncode}, no output)"
    except Exception as e:
        return f"ERROR: {e}"


def run_read(path: str) -> str:
    print(f"\n>>> read: {path}")
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")[:8000]
    except Exception as e:
        return f"ERROR: {e}"


def run_write(path: str, content: str) -> str:
    print(f"\n>>> write: {path} ({len(content)} chars)")
    if not confirm("write?"):
        return "USER DECLINED"
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} chars to {path}"
    except Exception as e:
        return f"ERROR: {e}"


def dispatch(name: str, arg: str, content: str | None) -> str:
    if name == "bash":
        return run_bash(arg)
    if name == "read":
        return run_read(arg)
    if name == "write":
        return run_write(arg, content or "")
    if name == "browser":
        return run_browser(arg)
    if name == "vision":
        return run_vision(arg)
    return f"unknown tool: {name}"


def save_session(name: str, messages: list) -> Path:
    p = SESSION_DIR / f"{name}.json"
    p.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def load_session(name: str) -> list:
    p = SESSION_DIR / f"{name}.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def list_sessions() -> list:
    return [p.stem for p in SESSION_DIR.glob("*.json")]


def trim_messages(messages: list, keep_last: int = 40) -> list:
    """Keep first system msg if any, plus last N user/assistant turns."""
    if len(messages) <= keep_last:
        return messages
    return messages[-keep_last:]


def call_model(client: Client, messages: list) -> str:
    payload = trim_messages(messages)
    resp = client.predict(
        messages_json=json.dumps(payload),
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        api_name="/chat_api",
    )
    data = json.loads(resp)
    if not data.get("ok"):
        raise RuntimeError(data.get("error", "unknown"))
    return data["reply"]


def run_tool_loop(client: Client, messages: list) -> None:
    """Run model + tool loop until model emits finish or no tool call."""
    for i in range(MAX_TOOL_ITER):
        print(f"\n--- turn {i+1} ---")
        try:
            reply = call_model(client, messages)
        except Exception as e:
            print(f"API ERROR: {e}")
            return
        print(reply)
        messages.append({"role": "assistant", "content": reply})

        m = TOOL_RE.search(reply)
        if not m:
            return
        name = m.group("name")
        if name == "finish":
            return

        result = dispatch(name, m.group("arg"), m.group("content"))
        print(f"\n<<< result:\n{result}\n")
        messages.append({"role": "user", "content": f"<tool_result>\n{result}\n</tool_result>"})

    print("\n(hit max tool iterations)")


def repl(initial_session: str | None = None) -> None:
    client = Client(SPACE_ID, token=get_token(), verbose=False)
    print(f"Connected to {SPACE_ID}")

    name = initial_session or "default"
    messages = load_session(name) if initial_session else []
    if messages:
        print(f"Loaded session '{name}' ({len(messages)} messages)")
    else:
        print(f"New session (will save as '{name}' on /save or /exit)")

    print("Type /exit to quit, /save, /load <name>, /new, /list, /history\n")

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0][1:]
            arg = parts[1] if len(parts) > 1 else ""

            if cmd == "exit":
                break
            if cmd == "save":
                if arg:
                    name = arg
                p = save_session(name, messages)
                print(f"saved: {p}")
            elif cmd == "load":
                if not arg:
                    print("usage: /load <name>")
                    continue
                loaded = load_session(arg)
                if not loaded:
                    print(f"no session named '{arg}'")
                    continue
                messages = loaded
                name = arg
                print(f"loaded '{name}' ({len(messages)} messages)")
            elif cmd == "new":
                messages = []
                print("history cleared")
            elif cmd == "list":
                names = list_sessions()
                print("sessions:", ", ".join(names) if names else "(none)")
            elif cmd == "history":
                print(f"{len(messages)} messages in '{name}'")
            else:
                print(f"unknown command: /{cmd}")
            continue

        messages.append({"role": "user", "content": user_input})
        run_tool_loop(client, messages)

    if messages:
        p = save_session(name, messages)
        print(f"auto-saved to {p}")


if __name__ == "__main__":
    repl(sys.argv[1] if len(sys.argv) > 1 else None)
