"""Local Qwen agent — Gradio web UI with persistent sessions.

Run:
  python agent_web.py
  → opens http://127.0.0.1:7861
"""
import os
import re
import json
import subprocess
from pathlib import Path

import gradio as gr
from gradio_client import Client
from huggingface_hub import get_token

SPACE_ID = "jing96963/qwen-agent-api"
SESSION_DIR = Path(r"D:\ue\sessions")
SESSION_DIR.mkdir(parents=True, exist_ok=True)
MAX_TOOL_ITER = 15

TOOL_RE = re.compile(
    r'<tool\s+name="(?P<name>[^"]+)">\s*<arg>(?P<arg>.*?)</arg>\s*(?:<content>(?P<content>.*?)</content>\s*)?</tool>',
    re.DOTALL,
)

_client = None


def client():
    global _client
    if _client is None:
        _client = Client(SPACE_ID, token=get_token(), verbose=False)
    return _client


def trim(messages, keep=40):
    return messages if len(messages) <= keep else messages[-keep:]


def call_model(messages, temperature, max_tokens):
    resp = client().predict(
        messages_json=json.dumps(trim(messages)),
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        api_name="/chat_api",
    )
    data = json.loads(resp)
    if not data.get("ok"):
        raise RuntimeError(data.get("error", "unknown"))
    return data["reply"]


def exec_tool(name, arg, content, yolo):
    if name == "bash":
        if not yolo:
            return "USER DECLINED (yolo mode off — toggle 'auto-approve' to allow bash)"
        try:
            r = subprocess.run(arg, shell=True, capture_output=True, text=True, timeout=120)
            out = (r.stdout or "") + (r.stderr or "")
            return out.strip()[:4000] or f"(exit {r.returncode}, no output)"
        except Exception as e:
            return f"ERROR: {e}"
    if name == "read":
        try:
            return Path(arg).read_text(encoding="utf-8", errors="replace")[:8000]
        except Exception as e:
            return f"ERROR: {e}"
    if name == "write":
        if not yolo:
            return "USER DECLINED (yolo mode off — toggle 'auto-approve' to allow write)"
        try:
            p = Path(arg)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content or "", encoding="utf-8")
            return f"wrote {len(content or '')} chars to {arg}"
        except Exception as e:
            return f"ERROR: {e}"
    return f"unknown tool: {name}"


def chat_step(user_msg, history, raw_msgs, yolo, temperature, max_tokens):
    """history is list[dict] for gradio Chatbot type='messages'.
    raw_msgs is the OpenAI-format list we send to the model."""
    if not user_msg.strip():
        yield history, raw_msgs, ""
        return

    raw_msgs = list(raw_msgs)
    raw_msgs.append({"role": "user", "content": user_msg})
    history = list(history)
    history.append({"role": "user", "content": user_msg})
    yield history, raw_msgs, ""

    for i in range(MAX_TOOL_ITER):
        try:
            reply = call_model(raw_msgs, temperature, max_tokens)
        except Exception as e:
            history.append({"role": "assistant", "content": f"❌ API error: {e}"})
            yield history, raw_msgs, ""
            return

        raw_msgs.append({"role": "assistant", "content": reply})
        history.append({"role": "assistant", "content": reply})
        yield history, raw_msgs, ""

        m = TOOL_RE.search(reply)
        if not m:
            return
        name = m.group("name")
        if name == "finish":
            return

        arg = m.group("arg")
        content = m.group("content")
        result = exec_tool(name, arg, content, yolo)

        tool_msg = f"🔧 **{name}**\n```\n{arg[:300]}{'...' if len(arg) > 300 else ''}\n```\n**result:**\n```\n{result[:1500]}{'...' if len(result) > 1500 else ''}\n```"
        history.append({"role": "assistant", "content": tool_msg})
        raw_msgs.append({"role": "user", "content": f"<tool_result>\n{result}\n</tool_result>"})
        yield history, raw_msgs, ""

    history.append({"role": "assistant", "content": "(hit max tool iterations)"})
    yield history, raw_msgs, ""


def list_sessions():
    return sorted(p.stem for p in SESSION_DIR.glob("*.json"))


def save_session(name, raw_msgs):
    name = (name or "default").strip()
    p = SESSION_DIR / f"{name}.json"
    p.write_text(json.dumps(raw_msgs, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"saved to {p}", gr.update(choices=list_sessions(), value=name)


def load_session(name):
    if not name:
        return [], [], "no session selected"
    p = SESSION_DIR / f"{name}.json"
    if not p.exists():
        return [], [], f"session '{name}' not found"
    raw = json.loads(p.read_text(encoding="utf-8"))
    history = []
    for m in raw:
        if m["role"] in ("user", "assistant"):
            history.append({"role": m["role"], "content": m["content"]})
    return history, raw, f"loaded '{name}' ({len(raw)} msgs)"


def new_session():
    return [], [], "new session"


with gr.Blocks(title="Qwen Local Agent") as demo:
    gr.Markdown("# Qwen Local Agent\n本地浏览器界面，调用 HF Space 上的模型并在你的电脑上执行工具。")

    raw_msgs = gr.State([])

    with gr.Row():
        with gr.Column(scale=1):
            session_name = gr.Textbox(label="session name", value="default")
            session_picker = gr.Dropdown(choices=list_sessions(), label="load existing", value=None)
            with gr.Row():
                save_btn = gr.Button("save", size="sm")
                load_btn = gr.Button("load", size="sm")
                new_btn = gr.Button("new", size="sm")
            session_status = gr.Markdown("")

            gr.Markdown("---")
            yolo = gr.Checkbox(label="auto-approve bash/write (yolo)", value=False)
            temperature = gr.Slider(0.0, 2.0, value=0.7, label="temperature")
            max_tokens = gr.Slider(128, 4096, value=2048, step=128, label="max tokens")

        with gr.Column(scale=4):
            chatbot = gr.Chatbot(type="messages", height=600, show_copy_button=True)
            msg = gr.Textbox(placeholder="输入任务...", label="", lines=2)
            with gr.Row():
                send = gr.Button("send", variant="primary")
                clear = gr.Button("clear chat")

    send.click(chat_step, [msg, chatbot, raw_msgs, yolo, temperature, max_tokens],
               [chatbot, raw_msgs, msg])
    msg.submit(chat_step, [msg, chatbot, raw_msgs, yolo, temperature, max_tokens],
               [chatbot, raw_msgs, msg])
    clear.click(lambda: ([], []), outputs=[chatbot, raw_msgs])

    save_btn.click(save_session, [session_name, raw_msgs], [session_status, session_picker])
    load_btn.click(load_session, [session_picker], [chatbot, raw_msgs, session_status])
    new_btn.click(new_session, outputs=[chatbot, raw_msgs, session_status])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7861, inbrowser=True)
