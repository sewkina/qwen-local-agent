import os
import json
import gradio as gr
import spaces
from llama_cpp import Llama
from huggingface_hub import hf_hub_download

MODEL_REPO = "jing96963/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-Q4_K_M-GGUF"
MODEL_FILE = "huihui-qwen3.6-35b-a3b-claude-4.7-opus-abliterated-q4_k_m.gguf"

print("Downloading model (first time only, cached after)...")
MODEL_PATH = hf_hub_download(
    repo_id=MODEL_REPO,
    filename=MODEL_FILE,
    token=os.environ.get("HF_TOKEN"),
)
print(f"Model path: {MODEL_PATH}")

SYSTEM_PROMPT = """You are a powerful autonomous AI assistant running on the user's local computer via a bridge.

You can execute commands and interact with files by emitting tool calls. Always use tools when they would help complete the user's task. Be concise.

Available tools (output them verbatim in your reply):
- <tool name="bash"><arg>shell command</arg></tool>
- <tool name="read"><arg>file path</arg></tool>
- <tool name="write"><arg>file path</arg><content>file content</content></tool>
- <tool name="browser"><arg>ACTION</arg></tool>  where ACTION is one of:
    goto:URL                     navigate
    click:SELECTOR               CSS selector click
    fill:SELECTOR|TEXT           type into input
    text                         get visible page text
    screenshot                   save D:\ue\screenshot.png
    eval:JS_EXPR                 return JS result
- <tool name="vision"><arg>PATH|PROMPT</arg></tool>  describe an image. PATH defaults to the last browser screenshot. Use after `browser screenshot` when DOM text isn't enough (e.g. for visual layout, captchas, charts).
- <tool name="finish"><arg>final answer to user</arg></tool>

Rules:
- One tool call per turn, then WAIT for the result before continuing.
- When done, emit <tool name="finish"> with the summary.
- Prefer quoting actual file paths. Be careful with destructive commands."""


@spaces.GPU(duration=300)
def generate(messages, temperature=0.7, max_tokens=2048):
    llm = Llama(
        model_path=MODEL_PATH,
        n_gpu_layers=-1,
        n_ctx=16384,
        verbose=False,
    )
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    out = llm.create_chat_completion(
        messages=full_messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=False,
    )
    return out["choices"][0]["message"]["content"]


def chat_api(messages_json: str, temperature: float = 0.7, max_tokens: int = 2048):
    try:
        messages = json.loads(messages_json) if isinstance(messages_json, str) else messages_json
        reply = generate(messages, float(temperature), int(max_tokens))
        return json.dumps({"ok": True, "reply": reply})
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})


def chat_ui(message, history, temperature, max_tokens):
    msgs = []
    for turn in history:
        if isinstance(turn, (list, tuple)) and len(turn) == 2:
            u, a = turn
            msgs.append({"role": "user", "content": u})
            if a:
                msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": message})
    return generate(msgs, temperature, max_tokens)


with gr.Blocks(title="Qwen Agent API") as demo:
    gr.Markdown("# Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated (ZeroGPU)")
    gr.Markdown("Personal agent API. Private Space. First call downloads ~21GB model (one-time).")

    with gr.Tab("Chat UI"):
        gr.ChatInterface(
            fn=chat_ui,
            additional_inputs=[
                gr.Slider(0.0, 2.0, value=0.7, label="Temperature"),
                gr.Slider(128, 4096, value=2048, step=128, label="Max tokens"),
            ],
        )

    with gr.Tab("API"):
        gr.Markdown("Use `gradio_client` from local; api_name `/chat_api`.")
        gr.Interface(
            fn=chat_api,
            inputs=[
                gr.Textbox(label="messages_json", lines=5),
                gr.Number(value=0.7, label="temperature"),
                gr.Number(value=2048, label="max_tokens"),
            ],
            outputs=gr.Textbox(label="response_json"),
            api_name="chat_api",
            allow_flagging="never",
        )

demo.queue(max_size=8).launch()
