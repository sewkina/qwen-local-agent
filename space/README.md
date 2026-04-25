---
title: Qwen Agent API
emoji: 🤖
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
license: apache-2.0
short_description: Personal Qwen3.6 agent API on ZeroGPU
---

Serves Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated (Q4_K_M GGUF) via Gradio on ZeroGPU.

Local client calls `/chat_api` with OpenAI-style messages; the client runs a tool-loop
that executes bash/read/write commands on the user's machine.

Private space. First call downloads the 21GB GGUF (one-time, cached).
