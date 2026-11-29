---
title: Telltale
emoji: 🔍
colorFrom: purple
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Flags PR/issue descriptions that look fully machine-written
---

# Telltale demo

Paste a GitHub PR or issue description and get `p_machine`, the closest model family, and a disclaimer.
Runs the shipped ONNX model (fp32, ~600 MB) on free CPU hardware. Scoring takes about a second.
The threshold (0.0030) comes from the model repo, so it always matches the model.
