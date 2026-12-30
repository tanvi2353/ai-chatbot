import json
import os

from flask import Flask, Response, jsonify, render_template, request, send_file, stream_with_context
from groq import Groq

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=TEMPLATE_DIR)

MODEL_NAME = "openai/gpt-oss-20b"
SYSTEM_PROMPT = "You are Tanvi's GPT, a helpful, clear, and friendly AI assistant."
MAX_HISTORY_MESSAGES = 20


def get_groq_client():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


@app.route("/")
def index():
    template_path = os.path.join(TEMPLATE_DIR, "index.html")
    if os.path.isfile(template_path):
        return render_template("index.html")

    root_html_path = os.path.join(BASE_DIR, "index.html")
    if os.path.isfile(root_html_path):
        return send_file(root_html_path)

    return (
        "index.html not found. Place it in templates/index.html or next to app.py.",
        404,
    )


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"error": "Please enter a message."}), 400

    client = get_groq_client()
    if client is None:
        return jsonify({"error": "GROQ_API_KEY is not set on the server."}), 500

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    raw_history = data.get("history")
    if isinstance(raw_history, list):
        for item in raw_history[-MAX_HISTORY_MESSAGES:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})

    messages.append({"role": "user", "content": user_message})

    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield f"data: {json.dumps(content)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
