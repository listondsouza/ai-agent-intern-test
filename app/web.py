from flask import Flask, jsonify, render_template, request, session

from app.agent import SupportAgent

app = Flask(__name__)
app.secret_key = "aster-row-local-dev"

agents = {}


def get_agent():
    session_id = session.get("session_id")

    if not session_id:
        import uuid
        session_id = str(uuid.uuid4())
        session["session_id"] = session_id

    if session_id not in agents:
        agents[session_id] = SupportAgent()

    return agents[session_id]


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()

    if not message:
        return jsonify({
            "error": "Message is required."
        }), 400

    try:
        agent = get_agent()
        answer = agent.answer(message)

        handoff_terms = (
            "human support",
            "human assistance",
            "contact support",
            "human review",
        )

        handoff = any(
            term in answer.lower()
            for term in handoff_terms
        )

        return jsonify({
            "answer": answer,
            "handoff": handoff,
        })

    except Exception as exc:
        return jsonify({
            "error": str(exc)
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )