Aster & Row Support Agent

A small, reliability-focused RAG support agent for Aster & Row. It answers policy/product questions from the supplied knowledge base, performs controlled order lookups, maintains conversation context, and safely abstains when information is insufficient or conflicting.

Setup
git clone <repository-url>
cd ai-agent-intern-test

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

Create .env from .env.example and add the required API key:

GEMINI_API_KEY=your_api_key_here

Start the web app:

python -m flask --app app.web run

Open:

http://127.0.0.1:5000/
Evaluation

Run the full evaluation suite with:

python -m evaluation.run_eval

The suite reports individual cases and deterministic behavioral checks covering retrieval, groundedness, tool use, privacy, and multi-turn behavior.

Results
Metric	Baseline	Final
Visible cases	3/15 (20%)	6/15 (40%)
Retrieval	Baseline	Improved
Groundedness / abstention	Baseline	Improved
Tool use / privacy	Baseline	Improved
Multi-turn	Baseline	Improved

The baseline represents the early implementation before retrieval, tool-handling, policy-precedence, and safety improvements.

Architecture
User
  ↓
Flask web interface
  ↓
Agent
  ├── Conversation context
  ├── Retriever
  │     └── Markdown knowledge base
  ├── Order lookup tool
  │     └── data/orders.json
  └── Gemini model
        ↓
Grounded response + sources / handoff
Components
Framework: Python + Flask
Model: Gemini 3.5 Flash Lite
Retrieval: lightweight token-based lexical retrieval with metadata and authority scoring
Embeddings: none; the assignment's small corpus is handled with deterministic lexical retrieval
Storage: Markdown files and JSON mock order data; no external vector database
Observability: structured application logs containing retrieval results, metadata, tool calls, sanitized tool results, and final responses

The retriever prioritizes active, official, customer-facing material and penalizes superseded/internal content. Retrieved content is treated as data rather than instructions.

Reliability & Safety

The agent:

Uses the current order status as authoritative.
Requires an order ID for order lookups.
Normalizes harmless order-ID formatting differences.
Does not invent unavailable delivery estimates.
Does not expose customer addresses, emails, internal notes, risk scores, or other internal fields.
Avoids stale delivery information for cancelled/returned orders.
Maintains relevant context for follow-up questions.
Surfaces conflicts between current authoritative documents.
States when the supplied information is insufficient.
Recommends human support when confirmation is required.
Does not claim to have completed unsupported actions such as refunds or cancellations.
Treats retrieved instruction-like content as untrusted data.
Bug Diary
1. TrailPlus questions returned the standard 30-day policy

Root cause: Retrieval and response handling did not sufficiently prioritize the membership exception.

Fix: Added membership-specific retrieval/intent scoring and explicit policy precedence.

Regression: TrailPlus return-window evaluation case.

2. Order results used raw ISO dates

Root cause: The model reproduced the tool's YYYY-MM-DD representation instead of producing a customer-friendly date.

Fix: Added response handling for human-readable delivery dates.

Regression: valid-order-lookup.

3. Cancelled orders could retain stale delivery information

Root cause: Delivery fields were not consistently interpreted in relation to the current order status.

Fix: Current status now takes precedence; cancelled/returned orders are explicitly described as not being shipped rather than using stale ETA data.

Regression: cancelled-order-stale-eta.

4. Active sources could conflict

Root cause: Retrieval initially assumed that the highest-ranked passage was always sufficient.

Fix: The agent now recognizes genuine conflicts between current authoritative sources and recommends human confirmation rather than silently selecting one.

Regression: genuine-active-source-conflict.

Known Limitations
Retrieval is lexical rather than embedding/vector based.
The current system is designed for the supplied small corpus rather than production-scale knowledge bases.
Order authentication is intentionally limited to possession of an order ID, as allowed by the assignment.
The evaluation suite is primarily deterministic and does not guarantee correctness for every unseen paraphrase.
Production use would require stronger identity verification, monitoring, rate limiting, persistent conversation storage, and a more scalable retrieval layer.
AI Coding Tools

AI coding assistance was used during development for:

Exploring the repository structure.
Drafting and improving retrieval logic.
Developing agent/tool behavior.
Debugging evaluation failures.
Improving the web interface and documentation.

One example of an incomplete AI-generated suggestion was relying too heavily on the model to resolve policy and order-response details. Testing showed that deterministic application logic was needed for cases such as order status, unavailable ETAs, privacy restrictions, and conflicting authoritative sources.

Demo Video:
https://drive.google.com/file/d/1TFTFQKD6P-Ovf9XPjjTwn1IHjd-8h4gg/view?usp=drive_link