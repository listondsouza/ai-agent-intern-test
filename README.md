# Aster & Row Customer Support Agent

A retrieval-augmented customer support agent for Aster & Row.

## Features

- Customer-facing knowledge-base retrieval
- Current order lookup through a tool
- Policy/source attribution
- Protection against retrieved prompt injection
- Customer-data privacy protection
- Current-policy precedence
- Handling of conflicting authoritative documents
- Missing-information handling
- Order status treated as authoritative

## Setup

Create a virtual environment:

python -m venv .venv

Activate it on Windows:

.venv\Scripts\Activate.ps1

Install dependencies:

pip install -r requirements.txt

Create `.env` using `.env.example` and provide the Gemini API key.

## Run evaluation

python -m evaluation.run_eval

## Run the application

Describe the appropriate application entry point here.

## Security

Secrets and API keys are loaded from environment variables and should
never be committed to the repository.