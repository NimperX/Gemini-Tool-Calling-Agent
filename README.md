# Gemini Tool-Calling Agent

A minimal agentic loop that connects **Google Gemini** to real-world tools. Gemini autonomously decides when to call a tool, executes it, and uses the result to answer the user — all within a single conversational loop.

## What it does

The agent exposes three tools to Gemini:

| Tool | Description |
|------|-------------|
| `get_current_weather` | Fetches live weather for any city via the OpenWeather API |
| `search_web` | Searches the web using DuckDuckGo and returns titles, snippets, and URLs |
| `summarize_text` | Uses a secondary Gemini call to condense a long piece of text |

When you ask a question, Gemini reasons about whether it needs external data, calls the relevant tool(s), receives the results, and then replies. If Gemini needs clarification, it asks you a follow-up question and waits for your answer before continuing.

---

## How to run

### 1. Prerequisites

- Python 3.10+
- A [Google Gemini API key](https://aistudio.google.com/app/apikey)
- An [OpenWeather API key](https://openweathermap.org/api)

### 2. Create and activate a virtual environment

```bash
python -m venv tool-calling
# Windows
tool-calling\Scripts\activate
# macOS / Linux
source tool-calling/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
OPENWEATHER_API_KEY=your_openweather_api_key_here
```

### 5. Run the agent

```bash
python agent.py
```

---

## Configuration

### `PRINT_INFO`

At the top of `agent.py` there is a flag:

```python
PRINT_INFO = False  # Set to True to enable tool call/result prints
```

- `True` — prints every `[TOOL CALL]` and `[TOOL RESULT]` to the console so you can see exactly what Gemini is calling and what it gets back. Useful for debugging.
- `False` — hides those details for a cleaner chat experience.
