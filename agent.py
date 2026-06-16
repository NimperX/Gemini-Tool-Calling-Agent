"""
Demonstrates tool calling with Gemini + external tools.
Gemini decides when to call tools based on user input.

Requirements:
    pip install google-generativeai requests python-dotenv ddgs

Environment variables (or edit the constants below):
    GEMINI_API_KEY
    OPENWEATHER_API_KEY
"""

import os
import json
import requests
from ddgs import DDGS
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()  # loads variables from .env into os.environ

GEMINI_API_KEY      = os.getenv("GEMINI_API_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

USER    = "\033[36m"    # cyan
AGENT   = "\033[32m"    # green
THINK   = "\033[33m"    # yellow
INFO    = "\033[34m"    # blue
RESET   = "\033[0m"     # reset color
CONTEXT = "\033[35m"    # magenta

PRINT_INFO = False  # Set to False to disable tool call/result prints

if not GEMINI_API_KEY or not OPENWEATHER_API_KEY:
    raise EnvironmentError("Set GEMINI_API_KEY and OPENWEATHER_API_KEY in your .env file.")

# =======================================================================
# Tool definitions for Gemini
# =======================================================================
weather_function = {
    "name": "get_current_weather",
    "description": "Gets the current weather for a given city.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "The city name, e.g. San Francisco",
            },
            "units": {
                "type": "string",
                "description": "Unit system: 'metric' (°C), 'imperial' (°F), or 'standard' (K). Defaults to metric.",
            }
        },
        "required": ["city"],
    },
}

search_function = {
    "name": "search_web",
    "description": "Search the web for information on a given topic and return a list of results with titles, snippets, and URLs.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results to return (1-5). Defaults to 3.",
            },
        },
        "required": ["query"],
    },
}

summarize_function = {
    "name": "summarize_text",
    "description": "Summarize a long piece of text into a concise summary.",
    "parameters": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The text to summarize.",
            },
            "max_sentences": {
                "type": "integer",
                "description": "Target length of the summary in sentences (1-5). Defaults to 3.",
            },
        },
        "required": ["text"],
    },
}

question_tag = "<question>"
client = genai.Client(api_key=GEMINI_API_KEY)
tools = types.Tool(function_declarations=[weather_function, search_function, summarize_function])
config = types.GenerateContentConfig(
    tools=[tools],
    system_instruction="You are a helpful assistant that provides information to users." \
    "You can call tools to get real-time data or external information when needed." \
    "If you call a tool, wait for the result and use it to answer the user's question." \
    "Only call a tool if you need information that you don't already have. " \
    "**Rule for asking questions:**" \
    "Whenever you ask a question—whether it is a follow-up, a clarification, or a greeting that requires a response," \
    f"you must prefix the entire sentence or the specific question portion with the `{question_tag}` tag, but do not suffix with a closing tag. " \
    "Instead always ask the question at the end so that I can strip it properly. " \
    "Always be concise, clear, specific, and provide necessary context. " \
    f"For example, if you are asking for help, write: '{question_tag} How can I assist you with your request today?'"
)

# =======================================================================
# Tool implementation
# =======================================================================

def get_current_weather(city: str, units: str = "metric") -> dict:
    """Fetch current weather for a city from OpenWeather API."""

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": OPENWEATHER_API_KEY,
        "units": units,
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        return {"error": "Failed to fetch weather data", "exception": str(e) }

    unit_symbol = "°C" if units == "metric" else "°F" if units == "imperial" else "K"
    return {
        "city":        data["name"],
        "country":     data["sys"]["country"],
        "temperature": f"{data['main']['temp']}{unit_symbol}",
        "feels_like":  f"{data['main']['feels_like']}{unit_symbol}",
        "humidity":    f"{data['main']['humidity']}%",
        "description": data["weather"][0]["description"].capitalize(),
        "wind_speed":  f"{data['wind']['speed']} m/s",
    }

def search_web(query: str, max_results: int = 3) -> dict:
    """Search the web via DuckDuckGo and return top results."""

    max_results = max(1, min(max_results, 5))
    try:
        with DDGS() as ddgs:
            hits = ddgs.text(query, max_results=max_results)
            results = [
                {
                    "title": h["title"],
                    "snippet": h["body"],
                    "url": h["href"],
                }
                for h in hits
            ]
            return {"query": query, "results": results}
    except Exception as e:
        return {"error": "Failed to perform web search", "exception": str(e) }


def summarize_text(text: str, max_sentences: int = 3) -> dict:
    """Use Gemini to produce a concise summary of the given text."""

    max_sentences = max(1, min(max_sentences, 5))
    prompt = f"Summarize the following text in {max_sentences} sentence(s):\n\n{text}"

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash-lite",
            contents=prompt,
        )
        return {"summary": response.text.strip()}
    except Exception as e:
        return {"error": "Failed to summarize text", "exception": str(e) }

# =======================================================================
# Tool dispatcher
# =======================================================================

def dispatch_tool(function_name: str, args) -> dict:
    match function_name:
        case "get_current_weather":
            return get_current_weather(**args)
        case "search_web":
            return search_web(**args)
        case "summarize_text":
            return summarize_text(**args)
        case _:
            raise ValueError(f"Unknown tool: {function_name}")

# =======================================================================
# Agentic loop (Execution loop)
# =======================================================================

def chat(user_message: str) -> str:
    contents = [types.Content(role="user", parts=[types.Part(text=user_message)])]

    while True:
        print(f"{AGENT}Gemini: {THINK}Thinking...{RESET}", end="\r", flush=True)
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=contents,
            config=config,
        )
        candidate = response.candidates[0]

        # Collect all function calls in this turn
        tool_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call  # non-empty name means it's a real call
        ]

        if not tool_calls:
            # No more tool calls
            response_text = candidate.content.parts[0].text
            if question_tag in response_text:
                contents.append(candidate.content)

                response_text, question = response_text.split(question_tag, 1)
                response_text = response_text.strip()
                question_text = question.strip()

                if PRINT_INFO:
                    print(f"{INFO}[QUESTION DETECTED] : {question_text}{RESET}")

                print(f"{AGENT}Gemini: {RESET}", end="")
                if response_text:
                    print(f"{response_text}\n")

                print(f"{question_text}\n")
                question_answer = input(f"{USER}You: {RESET}")

                contents.append(types.Content(role="user", parts=[types.Part(text=question_answer)]))
                continue

            if PRINT_INFO:
                print(f"{INFO}[SESSION END]{RESET}")
            return response_text

        # Add the model's tool-call turn to history
        contents.append(candidate.content)

        # Execute each tool and collect results
        tool_results = []
        for call in tool_calls:
            result = dispatch_tool(call.name, call.args)
            if PRINT_INFO:
                print(f"{INFO}[TOOL CALL]   : {call.name}({dict(call.args)}){RESET}")
                print(f"{INFO}[TOOL RESULT] : {json.dumps(result, indent=None)}{RESET}\n")

            tool_results.append(types.Part.from_function_response(
                name=call.name,
                response={"result": result},
            ))

        # Feed results back to the model
        contents.append(types.Content(role="user", parts=tool_results))


if __name__ == "__main__":
    print(f"\n{CONTEXT}Welcome to the Gemini Mini Agent! Ask about anything. If it is something it can help with, it will provide an answer.{RESET}")
    print(f"{CONTEXT}Press Ctrl+C to exit.{RESET}\n")
    try:
        while True:
            query = input(f"{USER}You: {RESET}")
            answer = chat(query)
            print(f"{AGENT}Gemini: {RESET}{answer}\n")
    except KeyboardInterrupt:
        print(f"\n{AGENT}Gemini: {RESET}Goodbye!\n")
