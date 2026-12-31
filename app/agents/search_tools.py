from typing import List, Dict, Any, Union
from tavily import TavilyClient
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import json
from models import PERPLEXITY_EFFORT, PERPLEXITY_EFFORTS, PERPLEXITY_HOLD_USD, TAVILY_USD_PER_CREDIT, perplexity_effort
from agents import perplexity
from agents.paths import regular_files
from bot.spend import paid_request
from agents.transcript import is_context_block, is_tool_result_message, message_text

# What deep_research adds to the question; the defaults ("copilot", "analysis") add nothing.
RESEARCH_MODES = {"concise": "Keep the answer short and precise.", "academic": "Answer like an academic review: rely on peer-reviewed and primary sources, and cite them."}
RESEARCH_FOCUS = {"writing": "Focus on material for writing about it.", "math": "Focus on the mathematics.", "coding": "Focus on the code and its implementation."}
MEMORY_SEARCH_MAX_RESULTS = 20
MEMORY_SEARCH_SNIPPET = 120  # characters kept on each side of a match
_ALTERNATIVES_RE = re.compile(r"\s+\|\s+")  # "lisbon | lisboa": any alternative matches
_CONTEXT_TIME_RE = re.compile(r"Current time in UTC\+0: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_CONVERSATION_TS_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$")
_NOTE_DATE_RE = re.compile(r"^-\s*\[(\d{4}-\d{2}-\d{2})\]")  # a dated profile note

class SearchTools:
    def __init__(self, user_id: str = None):
        self.client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        self.perplexity_api_key = os.getenv("PERPLEXITY_API_KEY")
        self.base_path = Path("./data") / str(user_id) # Base path for memory files
        self.user_id = user_id  # Store user_id as instance variable
        self.trace = None  # agents.trace.ToolTrace of the turn, set by ChainOfThoughtAgent

    def _count(self, model: str, usage: dict, cost_usd: float) -> None:
        """Add a paid search to the turn's usage."""
        if self.trace is not None:
            self.trace.add_usage(usage, model=model, cost_usd=cost_usd)

    @property
    def tools_schema(self) -> List[Dict[str, Any]]:
        """Return the schema for all search operation tools"""
        return [
            {
                "name": "memory_search",
                "description": (
                    "Search your long-term memory: past conversation summaries, questions and answers, "
                    "the user's profile and the current transcript. Use it before saying you do not remember "
                    "something. Plain substring search (no regex); separate alternatives with ' | ', e.g. "
                    "'Lisbon | Lisboa', and search in the user's language and in English. Returns a JSON "
                    "array of hits, newest first: source (conversation | profile | transcript), timestamp, "
                    "topic, field and a snippet around the match."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The word or phrase to look for; several alternatives separated by ' | '.",
                        },
                        "case_sensitive": {
                            "type": "boolean",
                            "description": "Match case exactly (default: no)",
                            "default": False
                        },
                        "max_results": {
                            "type": "integer",
                            "description": f"Hits to return, newest first (default {MEMORY_SEARCH_MAX_RESULTS})",
                            "minimum": 1,
                            "maximum": 100,
                            "default": MEMORY_SEARCH_MAX_RESULTS
                        }
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "search_web",
                "description": "Search the web for current information on a topic. Returns relevant search results and summaries.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to find information about. Send just a what you want to find, in natural language, not a url or anything else.",
                        },
                        "search_depth": {
                            "type": "string",
                            "description": "Either 'basic' for quick searches or 'deep' for more thorough research",
                            "enum": ["basic", "deep"]
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of search results to return (default: 5)",
                            "minimum": 1,
                            "maximum": 50
                        },
                        "topic": {
                            "type": "string",
                            "description": "The category of the search. Determines which agents will be used",
                            "enum": ["general", "news"],
                            "default": "general"
                        },
                        "days": {
                            "type": "integer",
                            "description": "Number of days back to include in search results (only for 'news' topic)",
                            "minimum": 1,
                            "default": 3
                        },
                        "time_range": {
                            "type": "string",
                            "description": "Time range for search results",
                            "enum": ["day", "week", "month", "year", "d", "w", "m", "y"]
                        },
                        "include_images": {
                            "type": "boolean",
                            "description": "Include query-related images in response",
                            "default": False
                        },
                        "include_image_descriptions": {
                            "type": "boolean",
                            "description": "Include query-related images and their descriptions",
                            "default": False
                        },
                        "include_raw_content": {
                            "type": "boolean",
                            "description": "Include cleaned and parsed HTML content of each result",
                            "default": False
                        },
                        "include_answer": {
                            "type": "string",
                            "description": "Include AI-generated answer (False/'basic'/'advanced')",
                            "enum": ["basic", "advanced"]
                        },
                        "include_domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of domains to include in search results"
                        },
                        "exclude_domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of domains to exclude from search results"
                        }
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "deep_research",
                "description": (
                    "Research a question on the web with Perplexity: it searches and reads by itself and returns a written "
                    "answer with its sources. Best for complex topics that need several sources; use search_web for a simple "
                    "lookup. A higher effort takes longer (high: minutes) and costs more."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The research question or topic to analyze"
                        },
                        "effort": {
                            "type": "string",
                            "description": "fast (one search, a quick answer), low (a few searches), medium (several rounds of searching and reasoning), high (a thorough report from many sources, minutes and several times the price; only when the user wants that depth)",
                            "enum": list(PERPLEXITY_EFFORTS),
                            "default": PERPLEXITY_EFFORT
                        },
                        "mode": {
                            "type": "string",
                            "description": "Research mode determining depth and focus",
                            "enum": ["concise", "copilot", "academic"],
                            "default": "copilot"
                        },
                        "focus": {
                            "type": "string",
                            "description": "Specific aspect to focus on",
                            "enum": ["writing", "analysis", "math", "coding"],
                            "default": "analysis"
                        }
                    },
                    "required": ["query"]
                }
            }
        ]

    def execute_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> str:
        """Execute a search tool by name with given arguments"""
        if tool_name == "search_web":
            return self.search_web(
                query=tool_args["query"],
                search_depth=tool_args.get("search_depth", "basic"),
                max_results=tool_args.get("max_results", 10),
                topic=tool_args.get("topic", "general"),
                days=tool_args.get("days", 3),
                time_range=tool_args.get("time_range"),
                include_images=tool_args.get("include_images", False),
                include_image_descriptions=tool_args.get("include_image_descriptions", False),
                include_raw_content=tool_args.get("include_raw_content", False),
                include_answer=tool_args.get("include_answer"),
                include_domains=tool_args.get("include_domains"),
                exclude_domains=tool_args.get("exclude_domains")
            )
        elif tool_name == "memory_search":
            return self.memory_search(
                query=tool_args["query"],
                case_sensitive=tool_args.get("case_sensitive", False),
                max_results=tool_args.get("max_results", MEMORY_SEARCH_MAX_RESULTS),
            )
        elif tool_name == "deep_research":
            return self.deep_research(
                query=tool_args["query"],
                effort=perplexity_effort(tool_args),
                mode=tool_args.get("mode", "copilot"),
                focus=tool_args.get("focus", "analysis")
            )
        else:
            return f"Unknown tool: {tool_name}"

    def search_web(
        self,
        query: str,
        search_depth: str = "basic",
        max_results: int = 10,
        topic: str = "general",
        days: int = 3,
        time_range: str = None,
        include_images: bool = False,
        include_image_descriptions: bool = False,
        include_raw_content: bool = False,
        include_answer: Union[bool, str] = False,  # Added include_answer parameter
        include_domains: List[str] = None,
        exclude_domains: List[str] = None
    ) -> str:
        """Search the web using Tavily's API
        
        Args:
            query (str): The search query to execute
            search_depth (str): Either 'basic' or 'advanced' (default: 'basic')
            max_results (int): Maximum number of results (default: 5)
            topic (str): Either 'general' or 'news' (default: 'general')
            days (int): Days back for news search (default: 3, only for news topic)
            time_range (str): Time range filter ('day'/'d', 'week'/'w', 'month'/'m', 'year'/'y')
            include_images (bool): Include query-related images (default: False)
            include_image_descriptions (bool): Add descriptions for images (default: False)
            include_raw_content (bool): Include parsed HTML content (default: False)
            include_answer (Union[bool, str]): Include AI-generated answer (False/'basic'/'advanced')
            include_domains (List[str]): Domains to include (default: None)
            exclude_domains (List[str]): Domains to exclude (default: None)
        """
        try:
            # Prepare API parameters with validation
            params = {
                "query": query,
                "search_depth": search_depth if search_depth in ["basic", "advanced"] else "basic",
                "max_results": min(max(1, max_results), 50),  # Ensure between 1 and 50
                "include_images": include_images,
                "include_image_descriptions": include_image_descriptions,
                "include_raw_content": False ##include_raw_content,
            }

            # Add include_answer if specified
            if include_answer:
                if isinstance(include_answer, str) and include_answer in ["basic", "advanced"]:
                    params["include_answer"] = include_answer
                elif isinstance(include_answer, bool):
                    params["include_answer"] = "basic" if include_answer else False

            # Only add optional parameters if they have valid values
            if topic in ["general", "news"]:
                params["topic"] = topic
                if topic == "news" and days:
                    params["days"] = min(max(1, days), 30)  # Ensure between 1 and 30

            if time_range in ["day", "week", "month", "year", "d", "w", "m", "y"]:
                params["time_range"] = time_range

            if include_domains and isinstance(include_domains, list):
                params["include_domains"] = include_domains

            if exclude_domains and isinstance(exclude_domains, list):
                params["exclude_domains"] = exclude_domains

            # Make API call with validated parameters
            search_result = self.client.search(**params)
            self._count("tavily", {}, TAVILY_USD_PER_CREDIT * (2 if params["search_depth"] == "advanced" else 1))

            # Format the results
            formatted_results = []

            formatted_results.append(f"Search results: (This is just summarize of page content, you must use the download page content tool to read a content of a page in a detailed way!):")
            
            # Add AI answer if present
            if include_answer and "answer" in search_result:
                formatted_results.append(f"AI Answer:\n{search_result['answer']}\n")
            
            # Add search results
            formatted_results.append("Search Results:")
            for result in search_result['results']:
                formatted_result = f"- {result['title']}\n  {result['content']}\n  URL: {result['url']}"
                
                if include_raw_content and 'raw_content' in result:
                    formatted_result += f"\n  Raw Content: {result['raw_content'][:3000]}..."
                
                formatted_results.append(formatted_result)
            
            # Add image results if present
            if include_images and 'images' in search_result:
                formatted_results.append("\nImage Results:")
                for image in search_result['images']:
                    if include_image_descriptions:
                        formatted_results.append(f"- {image['description']}\n  URL: {image['url']}")
                    else:
                        formatted_results.append(f"- URL: {image['url']}")
            
            return "\n\n".join(formatted_results)
        except Exception as e:
            return f"Error performing search: {str(e)}. Parameters sent: {params}"

    def memory_search(self, query: str, case_sensitive: bool = False, max_results: int = MEMORY_SEARCH_MAX_RESULTS) -> str:
        """Substring search over the user's long-term memory, in the bot process.

        Sources under ``data/<uid>/``: the conversation files (summary, topic, question, response),
        ``profile.md`` (one hit per matching entry, field = its section) and the text view of the
        transcripts (user and assistant text blocks only: no context blocks, tool calls, tool
        results or base64 media). ``query`` may hold several alternatives separated by ``" | "``.
        Returns a JSON array of hits ``{source, timestamp, topic, field, snippet}`` newest first,
        at most ``max_results``, or a "No matches ..." sentence.
        """
        terms = [t for t in (s.strip() for s in _ALTERNATIVES_RE.split(query or "")) if t]
        if not terms:
            return "Error: memory_search needs a word or phrase to look for."
        try:
            max_results = max(1, min(int(max_results or MEMORY_SEARCH_MAX_RESULTS), 100))
        except (TypeError, ValueError):
            max_results = MEMORY_SEARCH_MAX_RESULTS
        flags = 0 if case_sensitive else re.IGNORECASE
        pattern = re.compile("|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)), flags)
        try:
            hits = self._conversation_hits(pattern) + self._profile_hits(pattern) + self._transcript_hits(pattern)
        except Exception as e:  # noqa: BLE001 - a tool result, never an exception for the turn
            return f"Error performing memory search: {e}"
        if not hits:
            return f"No matches for {' | '.join(terms)} in your memory (conversations, profile, transcript)."
        hits.sort(key=lambda h: h["timestamp"], reverse=True)
        return json.dumps(hits[:max_results], ensure_ascii=False)

    # ---- memory_search internals ----------------------------------------------
    @staticmethod
    def _snippet(text: str, match: re.Match) -> str:
        start, end = max(0, match.start() - MEMORY_SEARCH_SNIPPET), min(len(text), match.end() + MEMORY_SEARCH_SNIPPET)
        return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")

    def _hit(self, pattern: re.Pattern, text, source: str, timestamp: str, topic: str, field: str) -> dict | None:
        text = " ".join(str(text or "").split())
        match = pattern.search(text) if text else None
        if not match:
            return None
        return {"source": source, "timestamp": timestamp, "topic": topic, "field": field, "snippet": self._snippet(text, match)}

    @staticmethod
    def _conversation_timestamp(data: dict, path: Path) -> str:
        raw = str(data.get("timestamp") or "")
        m = _CONVERSATION_TS_RE.match(raw) or _CONVERSATION_TS_RE.match("_".join(path.stem.split("_")[1:3]))
        if m:
            y, mo, d, h, mi, s = m.groups()
            return f"{y}-{mo}-{d} {h}:{mi}:{s}"
        return raw

    def _conversation_hits(self, pattern: re.Pattern) -> list[dict]:
        hits: list[dict] = []
        # never through a link: data/<uid> is the sandbox's workspace (see agents.paths.regular_files)
        for path, raw in regular_files(self.base_path / "conversations", "conversation_*.json"):
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            timestamp = self._conversation_timestamp(data, path)
            topic = str(data.get("topic") or "general")
            for field in ("summary", "topic", "question", "response"):
                hit = self._hit(pattern, data.get(field), "conversation", timestamp, topic, field)
                if hit:
                    hits.append(hit)
        return hits

    def _profile_hits(self, pattern: re.Pattern) -> list[dict]:
        from bot.profile import read_regular_text  # never follows a link the sandbox planted

        path = self.base_path / "profile.md"
        try:
            text = read_regular_text(path)
            if not text:
                return []
            modified = datetime.fromtimestamp(path.lstat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        except (OSError, UnicodeDecodeError):
            return []
        hits: list[dict] = []
        section = "About"
        for line in text.splitlines():
            if line.startswith("## "):
                section = line[3:].strip() or section
                continue
            dated = _NOTE_DATE_RE.match(line)
            hit = self._hit(pattern, line, "profile", f"{dated.group(1)} 00:00:00" if dated else modified, "profile", section)
            if hit:
                hits.append(hit)
        return hits

    def _transcript_hits(self, pattern: re.Pattern) -> list[dict]:
        hits: list[dict] = []
        for path, raw in regular_files(self.base_path / "transcripts", "*transcript.json"):  # links skipped
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
                continue
            topic = "current conversation" if path.name == "transcript.json" else path.name.replace("_transcript.json", "").replace("_", " ")
            # Messages before the first context block are the OLDEST content (the summary prune
            # leaves on top, a transcript seeded from dialog_history.json): the file's creation time,
            # or nothing (sorted last), never its last update. A turn's own context block carries its time.
            timestamp = str(data.get("created") or "")[:19].replace("T", " ")
            for message in data["messages"]:
                if not isinstance(message, dict) or message.get("role") not in ("user", "assistant") or is_tool_result_message(message):
                    continue  # tool results and the bot's system notices are not the conversation
                content = message.get("content")
                if message.get("role") == "user" and isinstance(content, list):
                    for block in content:
                        if is_context_block(block):
                            m = _CONTEXT_TIME_RE.search(block["text"])
                            if m:
                                timestamp = m.group(1)
                field = "user" if message.get("role") == "user" else "assistant"
                hit = self._hit(pattern, message_text(message), "transcript", timestamp, topic, field)
                if hit:
                    hits.append(hit)
        return hits

    def deep_research(self, query: str, effort: str = PERPLEXITY_EFFORT, mode: str = "copilot", focus: str = "analysis") -> str:
        """One research run on Perplexity's Agent API: the sources, then the answer (a long result is cut at
        its end, and an answer without its sources is worth less than one without its last lines)."""
        question = "\n\n".join(filter(None, (query, RESEARCH_MODES.get(mode), RESEARCH_FOCUS.get(focus))))
        name = f"perplexity/{effort}"
        with paid_request():
            try:
                result = perplexity.run(self.perplexity_api_key, effort, question)
            except perplexity.PerplexityError as e:
                if e.billed:
                    self._count(name, {}, PERPLEXITY_HOLD_USD[effort])
                return f"Error performing deep research: {e}"
            cost, usage = perplexity.cost_usd(result), result.get("usage")
            if cost is None and (result.get("status") != "failed" or result.get("given_up")):
                cost = PERPLEXITY_HOLD_USD[effort]  # it worked and does not say for how much
            if cost is not None:
                self._count(name, usage if isinstance(usage, dict) else {}, cost)
        text, problem = perplexity.answer(result), perplexity.failure(result)
        if not text:
            return f"Error performing deep research: {problem or 'the answer is empty'}"
        parts = [f"Research by Perplexity (effort: {effort})"]
        if problem:
            parts.append(f"Note: the answer is not complete: {problem}")
        pages = perplexity.sources(result, text)
        parts.append("Sources:\n" + "\n".join(pages) if pages else
                     "Note: Perplexity named no sources for this answer, so markers such as [web:1] in it lead nowhere.")
        parts.append("Answer:\n" + text)
        return "\n\n".join(parts)
