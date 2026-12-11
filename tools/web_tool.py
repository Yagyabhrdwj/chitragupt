import logging
import json
import httpx
from typing import Dict, Any, Optional
from tools.registry import BaseTool
from security.permissions import PermissionLevel

logger = logging.getLogger("chitragupt.web_tool")


class WebTools:
    async def http_request(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        json_body: Optional[str] = None,
        timeout: int = 15
    ) -> str:
        """Sends an HTTP GET or POST request to a given URL."""
        method = method.upper()
        parsed_body = None
        if json_body:
            try:
                parsed_body = json.loads(json_body)
            except Exception:
                pass

        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                if method == "GET":
                    resp = await client.get(url, headers=headers)
                elif method == "POST":
                    resp = await client.post(url, headers=headers, json=parsed_body)
                else:
                    return f"Error: Unsupported HTTP method '{method}'"

                content = resp.text
                if len(content) > 6000:
                    content = content[:6000] + f"\n... [Response truncated at 6000 characters. Status: {resp.status_code}]"
                return f"Status: {resp.status_code}\n\n{content}"
        except Exception as e:
            return f"Error during HTTP request to '{url}': {e}"

    async def web_search(self, query: str, max_results: int = 5) -> str:
        """Searches DuckDuckGo Instant Answers for a given query."""
        url = "https://api.duckduckgo.com/"
        params = {
            "q": query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1"
        }
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(url, params=params)
                if resp.status_code != 200:
                    return f"Search error (status {resp.status_code})"
                data = resp.json()

                results = []
                abstract = data.get("AbstractText")
                if abstract:
                    results.append(f"Summary: {abstract}\nSource: {data.get('AbstractURL')}")

                for topic in data.get("RelatedTopics", [])[:max_results]:
                    if "Text" in topic:
                        results.append(f"- {topic['Text']}\n  URL: {topic.get('FirstURL', '')}")

                if not results:
                    return f"No immediate instant results found for '{query}'. Try http_request to direct documentation."
                return "\n\n".join(results)
        except Exception as e:
            return f"Error executing web search: {e}"


def register_web_tools(registry):
    wt = WebTools()
    registry.register(BaseTool(
        name="http_request",
        description="Sends an HTTP request (GET or POST) to retrieve content or call a REST API.",
        func=wt.http_request,
        permission_level=PermissionLevel.SAFE
    ))
    registry.register(BaseTool(
        name="web_search",
        description="Searches for information on the web.",
        func=wt.web_search,
        permission_level=PermissionLevel.SAFE
    ))

