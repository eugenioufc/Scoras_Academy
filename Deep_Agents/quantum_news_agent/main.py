from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph


load_dotenv()

DEFAULT_OUTPUT = "noticias_computacao_quantica.txt"
RSS_QUERIES = (
    "quantum computing when:1d",
    "quantum computer when:1d",
    "quantum technology when:1d",
)


class NewsItem(TypedDict):
    title: str
    link: str
    description: str
    published: str
    source: str


class SummaryItem(TypedDict):
    title: str
    summary: str
    link: str
    published: str
    source: str


class AgentState(TypedDict, total=False):
    news: list[NewsItem]
    summaries: list[SummaryItem]
    output_path: str


def _text(element: ET.Element | None) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _clean_html(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", value)).strip()


def fetch_news(_: AgentState) -> dict[str, list[NewsItem]]:
    """Collect recent quantum-computing news from Google News RSS."""
    items: list[NewsItem] = []
    seen_links: set[str] = set()

    rss_urls: list[str] = []
    for query in RSS_QUERIES:
        rss_urls.extend(
            [
                "https://news.google.com/rss/search?"
                + urllib.parse.urlencode(
                    {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
                ),
                "https://www.bing.com/news/search?"
                + urllib.parse.urlencode({"q": query, "format": "rss"}),
            ]
        )

    for url in rss_urls:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; quantum-news-agent/1.0)"},
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                root = ET.fromstring(response.read())
        except (OSError, ET.ParseError):
            continue

        for element in root.findall("./channel/item"):
            link = _text(element.find("link"))
            title = _text(element.find("title"))
            if not link or not title or link in seen_links:
                continue
            seen_links.add(link)
            source = _text(element.find("source")) or "Google News"
            items.append(
                {
                    "title": title,
                    "link": link,
                    "description": _clean_html(_text(element.find("description"))),
                    "published": _text(element.find("pubDate")),
                    "source": source,
                }
            )

    return {"news": items[: int(os.getenv("NEWS_LIMIT", "10"))]}


def _llm_candidates() -> list[tuple[str, str, str]]:
    """Return compatible providers in preference order."""
    candidates: list[tuple[str, str, str]] = []
    kimi_key = os.getenv("MOONSHOT_API_KEY") or os.getenv("KIMI_API_KEY")
    if kimi_key:
        candidates.append(
            (
                kimi_key,
                os.getenv("MOONSHOT_BASE_URL", "https://api.moonshot.ai/v1"),
                os.getenv("KIMI_MODEL", "kimi-k2.5"),
            )
        )
    if os.getenv("OPENAI_API_KEY"):
        candidates.append(
            (
                os.environ["OPENAI_API_KEY"],
                os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                os.getenv("OPENAI_MODEL", "gpt-4o"),
            )
        )
    if not candidates:
        raise RuntimeError(
            "Nenhuma chave compatível encontrada. Defina MOONSHOT_API_KEY (preferencial) "
            "ou OPENAI_API_KEY."
        )
    return candidates


def _extract_json(content: str) -> list[dict[str, Any]]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
    parsed = json.loads(content)
    if not isinstance(parsed, list):
        raise ValueError("A resposta do modelo não é uma lista JSON.")
    return parsed


def summarize_news(state: AgentState) -> dict[str, list[SummaryItem]]:
    if not state.get("news"):
        return {"summaries": []}

    articles = json.dumps(state["news"], ensure_ascii=False)
    prompt = (
        "Você é um editor de notícias de computação quântica. "
        "Resuma cada notícia fornecida, sem inventar informações. "
        "Responda SOMENTE com um array JSON, mantendo a mesma ordem, com objetos "
        "contendo exatamente as chaves title, summary, link, published e source. "
        "O campo summary deve ter 2 ou 3 frases em português, claras e factuais.\n\n"
        f"Notícias:\n{articles}"
    )
    payload = {
        "model": "",
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "Responda apenas JSON válido."},
            {"role": "user", "content": prompt},
        ],
    }
    last_error: Exception | None = None
    for api_key, base_url, model in _llm_candidates():
        is_openai = model.startswith("openai:")
        payload["model"] = model.removeprefix("openai:")
        if is_openai:
            payload.pop("temperature", None)
            payload["reasoning_effort"] = os.getenv("OPENAI_REASONING_EFFORT", "medium")
        else:
            payload["temperature"] = 0.2
            payload.pop("reasoning_effort", None)
        request = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "quantum-news-agent/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.loads(response.read())
            content = result["choices"][0]["message"]["content"]
            break
        except (urllib.error.HTTPError, urllib.error.URLError, KeyError) as error:
            last_error = error
    else:
        raise RuntimeError("Todas as APIs de LLM disponíveis falharam.") from last_error

    summaries = _extract_json(content)
    if len(summaries) != len(state["news"]):
        raise ValueError("O modelo retornou uma quantidade diferente de resumos.")

    normalized: list[SummaryItem] = []
    for original, summary in zip(state["news"], summaries):
        normalized.append(
            {
                "title": str(summary.get("title") or original["title"]),
                "summary": str(summary.get("summary") or original["description"]),
                "link": original["link"],
                "published": original["published"],
                "source": original["source"],
            }
        )
    return {"summaries": normalized}


def save_report(state: AgentState) -> dict[str, str]:
    output_path = Path(state.get("output_path", DEFAULT_OUTPUT))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    lines = [
        f"NOTÍCIAS DE COMPUTAÇÃO QUÂNTICA — {today}",
        "=" * 64,
        "",
    ]
    summaries = state.get("summaries", [])
    if not summaries:
        lines.append("Nenhuma notícia encontrada nas últimas 24 horas.")
    else:
        for index, item in enumerate(summaries, start=1):
            lines.extend(
                [
                    f"{index}. {item['title']}",
                    f"Fonte: {item['source']} | Publicado: {item['published']}",
                    f"Resumo: {item['summary']}",
                    f"Link: {item['link']}",
                    "",
                ]
            )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return {"output_path": str(output_path)}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("fetch_news", fetch_news)
    graph.add_node("summarize_news", summarize_news)
    graph.add_node("save_report", save_report)
    graph.add_edge(START, "fetch_news")
    graph.add_edge("fetch_news", "summarize_news")
    graph.add_edge("summarize_news", "save_report")
    graph.add_edge("save_report", END)
    return graph.compile()


def main() -> None:
    output_path = os.getenv("OUTPUT_FILE", DEFAULT_OUTPUT)
    result = build_graph().invoke({"output_path": output_path})
    print(f"Relatório salvo em: {result['output_path']}")
    print(f"Notícias processadas: {len(result.get('summaries', []))}")


if __name__ == "__main__":
    main()
