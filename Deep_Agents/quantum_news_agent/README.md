# Agente de notícias de computação quântica

Agente construído com LangGraph que busca notícias publicadas nas últimas 24 horas via Google News RSS, gera resumos em português usando um LLM compatível com a API de Chat Completions e salva título, resumo e link em um arquivo `.txt`.

## Configuração

Use Python 3.11+ e instale as dependências:

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

Defina `MOONSHOT_API_KEY` no `.env` para usar Kimi (preferencial). Se ela não existir, o agente usa `OPENAI_API_KEY` como fallback. Nunca coloque chaves no código ou no repositório.

## Execução

```bash
python main.py
```

O caminho de saída pode ser alterado com `OUTPUT_FILE`; a quantidade máxima de notícias, com `NEWS_LIMIT`.

O fluxo do grafo é:

`fetch_news -> summarize_news -> save_report`
