"""OpenRouter integration for grounded answers about the sales dataset."""

from __future__ import annotations

import json
import logging
import os
import unicodedata
from datetime import date, datetime
from decimal import Decimal
from importlib import import_module
from typing import Any, Callable

import pandas as pd
import requests
from dotenv import load_dotenv

try:
    OpenRouter: Any = getattr(import_module("openrouter"), "OpenRouter")
except (ImportError, AttributeError):
    OpenRouter = None

from src.metrics import (
    average_ticket_value,
    cancellation_rate,
    completed_orders,
    monthly_revenue,
    products_sold,
    total_orders,
    total_revenue,
    unique_clients,
)

DEFAULT_MODEL = "openrouter/free"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOOL_ROUNDS = 3
LOGGER = logging.getLogger(__name__)


def _normalize_text(value: str) -> str:
    return (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", errors="ignore")
        .decode("ascii")
        .casefold()
    )

TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "sales_summary",
            "description": "Retorna as métricas calculadas do conjunto de vendas.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "monthly_revenue",
            "description": "Retorna a receita dos pedidos concluídos agrupada por mês.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancellation_rate",
            "description": "Calcula a percentagem de pedidos cancelados.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _json_default(value: object) -> str:
    """Serialize Decimal, pandas dates, and NumPy scalar values as JSON strings."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if type(value).__module__.startswith("numpy"):
        scalar_value = getattr(value, "item", None)
        if callable(scalar_value):
            return str(scalar_value())
    raise TypeError(f"Tipo não serializável em JSON: {type(value).__name__}")


def build_data_context(df: pd.DataFrame) -> dict[str, object]:
    """Compute a deterministic metric snapshot from the currently filtered rows."""
    revenue_by_month = monthly_revenue(df).to_dict(orient="records")
    return {
        "categories": sorted(df["category"].dropna().astype(str).unique().tolist())
        if "category" in df.columns
        else [],
        "completed_orders": len(completed_orders(df)),
        "total_revenue": float(total_revenue(df)),
        "total_orders": total_orders(df),
        "products_sold": products_sold(df),
        "unique_clients": unique_clients(df),
        "average_ticket_value": float(average_ticket_value(df)),
        "cancellation_rate": cancellation_rate(df),
        "monthly_revenue": revenue_by_month,
    }


def build_prompt(question: str, data_context: dict[str, object]) -> str:
    """Build a Brazilian Portuguese prompt constrained to calculated metrics."""
    serialized_context = json.dumps(data_context, ensure_ascii=False, default=_json_default)
    return (
        "Atue como um assistente de dados de vendas. Responda em português do Brasil, de forma "
        "clara, sem inventar dados e usando apenas os dados calculados no contexto. Se não for "
        "possível responder com base nos dados fornecidos, informe isso claramente.\n\n"
        f"Contexto de dados calculados: {serialized_context}\n\nPergunta: {question}"
    )


def _http_error_message(status_code: int) -> str:
    if status_code == 401:
        return "A chave da API do OpenRouter é inválida ou não foi autorizada (HTTP 401)."
    if status_code == 402:
        return "O OpenRouter recusou o pedido por créditos, saldo ou disponibilidade do modelo (HTTP 402)."
    if status_code == 429:
        return "Limite de pedidos do OpenRouter atingido (HTTP 429). Aguarda e tenta novamente."
    return f"O OpenRouter devolveu um erro HTTP {status_code}."


def _response_field(response: object, name: str, default: object = None) -> object:
    if isinstance(response, dict):
        return response.get(name, default)
    return getattr(response, name, default)


def _sales_summary_tool(df: pd.DataFrame) -> dict[str, object]:
    completed = completed_orders(df)
    return {
        "total_revenue": float(total_revenue(df)),
        "total_orders": total_orders(df),
        "completed_orders": len(completed),
        "average_ticket_value": float(average_ticket_value(df)),
        "unique_clients": unique_clients(df),
        "cancellation_rate": cancellation_rate(df),
        "products_sold": products_sold(df),
    }


def _monthly_revenue_tool(df: pd.DataFrame) -> dict[str, object]:
    return {"monthly_revenue": monthly_revenue(df).to_dict(orient="records")}


def _cancellation_rate_tool(df: pd.DataFrame) -> dict[str, object]:
    return {"cancellation_rate": cancellation_rate(df)}


_TOOL_DISPATCH: dict[str, Callable[[pd.DataFrame], dict[str, object]]] = {
    "sales_summary": _sales_summary_tool,
    "monthly_revenue": _monthly_revenue_tool,
    "cancellation_rate": _cancellation_rate_tool,
}


def execute_tool(name: str, df: pd.DataFrame) -> dict[str, object]:
    handler = _TOOL_DISPATCH.get(name)
    if handler is None:
        return {"error": f"Ferramenta desconhecida: {name}"}
    result = handler(df)
    serialized_result: object = json.loads(
        json.dumps(result, ensure_ascii=False, default=_json_default, allow_nan=False)
    )
    if isinstance(serialized_result, dict):
        return {str(key): value for key, value in serialized_result.items()}
    return {"error": f"Resultado inválido para a ferramenta: {name}"}


def _tool_calls(message: object) -> list[object]:
    calls = _response_field(message, "tool_calls", [])
    return list(calls) if isinstance(calls, (list, tuple)) else []


def _assistant_message(message: object, calls: list[object]) -> dict[str, object]:
    normalized_calls = []
    for call in calls:
        function = _response_field(call, "function", {})
        normalized_calls.append(
            {
                "id": _response_field(call, "id", ""),
                "type": "function",
                "function": {
                    "name": _response_field(function, "name", ""),
                    "arguments": _response_field(function, "arguments", "{}"),
                },
            }
        )
    return {
        "role": "assistant",
        "content": _response_field(message, "content"),
        "tool_calls": normalized_calls,
    }


def run_agent(
    question: str,
    df: pd.DataFrame,
    client: object | None = None,
) -> str:
    """Run the sales assistant's bounded tool-calling conversation."""
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return "Defina OPENROUTER_API_KEY para conversar com os dados."
    model = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    data_context = build_data_context(df)
    messages: list[dict[str, object]] = [
        {
            "role": "system",
            "content": (
                "Responda em português do Brasil, sem inventar dados. "
                "Use as ferramentas quando precisar de dados; elas são a única fonte permitida. "
                "Use também o contexto calculado abaixo como fonte determinística.\n"
                "Respeite estritamente a categoria explicitada na pergunta. Não misture categorias "
                "nem use a categoria selecionada na interface quando ela contradizer a pergunta.\n"
                f"Contexto: {json.dumps(data_context, ensure_ascii=False, default=_json_default)}"
            ),
        },
        {"role": "user", "content": question},
    ]
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            if client is not None and OpenRouter is not None:
                response = _send_with_sdk(client, messages, model)
            else:
                response = _send_with_requests(messages, api_key, model)
            choices = _response_field(response, "choices", [])
            if not isinstance(choices, (list, tuple)) or not choices:
                return "O modelo não retornou uma resposta válida."
            message = _response_field(choices[0], "message")
            if message is None:
                return "O modelo não retornou uma resposta válida."
            tool_calls = _tool_calls(message)
            if not tool_calls:
                content = _response_field(message, "content")
                return (
                    content
                    if isinstance(content, str)
                    else "O modelo não retornou uma resposta válida."
                )

            messages.append(_assistant_message(message, tool_calls))
            for tool_call in tool_calls:
                function = _response_field(tool_call, "function", {})
                name = _response_field(function, "name", "")
                if not isinstance(name, str):
                    name = ""
                raw_arguments = _response_field(function, "arguments", "{}")
                try:
                    args = (
                        json.loads(raw_arguments)
                        if isinstance(raw_arguments, str)
                        else raw_arguments
                    )
                except json.JSONDecodeError:
                    result: dict[str, object] = {
                        "error": "Argumentos inválidos para a ferramenta."
                    }
                else:
                    if not isinstance(args, dict):
                        result = {"error": "Argumentos inválidos para a ferramenta."}
                    else:
                        result = execute_tool(name, df)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": _response_field(tool_call, "id", ""),
                        "content": json.dumps(
                            result,
                            ensure_ascii=False,
                            default=_json_default,
                            allow_nan=False,
                        ),
                    }
                )
        return (
            "O limite de rondas de ferramentas foi atingido sem uma resposta final. "
            "Tente reformular a pergunta."
        )
    except Exception as error:
        status_code = _error_status_code(error)
        LOGGER.error(
            "OpenRouter request failed (status=%s, error=%s)",
            status_code,
            type(error).__name__,
        )
        if status_code == 429:
            fallback = _deterministic_answer(question, df)
            if fallback:
                return (
                    fallback
                    + "\n\nNota: o modelo está temporariamente limitado pelo OpenRouter "
                    "(HTTP 429); esta resposta usa os cálculos locais disponíveis."
                )
        return _error_message(error)


def _deterministic_answer(question: str, df: pd.DataFrame) -> str | None:
    """Answer common metric questions when the remote model is temporarily limited."""
    normalized = question.casefold()
    context = build_data_context(df)
    category_label = ""
    mentioned_category_name: str | None = None
    if "category" in df.columns:
        categories = df["category"].dropna().astype(str).unique().tolist()
        mentioned_category = next(
            (name for name in categories if _normalize_text(str(name)) in _normalize_text(normalized)),
            None,
        )
        if mentioned_category is not None:
            mentioned_category_name = str(mentioned_category)
            category_label = f" na categoria {mentioned_category}"

    if any(term in normalized for term in ("cancelament", "cancelados", "canceladas")):
        return f"A taxa de cancelamento é de {context['cancellation_rate']:.1f}%{category_label}."
    if any(term in normalized for term in ("ticket", "valor médio", "media por pedido")):
        value = f"{float(context['average_ticket_value']):,.2f}"
        value = value.replace(",", "X").replace(".", ",").replace("X", ".")
        return f"O ticket médio dos pedidos concluídos é de R$ {value}."
    if any(term in normalized for term in ("cliente", "clientes")):
        return f"Há {context['unique_clients']} clientes únicos com pedidos concluídos."
    if any(term in normalized for term in ("produto", "unidade", "vendido")):
        return f"Foram vendidos {context['products_sold']} produtos em pedidos concluídos."
    if any(term in normalized for term in ("pedido", "pedidos")):
        return f"Existem {context['total_orders']} pedidos concluídos no recorte."
    if any(term in normalized for term in ("receita", "faturamento", "quanto vendeu")):
        value = f"{float(context['total_revenue']):,.2f}"
        value = value.replace(",", "X").replace(".", ",").replace("X", ".")
        if mentioned_category_name is not None:
            return f"A receita total da categoria {mentioned_category_name} é de R$ {value}."
        return f"A receita total dos pedidos concluídos é de R$ {value}{category_label}."
    if "mês" in normalized or "mes" in normalized or "mensal" in normalized:
        rows = context["monthly_revenue"]
        if not isinstance(rows, list) or not rows:
            return "Não há receita mensal para pedidos concluídos no recorte selecionado."
        parts = []
        for row in rows:
            value = f"{float(row['receita']):,.2f}"
            value = value.replace(",", "X").replace(".", ",").replace("X", ".")
            parts.append(f"{row['mes']}: R$ {value}")
        return "Receita mensal dos pedidos concluídos:\n- " + "\n- ".join(parts)
    return None


def _send_with_requests(
    messages: list[dict[str, object]],
    api_key: str,
    model: str,
) -> object:
    response = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
        },
        timeout=45,
    )
    if response.status_code >= 400:
        raise requests.HTTPError(
            f"OpenRouter HTTP {response.status_code}",
            response=response,
        )
    return response.json()


def _send_with_sdk(
    client: object,
    messages: list[dict[str, object]],
    model: str,
) -> object:
    chat = getattr(client, "chat")
    send = getattr(chat, "send")
    return send(
        model=model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        stream=False,
    )


def _error_status_code(error: Exception) -> int | None:
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code is None:
        status_code = getattr(error, "status_code", None)
    return status_code if isinstance(status_code, int) else None


def _error_message(error: Exception) -> str:
    status_code = _error_status_code(error)
    if status_code is not None:
        return _http_error_message(status_code)
    if isinstance(error, requests.Timeout) or "timeout" in type(error).__name__.lower():
        return "A consulta ao OpenRouter excedeu o tempo limite. Tente novamente."
    if isinstance(error, requests.RequestException) or type(error).__module__.startswith("httpx"):
        return "Não foi possível ligar ao OpenRouter. Verifica a rede e tenta novamente."
    return "Ocorreu uma falha ao consultar o OpenRouter. Tenta novamente."


def ask_openrouter(question: str, df: pd.DataFrame) -> str:
    """Backward-compatible entry point for the Streamlit application."""
    return run_agent(question, df)


class LLMError(RuntimeError):
    """Kept for compatibility with the current Streamlit app."""


def ask_sales_assistant(
    question: str,
    sales: pd.DataFrame,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Backward-compatible entry point used by the Streamlit conversation tab."""
    _ = history
    return ask_openrouter(question, sales)
