"""
Shared utilities for the drawing agent.
This module provides helper functions for interacting with LLMs via Ollama,
generating various types of charts using matplotlib, and managing image files.
"""

from __future__ import annotations

import glob
from pathlib import Path
import uuid

import matplotlib.pyplot as plt
from langchain_openai import ChatOpenAI

CHART_GLOB = "chart_*.png"
DEFAULT_MODEL = "gemma4:e2b"
OLLAMA_BASE_URL = "http://localhost:11434/v1"


def build_local_chat_model(model_name: str = DEFAULT_MODEL) -> ChatOpenAI:
    """
    Initializes a ChatOpenAI model configured to use a local Ollama instance.
    """
    return ChatOpenAI(
        model=model_name,
        base_url=OLLAMA_BASE_URL,
        api_key="ollama",
        temperature=0,
    )


def create_bar_chart(title: str, categories: list[str], values: list[float]) -> str:
    """
    Creates a bar chart using matplotlib and saves it to a unique file.
    :param title: The title of the chart.
    :param categories: X-axis labels.
    :param values: Y-axis numerical values.
    :return: The relative path to the saved PNG image.
    """
    filename = _next_chart_filename()
    plt.figure(figsize=(6, 4))
    plt.bar(categories, values, color="skyblue")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    return filename


def create_pie_chart(title: str, labels: list[str], values: list[float]) -> str:
    """
    Creates a pie chart showing proportional distribution of data.
    :param title: The title of the chart.
    :param labels: Labels for each slice.
    :param values: Numerical values for each slice.
    :return: The relative path to the saved PNG image.
    """
    filename = _next_chart_filename()
    plt.figure(figsize=(5, 5))
    plt.pie(values, labels=labels, autopct="%1.1f%%", startangle=140)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    return filename


def create_line_chart(title: str, x_values: list[str], y_values: list[float]) -> str:
    """
    Creates a line chart to visualize trends over time or sequence.
    :param title: The title of the chart.
    :param x_values: Values for the X-axis (usually time or sequence).
    :param y_values: Numerical values for the Y-axis.
    :return: The relative path to the saved PNG image.
    """
    filename = _next_chart_filename()
    plt.figure(figsize=(6, 4))
    plt.plot(x_values, y_values, marker="o", linestyle="-", color="b")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    return filename


def chart_image_snapshot() -> set[str]:
    return set(glob.glob(CHART_GLOB))


def newest_chart_image(before: set[str]) -> str | None:
    new_images = [Path(path) for path in chart_image_snapshot() - before]
    if not new_images:
        return None
    new_images.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return str(new_images[0])


def message_content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue

            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)

        return "\n".join(part for part in parts if part)

    return str(content)


def _next_chart_filename() -> str:
    return f"chart_{uuid.uuid4().hex[:6]}.png"