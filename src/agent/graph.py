"""Define a simple chatbot agent.

This agent now uses Groq LLMs instead of a placeholder model.
"""

import os
from typing import Any
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph
from langgraph.types import Command

from agent.configuration import Configuration
from agent.state import State



def get_model(configuration: Configuration) -> ChatGroq:
    """Return a ChatGroq model instance using the configured model name."""
    return ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model=configuration.model,  # configurable (e.g., llama-3.1-70b-versatile)
    )


async def chatbot(state: State, config: RunnableConfig) -> Command:
    """Main chatbot node."""
    configuration = Configuration.from_runnable_config(config)
    model = get_model(configuration)

    response = await model.ainvoke(state.messages)

    route = "generate_title" if len(state.messages) <= 1 else []

    return Command(update={"messages": response}, goto=route)


class Title(BaseModel):
    """Generate a concise, fitting title for this conversation."""

    title: str
    description: str


async def generate_title(state: State, config: RunnableConfig) -> dict[str, Any]:
    """Generate a concise, fitting title for this conversation."""
    configuration = Configuration.from_runnable_config(config)
    model = get_model(configuration)

    response = await model.with_structured_output(Title).ainvoke(
        [
            {
                "role": "system",
                "content": "Generate a distinct, concise, fitting title for this conversation.",
            },
            *state.messages[:-1],
        ]
    )

    return {"title": response.title, "description": response.description}


# Define a new graph
builder = (
    StateGraph(State, config_schema=Configuration)
    .add_node(chatbot)
    .add_node(generate_title)
    .add_edge("__start__", "chatbot")
)
graph = builder.compile()
graph.name = "My Chatbot"  # This defines the custom name in LangSmith
