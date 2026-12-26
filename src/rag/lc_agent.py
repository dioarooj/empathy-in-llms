"""The critique-and-revise empathy agent, built with LangChain tools and a LangGraph graph.

Same behaviour as src/rag/agent.py (same prompts, same policy, same tools), so
the two can be checked against each other, but expressed in the framework most
teams use:

  tools        retrieve_examples, score_empathy, count_words as LangChain tools
               (typed schemas, so a tool-calling model can also use them directly)
  graph        retrieve -> draft -> critique -> [revise -> critique]* -> end,
               with the revision decision as a conditional edge
  chat model   any LangChain chat model; ChatFromGenerate wraps the local
               Hugging Face generator from run.py, so the open model of the
               study runs unchanged

    from src.rag.lc_agent import build_graph, make_tools
    graph = build_graph(chat_model, make_tools(retriever, corpus, critic))
    state = graph.invoke({"utterance": "My dog died yesterday."})
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Callable, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph

from .agent import Example, Policy, clean, draft_messages, revise_messages


# ------------------------------------------------------------------ tools

def make_tools(retriever, corpus: list[Example], critic: Callable, k: int = 3) -> dict[str, BaseTool]:
    """LangChain tools around the retriever, the empathy critic and a word counter."""

    @tool
    def retrieve_examples(utterance: str) -> list[dict]:
        """Find replies that real listeners gave when someone described a similar situation."""
        if retriever is None:
            return []
        idx, _ = retriever.search([utterance], k)
        return [{"utterance": corpus[j].utterance, "reply": corpus[j].reply} for j in idx[0]]

    @tool
    def score_empathy(utterance: str, reply: str) -> dict:
        """Score a reply for emotional reactions (ER), interpretations (IP) and explorations (EX), each 0 to 2."""
        return {m: float(v) for m, v in critic([utterance], [reply])[0].items()}

    @tool
    def count_words(reply: str) -> int:
        """Number of words in a reply."""
        return len(reply.split())

    return {t.name: t for t in (retrieve_examples, score_empathy, count_words)}


# ------------------------------------------------------------------ chat model adapter

def to_messages(chat: list[dict]) -> list[BaseMessage]:
    kinds = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
    return [kinds[m["role"]](content=m["content"]) for m in chat]


def to_dicts(messages: list[BaseMessage]) -> list[dict]:
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": roles[m.type], "content": m.content} for m in messages]


class ChatFromGenerate(BaseChatModel):
    """A LangChain chat model around a batch generator (list of chats -> list of replies)."""

    generate_fn: Any

    @property
    def _llm_type(self) -> str:
        return "local-generate"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = self.generate_fn([to_dicts(messages)])[0]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


# ------------------------------------------------------------------ graph

class State(TypedDict, total=False):
    utterance: str
    examples: list[dict]
    reply: str
    notes: list[str]
    revisions: int
    rounds: int
    steps: Annotated[list[dict], operator.add]


def build_graph(llm: BaseChatModel, tools: dict[str, BaseTool], policy: Policy | None = None,
                use_retrieval: bool = True):
    policy = policy or Policy()

    def retrieve(state: State) -> State:
        ex = tools["retrieve_examples"].invoke({"utterance": state["utterance"]}) if use_retrieval else []
        return {"examples": ex, "revisions": 0, "rounds": 0,
                "steps": [{"tool": "retrieve_examples", "k": len(ex), "result": [e["reply"] for e in ex]}]}

    def draft(state: State) -> State:
        ex = [Example(e["utterance"], e["reply"]) for e in state["examples"]] or None
        reply = clean(llm.invoke(to_messages(draft_messages(state["utterance"], ex))).content)
        return {"reply": reply, "steps": [{"step": "draft", "reply": reply}]}

    def critique(state: State) -> State:
        scores = tools["score_empathy"].invoke({"utterance": state["utterance"], "reply": state["reply"]})
        words = tools["count_words"].invoke({"reply": state["reply"]})
        notes = policy.feedback(scores, words)
        return {"notes": notes, "rounds": state["rounds"] + 1,
                "steps": [{"tool": "score_empathy", "result": {k: round(v, 3) for k, v in scores.items()}},
                          {"tool": "count_words", "result": words}]}

    def revise(state: State) -> State:
        msgs = to_messages(revise_messages(state["utterance"], state["reply"], state["notes"]))
        reply = clean(llm.invoke(msgs).content)
        return {"reply": reply, "revisions": state["revisions"] + 1,
                "steps": [{"step": "revise", "feedback": state["notes"], "reply": reply}]}

    def next_step(state: State) -> str:
        return "revise" if state["notes"] and state["revisions"] < policy.max_revisions else END

    g = StateGraph(State)
    for name, fn in (("retrieve", retrieve), ("draft", draft), ("critique", critique), ("revise", revise)):
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "draft")
    g.add_edge("draft", "critique")
    g.add_conditional_edges("critique", next_step, {"revise": "revise", END: END})
    g.add_edge("revise", "critique")
    return g.compile()
