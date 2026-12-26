"""The LangGraph agent must behave exactly like the hand-written agent."""
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from src.rag.agent import EmpathyAgent, Example, Policy
from src.rag.lc_agent import ChatFromGenerate, build_graph, make_tools, to_dicts, to_messages
from src.rag.retrieval import BM25

DOCS = ["my dog died last week and i miss him", "i got a promotion at work today",
        "i am scared of the job interview tomorrow", "my cat is sick and i am worried about her"]
CORPUS = [Example(d, "reply to " + d) for d in DOCS]


class ScriptedLLM:
    """Deterministic: drafts are long statements; a revision asking for a question adds one,
    a revision asking for acknowledgement drops it again (so the loop can oscillate)."""
    def __call__(self, chats):
        out = []
        for c in chats:
            text = c[-1]["content"]
            if "Ask one gentle" in text:
                out.append("How are you feeling about it?")
            elif "Acknowledge" in text:
                out.append("That sounds really hard, I'm sorry.")
            elif "under" in text:
                out.append("I'm sorry. How are you?")
            else:
                out.append("I am so sorry to hear that. " + "Really " * (5 + len(c[0]["content"]) % 50))
        return out


def critic(utterances, replies):
    return [{"ER": 0.8 if "sorry" in r.lower() else 0.0, "IP": 0.1, "EX": 1.6 if "?" in r else 0.0}
            for r in replies]


def run_both(utterances, retrieval=True, policy=None):
    llm = ScriptedLLM()
    hand = EmpathyAgent(llm, critic, BM25(DOCS) if retrieval else None, CORPUS, k=2, policy=policy).run(utterances)
    tools = make_tools(BM25(DOCS) if retrieval else None, CORPUS, critic, k=2)
    graph = build_graph(ChatFromGenerate(generate_fn=llm), tools, policy=policy, use_retrieval=retrieval)
    lc = graph.batch([{"utterance": u} for u in utterances])
    return hand, lc


def test_same_replies_and_traces_as_the_hand_written_agent():
    utts = ["my dog died yesterday", "nervous about my interview", "I won a prize!", "my cat is ill"]
    for retrieval in (True, False):
        hand, lc = run_both(utts, retrieval)
        for h, s in zip(hand, lc):
            assert s["reply"] == h.final
            assert s["revisions"] == h.revisions
            assert s["steps"] == h.steps


def test_policy_limits_the_number_of_revisions():
    hand, lc = run_both(["my dog died"], policy=Policy(max_revisions=1))
    assert lc[0]["revisions"] == hand[0].revisions <= 1


def test_tools_have_schemas_and_work_in_a_tool_node():
    tools = make_tools(BM25(DOCS), CORPUS, critic, k=1)
    assert set(tools["score_empathy"].args) == {"utterance", "reply"}
    call = AIMessage(content="", tool_calls=[
        {"name": "score_empathy", "args": {"utterance": "x", "reply": "So sorry. How are you?"}, "id": "1"},
        {"name": "retrieve_examples", "args": {"utterance": "my dog died"}, "id": "2"}])
    g = StateGraph(MessagesState)
    g.add_node("tools", ToolNode(list(tools.values())))
    g.add_edge(START, "tools")
    g.add_edge("tools", END)
    out = g.compile().invoke({"messages": [call]})["messages"][1:]
    assert '"EX": 1.6' in out[0].content
    assert "reply to my dog died last week" in out[1].content


def test_any_langchain_chat_model_can_drive_the_graph():
    fake = GenericFakeChatModel(messages=iter([AIMessage(content="I'm sorry. What happened?")]))
    graph = build_graph(fake, make_tools(BM25(DOCS), CORPUS, critic, k=1))
    s = graph.invoke({"utterance": "my dog died"})
    assert s["reply"] == "I'm sorry. What happened?" and s["revisions"] == 0


def test_message_conversion_round_trips():
    chat = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    assert to_dicts(to_messages(chat)) == chat
