import sys
import os
import json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from autogen import GroupChat, GroupChatManager
from autogen.agentchat.groupchat import NoEligibleSpeakerError
from agent.retriever_plus_agent import RetrieverPlusAgent
from agent.reasoning_plus_agent import ReasoningPlusAgent


def create_groupchat(args):
    """
    Initializes a GroupChat with RetrieverAgent and ReasoningAgent.
    """
    retriever = RetrieverPlusAgent(args)
    reasoner = ReasoningPlusAgent(args)

    groupchat = GroupChat(
        agents=[retriever, reasoner],
        messages=[],
        max_round=args.max_iter
    )

    def custom_selector(last, groupchat):
        if last is None:
            return retriever 
        if last == retriever:
            return reasoner

        # Continue retrieval only when reasoner explicitly asks for query update.
        if last == reasoner:
            try:
                payload = json.loads(groupchat.messages[-1]["content"])
                if payload.get("response_type") == "query_update":
                    return retriever
            except Exception:
                pass
            # Newer autogen versions don't accept None speaker; raise
            # NoEligibleSpeakerError so GroupChatManager can terminate cleanly.
            raise NoEligibleSpeakerError("No next speaker selected")

        raise NoEligibleSpeakerError("No next speaker selected")

    groupchat.select_speaker = custom_selector

    manager = GroupChatManager(
        groupchat=groupchat,
        llm_config=False  # no default config since agents already use args
    )
    return manager
