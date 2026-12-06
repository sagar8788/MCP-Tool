from langchain_core.messages import AIMessage

from mcp_agent.agent.runner import run_task

from .fakes import ScriptedLLM, tool_call


async def test_agent_runs_tools_and_captures_trajectory():
    llm = ScriptedLLM(
        script=[
            AIMessage(content="", tool_calls=[tool_call("search_contacts", {"query": "Jane"})]),
            AIMessage(
                content="", tool_calls=[tool_call("add_note", {"contact_id": "P1", "text": "hi"})]
            ),
            AIMessage(content="Added a note for Jane Doe."),
        ]
    )
    traj = await run_task("Note on Jane", llm=llm, trace=False)
    assert traj.tools_called == ["search_contacts", "add_note"]
    assert traj.n_steps == 2 and traj.n_llm_calls == 3
    assert traj.final_answer == "Added a note for Jane Doe."
    assert not traj.truncated and traj.agent_error is None
    assert "Jane Doe" in traj.steps[0].result
    assert any(n["text"] == "hi" for n in traj.final_state["notes"])


async def test_tool_error_is_captured_and_agent_continues():
    llm = ScriptedLLM(
        script=[
            AIMessage(content="", tool_calls=[tool_call("get_contact", {"contact_id": "P99"})]),
            AIMessage(content="That contact does not exist."),
        ]
    )
    traj = await run_task("Who is P99?", llm=llm, trace=False)
    assert traj.steps[0].error is True
    assert "not found" in traj.steps[0].result
    assert traj.final_answer == "That contact does not exist."


async def test_max_steps_truncates():
    looping = [
        AIMessage(content="", tool_calls=[tool_call("list_documents", {}, f"c{i}")])
        for i in range(10)
    ]
    traj = await run_task("loop", llm=ScriptedLLM(script=looping), max_steps=3, trace=False)
    assert traj.truncated is True
    assert traj.n_steps == 3
    assert traj.final_answer == ""
