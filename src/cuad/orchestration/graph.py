from __future__ import annotations

from cuad.orchestration.nodes import r1_ingest, r2_panel, r3_aggregate, r4_calibrate, r5_output
from cuad.orchestration.gate import route_after_output
from cuad.orchestration.state import ForecastState


def build_graph():
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(ForecastState)
    g.add_node("r1_ingest", r1_ingest)
    g.add_node("r2_panel", r2_panel)
    g.add_node("r3_aggregate", r3_aggregate)
    g.add_node("r4_calibrate", r4_calibrate)
    g.add_node("r5_output", r5_output)
    g.add_edge(START, "r1_ingest")
    g.add_edge("r1_ingest", "r2_panel")
    g.add_edge("r2_panel", "r3_aggregate")
    g.add_edge("r3_aggregate", "r4_calibrate")
    g.add_edge("r4_calibrate", "r5_output")
    g.add_conditional_edges("r5_output", route_after_output, {"r2_panel": "r2_panel", "end": END})
    return g.compile()
