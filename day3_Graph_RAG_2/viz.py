"""Plotly figures: spherical knowledge graph and workflow DAG."""
import math

import networkx as nx
import numpy as np
import plotly.graph_objects as go

NODE_COLORS = {"Document": "#d04a02", "Chunk": "#2b6cb0", "Entity": "#2f855a"}
EDGE_COLORS = {"HAS_CHUNK": "#a0aec0", "NEXT": "#805ad5", "MENTIONS": "#38a169", "SIMILAR": "#dd6b20"}


def edge_key(u, v):
    return frozenset((u, v))


def _edge_ok(selected_edges, u, v):
    return selected_edges is None or edge_key(u, v) in selected_edges


def sphere_positions(nodes: list) -> dict:
    """Fibonacci lattice: evenly spread points on the unit sphere surface."""
    n = max(len(nodes), 1)
    ga = math.pi * (3 - math.sqrt(5))
    pos = {}
    for i, node in enumerate(nodes):
        z = 1 - 2 * (i + 0.5) / n
        r = math.sqrt(max(0, 1 - z * z))
        pos[node] = np.array([r * math.cos(ga * i), r * math.sin(ga * i), z])
    return pos


def _arc(a, b, steps=10):
    """Great-circle arc so edges hug the sphere surface."""
    w = math.acos(float(np.clip(a @ b, -1, 1)))
    if w < 1e-6:
        return np.array([a, b])
    t = np.linspace(0, 1, steps)[:, None]
    return (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / math.sin(w)


def sphere_figure(g: nx.Graph, node_types, edge_types, selected_nodes, highlight=(), selected_edges=None):
    # stable ordering (type, label) keeps layout fixed while toggling filters
    order = sorted(g.nodes, key=lambda n: (g.nodes[n]["type"], g.nodes[n]["label"]))
    pos = sphere_positions(order)
    vis = {n for n in g if g.nodes[n]["type"] in node_types and n in selected_nodes}
    fig = go.Figure()
    for et in edge_types:
        xs, ys, zs = [], [], []
        for u, v, d in g.edges(data=True):
            if d.get("type") == et and u in vis and v in vis and _edge_ok(selected_edges, u, v):
                arc = _arc(pos[u], pos[v])
                xs += list(arc[:, 0]) + [None]; ys += list(arc[:, 1]) + [None]; zs += list(arc[:, 2]) + [None]
        if xs:
            fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=et, hoverinfo="skip",
                                       line=dict(color=EDGE_COLORS.get(et, "#999"), width=2), opacity=0.55))
    for nt in node_types:
        ns = [n for n in order if n in vis and g.nodes[n]["type"] == nt]
        if not ns:
            continue
        hl = [n in highlight for n in ns]
        fig.add_trace(go.Scatter3d(
            x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], z=[pos[n][2] for n in ns], mode="markers",
            name=nt, text=[f"{nt}: {g.nodes[n]['label']}<br>degree {g.degree(n)}" for n in ns], hoverinfo="text",
            marker=dict(size=[11 if h else 5 for h in hl], color=NODE_COLORS.get(nt, "#555"),
                        line=dict(color=["#000" if h else "#fff" for h in hl], width=2))))
    ax = dict(visible=False)
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=0, b=0), scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="cube"),
                      legend=dict(orientation="h"), uirevision="keep")
    return fig


def workflow_figure(nodes, edges, node_on: dict, edge_on: dict, cond=frozenset()):
    """Top-down LangGraph diagram. nodes: [(name, step, label, optional)], edges: [(src, dst)].
    Solid = normal edge, dashed = conditional edge (routes to END on error)."""
    seq = ["START"] + [n[0] for n in nodes] + ["END"]
    xy = {name: (0.0, -i * 1.0) for i, name in enumerate(seq)}
    meta = {n[0]: n for n in nodes}
    fig = go.Figure()
    for a, b in edges:
        (x0, y0), (x1, y1) = xy[a], xy[b]
        on = edge_on.get((a, b), True) and node_on.get(a, True) and node_on.get(b, True)
        is_cond = (a, b) in cond
        color = ("#c53030" if b == "END" and a != "vector_store" else "#2d3748") if on else "#cbd5e0"
        dash = "dash" if is_cond else "solid"
        if abs(seq.index(a) - seq.index(b)) > 1:  # long conditional exit: bow out to the right
            bow = 0.9 + 0.5 * seq.index(a) / len(seq) * 2
            xs = [x0, x0 + bow, x1 + bow, x1]; ys = [y0, y0 - 0.3, y1 + 0.3, y1]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=color, dash=dash, shape="spline", width=2)))
            fig.add_annotation(x=x1 + 0.06, y=y1 + 0.02, ax=x1 + bow * 0.6, ay=y1 + 0.3, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowwidth=2, arrowcolor=color, text="")
            fig.add_annotation(x=x0 + bow, y=(y0 + y1) / 2, text="on error", showarrow=False, xanchor="left",
                               font=dict(size=10, color=color))
        else:
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0 - 0.12, y1 + 0.12], mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=color, dash=dash, width=2)))
            fig.add_annotation(x=x1, y=y1 + 0.13, ax=x1, ay=y1 + 0.45, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowwidth=2, arrowcolor=color, text="")
            if is_cond:
                fig.add_annotation(x=x0, y=(y0 + y1) / 2, text="ok", showarrow=False, xanchor="left", xshift=8,
                                   font=dict(size=10, color=color))
    for name in seq:
        on = node_on.get(name, True)
        special = name in ("START", "END")
        label = name if special else f"Step {meta[name][1]}: {meta[name][2]}"
        color = "#718096" if special else ("#2b6cb0" if on else "#e2e8f0")
        fig.add_trace(go.Scatter(x=[xy[name][0]], y=[xy[name][1]], mode="markers+text", text=[label], textposition="middle left",
                                 marker=dict(size=26, symbol="circle" if special else "square", color=color,
                                             line=dict(color="#2d3748", width=2)),
                                 hoverinfo="text", hovertext=name + (" (optional)" if not special and meta[name][3] else ""),
                                 showlegend=False, textfont=dict(size=13, color="#2d3748" if on else "#a0aec0")))
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[-2.6, 2.4]), yaxis=dict(visible=False, range=[-len(seq) + 0.4, 0.6]))
    return fig


def _rot(az_deg, el_deg):
    a, e = math.radians(az_deg), math.radians(el_deg)
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    return rx @ rz


def sphere_figure_2d(g: nx.Graph, node_types, edge_types, selected_nodes, highlight=(), az=30, el=20, selected_edges=None):
    """WebGL-free sphere: orthographic projection (SVG). Depth drives size/opacity; back side is faded."""
    order = sorted(g.nodes, key=lambda n: (g.nodes[n]["type"], g.nodes[n]["label"]))
    R = _rot(az, el)
    pos = {n: R @ p for n, p in sphere_positions(order).items()}  # camera looks down -y; z>... use y as depth
    vis = {n for n in g if g.nodes[n]["type"] in node_types and n in selected_nodes}
    fig = go.Figure()
    t = np.linspace(0, 2 * math.pi, 200)
    fig.add_trace(go.Scatter(x=np.cos(t), y=np.sin(t), mode="lines", hoverinfo="skip", showlegend=False,
                             line=dict(color="#cbd5e0", width=1), fill="toself", fillcolor="rgba(237,242,247,0.5)"))
    # depth axis = y (positive = facing viewer); screen axes = x, z
    for et in edge_types:
        for front in (False, True):
            xs, ys = [], []
            for u, v, d in g.edges(data=True):
                if d.get("type") != et or u not in vis or v not in vis or not _edge_ok(selected_edges, u, v):
                    continue
                arc = _arc(pos[u], pos[v])
                for p, q in zip(arc[:-1], arc[1:]):
                    if ((p[1] + q[1]) / 2 >= 0) == front:
                        xs += [p[0], q[0], None]; ys += [p[2], q[2], None]
            if xs:
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", name=et, legendgroup=et,
                                         showlegend=front, opacity=0.6 if front else 0.12,
                                         line=dict(color=EDGE_COLORS.get(et, "#999"), width=1.6 if front else 1)))
    for nt in node_types:
        ns = [n for n in order if n in vis and g.nodes[n]["type"] == nt]
        if not ns:
            continue
        depth = np.array([pos[n][1] for n in ns])
        hl = [n in highlight for n in ns]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in ns], y=[pos[n][2] for n in ns], mode="markers", name=nt,
            text=[f"{nt}: {g.nodes[n]['label']}<br>degree {g.degree(n)}" + ("" if d >= 0 else " (back side)") for n, d in zip(ns, depth)],
            hoverinfo="text",
            marker=dict(size=[(13 if h else 7) + 3 * d for h, d in zip(hl, depth)], color=NODE_COLORS.get(nt, "#555"),
                        opacity=[0.95 if d >= 0 else 0.25 for d in depth],
                        line=dict(color=["#000" if h else "#fff" for h in hl], width=2))))
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="white", legend=dict(orientation="h"),
                      xaxis=dict(visible=False, range=[-1.15, 1.15]),
                      yaxis=dict(visible=False, range=[-1.15, 1.15], scaleanchor="x", scaleratio=1))
    return fig
