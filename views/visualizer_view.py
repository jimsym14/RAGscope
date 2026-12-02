import os
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from document_pipeline import get_chroma_collection


@st.cache_data(ttl=120, show_spinner=False)
def _get_visualizer_data(coll_count: int):
    try:
        coll = get_chroma_collection()
        data = coll.get(include=["embeddings", "metadatas", "documents"])
        raw_emb = data.get("embeddings")
        if raw_emb is None:
            raw_emb = []
        raw_meta = data.get("metadatas") or []
        raw_docs = data.get("documents") or []
        if len(raw_emb) == 0:
            return None
        embeddings_np = np.asarray(raw_emb, dtype=np.float32)
        if embeddings_np.ndim != 2:
            return None
        if len(embeddings_np) < 2:
            pos_3d = np.zeros((len(embeddings_np), 3), dtype=np.float32)
        else:
            component_count = min(3, len(embeddings_np), embeddings_np.shape[1])
            projected = PCA(n_components=component_count).fit_transform(embeddings_np)
            pos_3d = np.pad(projected, ((0, 0), (0, 3 - component_count)))
        files = [m.get("file_name") or m.get("filename", "Unknown") if m else "Unknown" for m in raw_meta]
        snippets = [str(doc)[:150] + "..." for doc in raw_docs]
        return {
            "count": len(raw_emb),
            "embeddings": embeddings_np,
            "pos_3d": pos_3d,
            "files": files,
            "snippets": snippets,
            "docs": [str(doc) for doc in raw_docs]
        }
    except Exception as e:
        print(f"Error extracting visualizer data: {e}")
        return None


@st.cache_data(ttl=120, show_spinner=False)
def _get_network_edges(coll_count: int):
    vdata = _get_visualizer_data(coll_count)
    if not vdata:
        return None
    embeddings_np = vdata["embeddings"]
    pos_3d = vdata["pos_3d"]
    sim_matrix = cosine_similarity(embeddings_np)
    K = 3
    edges = []
    for i in range(len(embeddings_np)):
        sim_idx = np.argsort(sim_matrix[i])[-(K+1):-1]
        for j in sim_idx:
            edges.append(tuple(sorted((i, j))))
    edges = list(set(edges))

    edge_x, edge_y, edge_z = [], [], []
    for e in edges:
        p0, p1 = pos_3d[e[0]], pos_3d[e[1]]
        edge_x.extend([p0[0], p1[0], None])
        edge_y.extend([p0[1], p1[1], None])
        edge_z.extend([p0[2], p1[2], None])
    return {
        "edge_x": edge_x,
        "edge_y": edge_y,
        "edge_z": edge_z,
        "edge_count": len(edges)
    }


@st.fragment
def _render_pca_tab() -> None:
    with st.container(border=True):
        try:
            coll = get_chroma_collection()
            c_count = coll.count()
            if c_count == 0:
                st.warning("No embeddings found in vector database.")
                return

            with st.spinner("Generating 3D PCA Projection from ChromaDB embeddings..."):
                vdata = _get_visualizer_data(c_count)
                if not vdata:
                    st.warning("No embeddings found in vector database.")
                    return

                pos_3d = vdata["pos_3d"]
                df = pd.DataFrame({
                    "X": pos_3d[:, 0],
                    "Y": pos_3d[:, 1],
                    "Z": pos_3d[:, 2],
                    "File": vdata["files"],
                    "Snippet": vdata["snippets"]
                })

                fig_scatter = px.scatter_3d(
                    df, x="X", y="Y", z="Z", color="File",
                    hover_data=["Snippet"],
                    template="plotly_dark",
                    height=620
                )
                fig_scatter.update_traces(marker=dict(size=4, opacity=0.85))
                fig_scatter.update_layout(
                    margin=dict(l=0, r=0, b=0, t=10),
                    title=dict(text=""),
                    legend=dict(
                        font=dict(size=11),
                        orientation="v",
                        yanchor="top",
                        y=0.98,
                        xanchor="right",
                        x=0.99
                    ),
                    scene=dict(
                        xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(148,163,184,0.12)"),
                        yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(148,163,184,0.12)"),
                        zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(148,163,184,0.12)"),
                        bgcolor="rgba(0,0,0,0)"
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                if hasattr(fig_scatter, "layout") and hasattr(fig_scatter.layout, "title") and fig_scatter.layout.title is not None:
                    fig_scatter.layout.title.text = ""
                st.plotly_chart(fig_scatter, width="stretch")
                st.caption(f"Displaying {vdata['count']} text chunk vectors projected into 3D using Principal Component Analysis (PCA).")
        except Exception as e:
            st.error(f"Error loading 3D vector embeddings: {e}")


@st.fragment
def _render_network_tab() -> None:
    with st.container(border=True):
        try:
            coll = get_chroma_collection()
            c_count = coll.count()
            if c_count == 0:
                st.warning("No embeddings found in vector database.")
                return

            with st.spinner("Computing cosine similarities and building 3D semantic graph..."):
                vdata = _get_visualizer_data(c_count)
                net_edges = _get_network_edges(c_count)
                if not vdata or not net_edges:
                    st.warning("No embeddings found in vector database.")
                    return

                pos_3d = vdata["pos_3d"]
                edge_trace = go.Scatter3d(
                    x=net_edges["edge_x"], y=net_edges["edge_y"], z=net_edges["edge_z"],
                    line=dict(width=1.5, color='rgba(200, 200, 200, 0.25)'),
                    hoverinfo='none',
                    mode='lines',
                    name='Semantic Similarity'
                )

                node_trace = go.Scatter3d(
                    x=pos_3d[:, 0], y=pos_3d[:, 1], z=pos_3d[:, 2],
                    mode='markers',
                    hoverinfo='text',
                    text=[f"<b>{f}</b><br>{d[:120]}..." for f, d in zip(vdata["files"], vdata["docs"])],
                    marker=dict(
                        showscale=True,
                        colorscale='Viridis',
                        size=5,
                        opacity=0.85,
                        color=np.arange(vdata["count"])
                    ),
                    name='Chunks'
                )

                fig_net = go.Figure(data=[edge_trace, node_trace], layout=go.Layout(
                    template="plotly_dark",
                    showlegend=False,
                    hovermode='closest',
                    title=dict(text=""),
                    margin=dict(l=0, r=0, b=0, t=10),
                    height=620,
                    scene=dict(
                        xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(148,163,184,0.12)"),
                        yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(148,163,184,0.12)"),
                        zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(148,163,184,0.12)"),
                        bgcolor="rgba(0,0,0,0)"
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                ))
                if hasattr(fig_net, "layout") and hasattr(fig_net.layout, "title") and fig_net.layout.title is not None:
                    fig_net.layout.title.text = ""
                st.plotly_chart(fig_net, width="stretch")
                st.caption(f"Semantic graph displaying {vdata['count']} chunk nodes and {net_edges['edge_count']} top-3 cosine similarity edges.")
        except Exception as e:
            st.error(f"Error generating 3D semantic network: {e}")


def render_visualizer_view() -> None:
    
    tab_pca, tab_network = st.tabs([
        ":material/view_in_ar: 3D Embedding Space (PCA)",
        ":material/hub: Semantic Correlation Network"
    ])

    with tab_pca:
        _render_pca_tab()

    with tab_network:
        _render_network_tab()
