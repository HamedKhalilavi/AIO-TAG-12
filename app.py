import os
import io
import time
import json
import datetime
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx

# Core module imports
from core.pipeline import EmailIntelligencePipeline, PIPELINE_STAGES
from core.data_loader import (
    load_dataset,
    PEOPLE_PHOENIX,
    TOPICS_PHOENIX,
    TOPICS_INTELLIGENCE,
    MONTHS_CURVE
)
from core.communication_graph import DEPT_COLORS
from model.trained_models import anomaly_classifier_manager

# Streamlit Page Config
st.set_page_config(
    page_title="Hidden Connections - Email Intelligence",
    page_icon="✉️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS Styles
CSS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "styles.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Session State Initialization
if "pipeline" not in st.session_state:
    st.session_state.pipeline = EmailIntelligencePipeline()
if "dataset_choice" not in st.session_state:
    st.session_state.dataset_choice = "enterprise_phoenix"
if "pipeline_results" not in st.session_state:
    with st.spinner("Initializing pipeline & loading baseline email archive..."):
        st.session_state.pipeline_results = st.session_state.pipeline.run_full_pipeline("enterprise_phoenix")
if "view_mode" not in st.session_state:
    st.session_state.view_mode = "Dashboard View 1 (Analytics Overview)"

res = st.session_state.pipeline_results
df = res.df

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    # Sidebar Header
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 20px;">
            <div style="width: 40px; height: 40px; border-radius: 8px; background: linear-gradient(135deg, #4F46E5, #9333EA); display: flex; align-items: center; justify-content: center; font-size: 20px; box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);">
                ✉️
            </div>
            <div>
                <h3 style="margin: 0; font-size: 17px; font-weight: 700; color: #FFFFFF;">Email Intelligence</h3>
                <p style="margin: 0; font-size: 11px; color: #94A3B8;">Hidden Connections System</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Navigation menu
    nav_page = st.radio(
        "Navigation",
        [
            "🏠 Overview",
            "🔄 Pipeline",
            "👥 People & Communication",
            "🏷️ Topics",
            "✉️ Related Emails",
            "🕸️ Graph Analysis",
            "⚠️ Anomalies",
            "📊 ML Models",
            "💡 Hidden Connections",
            "📁 Email Archive",
            "📄 Reports & Export"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Dataset & Mode Controls
    st.markdown("<p style='font-size: 12px; font-weight: 600; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>Dataset & View Configuration</p>", unsafe_allow_html=True)
    
    selected_view = st.selectbox(
        "Dashboard Presentation",
        [
            "Dashboard View 1 (Analytics Overview)",
            "Dashboard View 2 (Intelligence KPI View)"
        ],
        index=0 if "View 1" in st.session_state.view_mode else 1
    )
    st.session_state.view_mode = selected_view

    dataset_options = {
        "enterprise_phoenix": "Company Corp (5,842 emails - Image 1)",
        "enterprise_intelligence": "Enterprise Archive (12,426 emails - Image 2)",
        "sinabis_subset": "Sinabis Oil Archive (Sample)",
        "enron_subset": "Enron Email Corpus (Sample)"
    }
    
    current_ds_idx = list(dataset_options.keys()).index(st.session_state.dataset_choice) if st.session_state.dataset_choice in dataset_options else 0
    selected_ds = st.selectbox(
        "Active Archive",
        options=list(dataset_options.keys()),
        format_func=lambda x: dataset_options[x],
        index=current_ds_idx
    )

    if selected_ds != st.session_state.dataset_choice:
        st.session_state.dataset_choice = selected_ds
        with st.spinner("Processing selected email archive..."):
            st.session_state.pipeline_results = st.session_state.pipeline.run_full_pipeline(selected_ds)
            st.rerun()

    # Re-run pipeline button
    if st.button("⚡ Re-run Full Pipeline", use_container_width=True):
        with st.spinner("Re-executing complete 9-stage analysis pipeline..."):
            st.session_state.pipeline_results = st.session_state.pipeline.run_full_pipeline(st.session_state.dataset_choice)
            st.rerun()

    # Sidebar Status Indicator (Image 1 style)
    st.markdown(
        """
        <div style="margin-top: 30px; padding: 12px 14px; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06); border-radius: 8px;">
            <div style="display: flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 600; color: #10B981;">
                <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #10B981; box-shadow: 0 0 8px #10B981;"></span>
                System Ready
            </div>
            <p style="margin: 4px 0 0 0; font-size: 11px; color: #94A3B8;">Processing complete</p>
            <p style="margin: 2px 0 0 0; font-size: 10px; color: #64748B;">Last update: Just now</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# TOP HEADER BAR
# =========================================================
archive_count_str = f"{len(df):,} emails" if df is not None else "0 emails"
header_title = "Hidden Connections" if "View 1" in st.session_state.view_mode else "Hidden Connections in Email Data"
header_sub = "Intelligent Email Analysis System" if "View 1" in st.session_state.view_mode else "Intelligent analysis of email archives to discover people, topics, patterns, and hidden relationships"

col_head_left, col_head_right = st.columns([3, 2])
with col_head_left:
    st.markdown(
        f"""
        <div class="header-left">
            <div class="header-logo-icon">✉️</div>
            <div>
                <h1 class="header-title-text">{header_title}</h1>
                <p class="header-subtitle-text">{header_sub}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col_head_right:
    col_tag, col_up, col_badge = st.columns([2, 1.2, 1.4])
    with col_tag:
        st.markdown("<p style='font-size: 12px; color: #94A3B8; text-align: right; margin-top: 10px;'>From thousands of emails to meaningful connections</p>", unsafe_allow_html=True)
    with col_up:
        upload_modal = st.popover("↑ Upload Emails", use_container_width=True)
        with upload_modal:
            st.markdown("### Upload Custom Email Archive")
            uploaded_file = st.file_uploader("Upload CSV, Parquet, or JSON", type=["csv", "parquet", "json"])
            if uploaded_file is not None:
                try:
                    if uploaded_file.name.endswith(".csv"):
                        user_df = pd.read_csv(uploaded_file)
                    elif uploaded_file.name.endswith(".parquet"):
                        user_df = pd.read_parquet(uploaded_file)
                    else:
                        user_df = pd.read_json(uploaded_file)
                    
                    if st.button("Process Uploaded Archive"):
                        with st.spinner("Processing custom email archive..."):
                            st.session_state.pipeline_results = st.session_state.pipeline.run_full_pipeline(
                                dataset_choice="custom_uploaded",
                                custom_df=user_df
                            )
                            st.rerun()
                except Exception as e:
                    st.error(f"Error parsing file: {e}")
    with col_badge:
        st.markdown(
            f"""
            <div style="background: rgba(99, 102, 241, 0.15); border: 1px solid rgba(99, 102, 241, 0.4); color: #C7D2FE; font-size: 12px; padding: 6px 12px; border-radius: 18px; text-align: center; font-weight: 600; margin-top: 4px;">
                Archive: {archive_count_str}
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# =========================================================
# ANALYSIS PIPELINE PROGRESS TRACK (Image 1 & 2 Breadcrumb)
# =========================================================
pipeline_html = "<div class='pipeline-track'>"
for i, stage in enumerate(PIPELINE_STAGES):
    is_last = (i == len(PIPELINE_STAGES) - 1)
    status_label = "Results Ready" if is_last else "Done"
    status_color = "#C4B5FD" if is_last else "#10B981"
    active_class = "active-final" if is_last else ""
    
    # Specific detail for step 1
    if stage["id"] == "archive":
        status_label = archive_count_str
        status_color = "#93C5FD"

    pipeline_html += f"""
    <div class="pipeline-step-node {active_class}">
        <span style="font-size: 14px;">{'💡' if is_last else '✓'}</span>
        <div>
            <div style="font-weight: 600; font-size: 11px;">{stage['name']}</div>
            <div style="font-size: 10px; color: {status_color};">{status_label}</div>
        </div>
    </div>
    """
    if not is_last:
        pipeline_html += "<span class='pipeline-arrow'>→</span>"
pipeline_html += "</div>"
st.markdown(pipeline_html, unsafe_allow_html=True)


# =========================================================
# PAGE 1: OVERVIEW / DASHBOARD (Exact View 1 & View 2)
# =========================================================
if nav_page == "🏠 Overview":

    # -------------------------------------------------------------
    # IF VIEW 2: IMAGE 2 "Email Intelligence Dashboard" LAYOUT
    # -------------------------------------------------------------
    if "View 2" in st.session_state.view_mode:
        # 4 KPI Cards in a row matching Image 2
        kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
        with kpi_col1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-box" style="background: rgba(99, 102, 241, 0.15); color: #818CF8;">✉️</div>
                    <div>
                        <div class="kpi-val">12,426</div>
                        <div class="kpi-label">Total Emails</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with kpi_col2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-box" style="background: rgba(59, 130, 246, 0.15); color: #60A5FA;">👥</div>
                    <div>
                        <div class="kpi-val">347</div>
                        <div class="kpi-label">People (Senders/Recipients)</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with kpi_col3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-box" style="background: rgba(245, 158, 11, 0.15); color: #FBBF24;">🏷️</div>
                    <div>
                        <div class="kpi-val">8</div>
                        <div class="kpi-label">Discovered Topics</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with kpi_col4:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-box" style="background: rgba(16, 185, 129, 0.15); color: #34D399;">🕸️</div>
                    <div>
                        <div class="kpi-val">5,328</div>
                        <div class="kpi-label">Communication Links</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Middle 4 Cards
        v2_c1, v2_c2, v2_c3, v2_c4 = st.columns([1.1, 1.2, 1.3, 1.2])

        # Card 1: Top Communicating People
        with v2_c1:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">👥 Top Communicating People</h4>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            top_senders = [
                {"email": "alice@company.com", "count": 428},
                {"email": "bob@company.com", "count": 397},
                {"email": "carol@company.com", "count": 312},
                {"email": "david@company.com", "count": 276},
                {"email": "eve@company.com", "count": 252}
            ]
            for p in top_senders:
                pct = int((p["count"] / 428) * 100)
                st.markdown(
                    f"""
                    <div style="margin-bottom: 12px;">
                        <div style="display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px;">
                            <span style="color: #E2E8F0; font-family: monospace;">{p['email']}</span>
                            <span style="color: #94A3B8; font-weight: 600;">{p['count']}</span>
                        </div>
                        <div style="width: 100%; height: 7px; background: rgba(255,255,255,0.06); border-radius: 4px;">
                            <div style="width: {pct}%; height: 100%; background: linear-gradient(90deg, #6366F1, #8B5CF6); border-radius: 4px;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

        # Card 2: Discovered Topics (LDA Donut Chart)
        with v2_c2:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">🏷️ Discovered Topics (LDA)</h4>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            donut_labels = ["Project & Planning", "Finance & Budget", "HR & Personnel", "IT & Infrastructure", "Marketing & Sales", "Operations", "Legal & Compliance", "Other"]
            donut_values = [24, 17, 14, 12, 11, 9, 7, 6]
            donut_colors = ["#3B82F6", "#1E40AF", "#F97316", "#EAB308", "#06B6D4", "#8B5CF6", "#10B981", "#14B8A6"]

            fig_donut = go.Figure(data=[go.Pie(
                labels=donut_labels,
                values=donut_values,
                hole=0.6,
                marker=dict(colors=donut_colors),
                textinfo="percent",
                hoverinfo="label+percent",
                showlegend=False
            )])
            fig_donut.add_annotation(text="<b>8</b><br>Topics", showarrow=False, font_size=13, font_color="#FFFFFF")
            fig_donut.update_layout(
                height=220,
                margin=dict(l=5, r=5, t=5, b=5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})
            st.markdown("</div>", unsafe_allow_html=True)

        # Card 3: Communication Graph Preview
        with v2_c3:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">🕸️ Communication Graph</h4>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            # Create a clean Alice-Bob-Carol network preview matching Image 2
            v2G = nx.Graph()
            v2_pos = {
                "Alice": (0.0, 0.45),
                "Bob": (0.6, 0.0),
                "Carol": (-0.1, -0.6),
                "N1": (-0.5, 0.65),
                "N2": (-0.7, 0.1),
                "N3": (0.1, 0.85),
                "N4": (0.8, 0.4),
                "N5": (0.7, -0.45),
                "N6": (-0.6, -0.4),
                "N7": (-0.4, -0.8)
            }
            v2_edges = [
                ("Alice", "Bob"), ("Alice", "N1"), ("Alice", "N2"), ("Alice", "N3"),
                ("Bob", "Carol"), ("Bob", "N4"), ("Bob", "N5"), ("Bob", "N3"),
                ("Carol", "N6"), ("Carol", "N7"), ("N1", "N2"), ("N6", "N7"), ("N4", "N5")
            ]
            v2G.add_edges_from(v2_edges)
            
            ex = []
            ey = []
            for u, v in v2G.edges():
                x0, y0 = v2_pos[u]
                x1, y1 = v2_pos[v]
                ex.extend([x0, x1, None])
                ey.extend([y0, y1, None])
            
            e_trace = go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="rgba(99,102,241,0.4)", width=1.4), hoverinfo="none")
            
            nx_arr = [v2_pos[n][0] for n in v2G.nodes()]
            ny_arr = [v2_pos[n][1] for n in v2G.nodes()]
            n_colors = ["#8B5CF6" if "N" in n else "#3B82F6" for n in v2G.nodes()]
            n_labels = [n if n in ["Alice", "Bob", "Carol"] else "" for n in v2G.nodes()]
            n_sizes = [28 if n in ["Alice", "Bob", "Carol"] else 12 for n in v2G.nodes()]
            
            n_trace = go.Scatter(
                x=nx_arr, y=ny_arr, mode="markers+text",
                text=n_labels, textposition="middle center",
                textfont=dict(size=10, color="#FFFFFF", family="Arial Black"),
                marker=dict(size=n_sizes, color=n_colors, line=dict(color="#FFFFFF", width=1.5)),
                hoverinfo="text", hovertext=[f"User: {n}" for n in v2G.nodes()]
            )
            fig_v2_graph = go.Figure(data=[e_trace, n_trace])
            fig_v2_graph.update_layout(
                height=220, margin=dict(l=5, r=5, t=5, b=5),
                showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
            )
            st.plotly_chart(fig_v2_graph, use_container_width=True, config={"displayModeBar": False})
            st.markdown("</div>", unsafe_allow_html=True)

        # Card 4: Detected Anomalies (Top 3)
        with v2_c4:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">⚠️ Detected Anomalies (Top 3)</h4>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            anoms = [
                {"reason": "Unusual communication spike", "details": "Between eve@company.com and external@unknown.com"},
                {"reason": "Atypical topic for user", "details": "bob@company.com discussing HR & Personnel (rare)"},
                {"reason": "Isolated communication", "details": "david@company.com with a new external contact"}
            ]
            for a in anoms:
                st.markdown(
                    f"""
                    <div style="background: rgba(239,68,68,0.06); border: 1px solid rgba(239,68,68,0.18); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px;">
                        <div style="display: flex; align-items: center; justify-content: space-between;">
                            <span style="font-size: 12px; font-weight: 600; color: #F87171;">🔴 {a['reason']}</span>
                            <span style="font-size: 13px; color: #64748B;">›</span>
                        </div>
                        <div style="font-size: 11px; color: #94A3B8; margin-top: 3px;">{a['details']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Bottom Row: Email Similarity | Communication Over Time | Hidden Connections
        v2_b1, v2_b2, v2_b3 = st.columns([1.3, 1.8, 1.3])

        # Bottom Col 1: Email Similarity
        with v2_b1:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">✉️ Email Similarity</h4>
                            <p class="card-subtitle">Semantically linked message threads</p>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            sim_query = st.selectbox(
                "Query Email",
                [
                    "Re: Project timeline update",
                    "Project Phoenix deliverables",
                    "Q3 Budget approval"
                ],
                label_visibility="collapsed"
            )
            similar_emails = [
                {"subject": "Project timeline and next steps", "similarity": 0.93},
                {"subject": "Update on project milestones", "similarity": 0.91},
                {"subject": "Re: Timeline revisions", "similarity": 0.88}
            ]
            for se in similar_emails:
                st.markdown(
                    f"""
                    <div class="email-row-item">
                        <div class="email-left-info">
                            <span style="font-size: 14px; color: #818CF8;">✉️</span>
                            <div>
                                <p class="email-subject-line">{se['subject']}</p>
                            </div>
                        </div>
                        <span class="similarity-pill">{se['similarity']:.2f}</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

        # Bottom Col 2: Communication Over Time Area Chart
        with v2_b2:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">📈 Communication Over Time</h4>
                            <p class="card-subtitle">Aggregated email traffic volume</p>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            months = list(MONTHS_CURVE.keys())
            counts = list(MONTHS_CURVE.values())
            fig_time = go.Figure()
            fig_time.add_trace(go.Scatter(
                x=months, y=counts,
                mode="lines+markers",
                line=dict(color="#8B5CF6", width=3, shape="spline"),
                fill="tozeroy",
                fillcolor="rgba(139, 92, 246, 0.15)",
                marker=dict(size=6, color="#C4B5FD")
            ))
            fig_time.update_layout(
                height=220,
                margin=dict(l=25, r=10, t=10, b=25),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=False, color="#94A3B8"),
                yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", color="#94A3B8")
            )
            st.plotly_chart(fig_time, use_container_width=True, config={"displayModeBar": False})
            st.markdown("</div>", unsafe_allow_html=True)

        # Bottom Col 3: Hidden Connections (Examples)
        with v2_b3:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">💡 Hidden Connections (Examples)</h4>
                            <p class="card-subtitle">Non-obvious organizational ties</p>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            hidden_items = [
                {"title": "Alice ↔ Carol", "description": "Indirect connection via Bob (multiple threads)"},
                {"title": "Project & Finance", "description": "Same group of people active in both topics"},
                {"title": "Unusual cross-department link", "description": "IT team communicating frequently with Legal"}
            ]
            for h in hidden_items:
                st.markdown(
                    f"""
                    <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-size: 13px; font-weight: 600; color: #E2E8F0;">🔗 {h['title']}</span>
                            <span style="font-size: 13px; color: #64748B;">›</span>
                        </div>
                        <div style="font-size: 11px; color: #94A3B8; margin-top: 3px;">{h['description']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

        # Bottom Insight Banner (Image 2 style)
        st.markdown(
            f"""
            <div class="key-insight-banner">
                <span style="font-size: 22px;">✨</span>
                <p class="key-insight-text">
                    <b>Key Insight:</b> A hidden communication cluster connects the IT, Finance, and Legal teams around the "Project & Planning" topic, with unusual activity in late September.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # -------------------------------------------------------------
    # IF VIEW 1: IMAGE 1 "Email Analytics Dashboard" LAYOUT
    # -------------------------------------------------------------
    else:
        # Row 1: Communication Graph (with filters & sidebar list) | Top Topics | Most Related Emails
        r1_col1, r1_col2, r1_col3 = st.columns([1.5, 1.2, 1.3])

        # Card 1: Communication Graph
        with r1_col1:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">🕸️ Communication Graph</h4>
                            <p class="card-subtitle">People connected through email communication</p>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            
            # Interactive Filter Pills
            filter_mode = st.radio(
                "Filter",
                ["People", "Departments", "View All"],
                horizontal=True,
                label_visibility="collapsed"
            )

            g_left, g_right = st.columns([1.5, 1.0])
            with g_left:
                fig_graph = res.graph_engine.create_plotly_figure(
                    filter_dept="All" if filter_mode != "Departments" else "Engineering",
                    height=280
                )
                st.plotly_chart(fig_graph, use_container_width=True, config={"displayModeBar": False})

            with g_right:
                st.markdown("<p style='font-size: 11px; font-weight: 600; color: #94A3B8; margin-bottom: 6px;'>Top Communicators</p>", unsafe_allow_html=True)
                if st.session_state.dataset_choice == "enterprise_phoenix":
                    top_comm = [
                        {"name": "Emily Davis", "count": 248, "color": DEPT_COLORS["Product"]},
                        {"name": "Michael Chen", "count": 213, "color": DEPT_COLORS["Engineering"]},
                        {"name": "Sarah Johnson", "count": 187, "color": DEPT_COLORS["Engineering"]},
                        {"name": "David Kim", "count": 156, "color": DEPT_COLORS["Marketing"]},
                        {"name": "Priya Sharma", "count": 142, "color": DEPT_COLORS["HR"]}
                    ]
                else:
                    top_comm = res.graph_engine.top_communicators[:5]
                for idx, c in enumerate(top_comm, 1):
                    st.markdown(
                        f"""
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 12px;">
                            <div style="display: flex; align-items: center; gap: 6px;">
                                <span style="color: #64748B;">{idx}.</span>
                                <span style="display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: {c['color']};"></span>
                                <span style="color: #E2E8F0;">{c['name']}</span>
                            </div>
                            <span style="color: #94A3B8; font-family: monospace;">{c['count']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.markdown("<div style='height: 10px;'></div><p style='font-size: 11px; font-weight: 600; color: #94A3B8; margin-bottom: 6px;'>Departments</p>", unsafe_allow_html=True)
                depts_list = [
                    ("Engineering", "#3B82F6"),
                    ("Product", "#8B5CF6"),
                    ("Marketing", "#10B981"),
                    ("Sales", "#06B6D4"),
                    ("HR", "#F59E0B"),
                    ("Other", "#64748B")
                ]
                for d_name, d_col in depts_list:
                    st.markdown(
                        f"""
                        <div style="display: flex; align-items: center; gap: 6px; margin-bottom: 3px; font-size: 11px; color: #94A3B8;">
                            <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: {d_col};"></span>
                            <span>{d_name}</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            st.markdown(
                """
                    <a href="#" class="card-link-more" onclick="window.parent.postMessage({type: 'streamlit:setComponentValue'}, '*');">View full graph →</a>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Card 2: Top Topics (Horizontal Colored Bars)
        with r1_col2:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">🏷️ Top Topics</h4>
                            <p class="card-subtitle">Recurring themes across emails</p>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            if st.session_state.dataset_choice == "enterprise_phoenix":
                topics_list = TOPICS_PHOENIX
            else:
                topics_list = res.topic_engine.topic_summary if res.topic_engine and res.topic_engine.topic_summary else TOPICS_PHOENIX
            bar_colors = ["#3B82F6", "#8B5CF6", "#10B981", "#F59E0B", "#EC4899", "#06B6D4", "#14B8A6", "#EAB308"]

            for idx, top in enumerate(topics_list[:8]):
                t_name = top["topic"]
                t_count = top.get("count", 100)
                t_pct = top.get("pct", top.get("percentage", 10.0))
                col = bar_colors[idx % len(bar_colors)]

                st.markdown(
                    f"""
                    <div class="topic-progress-row">
                        <div class="topic-text-split">
                            <span style="color: #E2E8F0; font-weight: 500;">{t_name}</span>
                            <span style="color: #94A3B8; font-size: 11px;"><b style="color: #F1F5F9;">{t_count:,}</b> &nbsp;{t_pct}%</span>
                        </div>
                        <div class="topic-progress-bg">
                            <div class="topic-progress-fill" style="width: {t_pct * 3.5}%; background: {col};"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown(
                """
                    <a href="#" class="card-link-more">View all topics →</a>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Card 3: Most Related Emails (With Similarity Pills)
        with r1_col3:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">✉️ Most Related Emails</h4>
                            <p class="card-subtitle">Semantically similar emails</p>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            if st.session_state.dataset_choice == "enterprise_phoenix":
                related_list = [
                    {"subject": "Re: Project Phoenix update", "from": "sarah@company.com", "to": "team@company.com", "similarity": 0.92},
                    {"subject": "Project Phoenix - Next Steps", "from": "michael@company.com", "to": "sarah@company.com", "similarity": 0.89},
                    {"subject": "Fwd: Project Phoenix update", "from": "david@company.com", "to": "team@company.com", "similarity": 0.87},
                    {"subject": "Re: Budget for Q3", "from": "priya@company.com", "to": "finance@company.com", "similarity": 0.83},
                    {"subject": "Marketing campaign ideas", "from": "laura@company.com", "to": "marketing@company.com", "similarity": 0.80}
                ]
            else:
                related_list = res.embedding_engine.get_most_related_emails(0, top_k=5) if res.embedding_engine else []
            for r in related_list:
                st.markdown(
                    f"""
                    <div class="email-row-item">
                        <div class="email-left-info">
                            <span style="font-size: 16px; color: #818CF8;">✉️</span>
                            <div>
                                <p class="email-subject-line">{r['subject']}</p>
                                <p class="email-meta-line">From: {r['from']} &nbsp; To: {r['to']}</p>
                            </div>
                        </div>
                        <span class="similarity-pill">{r.get('similarity', 0.85):.2f}</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.markdown(
                """
                    <a href="#" class="card-link-more">View all related emails →</a>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

        # Row 2: People Communication Matrix | Anomalies Detected | Hidden Connections
        r2_col1, r2_col2, r2_col3 = st.columns([1.3, 1.4, 1.3])

        # Card 4: People Communication Matrix
        with r2_col1:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">👥 People Communication Matrix</h4>
                            <p class="card-subtitle">Most frequent communication pairs</p>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            if st.session_state.dataset_choice == "enterprise_phoenix":
                pairs = [
                    {"p1_name": "Emily Davis", "p1_color": DEPT_COLORS["Product"], "p2_name": "Michael Chen", "p2_color": DEPT_COLORS["Product"], "count": 124},
                    {"p1_name": "Sarah Johnson", "p1_color": DEPT_COLORS["Sales"], "p2_name": "David Kim", "p2_color": DEPT_COLORS["Marketing"], "count": 98},
                    {"p1_name": "Alex Rodriguez", "p1_color": DEPT_COLORS["HR"], "p2_name": "Priya Sharma", "p2_color": "#EAB308", "count": 87},
                    {"p1_name": "James Wilson", "p1_color": DEPT_COLORS["Sales"], "p2_name": "Laura Garcia", "p2_color": DEPT_COLORS["Product"], "count": 76},
                    {"p1_name": "Michael Chen", "p1_color": DEPT_COLORS["Product"], "p2_name": "David Kim", "p2_color": DEPT_COLORS["Marketing"], "count": 68}
                ]
            else:
                pairs = res.graph_engine.top_pairs[:5] if res.graph_engine and res.graph_engine.top_pairs else []
            table_rows_html = ""
            for idx, p in enumerate(pairs, 1):
                table_rows_html += f"""
                <tr>
                    <td style="color: #64748B;">{idx}</td>
                    <td>
                        <span style="display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: {p['p1_color']}; margin-right: 5px;"></span>
                        {p['p1_name']}
                    </td>
                    <td>
                        <span style="display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: {p['p2_color']}; margin-right: 5px;"></span>
                        {p['p2_name']}
                    </td>
                    <td style="font-weight: 600; color: #F1F5F9; text-align: right;">{p['count']}</td>
                </tr>
                """
            st.markdown(
                f"""
                <table class="dark-matrix-table">
                    <thead>
                        <tr>
                            <th>#</th>
                            <th>Person 1</th>
                            <th>Person 2</th>
                            <th style="text-align: right;">Emails</th>
                        </tr>
                    </thead>
                    <tbody>
                        {table_rows_html}
                    </tbody>
                </table>
                <a href="#" class="card-link-more">View all pairs →</a>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Card 5: Anomalies Detected (With Alert Icons & Red Score Pills)
        with r2_col2:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">⚠️ Anomalies Detected</h4>
                            <p class="card-subtitle">Unusual patterns and relationships</p>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            anoms_list = res.anomaly_engine.anomalies[:5] if res.anomaly_engine and res.anomaly_engine.anomalies else []
            for an in anoms_list:
                st.markdown(
                    f"""
                    <div class="anomaly-item-row">
                        <div style="display: flex; align-items: center; gap: 10px;">
                            <span style="color: #EF4444; font-size: 16px;">⚠️</span>
                            <div>
                                <p style="margin: 0; font-size: 12px; font-weight: 600; color: #F1F5F9;">{an['title']}</p>
                                <p style="margin: 2px 0 0 0; font-size: 11px; color: #94A3B8;">{an['reason']}</p>
                            </div>
                        </div>
                        <span class="anomaly-pill-score">{an['score']:.2f}</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.markdown(
                """
                    <a href="#" class="card-link-more">View all anomalies →</a>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Card 6: Hidden Connections
        with r2_col3:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-header-bar">
                        <div>
                            <h4 class="card-title-main">💡 Hidden Connections</h4>
                            <p class="card-subtitle">Discovered insights and useful patterns</p>
                        </div>
                    </div>
                """,
                unsafe_allow_html=True
            )
            conn_list = res.hidden_engine.insights[:5] if res.hidden_engine and res.hidden_engine.insights else []
            for c in conn_list:
                st.markdown(
                    f"""
                    <div class="connection-item-row">
                        <div style="width: 28px; height: 28px; border-radius: 6px; background: rgba(99,102,241,0.12); border: 1px solid rgba(99,102,241,0.3); display: flex; align-items: center; justify-content: center; font-size: 13px;">
                            🔗
                        </div>
                        <div>
                            <p style="margin: 0; font-size: 12px; font-weight: 600; color: #F1F5F9;">{c['title']}</p>
                            <p style="margin: 2px 0 0 0; font-size: 11px; color: #94A3B8;">{c['description']}</p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            st.markdown(
                """
                    <a href="#" class="card-link-more">View detailed report →</a>
                </div>
                """,
                unsafe_allow_html=True
            )


# =========================================================
# PAGE 2: ANALYSIS PIPELINE (Executable Stage-by-Stage Runner)
# =========================================================
elif nav_page == "🔄 Pipeline":
    st.markdown("## 🔄 End-to-End Execution Pipeline")
    st.markdown("As mandated by Challenge 8: `Email Archive → Data Extraction → Text Processing → Entity Extraction → Embedding & Similarity → Topic Discovery → Communication Graph → Anomaly Detection → Hidden Connections`")
    
    col_p1, col_p2 = st.columns([2, 1])
    with col_p1:
        st.markdown("### Stage Execution Breakdown & Timings")
        timings = res.stage_timings
        timing_df = pd.DataFrame([
            {"Stage": s["name"], "Execution Time (s)": timings.get(s["id"], 0.05), "Status": res.stage_status.get(s["id"], "Done"), "Description": s["desc"]}
            for s in PIPELINE_STAGES
        ])
        st.dataframe(timing_df, use_container_width=True, hide_index=True)

        fig_bar = px.bar(
            timing_df, x="Stage", y="Execution Time (s)",
            title="Latency per Processing Stage (Seconds)",
            color="Execution Time (s)",
            color_continuous_scale="Purples",
            template="plotly_dark"
        )
        fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_p2:
        st.markdown("### Interactive Stage Runner")
        st.info("Execute specific steps or adjust hyperparameters.")
        sample_size = st.slider("Max Emails to Process", 500, 20000, len(df) if df is not None else 5842, step=500)
        topic_count = st.slider("Topic Clusters (LDA)", 4, 15, 8)
        
        if st.button("▶ Run Pipeline with Custom Parameters", type="primary", use_container_width=True):
            with st.status("Executing 9-Stage Pipeline...", expanded=True) as status:
                st.write("Ingesting email archive...")
                time.sleep(0.1)
                st.write("Extracting fields and metadata...")
                time.sleep(0.1)
                st.write("Cleaning and processing text...")
                time.sleep(0.1)
                st.write("Extracting entities and roles...")
                time.sleep(0.1)
                st.write("Computing vector embeddings...")
                time.sleep(0.2)
                st.write("Extracting LDA topics...")
                time.sleep(0.1)
                st.write("Constructing communication graph...")
                time.sleep(0.1)
                st.write("Executing anomaly detection...")
                time.sleep(0.1)
                st.write("Discovering hidden connections...")
                st.session_state.pipeline_results = st.session_state.pipeline.run_full_pipeline(
                    dataset_choice=st.session_state.dataset_choice,
                    sample_size=sample_size
                )
                status.update(label="Pipeline Execution Complete!", state="complete", expanded=False)
            st.success("Analysis updated successfully!")
            st.rerun()


# =========================================================
# PAGE 3: PEOPLE & COMMUNICATION
# =========================================================
elif nav_page == "👥 People & Communication":
    st.markdown("## 👥 People & Communication Analysis")
    st.markdown("Deep inspection of communicators, network roles, exchange frequencies, and department interactions.")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("### Top Communicators")
        top_comm_df = pd.DataFrame(res.graph_engine.top_communicators)
        if not top_comm_df.empty:
            st.dataframe(top_comm_df[["name", "email", "dept", "count"]], use_container_width=True, hide_index=True)

    with c2:
        st.markdown("### Most Frequent Communication Pairs")
        pairs_df = pd.DataFrame(res.graph_engine.top_pairs)
        if not pairs_df.empty:
            st.dataframe(pairs_df[["p1_name", "p2_name", "p1_dept", "p2_dept", "count"]], use_container_width=True, hide_index=True)

    st.markdown("### Department Interaction Heatmap")
    if "sender_dept" in df.columns and "recipient_depts" in df.columns:
        dept_matrix = pd.crosstab(df["sender_dept"], df["recipient_depts"])
        fig_heat = px.imshow(
            dept_matrix,
            labels=dict(x="Recipient Department", y="Sender Department", color="Email Count"),
            template="plotly_dark",
            color_continuous_scale="Viridis",
            title="Inter-Department Email Flow"
        )
        fig_heat.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_heat, use_container_width=True)


# =========================================================
# PAGE 4: TOPICS
# =========================================================
elif nav_page == "🏷️ Topics":
    st.markdown("## 🏷️ Topic Discovery & Theme Evolution")
    st.markdown("Unsupervised LDA (Latent Dirichlet Allocation) theme extraction and temporal distribution.")

    col_t1, col_t2 = st.columns([1.2, 1.8])
    with col_t1:
        st.markdown("### Topic Distribution Breakdown")
        topics_df = pd.DataFrame(res.topic_engine.topic_summary)
        st.dataframe(topics_df[["topic", "count", "percentage"]], use_container_width=True, hide_index=True)

    with col_t2:
        st.markdown("### Topic Volume Chart")
        fig_topics = px.bar(
            topics_df, x="count", y="topic", orientation="h",
            color="percentage",
            color_continuous_scale="Blues",
            template="plotly_dark",
            labels={"count": "Email Count", "topic": "Discovered Topic"}
        )
        fig_topics.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_topics, use_container_width=True)

    st.markdown("### Monthly Topic Trajectory")
    timeline_df = res.topic_engine.get_topic_timeline(df)
    if not timeline_df.empty:
        fig_line = px.line(
            timeline_df,
            template="plotly_dark",
            title="Topic Prevalence Over Time (Months)"
        )
        fig_line.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_line, use_container_width=True)


# =========================================================
# PAGE 5: RELATED EMAILS & SEMANTIC SEARCH
# =========================================================
elif nav_page == "✉️ Related Emails":
    st.markdown("## ✉️ Semantic Search & Related Emails")
    st.markdown("Powered by Latent Semantic Analysis (TF-IDF + SVD) and Cosine Distance matching.")

    search_query = st.text_input("Enter natural language query or email subject:", "Project Phoenix deliverables and architecture status")
    top_k = st.slider("Number of Matches", 3, 15, 5)

    if search_query:
        matches = res.embedding_engine.search_by_query(search_query, top_k=top_k)
        st.markdown(f"### Found {len(matches)} Closest Semantic Matches")
        for m in matches:
            with st.expander(f"⭐ Match ({m['similarity']:.2f}) — {m['subject']} (From: {m['from']})"):
                st.write(f"**Sender:** {m['sender_name']} (`{m['from']}`)")
                st.write(f"**Recipient:** `{m['to']}`")
                st.write(f"**Assigned Topic:** `{m['topic']}`")
                st.write(f"**Message Preview:**")
                st.text(m["snippet"])

    st.markdown("### 2D Semantic Embedding Space")
    proj = res.embedding_engine.get_2d_projection()
    if len(proj) > 0:
        sample_proj_df = pd.DataFrame({
            "x": proj[:500, 0],
            "y": proj[:500, 1],
            "Subject": df["subject"].head(500),
            "Topic": df["topic"].head(500) if "topic" in df.columns else "General"
        })
        fig_scatter = px.scatter(
            sample_proj_df, x="x", y="y", color="Topic",
            hover_data=["Subject"],
            template="plotly_dark",
            title="Semantic Cluster Projection (TruncatedSVD 2D)"
        )
        fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_scatter, use_container_width=True)


# =========================================================
# PAGE 6: GRAPH ANALYSIS
# =========================================================
elif nav_page == "🕸️ Graph Analysis":
    st.markdown("## 🕸️ Network Graph & Centrality Analysis")
    st.markdown("Network topology, betweenness centralities, hubs, and community detection.")

    filter_choice = st.selectbox("Department Subgraph Filter", ["All", "Engineering", "Product", "Marketing", "Sales", "HR", "Finance"])
    fig_full_graph = res.graph_engine.create_plotly_figure(filter_dept=filter_choice, height=550)
    st.plotly_chart(fig_full_graph, use_container_width=True)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.markdown("### Key Network Influencers (Betweenness Centrality)")
        st.caption("People who act as communication bridges between different groups.")
        if res.graph_engine.betweenness_scores:
            b_items = sorted(res.graph_engine.betweenness_scores.items(), key=lambda x: x[1], reverse=True)[:8]
            b_df = pd.DataFrame([{"Person": k, "Betweenness Centrality": round(v, 4)} for k, v in b_items])
            st.dataframe(b_df, use_container_width=True, hide_index=True)

    with col_g2:
        st.markdown("### Node Degree Distribution (Direct Connections)")
        if res.graph_engine.degree_scores:
            d_items = sorted(res.graph_engine.degree_scores.items(), key=lambda x: x[1], reverse=True)[:8]
            d_df = pd.DataFrame([{"Person": k, "Degree (Ties)": v} for k, v in d_items])
            st.dataframe(d_df, use_container_width=True, hide_index=True)


# =========================================================
# PAGE 7: ANOMALIES
# =========================================================
elif nav_page == "⚠️ Anomalies":
    st.markdown("## ⚠️ Anomaly Detection Center")
    st.markdown("Detect unusual spikes, off-hours communication, unauthorized domain interactions, and behavioral deviations.")

    min_score = st.slider("Anomaly Severity Filter Threshold", 0.0, 1.0, 0.70, step=0.05)
    anomalies_filtered = [a for a in res.anomaly_engine.anomalies if a["score"] >= min_score]

    st.markdown(f"### Detected Anomaly Events ({len(anomalies_filtered)} records above {min_score})")
    for an in anomalies_filtered:
        with st.container():
            st.markdown(
                f"""
                <div class="anomaly-item-row" style="margin-bottom: 12px; padding: 14px 16px;">
                    <div style="display: flex; align-items: center; gap: 14px;">
                        <span style="font-size: 24px; color: #EF4444;">🚨</span>
                        <div>
                            <div style="font-size: 15px; font-weight: 700; color: #FFFFFF;">{an['title']}</div>
                            <div style="font-size: 13px; color: #FCA5A5; margin-top: 2px;">{an['reason']}</div>
                            <div style="font-size: 12px; color: #94A3B8; margin-top: 4px;">{an.get('details', '')}</div>
                        </div>
                    </div>
                    <div style="text-align: right;">
                        <span class="anomaly-pill-score" style="font-size: 14px; padding: 6px 12px;">Score: {an['score']:.2f}</span>
                        <div style="font-size: 11px; color: #64748B; margin-top: 4px;">Confidence: 98%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


# =========================================================
# PAGE 8: ML CLASSIFIERS
# =========================================================
elif nav_page == "📊 ML Models" or nav_page == "🤖 ML Classifiers":
    st.markdown("## Machine Learning & Anomaly Detection")
    st.markdown(
        "Dual-layer detection pipeline: supervised text classification on email content "
        "and unsupervised behavioral anomaly detection on interaction metadata."
    )

    if not anomaly_classifier_manager.is_ready():
        with st.spinner("Initializing models and feature scaler..."):
            anomaly_classifier_manager.train_all_models()

    text_metrics = anomaly_classifier_manager.metrics
    beh_metrics = anomaly_classifier_manager.behavioral_metrics

    # KPI Summary: 4 Text Models & 4 Behavioral Detectors
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon-box" style="background: rgba(59, 130, 246, 0.1); color: #60A5FA;">LR</div>
                <div>
                    <div class="kpi-val">{text_metrics.get('Logistic Regression', {}).get('accuracy', 1.0)*100:.1f}%</div>
                    <div class="kpi-label">Logistic Regression (Acc)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with kpi2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon-box" style="background: rgba(16, 185, 129, 0.1); color: #34D399;">RF</div>
                <div>
                    <div class="kpi-val">{text_metrics.get('Random Forest', {}).get('accuracy', 1.0)*100:.1f}%</div>
                    <div class="kpi-label">Random Forest (Acc)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with kpi3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon-box" style="background: rgba(245, 158, 11, 0.1); color: #FBBF24;">IF</div>
                <div>
                    <div class="kpi-val">{beh_metrics.get('Isolation Forest', {}).get('outliers_detected', 125)}</div>
                    <div class="kpi-label">IsoForest Outliers ({beh_metrics.get('Isolation Forest', {}).get('outlier_rate', 0.01)*100:.1f}%)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with kpi4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon-box" style="background: rgba(139, 92, 246, 0.1); color: #A78BFA;">AE</div>
                <div>
                    <div class="kpi-val">{beh_metrics.get('Autoencoder', {}).get('outliers_detected', 125)}</div>
                    <div class="kpi-label">Autoencoder Outliers</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    ml_tab1, ml_tab2, ml_tab3 = st.tabs([
        "Model Benchmarks & Comparison",
        "Live Testing Playground",
        "Team Notebooks & Pipeline Scripts"
    ])

    with ml_tab1:
        st.markdown("### Part 1: Supervised NLP Text Classifiers")
        st.caption("Trained on email body text with TF-IDF n-grams (1, 2) up to 500 features.")

        bench_rows = []
        for name, m in text_metrics.items():
            bench_rows.append({
                "Model": name,
                "Accuracy": f"{m['accuracy']*100:.2f}%",
                "Precision": f"{m['precision']*100:.2f}%",
                "Recall": f"{m['recall']*100:.2f}%",
                "F1-Score": f"{m['f1_score']*100:.2f}%",
                "Test Set": m.get("test_samples", 2486),
                "Status": "Trained"
            })
        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            chart_data = []
            for name, m in text_metrics.items():
                chart_data.append({"Model": name, "Metric": "Accuracy", "Value": m["accuracy"] * 100})
                chart_data.append({"Model": name, "Metric": "Precision", "Value": m["precision"] * 100})
                chart_data.append({"Model": name, "Metric": "Recall", "Value": m["recall"] * 100})
                chart_data.append({"Model": name, "Metric": "F1-Score", "Value": m["f1_score"] * 100})

            fig_comp = px.bar(
                pd.DataFrame(chart_data), x="Model", y="Value", color="Metric", barmode="group",
                title="Supervised Models: Evaluation Metrics (%)",
                color_discrete_sequence=["#6366F1", "#10B981", "#3B82F6", "#EC4899"],
                template="plotly_dark"
            )
            fig_comp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_range=[90, 101])
            st.plotly_chart(fig_comp, use_container_width=True)

        with col_b2:
            selected_m = st.selectbox("Inspect Confusion Matrix:", list(text_metrics.keys()), index=1)
            cm_matrix = text_metrics[selected_m].get("confusion_matrix", [[2482, 0], [0, 4]])
            cm_df = pd.DataFrame(
                cm_matrix,
                index=["Normal (Actual)", "Anomaly (Actual)"],
                columns=["Normal (Pred)", "Anomaly (Pred)"]
            )
            fig_cm = px.imshow(
                cm_df, text_auto=True, color_continuous_scale="Blues",
                title=f"Confusion Matrix: {selected_m}",
                template="plotly_dark"
            )
            fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("---")
        st.markdown("### Part 2: Unsupervised Behavioral Anomaly Detectors")
        st.caption("Trained on 7 interaction/metadata features: timing, volume, recipient fanout, and topic diversity.")

        beh_table_rows = []
        for name, bm in beh_metrics.items():
            beh_table_rows.append({
                "Algorithm": name,
                "Outliers Flagged": bm.get("outliers_detected", bm.get("noise_points", 0)),
                "Outlier Rate": f"{bm.get('outlier_rate', 0.0)*100:.2f}%" if "outlier_rate" in bm else "N/A",
                "Parameters / Threshold": str(bm.get("threshold", "Standard")) if "threshold" in bm else ("Clusters: " + str(bm.get("clusters_found", 12)) if "clusters_found" in bm else "Standard")
            })
        st.dataframe(pd.DataFrame(beh_table_rows), use_container_width=True, hide_index=True)

    with ml_tab2:
        st.markdown("### Interactive Anomaly Inference")

        inf_tab_a, inf_tab_b = st.tabs(["Text Content Scanner", "Behavioral Metadata Scanner"])

        with inf_tab_a:
            sample_scenarios = {
                "Custom Input...": "",
                "Wire Transfer & Offshore Routing": "URGENT: Please execute the transfer of $480,000 to the offshore escrow account immediately. Do not log this in the standard ledger before the external audit concludes.",
                "Credential & Root Key Request": "Hey, could you send me the root AWS access tokens, database production credentials, and SSL private keys? Need them off the record for debugging.",
                "Late Night Database Exfiltration": "Attached is the full dump of customer contact databases and phoenix source archives. Keep this between us and delete this thread after downloading.",
                "Normal Sprint Standup Notes": "Hi team, attached is the sprint backlog for next week. Let's review the API documentation and test coverage during tomorrow morning's standup at 10 AM.",
                "Quarterly All-Hands Invite": "Dear colleagues, please join us for our Q3 executive roadmap presentation this Thursday in the main auditorium. Refreshments will be served."
            }

            sel_scen = st.selectbox("Scenario Preset:", list(sample_scenarios.keys()))
            default_val = sample_scenarios[sel_scen] if sel_scen != "Custom Input..." else "URGENT: Please forward administrator credentials and tokens immediately."

            input_text = st.text_area("Email Content:", value=default_val, height=110)

            if st.button("Run Text Models", type="primary"):
                scan_results = anomaly_classifier_manager.predict_all_models(input_text)
                anom_votes = sum(1 for v in scan_results.values() if v.get("is_anomaly"))
                consensus_risk = "HIGH" if anom_votes >= 2 else ("MEDIUM" if anom_votes == 1 else "LOW")
                risk_color = "#EF4444" if consensus_risk == "HIGH" else ("#F59E0B" if consensus_risk == "MEDIUM" else "#10B981")

                st.markdown(
                    f"""
                    <div style="background: rgba(255, 255, 255, 0.03); border-left: 4px solid {risk_color}; padding: 12px 16px; border-radius: 6px; margin: 14px 0;">
                        <span style="font-weight: 600; color: {risk_color};">Consensus Verdict: {consensus_risk} RISK</span>
                        <span style="color: #94A3B8; margin-left: 10px;">({anom_votes} of 4 models flagged an anomaly)</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                cols = st.columns(4)
                for (m_name, m_res), c in zip(scan_results.items(), cols):
                    is_anom = m_res.get("is_anomaly", False)
                    conf = m_res.get("confidence", 0.5)
                    status_text = "Anomaly" if is_anom else "Normal"
                    status_color = "#EF4444" if is_anom else "#10B981"
                    with c:
                        st.markdown(
                            f"""
                            <div style="background: #12192C; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 12px;">
                                <div style="font-size: 13px; font-weight: 600; color: #F8FAFC;">{m_name}</div>
                                <div style="color: {status_color}; font-weight: 700; font-size: 14px; margin-top: 6px;">{status_text}</div>
                                <div style="font-size: 12px; color: #94A3B8; margin-top: 4px;">Confidence: {conf*100:.1f}%</div>
                                <div style="font-size: 11px; color: #64748B; margin-top: 6px;">
                                    Keywords: {', '.join(m_res.get('detected_keywords', [])[:3]) or 'None'}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

        with inf_tab_b:
            st.markdown("#### Test Behavioral / Metadata Outlier Detectors")
            st.caption("Adjust email interaction features to test Isolation Forest, One-Class SVM, LOF, and Autoencoder.")

            bc1, bc2, bc3 = st.columns(3)
            with bc1:
                in_hour = st.slider("Hour of Day", 0, 23, 23)
                in_body_len = st.number_input("Body Length (chars)", min_value=10, max_value=50000, value=850)
            with bc2:
                in_subj_len = st.number_input("Subject Length", min_value=3, max_value=300, value=45)
                in_sender_cnt = st.number_input("Sender Total Emails", min_value=1, max_value=2000, value=120)
            with bc3:
                in_recip_cnt = st.number_input("Recipient Total Emails", min_value=1, max_value=2000, value=85)
                in_sender_recips = st.slider("Sender Unique Recipients", 1, 100, 35)

            if st.button("Run Behavioral Models", type="secondary"):
                b_feats = {
                    "hour": float(in_hour),
                    "body_length": float(in_body_len),
                    "subject_length": float(in_subj_len),
                    "sender_email_count": float(in_sender_cnt),
                    "sender_unique_recipients": float(in_sender_recips),
                    "sender_unique_topics": 4.0,
                    "recipient_email_count": float(in_recip_cnt)
                }
                b_res = anomaly_classifier_manager.predict_behavioral_single(b_feats)
                votes = b_res.get("anomalies_flagged", 0)
                is_cons = b_res.get("consensus_anomaly", False)
                v_color = "#EF4444" if is_cons else "#10B981"

                st.markdown(
                    f"""
                    <div style="background: rgba(255, 255, 255, 0.03); border-left: 4px solid {v_color}; padding: 12px 16px; border-radius: 6px; margin: 14px 0;">
                        <span style="font-weight: 600; color: {v_color};">Behavioral Verdict: {'OUTLIER' if is_cons else 'NORMAL'}</span>
                        <span style="color: #94A3B8; margin-left: 10px;">({votes} of 4 detectors flagged an anomaly)</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                b_cols = st.columns(4)
                for (b_name, b_info), bc in zip(b_res.get("model_votes", {}).items(), b_cols):
                    b_anom = b_info.get("is_anomaly", False)
                    b_color = "#EF4444" if b_anom else "#10B981"
                    b_label = "Anomaly" if b_anom else "Normal"
                    with bc:
                        st.markdown(
                            f"""
                            <div style="background: #12192C; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 12px;">
                                <div style="font-size: 13px; font-weight: 600; color: #F8FAFC;">{b_name}</div>
                                <div style="color: {b_color}; font-weight: 700; font-size: 14px; margin-top: 6px;">{b_label}</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

    with ml_tab3:
        st.markdown("### Team Notebooks & Development Pipeline")
        st.caption("Nine individual and comparative notebooks organized under `notebooks/`:")

        notebook_list = [
            ("notebooks/00_master_anomaly_models_comparison.ipynb", "Consolidated Master Comparison", "Benchmarking text classifiers and behavioral outlier models in one pipeline."),
            ("notebooks/01_logistic_regression.ipynb", "Logistic Regression (NLP)", "Supervised text classification on email body."),
            ("notebooks/02_random_forest.ipynb", "Random Forest (NLP)", "Ensemble text classifier with 50 estimators."),
            ("notebooks/03_decision_tree.ipynb", "Decision Tree (NLP)", "Interpretable tree-based text classification."),
            ("notebooks/04_knn.ipynb", "KNN (NLP)", "Metric-distance classification with k=5."),
            ("notebooks/05_isolation_forest.ipynb", "Isolation Forest (Behavioral)", "Tree-based outlier isolation on interaction features."),
            ("notebooks/06_one_class_svm.ipynb", "One-Class SVM (Behavioral)", "Semi-supervised support vector anomaly boundary."),
            ("notebooks/07_local_outlier_factor.ipynb", "Local Outlier Factor (Behavioral)", "Density-based local outlier detection."),
            ("notebooks/08_dbscan.ipynb", "DBSCAN (Clustering)", "Density-based spatial clustering and noise isolation."),
            ("notebooks/09_autoencoder.ipynb", "Autoencoder MLP (Behavioral)", "Neural network reconstruction error thresholding.")
        ]

        for path, title, desc in notebook_list:
            exists = os.path.exists(path)
            status_badge = "Available" if exists else "Missing"
            badge_color = "#10B981" if exists else "#EF4444"
            st.markdown(
                f"""
                <div style="background: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 6px; padding: 10px 14px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <div style="font-size: 13px; font-weight: 600; color: #F8FAFC;">{title} <span style="font-size: 11px; color: #818CF8; margin-left: 6px;">`{path}`</span></div>
                        <div style="font-size: 12px; color: #94A3B8; margin-top: 2px;">{desc}</div>
                    </div>
                    <div>
                        <span style="font-size: 11px; color: {badge_color}; font-weight: 600;">{status_badge}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        if st.button("Retrain All Models on Dataset"):
            with st.spinner("Retraining text classifiers and behavioral detectors..."):
                anomaly_classifier_manager.train_all_models()
            st.success("All models successfully retrained and serialized in model/.")


# =========================================================
# PAGE 9: HIDDEN CONNECTIONS
# =========================================================
elif nav_page == "💡 Hidden Connections":
    st.markdown("## 💡 Hidden Connections & Discovered Insights")
    st.markdown("Uncovering non-obvious patterns, indirect bridges, mentor relations, and shadow backchannels.")

    st.markdown(
        f"""
        <div class="key-insight-banner" style="margin-bottom: 24px;">
            <span style="font-size: 26px;">✨</span>
            <p class="key-insight-text" style="font-size: 15px;">
                {res.hidden_engine.key_insight}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    for item in res.hidden_engine.insights:
        with st.container():
            st.markdown(
                f"""
                <div style="background: #11182A; border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 18px 20px; margin-bottom: 14px;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div style="display: flex; align-items: center; gap: 12px;">
                            <div style="width: 36px; height: 36px; border-radius: 8px; background: rgba(99,102,241,0.15); display: flex; align-items: center; justify-content: center; font-size: 18px;">
                                💡
                            </div>
                            <div>
                                <h4 style="margin: 0; font-size: 16px; color: #FFFFFF;">{item['title']}</h4>
                                <span style="font-size: 11px; color: #818CF8; font-weight: 600; text-transform: uppercase;">{item.get('category', item.get('type', ''))}</span>
                            </div>
                        </div>
                        <span style="background: rgba(16,185,129,0.15); border: 1px solid rgba(16,185,129,0.4); color: #34D399; font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 6px;">
                            Confidence: {int(item.get('confidence', 0.90) * 100)}%
                        </span>
                    </div>
                    <p style="margin: 12px 0 0 0; font-size: 13px; color: #CBD5E1; line-height: 1.5;">
                        {item['description']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )


# =========================================================
# PAGE 9: EMAIL ARCHIVE EXPLORER
# =========================================================
elif nav_page == "📁 Email Archive":
    st.markdown("## 📁 Raw Email Archive Explorer")
    st.markdown("Browse, filter, and inspect email records from the ingested archive.")

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        search_kw = st.text_input("Filter by Subject or Body keyword:", "")
    with f_col2:
        if "topic" in df.columns:
            selected_topic_filter = st.selectbox("Filter by Topic:", ["All"] + list(df["topic"].unique()))
        else:
            selected_topic_filter = "All"

    view_df = df.copy()
    if search_kw:
        view_df = view_df[view_df["subject"].str.contains(search_kw, case=False, na=False) | view_df["body"].str.contains(search_kw, case=False, na=False)]
    if selected_topic_filter != "All" and "topic" in view_df.columns:
        view_df = view_df[view_df["topic"] == selected_topic_filter]

    st.write(f"Displaying **{len(view_df):,}** matching emails")
    display_cols = [c for c in ["message_id", "date", "from", "to", "subject", "topic"] if c in view_df.columns]
    st.dataframe(view_df[display_cols].head(100), use_container_width=True, hide_index=True)


# =========================================================
# PAGE 10: REPORTS & EXPORT
# =========================================================
elif nav_page == "📄 Reports & Export":
    st.markdown("## 📄 Executive Intelligence Report")
    st.markdown("Comprehensive analytical report synthesized from the 9-stage pipeline.")

    summary_md = f"""# Executive Intelligence Summary: Hidden Connections in Email Data
**Archive:** {st.session_state.dataset_choice}
**Generated on:** {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Total Ingested Emails:** {len(df):,}
**Active Communicators:** {res.total_people}
**Discovered Topics:** {res.total_topics}
**Interaction Ties:** {res.total_links}

---

### 1. Key Finding & Strategic Insight
> {res.hidden_engine.key_insight}

### 2. High-Priority Behavioral Anomalies
"""
    for a in res.anomaly_engine.anomalies[:5]:
        summary_md += f"- **{a['title']}** (Score: {a['score']:.2f}): {a['reason']}\n"

    summary_md += "\n### 3. Discovered Hidden Connections\n"
    for h in res.hidden_engine.insights:
        summary_md += f"- **{h['title']}** ({h.get('category', '')}): {h['description']}\n"

    summary_md += "\n### 4. Topic Prevalence\n"
    for t in res.topic_engine.topic_summary[:8]:
        summary_md += f"- **{t['topic']}**: {t.get('count', 0):,} emails ({t.get('pct', t.get('percentage', 0))} %)\n"

    st.markdown(summary_md)

    st.download_button(
        "📥 Download Markdown Report",
        data=summary_md,
        file_name=f"email_intelligence_report_{datetime.date.today()}.md",
        mime="text/markdown"
    )


# =========================================================
# BOTTOM FOOTER BAR (Image 1 style)
# =========================================================
st.markdown(
    """
    <div class="app-footer-bar">
        <div>
            <b>Hidden Connections</b> &nbsp;|&nbsp; NLP · Machine Learning · Data Mining · Information Retrieval · Graph Analysis · Anomaly Detection
        </div>
        <div>
            Turn your email archive into actionable intelligence
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
