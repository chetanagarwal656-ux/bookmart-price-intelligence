"""
BookMart – E-commerce Price Intelligence System
AI-powered competitive pricing, inventory & sales analysis via AI Agents.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from tools.scraper import scrape_all_books, match_competitor_prices
from tools.analysis import (
    assess_inventory_health,
    predict_stockouts,
    calculate_sales_velocity,
    generate_pricing_recommendations,
)
from utils.helpers import (
    load_products,
    load_inventory,
    load_sales,
    format_currency,
    priority_badge,
    status_badge,
)

# ─────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────
st.set_page_config(
    page_title="BookMart – Price Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
    }
    .alert-high   { border-left: 4px solid #f38ba8; }
    .alert-medium { border-left: 4px solid #fab387; }
    .alert-low    { border-left: 4px solid #a6e3a1; }
    .chat-user     { background:#313244; border-radius:10px; padding:0.7rem 1rem; margin:0.4rem 0; }
    .chat-agent    { background:#1e1e2e; border-radius:10px; padding:0.7rem 1rem; margin:0.4rem 0; border-left:3px solid #89b4fa; }
    h1 { color: #cdd6f4 !important; }
    .stButton > button { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/book.png", width=60)
    st.title("BookMart PriceIQ")
    st.caption("AI-Powered Price Intelligence")
    st.divider()

    api_key = st.text_input(
        "🔑 Anthropic API Key",
        type="password",
        help="Required for AI Agent chat. Get yours at console.anthropic.com",
        value=os.environ.get("ANTHROPIC_API_KEY", ""),
    )

    st.divider()
    st.subheader("⚙️ Scraper Settings")
    max_pages = st.slider("Pages to scrape", 1, 20, 5,
                          help="More pages = more competitor data but slower")

    st.divider()
    run_analysis = st.button("🚀 Run Full Analysis", type="primary", use_container_width=True)
    st.caption("Scrapes competitor prices & generates all insights")

# ─────────────────────────────────────────
# Session state
# ─────────────────────────────────────────
for key in ["data_store", "analysis_done", "chat_history"]:
    if key not in st.session_state:
        st.session_state[key] = {} if key == "data_store" else (False if key == "analysis_done" else [])

# ─────────────────────────────────────────
# Run Analysis Pipeline
# ─────────────────────────────────────────
if run_analysis:
    with st.spinner("Loading internal data…"):
        products = load_products()
        inventory = load_inventory()
        sales = load_sales()
        st.session_state.data_store["products"] = products
        st.session_state.data_store["inventory"] = inventory
        st.session_state.data_store["sales"] = sales

    st.info(f"📦 Scraping competitor prices from books.toscrape.com ({max_pages} pages)…")
    progress_bar = st.progress(0)
    status_text = st.empty()

    def scrape_progress(page, total):
        progress_bar.progress(page / total)
        status_text.text(f"Scraping page {page}/{total}…")

    competitor_df = scrape_all_books(max_pages=max_pages, progress_callback=scrape_progress)
    progress_bar.empty()
    status_text.empty()

    if competitor_df.empty:
        st.error("❌ Could not reach books.toscrape.com. Check your internet connection.")
        st.stop()

    with st.spinner("Matching products & running analysis…"):
        competitor_matched = match_competitor_prices(products, competitor_df)
        inventory_analysis = assess_inventory_health(inventory)
        stockout_df = predict_stockouts(inventory_analysis, sales)
        inventory_analysis = inventory_analysis.merge(
            stockout_df[["product_id", "days_of_supply", "stockout_risk", "units_needed", "daily_velocity"]],
            on="product_id", how="left"
        )
        sales_velocity = calculate_sales_velocity(sales)
        recommendations = generate_pricing_recommendations(
            products, competitor_matched, inventory_analysis, sales_velocity
        )

        st.session_state.data_store.update({
            "competitor_df": competitor_df,
            "competitor_matched": competitor_matched,
            "inventory_analysis": inventory_analysis,
            "sales_velocity": sales_velocity,
            "recommendations": recommendations,
        })
        st.session_state.analysis_done = True

    st.success(f"✅ Analysis complete! Scraped {len(competitor_df)} competitor books, matched {competitor_matched['competitor_price'].notna().sum()} products.")

# ─────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dashboard",
    "💰 Pricing",
    "📦 Inventory",
    "📈 Sales",
    "🤖 AI Agent",
])

ds = st.session_state.data_store

# ═══════════════════════════════════════
# TAB 1 — DASHBOARD
# ═══════════════════════════════════════
with tab1:
    st.header("📊 Executive Dashboard")

    if not st.session_state.analysis_done:
        st.info("👈 Click **Run Full Analysis** in the sidebar to get started.")
        st.markdown("""
        ### What this system does:
        - 🌐 **Scrapes** live competitor prices from books.toscrape.com
        - 🔍 **Fuzzy-matches** competitor titles to your catalog
        - 📦 **Analyses** inventory health & predicts stockouts
        - 📈 **Calculates** sales velocity & trends
        - 💡 **Generates** AI-powered pricing recommendations
        - 🤖 **Answers** natural language questions via AI Agent
        """)
    else:
        recs = ds["recommendations"]
        inv = ds["inventory_analysis"]
        matched = ds["competitor_matched"]

        # KPI row
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Total Products", len(ds["products"]))
        with col2:
            high_priority = len(recs[recs["priority"] == "HIGH"])
            st.metric("⚠️ High Priority Actions", high_priority, delta=None)
        with col3:
            critical = len(inv[inv["inventory_status"].isin(["CRITICAL", "OUT_OF_STOCK"])])
            st.metric("🔴 Critical Stock Items", critical)
        with col4:
            matched_count = matched["competitor_price"].notna().sum()
            st.metric("🔍 Competitor Matches", f"{matched_count}/{len(matched)}")
        with col5:
            total_rev = ds["sales"]["revenue"].sum()
            st.metric("💷 Total Revenue (Period)", f"£{total_rev:,.0f}")

        st.divider()

        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Priority Action Summary")
            priority_counts = recs["priority"].value_counts().reset_index()
            priority_counts.columns = ["Priority", "Count"]
            color_map = {"HIGH": "#f38ba8", "MEDIUM": "#fab387", "LOW": "#a6e3a1"}
            fig = px.bar(
                priority_counts, x="Priority", y="Count",
                color="Priority", color_discrete_map=color_map,
                text="Count", title="Recommendations by Priority"
            )
            fig.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.subheader("Inventory Health Distribution")
            inv_counts = inv["inventory_status"].value_counts().reset_index()
            inv_counts.columns = ["Status", "Count"]
            inv_color_map = {
                "HEALTHY": "#a6e3a1", "LOW": "#f9e2af", "CRITICAL": "#fab387",
                "OUT_OF_STOCK": "#f38ba8", "OVERSTOCKED": "#89b4fa"
            }
            fig2 = px.pie(
                inv_counts, names="Status", values="Count",
                color="Status", color_discrete_map=inv_color_map,
                title="Inventory Health"
            )
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True)

        # Top urgent actions
        st.subheader("🚨 Top Urgent Actions")
        urgent = recs[recs["priority"] == "HIGH"][["title", "current_price", "suggested_price", "action", "inventory_status"]].head(5)
        if not urgent.empty:
            for _, row in urgent.iterrows():
                st.markdown(f"""
                <div class="metric-card alert-high">
                <b>🔴 {row['title']}</b><br>
                £{row['current_price']:.2f} → £{row['suggested_price']:.2f} | Status: {row['inventory_status']}<br>
                <small>{row['action']}</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("No high-priority actions needed! 🎉")

# ═══════════════════════════════════════
# TAB 2 — PRICING
# ═══════════════════════════════════════
with tab2:
    st.header("💰 Pricing Intelligence")

    if not st.session_state.analysis_done:
        st.info("Run the analysis first to see pricing data.")
    else:
        recs = ds["recommendations"]
        matched = ds["competitor_matched"]

        # Filter
        priority_filter = st.selectbox("Filter by priority", ["ALL", "HIGH", "MEDIUM", "LOW"])
        display_recs = recs if priority_filter == "ALL" else recs[recs["priority"] == priority_filter]

        # Table
        st.subheader("📋 Pricing Recommendations")
        display_df = display_recs[[
            "product_id", "title", "current_price", "suggested_price",
            "margin_pct", "expected_margin_pct", "competitor_price",
            "price_diff_pct", "priority", "action"
        ]].copy()
        display_df["priority"] = display_df["priority"].map(priority_badge)
        display_df.columns = [
            "ID", "Title", "Current £", "Suggested £",
            "Current Margin%", "New Margin%", "Competitor £",
            "Diff vs Comp%", "Priority", "Recommended Action"
        ]
        st.dataframe(display_df, use_container_width=True, height=350)

        st.divider()

        # Competitor price scatter
        st.subheader("🔍 Competitor Price Positioning")
        comp_data = matched[matched["competitor_price"].notna()].copy()
        if not comp_data.empty:
            comp_data["positioning"] = comp_data["price_diff_pct"].apply(
                lambda x: "Overpriced" if x > 10 else ("Underpriced" if x < -10 else "Competitive")
            )
            fig = px.scatter(
                comp_data, x="competitor_price", y="selling_price",
                color="positioning", text="title",
                color_discrete_map={
                    "Overpriced": "#f38ba8", "Underpriced": "#a6e3a1", "Competitive": "#89b4fa"
                },
                labels={"competitor_price": "Competitor Price (£)", "selling_price": "Our Price (£)"},
                title="Our Price vs Competitor Price"
            )
            # 1:1 line
            max_val = max(comp_data["competitor_price"].max(), comp_data["selling_price"].max()) + 5
            fig.add_trace(go.Scatter(
                x=[0, max_val], y=[0, max_val],
                mode="lines", name="Parity Line",
                line=dict(dash="dash", color="gray")
            ))
            fig.update_traces(textposition="top center")
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        # Margin analysis
        st.subheader("📊 Margin Analysis")
        prods = ds["products"].copy()
        prods["margin_pct"] = ((prods["selling_price"] - prods["cost_price"]) / prods["selling_price"] * 100).round(1)
        prods["margin_ok"] = prods["margin_pct"] >= 25

        fig3 = px.bar(
            prods.sort_values("margin_pct"), x="title", y="margin_pct",
            color="margin_ok",
            color_discrete_map={True: "#a6e3a1", False: "#f38ba8"},
            labels={"margin_pct": "Gross Margin %", "title": "Product"},
            title="Gross Margin by Product (25% target line)"
        )
        fig3.add_hline(y=25, line_dash="dash", line_color="yellow", annotation_text="25% Target")
        fig3.update_layout(xaxis_tickangle=-45, showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)

# ═══════════════════════════════════════
# TAB 3 — INVENTORY
# ═══════════════════════════════════════
with tab3:
    st.header("📦 Inventory Management")

    if not st.session_state.analysis_done:
        st.info("Run the analysis first to see inventory data.")
    else:
        inv = ds["inventory_analysis"].copy()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🟢 Healthy", len(inv[inv["inventory_status"] == "HEALTHY"]))
        with col2:
            st.metric("🟡 Low", len(inv[inv["inventory_status"] == "LOW"]))
        with col3:
            st.metric("🔴 Critical", len(inv[inv["inventory_status"].isin(["CRITICAL", "OUT_OF_STOCK"])]))
        with col4:
            at_risk = inv["stockout_risk"].sum() if "stockout_risk" in inv.columns else 0
            st.metric("⚠️ Stockout Risk (14d)", int(at_risk))

        st.divider()

        # Inventory table
        st.subheader("📋 Full Inventory Status")
        cols_to_show = ["product_id", "title", "stock_level", "reorder_point",
                        "inventory_status", "days_of_supply", "units_needed",
                        "lead_time_days", "supplier", "warehouse_location"]
        available_cols = [c for c in cols_to_show if c in inv.columns]
        display_inv = inv[available_cols].copy()
        display_inv["inventory_status"] = display_inv["inventory_status"].map(status_badge)
        st.dataframe(display_inv, use_container_width=True, height=400)

        st.divider()

        # Days of supply chart
        if "days_of_supply" in inv.columns:
            st.subheader("⏳ Days of Supply by Product")
            dos_df = inv[["title", "days_of_supply", "inventory_status"]].dropna(subset=["days_of_supply"])
            dos_df = dos_df.sort_values("days_of_supply")
            dos_df["color"] = dos_df["inventory_status"].map({
                "CRITICAL": "#f38ba8", "LOW": "#fab387",
                "HEALTHY": "#a6e3a1", "OVERSTOCKED": "#89b4fa", "OUT_OF_STOCK": "#cba6f7"
            }).fillna("#89dceb")
            fig = px.bar(
                dos_df, x="days_of_supply", y="title", orientation="h",
                color="inventory_status",
                color_discrete_map={
                    "CRITICAL": "#f38ba8", "LOW": "#fab387",
                    "HEALTHY": "#a6e3a1", "OVERSTOCKED": "#89b4fa"
                },
                labels={"days_of_supply": "Days of Supply", "title": ""},
                title="Estimated Days of Supply (14-day stockout threshold)"
            )
            fig.add_vline(x=14, line_dash="dash", line_color="yellow",
                          annotation_text="14-day risk threshold")
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", height=500)
            st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════
# TAB 4 — SALES
# ═══════════════════════════════════════
with tab4:
    st.header("📈 Sales Intelligence")

    if not st.session_state.analysis_done:
        st.info("Run the analysis first to see sales data.")
    else:
        sales = ds["sales"]
        vel = ds["sales_velocity"]

        # Revenue over time
        st.subheader("💷 Daily Revenue Trend")
        daily_rev = sales.groupby("date")["revenue"].sum().reset_index()
        fig = px.line(
            daily_rev, x="date", y="revenue",
            labels={"revenue": "Revenue (£)", "date": "Date"},
            title="Daily Revenue"
        )
        fig.update_traces(line_color="#89b4fa")
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("🏆 Top Products by Revenue")
            top = vel.head(8)
            fig2 = px.bar(
                top, x="total_revenue", y="title", orientation="h",
                color="total_revenue", color_continuous_scale="Blues",
                labels={"total_revenue": "Revenue (£)", "title": ""},
                title="Revenue by Product"
            )
            fig2.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True)

        with col_right:
            st.subheader("📊 Sales Velocity & Trend")
            vel_display = vel[["title", "avg_daily_units", "trend_pct"]].copy()
            vel_display.columns = ["Product", "Avg Daily Units", "Trend %"]
            vel_display["Trend %"] = vel_display["Trend %"].round(1)

            def color_trend(val):
                color = "color: #a6e3a1" if val > 0 else "color: #f38ba8"
                return color

            styled = vel_display.style.applymap(color_trend, subset=["Trend %"])
            st.dataframe(styled, use_container_width=True, height=350)

        # Category revenue
        st.subheader("📂 Revenue by Customer Segment")
        seg_rev = sales.groupby(["date", "customer_segment"])["revenue"].sum().reset_index()
        fig3 = px.area(
            seg_rev, x="date", y="revenue", color="customer_segment",
            color_discrete_map={"Retail": "#89b4fa", "B2B": "#a6e3a1"},
            labels={"revenue": "Revenue (£)", "date": "Date"},
            title="Revenue by Segment Over Time"
        )
        fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)

# ═══════════════════════════════════════
# TAB 5 — AI AGENT CHAT
# ═══════════════════════════════════════
with tab5:
    st.header("🤖 AI Pricing Agent")
    st.caption("Ask anything about your pricing, inventory, competitors, or sales data.")

    if not st.session_state.analysis_done:
        st.warning("⚠️ Please run the full analysis first (sidebar button).")
    elif not api_key:
        st.warning("⚠️ Please enter your Anthropic API key in the sidebar.")
    else:
        # Initialise agent
        if "agent" not in st.session_state or st.session_state.get("_api_key") != api_key:
            try:
                from agents.pricing_agent import PricingAgent
                st.session_state.agent = PricingAgent(ds, api_key)
                st.session_state._api_key = api_key
            except Exception as e:
                st.error(f"Failed to initialise agent: {e}")
                st.stop()

        # Suggested questions
        st.subheader("💡 Suggested Questions")
        q_cols = st.columns(3)
        suggestions = [
            "What are the most urgent pricing actions?",
            "Which products are at risk of stocking out?",
            "Where are we most overpriced vs competitors?",
            "Which products have the best sales momentum?",
            "Summarise our overall margin health.",
            "Give me a full executive pricing brief.",
        ]
        for i, q in enumerate(suggestions):
            if q_cols[i % 3].button(q, use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": q})
                with st.spinner("Agent thinking…"):
                    reply = st.session_state.agent.chat(q)
                st.session_state.chat_history.append({"role": "agent", "content": reply})

        st.divider()

        # Chat history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-user">👤 <b>You:</b> {msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-agent">🤖 <b>Agent:</b><br>{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )

        # Input
        with st.form("chat_form", clear_on_submit=True):
            user_input = st.text_input("Ask the agent…", placeholder="e.g. Which books should I reprice today?")
            submitted = st.form_submit_button("Send 📨", type="primary")

        if submitted and user_input:
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            with st.spinner("Agent is analysing…"):
                reply = st.session_state.agent.chat(user_input)
            st.session_state.chat_history.append({"role": "agent", "content": reply})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                if "agent" in st.session_state:
                    st.session_state.agent.reset_history()
                st.rerun()
