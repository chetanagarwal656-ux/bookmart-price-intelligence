"""
AI Agent: Orchestrates tools and answers pricing intelligence questions.
Uses LangChain with tool-calling capabilities.
"""

import json
import pandas as pd
from langchain_anthropic import ChatAnthropic
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


# ─────────────────────────────────────────
# Tool definitions for the agent
# ─────────────────────────────────────────

def build_agent_tools(data_store: dict):
    """
    Build LangChain tools backed by the loaded data_store.
    data_store keys: products, inventory, sales, competitor, recommendations
    """

    @tool
    def get_pricing_recommendations(priority_filter: str = "ALL") -> str:
        """
        Get pricing recommendations for BookMart products.
        priority_filter: 'HIGH', 'MEDIUM', 'LOW', or 'ALL'
        Returns a summary of recommended price changes.
        """
        recs = data_store.get("recommendations")
        if recs is None or recs.empty:
            return "No recommendations available yet. Please run the full analysis first."

        if priority_filter.upper() != "ALL":
            recs = recs[recs["priority"] == priority_filter.upper()]

        if recs.empty:
            return f"No {priority_filter} priority recommendations found."

        lines = [f"**{priority_filter} Priority Pricing Recommendations:**\n"]
        for _, row in recs.iterrows():
            lines.append(
                f"- **{row['title']}** (ID: {row['product_id']})\n"
                f"  Current: £{row['current_price']:.2f} → Suggested: £{row['suggested_price']:.2f}\n"
                f"  Margin: {row['expected_margin_pct']:.1f}% | Status: {row['inventory_status']}\n"
                f"  Action: {row['action']}\n"
            )
        return "\n".join(lines)

    @tool
    def get_inventory_alerts() -> str:
        """
        Get inventory alerts — products that are critically low, out of stock, or at stockout risk.
        """
        inv = data_store.get("inventory_analysis")
        if inv is None or inv.empty:
            return "Inventory data not available."

        alerts = inv[inv["inventory_status"].isin(["CRITICAL", "OUT_OF_STOCK", "LOW"])]
        if alerts.empty:
            return "No inventory alerts. All products are at healthy levels."

        lines = ["**Inventory Alerts:**\n"]
        for _, row in alerts.iterrows():
            lines.append(
                f"- **{row['title']}** | Status: {row['inventory_status']}\n"
                f"  Stock: {row['stock_level']} units | Reorder point: {row['reorder_point']}\n"
                f"  Supplier lead time: {row['lead_time_days']} days\n"
                f"  Days of supply: {row.get('days_of_supply', 'N/A')}\n"
            )
        return "\n".join(lines)

    @tool
    def get_competitor_comparison(product_id: str = "") -> str:
        """
        Get competitive price comparison for a specific product or all products.
        product_id: e.g. 'B001', or leave empty for full overview.
        """
        comp = data_store.get("competitor_matched")
        if comp is None or comp.empty:
            return "Competitor data not loaded yet."

        if product_id:
            comp = comp[comp["product_id"] == product_id.upper()]
            if comp.empty:
                return f"Product {product_id} not found."

        matched = comp[comp["competitor_price"].notna()]
        if matched.empty:
            return "No matched competitor prices found."

        lines = ["**Competitor Price Comparison:**\n"]
        for _, row in matched.iterrows():
            diff = row["price_diff_pct"]
            positioning = (
                "🔴 Overpriced" if diff > 10
                else "🟢 Underpriced" if diff < -10
                else "🟡 Competitive"
            )
            lines.append(
                f"- **{row['title']}**\n"
                f"  Our price: £{row['selling_price']:.2f} | Competitor: £{row['competitor_price']:.2f}\n"
                f"  Difference: {diff:+.1f}% | {positioning}\n"
                f"  Match confidence: {row['match_score']:.0%}\n"
            )
        return "\n".join(lines)

    @tool
    def get_top_sellers(n: int = 5) -> str:
        """
        Get the top N best-selling products by revenue.
        """
        vel = data_store.get("sales_velocity")
        if vel is None or vel.empty:
            return "Sales data not available."

        top = vel.head(n)
        lines = [f"**Top {n} Best Sellers:**\n"]
        for i, (_, row) in enumerate(top.iterrows(), 1):
            trend = (
                f"📈 +{row['trend_pct']:.1f}%"
                if row.get("trend_pct", 0) > 0
                else f"📉 {row.get('trend_pct', 0):.1f}%"
            )
            lines.append(
                f"{i}. **{row['title']}**\n"
                f"   Revenue: £{row['total_revenue']:,.2f} | "
                f"Avg daily sales: {row['avg_daily_units']:.1f} units | Trend: {trend}\n"
            )
        return "\n".join(lines)

    @tool
    def get_margin_analysis() -> str:
        """
        Get margin analysis — identify products below the 25% target margin.
        """
        prods = data_store.get("products")
        if prods is None or prods.empty:
            return "Product data not available."

        df = prods.copy()
        df["margin_pct"] = ((df["selling_price"] - df["cost_price"]) / df["selling_price"] * 100).round(1)
        df["min_viable_price"] = (df["cost_price"] / 0.75).round(2)

        below = df[df["margin_pct"] < 25]
        lines = ["**Margin Analysis:**\n"]
        lines.append(f"Products below 25% margin target: {len(below)}/{len(df)}\n")

        if not below.empty:
            lines.append("**⚠️ Products Needing Margin Fix:**")
            for _, row in below.iterrows():
                lines.append(
                    f"- **{row['title']}**: {row['margin_pct']:.1f}% margin | "
                    f"Raise to min £{row['min_viable_price']:.2f} (currently £{row['selling_price']:.2f})"
                )

        ok = df[df["margin_pct"] >= 25]
        avg_margin = ok["margin_pct"].mean()
        lines.append(f"\nAverage margin (compliant products): {avg_margin:.1f}%")
        return "\n".join(lines)

    return [
        get_pricing_recommendations,
        get_inventory_alerts,
        get_competitor_comparison,
        get_top_sellers,
        get_margin_analysis,
    ]


# ─────────────────────────────────────────
# Agent runner
# ─────────────────────────────────────────

SYSTEM_PROMPT = """You are BookMart's AI Pricing Intelligence Analyst. You help the team make 
smart, data-driven pricing and inventory decisions.

You have access to tools that can retrieve:
- Pricing recommendations (by priority)
- Inventory alerts and stockout risks
- Competitor price comparisons
- Top-selling products
- Margin analysis

Always ground your answers in the data from the tools. Be specific with numbers and actionable.
When there is urgency (critical stock, high price discrepancy), highlight it clearly.
Format responses in clear, readable markdown with emojis where helpful.
"""


class PricingAgent:
    def __init__(self, data_store: dict, api_key: str):
        self.data_store = data_store
        self.tools = build_agent_tools(data_store)
        self.llm = ChatAnthropic(
            model="claude-sonnet-4-20250514",
            api_key=api_key,
            max_tokens=2048,
        ).bind_tools(self.tools)
        self.history = []

    def _execute_tool(self, tool_name: str, tool_input: dict) -> str:
        tool_map = {t.name: t for t in self.tools}
        if tool_name in tool_map:
            try:
                result = tool_map[tool_name].invoke(tool_input)
                return str(result)
            except Exception as e:
                return f"Tool error: {e}"
        return f"Unknown tool: {tool_name}"

    def chat(self, user_message: str) -> str:
        """Send a message and get a response using tool-calling."""
        self.history.append(HumanMessage(content=user_message))
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + self.history

        # Agentic loop
        for _ in range(5):  # max iterations
            response = self.llm.invoke(messages)
            messages.append(response)

            # If no tool calls, we're done
            if not response.tool_calls:
                self.history.append(response)
                return response.content

            # Execute all tool calls
            from langchain_core.messages import ToolMessage
            for tc in response.tool_calls:
                result = self._execute_tool(tc["name"], tc["args"])
                messages.append(
                    ToolMessage(content=result, tool_call_id=tc["id"])
                )

        # Fallback: get final answer
        final = self.llm.invoke(messages)
        self.history.append(final)
        return final.content

    def reset_history(self):
        self.history = []
