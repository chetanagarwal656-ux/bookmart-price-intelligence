"""
AI Agent: Orchestrates tools and answers pricing intelligence questions.
Uses LangChain with OpenRouter API (supports Claude + many other models).
"""

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage


def build_agent_tools(data_store: dict):

    @tool
    def get_pricing_recommendations(priority_filter: str = "ALL") -> str:
        """
        Get pricing recommendations for BookMart products.
        priority_filter: 'HIGH', 'MEDIUM', 'LOW', or 'ALL'
        """
        recs = data_store.get("recommendations")
        if recs is None or recs.empty:
            return "No recommendations available yet."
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
        """Get inventory alerts — critically low, out of stock, or stockout risk products."""
        inv = data_store.get("inventory_analysis")
        if inv is None or inv.empty:
            return "Inventory data not available."
        alerts = inv[inv["inventory_status"].isin(["CRITICAL", "OUT_OF_STOCK", "LOW"])]
        if alerts.empty:
            return "No inventory alerts. All products are healthy."
        lines = ["**Inventory Alerts:**\n"]
        for _, row in alerts.iterrows():
            lines.append(
                f"- **{row['title']}** | Status: {row['inventory_status']}\n"
                f"  Stock: {row['stock_level']} units | Reorder point: {row['reorder_point']}\n"
                f"  Lead time: {row['lead_time_days']} days | Days of supply: {row.get('days_of_supply', 'N/A')}\n"
            )
        return "\n".join(lines)

    @tool
    def get_competitor_comparison(product_id: str = "") -> str:
        """Get competitive price comparison. product_id: e.g. 'B001', or empty for all."""
        comp = data_store.get("competitor_matched")
        if comp is None or comp.empty:
            return "Competitor data not loaded yet."
        if product_id:
            comp = comp[comp["product_id"] == product_id.upper()]
        matched = comp[comp["competitor_price"].notna()]
        if matched.empty:
            return "No matched competitor prices found."
        lines = ["**Competitor Price Comparison:**\n"]
        for _, row in matched.iterrows():
            diff = row["price_diff_pct"]
            pos = "🔴 Overpriced" if diff > 10 else ("🟢 Underpriced" if diff < -10 else "🟡 Competitive")
            lines.append(
                f"- **{row['title']}**\n"
                f"  Our price: £{row['selling_price']:.2f} | Competitor: £{row['competitor_price']:.2f}\n"
                f"  Difference: {diff:+.1f}% | {pos}\n"
            )
        return "\n".join(lines)

    @tool
    def get_top_sellers(n: int = 5) -> str:
        """Get the top N best-selling products by revenue."""
        vel = data_store.get("sales_velocity")
        if vel is None or vel.empty:
            return "Sales data not available."
        lines = [f"**Top {n} Best Sellers:**\n"]
        for i, (_, row) in enumerate(vel.head(n).iterrows(), 1):
            trend = f"📈 +{row['trend_pct']:.1f}%" if row.get("trend_pct", 0) > 0 else f"📉 {row.get('trend_pct', 0):.1f}%"
            lines.append(
                f"{i}. **{row['title']}** — Revenue: £{row['total_revenue']:,.2f} | "
                f"Avg daily: {row['avg_daily_units']:.1f} units | Trend: {trend}\n"
            )
        return "\n".join(lines)

    @tool
    def get_margin_analysis() -> str:
        """Get margin analysis — identify products below the 25% target margin."""
        prods = data_store.get("products")
        if prods is None or prods.empty:
            return "Product data not available."
        df = prods.copy()
        df["margin_pct"] = ((df["selling_price"] - df["cost_price"]) / df["selling_price"] * 100).round(1)
        df["min_viable_price"] = (df["cost_price"] / 0.75).round(2)
        below = df[df["margin_pct"] < 25]
        lines = ["**Margin Analysis:**\n", f"Products below 25% margin: {len(below)}/{len(df)}\n"]
        for _, row in below.iterrows():
            lines.append(
                f"- **{row['title']}**: {row['margin_pct']:.1f}% → raise to £{row['min_viable_price']:.2f}"
            )
        ok = df[df["margin_pct"] >= 25]
        lines.append(f"\nAvg margin (compliant): {ok['margin_pct'].mean():.1f}%")
        return "\n".join(lines)

    return [get_pricing_recommendations, get_inventory_alerts,
            get_competitor_comparison, get_top_sellers, get_margin_analysis]


SYSTEM_PROMPT = """You are BookMart's AI Pricing Intelligence Analyst.
Help the team make smart, data-driven pricing and inventory decisions.
Always use tools to ground answers in real data. Be specific with numbers.
Highlight urgency clearly. Format responses in readable markdown with emojis."""


class PricingAgent:
    def __init__(self, data_store: dict, api_key: str):
        self.data_store = data_store
        self.tools = build_agent_tools(data_store)
        self.llm = ChatOpenAI(
            model="anthropic/claude-3.5-sonnet",
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            max_tokens=2048,
        ).bind_tools(self.tools)
        self.history = []

    def _execute_tool(self, tool_name: str, tool_input: dict) -> str:
        tool_map = {t.name: t for t in self.tools}
        if tool_name in tool_map:
            try:
                return str(tool_map[tool_name].invoke(tool_input))
            except Exception as e:
                return f"Tool error: {e}"
        return f"Unknown tool: {tool_name}"

    def chat(self, user_message: str) -> str:
        self.history.append(HumanMessage(content=user_message))
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + self.history
        for _ in range(5):
            response = self.llm.invoke(messages)
            messages.append(response)
            if not response.tool_calls:
                self.history.append(response)
                return response.content
            for tc in response.tool_calls:
                result = self._execute_tool(tc["name"], tc["args"])
                messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))
        final = self.llm.invoke(messages)
        self.history.append(final)
        return final.content

    def reset_history(self):
        self.history = []
