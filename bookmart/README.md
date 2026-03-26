# 📚 BookMart – E-commerce Price Intelligence System

> An AI-powered Streamlit application that automates competitor price monitoring, analyses internal inventory & sales, and generates data-driven pricing recommendations using AI Agents.

---

## ⚡ Quick Start (For Evaluators)

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/bookmart-price-intelligence.git
cd bookmart-price-intelligence

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

**Then in the browser:**
1. Paste your **Anthropic API Key** in the left sidebar
2. Click **"🚀 Run Full Analysis"** — this scrapes live competitor data & runs all analysis
3. Explore the 5 tabs: Dashboard → Pricing → Inventory → Sales → AI Agent
4. In the **AI Agent tab**, try asking: *"What are the most urgent pricing actions?"*

> **Note:** An Anthropic API key is only needed for the AI Agent chat tab. All other tabs (Dashboard, Pricing, Inventory, Sales) work without it.

---

## 🏗️ Architecture Overview

```
bookmart/
├── app.py                    # Main Streamlit application (entry point)
├── requirements.txt
├── data/
│   ├── products.csv          # BookMart product catalog
│   ├── inventory.csv         # Current stock levels & reorder info
│   └── sales_history.csv     # Historical transaction data
├── tools/
│   ├── scraper.py            # Web scraper: books.toscrape.com + fuzzy matching
│   └── analysis.py           # Inventory health, sales velocity, pricing logic
├── agents/
│   └── pricing_agent.py      # LangChain AI Agent with tool-calling
└── utils/
    └── helpers.py            # Data loaders, formatters
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/bookmart-price-intelligence.git
cd bookmart-price-intelligence
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Up API Key (Optional — for AI Agent chat)
```bash
export ANTHROPIC_API_KEY=your_key_here
# OR enter it directly in the Streamlit sidebar
```

### 4. Run the App
```bash
streamlit run app.py
```

---

## 🔧 How It Works

### Step 1 — Click "Run Full Analysis" in the Sidebar

This triggers the full pipeline:

1. **Load internal data** — products, inventory, sales CSVs
2. **Scrape competitor prices** — fetches live data from `books.toscrape.com`
3. **Fuzzy-match products** — aligns competitor titles to BookMart catalog using `SequenceMatcher`
4. **Assess inventory health** — classifies each product: HEALTHY / LOW / CRITICAL / OVERSTOCKED
5. **Predict stockouts** — estimates days of supply using daily sales velocity
6. **Calculate sales velocity** — per-product revenue, trend, average daily units
7. **Generate recommendations** — applies business rules to produce prioritised actions

### Step 2 — Explore the Tabs

| Tab | What you'll find |
|-----|-----------------|
| 📊 Dashboard | KPI overview, urgent actions, priority chart |
| 💰 Pricing | Competitor comparison, margin analysis, recommended prices |
| 📦 Inventory | Health table, days-of-supply chart, stockout alerts |
| 📈 Sales | Revenue trend, top sellers, segment breakdown |
| 🤖 AI Agent | Natural language Q&A powered by Claude |

---

## 🤖 AI Agent

The agent uses **LangChain + Claude (claude-sonnet-4-20250514)** with these tools:

| Tool | Description |
|------|-------------|
| `get_pricing_recommendations` | Returns prioritised price change actions |
| `get_inventory_alerts` | Lists critical/low stock products |
| `get_competitor_comparison` | Shows our price vs competitor for any product |
| `get_top_sellers` | Returns top N products by revenue |
| `get_margin_analysis` | Identifies products below 25% margin target |

### Example Questions to Ask the Agent:
- *"What are the most urgent pricing actions I should take today?"*
- *"Which books are about to stock out?"*
- *"Where are we most overpriced compared to competitors?"*
- *"Give me an executive summary of our pricing position."*
- *"Which products have the best sales momentum right now?"*

---

## 📐 Business Rules Implemented

| Rule | Implementation |
|------|---------------|
| **25% minimum margin** | `min_viable_price = cost / 0.75`; no suggestion goes below this |
| **Stay within 10% of competitors** | If `price_diff_pct > 10%` → reduce; if `< -10%` → consider raise |
| **Stockout prevention** | Flags items with < 14 days of supply at current velocity |
| **Reorder trigger** | `stock_level < reorder_point` = immediate attention needed |
| **Overstock clearance** | Items > 5× reorder point → 7% discount suggested |

---

## 📊 Sample Data

The `data/` folder includes realistic sample data for 20 books across categories like Poetry, Fiction, Nonfiction, and more. The competitor data is scraped live from `books.toscrape.com`.

---

## 🛠️ Technical Stack

- **Streamlit** — UI & dashboard
- **LangChain + Anthropic** — AI Agent with tool-calling
- **BeautifulSoup + Requests** — Web scraping
- **Pandas + NumPy** — Data analysis
- **Plotly** — Interactive charts
- **difflib.SequenceMatcher** — Fuzzy title matching

---

## 📝 Evaluation Coverage

| Criteria | Where it's addressed |
|----------|---------------------|
| Technical Implementation | `tools/`, `agents/`, clean modular code |
| Business Logic | `tools/analysis.py` — all 4 pricing rules |
| Integration | Scraper → matcher → analyzer → agent pipeline |
| Actionability | Prioritised recommendations with clear rationale |
| Documentation | This README + inline docstrings throughout |
