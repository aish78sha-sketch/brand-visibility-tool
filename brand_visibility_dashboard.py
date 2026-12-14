"""
LLM Brand Visibility Dashboard
------------------------------
Enter a brand + 3-4 competitors. An LLM generates 10 NON-branded queries for the
category, each query is run against an LLM with web search, and the app counts how
often each brand is mentioned.

Run:
    pip install streamlit anthropic openai plotly pandas
    streamlit run brand_visibility_dashboard.py
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="LLM Brand Visibility", page_icon="📊", layout="wide")

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
PALETTE = ["#6C5CE7", "#00B894", "#FDCB6E", "#E17055", "#0984E3", "#E84393"]

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1300px;}
    .hero h1 {font-size: 2.2rem; margin-bottom: 0;}
    .hero p {color: #8b8fa3; margin-top: .25rem;}
    .kpi {border: 1px solid rgba(128,128,160,.25); border-radius: 16px; padding: 18px 20px;
          background: linear-gradient(145deg, rgba(108,92,231,.10), rgba(0,184,148,.05));}
    .kpi .label {font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: #8b8fa3;}
    .kpi .value {font-size: 2rem; font-weight: 700; line-height: 1.2;}
    .kpi .sub {font-size: .85rem; color: #8b8fa3;}
    .kpi.you {border-color: #6C5CE7; box-shadow: 0 0 0 1px #6C5CE7 inset;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# LLM layer (swap providers here)
# ----------------------------------------------------------------------------
SRC_MARK = "\n\n[[SOURCES]]\n"


def _call_llm(provider, api_key, model, prompt, use_search=False, system=None):
    """Returns plain text from the chosen LLM. Optionally enables its web search tool."""
    if provider == "Google Gemini (free)":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(google_search=types.GoogleSearch())] if use_search else None,
        )
        resp = client.models.generate_content(model=model, contents=prompt, config=config)
        return resp.text or ""

    if provider == "Groq (free)":
        from openai import OpenAI  # Groq uses an OpenAI-compatible API

        client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        resp = client.chat.completions.create(model=model, messages=msgs)
        return resp.choices[0].message.content or ""

    if provider == "Perplexity":
        from openai import OpenAI  # Perplexity uses an OpenAI-compatible API; it always searches the live web

        client = OpenAI(api_key=api_key, base_url="https://api.perplexity.ai")
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        resp = client.chat.completions.create(model=model, messages=msgs)
        text = resp.choices[0].message.content or ""
        extra = getattr(resp, "model_extra", None) or {}
        cites = getattr(resp, "citations", None) or extra.get("citations") or []
        if cites:
            text += SRC_MARK + "\n".join(cites)
        return text

    if provider == "Anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        kwargs = dict(
            model=model,
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}],
        )
        if system:
            kwargs["system"] = system
        if use_search:
            kwargs["tools"] = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]
        resp = client.messages.create(**kwargs)
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    if provider == "OpenAI":
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        kwargs = dict(model=model, input=prompt)
        if system:
            kwargs["instructions"] = system
        if use_search:
            kwargs["tools"] = [{"type": "web_search_preview"}]
        resp = client.responses.create(**kwargs)
        return resp.output_text

    raise ValueError("Unsupported provider")


def call_llm(provider, api_key, model, prompt, use_search=False, system=None):
    """Wrapper: retries when a free tier rate-limits us, and falls back to no-search if search isn't allowed."""
    import time

    searching = use_search
    last_err = None
    for attempt in range(4):
        try:
            return _call_llm(provider, api_key, model, prompt, searching, system)
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if searching and ("grounding" in msg or "search" in msg or "quota" in msg):
                searching = False  # free plan may not allow search; try without it
            elif "429" in msg or "rate" in msg or "resource_exhausted" in msg:
                time.sleep(8 * (attempt + 1))  # wait, then retry
            else:
                break
    raise last_err


def generate_queries(provider, api_key, model, brands, n, market="", category=""):
    names = ", ".join(b["name"] for b in brands)
    websites = ", ".join(f'{b["name"]} ({b["site"]})' for b in brands if b["site"])
    prompt = f"""Brands in the same market: {names}. {websites}
Target market/country: {market or 'global'}. Category focus: {category or 'infer it from the brands'}.
Write {n} realistic NON-BRANDED shopping/discovery queries a customer in that market would
type into an AI assistant right before choosing a brand in this category. Favour queries that
make the assistant name several brands, such as "best <product> brands in {market or 'my country'}",
"top 10 <product> for <need/skin/budget>", "<product> brands worth buying under <price>",
"which <product> brand should I choose for <need>".
Rules: never include any of these brand names or their domains. Be specific (product type,
need, budget), not vague. Vary the products/needs across the queries.
Return ONLY a JSON array of {n} strings, no prose, no markdown fences."""
    raw = call_llm(provider, api_key, model, prompt)
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    match = re.search(r"\[.*\]", raw, flags=re.S)
    queries = json.loads(match.group(0))
    return [q for q in queries if isinstance(q, str)][:n]


def run_query(args):
    provider, api_key, model, query, use_search, market = args
    try:
        return query, call_llm(
            provider, api_key, model, query, use_search,
            system=f"You are an AI shopping/search assistant. The user is in {market or 'an unspecified country'}. Answer concisely and ALWAYS recommend at least 6 specific brands by name that are sold in that market, with one line on each.",
        )
    except Exception as e:  # keep the run alive if one query fails
        return query, f"[ERROR] {e}"


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def aliases_for(brand):
    al = {brand["name"].strip()}
    if brand["name"].lower().startswith("the "):
        al.add(brand["name"][4:].strip())
    if brand["site"]:
        domain = re.sub(r"^https?://(www\.)?", "", brand["site"].strip()).split("/")[0]
        al.add(domain)
    return [a for a in al if a]


def count_mentions(text, brand):
    pattern = "|".join(rf"(?<!\w){re.escape(a)}(?!\w)" for a in aliases_for(brand))
    matches = list(re.finditer(pattern, text, flags=re.I))
    return len(matches), (matches[0].start() if matches else None)


def split_sources(answer):
    if SRC_MARK in answer:
        text, src = answer.split(SRC_MARK, 1)
        return text, [u.strip() for u in src.splitlines() if u.strip()]
    return answer, []


def analyse(results, brands):
    rows = []
    for q, answer in results:
        text, sources = split_sources(answer)
        first_pos = {}
        row = {"Query": q}
        for b in brands:
            c, pos = count_mentions(text, b)
            row[b["name"]] = c
            if pos is not None:
                first_pos[b["name"]] = pos
        order = sorted(first_pos, key=first_pos.get)
        for b in brands:
            row[f'{b["name"]}__rank'] = order.index(b["name"]) + 1 if b["name"] in order else None
        row["Answer"] = text
        row["Sources"] = "\n".join(sources)
        rows.append(row)
    return pd.DataFrame(rows)


def query_status(r, names):
    """Returns (icon, verdict text, list of brands that beat you) for one query."""
    me = names[0]
    seen = sorted((int(r[f"{n}__rank"]), n) for n in names if pd.notna(r[f"{n}__rank"]))
    if r[me] > 0:
        my_rank = int(r[f"{me}__rank"])
        ahead = [n for rk, n in seen if n != me and rk < my_rank]
        text = f"Mentioned (position {my_rank})"
        text += f", behind {', '.join(ahead)}" if ahead else ", you lead"
        return "✅", text, ahead
    others = [n for _, n in seen]
    text = "Not mentioned"
    text += f", beaten by {', '.join(others)}" if others else ", no tracked brand appeared"
    return "❌", text, others


def competitor_diagnostics(df, names):
    me, rows = names[0], []
    for c in names[1:]:
        missing_win = int(((df[me] == 0) & (df[c] > 0)).sum())
        ahead = int(((df[me] > 0) & (df[c] > 0) & (df[f"{c}__rank"] < df[f"{me}__rank"])).sum())
        rows.append({"Competitor": c, "Appears where you are missing": missing_win,
                     "Ranks ahead of you": ahead, "Queries beating you": missing_win + ahead})
    return pd.DataFrame(rows).sort_values("Queries beating you", ascending=False)


def cited_domains(df):
    from collections import Counter
    from urllib.parse import urlparse

    cnt = Counter()
    for block in df["Sources"].fillna(""):
        for u in block.splitlines():
            host = urlparse(u).netloc.replace("www.", "")
            if host:
                cnt[host] += 1
    return cnt.most_common(8)


def fallback_fixes(df, names):
    me = names[0]
    vis = (df[me] > 0).mean() * 100
    top = competitor_diagnostics(df, names).iloc[0]["Competitor"] if len(names) > 1 else "competitors"
    fixes = [{
        "priority": "High" if vis < 50 else "Medium",
        "issue": f"{me} appears in only {vis:.0f}% of non-branded queries",
        "evidence": f"{top} shows up most often where {me} is missing.",
        "action": "Get listed in the third-party pages AI assistants quote: 'best of' lists, review sites, marketplaces, forums and comparison articles.",
    }]
    return fixes


def generate_fixes(provider, api_key, model, df, names, market, category):
    me = names[0]
    try:
        lines, missed = [], []
        for _, r in df.iterrows():
            icon, status, _ = query_status(r, names)
            lines.append(f"- {r['Query']} => {status}")
            if r[me] == 0 and len(missed) < 4:
                missed.append(f"Q: {r['Query']}\nA (excerpt): {r['Answer'][:400]}")
        doms = ", ".join(f"{d} ({n})" for d, n in cited_domains(df)) or "not available"
        vis = (df[me] > 0).mean() * 100
        prompt = f"""You are an expert in AI-search visibility (GEO). Brand: {me}. Competitors: {', '.join(names[1:])}.
Market: {market or 'global'}. Category: {category or 'infer from brands'}.
We ran {len(df)} non-branded queries on an AI assistant. {me} appeared in {vis:.0f}% of them.

Per-query results:
{chr(10).join(lines)}

Most cited source domains: {doms}

Excerpts of answers where {me} was missing:
{chr(10).join(missed) or 'none'}

Write 5 specific, prioritised fixes to improve {me}'s visibility. Use the data above as evidence
(name the competitors and queries). Actions must be concrete (e.g. which type of pages/sites to get
listed on, what content to publish, what claims or product attributes to make clear).
Return ONLY a JSON array of objects with keys: priority (High/Medium/Low), issue, evidence, action."""
        raw = call_llm(provider, api_key, model, prompt)
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
        data = json.loads(re.search(r"\[.*\]", raw, flags=re.S).group(0))
        return [d for d in data if isinstance(d, dict)][:6]
    except Exception:
        return fallback_fixes(df, names)


def kpi(label, value, sub="", you=False):
    st.markdown(
        f'<div class="kpi {"you" if you else ""}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Sidebar inputs
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>📊 LLM Brand Visibility</h1>'
    "<p>How often does an AI search assistant recommend your brand vs. competitors on non-branded queries?</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ LLM settings")
    provider = st.selectbox("Provider", ["Google Gemini (free)", "Groq (free)", "Perplexity", "Anthropic", "OpenAI"])
    api_key = st.text_input("API key", type="password")
    default_models = {
        "Google Gemini (free)": "gemini-3.5-flash-lite",
        "Groq (free)": "llama-3.3-70b-versatile",
        "Perplexity": "sonar",
        "Anthropic": "claude-sonnet-5-5",
        "OpenAI": "gpt-4o",
    }
    model = st.text_input("Model", default_models[provider])
    if provider == "Perplexity":
        st.caption("Perplexity always searches the live web (the search toggle is ignored). Its API is paid, but small credit is enough.")
    if provider == "Groq (free)":
        st.caption("Groq has no web search, so answers come from the model's own knowledge.")
    use_search = st.toggle("Enable web search (AI-search behaviour)", value=True)
    n_queries = 10  # balance between speed and reliability
    st.caption("Runs 10 non-branded queries.")

    st.header("🏷️ Brands")
    brand_in = st.text_input("Your brand", placeholder="Acme")
    brand_site = st.text_input("Brand website", placeholder="acme.com")
    category_in = st.text_input("Category focus (optional)", placeholder="skincare, haircare")
    market_in = st.text_input("Target market / country", value="India")
    comp_in = st.text_area(
        "Competitors (one per line: Name | website)",
        placeholder="Globex | globex.com\nInitech | initech.com\nHooli | hooli.com",
        height=130,
    )
    run = st.button("🚀 Run analysis", type="primary", use_container_width=True)

# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
if run:
    competitors = []
    for line in comp_in.strip().splitlines():
        if line.strip():
            parts = [p.strip() for p in line.split("|")]
            competitors.append({"name": parts[0], "site": parts[1] if len(parts) > 1 else ""})
    if not (api_key and brand_in and 1 <= len(competitors) <= 5):
        st.error("Please provide an API key, your brand, and 1–5 competitors.")
        st.stop()

    brands = [{"name": brand_in.strip(), "site": brand_site.strip()}] + competitors
    try:
        with st.status("Running analysis…", expanded=True) as status:
            st.write("🧠 Generating non-branded queries…")
            queries = generate_queries(provider, api_key, model, brands, n_queries, market_in.strip(), category_in.strip())
            st.write(f"🔎 Running {len(queries)} queries on {provider}…")
            jobs = [(provider, api_key, model, q, use_search, market_in.strip()) for q in queries]
            with ThreadPoolExecutor(max_workers=2 if "free" in provider else 5) as ex:
                results = list(ex.map(run_query, jobs))
            st.write("📈 Counting mentions…")
            df_new = analyse(results, brands)
            st.session_state["df"] = df_new
            st.session_state["brands"] = brands
            st.write("🛠️ Building fix recommendations…")
            st.session_state["fixes"] = generate_fixes(
                provider, api_key, model, df_new, [b["name"] for b in brands],
                market_in.strip(), category_in.strip(),
            )
            status.update(label="Done ✅", state="complete")
    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.stop()

# ----------------------------------------------------------------------------
# Dashboard
# ----------------------------------------------------------------------------
if "df" in st.session_state:
    df, brands = st.session_state["df"], st.session_state["brands"]
    names = [b["name"] for b in brands]
    colors = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}
    total_q = len(df)

    summary = pd.DataFrame(
        {
            "Brand": names,
            "Total mentions": [int(df[n].sum()) for n in names],
            "Queries mentioning": [int((df[n] > 0).sum()) for n in names],
            "Avg. position": [df[f"{n}__rank"].mean() for n in names],
        }
    )
    summary["Visibility %"] = (summary["Queries mentioning"] / total_q * 100).round(1)
    tot = summary["Total mentions"].sum()
    summary["Share of Model %"] = (summary["Total mentions"] / tot * 100).round(1) if tot else 0.0
    summary = summary[["Brand", "Share of Model %", "Total mentions", "Visibility %", "Queries mentioning", "Avg. position"]]

    # Filter
    selected = st.multiselect("Brands shown", names, default=names)
    sview = summary[summary["Brand"].isin(selected)]

    # KPIs
    me = summary.iloc[0]
    rank = int(summary["Total mentions"].rank(ascending=False, method="min").iloc[0])
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Your mentions", int(me["Total mentions"]), f"across {total_q} queries", True)
    with c2: kpi("Visibility", f'{me["Visibility %"]}%', "queries where you appear", True)
    with c3: kpi("Share of Model", f'{me["Share of Model %"]}%', "of all brand mentions", True)
    with c4: kpi("Rank", f"#{rank}", f"of {len(names)} brands", True)

    st.write("")
    left, right = st.columns([3, 2])
    with left:
        fig = px.bar(
            sview, x="Brand", y="Share of Model %", color="Brand",
            color_discrete_map=colors, text=sview["Share of Model %"].map(lambda v: f"{v}%"),
            title="Share of Model: % of all brand mentions",
        )
        fig.update_traces(textposition="outside", marker_cornerradius=8)
        fig.update_layout(showlegend=False, height=380, plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)", yaxis_title=None, xaxis_title=None,
                          yaxis_ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure(go.Pie(
            labels=sview["Brand"], values=sview["Total mentions"], hole=0.6,
            marker=dict(colors=[colors[b] for b in sview["Brand"]]),
        ))
        fig.update_layout(title="Share of Model (% of all mentions)", height=380, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    l2, r2 = st.columns(2)
    with l2:
        fig = px.bar(
            sview.sort_values("Visibility %"), x="Visibility %", y="Brand", orientation="h",
            color="Brand", color_discrete_map=colors, text="Visibility %",
            title="Visibility: % of queries mentioning the brand",
        )
        fig.update_layout(showlegend=False, height=340, plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)", yaxis_title=None, xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
    with r2:
        heat = df.set_index("Query")[selected]
        fig = px.imshow(
            heat.values, x=selected, y=[q[:55] + "…" if len(q) > 55 else q for q in heat.index],
            color_continuous_scale="Purples", aspect="auto", title="Mentions per query",
        )
        fig.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    errs = int(df["Answer"].str.startswith("[ERROR]").sum())
    if errs:
        st.warning(f"{errs} of {total_q} queries failed (often rate limits on free plans). Re-run for a fuller result.")

    # ---------------- Who beats you ----------------
    st.subheader("🥊 Who beats you")
    diag = competitor_diagnostics(df, names)
    d1, d2 = st.columns([3, 2])
    with d1:
        fig = go.Figure()
        fig.add_bar(x=diag["Competitor"], y=diag["Appears where you are missing"],
                    name="Appears where you are missing", marker_color="#E17055")
        fig.add_bar(x=diag["Competitor"], y=diag["Ranks ahead of you"],
                    name="Ranks ahead of you", marker_color="#FDCB6E")
        fig.update_layout(barmode="stack", height=320, plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)", title="Queries where each competitor beats you",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)
    with d2:
        st.dataframe(diag, use_container_width=True, hide_index=True)
        doms = cited_domains(df)
        if doms:
            st.caption("Most cited sources: " + ", ".join(f"{d} ({n})" for d, n in doms))

    # ---------------- What to fix ----------------
    st.subheader("🛠️ What to fix")
    fixes = st.session_state.get("fixes") or []
    icons = {"high": "🔴", "medium": "🟠", "low": "🟢"}
    for i, f in enumerate(fixes, 1):
        pr = str(f.get("priority", "Medium"))
        with st.container(border=True):
            st.markdown(f"**{icons.get(pr.lower(), '🟠')} {pr} · {i}. {f.get('issue', '')}**")
            st.markdown(f"*Evidence:* {f.get('evidence', '')}")
            st.markdown(f"*Action:* {f.get('action', '')}")

    # ---------------- Query-by-query verdict ----------------
    st.subheader("Query-by-query verdict")
    verdict = []
    for _, r in df.iterrows():
        icon, text, _b = query_status(r, names)
        verdict.append({"": icon, "Query": r["Query"], "Verdict": text})
    st.dataframe(pd.DataFrame(verdict), use_container_width=True, hide_index=True)

    st.subheader("Scorecard")
    st.dataframe(
        sview.style.format({"Avg. position": "{:.2f}"}, na_rep="–"),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Query explorer")
    only_missing = st.checkbox("Only queries where my brand is NOT mentioned")
    view = df[df[names[0]] == 0] if only_missing else df
    for _, r in view.iterrows():
        badges = " · ".join(f"**{n}**: {int(r[n])}" for n in selected)
        with st.expander(f'{r["Query"]}'):
            icon, text, _b = query_status(r, names)
            st.markdown(f"**{icon} {text}**")
            st.caption(badges)
            st.markdown(r["Answer"])
            if r.get("Sources"):
                st.caption("Sources: " + " · ".join(r["Sources"].splitlines()[:6]))

    export = df.drop(columns=[c for c in df.columns if c.endswith("__rank")])
    st.download_button("⬇️ Download results (CSV)", export.to_csv(index=False), "brand_visibility.csv", "text/csv")
else:
    st.info("Fill in the sidebar and click **Run analysis** to see your dashboard.")
