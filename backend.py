# -*- coding: utf-8 -*-
from urllib.parse import urlencode
import os
import re
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import pandas as pd
import numpy as np
import logging

import humanize
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# --- Setup basic logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# --------------------------
# Data Loading and Cleaning (FIXED & CENTRALIZED)
# --------------------------
def build_gsheet_csv_url(sheet_id: str, gid: str) -> str:
    base = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export"
    params = {"format": "csv", "gid": gid}
    return base + "?" + urlencode(params)


COLUMN_ALIASES = {
    'Company Name': ['company name', 'company', 'client', 'customer name'],
    'Lead Status': ['lead status', 'status'],
    'Lead Size': ['lead size', 'deal size band', 'deal tier', 'size tier'],
    'Product Category': ['product category', 'category', 'product'],
    'Lead Potential (INR)': ['lead potential (inr)', 'deal value', 'value', 'amount', 'pipeline value',
                             'opportunity value'],
    # --- ADD THIS ENTIRE LINE ---
    'Unit Value (INR)': ['unit value (inr)', 'unit value'],
    'Sales Person Name': ['sales person name', 'salesperson', 'sales person', 'owner', 'rep name'],
    'Expected Closure Date': ['expected closure date', 'close date', 'expected close', 'expected closing date',
                              'closure date'],
    'Notes': ['notes', 'remarks', 'comment'],
    'Industry': ['industry', 'sector', 'vertical'],
}


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    cols_lower = {c.lower().strip(): c for c in df.columns}
    rename_map = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            if alias in cols_lower:
                rename_map[cols_lower[alias]] = canonical
                break
    if rename_map:
        df = df.rename(columns=rename_map)
        logging.info(f"Renamed columns: {rename_map}")
    return df


def _coerce_money(series: pd.Series) -> pd.Series:
    """A robust function to convert a pandas Series to numeric money values."""
    if series is None:
        return series
    s = series.fillna('').astype(str).str.replace(r"[^0-9\.\-]", "", regex=True)
    return pd.to_numeric(s, errors='coerce').fillna(0.0)


def load_sales_dataframe(excel_file_path: str = "IT-Peripherals.xlsx") -> pd.DataFrame:
    """Loads and cleans the sales data from either Google Sheets or a local Excel file."""
    mode = os.environ.get("DATA_SOURCE", "").upper().strip()
    sheet_id = os.environ.get("GOOGLE_SHEET_ID", "").strip()
    sheet_gid = os.environ.get("GOOGLE_SHEET_GID", "0").strip()
    df = None

    try:
        if mode == "GOOGLE" or (not mode and sheet_id):
            url = build_gsheet_csv_url(sheet_id, sheet_gid)
            df = pd.read_csv(url, dtype=str)
            logging.info("Successfully loaded data from Google Sheet.")
    except Exception as e:
        logging.warning(f"Could not load from Google Sheet, falling back to Excel. Error: {e}")
        pass

    if df is None:
        if not os.path.exists(excel_file_path):
            raise FileNotFoundError(f"Excel file '{excel_file_path}' not found.")
        df = pd.read_excel(excel_file_path)
        logging.info(f"Successfully loaded data from Excel file: {excel_file_path}")


    df = normalize_schema(df)
    money_cols = ['Lead Potential (INR)', 'Unit Value (INR)']
    for col in money_cols:
        if col in df.columns:
            df[col] = _coerce_money(df[col])
    if 'Expected Closure Date' in df.columns:
        df['Expected Closure Date'] = pd.to_datetime(df['Expected Closure Date'], errors='coerce')

    return df

# --------------------------
# Vector DB (UNCHANGED)
# --------------------------
class VectorDB:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(model_name)
        self.index = None
        self.texts: List[str] = []
        self.metadata: List[Dict[str, Any]] = []

    def add_documents(self, texts: List[str], metadata: List[Dict[str, Any]]):
        embs = self.encoder.encode(texts)
        if self.index is None:
            dim = embs.shape[1]
            self.index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(embs)
        self.index.add(embs)
        self.texts.extend(texts)
        self.metadata.extend(metadata)

    def search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if self.index is None:
            return []
        q = self.encoder.encode([query])
        faiss.normalize_L2(q)
        scores, idxs = self.index.search(q, k)
        out = []
        for score, idx in zip(scores[0], idxs[0]):
            if 0 <= idx < len(self.texts):
                out.append({'text': self.texts[idx], 'metadata': self.metadata[idx], 'score': float(score)})
        return out


# --------------------------
# Analytics (SIMPLIFIED & FIXED)
# --------------------------
class SalesAnalytics:
    def __init__(self, df: pd.DataFrame):
        # Assumes df is already clean from load_sales_dataframe
        self.df = df.copy()

    def _filter_by_period(self, period: Optional[str]) -> pd.DataFrame:
        if period is None or 'Expected Closure Date' not in self.df.columns:
            return self.df

        now = datetime.now()
        df_filtered = self.df.dropna(subset=['Expected Closure Date'])

        def month_range(y: int, m: int) -> Tuple[datetime, datetime]:
            start = datetime(y, m, 1)
            end_month = m + 1
            end_year = y
            if end_month > 12:
                end_month = 1
                end_year += 1
            end = datetime(end_year, end_month, 1)
            return start, end

        per = period.lower().strip()
        m = re.search(r'(20\d{2})', per)
        start, end = None, None

        if m:
            y = int(m.group(1))
            start, end = datetime(y, 1, 1), datetime(y + 1, 1, 1)
        elif 'this month' in per:
            start, end = month_range(now.year, now.month)
        elif 'last month' in per:
            pm = now.month - 1 or 12
            py = now.year - 1 if now.month == 1 else now.year
            start, end = month_range(py, pm)
        elif 'this quarter' in per:
            q = (now.month - 1) // 3
            start = datetime(now.year, q * 3 + 1, 1)
            end = month_range(now.year, (q + 1) * 3)[1] if (q + 1) * 3 <= 12 else datetime(now.year + 1, 1, 1)
        elif 'last quarter' in per:
            q = (now.month - 1) // 3
            last_q_year = now.year if q > 0 else now.year - 1
            last_q_start_month_index = (q - 1) if q > 0 else 3  # 0-indexed quarter
            start = datetime(last_q_year, last_q_start_month_index * 3 + 1, 1)
            end = datetime(last_q_year, (last_q_start_month_index + 1) * 3 + 1, 1)

        if start and end:
            return df_filtered[
                (df_filtered['Expected Closure Date'] >= start) & (df_filtered['Expected Closure Date'] < end)]
        else:
            return self.df

    def summary(self, period: Optional[str] = None) -> Dict[str, Any]:
        data = self._filter_by_period(period)
        status = data.get('Lead Status', pd.Series(dtype=object))
        potential = data.get('Lead Potential (INR)', pd.Series(dtype=float))

        total_value = float(potential.sum())
        hot_val = float(potential[status == 'Hot'].sum())
        warm_val = float(potential[status == 'Warm'].sum())
        converted_val = float(potential[status == 'Converted'].sum())

        lead_counts = status.value_counts().to_dict()
        total_leads = len(data)
        conversion_rate = (lead_counts.get('Converted', 0) / total_leads * 100.0) if total_leads > 0 else 0.0
        avg_deal = float(potential.mean()) if total_leads > 0 else 0.0

        return {
            'total_pipeline_value': int(total_value),
            'hot_pipeline_value': int(hot_val),
            'warm_pipeline_value': int(warm_val),
            'converted_value': int(converted_val),
            'lead_counts': lead_counts,
            'conversion_rate': conversion_rate,
            'avg_deal_size': avg_deal,
        }

    def group_metric(self, by: str, metric: str = 'value', top: int = 5, period: Optional[str] = None) -> pd.DataFrame:
        data = self._filter_by_period(period)
        if by not in data.columns:
            return pd.DataFrame()

        if metric == 'value':
            val = data.groupby(by)['Lead Potential (INR)'].sum().nlargest(top)
        elif metric == 'count':
            val = data.groupby(by).size().nlargest(top)
        elif metric == 'conversion':
            if 'Lead Status' not in data.columns: return pd.DataFrame()
            conv = data.groupby(by).apply(
                lambda g: (g['Lead Status'] == 'Converted').sum() / len(g) * 100.0 if len(g) > 0 else 0).nlargest(top)
            val = conv
        else:
            val = pd.Series(dtype=float)

        return val.reset_index(name=metric)


# --------------------------
# ChatBot (RESTORED & FIXED)
# --------------------------
class ChatBot:
    def __init__(self, api_key: str, df: pd.DataFrame, vector_db: 'VectorDB'):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash')
        self.df = df
        self.analytics = SalesAnalytics(df)
        self.vector_db = vector_db
        self.schema_info = {
            'columns': self.df.columns.tolist(),
            'business_terms': {
                'pipeline': "Active deals value (typically Hot + Warm statuses)",
                'funnel': "Lead progression Cold → Warm → Hot → Converted",
                'deal size': "Lead Potential (INR)",
                'acv': "Annual contract value ~= Lead Potential (INR)"
            }
        }

    def _format_currency(self, value: float) -> str:
        """Formats a number into a human-readable currency string."""
        try:
            num = float(value)
            return f"₹{humanize.intword(num)}"
        except (ValueError, TypeError):
            return "₹0"

    PERIOD_PAT = re.compile(r'\b(this month|last month|this quarter|last quarter|20\d{2})\b', re.I)

    def _extract_period(self, q: str) -> Optional[str]:
        m = self.PERIOD_PAT.search(q)
        return m.group(1) if m else None

    def _structured_answer(self, q: str) -> Optional[str]:
        ql = q.lower()
        period = self._extract_period(ql)

        if 'pipeline' in ql and ('what' in ql or 'value' in ql or 'total' in ql or 'current' in ql):
            summ = self.analytics.summary(period)
            return (
                f"Pipeline snapshot{f' ({period})' if period else ''}:\n"
                f"- Total pipeline: {self._format_currency(summ['total_pipeline_value'])}\n"
                f"- Hot: {self._format_currency(summ['hot_pipeline_value'])} | Warm: {self._format_currency(summ['warm_pipeline_value'])}\n"
                f"- Converted value: {self._format_currency(summ['converted_value'])}\n"
                f"- Conversion rate: {summ['conversion_rate']:.1f}% | Avg deal size: {self._format_currency(summ['avg_deal_size'])}"
            )

        if 'how many' in ql and 'hot' in ql:
            summ = self.analytics.summary(period)
            return f"Hot leads{f' ({period})' if period else ''}: {int(summ['lead_counts'].get('Hot', 0))}"
        if 'how many' in ql and 'warm' in ql:
            summ = self.analytics.summary(period)
            return f"Warm leads{f' ({period})' if period else ''}: {int(summ['lead_counts'].get('Warm', 0))}"
        if 'how many' in ql and 'converted' in ql:
            summ = self.analytics.summary(period)
            return f"Converted leads{f' ({period})' if period else ''}: {int(summ['lead_counts'].get('Converted', 0))}"

        if 'conversion' in ql or 'average deal' in ql or 'avg deal' in ql:
            summ = self.analytics.summary(period)
            return (
                f"Conversion & deal size{f' ({period})' if period else ''}:\n"
                f"- Conversion rate: {summ['conversion_rate']:.1f}%\n"
                f"- Average deal size: {self._format_currency(summ['avg_deal_size'])}"
            )

        if 'converted' in ql and ('by salesperson' in ql or 'salesperson' in ql or 'sales person' in ql):
            data = self.analytics._filter_by_period(period)
            if 'Lead Status' in data.columns and 'Sales Person Name' in data.columns:
                table = (data[data['Lead Status'] == 'Converted']
                         .groupby('Sales Person Name')['Lead Potential (INR)']
                         .sum().nlargest(5).reset_index())
                if not table.empty:
                    lines = [f"{row['Sales Person Name']}: {self._format_currency(row['Lead Potential (INR)'])}" for
                             _, row in table.iterrows()]
                    return "Top 5 sales performers by converted pipeline value" + (
                        f" ({period})" if period else "") + ":\n" + "\n".join(
                        f"{i + 1}. {ln}" for i, ln in enumerate(lines))

        if 'by lead size' in ql:
            table = self.analytics.group_metric('Lead Size', 'value', top=10, period=period)
            if not table.empty:
                lines = [f"{row['Lead Size']}: {self._format_currency(row['value'])}" for _, row in table.iterrows()]
                return "Pipeline by Lead Size" + (f" ({period})" if period else "") + ":\n- " + "\n- ".join(lines)

        # --- START: NEW CODE BLOCK TO ADD ---
        if 'by product category' in ql or 'from different product categories' in ql or 'by category' in ql:
            table = self.analytics.group_metric('Product Category', 'value', top=5, period=period)
            if not table.empty:
                lines = [f"{row['Product Category']}: {self._format_currency(row['value'])}" for _, row in
                         table.iterrows()]
                return "Lead Potential by Product Category" + (
                    f" ({period})" if period else "") + ":\n- " + "\n- ".join(lines)
        # --- END: NEW CODE BLOCK TO ADD ---

        if 'by salesperson' in ql or 'salesperson' in ql or 'sales person' in ql:
            table = self.analytics.group_metric('Sales Person Name', 'value', top=5, period=period)
            if not table.empty:
                lines = [f"{row['Sales Person Name']}: {self._format_currency(row['value'])}" for _, row in
                         table.iterrows()]
                return "Top salespersons by pipeline value" + (
                    f" ({period})" if period else "") + ":\n- " + "\n- ".join(lines)

        if 'converted value' in ql and (
                'this' in ql or 'last' in ql or '20' in ql or 'month' in ql or 'quarter' in ql or 'year' in ql):
            summ = self.analytics.summary(period)
            return f"Converted value{f' ({period})' if period else ''}: {self._format_currency(summ['converted_value'])}"

        return None


    def _format_context(self, query: str) -> str:
        hits = self.vector_db.search(query, k=3)
        if not hits:
            return ""
        return "RELEVANT ROWS:\n" + "\n".join([f"- {h['text'][:200]}..." for h in hits])

    # RESTORED: Original HTML helper methods
    def _strip_meta(self, text: str) -> str:
        if not text: return ""
        meta_patterns = [r"^\s*here'?s\s+an\s+improved\s+phrasing[^\n]*:\s*\n?", r"^\s*answer-draft:\s*", ]
        for pat in meta_patterns:
            text = re.sub(pat, "", text, flags=re.I)
        return text

    def _markdown_to_html(self, text: str) -> str:
        text = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"\*(.*?)\*", r"<em>\1</em>", text)
        lines = [ln.rstrip() for ln in text.splitlines()]
        html_lines, in_ul = [], False
        for ln in lines:
            if re.match(r"^(-|\u2022|\*)\s+", ln):
                if not in_ul: html_lines.append("<ul>"); in_ul = True
                html_lines.append("<li>" + re.sub(r"^(-|\u2022|\*)\s+", "", ln) + "</li>")
            else:
                if in_ul: html_lines.append("</ul>"); in_ul = False
                if ln: html_lines.append(f"<p>{ln}</p>")
        if in_ul: html_lines.append("</ul>")
        return "\n".join(html_lines)

    def _sanitize_html(self, html: str) -> str:
        if not html: return ""
        html = re.sub(r"<\s*(script|style)[^>]*>.*?<\s*/\s*\1\s*>", "", html, flags=re.I | re.S)
        allowed_tags = r"<(p|br|strong|b|em|i|ul|ol|li|span)(\s+[^>]*)?>"
        html = re.sub(allowed_tags, r"<\1>", html, flags=re.I)
        html = re.sub(r"</?(?!(p|br|strong|b|em|i|ul|ol|li|span))\w+[^>]*>", "", html, flags=re.I)
        return html.strip()

    def _strip_code_fences(self, text: str) -> str:
        if not text: return ""
        blocks = re.findall(r"```[a-zA-Z]*\s*([\s\S]*?)```", text)
        return "\n".join(blocks) if blocks else text.replace("```", "")

    def _to_html(self, text: str) -> str:
        text = self._strip_meta(text or "")
        text = self._strip_code_fences(text)
        if re.search(r"</?(p|br|strong|b|em|i|ul|ol|li|span)[^>]*>", text, flags=re.I):
            return self._sanitize_html(text)
        return self._sanitize_html(self._markdown_to_html(text))

    # RESTORED: Original get_response logic with the final fix
    def get_response(self, query: str) -> str:
        try:
            structured = self._structured_answer(query)
            if structured:
                prompt = (
                    "You are a helpful sales analyst. Write a short, friendly answer a layperson can understand. "
                    "Start with a one-line takeaway, then a compact list of key points. "
                    "Use only this HTML subset: <p>, <br>, <strong>, <em>, <ul>, <li>. "
                    "Do NOT include markdown. Do NOT wrap your answer in code fences. "
                    "Keep all numbers exactly as given.\n\n"
                    f"QUESTION: {query}\n"
                    f"DRAFT DATA:\n{structured}\n\n"
                )
                resp = self.model.generate_content(
                    prompt,
                    generation_config={'temperature': 0.2, 'top_p': 0.9, 'max_output_tokens': 400}
                )
                return self._to_html(getattr(resp, "text", "") or structured)

            schema = ", ".join(self.schema_info['columns'])
            prompt = (
                "You are a helpful sales analyst for an IT peripherals company. "
                "Answer in a concise HTML snippet using only <p>, <br>, <strong>, <em>, <ul>, <li>. "
                "No markdown, no meta commentary. Do NOT wrap your answer in code fences. "
                "Use simple language and explain any business term briefly in parentheses. "
                "Format all currency values using ₹ and a human-readable format (e.g., ₹1.2 million, ₹500 thousand).\n\n"
                f"SCHEMA COLUMNS: {schema}\n"
                f"BUSINESS TERMS: {self.schema_info['business_terms']}\n"
                f"{self._format_context(query)}\n\n"
                f"QUESTION: {query}"
            )
            resp = self.model.generate_content(
                prompt,
                generation_config={'temperature': 0.3, 'top_p': 0.9, 'max_output_tokens': 700}
            )
            return self._to_html(getattr(resp, "text", ""))
        except Exception as e:
            logging.error(f"Error in get_response: {e}", exc_info=True)
            return f"I encountered an error: {str(e)}. Please verify the API key and network connectivity."


# --------------------------
# System Initialization (FIXED)
# --------------------------
def prepare_vector_database(df: pd.DataFrame) -> VectorDB:
    vdb = VectorDB()
    texts, metas = [], []
    limit = min(500, len(df))
    subset_df = df.head(limit).fillna('')

    for idx, row in subset_df.iterrows():
        parts = []
        for col in ['Company Name', 'Industry', 'Lead Status', 'Product Category', 'Sales Person Name']:
            if col in row and row[col]:
                parts.append(f"{col}: {row[col]}")

        if 'Lead Potential (INR)' in row and row['Lead Potential (INR)'] > 0:
            parts.append(f"Value: ₹{humanize.intword(row['Lead Potential (INR)'])}")

        if 'Notes' in row and row['Notes']:
            parts.append(f"Notes: {str(row['Notes'])[:120]}")

        texts.append(" | ".join(parts))
        metas.append({'index': int(idx), 'company': row.get('Company Name', '')})

    if texts:
        vdb.add_documents(texts, metas)
        logging.info(f"Vector database prepared with {len(texts)} documents.")
    return vdb


def initialize_system(api_key: str, excel_file_path: str = "IT-Peripherals.xlsx"):
    try:
        df = load_sales_dataframe(excel_file_path=excel_file_path)
        vdb = prepare_vector_database(df)
        bot = ChatBot(api_key, df, vdb)
        return bot, df, None
    except Exception as e:
        # IMPROVED: Log the full error traceback for better debugging
        logging.error("Failed to initialize the system.", exc_info=True)
        return None, None, f"Error initializing system: {e}"