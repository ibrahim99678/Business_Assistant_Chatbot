import os
import re
import requests
import streamlit as st
from typing import TypedDict, List, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

# ==========================================
# 1. PAGE CONFIGURATION & MODERN UI STYLING
# ==========================================
st.set_page_config(
    page_title="TradeFlow AI — Business Assistant",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stChatMessage { border-radius: 12px; padding: 10px; }
    .badge-approved { background-color: #d1fae5; color: #065f46; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; }
    .badge-rejected { background-color: #fee2e2; color: #991b1b; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; }
    .badge-pending { background-color: #fef3c7; color: #92400e; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. BUSINESS TOOLS DEFINITION
# ==========================================
@tool
def safe_calculator(expression: str) -> str:
    """Safely evaluate a basic mathematical expression containing only numbers and math operators (+, -, *, /, parentheses)."""
    if re.search(r'[a-zA-Z]', expression):
        return "Error: Expression cannot contain letters. Provide numbers and math operators only."
    if not re.match(r'^[\d\s\+\-\*\/\(\)\.]+$', expression):
        return "Error: Invalid characters in mathematical expression."
    try:
        result = eval(expression, {"__builtins__": None}, {})
        return f"Calculation Result: {result:,.2f}"
    except Exception as e:
        return f"Calculation Error: {str(e)}"

@tool
def currency_converter(amount: float, from_currency: str, to_currency: str, use_live_rate: bool = True) -> str:
    """Convert a monetary amount between currencies (USD, EUR, GBP, CNY, INR, BDT) using live API or fixed company rates."""
    src = from_currency.strip().upper()
    tgt = to_currency.strip().upper()
    
    # Fallback / Fixed Company Rates (Base: BDT)
    fixed_rates_to_bdt = {"BDT": 1.0, "USD": 120.0, "EUR": 130.0, "GBP": 152.0, "CNY": 16.8, "INR": 1.43}
    
    if use_live_rate:
        try:
            url = f"https://open.er-api.com/v6/latest/{src}"
            res = requests.get(url, timeout=8)
            res.raise_for_status()
            data = res.json()
            if data.get("result") == "success" and tgt in data["rates"]:
                rate = data["rates"][tgt]
                converted = amount * rate
                return f"{amount:,.2f} {src} = {converted:,.2f} {tgt} (Live Market Rate: 1 {src} = {rate:.2f} {tgt})"
        except Exception:
            pass  # Gracefully fallback to fixed company rate if API fails

    if src not in fixed_rates_to_bdt or tgt not in fixed_rates_to_bdt:
        return f"Error: Unsupported currency '{src}' or '{tgt}'."
    
    amount_in_bdt = amount * fixed_rates_to_bdt[src]
    converted_amount = amount_in_bdt / fixed_rates_to_bdt[tgt]
    return f"{amount:,.2f} {src} = {converted_amount:,.2f} {tgt} (Company Fixed Rate)"

@tool
def check_delivery_charge(location: str, weight_kg: float = 1.0) -> str:
    """Look up the courier delivery charge in BDT and estimated transit time based on city/district and parcel weight in kg."""
    pricing_table = {
        "dhaka": {"base": 60, "extra_per_kg": 15, "days": "1-2 business days"},
        "chattogram": {"base": 120, "extra_per_kg": 25, "days": "2-3 business days"},
        "sylhet": {"base": 130, "extra_per_kg": 25, "days": "3-4 business days"},
        "rajshahi": {"base": 130, "extra_per_kg": 25, "days": "3-4 business days"},
        "khulna": {"base": 130, "extra_per_kg": 25, "days": "3-4 business days"},
    }
    city = location.strip().lower()
    info = pricing_table.get(city, {"base": 150, "extra_per_kg": 30, "days": "3-5 business days"})
    extra_weight = max(0.0, weight_kg - 1.0)
    total_cost = info["base"] + (extra_weight * info["extra_per_kg"])
    return f"Delivery to {location.title()} ({weight_kg} kg): {total_cost:,.0f} BDT | Est. Time: {info['days']}"

@tool
def get_city_weather(city_name: str) -> str:
    """Fetch current live temperature and wind speed for a given city using the Open-Meteo API."""
    try:
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city_name}&count=1&language=en&format=json"
        geo_res = requests.get(geo_url, timeout=8)
        geo_res.raise_for_status()
        geo_data = geo_res.json()
        
        if not geo_data.get("results"):
            return f"Could not find any city named '{city_name}'. Please verify the spelling."
        
        place = geo_data["results"][0]
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={place['latitude']}&longitude={place['longitude']}&current_weather=true"
        w_res = requests.get(weather_url, timeout=8)
        w_res.raise_for_status()
        current = w_res.json()["current_weather"]
        return f"Weather in {place['name']}, {place.get('country', '')}: {current['temperature']}°C, Wind {current['windspeed']} km/h."
    except Exception as e:
        return f"Weather lookup failed gracefully: {str(e)}"

@tool
def generate_quote_summary(item_name: str, quantity: int, unit_price_bdt: float, discount_percent: float = 0.0) -> str:
    """Calculate a clean B2B quotation summary with subtotal, discount, 7.5% VAT, and grand total in BDT."""
    subtotal = quantity * unit_price_bdt
    discount_amt = subtotal * (discount_percent / 100.0)
    after_discount = subtotal - discount_amt
    vat_amt = after_discount * 0.075
    grand_total = after_discount + vat_amt
    return (
        f"Quotation Summary for {item_name} (x{quantity}):\n"
        f"- Subtotal: {subtotal:,.2f} BDT\n"
        f"- Discount ({discount_percent}%): -{discount_amt:,.2f} BDT\n"
        f"- VAT (7.5%): +{vat_amt:,.2f} BDT\n"
        f"- Grand Total: {grand_total:,.2f} BDT"
    )

# ==========================================
# 3. LANGGRAPH STATE & WORKFLOW BUILDER
# ==========================================
class WorkflowState(TypedDict):
    user_query: str
    amount_bdt: float
    tool_used: str
    tool_output: str
    requires_approval: bool
    approval_status: str
    final_reply: str
    execution_path: List[str]

class RequestAnalysis(BaseModel):
    estimated_bdt_amount: float = Field(description="Total monetary value involved in BDT (convert foreign currency roughly: 1 USD=120, 1 EUR=130, 1 GBP=152, 1 CNY=17; 0 if no money involved).")
    tool_to_use: str = Field(description="One of: 'calculator', 'currency_converter', 'delivery', 'weather', 'quote', 'none'")
    amount: Optional[float] = Field(default=None, description="Amount for currency conversion")
    from_currency: Optional[str] = Field(default=None, description="Source currency code e.g. USD, EUR, GBP, CNY, BDT")
    to_currency: Optional[str] = Field(default=None, description="Target currency code e.g. BDT, USD, EUR")
    expression: Optional[str] = Field(default=None, description="Math expression for calculator")
    location: Optional[str] = Field(default=None, description="City name for delivery or weather")
    weight_kg: Optional[float] = Field(default=1.0, description="Parcel weight in kg")
    item_name: Optional[str] = Field(default=None, description="Product name for quotation")
    quantity: Optional[int] = Field(default=1, description="Quantity for quotation")
    unit_price_bdt: Optional[float] = Field(default=0.0, description="Unit price in BDT for quotation")
    discount_percent: Optional[float] = Field(default=0.0, description="Discount percentage for quotation")

def build_langgraph_app(api_key: str, model_name: str, use_live_fx: bool):
    llm = ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=0)
    analyzer_llm = llm.with_structured_output(RequestAnalysis)

    def read_request_node(state: WorkflowState) -> WorkflowState:
        path = ["read_request"]
        query = state["user_query"]
        analysis = analyzer_llm.invoke(f"Analyze this business request and extract BDT value and tool arguments: {query}")

        tool_used = analysis.tool_to_use
        tool_result = "No external tool required."

        if tool_used == "currency_converter" and analysis.amount and analysis.from_currency and analysis.to_currency:
            tool_result = currency_converter.invoke({
                "amount": analysis.amount,
                "from_currency": analysis.from_currency,
                "to_currency": analysis.to_currency,
                "use_live_rate": use_live_fx
            })
        elif tool_used == "calculator" and analysis.expression:
            tool_result = safe_calculator.invoke({"expression": analysis.expression})
        elif tool_used == "delivery" and analysis.location:
            tool_result = check_delivery_charge.invoke({"location": analysis.location, "weight_kg": analysis.weight_kg or 1.0})
        elif tool_used == "weather" and analysis.location:
            tool_result = get_city_weather.invoke({"city_name": analysis.location})
        elif tool_used == "quote" and analysis.item_name and analysis.unit_price_bdt:
            tool_result = generate_quote_summary.invoke({
                "item_name": analysis.item_name,
                "quantity": analysis.quantity or 1,
                "unit_price_bdt": analysis.unit_price_bdt,
                "discount_percent": analysis.discount_percent or 0.0
            })
        else:
            tool_used = "none"

        return {
            "amount_bdt": analysis.estimated_bdt_amount,
            "tool_used": tool_used,
            "tool_output": str(tool_result),
            "requires_approval": analysis.estimated_bdt_amount > 100000,
            "approval_status": "Pending Manager Approval" if analysis.estimated_bdt_amount > 100000 else "Auto-Approved (<= 100,000 BDT)",
            "execution_path": path
        }

    def human_approval_node(state: WorkflowState) -> WorkflowState:
        # Pauses workflow state for Streamlit UI interactive button decision
        path = state["execution_path"] + ["human_approval"]
        return {
            "requires_approval": True,
            "execution_path": path
        }

    def draft_final_reply_node(state: WorkflowState) -> WorkflowState:
        path = state["execution_path"] + ["draft_final_reply"]
        prompt = f"""
        You are a sharp, polite Business Operations Assistant for a trading company in Dhaka.
        User Request: {state['user_query']}
        Tool Executed: {state['tool_used']}
        Tool Output: {state['tool_output']}
        Approval Status: {state['approval_status']}
        
        Draft a clear, professional, well-formatted response based strictly on the tool output and approval status.
        """
        raw_content = llm.invoke(prompt).content
        reply = "".join(b.get("text", "") for b in raw_content if isinstance(b, dict)) if isinstance(raw_content, list) else str(raw_content)
        return {
            "final_reply": reply,
            "execution_path": path
        }

    def route_by_amount(state: WorkflowState) -> str:
        if state["amount_bdt"] > 100000:
            return "human_approval"
        return "draft_final_reply"

    workflow = StateGraph(WorkflowState)
    workflow.add_node("read_request", read_request_node)
    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("draft_final_reply", draft_final_reply_node)

    workflow.add_edge(START, "read_request")
    workflow.add_conditional_edges(
        "read_request",
        route_by_amount,
        {"human_approval": "human_approval", "draft_final_reply": "draft_final_reply"}
    )
    workflow.add_edge("draft_final_reply", END)
    # Note: When human_approval runs, it pauses for UI click, then resumes into draft_final_reply
    workflow.add_edge("human_approval", END)

    return workflow.compile(), llm

# ==========================================
# 4. STREAMLIT SESSION STATE & SIDEBAR
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_state" not in st.session_state:
    st.session_state.pending_state = None

with st.sidebar:
    st.title("💼 TradeFlow AI")
    st.caption("LangGraph Business Assistant")
    
    api_key_input = st.text_input("Google Gemini API Key", type="password", value=os.environ.get("GOOGLE_API_KEY", ""))
    model_choice = st.selectbox("Model", ["gemini-3.5-flash-lite", "gemini-2.5-flash"], index=0)
    use_live_fx = st.toggle("Use Live Exchange Rate API", value=True, help="Fetches real-time FX rates; falls back to company fixed rates if offline.")
    
    st.divider()
    st.subheader("⚡ Quick Test Prompts")
    sample_prompts = [
        "What is 48 * 275 + 1200?",
        "Convert 350 EUR to BDT.",
        "Convert 1,500 EUR to BDT for supplier invoice #402.",
        "Delivery charge to Chattogram for a 3.5 kg parcel?",
        "Create a quote for 12 Thermal Printers at 4,500 BDT each with 5% discount.",
        "What is the current weather in Dhaka?",
        "Draft a polite 2-sentence follow-up email to a supplier."
    ]
    selected_sample = None
    for sp in sample_prompts:
        if st.button(sp, use_container_width=True):
            selected_sample = sp

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_state = None
        st.rerun()

# ==========================================
# 5. MAIN CHAT INTERFACE
# ==========================================
st.header("🏢 Trading Operations Assistant")
st.caption("Ask about calculations, live/fixed FX conversions, courier rates, quotations, weather, or business emails. Transactions > 100,000 BDT require Manager Approval.")

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "meta" in msg:
            with st.expander("🔍 LangGraph Execution & Tool Trace"):
                m = msg["meta"]
                col1, col2, col3 = st.columns(3)
                col1.metric("Detected BDT Value", f"{m['amount_bdt']:,.2f} ৳")
                col2.metric("Tool Invoked", m["tool_used"])
                col3.metric("Status", m["approval_status"])
                st.write("**Node Path:**", " ➡️ ".join(f"`{node}`" for node in m["execution_path"]))
                st.code(m["tool_output"], language="text")

# Handle Pending Human-in-the-Loop Approval (> 100,000 BDT)
if st.session_state.pending_state is not None:
    p_state = st.session_state.pending_state
    with st.warning(f"⚠️ **Manager Approval Required:** This request involves **{p_state['amount_bdt']:,.2f} BDT**, which exceeds the **100,000 BDT** auto-approval limit."):
        st.write(f"**Tool Output Preview:** {p_state['tool_output']}")
        c1, c2, _ = st.columns([1, 1, 4])
        approve_clicked = c1.button("✅ Approve Transaction", type="primary")
        reject_clicked = c2.button("❌ Reject Transaction")
        
        if approve_clicked or reject_clicked:
            decision = "Approved by Manager ✅" if approve_clicked else "Rejected by Manager ❌"
            p_state["approval_status"] = decision
            p_state["execution_path"] = p_state["execution_path"] + ["draft_final_reply"]
            
            _, llm_instance = build_langgraph_app(api_key_input, model_choice, use_live_fx)
            final_prompt = f"""
            User Request: {p_state['user_query']}
            Tool Output: {p_state['tool_output']}
            Manager Decision: {decision}
            
            Write a concise, professional business assistant reply reflecting the manager's decision and the tool output.
            """
            raw = llm_instance.invoke(final_prompt).content
            final_text = "".join(b.get("text", "") for b in raw if isinstance(b, dict)) if isinstance(raw, list) else str(raw)
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": final_text,
                "meta": p_state
            })
            st.session_state.pending_state = None
            st.rerun()

# Chat Input Box
user_input = st.chat_input("Type your business request here...") or selected_sample

if user_input:
    if not api_key_input:
        st.error("Please enter your Google Gemini API Key in the left sidebar first.")
        st.stop()

    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run LangGraph Workflow
    with st.chat_message("assistant"):
        with st.spinner("Processing workflow..."):
            app, _ = build_langgraph_app(api_key_input, model_choice, use_live_fx)
            result_state = app.invoke({"user_query": user_input, "execution_path": []})

            if result_state["requires_approval"]:
                st.session_state.pending_state = result_state
                st.rerun()
            else:
                st.markdown(result_state["final_reply"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result_state["final_reply"],
                    "meta": result_state
                })
                st.rerun()