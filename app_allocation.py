import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import scipy.optimize as sco
import plotly.graph_objs as go
import os
import requests
from dotenv import load_dotenv
from datetime import datetime, timedelta

# Load API Key
load_dotenv()
PURDUE_GENAI_URL = "https://genai.rcac.purdue.edu/api/chat/completions"
DEFAULT_MODEL = "llama3.1:latest"

st.set_page_config(page_title="Asset Allocation & Factor Design", page_icon="📊", layout="wide")

# Custom CSS for a clean, professional look
st.markdown("""
<style>
    .reportview-container {
        background: #fafafa;
    }
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border-left: 4px solid #2e86c1;
    }
</style>
""", unsafe_allow_html=True)

st.title("📊 Modern Portfolio Theory & Factor Design Sandbox")

# --- SIDEBAR: Settings ---
st.sidebar.header("1. Portfolio Settings")
ticker_input = st.sidebar.text_input("Enter Tickers (comma separated)", "AAPL, MSFT, JNJ, XOM, JPM")
tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

end_date = datetime.today()
start_date = end_date - timedelta(days=365*3) # default 3 years

st.sidebar.markdown(f"**Analysis Period:**\n{start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
risk_free_rate = st.sidebar.number_input("Risk Free Rate (%)", value=4.0, step=0.1) / 100

st.sidebar.markdown("---")
st.sidebar.info("This tool downloads live data from Yahoo Finance to analyze factor exposures and optimize portfolio weights using MPT.")

# --- HELPERS ---
@st.cache_data
def fetch_data(tickers, start, end):
    try:
        data = yf.download(tickers, start=start, end=end)['Close']
        if isinstance(data, pd.Series): # Handle single ticker case
             data = pd.DataFrame(data)
             data.columns = tickers
        data = data.dropna(axis=1, how='all') # drop column if all nan
        return data
    except Exception as e:
        st.error(f"Error fetching price data: {e}")
        return pd.DataFrame()

@st.cache_data
def fetch_fundamentals(tickers):
    fundamentals = []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info
            fundamentals.append({
                "Ticker": ticker,
                "Market Cap (B)": info.get("marketCap", 0) / 1e9,
                "Trailing P/E": info.get("trailingPE", np.nan),
                "ROE (%)": info.get("returnOnEquity", np.nan) * 100 if info.get("returnOnEquity") else np.nan,
                "52 Week Change (%)": info.get("52WeekChange", np.nan) * 100 if info.get("52WeekChange") else np.nan
            })
        except:
             fundamentals.append({
                "Ticker": ticker,
                "Market Cap (B)": np.nan,
                "Trailing P/E": np.nan,
                "ROE (%)": np.nan,
                "52 Week Change (%)": np.nan
            })
    return pd.DataFrame(fundamentals)

def ask_genai(prompt):
    api_key = os.getenv("Purdue_GenAI_API_Key")
    if not api_key:
        return "Error: Could not find Purdue_GenAI_API_Key."
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": DEFAULT_MODEL,
        "messages": [
            {"role": "system", "content": "You are a professional quantitative portfolio manager acting as an AI Investment Committee. Analyze the provided portfolio data, factor tilts, and MPT weights. Provide a concise, professional critique highlighting macro risks, diversification issues, and whether the factor exposures (Value, Size, Quality, Momentum) make sense."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.5
    }
    try:
        response = requests.post(PURDUE_GENAI_URL, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']
    except Exception as e:
        return f"API Error: {str(e)}"

# --- MAIN LOGIC ---
if len(tickers) < 2:
    st.warning("Please enter at least two valid tickers to perform portfolio analysis.")
else:
    with st.spinner("Fetching market data..."):
        prices = fetch_data(tickers, start_date, end_date)
        fundamentals_df = fetch_fundamentals(tickers)
        
    if prices.empty:
        st.error("Could not download price data. Check ticker symbols.")
    else:
        # Calculate Returns
        returns = prices.pct_change().dropna()
        mean_returns = returns.mean() * 252
        cov_matrix = returns.cov() * 252
        
        tab1, tab2, tab3 = st.tabs(["Factor Design (Screening)", "Asset Allocation (MPT)", "AI Portfolio Critique"])
        
        # --- TAB 1: FACTOR DESIGN ---
        with tab1:
            st.header("Factor Analysis & Screening")
            st.markdown("We evaluate the selected assets based on standard fundamental factor proxies:")
            cols = st.columns(4)
            cols[0].markdown("**Size Factor:** Small-cap vs Large-cap (Proxy: Market Cap)")
            cols[1].markdown("**Value Factor:** Cheap vs Expensive (Proxy: Trailing P/E)")
            cols[2].markdown("**Quality Factor:** Profitability (Proxy: Return on Equity)")
            cols[3].markdown("**Momentum:** Recent trend (Proxy: 52-Week Price Change)")
            
            # Formatting table
            st.dataframe(
                fundamentals_df.style.format({
                    "Market Cap (B)": "{:.2f}",
                    "Trailing P/E": "{:.1f}",
                    "ROE (%)": "{:.1f}%",
                    "52 Week Change (%)": "{:.1f}%"
                }).background_gradient(subset=["ROE (%)", "52 Week Change (%)"], cmap="Greens").background_gradient(subset=["Trailing P/E"], cmap="YlOrRd"),
                use_container_width=True
            )
            
            st.markdown("💡 *Typically, quantitative portfolios look for stocks with low P/E (Value), high ROE (Quality), and positive 52-week change (Momentum).*")
            
        # --- TAB 2: ASSET ALLOCATION (MPT) ---
        with tab2:
            st.header("Modern Portfolio Theory Optimization")
            st.markdown("Finding the Efficient Frontier by simulating portfolios of these assets.")
            
            num_portfolios = 3000
            results = np.zeros((3, num_portfolios))
            weights_record = []
            
            for i in range(num_portfolios):
                weights = np.random.random(len(tickers))
                weights /= np.sum(weights)
                weights_record.append(weights)
                
                port_return = np.sum(mean_returns * weights)
                port_stddev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                results[0,i] = port_return
                results[1,i] = port_stddev
                results[2,i] = (port_return - risk_free_rate) / port_stddev # Sharpe Ratio
                
            # Find optimal portfolios
            max_sharpe_idx = np.argmax(results[2])
            sdp, rp = results[1,max_sharpe_idx], results[0,max_sharpe_idx]
            max_sharpe_allocation = pd.DataFrame(weights_record[max_sharpe_idx], index=tickers, columns=['Weight'])
            max_sharpe_allocation.Weight = [round(i*100,2) for i in max_sharpe_allocation.Weight]
            
            min_vol_idx = np.argmin(results[1])
            sdp_min, rp_min = results[1,min_vol_idx], results[0,min_vol_idx]
            min_vol_allocation = pd.DataFrame(weights_record[min_vol_idx], index=tickers, columns=['Weight'])
            min_vol_allocation.Weight = [round(i*100,2) for i in min_vol_allocation.Weight]

            # Plotting Efficient Frontier
            fig = go.Figure()
            # Random portfolios
            fig.add_trace(go.Scatter(
                x=results[1,:], y=results[0,:],
                mode='markers',
                marker=dict(color=results[2,:], colorscale='Viridis', showscale=True, size=5, line=dict(width=1, color='DarkSlateGrey')),
                name='Simulated Portfolios',
                text=[f"Sharpe: {sr:.2f}" for sr in results[2,:]]
            ))
            # Max Sharpe Point
            fig.add_trace(go.Scatter(x=[sdp], y=[rp], mode='markers', marker=dict(color='red', size=15, symbol='star'), name='Maximum Sharpe'))
            # Min Vol Point
            fig.add_trace(go.Scatter(x=[sdp_min], y=[rp_min], mode='markers', marker=dict(color='blue', size=15, symbol='star'), name='Minimum Volatility'))

            fig.update_layout(title='Portfolio Efficient Frontier', xaxis_title='Annualized Volatility (Risk)', yaxis_title='Annualized Expected Return', template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

            # Display Weights
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Max Sharpe Portfolio Weights")
                st.dataframe(max_sharpe_allocation.style.format("{:.2f}%"), use_container_width=True)
                st.metric("Expected Return", f"{rp*100:.2f}%")
                st.metric("Annual Volatility", f"{sdp*100:.2f}%")
                st.metric("Sharpe Ratio", f"{results[2,max_sharpe_idx]:.2f}")
                
            with col2:
                st.subheader("Min Volatility Portfolio Weights")
                st.dataframe(min_vol_allocation.style.format("{:.2f}%"), use_container_width=True)
                st.metric("Expected Return", f"{rp_min*100:.2f}%")
                st.metric("Annual Volatility", f"{sdp_min*100:.2f}%")
                st.metric("Sharpe Ratio", f"{results[2,min_vol_idx]:.2f}")

        # --- TAB 3: AI CRITIQUE ---
        with tab3:
            st.header("🤖 AI Investment Committee")
            st.markdown("Send your generated Max Sharpe portfolio and fundamental screen to the Purdue GenAI model for professional qualitative critique.")
            
            if st.button("Generate Portfolio Critique"):
                with st.spinner("Analyzing portfolio strategy..."):
                    # Construct Prompt
                    prompt = f"""
                    I am proposing a portfolio composed of the following assets with weights optimized for the Maximum Sharpe Ratio:
                    {max_sharpe_allocation.to_string()}
                    
                    Here are the fundamental factor exposures for these assets:
                    {fundamentals_df.to_string(index=False)}
                    
                    The portfolio has an expected annualized return of {rp*100:.2f}% and volatility of {sdp*100:.2f}%.
                    Given these inputs, provide a hard-hitting critique. Are there hidden correlation risks? Are we inadvertently making a massive bet on a single factor (e.g., Growth/Tech) over others? 
                    Keep the critique to 3 short paragraphs.
                    """
                    
                    response = ask_genai(prompt)
                    st.success("Analysis Complete")
                    st.markdown("### Committee Feedback")
                    st.write(response)

