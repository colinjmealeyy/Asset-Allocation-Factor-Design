# Modern Portfolio Theory & Factor Design Sandbox

A professional-grade Streamlit application for analyzing asset allocation, calculating fundamental factor exposures (Value, Size, Quality, Momentum), and optimizing portfolio weights using Modern Portfolio Theory (MPT). 

The application also integrates with the **Purdue GenAI API** (`llama3.1:latest`) to act as an "AI Investment Committee," providing qualitative critiques on your selected portfolio weights and fundamental factor tilts.

## Features
- **Factor Design (Screening):** Pulls live fundamental data (Trailing P/E, Market Cap, ROE, 52-Week Change) via `yfinance` to score and rank selected stocks based on established quantitative factors.
- **Asset Allocation (MPT):** Generates an Efficient Frontier using 3,000 Monte Carlo simulations to find the Maximum Sharpe Ratio and Minimum Volatility portfolios.
- **AI Portfolio Critique:** Automatically passes optimized portfolio structures to the GenAI API for a professional review of macroeconomic and concentration risks.

## Installation

1. Clone this repository to your local machine:
```bash
git clone <your-repo-url>
cd Asset_Allocation_App
```

2. Install the required Python dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the root directory and add your Purdue GenAI API key:
```env
Purdue_GenAI_API_Key=your_api_key_here
```

## Usage

Run the Streamlit application using the following command:
```bash
python -m streamlit run app_allocation.py
```

Open a web browser and navigate to the URL provided in the terminal (usually `http://localhost:8501`). Enter your desired stock tickers in the sidebar to begin building and analyzing your portfolio.
