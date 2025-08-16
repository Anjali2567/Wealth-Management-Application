from matplotlib import pyplot as plt
from scipy import stats
from src.services.data_fetcher import DataFetcher
from services.macro_data_fetcher import MacroDataFetcher
from models.portfolio_optimization import PortfolioOptimization
from models.transformer import train_transformer
from sklearn.preprocessing import StandardScaler
from services.alpaca_trading import AlpacaTrading
# from services.huggingface_service import HuggingFaceService
from services.config import ALPACA_API_KEY, ALPACA_SECRET_KEY, FRED_API_KEY
import pandas as pd
import numpy as np


def main(tickers, all_tickers, start_date, end_date, risk_pref):
    """
    Main function to perform portfolio optimization.
    :param tickers: List of selected tickers for optimization.
    :param all_tickers: List of all available tickers.
    :param start_date: Start date for historical data.
    :param end_date: End date for historical data.
    :param risk_pref: User's risk preference for optimization.
    :return: Optimized portfolio weights and predicted returns.
    """
    # Initialize services for macroeconomic data, trading, and historical data fetching
    macro_fetcher = MacroDataFetcher(FRED_API_KEY)
    alpaca_trading = AlpacaTrading(api_key=ALPACA_API_KEY, secret_key=ALPACA_SECRET_KEY)
    data_fetcher = DataFetcher()
    # huggingface_service = HuggingFaceService()

    # Fetch historical data for all tickers
    historical_data = {}
    for ticker in all_tickers:
        data = data_fetcher.fetch_historical_data(ticker, start_date, end_date)
        if data is not None:
            historical_data[ticker] = data["Close"]

    # Check if historical data is available
    if not historical_data:
        return None, None, "No historical data available for portfolio optimization."

    # Process historical data to calculate biweekly returns
    historical_data_df = pd.DataFrame(historical_data)
    historical_data_df.index = pd.to_datetime(historical_data_df.index)
    historical_data_df = historical_data_df.sort_index()  


    biweekly_prices = historical_data_df.resample('2W-FRI').last()
    returns_uncleaned = np.log(biweekly_prices / biweekly_prices.shift(1)).dropna()

    # Remove outliers and clip extreme values in returns
    z_scores = np.abs(stats.zscore(returns_uncleaned))
    returns = returns_uncleaned[(z_scores < 3).all(axis=1)]

    returns = returns.clip(lower=returns.quantile(0.01), upper=returns.quantile(0.99), axis=1)

    # # Plot the returns data
    # # Save the plot as an image file
    # plt.figure(figsize=(12, 6))
    # returns.plot(ax=plt.gca())
    # plt.title("Biweekly Returns")
    # plt.xlabel("Date")
    # plt.ylabel("Return")
    # plt.legend(loc="upper left")
    # plt.grid(True)
    # plt.savefig("biweekly_returns.png")

    # Fetch macroeconomic indicators from FRED
    inflation_data = macro_fetcher.fetch_indicator("CPIAUCSL", start_date=start_date, end_date=end_date)
    gdp_data = macro_fetcher.fetch_indicator("GDPC1", start_date=start_date, end_date=end_date)
    federal_data = macro_fetcher.fetch_indicator("FEDFUNDS", start_date=start_date, end_date=end_date)
    unemployment_data = macro_fetcher.fetch_indicator("UNRATE", start_date=start_date, end_date=end_date)
    treasury_data = macro_fetcher.fetch_indicator("GS10", start_date=start_date, end_date=end_date)
    macro_data_df = pd.DataFrame({
        "Inflation": inflation_data,
        "GDP": gdp_data,
        "Federal Funds Rate": federal_data,
        "Unemployment Rate": unemployment_data,
        "10-Year Treasury Yield": treasury_data
    }).dropna()

    # Resample and align macroeconomic data with returns
    macro_data_df = macro_data_df.resample('2W-FRI').ffill().dropna()

    if not macro_data_df.empty:
        if not isinstance(macro_data_df.index, pd.DatetimeIndex):
            macro_data_df.index = pd.to_datetime(macro_data_df.index)
        if macro_data_df.index.tz is not None:
            macro_data_df.index = macro_data_df.index.tz_localize(None)
    if not isinstance(returns.index, pd.DatetimeIndex):
        returns.index = pd.to_datetime(returns.index)
    if getattr(returns.index, "tz", None) is not None:
        returns.index = returns.index.tz_localize(None)
    if not macro_data_df.empty:
        macro_data_df = macro_data_df.reindex(returns.index, method="ffill").fillna(method="ffill")

    # Scale returns and macroeconomic data
    returns_scaler = StandardScaler()
    macro_scaler = StandardScaler()
    scaled_returns = pd.DataFrame(
        returns_scaler.fit_transform(returns),
        index=returns.index,
        columns=returns.columns
    )
    scaled_macro = pd.DataFrame(
        macro_scaler.fit_transform(macro_data_df),
        index=macro_data_df.index,
        columns=macro_data_df.columns
    )

    # Combine scaled returns and macroeconomic data
    combined_data = pd.concat([scaled_returns, scaled_macro], axis=1).dropna()
    asset_columns = list(returns.columns)

    # Prepare features and targets for model training
    target_scaled = scaled_returns[asset_columns].shift(-1)
    aligned = combined_data.join(target_scaled, how='inner', rsuffix='_target').dropna()

    feature_cols = combined_data.columns
    target_cols = asset_columns

    feat_array = aligned[feature_cols].values.astype(np.float32)
    targ_array = aligned[target_cols].values.astype(np.float32)

    # Train transformer model and predict next returns
    next_scaled_returns = train_transformer(feat_array, targ_array, returns_scaler)

    predicted_unscaled = returns_scaler.inverse_transform(next_scaled_returns.reshape(1, -1)).ravel()
    predicted_returns = pd.Series(predicted_unscaled, index=asset_columns)

    # Perform portfolio optimization using predicted returns
    returns_for_optimization = returns[tickers]
    predicted_returns_for_optimization = predicted_returns[tickers]

    portfolio_optimizer = PortfolioOptimization(returns_for_optimization, predicted_returns_for_optimization)
    optimized_weights = portfolio_optimizer.optimize_portfolio(risk_profile=risk_pref)
    if optimized_weights is None:
        return None, None, "Portfolio optimization failed."

    optimized_weights = [max(0, weight) for weight in optimized_weights]
    total_weight = sum(optimized_weights)
    percentage_weights = {ticker: round((weight / total_weight) * 100, 2) for ticker, weight in zip(asset_columns, optimized_weights)}

    percentage_weights = {ticker: weight for ticker, weight in percentage_weights.items() if weight > 0.00}

    # Calculate portfolio metrics (Sharpe and Sortino ratios)
    risk_free_return = 0.000769
    sharpe_ratio = portfolio_optimizer.calculate_sharpe_ratio(optimized_weights, risk_free_return)
    sortino_ratio = portfolio_optimizer.calculate_sortino_ratio(optimized_weights, risk_free_return)
    max_drawdown = portfolio_optimizer.calculate_max_drawdown()

    print("Sharpe Ratio:", sharpe_ratio)
    print("Sortino Ratio:", sortino_ratio)
    print("Max Drawdown:", max_drawdown)

    # Interpret portfolio results using HuggingFaceService
    # explanation = huggingface_service.interpret_portfolio_results(
    #     weights=optimized_weights,
    #     tickers=asset_columns,
    #     predicted_returns=predicted_returns
    # )

    # Return optimized weights and predicted returns
    return percentage_weights, predicted_returns #, explanation