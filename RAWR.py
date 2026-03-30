import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import mysql.connector
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt
from sklearn.linear_model import LinearRegression
from pandas import Timestamp
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.dates as mdates
from collections import defaultdict
from difflib import get_close_matches


class ProfessionalTheme:
    COLORS = {
        'primary': '#2C3E50',
        'secondary': '#34495E',
        'accent': '#3498DB',
        'success': '#27AE60',
        'warning': '#F39C12',
        'danger': '#E74C3C',
        'light': '#ECF0F1',
        'dark': '#2C3E50',
        'text_light': '#FFFFFF',
        'text_dark': '#2C3E50',
        'background': '#F8F9FA',
        'card_bg': '#FFFFFF'
    }
    
    FONTS = {
        'title': ('Segoe UI', 17, 'bold'),
        'heading': ('Segoe UI', 15, 'bold'),
        'subheading': ('Segoe UI', 13, 'bold'),
        'body': ('Segoe UI', 10),
        'small': ('Segoe UI', 10)
    }

class CardFrame(ttk.Frame):
    def __init__(self, parent, title="", **kwargs):
        super().__init__(parent, **kwargs)
        self.configure(style="Card.TFrame")
        
        if title:
            title_label = ttk.Label(self, text=title, font=ProfessionalTheme.FONTS['heading'],
                                   foreground=ProfessionalTheme.COLORS['primary'])
            title_label.pack(side="top", fill="x", padx=10, pady=(10, 5))
        
        self.content_frame = ttk.Frame(self)
        self.content_frame.pack(fill="both", expand=True, padx=10, pady=5)

def get_data():
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",  
        database="indicators"
    )
    query = """SELECT year, month, total_job_vacancies, total_registered_applicants,
                      total_referred_applicants, total_placed_applicants
               FROM monthly_totals"""
    df = pd.read_sql(query, conn)
    conn.close()

    df["date"] = pd.to_datetime(df["year"].astype(str) + "-" +
                                df["month"].astype(str).str.zfill(2) + "-01")
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df = df.set_index("date")
    return df

def linear_regression_forecast(series, periods=12):
    """Linear regression forecasting"""
    if len(series) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, None
    
    series = series.dropna()
    if len(series) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, None
    
    try:
        X = np.arange(len(series)).reshape(-1, 1) 
        y = series.values

        model = LinearRegression()
        model.fit(X, y)
        
        last_index = len(series)
        future_indices = np.arange(last_index, last_index + periods).reshape(-1, 1)
        forecast_values = model.predict(future_indices)

        last_date = series.index[-1]
        forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                     periods=periods, freq='MS')
        forecast_series = pd.Series(forecast_values, index=forecast_index)
        
        fitted_values = model.predict(X)
        smoothed_series = pd.Series(fitted_values, index=series.index)
        
        metrics = {
            'model_type': 'Linear Regression',
            'r_squared': model.score(X, y),
            'slope': model.coef_[0],
            'intercept': model.intercept_
        }
        
        return forecast_series, smoothed_series, metrics, model
        
    except Exception as e:
        print(f"Linear regression failed: {e}")
        last_value = series.iloc[-1]
        last_date = series.index[-1]
        forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                     periods=periods, freq='MS')
        forecast_series = pd.Series([last_value] * periods, index=forecast_index)
        return forecast_series, pd.Series(dtype=float), {'model_type': 'Fallback (Last Value)'}, None

def enhanced_holt_winters_forecast(series, periods=12, seasonal_periods=12, 
                                 include_smoothed=True, optimize=True):
    """
    Enhanced Holt-Winters forecasting with proper trend and seasonality
    """
    if len(series) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, None

    series = series.dropna()
    
    if len(series) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, None
    
    metrics = {}
    best_forecast = pd.Series(dtype=float)
    best_smoothed = pd.Series(dtype=float)
    best_model = None
    
    data_length = len(series)
    
    try:
        # Try different model configurations based on data length
        if data_length >= seasonal_periods * 2:
            # Enough data for full Holt-Winters with seasonality
            try:
                # Try additive seasonality first
                model = ExponentialSmoothing(
                    series, 
                    trend='add', 
                    seasonal='add', 
                    seasonal_periods=seasonal_periods,
                    initialization_method='estimated'
                )
                fit = model.fit()
                forecast = fit.forecast(periods)
                best_forecast = forecast
                best_model = fit
                metrics['model_type'] = 'Holt-Winters (Additive Seasonality)'
                
            except Exception as e:
                # Fall back to multiplicative seasonality
                try:
                    model = ExponentialSmoothing(
                        series, 
                        trend='add', 
                        seasonal='mul', 
                        seasonal_periods=seasonal_periods,
                        initialization_method='estimated'
                    )
                    fit = model.fit()
                    forecast = fit.forecast(periods)
                    best_forecast = forecast
                    best_model = fit
                    metrics['model_type'] = 'Holt-Winters (Multiplicative Seasonality)'
                except Exception as e2:
                    # Fall back to non-seasonal but with trend
                    model = ExponentialSmoothing(
                        series, 
                        trend='add', 
                        seasonal=None,
                        initialization_method='estimated'
                    )
                    fit = model.fit()
                    forecast = fit.forecast(periods)
                    best_forecast = forecast
                    best_model = fit
                    metrics['model_type'] = 'Holt (Additive Trend)'
        
        elif data_length >= 6:
            # Not enough for seasonality, but enough for trend
            try:
                # Try additive trend
                model = ExponentialSmoothing(
                    series, 
                    trend='add', 
                    seasonal=None,
                    initialization_method='estimated'
                )
                fit = model.fit()
                forecast = fit.forecast(periods)
                best_forecast = forecast
                best_model = fit
                metrics['model_type'] = 'Holt (Additive Trend)'
                
            except Exception as e:
                # Try multiplicative trend
                try:
                    model = ExponentialSmoothing(
                        series, 
                        trend='mul', 
                        seasonal=None,
                        initialization_method='estimated'
                    )
                    fit = model.fit()
                    forecast = fit.forecast(periods)
                    best_forecast = forecast
                    best_model = fit
                    metrics['model_type'] = 'Holt (Multiplicative Trend)'
                except Exception as e2:
                    # Fall back to simple exponential smoothing
                    model = ExponentialSmoothing(
                        series, 
                        trend=None, 
                        seasonal=None,
                        initialization_method='estimated'
                    )
                    fit = model.fit()
                    forecast = fit.forecast(periods)
                    best_forecast = forecast
                    best_model = fit
                    metrics['model_type'] = 'Simple Exponential Smoothing'
        
        else:
            # Very little data - use simple methods
            try:
                model = ExponentialSmoothing(
                    series, 
                    trend=None, 
                    seasonal=None,
                    initialization_method='estimated'
                )
                fit = model.fit()
                forecast = fit.forecast(periods)
                best_forecast = forecast
                best_model = fit
                metrics['model_type'] = 'Simple Exponential Smoothing'
            except Exception as e:
                # Ultimate fallback - use trend from last few points
                if len(series) >= 3:
                    # Calculate simple linear trend from last 3 points
                    last_points = series.iloc[-3:]
                    x = np.arange(len(last_points))
                    slope = np.polyfit(x, last_points.values, 1)[0]
                    last_value = series.iloc[-1]
                    
                    forecast_values = []
                    for i in range(1, periods + 1):
                        forecast_values.append(last_value + (slope * i))
                    
                    last_date = series.index[-1]
                    forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                                 periods=periods, freq='MS')
                    best_forecast = pd.Series(forecast_values, index=forecast_index)
                    metrics['model_type'] = 'Linear Trend (Last 3 points)'
                else:
                    # Just use last value
                    last_value = series.iloc[-1]
                    last_date = series.index[-1]
                    forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                                 periods=periods, freq='MS')
                    best_forecast = pd.Series([last_value] * periods, index=forecast_index)
                    metrics['model_type'] = 'Last Value'
            
    except Exception as e:
        print(f"All forecasting methods failed: {e}")
        # Final fallback
        last_value = series.iloc[-1] if len(series) > 0 else 0
        last_date = series.index[-1]
        forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                     periods=periods, freq='MS')
        best_forecast = pd.Series([last_value] * periods, index=forecast_index)
        metrics['model_type'] = 'Fallback (Last Value)'
    
    # Get smoothed values if requested and model is available
    if include_smoothed and best_model is not None and hasattr(best_model, 'fittedvalues'):
        try:
            best_smoothed = pd.Series(best_model.fittedvalues, index=series.index)
        except:
            best_smoothed = pd.Series(dtype=float)
    
    return best_forecast, best_smoothed, metrics, best_model

def backtest_forecast(series, forecast_date, periods=12, seasonal_periods=12, use_linear_regression=False):
    """
    Backtest forecasting accuracy by creating a forecast from a past date
    and comparing with actual data
    """
    # Get data up to the forecast date
    train_data = series[series.index <= forecast_date]
    
    if len(train_data) < 2:
        return None, None, {}
    
    # Generate forecast from that date
    if use_linear_regression:
        forecast, _, metrics, _ = linear_regression_forecast(train_data, periods=periods)
    else:
        forecast, _, metrics, _ = enhanced_holt_winters_forecast(
            train_data, periods=periods, seasonal_periods=seasonal_periods
        )
    
    # Get actual data for the forecast period
    actual_start = forecast_date + pd.DateOffset(months=1)
    actual_end = forecast_date + pd.DateOffset(months=periods)
    actual_data = series[(series.index >= actual_start) & (series.index <= actual_end)]
    
    if len(actual_data) == 0 or len(forecast) == 0:
        return None, None, {}
    
    # Align forecast and actual data by index
    common_dates = forecast.index.intersection(actual_data.index)
    if len(common_dates) == 0:
        return None, None, {}
    
    forecast_aligned = forecast[common_dates]
    actual_aligned = actual_data[common_dates]
    
    # Calculate accuracy metrics
    accuracy_metrics = {}
    if len(forecast_aligned) > 0:
        accuracy_metrics['mse'] = mean_squared_error(actual_aligned, forecast_aligned)
        accuracy_metrics['mae'] = mean_absolute_error(actual_aligned, forecast_aligned)
        accuracy_metrics['rmse'] = np.sqrt(accuracy_metrics['mse'])
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        try:
            accuracy_metrics['mape'] = mean_absolute_percentage_error(actual_aligned, forecast_aligned) * 100
        except:
            accuracy_metrics['mape'] = float('inf')
        
        # Calculate bias (average error)
        accuracy_metrics['bias'] = (forecast_aligned - actual_aligned).mean()
        
        # Calculate accuracy percentage (1 - MAPE/100)
        accuracy_metrics['accuracy_pct'] = max(0, 100 - accuracy_metrics['mape'])
    
    return forecast_aligned, actual_aligned, accuracy_metrics


def forecast_plot(indicator, view_mode, start_year, start_month, end_year, end_month, 
                 compare_years=None, show_smoothed=True, show_backtest=False, 
                 backtest_date=None, use_linear_regression=False):
    df_full = get_data()
    indicators_list = ["total_job_vacancies", "total_registered_applicants", "total_referred_applicants", "total_placed_applicants"]
    chosen = indicators_list if indicator == "All" else [indicator]

    colors = {
        "total_job_vacancies": "tab:blue",
        "total_registered_applicants": "tab:orange",
        "total_referred_applicants": "tab:green",
        "total_placed_applicants": "tab:red"
    }
    
    label_map = {
        "total_job_vacancies": "Vacancies",
        "total_registered_applicants": "Applicants",
        "total_referred_applicants": "Referred",
        "total_placed_applicants": "Placed"
    }

    # Create display range with month precision - FIXED: Use exact range for visualization
    display_start = Timestamp(int(start_year), int(start_month), 1)
    
    if int(end_month) == 12:
        display_end = Timestamp(int(end_year), 12, 31)
    else:
        display_end = Timestamp(int(end_year), int(end_month) + 1, 1) - pd.Timedelta(days=1)

    view_mode = view_mode.strip().lower()
    freq_map = {"monthly": "MS", "quarterly": "QS", "yearly": "YS"}
    freq = freq_map.get(view_mode, "MS")

    if (compare_years and len(compare_years) == 2) or show_backtest:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(15, 8))
        ax2 = None
    
    total_months = (display_end.year - display_start.year) * 12 + (display_end.month - display_start.month + 1)

    ax1.set_xlim(display_start, display_end)

    if total_months <= 12:  # 1 year or less
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    elif total_months <= 24:  # 1–2 years
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    elif total_months <= 36:  # 2–3 years
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    else:  # more than 3 years
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    forecasts_out = {}
    model_info_text = ""
    backtest_info_text = ""

    # Main plot (historical + forecast + smoothed) on first subplot
    for ind in chosen:
        color = colors.get(ind, "black")
        series_full = df_full[ind].sort_index().dropna()
        if series_full.empty:
            ax1.text(0.5, 0.5, f"No data for {ind}", transform=ax1.transAxes, ha="center")
            continue
       
        forecast_horizon = 12  # adjust if needed

        if freq != "MS":
            hist_plot = series_full.resample(freq).sum()
        else:
            hist_plot = series_full.copy()

        if hist_plot.empty:
            continue

        # Enhanced forecast generation - use FULL data for forecasting
        last_obs = series_full.index.max()  # Use full data's last observation
        last_val = series_full.iloc[-1] if not series_full.empty else 0
        
        # Determine periods based on view frequency
        if freq == "MS":       # Monthly
            periods = 12
        elif freq == "QS":     # Quarterly
            periods = 4
        elif freq == "AS":     # Yearly
            periods = 1
        else:
            periods = 12

        if use_linear_regression:
            forecast_series, smoothed_series, metrics, best_model = linear_regression_forecast(
                series_full, periods=periods
            )
        else:
            forecast_series, smoothed_series, metrics, best_model = enhanced_holt_winters_forecast(
                series_full, periods=periods, seasonal_periods=12
            )

        last_val = series_full.iloc[-1] if not series_full.empty else 0
        last_obs = series_full.index[-1]

        if not forecast_series.empty:
            if freq == "MS":
                forecast_start = last_obs + pd.DateOffset(months=1)
            elif freq == "QS":
                forecast_start = (last_obs + pd.offsets.QuarterEnd()).replace(day=1)
            elif freq == "YS":
                forecast_start = pd.Timestamp(year=last_obs.year + 1, month=1, day=1)

            forecast_series.index = pd.date_range(
                start=forecast_start,
                periods=len(forecast_series),
                freq=freq
            )

            # Connect last historical value correctly
            last_hist_series = pd.Series([last_val], index=[last_obs])
            
            # Concatenate last historical point + forecast
            forecast_with_connection = pd.concat([last_hist_series, forecast_series]).sort_index()

            # Ensure QS/YS alignment for plotting
            if freq in ["QS", "YS"]:
                forecast_with_connection = forecast_with_connection.asfreq('D')  # daily timestamps for plotting
        else:
            # No forecast returned
            forecast_with_connection = pd.Series([last_val], index=[last_obs])

        # Clean forecast series
        forecast_with_connection = forecast_with_connection.dropna().sort_index()

        # Ensure smoothed series is properly indexed
        if show_smoothed and not smoothed_series.empty:
            smoothed_series.index = pd.to_datetime(smoothed_series.index, errors='coerce')
            smoothed_series = smoothed_series.dropna().sort_index()

        # Save forecast
        forecasts_out[ind] = {
            'forecast': forecast_with_connection,
            'smoothed': smoothed_series,
            'metrics': metrics,
            'model': best_model
        }

        # Build model info text (REMOVED from chart display)
        if metrics.get('model_type'):
            if use_linear_regression and 'r_squared' in metrics:
                model_info_text += f"{ind}: {metrics['model_type']} (R²: {metrics['r_squared']:.3f})\n"
            else:
                model_info_text += f"{ind}: {metrics['model_type']}\n"

        # For Linear Regression: Plot the complete linear trend line
        if use_linear_regression and 'complete_trend' in metrics:
            complete_trend = metrics['complete_trend'] 

            complete_trend.index = pd.to_datetime(complete_trend.index, errors='coerce')
            complete_trend = complete_trend.sort_index()

            if freq != "MS":
                complete_trend = complete_trend.resample(freq).sum()
            
            # Filter to display range for visualization only
            complete_trend_display = complete_trend[
                (complete_trend.index >= display_start) & 
                (complete_trend.index <= display_end)
            ]
            
            if not complete_trend_display.empty:
                # Plot the complete linear trend (historical + forecast as one continuous line)
                ax1.plot(complete_trend_display.index, complete_trend_display.values,
                    linewidth=3, color=color, linestyle="-", alpha=0.9, label=f"{ind} - Trend")
                
                # Plot historical data as a clean line (no markers) - within display range
                hist_display = hist_plot[
                    (hist_plot.index >= display_start) & 
                    (hist_plot.index <= display_end)
                ]
                if not hist_display.empty:
                    ax1.plot(hist_display.index, hist_display.values, linewidth=2, color=color, linestyle="-", alpha=0.7, label=None)
        
        else:
            
            # Plot historical data within display range
            hist_display = hist_plot[
                (hist_plot.index >= display_start) & 
                (hist_plot.index <= display_end)
            ]
            if not hist_display.empty:
                ax1.plot(hist_display.index, hist_display.values, linewidth=2, color=color, linestyle="-", alpha=0.7, label=None)

            if show_smoothed and not smoothed_series.empty:
                
                smoothed_display = smoothed_series[
                    (smoothed_series.index >= display_start) & 
                    (smoothed_series.index <= display_end)
                ]
                if freq != "MS" and not smoothed_display.empty:
                    smoothed_display = smoothed_display.resample(freq).sum()
                
                if not smoothed_display.empty:
                    ax1.plot(smoothed_display.index, smoothed_display.values,
                        linewidth=2, color=color, linestyle=":", alpha=0.8, label=None)

            # Plot forecast within display range
            if not forecast_series.empty:
                connection_point = forecast_series.iloc[0]
                connection_index = forecast_series.index[0]

                forecast_with_connection = pd.concat([
                    pd.Series([last_val], index=[last_obs]),
                    forecast_series
                ])
                forecast_with_connection = forecast_with_connection.sort_index()

                # Force index to datetime
                forecast_with_connection.index = pd.to_datetime(forecast_with_connection.index, errors='coerce')

                # Sort index safely
                forecast_with_connection = forecast_with_connection.sort_index()

                # Include all forecast points beyond last historical value
                forecast_display = forecast_series[
                    (forecast_series.index >= display_start) &
                    (forecast_series.index <= display_end)
                ]

                if not forecast_display.empty:
                    # Connect last historical point if forecast exists in range
                    forecast_to_plot = pd.concat([pd.Series([last_val], index=[last_obs]), forecast_display])
                    ax1.plot(forecast_to_plot.index, forecast_to_plot.values,
                            linewidth=3, color=color, linestyle="--", alpha=0.9, label=f"{ind} - Fcst")

                    # Add confidence interval (simplified) - within display range
                    if len(forecast_series) > 0:
                        try:
                            # Better confidence interval using historical residuals
                            if best_model is not None and hasattr(best_model, 'fittedvalues'):
                                residuals = series_full - best_model.fittedvalues
                                std_error = residuals.std()
                            else:
                                # Fallback to percentage-based confidence
                                std_error = series_full.std()
                                if pd.isna(std_error) or std_error == 0:
                                    std_error = 1
                            
                            confidence_upper = forecast_series + (1.96 * std_error)
                            confidence_lower = forecast_series - (1.96 * std_error)
                            # Ensure confidence bounds don't go negative for positive-only data
                            confidence_lower = confidence_lower.clip(lower=0)
                            
                            # Filter confidence intervals to display range
                            confidence_upper_display = confidence_upper[
                                (confidence_upper.index >= display_start) & 
                                (confidence_upper.index <= display_end)
                            ]
                            confidence_lower_display = confidence_lower[
                                (confidence_lower.index >= display_start) & 
                                (confidence_lower.index <= display_end)
                            ]
                            
                            if not confidence_upper_display.empty and not confidence_lower_display.empty:
                                common_index = confidence_upper_display.index.intersection(confidence_lower_display.index)

                                if not common_index.empty:
                                    ax1.fill_between(common_index, confidence_lower_display.loc[common_index],
                                        confidence_upper_display.loc[common_index],
                                        color=color, alpha=0.15, label=None)
                        except Exception as e:
                            print(f"Confidence interval error for {ind}:", e)

        # Backtesting: Compare forecast with actual data
        if show_backtest and backtest_date and ax2 is not None:
            backtest_forecast_series, backtest_actual_series, backtest_metrics = backtest_forecast(
                series_full, backtest_date, periods=periods, use_linear_regression=use_linear_regression
            )

            if backtest_forecast_series is not None and backtest_actual_series is not None:
                backtest_forecast_series.index = pd.to_datetime(backtest_forecast_series.index, errors='coerce').dropna()
                backtest_actual_series.index = pd.to_datetime(backtest_actual_series.index, errors='coerce').dropna()

                if freq != "MS":
                    backtest_forecast_series = backtest_forecast_series.resample(freq).mean()
                    backtest_actual_series = backtest_actual_series.resample(freq).mean()

                if not backtest_forecast_series.empty and not backtest_actual_series.empty:
                    ax2.plot(backtest_forecast_series.index, backtest_forecast_series.values,
                            linewidth=2, color=color, linestyle="--", alpha=0.8,
                            label=f"{ind} (Backtest Forecast)")

                    ax2.plot(backtest_actual_series.index, backtest_actual_series.values,
                            linewidth=2, color=color, linestyle="-", alpha=0.8,
                            label=f"{ind} (Actual)")

                    if backtest_metrics:
                        accuracy_info = f"Acc: {backtest_metrics.get('accuracy_pct', 0):.1f}%"
                        backtest_info_text += f"{ind}: {accuracy_info}, RMSE: {backtest_metrics.get('rmse', 0):.0f}\n"
    # Format main chart title
    start_month_name = pd.to_datetime(f"{start_year}-{start_month}-01").strftime("%B")
    end_month_name = pd.to_datetime(f"{end_year}-{end_month}-01").strftime("%B")
    
    # Update title to reflect model type and smoothed values
    model_type = "Linear Regression" if use_linear_regression else "Holt-Winters"
    smoothed_status = "with Smoothed Values" if show_smoothed and not use_linear_regression else ""
    main_title = f"{model_type} Forecast {smoothed_status} — {view_mode} view\n({start_month_name} {start_year} to {end_month_name} {end_year})"
    ax1.set_title(main_title, fontsize=14, pad=20)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Value")
    ax1.grid(True, alpha=0.3)
    
    ax1.set_xlim(display_start, display_end)

    handles, labels = ax1.get_legend_handles_labels()

    seen = {}
    for h, l in zip(handles, labels):
        if l:
            base = l.split(' - ')[0] 
            if base not in seen:
                seen[base] = h

    indicator_handles = [
        Line2D([0], [0], color='tab:blue', lw=2, label='Vacancies'),
        Line2D([0], [0], color='tab:orange', lw=2, label='Applicants'),
        Line2D([0], [0], color='tab:green', lw=2, label='Referred'),
        Line2D([0], [0], color='tab:red', lw=2, label='Placed')
    ]

    # Style guide (black lines / shaded)
    style_handles = [
        Line2D([0], [0], color='black', linestyle='-', lw=2, label='Trend'),
        Line2D([0], [0], color='black', linestyle=':', lw=2, label='Smooth'),
        Line2D([0], [0], color='black', linestyle='--', lw=2, label='Forecast'),
        Patch(facecolor='gray', alpha=0.2, label='Interval')
    ]

    # Combine in ONE legend
    legend = ax1.legend(
        indicator_handles + style_handles,
        [h.get_label() for h in indicator_handles + style_handles],
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=9,
        frameon=True,
        title="Legend"
    )
    if legend:
        legend.set_draggable(True)
        
        # Add backtest accuracy information
    if backtest_info_text:
        ax2.text(0.02, 0.98, f"Backtest Accuracy:\n{backtest_info_text}", transform=ax2.transAxes,
                verticalalignment='top', fontsize=8, bbox=dict(boxstyle="round,pad=0.3", 
                facecolor="lightyellow", alpha=0.7))
    
    # Handle year comparison if not showing backtest
    elif compare_years and len(compare_years) == 2 and ax2 is not None:
        year1, year2 = compare_years
        older_year = min(year1, year2)
        newer_year = max(year1, year2)
        
        comparison_data = {}
        # Extract data for comparison years
        for year in [older_year, newer_year]:
            year_start = Timestamp(year, 1, 1)
            year_end = Timestamp(year, 12, 31)
            year_data = {}
            for ind in chosen:
                series = df_full[ind].sort_index().dropna()
                year_series = series[(series.index >= year_start) & (series.index <= year_end)]
                if not year_series.empty:
                    # Resample to view frequency if needed
                    if freq != "MS":
                        year_series = year_series.resample(freq).sum()
                    year_data[ind] = year_series
            comparison_data[year] = year_data
        
        # Plot comparison chart
        for ind in chosen:
            color = colors.get(ind, "black")
            
            # Plot older year with dotted lines (no markers)
            if older_year in comparison_data and ind in comparison_data[older_year] and not comparison_data[older_year][ind].empty:
                year_data = comparison_data[older_year][ind]
                # Create x-axis labels for comparison (months/quarters)
                if freq == "MS":  # Monthly
                    x_labels = [d.strftime('%b') for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                elif freq == "QS":  # Quarterly
                    x_labels = [f'Q{(d.month-1)//3+1}' for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                else:  # Yearly
                    x_labels = [str(d.year) for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                
                ax2.plot(x_positions, year_data.values, 
                        linewidth=2.5, color=color, linestyle=":", alpha=0.9,
                        label=f"{ind} ({older_year})")
            
            # Plot newer year with solid lines (no markers)
            if newer_year in comparison_data and ind in comparison_data[newer_year] and not comparison_data[newer_year][ind].empty:
                year_data = comparison_data[newer_year][ind]
                # Create x-axis labels for comparison
                if freq == "MS":  # Monthly
                    x_labels = [d.strftime('%b') for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                elif freq == "QS":  # Quarterly
                    x_labels = [f'Q{(d.month-1)//3+1}' for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                else:  # Yearly
                    x_labels = [str(d.year) for d in year_data.index]
                    x_positions = np.arange(len(year_data))
                
                ax2.plot(x_positions, year_data.values, 
                        linewidth=2.5, color=color, linestyle="-", alpha=0.9,
                        label=f"{ind} ({newer_year})")
        
        # Set comparison chart properties
        ax2.set_title(f"Year Comparison: {older_year} vs {newer_year} (Dotted: {older_year}, Solid: {newer_year})", fontsize=13)
        ax2.set_xlabel(f"Time Period ({view_mode})")
        ax2.set_ylabel("Value")
        ax2.grid(True, alpha=0.3)
        
        # Set x-axis ticks and labels for comparison chart
        if freq in ["MS", "QS"] and comparison_data:
            # Use the first available data to set x-ticks
            for year_data in comparison_data.values():
                if year_data:
                    first_data = next(iter(year_data.values()))
                    if not first_data.empty:
                        if freq == "MS":
                            x_labels = [d.strftime('%b') for d in first_data.index]
                        else:  # Quarterly
                            x_labels = [f'Q{(d.month-1)//3+1}' for d in first_data.index]
                        x_positions = np.arange(len(first_data))
                        ax2.set_xticks(x_positions)
                        ax2.set_xticklabels(x_labels)
                        break

        # Get current handles and labels
        handles, labels = ax1.get_legend_handles_labels()

        seen = {}
        for h, l in zip(handles, labels):
            if l and all(x not in l for x in ["Hist", "Fcst", "Smooth", "Trend", "CI"]):
                seen[l] = h

        indicator_handles = list(seen.values())
        indicator_labels = list(seen.keys())

        # Style guide handles
        style_handles = [
            Line2D([0], [0], color='black', linestyle=':', linewidth=2, label='Smooth'),
            Line2D([0], [0], color='black', linestyle='--', linewidth=2, label='Forecast'),
            Patch(facecolor='gray', alpha=0.2, label='Interval')
        ]

        # Combine into one legend with exactly 8 entries
        legend = ax1.legend(
            indicator_handles + style_handles,
            indicator_labels + [h.get_label() for h in style_handles],
            loc='upper left',
            bbox_to_anchor=(1.02, 1),
            fontsize=9,
            frameon=True,
            title="Legend"
        )
        legend.set_draggable(True)

    fig.tight_layout()
    plt.subplots_adjust(right=0.82)  
    fig.autofmt_xdate()
    return fig, forecasts_out

# MISMATCH ANALYZER MODULE =================================
def open_mismatch_analyzer():
    """
    Opens an interactive Supply-Demand Mismatch Analyzer with Top N filter.
    Connected to the LIVE MySQL Database (occupational_indicators).
    """
    import mysql.connector
    import pandas as pd
    import tkinter as tk
    from tkinter import ttk, messagebox
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    # 1. Fetch live data from the database
    try:
        conn = mysql.connector.connect(host="localhost", user="root", password="", database="indicators")
        query = """SELECT year, month, psoc_code, job_title,
                          job_vacancies, referred_applicants 
                   FROM occupational_indicators"""
        df_live = pd.read_sql(query, conn)
        conn.close()

        if df_live.empty:
            messagebox.showinfo("No Data", "The occupational_indicators table is empty. Please add data first!")
            return

        df_live['Date'] = pd.to_datetime(df_live['year'].astype(str) + '-' +
                                         df_live['month'].astype(str).str.zfill(2) + '-01')

    except Exception as e:
        messagebox.showerror("Database Error", f"Could not fetch data: {e}")
        return

    # 2. Create the New Window
    mismatch_win = tk.Toplevel(root)
    mismatch_win.title("Supply-Demand Mismatch Analyzer")
    mismatch_win.geometry("950x700")
    mismatch_win.configure(bg=ProfessionalTheme.COLORS['background'])

    # Title
    ttk.Label(mismatch_win, text="📊 Occupational Supply vs. Demand", 
              font=ProfessionalTheme.FONTS['title'],
              foreground=ProfessionalTheme.COLORS['primary'],
              background=ProfessionalTheme.COLORS['background']).pack(pady=(15, 5))

    # 3. Control Panel
    control_frame = ttk.Frame(mismatch_win, style="Card.TFrame")
    control_frame.pack(fill="x", padx=20, pady=10)

    # Local UI Variables
    local_s_year = tk.StringVar(value="2023")
    local_s_month = tk.StringVar(value="01 - January")
    local_e_year = tk.StringVar(value="2026")
    local_e_month = tk.StringVar(value="12 - December")
    top_n_var = tk.IntVar(value=5)  # Top N default 5

    months_list = [f"{m:02d} - {pd.to_datetime(f'2000-{m}-01').strftime('%B')}" for m in range(1, 13)]
    years_list = [str(y) for y in range(2023, 2027)]

    # Date selection widgets
    ttk.Label(control_frame, text="From:").pack(side="left", padx=(10, 5), pady=10)
    ttk.Combobox(control_frame, textvariable=local_s_month, values=months_list, state="readonly", width=12).pack(side="left", padx=2)
    ttk.Combobox(control_frame, textvariable=local_s_year, values=years_list, state="readonly", width=6).pack(side="left", padx=(0, 15))
    ttk.Label(control_frame, text="To:").pack(side="left", padx=5)
    ttk.Combobox(control_frame, textvariable=local_e_month, values=months_list, state="readonly", width=12).pack(side="left", padx=2)
    ttk.Combobox(control_frame, textvariable=local_e_year, values=years_list, state="readonly", width=6).pack(side="left", padx=(0, 20))

    # Top N selection
    ttk.Label(control_frame, text="Top N:").pack(side="left", padx=5)
    ttk.Spinbox(control_frame, from_=1, to=50, textvariable=top_n_var, width=4).pack(side="left", padx=5)

    chart_frame = ttk.Frame(mismatch_win)
    chart_frame.pack(fill="both", expand=True, padx=20, pady=5)

    canvas_widget = [None, None]

    def draw_mismatch_chart():
        s_y = int(local_s_year.get())
        e_y = int(local_e_year.get())
        s_m = int(local_s_month.get()[:2])
        e_m = int(local_e_month.get()[:2])
        
        start_date = pd.Timestamp(s_y, s_m, 1)
        end_date = pd.Timestamp(e_y, e_m, 1) + pd.offsets.MonthEnd(0)

        mask = (df_live['Date'] >= start_date) & (df_live['Date'] <= end_date)
        filtered_df = df_live.loc[mask]

        # Clear previous chart
        if canvas_widget[0] is not None:
            canvas_widget[0].get_tk_widget().destroy()
            canvas_widget[1].destroy()

        if filtered_df.empty:
            ttk.Label(chart_frame, text=f"No data found between {start_date.strftime('%b %Y')} and {end_date.strftime('%b %Y')}", 
                      foreground=ProfessionalTheme.COLORS['danger']).pack(pady=50)
            return

        # Aggregate and sum supply/demand
        agg_df = filtered_df.groupby(['job_title', 'psoc_code'])[['referred_applicants', 'job_vacancies']].sum().reset_index()

        # Sort by demand and get Top N
        agg_df = agg_df.sort_values(by='job_vacancies', ascending=False).head(top_n_var.get())

        # Plot chart
        fig, ax = plt.subplots(figsize=(10, 5.5))
        fig.patch.set_facecolor(ProfessionalTheme.COLORS['background'])
        ax.set_facecolor(ProfessionalTheme.COLORS['background'])

        categories = agg_df['job_title'] + "\n(PSOC: " + agg_df['psoc_code'].astype(str) + ")"
        ax.barh(categories, agg_df['referred_applicants'], color='#3498DB', label='Supply (Referred)', height=0.6)
        ax.barh(categories, -agg_df['job_vacancies'], color='#E74C3C', label='Demand (Vacancies)', height=0.6)

        ax.axvline(0, color='black', linewidth=1)
        ax.set_xlabel("Number of People / Available Jobs")
        ax.set_title(f"Mismatches ({start_date.strftime('%b %Y')} to {end_date.strftime('%b %Y')})", pad=15)
        ax.grid(True, alpha=0.2, axis='x')
        ax.set_xticklabels([str(abs(int(tick))) for tick in ax.get_xticks()])
        ax.legend(loc='upper right')
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(canvas, chart_frame)
        toolbar.update()
        canvas.get_tk_widget().pack()
        canvas_widget[0] = canvas
        canvas_widget[1] = toolbar

    ttk.Button(control_frame, text="🔄 Filter Data", style="Primary.TButton", command=draw_mismatch_chart).pack(side="left", padx=10)

    draw_mismatch_chart()
# Enhanced OCCUPATIONAL DATA ENTRY =========================
def add_occupational_data_to_db(year, month, psoc_code, job_title, vacancies, registered, referred, placed):
    """
    Inserts granular occupational data into the new table.
    Also updates the main aggregate 'indicators' table so the Forecasting model doesn't break.
    """
    try:
        conn = mysql.connector.connect(host="localhost", user="root", password="", database="indicators")
        cursor = conn.cursor()
        
        # 1. Insert into the granular mismatch table
        insert_occ_query = """INSERT INTO occupational_indicators 
                             (year, month, psoc_code, job_title,
                              job_vacancies, registered_applicants, referred_applicants, placed_applicants)
                             VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                             ON DUPLICATE KEY UPDATE 
                             job_vacancies = %s, registered_applicants = %s, 
                             referred_applicants = %s, placed_applicants = %s"""
        
        occ_values = (year, month, psoc_code, job_title,
                      vacancies, registered, referred, placed,
                      vacancies, registered, referred, placed)
        cursor.execute(insert_occ_query, occ_values)
        
        # 2. Automatically Aggregate and Update the main 'indicators' table for the Holt-Winters Model
        # This keeps the Forecasting System completely synchronized!
        agg_query = """
            SELECT SUM(job_vacancies), SUM(registered_applicants), SUM(referred_applicants), SUM(placed_applicants)
            FROM occupational_indicators WHERE year = %s AND month = %s
        """
        cursor.execute(agg_query, (year, month))
        totals = cursor.fetchone()
        
        if totals and totals[0] is not None:
            update_main = """INSERT INTO indicators (year, month, job_vacancies, registered_applicants, referred_applicants, placed_applicants)
                             VALUES (%s, %s, %s, %s, %s, %s)
                             ON DUPLICATE KEY UPDATE 
                             job_vacancies = %s, registered_applicants = %s, referred_applicants = %s, placed_applicants = %s"""
            main_vals = (year, month, totals[0], totals[1], totals[2], totals[3], 
                         totals[0], totals[1], totals[2], totals[3])
            cursor.execute(update_main, main_vals)

        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Database error: {e}")
        return False

def open_data_entry_window():

    entry_window = tk.Toplevel(root)
    entry_window.title("PESO Data Entry")
    entry_window.geometry("1200x700")
    entry_window.configure(bg="#f0f4f8")

    # ===== Header =====
    tk.Label(entry_window, text="Add Data",
             font=("Segoe UI", 20, "bold"),
             bg="#f0f4f8", fg="#34495e").pack(pady=10)

    main_frame = tk.Frame(entry_window, bg="#f0f4f8")
    main_frame.pack(fill="both", expand=True, padx=15)

    # ===== Top Controls =====
    top_frame = tk.Frame(main_frame, bg="#d6eaf8", bd=1, relief="solid")
    top_frame.pack(fill="x", pady=10)

    month_options = [("January", 1), ("February", 2), ("March", 3), ("April", 4),
                     ("May", 5), ("June", 6), ("July", 7), ("August", 8),
                     ("September", 9), ("October", 10), ("November", 11), ("December", 12)]
    month_var = tk.StringVar()
    year_var = tk.StringVar()

    tk.Label(top_frame, text="Month:", bg="#d6eaf8").grid(row=0, column=0, padx=10, pady=10)
    month_cb = ttk.Combobox(top_frame, values=[m[0] for m in month_options], state="readonly")
    month_cb.grid(row=0, column=1)
    month_cb.bind("<<ComboboxSelected>>", lambda e: month_var.set(
        [num for name, num in month_options if name == month_cb.get()][0]))

    tk.Label(top_frame, text="Year:", bg="#d6eaf8").grid(row=0, column=2, padx=10)
    year_cb = ttk.Combobox(top_frame, values=[str(y) for y in range(2020, 2035)], state="readonly")
    year_cb.grid(row=0, column=3)
    year_cb.bind("<<ComboboxSelected>>", lambda e: year_var.set(year_cb.get()))

    # ===== Fetch occupations from DB =====
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",
            database="indicators"
        )
        cursor = conn.cursor()
        cursor.execute("SELECT psoc_code, job_title FROM psoc_reference")
        psoc_rows = cursor.fetchall()
        conn.close()

        occupations = {desc: code for code, desc in psoc_rows}           # original case
        occupations_lower = {desc.lower(): code for desc, code in psoc_rows} 

    except Exception as e:
        messagebox.showerror("DB Error", f"Could not fetch jobs: {e}")
        occupations = {}

    tab_data = {}

    def create_tab(name):
        frame = tk.Frame(notebook, bg="#ffffff")
        notebook.add(frame, text=name)

        entries = []

        # ===== Input Section =====
        input_frame = tk.Frame(frame, bg="#f0f8ff")
        input_frame.pack(fill="x", pady=10)

        occ_var = tk.StringVar()
        code_var = tk.StringVar()
        value_var = tk.StringVar()

        ttk.Label(input_frame, text="Occupation").grid(row=0, column=0, padx=5)
        occ_var = tk.StringVar()
        entry = tk.Entry(input_frame, textvariable=occ_var, width=40)
        entry.grid(row=0, column=1, padx=5)

        listbox = tk.Listbox(input_frame, height=5)
        listbox.grid(row=1, column=1, padx=5, sticky="ew")
        listbox.grid_remove()

        ttk.Label(input_frame, text="Code").grid(row=0, column=2)
        ttk.Entry(input_frame, textvariable=code_var, state="readonly", width=10).grid(row=0, column=3)

        ttk.Label(input_frame, text="Volume").grid(row=0, column=4)
        val_entry = ttk.Entry(input_frame, textvariable=value_var, width=10)
        val_entry.grid(row=0, column=5)

        def update_suggestions(event=None):
            typed = occ_var.get().strip().lower()
            listbox.delete(0, tk.END)

            if not typed:
                listbox.grid_remove()
                return

            # --- Word-start matching first ---
            matches = []
            for desc in occupations.keys():
                words = desc.lower().split()
                if any(word.startswith(typed) for word in words):
                    matches.append(desc)

            # --- Fuzzy matching fallback ---
            if not matches:
                lower_db_keys = [d.lower() for d in occupations.keys()]
                fuzzy_matches_lower = get_close_matches(typed, lower_db_keys, n=10, cutoff=0.7)
                matches = [desc for desc in occupations if desc.lower() in fuzzy_matches_lower]

            for m in matches[:10]:
                listbox.insert(tk.END, m)

            if matches:
                listbox.grid()
            else:
                listbox.grid_remove()

            # Auto-assign code AND normalize the occupation to DB spelling
            if typed.lower() in occupations_lower:
                db_desc = next(desc for desc in occupations if desc.lower() == typed.lower())
                occ_var.set(db_desc)         # Set text to exact DB spelling
                code_var.set(occupations[db_desc])

        def select_item(event=None):
            if not listbox.curselection():
                return

            selected = listbox.get(listbox.curselection())
            occ_var.set(selected)
            code_var.set(occupations[selected])  # exact DB code
            listbox.grid_remove()
        
        entry.bind("<KeyRelease>", update_suggestions)
        listbox.bind("<<ListboxSelect>>", select_item)

        def add_entry():
            val = value_var.get().strip()
            occ_input = occ_var.get().strip()

            if not val:
                messagebox.showerror("Error", "Volume is required")
                return

            if not val.isdigit():
                messagebox.showerror("Error", "Volume must be a number")
                return

            if not occ_input:
                messagebox.showerror("Error", "Select an occupation")
                return

            # 🔥 IMPORTANT: FORCE MATCH TO DATABASE
            matched_desc = next(
                (desc for desc in occupations if desc.lower() == occ_input.lower()),
                None
            )

            if not matched_desc:
                messagebox.showerror("Error", "Invalid occupation. Please select from suggestions.")
                return

            code = occupations[matched_desc]

            entries.append({
                "selected": False,
                "code": code,
                "occupation": matched_desc,  # always DB format
                "value": int(val)
            })

            occ_var.set("")
            code_var.set("")
            value_var.set("")
            listbox.grid_remove()

            entry.focus_set()
            refresh_tree()

        ttk.Button(input_frame, text="Add", command=add_entry).grid(row=0, column=6, padx=10)

        # ===== Treeview Table =====
        table_frame = tk.Frame(frame)
        table_frame.pack(fill="both", expand=True, padx=10, pady=10)

        tree_scroll = tk.Scrollbar(table_frame)
        tree_scroll.pack(side="right", fill="y")

        # ===== Treeview with Status Column =====
        columns = ("select", "code", "status", "occ", "volume", "edit", "delete")
        tree = ttk.Treeview(table_frame,
                            columns=columns,
                            show="headings",
                            yscrollcommand=tree_scroll.set,
                            selectmode="none")
        
        # ===== Headings =====
        tree.heading("select", text="")
        tree.heading("code", text="Code")
        tree.heading("status", text="")
        tree.heading("occ", text="Job")
        tree.heading("volume", text="Volume")
        tree.heading("edit", text="Edit")
        tree.heading("delete", text="Delete")


        # ===== Column Widths =====
        tree.column("select", width=30, anchor="center")
        tree.column("code", width=70, anchor="center")
        tree.column("status", width=30, anchor="center")
        tree.column("occ", width=400, anchor="center")
        tree.column("volume", width=100, anchor="center")
        tree.column("edit", width=50, anchor="center")
        tree.column("delete", width=50, anchor="center")
     

        tree.pack(fill="both", expand=True)
        tree_scroll.config(command=tree.yview)

        # ===== Header Style =====
        style = ttk.Style()
        style.configure("Treeview.Heading", font=("Segoe UI", 11, "bold"), relief="flat")
        style.map("Treeview.Heading", background=[("active", "#f0f4f8")], foreground=[("active", "#34495e")])
 
        # ===== Cell Editing =====
        def edit_cell(item_id):
            x, y, width, height = tree.bbox(item_id, column="volume")
            entry_edit = tk.Entry(tree, width=10)
            entry_edit.place(x=x, y=y, width=width, height=height)
            idx = tree.index(item_id)
            entry_edit.insert(0, str(entries[idx]["value"]))
            entry_edit.focus()

            def save_edit(event=None):
                try:
                    entries[idx]["value"] = int(entry_edit.get())
                    entry_edit.destroy()
                    refresh_tree()
                except:
                    messagebox.showerror("Error", "Invalid number")

            entry_edit.bind("<Return>", save_edit)
            entry_edit.bind("<FocusOut>", save_edit)

            def save_edit(event=None):
                try:
                    entries[idx]["value"] = int(entry_edit.get())
                    entry_edit.destroy()
                    refresh_tree()
                except:
                    messagebox.showerror("Error", "Invalid number")

            entry_edit.bind("<Return>", save_edit)
            entry_edit.bind("<FocusOut>", save_edit)

        def on_tree_click(event):
            row_id = tree.identify_row(event.y)
            col = tree.identify_column(event.x)

            if not row_id:
                return

            try:
                idx = tree.index(row_id)
            except:
                return
            
            if idx >= len(entries):
                return

            item = entries[idx]

            if col == "#3":  # status icon
                if item.get("invalid"):
                    popup = tk.Toplevel()
                    popup.title("Did you mean?")
                    popup.geometry("400x300")

                    tk.Label(popup, text=f"{item['occupation']} is invalid.\nType or select below:").pack(pady=5)

                    search_var = tk.StringVar(value=item["occupation"])
                    entry = tk.Entry(popup, textvariable=search_var)
                    entry.pack(fill="x", padx=10, pady=5)

                    listbox = tk.Listbox(popup)
                    listbox.pack(fill="both", expand=True, padx=10, pady=10)

                    # suggestions: either near matches or all occupations
                    suggestions = item.get("suggestion", "")
                    if suggestions:
                        suggestions = suggestions.split(", ")
                    else:
                        suggestions = list(occupations.keys())

                    # ===== FILTER FUNCTION =====
                    def update_list(event=None):
                        typed = search_var.get().lower()
                        from difflib import get_close_matches

                        # substring first
                        matches = [desc for desc in occupations if typed in desc.lower()]

                        # fuzzy fallback
                        if not matches:
                            lower_db = [d.lower() for d in occupations]
                            fuzzy = get_close_matches(typed, lower_db, n=10, cutoff=0.5)
                            matches = [desc for desc in occupations if desc.lower() in fuzzy]

                        listbox.delete(0, tk.END)
                        for m in matches[:10]:
                            listbox.insert(tk.END, m)

                    # ===== SELECT FUNCTION =====
                    def select_choice(event=None):
                        if not listbox.curselection():
                            return
                        selected = listbox.get(listbox.curselection())

                        # Find the exact DB spelling (case-insensitive)
                        matched_desc = next((desc for desc in occupations if desc.lower() == selected.lower()), None)

                        if matched_desc:
                            item["occupation"] = matched_desc  # DB spelling
                            item["code"] = occupations[matched_desc]
                            item["invalid"] = False
                            item["suggestion"] = ""
                        else:
                            # fallback: keep what user typed
                            item["occupation"] = selected
                            item["code"] = ""
                            item["invalid"] = True
                            item["suggestion"] = ""

                        popup.destroy()
                        refresh_tree()

                    for s in suggestions[:10]:
                        listbox.insert(tk.END, s)

                    entry.bind("<KeyRelease>", update_list)
                    listbox.bind("<<ListboxSelect>>", select_choice)
                    tk.Button(popup, text="Confirm", command=select_choice).pack(pady=5)

                    entry.focus_set()

            elif col == "#1":  # checkbox
                item["selected"] = not item.get("selected", False)
                refresh_tree()

            elif col == "#6":  # Edit
                confirm = messagebox.askyesno("Edit Row", f"Edit Volume for {item['occupation']}?")
                if confirm:
                    row_id = tree.identify_row(event.y)
                    edit_cell(row_id)

            elif col == "#7":  # Delete
                confirm = messagebox.askyesno("Delete Row", f"Delete {item['occupation']}?")
                if confirm:
                    entries.pop(idx)
                    refresh_tree()

        tree.bind("<Button-1>", on_tree_click)

        # ===== Multi-Select Delete Button =====
        def delete_selected():
            selected_rows = [i for i, item in enumerate(entries) if item.get("selected", False)]
            if not selected_rows:
                return
            confirm = messagebox.askyesno("Delete Selected", f"Delete {len(selected_rows)} selected row(s)?")
            if confirm:
                for i in reversed(selected_rows):
                    entries.pop(i)
                refresh_tree()


        paste_frame = tk.Frame(frame, bg="#f4f6f9")
        paste_frame.pack(fill="x", pady=5)

        # ===== Paste Section =====
        def open_paste_window():
            paste_win = tk.Toplevel()
            paste_win.title("Paste Data")
            paste_win.geometry("600x400")
            tk.Label(paste_win, text="Paste (Job Description Value)").pack(pady=10)
            text_widget = tk.Text(paste_win, height=15)
            text_widget.pack(fill="both", expand=True, padx=10)
            text_widget.focus_set()

            def ok_action():
                lines = text_widget.get("1.0", "end").strip().split("\n")
                for line in lines:
                    line_clean = " ".join(line.replace(",", " ").split())
                    if not line_clean:
                        continue

                    parts = line_clean.rsplit(" ", 1)
                    if len(parts) != 2:
                        continue

                    desc_input, val = parts
                    try:
                        val = int(val)
                    except:
                        val = 0

                    desc_lower = desc_input.strip().lower()

                    if desc_lower in [d.lower() for d in occupations.keys()]:
                        matched_desc = next(d for d in occupations.keys() if d.lower() == desc_lower)
                        code = occupations[matched_desc]
                        invalid, suggestion = False, ""
                    else:
                        from difflib import get_close_matches
                        lower_db_keys = [d.lower() for d in occupations.keys()]
                        close = get_close_matches(desc_lower, lower_db_keys, n=1, cutoff=0.8)
                        if close:
                            matched_desc = next(d for d in occupations if d.lower() == close[0])
                            code = occupations[matched_desc]
                            invalid, suggestion = False, matched_desc
                        else:
                            matched_desc = desc_input  # keep user input
                            code = ""
                            invalid = True
                            suggestion = ", ".join(get_close_matches(desc_lower, lower_db_keys, n=5, cutoff=0.6))

                    entries.append({
                        "selected": False,
                        "code": code,
                        "occupation": matched_desc,
                        "value": val,
                        "invalid": invalid,
                        "suggestion": suggestion
                    })

                refresh_tree()
                paste_win.destroy()

            tk.Button(paste_win, text="OK", width=20, command=ok_action).pack(pady=10)

        ttk.Button(paste_frame, text="Paste Data", command=open_paste_window).pack(side="left", padx=10)

        # ===== Review & Submit =====

        def combine_entries(entries_list):
            combined = defaultdict(int)
            for item in entries_list:
                key = (item["code"], item["occupation"])
                combined[key] += item["value"]
            return [{"code": k[0], "occupation": k[1], "value": v}
                    for k, v in combined.items()]

        def review_entries(name = name):
            if not month_var.get() or not year_var.get():
                messagebox.showerror("Error", "Select Month & Year")
                return

            month_num = int(month_var.get())
            month_name = ["January", "February", "March", "April", "May", "June",
                        "July", "August", "September", "October", "November", "December"][month_num - 1]

            combined = combine_entries(entries)
            total = sum(i["value"] for i in combined)

            review_win = tk.Toplevel(entry_window)
            review_win.title(f"{name} Review")
            review_win.geometry("700x600")
            review_win.configure(bg="#e9eef3")

            paper = tk.Frame(review_win, bg="white", bd=1, relief="solid")
            paper.pack(fill="both", expand=True, padx=20, pady=20)

            # ===== Header Labels =====
            tk.Label(paper, text="DATA SUMMARY REPORT", font=("Segoe UI", 16, "bold"),
                    bg="white", fg="#2c3e50").pack(pady=(10, 5))
            tk.Label(paper, text=f"{name}\nMonth: {month_name}   Year: {year_var.get()}",
                    font=("Segoe UI", 10), bg="white", fg="#555").pack(pady=(0, 10))

            # ===== Treeview Table =====
            tree_frame = tk.Frame(paper, bg="white")
            tree_frame.pack(fill="both", expand=True, padx=10, pady=10)

            tree_scroll = tk.Scrollbar(tree_frame)
            tree_scroll.pack(side="right", fill="y")

            columns = ("code", "occupation", "value")
            tree = ttk.Treeview(tree_frame, columns=columns, show="headings",
                                yscrollcommand=tree_scroll.set)
            tree.pack(fill="both", expand=True)
            tree_scroll.config(command=tree.yview)

            for col, heading in zip(columns, ["Code", "Occupation", "Total"]):
                tree.heading(col, text=heading)
                tree.column(col, anchor="center", width=200)

            for item in combined:
                tree.insert("", "end", values=(item["code"], item["occupation"], item["value"]))

            # ===== Total Label =====
            tk.Label(paper, text=f"TOTAL: {total}", font=("Segoe UI", 12, "bold"),
                    bg="white", fg="#27ae60").pack(pady=10)

            # ===== Bottom Buttons =====
            btn_frame = tk.Frame(paper, bg="white")
            btn_frame.pack(fill="x", pady=10, side="bottom")

            def final_submit(name=name):
                conn = None
                try:
                    # Validate inputs
                    if not month_var.get() or not year_var.get():
                        messagebox.showerror("Error", "Select Month & Year")
                        return

                    combined = combine_entries(entries)

                    if not combined or all(item["value"] == 0 for item in combined):
                        messagebox.showerror("Error", "Cannot submit blank or zero values!")
                        return

                    # Connect to database
                    conn = mysql.connector.connect(
                        host="localhost",
                        user="root",
                        password="",
                        database="indicators"
                    )
                    cursor = conn.cursor()
                    cursor.execute("SELECT psoc_code, job_title FROM psoc_reference")
                    psoc_rows = cursor.fetchall()

                    # Map occupation title to psoc_code
                    job_map = {desc.strip().lower(): psoc for psoc, desc in psoc_rows}

                    month = int(month_var.get())
                    year = int(year_var.get())

                    for item in combined:
                        desc_clean = item["occupation"].strip().lower()
                        psoc_code = job_map.get(desc_clean)

                        if not psoc_code:
                            messagebox.showerror(
                                "Error",
                                f"Occupation not found in database:\n{item['occupation']}"
                            )
                            return

                        value = item["value"]

                        demand_job = value if name == "Job Vacancies" else 0
                        supply_job = value if name == "Registered Applicants" else 0
                        referred_applicants = value if name == "Referred Applicants" else 0
                        placed_applicants = value if name == "Hired Applicants" else 0

                        cursor.execute("""
                            UPDATE occupational_indicators
                            SET 
                                job_vacancies = IFNULL(job_vacancies, 0) + %s,
                                registered_applicants = IFNULL(registered_applicants, 0) + %s,
                                referred_applicants = IFNULL(referred_applicants, 0) + %s,
                                placed_applicants = IFNULL(placed_applicants, 0) + %s
                            WHERE psoc_code = %s AND month = %s AND year = %s
                        """, (demand_job, supply_job, referred_applicants, placed_applicants,
                            psoc_code, month, year))

                        if cursor.rowcount == 0:
                            cursor.execute("""
                                INSERT INTO occupational_indicators
                                (psoc_code, job_title, job_vacancies, registered_applicants, referred_applicants, placed_applicants, month, year)
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                            """, (psoc_code, item["occupation"], demand_job, supply_job,
                                referred_applicants, placed_applicants, month, year))

                    conn.commit()
                    messagebox.showinfo("Success", f"{name} saved/updated successfully!")
                    review_win.destroy()

                except mysql.connector.Error as e:
                    messagebox.showerror("DB Error", f"Failed to save:\n{e}")
                    if conn:
                        conn.rollback()  # Rollback on error
                finally:
                    if conn:
                        conn.close()


            tk.Button(btn_frame, text="Confirm & Submit", bg="#27ae60", fg="white",
                    width=18, command=final_submit).pack(pady=10)

        # ===== Bottom Buttons =====
        btn_frame = tk.Frame(frame, bg="#ffffff")
        btn_frame.pack(fill="x", pady=10)
        delete_selected_btn = tk.Button(btn_frame, text="Delete Selected", bg="#e74c3c", fg="white",
                                        command=delete_selected, width=15)

        tk.Button(btn_frame, text="Submit", bg="#2ecc71", fg="white",
                  command=review_entries, width=12).pack(side="right", padx=5)
                  

        # initially hidden
        delete_selected_btn.pack_forget()

        tab_data[name] = entries

        def refresh_tree():
            tree.delete(*tree.get_children())
            any_checked = False

            for i, item in enumerate(entries):
                check = "☑" if item.get("selected", False) else "☐"

                if item.get("invalid"):
                    if item.get("suggestion"):
                        icon = "⚠️"
                        bg_color = "#fff7b3"
                    else:
                        icon = "❌"
                        bg_color = "#f9c6c6"
                else:
                    icon = ""
                    bg_color = ""

                row_id = tree.insert(
                    "",
                    "end",
                    values=(
                        check,
                        item.get("code", ""),
                        icon,
                        item.get("occupation", ""),
                        item.get("value", ""),
                        "Edit",
                        "X"
                    )
                )

                tree.item(row_id, tags=(f"row{i}",))
                tree.tag_configure(f"row{i}", background=bg_color)

                if item.get("selected"):
                    any_checked = True

            if any_checked:
                delete_selected_btn.pack(side="left", padx=5)
            else:
                delete_selected_btn.pack_forget()

        refresh_tree()

        def toggle_select_all():
            all_selected = all(item.get("selected", False) for item in entries)

            for item in entries:
                item["selected"] = not all_selected

            refresh_tree()
    
    notebook = ttk.Notebook(main_frame)
    notebook.pack(fill="both", expand=True)

    # Create tabs
    create_tab("Job Vacancies")
    create_tab("Registered Applicants")
    create_tab("Referred Applicants")
    create_tab("Hired Applicants")
 

class SearchableCombobox(ttk.Combobox):
    """
    A custom Tkinter Combobox that filters its dropdown list based on user input.
    Perfect for searching through long PSOC/PSIC lists.
    """
    def __init__(self, master=None, completevalues=None, **kwargs):
        super().__init__(master, **kwargs)
        # Store the original, full list of items
        self.completevalues = completevalues or []
        self['values'] = self.completevalues
        
        # Bind the key release event to our filtering function
        self.bind('<KeyRelease>', self._filter_values)
        # Bind focus in to ensure the full list is available if they clear the box
        self.bind('<FocusIn>', self._on_focus)

    def set_completion_list(self, values):
        """Updates the master list of values to search through."""
        self.completevalues = values
        self['values'] = values

    def _on_focus(self, event):
        """When the user clicks the box, if it's empty, show everything."""
        if not self.get():
            self['values'] = self.completevalues

    def _filter_values(self, event):
        """Filters the dropdown list as the user types and maintains focus."""
        # Ignore navigation keys so the user can still use arrow keys to select items
        if event.keysym in ('Up', 'Down', 'Left', 'Right', 'Return', 'Escape', 'Tab'):
            return

        typed_text = self.get().lower()
        
        if typed_text == '':
            # If they delete their search, restore the full list
            self['values'] = self.completevalues
        else:
            # Clean Code: List comprehension for fast, case-insensitive filtering
            filtered = [item for item in self.completevalues if typed_text in item.lower()]
            self['values'] = filtered
            
        # Programmatically open the dropdown list to show the filtered results
        try:
            self.event_generate('<Down>')
            
            # --- THE BUG FIX ---
            # 1. Yank focus back to the Combobox text field
            self.focus_set()
            # 2. Move the typing cursor back to the end of the text they just typed
            self.icursor(tk.END)
            # 3. Clear any automatic text highlighting Tkinter tries to apply
            self.selection_clear()
            
        except tk.TclError:
            pass

# ---------------------------
# Professional GUI Setup
# ---------------------------
def setup_styles():
    """Configure modern ttk styles"""
    style = ttk.Style()
    
    # Configure theme
    style.theme_use('clam')
    
    # Configure colors for the entire application
    style.configure('.', 
                   background=ProfessionalTheme.COLORS['background'],
                   foreground=ProfessionalTheme.COLORS['text_dark'],
                   font=ProfessionalTheme.FONTS['body'])
    
    # Card style
    style.configure("Card.TFrame", 
                   background=ProfessionalTheme.COLORS['card_bg'],
                   relief="raised",
                   borderwidth=1)
    
    # Button styles - FIXED implementation
    style.configure("Primary.TButton",
                   background=ProfessionalTheme.COLORS['primary'],
                   foreground=ProfessionalTheme.COLORS['text_light'],
                   borderwidth=1,
                   focuscolor=ProfessionalTheme.COLORS['accent'])
    
    style.map("Primary.TButton",
             background=[('active', ProfessionalTheme.COLORS['accent']),
                        ('pressed', ProfessionalTheme.COLORS['secondary'])])
    
    style.configure("Accent.TButton",
                   background=ProfessionalTheme.COLORS['accent'],
                   foreground=ProfessionalTheme.COLORS['text_light'],
                   borderwidth=1)
    
    style.map("Accent.TButton",
             background=[('active', ProfessionalTheme.COLORS['primary']),
                        ('pressed', ProfessionalTheme.COLORS['secondary'])])
    
    # LabelFrame styles
    style.configure("TLabelframe",
                   background=ProfessionalTheme.COLORS['background'],
                   bordercolor=ProfessionalTheme.COLORS['light'])
    
    style.configure("TLabelframe.Label",
                   background=ProfessionalTheme.COLORS['card_bg'],
                   foreground=ProfessionalTheme.COLORS['primary'],
                   font=ProfessionalTheme.FONTS['subheading'])
    
    # Combobox style
    style.configure("TCombobox",
                   background=ProfessionalTheme.COLORS['card_bg'],
                   fieldbackground=ProfessionalTheme.COLORS['card_bg'])
    
    # Label styles
    style.configure("Title.TLabel",
                   font=ProfessionalTheme.FONTS['title'],
                   foreground=ProfessionalTheme.COLORS['primary'],
                   background=ProfessionalTheme.COLORS['background'])
    
    style.configure("Heading.TLabel",
                   font=ProfessionalTheme.FONTS['heading'],
                   foreground=ProfessionalTheme.COLORS['secondary'],
                   background=ProfessionalTheme.COLORS['background'])

def open_top_industries_chart():
    root = tk.Toplevel()
    root.title("Top Hiring Industries")
    root.geometry("900x600")

    # Control frame
    control_frame = ttk.Frame(root)
    control_frame.pack(fill="x", pady=10)

    month_var = tk.StringVar(value="1")
    year_var = tk.StringVar(value="2026")

    ttk.Label(control_frame, text="Month:").pack(side="left", padx=5)
    ttk.Combobox(control_frame, textvariable=month_var, values=[str(i) for i in range(1,13)], width=5).pack(side="left")
    ttk.Label(control_frame, text="Year:").pack(side="left", padx=5)
    ttk.Combobox(control_frame, textvariable=year_var, values=[str(y) for y in range(2023, 2027)], width=5).pack(side="left")

    chart_frame = ttk.Frame(root)
    chart_frame.pack(fill="both", expand=True, padx=10, pady=10)
    canvas_widget = [None, None]

    def draw_chart():
        if canvas_widget[0]:
            canvas_widget[0].get_tk_widget().destroy()
            canvas_widget[1].destroy()
        
        month = int(month_var.get())
        year = int(year_var.get())
        
        try:
            conn = mysql.connector.connect(host="localhost", user="root", password="", database="indicators")
            query = """
            SELECT industry, SUM(job_vacancies) AS total_vacancies
            FROM dummy_industries
            WHERE month=%s AND year=%s
            GROUP BY industry
            ORDER BY total_vacancies DESC
            LIMIT 5
            """
            df = pd.read_sql(query, conn, params=(month, year))
            conn.close()
            
            if df.empty:
                messagebox.showinfo("No Data", "No vacancies found for this month/year")
                return
        except Exception as e:
            messagebox.showerror("DB Error", str(e))
            return
        
        df_sorted = df.sort_values(by='total_vacancies', ascending=True)

        fig, ax = plt.subplots(figsize=(8,5))
        ax.barh(df_sorted['industry'], df_sorted['total_vacancies'], color="#D70C97")
        ax.set_xlabel("Total Job Vacancies")
        ax.set_title(f"Top Hiring Industries ({month:02d}-{year})")
        ax.grid(axis='x', alpha=0.3)

        canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        
        toolbar = NavigationToolbar2Tk(canvas, chart_frame)
        toolbar.update()
        canvas.get_tk_widget().pack()
        
        canvas_widget[0] = canvas
        canvas_widget[1] = toolbar

    ttk.Button(control_frame, text="Filter", command=draw_chart).pack(side="left", padx=10)

    draw_chart()


# Create main application window
root = tk.Tk()
root.title("Rawr")
root.state("zoomed")

# SCROLLBAR SETUP for small screens
wrapper_frame = tk.Frame(root)
wrapper_frame.pack(fill=tk.BOTH, expand=1)

main_scroll_canvas = tk.Canvas(wrapper_frame, highlightthickness=0)
main_scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=1)

scrollbar = ttk.Scrollbar(wrapper_frame, orient=tk.VERTICAL, command=main_scroll_canvas.yview)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

main_scroll_canvas.configure(yscrollcommand=scrollbar.set)

scrollable_frame = ttk.Frame(main_scroll_canvas)
canvas_window = main_scroll_canvas.create_window((0,0), window=scrollable_frame, anchor="nw")

main_scroll_canvas.bind('<Configure>', lambda e: main_scroll_canvas.itemconfig(canvas_window, width=e.width))

# This line safely enables your Mac's trackpad/mouse wheel 
main_scroll_canvas.bind_all("<MouseWheel>", lambda e: main_scroll_canvas.yview_scroll(int(-1*(e.delta)), "units")) 

scrollable_frame.bind('<Configure>', lambda e: main_scroll_canvas.configure(scrollregion=main_scroll_canvas.bbox("all")))
# --------------------------------------------------

# Apply styles
setup_styles()

# Configure root background
root.configure(bg=ProfessionalTheme.COLORS['background'])

# Create main container with modern layout
# made into scrollable_frame to allow for smaller screens
main_container = ttk.Frame(scrollable_frame, padding="0")
main_container.pack(fill="both", expand=True)

# Header section
header_frame = ttk.Frame(main_container, style="Card.TFrame")
header_frame.pack(fill="x", padx=20, pady=10)

title_label = ttk.Label(header_frame, 
                       text="📊 Employment Indicators Forecast Analyzer", 
                       style="Title.TLabel")
title_label.pack(pady=15)


# Main content area
content_frame = ttk.Frame(main_container)
content_frame.pack(fill="both", expand=True, padx=20, pady=10)

# Left sidebar for controls
sidebar = CardFrame(content_frame, title="Analysis Controls", width=300)
sidebar.pack(side="left", fill="y", padx=(0, 10))

# Main chart area
chart_area = CardFrame(content_frame, title="Forecast Visualization")
chart_area.pack(side="right", fill="both", expand=True)


# Data Selection Section
data_section = ttk.LabelFrame(sidebar.content_frame, text="Data Selection", 
                             padding=10)
data_section.pack(fill="x", padx=10, pady=5)

# Indicator selector
ttk.Label(data_section, text="Indicator:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=2)
indicator_var = tk.StringVar(value="All")
indicator_dropdown = ttk.Combobox(data_section, textvariable=indicator_var,
                                 values=["total_job_vacancies", "total_registered_applicants", 
                                        "total_referred_applicants", "total_placed_applicants", "All"],
                                 state="readonly", width=20)
indicator_dropdown.pack(fill="x", pady=(2, 10))

# View selector
ttk.Label(data_section, text="View Mode:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=2)
view_var = tk.StringVar(value="Monthly")
view_dropdown = ttk.Combobox(data_section, textvariable=view_var, 
                            values=["Monthly", "Quarterly", "Yearly"], 
                            state="readonly", width=20)
view_dropdown.pack(fill="x", pady=(2, 10))

# Date Range Section
date_section = ttk.LabelFrame(sidebar.content_frame, text="Date Range", 
                             padding=10)
date_section.pack(fill="x", padx=10, pady=5)

# Get available data for date ranges - FIXED: Get actual data range
_df = get_data()
if not _df.empty:
    # Get the actual years and months that have data
    available_years = sorted(_df.index.year.unique())
    available_months = sorted(_df.index.month.unique())
    
    # Set default range to show all available data
    default_start_year = available_years[0]
    default_end_year = available_years[-1]
    default_start_month = available_months[0]
    default_end_month = available_months[-1]
else:
    # Fallback if no data
    current_year = pd.Timestamp.now().year
    available_years = [current_year - 1, current_year, current_year + 1]
    default_start_year = current_year - 1
    default_end_year = current_year
    default_start_month = 1
    default_end_month = 12

# Create year options based on available data + future years for forecasting
min_year = min(available_years) if available_years else (pd.Timestamp.now().year - 5)
max_year = max(available_years) + 3 if available_years else (pd.Timestamp.now().year + 3)
year_options = [str(y) for y in range(min_year, max_year + 1)]

month_names = ["January", "February", "March", "April", "May", "June", 
               "July", "August", "September", "October", "November", "December"]

# Start date - FIXED: Set defaults to actual data range
ttk.Label(date_section, text="From:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=2)
start_frame = ttk.Frame(date_section)
start_frame.pack(fill="x", pady=2)

start_year_var = tk.StringVar(value=str(default_start_year))
start_year_dd = ttk.Combobox(start_frame, textvariable=start_year_var, 
                            values=year_options, state="readonly", width=8)
start_year_dd.pack(side="left", padx=(0, 5))

start_month_var = tk.StringVar(value=f"{default_start_month:02d}")
start_month_dd = ttk.Combobox(start_frame, textvariable=start_month_var, 
                             values=[f"{m:02d} - {month_names[i]}" for i, m in enumerate(range(1, 13))], 
                             state="readonly", width=12)
start_month_dd.set(f"{default_start_month:02d} - {month_names[default_start_month-1]}")
start_month_dd.pack(side="left")

# End date - FIXED: Set defaults to actual data range
ttk.Label(date_section, text="To:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=(10, 2))
end_frame = ttk.Frame(date_section)
end_frame.pack(fill="x", pady=2)

end_year_var = tk.StringVar(value=str(default_end_year))
end_year_dd = ttk.Combobox(end_frame, textvariable=end_year_var, 
                          values=year_options, state="readonly", width=8)
end_year_dd.pack(side="left", padx=(0, 5))

end_month_var = tk.StringVar(value=f"{default_end_month:02d}")
end_month_dd = ttk.Combobox(end_frame, textvariable=end_month_var, 
                           values=[f"{m:02d} - {month_names[i]}" for i, m in enumerate(range(1, 13))], 
                           state="readonly", width=12)
end_month_dd.set(f"{default_end_month:02d} - {month_names[default_end_month-1]}")
end_month_dd.pack(side="left")

# Model Configuration Section
model_section = ttk.LabelFrame(sidebar.content_frame, text="Model Configuration", 
                              padding=10)
model_section.pack(fill="x", padx=10, pady=5)

# Forecast model
use_linear_regression_var = tk.BooleanVar(value=False)
model_check = ttk.Checkbutton(model_section, text="Use Linear Regression Model", 
                             variable=use_linear_regression_var)
model_check.pack(anchor="w", pady=2)

# Smoothed values
show_smoothed_var = tk.BooleanVar(value=True)
smoothed_check = ttk.Checkbutton(model_section, text="Show Smoothed Values", 
                                variable=show_smoothed_var)
smoothed_check.pack(anchor="w", pady=2)

# Advanced Features Section
advanced_section = ttk.LabelFrame(sidebar.content_frame, text="Advanced Features", 
                                 padding=10)
advanced_section.pack(fill="x", padx=10, pady=5)

# Backtesting
show_backtest_var = tk.BooleanVar(value=False)
backtest_check = ttk.Checkbutton(advanced_section, text="Enable Backtesting", 
                                variable=show_backtest_var)
backtest_check.pack(anchor="w", pady=2)

# Backtest date
backtest_frame = ttk.Frame(advanced_section)
backtest_frame.pack(fill="x", pady=2)

ttk.Label(backtest_frame, text="Test Date:", font=ProfessionalTheme.FONTS['small']).pack(side="left")
available_dates = sorted(_df.index) if not _df.empty else []
backtest_date_options = [d.strftime('%Y-%m') for d in available_dates[-24:-1]]

backtest_date_var = tk.StringVar(value=backtest_date_options[-1] if backtest_date_options else "")
backtest_date_dd = ttk.Combobox(backtest_frame, textvariable=backtest_date_var, 
                               values=backtest_date_options, state="readonly", width=10)
backtest_date_dd.pack(side="left", padx=5)

# Year Comparison
compare_frame = ttk.Frame(advanced_section)
compare_frame.pack(fill="x", pady=10)

ttk.Label(compare_frame, text="Compare Years:", font=ProfessionalTheme.FONTS['small']).pack(anchor="w")

compare_years_frame = ttk.Frame(compare_frame)
compare_years_frame.pack(fill="x", pady=2)

compare_year1_var = tk.StringVar(value="")
compare_year1_dd = ttk.Combobox(compare_years_frame, textvariable=compare_year1_var, 
                               values=year_options, state="readonly", width=6)
compare_year1_dd.pack(side="left", padx=(0, 5))

ttk.Label(compare_years_frame, text="vs", font=ProfessionalTheme.FONTS['small']).pack(side="left", padx=5)

compare_year2_var = tk.StringVar(value="")
compare_year2_dd = ttk.Combobox(compare_years_frame, textvariable=compare_year2_var, 
                               values=year_options, state="readonly", width=6)
compare_year2_dd.pack(side="left", padx=(5, 0))

def clear_comparison():
    compare_year1_var.set("")
    compare_year2_var.set("")
    update_chart()

ttk.Button(compare_years_frame, text="Clear", command=clear_comparison, width=6).pack(side="left", padx=10)

# Action Buttons Section
action_section = ttk.Frame(sidebar.content_frame)
action_section.pack(fill="x", padx=10, pady=20)

# Data entry button
data_btn = ttk.Button(action_section, text="➕ Add Data", 
                     style="Primary.TButton", command=open_data_entry_window, width=20)
data_btn.pack(pady=5)

# Refresh button
refresh_btn = ttk.Button(action_section, text="🔄 Refresh Chart", 
                        style="Accent.TButton", command=lambda: update_chart(), width=20)
refresh_btn.pack(pady=5)

# --- ADD THIS NEW BUTTON FOR THE MISMATCH ANALYZER ---
mismatch_btn = ttk.Button(advanced_section, text="⚖️ Supply-Demand Analyzer", 
                         style="Accent.TButton", command=open_mismatch_analyzer)
mismatch_btn.pack(fill="x", pady=(15, 5))

mismatch_btn = ttk.Button(advanced_section, text="Top Industries", 
                         style="Accent.TButton", command=open_top_industries_chart)
mismatch_btn.pack(fill="x", pady=(15, 5))
# -----------------------------------------------------

# ---------------------------
# Chart Area
# ---------------------------
chart_frame = ttk.Frame(chart_area.content_frame)
chart_frame.pack(fill="both", expand=True, padx=10, pady=10)
canvas = None
toolbar = None

def update_chart(*args):
    global canvas, toolbar, _df  # Added _df here
    _df = get_data()             # This forces a fresh MySQL download!
    try:
        s_year = int(start_year_var.get())
        e_year = int(end_year_var.get())
        # Extract month number from the combobox value (first 2 characters)
        s_month = int(start_month_var.get()[:2])
        e_month = int(end_month_var.get()[:2])
    except Exception:
        # Use defaults if parsing fails
        s_year = default_start_year
        e_year = default_end_year
        s_month = default_start_month
        e_month = default_end_month
    
    # Validate date range
    start_date = pd.Timestamp(s_year, s_month, 1)
    end_date = pd.Timestamp(e_year, e_month, 1)
    
    if start_date > end_date:
        # Swap if start is after end
        start_year_var.set(str(e_year))
        end_year_var.set(str(s_year))
        start_month_var.set(end_month_var.get())
        end_month_var.set(start_month_var.get())
        return

    # Get comparison years if both are selected
    compare_years = None
    if compare_year1_var.get() and compare_year2_var.get():
        try:
            compare_years = [int(compare_year1_var.get()), int(compare_year2_var.get())]
        except ValueError:
            compare_years = None

    # Get backtest date if enabled
    backtest_date = None
    if show_backtest_var.get() and backtest_date_var.get():
        try:
            backtest_date = pd.to_datetime(backtest_date_var.get() + '-01')
        except:
            backtest_date = None

    fig, forecasts = forecast_plot(indicator_var.get(), view_var.get(), 
                                  s_year, s_month, e_year, e_month, compare_years,
                                  show_smoothed=show_smoothed_var.get(),
                                  show_backtest=show_backtest_var.get(),
                                  backtest_date=backtest_date,
                                  use_linear_regression=use_linear_regression_var.get())

    if canvas:
        canvas.get_tk_widget().destroy()
        toolbar.destroy()

    canvas = FigureCanvasTkAgg(fig, master=chart_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    toolbar = NavigationToolbar2Tk(canvas, chart_frame)
    toolbar.update()
    canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

# Trace changes for all control variables
indicator_var.trace_add("write", update_chart)
view_var.trace_add("write", update_chart)
start_year_var.trace_add("write", update_chart)
start_month_var.trace_add("write", update_chart)
end_year_var.trace_add("write", update_chart)
end_month_var.trace_add("write", update_chart)
compare_year1_var.trace_add("write", update_chart)
compare_year2_var.trace_add("write", update_chart)
show_smoothed_var.trace_add("write", update_chart)
show_backtest_var.trace_add("write", update_chart)
backtest_date_var.trace_add("write", update_chart)
use_linear_regression_var.trace_add("write", update_chart)

# Initial chart update
update_chart()
root.mainloop()