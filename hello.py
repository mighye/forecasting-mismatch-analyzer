import tkinter as tk
from tkinter import ttk, messagebox, filedialog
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
from datetime import datetime
import openpyxl 
from reportlab.lib.pagesizes import letter
import mplcursors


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
        'card_bg': '#FFFFFF',
        'chart_blue': '#3498DB',  
        'chart_orange': '#F39C12',  
        'chart_green': '#27AE60',   
        'chart_red': '#E74C3C'       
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
        if data_length >= seasonal_periods * 2:
            try:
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
            try:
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
                if len(series) >= 3:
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
                    last_value = series.iloc[-1]
                    last_date = series.index[-1]
                    forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                                 periods=periods, freq='MS')
                    best_forecast = pd.Series([last_value] * periods, index=forecast_index)
                    metrics['model_type'] = 'Last Value'
            
    except Exception as e:
        print(f"All forecasting methods failed: {e}")
        last_value = series.iloc[-1] if len(series) > 0 else 0
        last_date = series.index[-1]
        forecast_index = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                     periods=periods, freq='MS')
        best_forecast = pd.Series([last_value] * periods, index=forecast_index)
        metrics['model_type'] = 'Fallback (Last Value)'
    
    if include_smoothed and best_model is not None and hasattr(best_model, 'fittedvalues'):
        try:
            best_smoothed = pd.Series(best_model.fittedvalues, index=series.index)
        except:
            best_smoothed = pd.Series(dtype=float)
    
    return best_forecast, best_smoothed, metrics, best_model

def backtest_forecast(series, forecast_date, periods=12, seasonal_periods=12, use_linear_regression=False):
    train_data = series[series.index <= forecast_date]
    
    if len(train_data) < 2:
        return None, None, {}
    
    if use_linear_regression:
        forecast, _, metrics, _ = linear_regression_forecast(train_data, periods=periods)
    else:
        forecast, _, metrics, _ = enhanced_holt_winters_forecast(
            train_data, periods=periods, seasonal_periods=seasonal_periods
        )

    actual_start = forecast_date + pd.DateOffset(months=1)
    actual_end = forecast_date + pd.DateOffset(months=periods)
    actual_data = series[(series.index >= actual_start) & (series.index <= actual_end)]
    
    if len(actual_data) == 0 or len(forecast) == 0:
        return None, None, {}
    
    common_dates = forecast.index.intersection(actual_data.index)
    if len(common_dates) == 0:
        return None, None, {}
    
    forecast_aligned = forecast[common_dates]
    actual_aligned = actual_data[common_dates]
    
    accuracy_metrics = {}
    if len(forecast_aligned) > 0:
        accuracy_metrics['mse'] = mean_squared_error(actual_aligned, forecast_aligned)
        accuracy_metrics['mae'] = mean_absolute_error(actual_aligned, forecast_aligned)
        accuracy_metrics['rmse'] = np.sqrt(accuracy_metrics['mse'])
        
        try:
            accuracy_metrics['mape'] = mean_absolute_percentage_error(actual_aligned, forecast_aligned) * 100
        except:
            accuracy_metrics['mape'] = float('inf')
        
        accuracy_metrics['bias'] = (forecast_aligned - actual_aligned).mean()
        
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
        fig, ax1 = plt.subplots(1, 1, figsize=(12, 6))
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
    all_scatter_plots = []

    for ind in chosen:
        color = colors.get(ind, "black")
        series_full = df_full[ind].sort_index().dropna()
        if series_full.empty:
            ax1.text(0.5, 0.5, f"No data for {ind}", transform=ax1.transAxes, ha="center")
            continue
       
        forecast_horizon = 12 

        if freq != "MS":
            hist_plot = series_full.resample(freq).sum()
        else:
            hist_plot = series_full.copy()

        if hist_plot.empty:
            continue

        last_obs = series_full.index.max() 
        last_val = series_full.iloc[-1] if not series_full.empty else 0
        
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

            last_hist_series = pd.Series([last_val], index=[last_obs])
            
            forecast_with_connection = pd.concat([last_hist_series, forecast_series]).sort_index()

            if freq in ["QS", "YS"]:
                forecast_with_connection = forecast_with_connection.asfreq('D') 
        else:

            forecast_with_connection = pd.Series([last_val], index=[last_obs])

        forecast_with_connection = forecast_with_connection.dropna().sort_index()

        if show_smoothed and not smoothed_series.empty:
            smoothed_series.index = pd.to_datetime(smoothed_series.index, errors='coerce')
            smoothed_series = smoothed_series.dropna().sort_index()

        forecasts_out[ind] = {
            'forecast': forecast_with_connection,
            'smoothed': smoothed_series,
            'metrics': metrics,
            'model': best_model
        }

        if metrics.get('model_type'):
            if use_linear_regression and 'r_squared' in metrics:
                model_info_text += f"{ind}: {metrics['model_type']} (R²: {metrics['r_squared']:.3f})\n"
            else:
                model_info_text += f"{ind}: {metrics['model_type']}\n"

        if use_linear_regression and 'complete_trend' in metrics:
            complete_trend = metrics['complete_trend'] 

            complete_trend.index = pd.to_datetime(complete_trend.index, errors='coerce')
            complete_trend = complete_trend.sort_index()

            if freq != "MS":
                complete_trend = complete_trend.resample(freq).sum()
            
            complete_trend_display = complete_trend[
                (complete_trend.index >= display_start) & 
                (complete_trend.index <= display_end)
            ]
            
            if not complete_trend_display.empty:
                ax1.plot(complete_trend_display.index, complete_trend_display.values,
                    linewidth=3, color=color, linestyle="-", alpha=0.9, label=f"{ind} - Trend")
                
                hist_display = hist_plot[
                    (hist_plot.index >= display_start) & 
                    (hist_plot.index <= display_end)
                ]
                if not hist_display.empty:
                    ax1.plot(hist_display.index, hist_display.values, 
                            linewidth=2, color=color, linestyle="-", alpha=0.7, label=None)
                    
                    scatter = ax1.scatter(hist_display.index, hist_display.values, 
                                        s=40, color=color, zorder=5, picker=True, alpha=0.7)
                    all_scatter_plots.append(scatter)
        
        else:
            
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

            if not forecast_series.empty:
                connection_point = forecast_series.iloc[0]
                connection_index = forecast_series.index[0]

                forecast_with_connection = pd.concat([
                    pd.Series([last_val], index=[last_obs]),
                    forecast_series
                ])
                forecast_with_connection = forecast_with_connection.sort_index()

                forecast_with_connection.index = pd.to_datetime(forecast_with_connection.index, errors='coerce')

                forecast_with_connection = forecast_with_connection.sort_index()

                forecast_display = forecast_series[
                    (forecast_series.index >= display_start) &
                    (forecast_series.index <= display_end)
                ]

                if not forecast_display.empty:
                    forecast_to_plot = pd.concat([pd.Series([last_val], index=[last_obs]), forecast_display])
                    ax1.plot(forecast_to_plot.index, forecast_to_plot.values,
                            linewidth=3, color=color, linestyle="--", alpha=0.9, label=f"{ind} - Fcst")

                    if len(forecast_series) > 0:
                        try:
                            if best_model is not None and hasattr(best_model, 'fittedvalues'):
                                residuals = series_full - best_model.fittedvalues
                                std_error = residuals.std()
                            else:
                                std_error = series_full.std()
                                if pd.isna(std_error) or std_error == 0:
                                    std_error = 1
                            
                            confidence_upper = forecast_series + (1.96 * std_error)
                            confidence_lower = forecast_series - (1.96 * std_error)
                            confidence_lower = confidence_lower.clip(lower=0)
                            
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
    start_month_name = pd.to_datetime(f"{start_year}-{start_month}-01").strftime("%B")
    end_month_name = pd.to_datetime(f"{end_year}-{end_month}-01").strftime("%B")
    
    model_type = "Linear Regression" if use_linear_regression else "Holt-Winters"
    smoothed_status = "with Smoothed Values" if show_smoothed and not use_linear_regression else ""
    main_title = f"{model_type} Forecast {smoothed_status} — {view_mode} view\n({start_month_name} {start_year} to {end_month_name} {end_year})"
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

    style_handles = [
        Line2D([0], [0], color='black', linestyle='-', lw=2, label='Trend'),
        Line2D([0], [0], color='black', linestyle=':', lw=2, label='Smooth'),
        Line2D([0], [0], color='black', linestyle='--', lw=2, label='Forecast'),
        Patch(facecolor='gray', alpha=0.2, label='Interval')
    ]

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
        
    if backtest_info_text:
        ax2.text(0.02, 0.98, f"Backtest Accuracy:\n{backtest_info_text}", transform=ax2.transAxes,
                verticalalignment='top', fontsize=8, bbox=dict(boxstyle="round,pad=0.3", 
                facecolor="lightyellow", alpha=0.7))
    
    elif compare_years and len(compare_years) == 2 and ax2 is not None:
        year1, year2 = compare_years
        older_year = min(year1, year2)
        newer_year = max(year1, year2)
        
        comparison_data = {}
        for year in [older_year, newer_year]:
            year_start = Timestamp(year, 1, 1)
            year_end = Timestamp(year, 12, 31)
            year_data = {}
            for ind in chosen:
                series = df_full[ind].sort_index().dropna()
                year_series = series[(series.index >= year_start) & (series.index <= year_end)]
                if not year_series.empty:
                    if freq != "MS":
                        year_series = year_series.resample(freq).sum()
                    year_data[ind] = year_series
            comparison_data[year] = year_data
        
        for ind in chosen:
            color = colors.get(ind, "black")
            
            if older_year in comparison_data and ind in comparison_data[older_year] and not comparison_data[older_year][ind].empty:
                year_data = comparison_data[older_year][ind]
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
            
            if newer_year in comparison_data and ind in comparison_data[newer_year] and not comparison_data[newer_year][ind].empty:
                year_data = comparison_data[newer_year][ind]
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
        
        ax2.set_title(f"Year Comparison: {older_year} vs {newer_year} (Dotted: {older_year}, Solid: {newer_year})", fontsize=13)
        ax2.set_xlabel(f"Time Period ({view_mode})")
        ax2.set_ylabel("Value")
        ax2.grid(True, alpha=0.3)
        
        if freq in ["MS", "QS"] and comparison_data:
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

        handles, labels = ax1.get_legend_handles_labels()

        seen = {}
        for h, l in zip(handles, labels):
            if l and all(x not in l for x in ["Hist", "Fcst", "Smooth", "Trend", "CI"]):
                seen[l] = h

        indicator_handles = list(seen.values())
        indicator_labels = list(seen.keys())

        style_handles = [
            Line2D([0], [0], color='black', linestyle=':', linewidth=2, label='Smooth'),
            Line2D([0], [0], color='black', linestyle='--', linewidth=2, label='Forecast'),
            Patch(facecolor='gray', alpha=0.2, label='Interval')
        ]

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

    if all_scatter_plots:
        cursor = mplcursors.cursor(all_scatter_plots, hover=True, multiple=False)
        
        @cursor.connect("add")
        def on_add(sel):
            x = sel.target[0]
            y = sel.target[1]
            
            if isinstance(x, pd.Timestamp):
                date_str = x.strftime('%b %Y')
            else:
                date_str = str(x)
            
            value_str = f"{y:,.0f}"
            
            sel.annotation.set_text(f"📅 {date_str}\n📊 {value_str}")
            sel.annotation.get_bbox_patch().set(fc='lightyellow', ec='#333', alpha=0.9, boxstyle='round,pad=0.3')
            sel.annotation.set(fontsize=9, weight='bold')

    fig.tight_layout()
    plt.subplots_adjust(right=0.82)  
    fig.autofmt_xdate()
    return fig, forecasts_out

def open_mismatch_analyzer():

    import mysql.connector
    import pandas as pd
    import tkinter as tk
    from tkinter import ttk, messagebox
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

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

    mismatch_win = tk.Toplevel(root)
    mismatch_win.title("Supply-Demand Mismatch Analyzer")
    mismatch_win.geometry("950x700")
    mismatch_win.configure(bg=ProfessionalTheme.COLORS['background'])

    ttk.Label(mismatch_win, text="📊 Occupational Supply vs. Demand", 
              font=ProfessionalTheme.FONTS['title'],
              foreground=ProfessionalTheme.COLORS['primary'],
              background=ProfessionalTheme.COLORS['background']).pack(pady=(15, 5))

    control_frame = ttk.Frame(mismatch_win, style="Card.TFrame")
    control_frame.pack(fill="x", padx=20, pady=10)

    local_s_year = tk.StringVar(value="2023")
    local_s_month = tk.StringVar(value="01 - January")
    local_e_year = tk.StringVar(value="2026")
    local_e_month = tk.StringVar(value="12 - December")
    top_n_var = tk.IntVar(value=5)  

    months_list = [f"{m:02d} - {pd.to_datetime(f'2000-{m}-01').strftime('%B')}" for m in range(1, 13)]
    years_list = [str(y) for y in range(2023, 2027)]

    ttk.Label(control_frame, text="From:").pack(side="left", padx=(10, 5), pady=10)
    ttk.Combobox(control_frame, textvariable=local_s_month, values=months_list, state="readonly", width=12).pack(side="left", padx=2)
    ttk.Combobox(control_frame, textvariable=local_s_year, values=years_list, state="readonly", width=6).pack(side="left", padx=(0, 15))
    ttk.Label(control_frame, text="To:").pack(side="left", padx=5)
    ttk.Combobox(control_frame, textvariable=local_e_month, values=months_list, state="readonly", width=12).pack(side="left", padx=2)
    ttk.Combobox(control_frame, textvariable=local_e_year, values=years_list, state="readonly", width=6).pack(side="left", padx=(0, 20))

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

        if canvas_widget[0] is not None:
            canvas_widget[0].get_tk_widget().destroy()
            canvas_widget[1].destroy()

        if filtered_df.empty:
            ttk.Label(chart_frame, text=f"No data found between {start_date.strftime('%b %Y')} and {end_date.strftime('%b %Y')}", 
                      foreground=ProfessionalTheme.COLORS['danger']).pack(pady=50)
            return

        agg_df = filtered_df.groupby(['job_title', 'psoc_code'])[['hired_applicants', 'job_vacancies']].sum().reset_index()

        agg_df = agg_df.sort_values(by='job_vacancies', ascending=False).head(top_n_var.get())

        fig, ax = plt.subplots(figsize=(10, 5.5))
        fig.patch.set_facecolor(ProfessionalTheme.COLORS['background'])
        ax.set_facecolor(ProfessionalTheme.COLORS['background'])

        categories = agg_df['job_title'] + "\n(PSOC: " + agg_df['psoc_code'].astype(str) + ")"
        ax.barh(categories, agg_df['hired_applicants'], color='#3498DB', label='Supply (Hired)', height=0.6)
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
        canvas.get_tk_widget().pack()
        canvas_widget[0] = canvas


    ttk.Button(control_frame, text="🔄 Filter Data", style="Primary.TButton", command=draw_mismatch_chart).pack(side="left", padx=10)

    draw_mismatch_chart()
    
def open_mismatch_analyzer():
    import mysql.connector
    import pandas as pd
    import tkinter as tk
    from tkinter import ttk, messagebox
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    try:
        conn = mysql.connector.connect(host="localhost", user="root", password="", database="indicators")
        query = """SELECT year, month, psoc_code, job_title,
                          job_vacancies, placed_applicants 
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

    mismatch_win = tk.Toplevel(root)
    mismatch_win.title("Supply-Demand Mismatch Analyzer")
    mismatch_win.geometry("1050x750")
    mismatch_win.configure(bg=ProfessionalTheme.COLORS['background'])


    ttk.Label(mismatch_win, text="📊 Occupational Supply vs. Demand", 
              font=ProfessionalTheme.FONTS['title'],
              foreground=ProfessionalTheme.COLORS['primary'],
              background=ProfessionalTheme.COLORS['background']).pack(pady=(15, 5))


    control_frame = ttk.Frame(mismatch_win, style="Card.TFrame")
    control_frame.pack(fill="x", padx=20, pady=10)


    local_s_year = tk.StringVar(value="2023")
    local_s_month = tk.StringVar(value="01 - January")
    local_e_year = tk.StringVar(value="2026")
    local_e_month = tk.StringVar(value="12 - December")
    top_n_var = tk.IntVar(value=5) 
    sort_by_var = tk.StringVar(value="job_vacancies")  

    months_list = [f"{m:02d} - {pd.to_datetime(f'2000-{m}-01').strftime('%B')}" for m in range(1, 13)]
    years_list = [str(y) for y in range(2023, 2027)]


    date_frame = ttk.Frame(control_frame)
    date_frame.pack(fill="x", pady=5)
    
    ttk.Label(date_frame, text="From:").pack(side="left", padx=(10, 5))
    ttk.Combobox(date_frame, textvariable=local_s_month, values=months_list, state="readonly", width=12).pack(side="left", padx=2)
    ttk.Combobox(date_frame, textvariable=local_s_year, values=years_list, state="readonly", width=6).pack(side="left", padx=(0, 15))
    ttk.Label(date_frame, text="To:").pack(side="left", padx=5)
    ttk.Combobox(date_frame, textvariable=local_e_month, values=months_list, state="readonly", width=12).pack(side="left", padx=2)
    ttk.Combobox(date_frame, textvariable=local_e_year, values=years_list, state="readonly", width=6).pack(side="left", padx=(0, 20))

    options_frame = ttk.Frame(control_frame)
    options_frame.pack(fill="x", pady=5)
    
    ttk.Label(options_frame, text="Top N:").pack(side="left", padx=5)
    ttk.Spinbox(options_frame, from_=1, to=50, textvariable=top_n_var, width=4).pack(side="left", padx=5)
    
    ttk.Label(options_frame, text="Sort by:").pack(side="left", padx=(20, 5))
    
    ttk.Radiobutton(options_frame, text="🔴 Highest Job Vacancies (Demand)", 
                   variable=sort_by_var, value="job_vacancies").pack(side="left", padx=5)
    ttk.Radiobutton(options_frame, text="🔵 Most Hired (Supply/Placement)", 
                   variable=sort_by_var, value="placed_applicants").pack(side="left", padx=5)

    chart_frame = ttk.Frame(mismatch_win)
    chart_frame.pack(fill="both", expand=True, padx=20, pady=5)

    canvas_widget = [None]

    def draw_mismatch_chart():
        s_y = int(local_s_year.get())
        e_y = int(local_e_year.get())
        s_m = int(local_s_month.get()[:2])
        e_m = int(local_e_month.get()[:2])
        sort_by = sort_by_var.get()
        top_n = top_n_var.get()
        
        start_date = pd.Timestamp(s_y, s_m, 1)
        end_date = pd.Timestamp(e_y, e_m, 1) + pd.offsets.MonthEnd(0)

        mask = (df_live['Date'] >= start_date) & (df_live['Date'] <= end_date)
        filtered_df = df_live.loc[mask]

        if canvas_widget[0] is not None:
            canvas_widget[0].get_tk_widget().destroy()
        
        for widget in chart_frame.winfo_children():
            if isinstance(widget, ttk.Label) and widget.cget('foreground') == ProfessionalTheme.COLORS['danger']:
                widget.destroy()

        if filtered_df.empty:
            ttk.Label(chart_frame, text=f"No data found between {start_date.strftime('%b %Y')} and {end_date.strftime('%b %Y')}", 
                      foreground=ProfessionalTheme.COLORS['danger']).pack(pady=50)
            return

        agg_df = filtered_df.groupby(['job_title', 'psoc_code'])[['placed_applicants', 'job_vacancies']].sum().reset_index()
        
        agg_df['mismatch'] = agg_df['placed_applicants'] - agg_df['job_vacancies']
        
        if sort_by == "job_vacancies":
            agg_df = agg_df.sort_values(by='job_vacancies', ascending=False).head(top_n)
            sort_title = f"Top {top_n} by Highest Job Vacancies (Demand)"
        else:
            agg_df = agg_df.sort_values(by='placed_applicants', ascending=False).head(top_n)
            sort_title = f"Top {top_n} by Most Hired (Supply/Placement)"

        fig, ax = plt.subplots(figsize=(11, 6))
        fig.patch.set_facecolor(ProfessionalTheme.COLORS['background'])
        ax.set_facecolor(ProfessionalTheme.COLORS['background'])

        categories = agg_df['job_title'] + "\n(PSOC: " + agg_df['psoc_code'].astype(str) + ")"
        
        bars_hired = ax.barh(categories, agg_df['placed_applicants'], 
                            color='#3498DB', label='Hired (Supply/Placement)', height=0.6, alpha=0.9)
        bars_vacancies = ax.barh(categories, -agg_df['job_vacancies'], 
                                 color='#E74C3C', label='Vacancies (Demand)', height=0.6, alpha=0.9)

        for i, (hired, vacancies) in enumerate(zip(agg_df['placed_applicants'], agg_df['job_vacancies'])):
            if hired > 0:
                ax.text(hired + max(agg_df['job_vacancies'].max() * 0.02, 5), i, 
                       f'{int(hired):,}', va='center', fontsize=9, fontweight='bold', color='#2980B9')
            if vacancies > 0:
                ax.text(-vacancies - max(agg_df['job_vacancies'].max() * 0.02, 5), i, 
                       f'{int(vacancies):,}', va='center', ha='right', fontsize=9, fontweight='bold', color='#C0392B')

        ax.axvline(0, color='black', linewidth=1.5, alpha=0.7)
        ax.set_xlabel("Number of People", fontsize=11, fontweight='bold')
        ax.set_title(f"Supply-Demand Mismatch Analysis\n{sort_title}\n({start_date.strftime('%b %Y')} to {end_date.strftime('%b %Y')})", 
                     pad=20, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.2, axis='x')
        
        current_ticks = ax.get_xticks()
        ax.set_xticklabels([str(abs(int(tick))) for tick in current_ticks])
        
        total_hired = agg_df['placed_applicants'].sum()
        total_vacancies = agg_df['job_vacancies'].sum()
        total_mismatch = total_hired - total_vacancies
        
        summary_text = f"Total Hired: {total_hired:,} | Total Vacancies: {total_vacancies:,}"
        if total_mismatch > 0:
            summary_text += f" | Surplus: {total_mismatch:,} more hired"
        elif total_mismatch < 0:
            summary_text += f" | Deficit: {abs(total_mismatch):,} more vacancies"
        else:
            summary_text += f" | Balanced"
            
        ax.text(0.5, -0.1, summary_text, transform=ax.transAxes, 
                ha='center', fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.8))
        
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas_widget[0] = canvas

    ttk.Button(control_frame, text="🔄 Filter & Update", 
               style="Primary.TButton", command=draw_mismatch_chart).pack(pady=10)
    
    def on_sort_change(*args):
        draw_mismatch_chart()
    
    sort_by_var.trace_add("write", on_sort_change)
    top_n_var.trace_add("write", on_sort_change)

    draw_mismatch_chart()

def open_data_entry_window():
    """Enhanced data entry window with Excel/CSV file upload capability"""
    
    entry_window = tk.Toplevel(root)
    entry_window.title("PESO Data Entry")
    entry_window.geometry("1200x700")
    entry_window.configure(bg="#f0f4f8")

    tk.Label(entry_window, text="Add Data",
             font=("Segoe UI", 20, "bold"),
             bg="#f0f4f8", fg="#34495e").pack(pady=10)

    main_frame = tk.Frame(entry_window, bg="#f0f4f8")
    main_frame.pack(fill="both", expand=True, padx=15)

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

        occupations = {}
        psoc_to_titles = {}

        for code, desc in psoc_rows:
            occupations[desc] = code
            if code not in psoc_to_titles:
                psoc_to_titles[code] = []
            psoc_to_titles[code].append(desc)

        occupations_lower = {desc.lower(): code for desc, code in occupations.items()}
        occupations_set = set(occupations_lower.keys())

    except Exception as e:
        messagebox.showerror("DB Error", f"Could not fetch jobs: {e}")
        occupations = {}
        occupations_lower = {}
        occupations_set = set()

    tab_data = {}

    # ==================== FLEXIBLE UPLOAD SYSTEM CLASS ====================
    
    class FlexibleUploader:
        """Advanced upload handler with error correction for large files"""
        
        def __init__(self, parent, tab_name, entries_list, refresh_callback):
            self.parent = parent
            self.tab_name = tab_name
            self.entries = entries_list
            self.refresh_callback = refresh_callback
            self.occupations = occupations
            self.occupations_lower = occupations_lower
            self.occupations_set = occupations_set
            self.fuzzy_cache = {}
            self.correction_status = None
            
        def upload_file(self):
            """Main upload handler"""
            file_path = filedialog.askopenfilename(
                title=f"Upload Data for {self.tab_name}",
                filetypes=[
                    ("Excel files", "*.xlsx *.xls"),
                    ("CSV files", "*.csv"),
                    ("All files", "*.*")
                ]
            )
            
            if not file_path:
                return
            
            df = self.read_file(file_path)
            if df is None:
                return
            
            column_mapping = self.detect_columns(df)
            
            if not column_mapping:
                column_mapping = self.show_column_mapper(df)
                if not column_mapping:
                    return
            
            self.process_upload_data(df, column_mapping)
        
        def read_file(self, file_path):
            """Read Excel or CSV file with error handling"""
            try:
                if file_path.endswith('.csv'):
                    try:
                        return pd.read_csv(file_path, encoding='utf-8')
                    except:
                        return pd.read_csv(file_path, encoding='latin1')
                else:
                    return pd.read_excel(file_path, engine='openpyxl')
            except Exception as e:
                messagebox.showerror("Read Error", f"Could not read file:\n{str(e)}")
                return None
        
        def detect_columns(self, df):
            """Auto-detect which columns contain job titles and volumes"""
            job_keywords = ['job', 'title', 'occupation', 'position', 'role', 'description', 'profession', 'career']
            volume_keywords = ['volume', 'count', 'number', 'value', 'total', 'qty', 'quantity', 'headcount', 'employees']
            
            job_col = None
            volume_col = None
            
            for col in df.columns:
                col_lower = col.lower()
                if any(keyword in col_lower for keyword in job_keywords):
                    if job_col is None or len(col_lower) < len(job_col.lower()):
                        job_col = col
                if any(keyword in col_lower for keyword in volume_keywords):
                    if volume_col is None or len(col_lower) < len(volume_col.lower()):
                        volume_col = col
            
            if job_col and volume_col:
                return {'job_title': job_col, 'volume': volume_col}
            return None
        
        def show_column_mapper(self, df):
            """Show UI for manual column mapping"""
            mapper_window = tk.Toplevel(self.parent)
            mapper_window.title("Map Columns")
            mapper_window.geometry("600x500")
            mapper_window.configure(bg="#f0f4f8")
            
            tk.Label(mapper_window, text="Column Mapping", 
                    font=("Segoe UI", 14, "bold"), bg="#f0f4f8").pack(pady=10)
            
            tk.Label(mapper_window, 
                    text="Please identify which columns contain the data:",
                    bg="#f0f4f8").pack()
            
            preview_frame = tk.Frame(mapper_window, bg="white", bd=1, relief="solid")
            preview_frame.pack(fill="both", expand=True, padx=10, pady=10)
            
            preview_container = tk.Frame(preview_frame)
            preview_container.pack(fill="both", expand=True)
            
            preview_scroll = tk.Scrollbar(preview_container)
            preview_scroll.pack(side="right", fill="y")
            
            preview_text = tk.Text(preview_container, height=10, width=70, 
                                   yscrollcommand=preview_scroll.set, font=("Courier", 9))
            preview_text.pack(side="left", fill="both", expand=True)
            preview_scroll.config(command=preview_text.yview)
            
            preview_text.insert("1.0", str(df.head(10).to_string()))
            preview_text.config(state="disabled")
            
            select_frame = tk.Frame(mapper_window, bg="#f0f4f8")
            select_frame.pack(pady=10)
            
            tk.Label(select_frame, text="Job Title Column:", bg="#f0f4f8", 
                    font=("Segoe UI", 10)).grid(row=0, column=0, padx=5, pady=5)
            job_var = tk.StringVar()
            job_combo = ttk.Combobox(select_frame, textvariable=job_var, 
                                    values=list(df.columns), width=30, state="readonly")
            job_combo.grid(row=0, column=1, padx=5, pady=5)
            
            tk.Label(select_frame, text="Volume Column:", bg="#f0f4f8",
                    font=("Segoe UI", 10)).grid(row=1, column=0, padx=5, pady=5)
            volume_var = tk.StringVar()
            volume_combo = ttk.Combobox(select_frame, textvariable=volume_var, 
                                       values=list(df.columns), width=30, state="readonly")
            volume_combo.grid(row=1, column=1, padx=5, pady=5)
            
            result = {}
            
            def confirm():
                if job_var.get() and volume_var.get():
                    result['job_title'] = job_var.get()
                    result['volume'] = volume_var.get()
                    mapper_window.destroy()
                else:
                    messagebox.showerror("Error", "Please select both columns")
            
            ttk.Button(select_frame, text="Confirm Mapping", command=confirm).grid(row=2, column=0, columnspan=2, pady=10)
            
            self.parent.wait_window(mapper_window)
            return result if result else None
        
        def normalize_text(self, text):
            """Normalize text for matching"""
            if not text:
                return ""
            text = text.lower()
            text = ' '.join(text.split())
            import re
            text = re.sub(r'[^\w\s]', '', text)
            return text.strip()
        
        def smart_match(self, job_title):
            """Smart matching with caching"""
            if job_title in self.fuzzy_cache:
                return self.fuzzy_cache[job_title]
            
            normalized = self.normalize_text(job_title)
            
            if normalized in self.occupations_set:
                matched_desc = next(desc for desc in self.occupations if desc.lower() == normalized)
                result = ('matched', matched_desc, self.occupations[matched_desc])
                self.fuzzy_cache[job_title] = result
                return result
            
            from difflib import get_close_matches
            close_matches = get_close_matches(normalized, self.occupations_set, n=3, cutoff=0.65)
            
            if close_matches:
                best_match = close_matches[0]
                matched_desc = next(desc for desc in self.occupations if desc.lower() == best_match)
                suggestions = [next(desc for desc in self.occupations if desc.lower() == m) 
                              for m in close_matches[:3]]
                result = ('fuzzy_matched', matched_desc, self.occupations[matched_desc], suggestions)
                self.fuzzy_cache[job_title] = result
                return result
            
            result = ('unmatched', None, None, list(self.occupations.keys())[:20])
            self.fuzzy_cache[job_title] = result
            return result
        
        def process_upload_data(self, df, column_mapping):
            """Process uploaded data with error handling"""
            job_col = column_mapping['job_title']
            volume_col = column_mapping['volume']
            
            records = []
            error_records = []
            warning_records = []
            
            progress_win = tk.Toplevel(self.parent)
            progress_win.title("Processing Upload")
            progress_win.geometry("500x250")
            progress_win.configure(bg="#f0f4f8")
            
            tk.Label(progress_win, text="Processing file...", 
                    font=("Segoe UI", 12, "bold"), bg="#f0f4f8").pack(pady=15)
            
            progress_bar = ttk.Progressbar(progress_win, length=400, mode='determinate')
            progress_bar.pack(pady=10)
            
            status_label = tk.Label(progress_win, text="Initializing...", bg="#f0f4f8", font=("Segoe UI", 10))
            status_label.pack(pady=5)
            
            total_rows = len(df)
            matched_count = 0
            fuzzy_count = 0
            unmatched_count = 0
            
            for idx, row in df.iterrows():
                current_row = idx + 1
                progress_bar['value'] = (current_row / total_rows) * 100
                status_label.config(text=f"Processing row {current_row:,} of {total_rows:,}")
                progress_win.update_idletasks()
                
                job_title = str(row[job_col]).strip() if pd.notna(row[job_col]) else ""
                volume = row[volume_col]
                
                if pd.isna(volume) or volume == 0:
                    warning_records.append({
                        'row': current_row,
                        'original_title': job_title,
                        'volume': 0,
                        'issue': 'Zero or missing volume - skipped'
                    })
                    continue
                
                try:
                    volume = int(float(volume))
                    if volume <= 0:
                        warning_records.append({
                            'row': current_row,
                            'original_title': job_title,
                            'volume': volume,
                            'issue': 'Invalid volume (must be positive) - skipped'
                        })
                        continue
                except:
                    error_records.append({
                        'row': current_row,
                        'original_title': job_title,
                        'volume': volume,
                        'issue': f'Invalid volume format: {volume}'
                    })
                    continue
                
                if not job_title or job_title == 'nan':
                    error_records.append({
                        'row': current_row,
                        'original_title': '',
                        'volume': volume,
                        'issue': 'Missing job title'
                    })
                    continue
                
                match_result = self.smart_match(job_title)
                match_type = match_result[0]
                
                if match_type == 'matched':
                    records.append({
                        'row': current_row,
                        'original_title': job_title,
                        'matched_title': match_result[1],
                        'code': match_result[2],
                        'volume': volume,
                        'status': 'matched'
                    })
                    matched_count += 1
                elif match_type == 'fuzzy_matched':
                    records.append({
                        'row': current_row,
                        'original_title': job_title,
                        'matched_title': match_result[1],
                        'code': match_result[2],
                        'volume': volume,
                        'status': 'fuzzy_matched',
                        'suggestions': match_result[3]
                    })
                    fuzzy_count += 1
                else:
                    records.append({
                        'row': current_row,
                        'original_title': job_title,
                        'matched_title': None,
                        'code': None,
                        'volume': volume,
                        'status': 'unmatched',
                        'suggestions': match_result[3]
                    })
                    unmatched_count += 1
            
            progress_win.destroy()
            
            # Show results
            result_msg = f"📊 Upload Complete!\n\n"
            result_msg += f"✅ Exact matches: {matched_count}\n"
            result_msg += f"🔄 Fuzzy matches: {fuzzy_count}\n"
            result_msg += f"⚠️ Needs review: {unmatched_count}\n"
            result_msg += f"⏭️ Skipped: {len(warning_records)}\n"
            result_msg += f"❌ Errors: {len(error_records)}\n\n"
            
            if unmatched_count > 0:
                result_msg += f"Records needing review will open in correction window."
                messagebox.showinfo("Upload Summary", result_msg)
                self.show_correction_window(records, warning_records, error_records)
            elif matched_count + fuzzy_count > 0:
                result_msg += f"Do you want to add {matched_count + fuzzy_count} records?"
                if messagebox.askyesno("Upload Complete", result_msg):
                    self.add_records_to_entries(records)
                    self.refresh_callback()
                    messagebox.showinfo("Success", f"Added {len(records)} records!")
        
        def show_correction_window(self, records, warning_records, error_records):
            """Show correction window for unmatched records"""
            correction_win = tk.Toplevel(self.parent)
            correction_win.title("Review and Correct Data")
            correction_win.geometry("1200x700")
            correction_win.configure(bg="#f0f4f8")
            
            # Summary
            summary_frame = tk.Frame(correction_win, bg="#d6eaf8", bd=1, relief="solid")
            summary_frame.pack(fill="x", padx=10, pady=10)
            
            unmatched_records = [r for r in records if r['status'] == 'unmatched']
            matched_records = [r for r in records if r['status'] in ['matched', 'fuzzy_matched']]
            
            summary_text = f"Summary: {len(matched_records)} valid | {len(unmatched_records)} need correction | {len(warning_records)} warnings | {len(error_records)} errors"
            tk.Label(summary_frame, text=summary_text, font=("Segoe UI", 10, "bold"), bg="#d6eaf8").pack(pady=5)
            
            # Notebook for tabs
            notebook = ttk.Notebook(correction_win)
            notebook.pack(fill="both", expand=True, padx=10, pady=10)
            
            # Tab for unmatched records
            if unmatched_records:
                self.create_correction_tab(notebook, unmatched_records, "Needs Correction")
            
            # Tab for valid records
            if matched_records:
                self.create_valid_tab(notebook, matched_records, f"Valid ({len(matched_records)})")
            
            # Buttons
            btn_frame = tk.Frame(correction_win, bg="#f0f4f8")
            btn_frame.pack(fill="x", pady=10)
            
            def add_all():
                all_records = matched_records.copy()
                for tab_id in range(notebook.index("end")):
                    tab = notebook.nametowidget(notebook.tabs()[tab_id])
                    if hasattr(tab, 'get_corrected_records'):
                        all_records.extend(tab.get_corrected_records())
                
                if all_records:
                    self.add_records_to_entries(all_records)
                    self.refresh_callback()
                    messagebox.showinfo("Success", f"Added {len(all_records)} records!")
                    correction_win.destroy()
            
            ttk.Button(btn_frame, text="Add Valid Records", command=add_all, width=20).pack(side="right", padx=10)
            ttk.Button(btn_frame, text="Cancel", command=correction_win.destroy, width=15).pack(side="right", padx=10)
        
        def create_correction_tab(self, notebook, records, tab_name):
            """Create tab for correcting records"""
            frame = tk.Frame(notebook, bg="#ffffff")
            notebook.add(frame, text=tab_name)
            
            corrected_records = []
            
            # Canvas for scrolling
            canvas = tk.Canvas(frame, bg="#ffffff")
            scrollbar = tk.Scrollbar(frame, orient="vertical", command=canvas.yview)
            scrollable_frame = tk.Frame(canvas, bg="#ffffff")
            
            scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
            canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
            canvas.configure(yscrollcommand=scrollbar.set)
            
            canvas.pack(side="left", fill="both", expand=True)
            scrollbar.pack(side="right", fill="y")
            
            # Create rows
            for idx, record in enumerate(records):
                row_frame = tk.Frame(scrollable_frame, bg="white", bd=1, relief="solid")
                row_frame.pack(fill="x", padx=5, pady=2)
                
                tk.Label(row_frame, text=f"Row {record['row']}:", width=8, bg="white").grid(row=0, column=0, padx=5)
                tk.Label(row_frame, text=record['original_title'][:40], bg="#ffe6e6", width=35, anchor="w").grid(row=0, column=1, padx=5)
                tk.Label(row_frame, text=f"Vol: {record['volume']}", bg="white").grid(row=0, column=2, padx=10)
                tk.Label(row_frame, text="→", bg="white", fg="green").grid(row=0, column=3)
                
                # Dropdown for correction
                correction_var = tk.StringVar()
                suggestions = record.get('suggestions', list(self.occupations.keys())[:10])
                combo = ttk.Combobox(row_frame, textvariable=correction_var, values=suggestions, width=40, state="readonly")
                combo.grid(row=0, column=4, padx=5)
                if suggestions:
                    combo.set(suggestions[0])
                
                status_label = tk.Label(row_frame, text="⚠️ Pending", fg="orange", bg="white")
                status_label.grid(row=0, column=5, padx=10)
                
                def update_correction(var, rec, status, frame_widget, corrected_list):
                    selected = var.get()
                    if selected:
                        code = self.occupations.get(selected, "")
                        existing = next((r for r in corrected_list if r['row'] == rec['row']), None)
                        corrected_rec = {
                            'row': rec['row'],
                            'original_title': rec['original_title'],
                            'matched_title': selected,
                            'code': code,
                            'volume': rec['volume'],
                            'status': 'corrected'
                        }
                        if existing:
                            corrected_list.remove(existing)
                        corrected_list.append(corrected_rec)
                        status.config(text="✅ Corrected", fg="green")
                        frame_widget.config(bg="#d4edda")
                
                correction_var.trace('w', lambda *args, v=correction_var, r=record, s=status_label, f=row_frame, cl=corrected_records: 
                                     update_correction(v, r, s, f, cl))
            
            def get_corrected():
                return corrected_records
            
            frame.get_corrected_records = get_corrected
        
        def create_valid_tab(self, notebook, records, tab_name):
            """Create tab for valid records"""
            frame = tk.Frame(notebook, bg="#ffffff")
            notebook.add(frame, text=tab_name)
            
            text_widget = tk.Text(frame, wrap="word")
            text_widget.pack(fill="both", expand=True, padx=10, pady=10)
            
            for record in records:
                text_widget.insert("end", f"Row {record['row']}: {record['original_title']} → {record['matched_title']} (Vol: {record['volume']})\n")
            
            text_widget.config(state="disabled")
        
        def add_records_to_entries(self, records):
            """Add records to entries list"""
            for record in records:
                self.entries.append({
                    "selected": False,
                    "code": record['code'],
                    "occupation": record['matched_title'],
                    "value": record['volume']
                })

    def create_tab(name):
        frame = tk.Frame(notebook, bg="#ffffff")
        notebook.add(frame, text=name)

        entries = []

        input_frame = tk.Frame(frame, bg="#f0f8ff")
        input_frame.pack(fill="x", pady=10)

        occ_var = tk.StringVar()
        code_var = tk.StringVar()
        value_var = tk.StringVar()

        ttk.Label(input_frame, text="Occupation").grid(row=0, column=0, padx=5)
        entry_widget = tk.Entry(input_frame, textvariable=occ_var, width=40)
        entry_widget.grid(row=0, column=1, padx=5)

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

            matches = []
            for desc in occupations.keys():
                if typed in desc.lower():
                    matches.append(desc)

            for m in matches[:10]:
                listbox.insert(tk.END, m)

            if matches:
                listbox.grid()
            else:
                listbox.grid_remove()

        def select_item(event=None):
            if not listbox.curselection():
                return
            selected = listbox.get(listbox.curselection())
            occ_var.set(selected)
            code_var.set(occupations[selected])
            listbox.grid_remove()
        
        entry_widget.bind("<KeyRelease>", update_suggestions)
        listbox.bind("<<ListboxSelect>>", select_item)

        def add_entry():
            val = value_var.get().strip()
            occ_input = occ_var.get().strip()

            if not val or not val.isdigit():
                messagebox.showerror("Error", "Valid volume required", parent=entry_window)
                entry_widget.focus_set()
                return

            if not occ_input:
                messagebox.showerror("Error", "Select an occupation", parent=entry_window)
                entry_widget.focus_set()
                return

            matched_desc = next((desc for desc in occupations if desc.lower() == occ_input.lower()), None)
            if not matched_desc:
                messagebox.showerror("Error", "Invalid occupation")
                return

            entries.append({
                "selected": False,
                "code": occupations[matched_desc],
                "occupation": matched_desc,
                "value": int(val)
            })

            occ_var.set("")
            code_var.set("")
            value_var.set("")
            listbox.grid_remove()
            entry_widget.focus_set()
            refresh_tree()

        ttk.Button(input_frame, text="Add", command=add_entry).grid(row=0, column=6, padx=10)

        table_frame = tk.Frame(frame)
        table_frame.pack(fill="both", expand=True, padx=10, pady=10)

        tree_scroll = tk.Scrollbar(table_frame)
        tree_scroll.pack(side="right", fill="y")

        columns = ("select", "code", "status", "occ", "volume", "edit", "delete")
        tree = ttk.Treeview(table_frame, columns=columns, show="headings", yscrollcommand=tree_scroll.set, selectmode="none")
        
        tree.heading("select", text="")
        tree.heading("code", text="Code")
        tree.heading("status", text="")
        tree.heading("occ", text="Job")
        tree.heading("volume", text="Volume")
        tree.heading("edit", text="Edit")
        tree.heading("delete", text="Delete")

        tree.column("select", width=30, anchor="center")
        tree.column("code", width=70, anchor="center")
        tree.column("status", width=30, anchor="center")
        tree.column("occ", width=400, anchor="center")
        tree.column("volume", width=100, anchor="center")
        tree.column("edit", width=50, anchor="center")
        tree.column("delete", width=50, anchor="center")

        tree.pack(fill="both", expand=True)
        tree_scroll.config(command=tree.yview)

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

        def refresh_tree():
            tree.delete(*tree.get_children())
            any_checked = False
            for i, item in enumerate(entries):
                check = "☑" if item.get("selected", False) else "☐"
                row_id = tree.insert("", "end", values=(check, item.get("code", ""), "", item.get("occupation", ""), f"{item.get('value', 0):,}", "Edit", "X"))
                if item.get("selected"):
                    any_checked = True
            if any_checked:
                delete_selected_btn.pack(side="left", padx=5)
            else:
                delete_selected_btn.pack_forget()

        def delete_selected():
            selected_rows = [i for i, item in enumerate(entries) if item.get("selected", False)]
            if selected_rows and messagebox.askyesno("Delete", f"Delete {len(selected_rows)} row(s)?"):
                for i in reversed(selected_rows):
                    entries.pop(i)
                refresh_tree()

        upload_frame = tk.Frame(frame, bg="#f0f8ff", bd=1, relief="solid")
        upload_frame.pack(fill="x", pady=10, padx=10)

        # Create uploader
        uploader = FlexibleUploader(upload_frame, name, entries, refresh_tree)
        upload_btn = ttk.Button(upload_frame, text="📂 Smart Upload", command=uploader.upload_file, width=20)
        upload_btn.pack(side="left", padx=10, pady=10)

        btn_frame = tk.Frame(frame, bg="#ffffff")
        btn_frame.pack(fill="x", pady=10)
        
        delete_selected_btn = tk.Button(btn_frame, text="Delete Selected", bg="#e74c3c", fg="white", command=delete_selected, width=15)
        tk.Button(btn_frame, text="Submit", bg="#2ecc71", fg="white", 
                    command=lambda: [review_entries(name, entries, month_var, year_var),
                                    entry_window.lift(), 
                                    entry_window.focus_force()], 
                    width=12).pack(side="right", padx=5)
        delete_selected_btn.pack_forget()

        tab_data[name] = entries
        refresh_tree()

    def review_entries(name, entries, month_var, year_var):
        if not month_var.get() or not year_var.get():
            messagebox.showerror("Error", "Select Month & Year")
            entry_window.lift()
            entry_window.focus_force()
            return

        month_num = int(month_var.get())
        month_name = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][month_num - 1]

        combined = defaultdict(int)
        for item in entries:
            key = (item["code"], item["occupation"])
            combined[key] += item["value"]
        
        combined_list = [{"code": k[0], "occupation": k[1], "value": v} for k, v in combined.items()]
        total = sum(i["value"] for i in combined_list)

        review_win = tk.Toplevel(entry_window)
        review_win.title(f"{name} Review")
        review_win.geometry("700x600")
        review_win.configure(bg="#e9eef3")

        review_win.lift()
        review_win.focus_force()
        review_win.grab_set()    
        review_win.transient(entry_window)

        paper = tk.Frame(review_win, bg="white", bd=1, relief="solid")
        paper.pack(fill="both", expand=True, padx=20, pady=20)

        tk.Label(paper, text="DATA SUMMARY REPORT", font=("Segoe UI", 16, "bold"), bg="white", fg="#2c3e50").pack(pady=(10, 5))
        tk.Label(paper, text=f"{name}\nMonth: {month_name}   Year: {year_var.get()}", font=("Segoe UI", 10), bg="white", fg="#555").pack(pady=(0, 10))

        tree_frame = tk.Frame(paper, bg="white")
        tree_frame.pack(fill="both", expand=True, padx=10, pady=10)

        tree_scroll = tk.Scrollbar(tree_frame)
        tree_scroll.pack(side="right", fill="y")

        columns = ("code", "occupation", "value")
        tree = ttk.Treeview(tree_frame, columns=columns, show="headings", yscrollcommand=tree_scroll.set)
        tree.pack(fill="both", expand=True)
        tree_scroll.config(command=tree.yview)

        for col, heading in zip(columns, ["Code", "Occupation", "Total"]):
            tree.heading(col, text=heading)
            tree.column(col, anchor="center", width=200)

        for item in combined_list:
            tree.insert("", "end", values=(item["code"], item["occupation"], f"{item['value']:,}"))

        tk.Label(paper, text=f"TOTAL: {total:,}", font=("Segoe UI", 12, "bold"), bg="white", fg="#27ae60").pack(pady=10)

        # Create btn_frame BEFORE using it in final_submit
        btn_frame = tk.Frame(paper, bg="white")
        btn_frame.pack(fill="x", pady=10, side="bottom")

        def final_submit():
            conn = None
            try:
                conn = mysql.connector.connect(host="localhost", user="root", password="", database="indicators")
                cursor = conn.cursor()
                cursor.execute("SELECT psoc_code, job_title FROM psoc_reference")
                job_map = {desc.strip().lower(): psoc for psoc, desc in cursor.fetchall()}

                month = int(month_var.get())
                year = int(year_var.get())

                for item in combined_list:
                    psoc_code = job_map.get(item["occupation"].strip().lower())
                    if not psoc_code:
                        messagebox.showerror("Error", f"Occupation not found: {item['occupation']}")
                        return

                    value = item["value"]
                    demand_job = value if name == "Job Vacancies" else 0
                    supply_job = value if name == "Registered Applicants" else 0
                    referred = value if name == "Referred Applicants" else 0
                    placed = value if name == "Hired Applicants" else 0

                    cursor.execute("""
                        UPDATE occupational_indicators
                        SET job_vacancies = IFNULL(job_vacancies,0)+%s, 
                            registered_applicants = IFNULL(registered_applicants,0)+%s,
                            referred_applicants = IFNULL(referred_applicants,0)+%s, 
                            placed_applicants = IFNULL(placed_applicants,0)+%s
                        WHERE psoc_code=%s AND job_title=%s AND month=%s AND year=%s
                    """, (demand_job, supply_job, referred, placed, psoc_code, item["occupation"], month, year))

                    if cursor.rowcount == 0:
                        cursor.execute("""
                            INSERT INTO occupational_indicators 
                            (psoc_code, job_title, job_vacancies, registered_applicants, 
                            referred_applicants, placed_applicants, month, year)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """, (psoc_code, item["occupation"], demand_job, supply_job, referred, placed, month, year))

                conn.commit()
                messagebox.showinfo("Success", f"{name} saved!")
                review_win.destroy()
                entry_window.destroy()
                update_chart()
                update_kpi_dashboard()
            except Exception as e:
                messagebox.showerror("Error", str(e))
                if conn:
                    conn.rollback()
            finally:
                if conn:
                    conn.close()
        update_chart()
        update_kpi_dashboard() 
        tk.Button(btn_frame, text="Confirm & Submit", bg="#27ae60", fg="white", width=18, command=final_submit).pack(pady=10)

    notebook = ttk.Notebook(main_frame)
    notebook.pack(fill="both", expand=True)

    create_tab("Job Vacancies")
    create_tab("Registered Applicants")
    create_tab("Referred Applicants")
    create_tab("Hired Applicants")

class SearchableCombobox(ttk.Combobox):
    def __init__(self, master=None, completevalues=None, **kwargs):
        super().__init__(master, **kwargs)
        self.completevalues = completevalues or []
        self['values'] = self.completevalues
        
        self.bind('<KeyRelease>', self._filter_values)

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
        if event.keysym in ('Up', 'Down', 'Left', 'Right', 'Return', 'Escape', 'Tab'):
            return

        typed_text = self.get().lower()
        
        if typed_text == '':
            self['values'] = self.completevalues
        else:
            filtered = [item for item in self.completevalues if typed_text in item.lower()]
            self['values'] = filtered
            
        try:
            self.event_generate('<Down>')
            
            self.focus_set()
            self.icursor(tk.END)
            self.selection_clear()
            
        except tk.TclError:
            pass

def export_analysis_report():
    """Simple export with separate buttons for Data and Chart printing"""
    from tkinter import filedialog, Toplevel, ttk, messagebox
    from datetime import datetime
    import os
    
    df = get_data()
    
    if df.empty:
        messagebox.showwarning("No Data", "No data available to export")
        return
    
    try:
        s_year = int(start_year_var.get())
        s_month = int(start_month_var.get()[:2])
        e_year = int(end_year_var.get())
        e_month = int(end_month_var.get()[:2])
        start_date = pd.Timestamp(s_year, s_month, 1)
        end_date = pd.Timestamp(e_year, e_month, 1)
        date_range_str = f"{start_date.strftime('%b%Y')}-{end_date.strftime('%b%Y')}"
        single_date_str = end_date.strftime("%b%Y").upper()
    except:
        date_range_str = "ALLDATA"
        single_date_str = datetime.now().strftime("%b%Y").upper()
    
    export_win = Toplevel(root)
    export_win.title("Print / Export")
    export_win.geometry("600x500")
    export_win.configure(bg=ProfessionalTheme.COLORS['background'])
    export_win.transient(root)
    export_win.grab_set()
    
    header_frame = ttk.Frame(export_win)
    header_frame.pack(fill="x", padx=20, pady=10)
    
    ttk.Label(header_frame, text="🖨️ Print / Export", 
              font=ProfessionalTheme.FONTS['title']).pack()
    
    notebook = ttk.Notebook(export_win)
    notebook.pack(fill="both", expand=True, padx=20, pady=10)
    
    data_tab = ttk.Frame(notebook)
    notebook.add(data_tab, text="📊 Print Data")
    
    data_frame = ttk.LabelFrame(data_tab, text="Current Data", padding=15)
    data_frame.pack(fill="both", expand=True, padx=10, pady=10)
    
    latest = df.iloc[-1] if not df.empty else pd.Series()
    previous = df.iloc[-2] if len(df) > 1 else latest
    
    trend_text = ""
    if not df.empty and len(df) > 1:
        total_vacancies = latest.get('total_job_vacancies', 0)
        prev_vacancies = previous.get('total_job_vacancies', 0)
        if prev_vacancies > 0:
            vacancy_change = ((total_vacancies - prev_vacancies) / prev_vacancies) * 100
            if vacancy_change < 0:
                trend_text = f"📉 Job Vacancies are DOWN by {abs(vacancy_change):.1f}% compared to last month"
            elif vacancy_change > 0:
                trend_text = f"📈 Job Vacancies are UP by {vacancy_change:.1f}% compared to last month"
            else:
                trend_text = f"➡️ Job Vacancies are STABLE compared to last month"
    
    preview_frame = ttk.Frame(data_frame)
    preview_frame.pack(fill="both", expand=True, pady=10)
    
    scroll_y = ttk.Scrollbar(preview_frame)
    scroll_y.pack(side="right", fill="y")
    scroll_x = ttk.Scrollbar(preview_frame, orient="horizontal")
    scroll_x.pack(side="bottom", fill="x")
    
    tree = ttk.Treeview(preview_frame, yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set, height=8)
    scroll_y.config(command=tree.yview)
    scroll_x.config(command=tree.xview)
    
    columns = ['Date'] + list(df.columns)
    tree['columns'] = columns
    tree['show'] = 'headings'
    
    for col in columns:
        tree.heading(col, text=col)
        tree.column(col, width=120, anchor="center")
    
    display_df = df.tail(12)
    for idx, row in display_df.iterrows():
        values = [idx.strftime('%b %Y')] + [f"{row[col]:,.0f}" for col in df.columns]
        tree.insert('', 'end', values=values)
    
    tree.pack(fill="both", expand=True)
    
    summary_frame = ttk.Frame(data_frame)
    summary_frame.pack(fill="x", pady=10)
    
    if trend_text:
        trend_label = ttk.Label(summary_frame, text=trend_text, 
                                font=ProfessionalTheme.FONTS['body'],
                                foreground=ProfessionalTheme.COLORS['danger'] if "DOWN" in trend_text else 
                                          ProfessionalTheme.COLORS['success'])
        trend_label.pack(anchor="w", pady=2)
    
    latest_date = df.index[-1].strftime('%B %Y') if not df.empty else "No data"
    total_records = len(df)
    
    info_text = f"📅 Latest Data: {latest_date} | 📊 Total Records: {total_records} | 📈 Showing last 12 months"
    ttk.Label(summary_frame, text=info_text, font=ProfessionalTheme.FONTS['small']).pack(anchor="w", pady=2)
    
    def print_data():
        filename = f"DATA_{single_date_str}"
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[
                ("Excel files", "*.xlsx"),
                ("CSV files", "*.csv")
            ],
            initialfile=filename,
            title="Save Data As"
        )
        
        if not file_path:
            return
        
        try:
            export_df = display_df.copy()
            export_df.index = export_df.index.strftime('%b %Y')
            export_df.index.name = 'Date'
            
            if file_path.endswith('.csv'):
                export_df.to_csv(file_path)
            else:
                export_df.to_excel(file_path, engine='openpyxl')
            
            messagebox.showinfo("Success", f"✅ Data saved successfully!\n\n"
                               f"📁 File: {file_path}\n"
                               f"📊 Records: {len(export_df)} months\n"
                               f"{trend_text if trend_text else ''}")
            export_win.destroy()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save:\n\n{str(e)}")
    
    data_print_btn = ttk.Button(data_frame, text="🖨️ PRINT / SAVE DATA", 
                                command=print_data, style="Primary.TButton", width=30)
    data_print_btn.pack(pady=15)
    
    chart_tab = ttk.Frame(notebook)
    notebook.add(chart_tab, text="📈 Print Chart")
    
    chart_frame = ttk.LabelFrame(chart_tab, text="Current Chart", padding=15)
    chart_frame.pack(fill="both", expand=True, padx=10, pady=10)
    
    if canvas is not None:
        preview_container = ttk.Frame(chart_frame)
        preview_container.pack(fill="both", expand=True, pady=10)
        
        fig = canvas.figure
        
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        preview_canvas = FigureCanvasTkAgg(fig, master=preview_container)
        preview_canvas.draw()
        preview_canvas.get_tk_widget().pack(fill="both", expand=True)
        
        chart_info_frame = ttk.Frame(chart_frame)
        chart_info_frame.pack(fill="x", pady=10)
        
        chart_info = ttk.Label(chart_info_frame, 
                               text=f"📊 Chart: {indicator_var.get()} | View: {view_var.get()}\n"
                                    f"📅 Period: {start_date.strftime('%b %Y')} - {end_date.strftime('%b %Y')}",
                               font=ProfessionalTheme.FONTS['body'],
                               justify='center')
        chart_info.pack()
        
    else:
        ttk.Label(chart_frame, text="❌ No chart available to print", 
                 font=ProfessionalTheme.FONTS['body']).pack(pady=50)
    
    def print_chart():
        if canvas is None:
            messagebox.showerror("Error", "No chart available to print")
            return
        
        filename = f"CHART_{single_date_str}"
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg"),
                ("PDF Document", "*.pdf")
            ],
            initialfile=filename,
            title="Save Chart As"
        )
        
        if not file_path:
            return
        
        try:
            fig = canvas.figure
            
            if file_path.endswith('.pdf'):
                fig.savefig(file_path, format='pdf', bbox_inches='tight', facecolor='white')
            elif file_path.endswith('.jpg') or file_path.endswith('.jpeg'):
                fig.savefig(file_path, dpi=300, bbox_inches='tight', facecolor='white', format='jpeg')
            else:
                fig.savefig(file_path, dpi=300, bbox_inches='tight', facecolor='white', format='png')
            
            messagebox.showinfo("Success", f"✅ Chart saved successfully!\n\n"
                               f"📁 File: {file_path}\n"
                               f"📊 Chart: {indicator_var.get()}\n"
                               f"📅 Period: {start_date.strftime('%b %Y')} - {end_date.strftime('%b %Y')}")
            export_win.destroy()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save chart:\n\n{str(e)}")
    
    if canvas is not None:
        chart_print_btn = ttk.Button(chart_frame, text="🖨️ PRINT / SAVE CHART", 
                                     command=print_chart, style="Primary.TButton", width=30)
        chart_print_btn.pack(pady=15)
    else:
        ttk.Button(chart_frame, text="🖨️ PRINT / SAVE CHART", 
                  command=lambda: messagebox.showerror("Error", "No chart available"),
                  style="Primary.TButton", width=30, state="disabled").pack(pady=15)
    
    close_btn = ttk.Button(export_win, text="Close", command=export_win.destroy, width=15)
    close_btn.pack(pady=10)

def detect_anomalies(df=None, sensitivity=2):
    if df is None:
        df = get_data()
    
    anomalies = {}
    for col in df.columns:
        if col in ['total_job_vacancies', 'total_registered_applicants', 
                   'total_referred_applicants', 'total_placed_applicants']:
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            anomalies[col] = df[z_scores > sensitivity]
    
    anomaly_win = tk.Toplevel(root)
    anomaly_win.title("Anomaly Detection Results")
    anomaly_win.geometry("800x400")
    
    text_widget = tk.Text(anomaly_win)
    text_widget.pack(fill="both", expand=True)
    
    for metric, anomalous_data in anomalies.items():
        if not anomalous_data.empty:
            text_widget.insert(tk.END, f"\n{metric} Anomalies:\n")
            text_widget.insert(tk.END, anomalous_data.to_string())
            text_widget.insert(tk.END, "\n" + "="*50 + "\n")
    
    return anomalies

def show_dashboard_summary():
    df = get_data()
    
    dashboard_win = tk.Toplevel(root)
    dashboard_win.title("Executive Dashboard")
    dashboard_win.geometry("1000x600")
    
    latest = df.iloc[-1]
    previous = df.iloc[-2] if len(df) > 1 else latest
    
    metrics = [
        ("Job Vacancies", latest['total_job_vacancies'], 
         ((latest['total_job_vacancies'] - previous['total_job_vacancies']) / previous['total_job_vacancies'] * 100)),
        ("Registered Applicants", latest['total_registered_applicants'],
         ((latest['total_registered_applicants'] - previous['total_registered_applicants']) / previous['total_registered_applicants'] * 100)),
        ("Referred Applicants", latest['total_referred_applicants'],
         ((latest['total_referred_applicants'] - previous['total_referred_applicants']) / previous['total_referred_applicants'] * 100)),
        ("Placed Applicants", latest['total_placed_applicants'],
         ((latest['total_placed_applicants'] - previous['total_placed_applicants']) / previous['total_placed_applicants'] * 100))
    ]
    
    card_frame = ttk.Frame(dashboard_win)
    card_frame.pack(fill="x", padx=20, pady=20)
    
    for i, (label, value, change) in enumerate(metrics):
        card = CardFrame(card_frame, title=label)
        card.grid(row=0, column=i, padx=5, sticky="nsew")
        card_frame.grid_columnconfigure(i, weight=1)
        
        value_label = ttk.Label(card.content_frame, text=f"{value:,}", 
                                font=("Segoe UI", 24, "bold"))
        value_label.pack(pady=10)
        
        change_color = "green" if change >= 0 else "red"
        change_label = ttk.Label(card.content_frame, 
                                 text=f"{change:+.1f}% vs previous month",
                                 foreground=change_color)
        change_label.pack()
    
    fig, ax = plt.subplots(figsize=(10, 4))
    for col in df.columns:
        ax.plot(df.index, df[col], label=col.replace('total_', '').replace('_', ' ').title(), linewidth=2)
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    ax.set_title("Historical Trends")
    ax.grid(True, alpha=0.3)
    
    canvas = FigureCanvasTkAgg(fig, master=dashboard_win)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=20, pady=10)


def setup_styles():
    """Configure modern ttk styles"""
    style = ttk.Style()
    
    style.theme_use('clam')
    
    style.configure('.', 
                   background=ProfessionalTheme.COLORS['background'],
                   foreground=ProfessionalTheme.COLORS['text_dark'],
                   font=ProfessionalTheme.FONTS['body'])
    
    style.configure("Card.TFrame", 
                   background=ProfessionalTheme.COLORS['card_bg'],
                   relief="raised",
                   borderwidth=1)
    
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
    
    style.configure("TLabelframe",
                   background=ProfessionalTheme.COLORS['background'],
                   bordercolor=ProfessionalTheme.COLORS['light'])
    
    style.configure("TLabelframe.Label",
                   background=ProfessionalTheme.COLORS['card_bg'],
                   foreground=ProfessionalTheme.COLORS['primary'],
                   font=ProfessionalTheme.FONTS['subheading'])
    
    style.configure("TCombobox",
                   background=ProfessionalTheme.COLORS['card_bg'],
                   fieldbackground=ProfessionalTheme.COLORS['card_bg'])
    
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
        
        canvas_widget[0] = canvas

    ttk.Button(control_frame, text="Filter", command=draw_chart).pack(side="left", padx=10)

    draw_chart()

def update_kpi_dashboard():
    for widget in kpi_display_frame.winfo_children():
        widget.destroy()
    
    df = get_data()
    
    if df.empty:
        ttk.Label(kpi_display_frame, text="No data available for dashboard", 
                  font=ProfessionalTheme.FONTS['heading']).pack(pady=50)
        return
    
    latest = df.iloc[-1]
    previous = df.iloc[-2] if len(df) > 1 else latest
    
    latest_date = df.index[-1]
    latest_month = latest_date.strftime("%B")
    latest_year = latest_date.strftime("%Y")
    latest_month_year = latest_date.strftime("%B %Y")
    
    cards_container = tk.Frame(kpi_display_frame, bg=ProfessionalTheme.COLORS['background'])
    cards_container.pack(fill="both", expand=True, padx=20, pady=20)
    
    metrics = [
        {"name": "Job Vacancies", 
         "indicator": "total_job_vacancies",
         "icon": "💼",
         "color": ProfessionalTheme.COLORS['chart_blue']},
        
        {"name": "Registered Applicants", 
         "indicator": "total_registered_applicants",
         "icon": "📝",
         "color": ProfessionalTheme.COLORS['chart_orange']},
        
        {"name": "Referred Applicants", 
         "indicator": "total_referred_applicants",
         "icon": "🔄",
         "color": ProfessionalTheme.COLORS['chart_green']},
        
        {"name": "Placed Applicants", 
         "indicator": "total_placed_applicants",
         "icon": "✅",
         "color": ProfessionalTheme.COLORS['chart_red']}
    ]
    
    for i in range(5):
        cards_container.grid_columnconfigure(i, weight=1)
        
        if i == 0:  
            date_card = tk.Frame(cards_container, bg=ProfessionalTheme.COLORS['card_bg'], 
                                relief="solid", bd=1)
            date_card.grid(row=0, column=i, padx=10, pady=10, sticky="nsew")
            
            calendar_icon = tk.Label(date_card, text="📅", font=("Segoe UI", 36), 
                                    bg=ProfessionalTheme.COLORS['card_bg'])
            calendar_icon.pack(pady=(15, 5))
            
            date_label = tk.Label(date_card, text="Latest Data", 
                                 font=("Segoe UI", 11, "bold"),
                                 fg=ProfessionalTheme.COLORS['secondary'],
                                 bg=ProfessionalTheme.COLORS['card_bg'])
            date_label.pack()
            
            month_label = tk.Label(date_card, text=latest_month, 
                                  font=("Segoe UI", 20, "bold"),
                                  fg=ProfessionalTheme.COLORS['accent'],
                                  bg=ProfessionalTheme.COLORS['card_bg'])
            month_label.pack(pady=(8, 2))
            
            year_label = tk.Label(date_card, text=latest_year, 
                                 font=("Segoe UI", 16, "bold"),
                                 fg=ProfessionalTheme.COLORS['primary'],
                                 bg=ProfessionalTheme.COLORS['card_bg'])
            year_label.pack()
        
        else: 
            metric = metrics[i-1]  
            value = latest[metric['indicator']]
            prev_value = previous[metric['indicator']]
            
            if prev_value != 0:
                change_pct = ((value - prev_value) / prev_value) * 100
            else:
                change_pct = 0
            
            card = tk.Frame(cards_container, bg=ProfessionalTheme.COLORS['card_bg'], 
                           relief="solid", bd=1)
            card.grid(row=0, column=i, padx=10, pady=10, sticky="nsew")
            
            icon_label = tk.Label(card, text=metric['icon'], font=("Segoe UI", 36), 
                                 bg=ProfessionalTheme.COLORS['card_bg'])
            icon_label.pack(pady=(15, 5))
            
            title_label = tk.Label(card, text=metric['name'], 
                                  font=("Segoe UI", 11, "bold"),
                                  fg=ProfessionalTheme.COLORS['secondary'],
                                  bg=ProfessionalTheme.COLORS['card_bg'])
            title_label.pack()
            
            value_label = tk.Label(card, text=f"{value:,.0f}", 
                                  font=("Segoe UI", 22, "bold"),
                                  fg=metric['color'],
                                  bg=ProfessionalTheme.COLORS['card_bg'])
            value_label.pack(pady=8)
            
            change_color = ProfessionalTheme.COLORS['success'] if change_pct >= 0 else ProfessionalTheme.COLORS['danger']
            change_symbol = "▲" if change_pct >= 0 else "▼"
            change_label = tk.Label(card, text=f"{change_symbol} {abs(change_pct):.1f}%",
                                   font=("Segoe UI", 10, "bold"),
                                   fg=change_color,
                                   bg=ProfessionalTheme.COLORS['card_bg'])
            change_label.pack()
            
            vs_label = tk.Label(card, text="vs previous month",
                               font=("Segoe UI", 8),
                               fg=ProfessionalTheme.COLORS['secondary'],
                               bg=ProfessionalTheme.COLORS['card_bg'])
            vs_label.pack(pady=(2, 10))
            
            if len(df) > 3:
                recent_trend = df[metric['indicator']].iloc[-3:].values
                if recent_trend[-1] > recent_trend[0]:
                    trend_text = "↗️ Uptrend"
                    trend_color = ProfessionalTheme.COLORS['success']
                elif recent_trend[-1] < recent_trend[0]:
                    trend_text = "↘️ Downtrend"
                    trend_color = ProfessionalTheme.COLORS['danger']
                else:
                    trend_text = "➡️ Stable"
                    trend_color = ProfessionalTheme.COLORS['warning']
                
                trend_label = tk.Label(card, text=trend_text,
                                      font=("Segoe UI", 9),
                                      fg=trend_color,
                                      bg=ProfessionalTheme.COLORS['card_bg'])
                trend_label = tk.Label(card, text=trend_text,
                      font=("Segoe UI", 9),
                      fg=trend_color,
                      bg=ProfessionalTheme.COLORS['card_bg'])
                trend_label.pack(pady=(0, 10), anchor="center", fill="x")

root = tk.Tk()
root.title("Rawr")
root.state("zoomed")

scrollable_frame = ttk.Frame(root)
scrollable_frame.pack(fill="both", expand=True)

def compare_forecast_models():
    """Compare multiple forecasting models side by side"""
    df = get_data()
    
    comparison_win = tk.Toplevel(root)
    comparison_win.title("Model Comparison Dashboard")
    comparison_win.geometry("1200x800")
    
    models = {
        'Holt-Winters': lambda s: enhanced_holt_winters_forecast(s, periods=12),
        'Linear Regression': lambda s: linear_regression_forecast(s, periods=12),
        'Simple Moving Avg': lambda s: (s.rolling(window=3).mean(), {}, None)  # Simplified
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (model_name, model_func) in enumerate(models.items()):
        ax = axes[idx]
        indicator = "total_job_vacancies"
        series = df[indicator].dropna()
        
        if model_name == 'Simple Moving Avg':
            forecast = series.rolling(window=3).mean()
            ax.plot(series.index, series.values, label='Actual', linewidth=2)
            ax.plot(forecast.index, forecast.values, label='SMA(3)', linestyle='--')
        else:
            forecast, _, metrics, _ = model_func(series)
            ax.plot(series.index, series.values, label='Actual', linewidth=2)
            if not forecast.empty:
                ax.plot(forecast.index, forecast.values, label='Forecast', linestyle='--')
        
        ax.set_title(f"{model_name}")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    axes[3].axis('off')
    axes[3].text(0.1, 0.9, "Model Comparison Metrics", fontsize=12, fontweight='bold')
    
    canvas = FigureCanvasTkAgg(fig, master=comparison_win)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)

setup_styles()

root.configure(bg=ProfessionalTheme.COLORS['background'])

main_container = ttk.Frame(scrollable_frame, padding="0")
main_container.pack(fill="both", expand=True)

content_frame = ttk.Frame(main_container)
content_frame.pack(fill="both", expand=True, padx=20, pady=10)

sidebar_container = ttk.Frame(content_frame)
sidebar_container.pack(side="left", fill="both", expand=False, padx=(0, 10))

sidebar_canvas = tk.Canvas(sidebar_container, highlightthickness=0, width=320)
sidebar_scrollbar = ttk.Scrollbar(sidebar_container, orient="vertical", command=sidebar_canvas.yview)
sidebar_canvas.configure(yscrollcommand=sidebar_scrollbar.set)

sidebar_canvas.pack(side="left", fill="both", expand=True)
sidebar_scrollbar.pack(side="right", fill="y")

sidebar = CardFrame(sidebar_canvas, title="Analysis Controls")
sidebar_window = sidebar_canvas.create_window((0, 0), window=sidebar, anchor="nw", width=300)

def configure_sidebar_scroll(event):
    sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all"))
    sidebar_canvas.itemconfig(sidebar_window, width=sidebar_canvas.winfo_width())

sidebar.bind("<Configure>", configure_sidebar_scroll)

def on_sidebar_mousewheel(event):
    sidebar_canvas.yview_scroll(int(-1*(event.delta/120)), "units")

sidebar_canvas.bind("<Enter>", lambda e: sidebar_canvas.bind_all("<MouseWheel>", on_sidebar_mousewheel))
sidebar_canvas.bind("<Leave>", lambda e: sidebar_canvas.unbind_all("<MouseWheel>"))

def on_canvas_configure(event):
    sidebar_canvas.itemconfig(sidebar_window, width=event.width)

sidebar_canvas.bind("<Configure>", on_canvas_configure)

chart_area = CardFrame(content_frame, title="📊 Executive Dashboard")
chart_area.pack(side="right", fill="both", expand=True, padx=(0, 0))

kpi_display_frame = ttk.Frame(chart_area.content_frame)
kpi_display_frame.pack(fill="both", expand=True)

kpi_display_frame = ttk.Frame(chart_area.content_frame)
kpi_display_frame.pack(fill="both", expand=True)

data_section = ttk.LabelFrame(sidebar.content_frame, text="Data Selection", 
                             padding=10)
data_section.pack(fill="x", padx=10, pady=5)

ttk.Label(data_section, text="Indicator:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=2)
indicator_var = tk.StringVar(value="All")
indicator_dropdown = ttk.Combobox(data_section, textvariable=indicator_var,
                                 values=["total_job_vacancies", "total_registered_applicants", 
                                        "total_referred_applicants", "total_placed_applicants", "All"],
                                 state="readonly", width=20)
indicator_dropdown.pack(fill="x", pady=(2, 10))

ttk.Label(data_section, text="View Mode:", font=ProfessionalTheme.FONTS['body']).pack(anchor="w", pady=2)
view_var = tk.StringVar(value="Monthly")
view_dropdown = ttk.Combobox(data_section, textvariable=view_var, 
                            values=["Monthly", "Quarterly", "Yearly"], 
                            state="readonly", width=20)
view_dropdown.pack(fill="x", pady=(2, 10))

date_section = ttk.LabelFrame(sidebar.content_frame, text="Date Range", 
                             padding=10)
date_section.pack(fill="x", padx=10, pady=5)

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
    current_year = pd.Timestamp.now().year
    available_years = [current_year - 1, current_year, current_year + 1]
    default_start_year = current_year - 1
    default_end_year = current_year
    default_start_month = 1
    default_end_month = 12

min_year = min(available_years) if available_years else (pd.Timestamp.now().year - 5)
max_year = max(available_years) + 3 if available_years else (pd.Timestamp.now().year + 3)
year_options = [str(y) for y in range(min_year, max_year + 1)]

month_names = ["January", "February", "March", "April", "May", "June", 
               "July", "August", "September", "October", "November", "December"]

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

model_section = ttk.LabelFrame(sidebar.content_frame, text="Model Configuration", 
                              padding=10)
model_section.pack(fill="x", padx=10, pady=5)

use_linear_regression_var = tk.BooleanVar(value=False)
model_check = ttk.Checkbutton(model_section, text="Use Linear Regression Model", 
                             variable=use_linear_regression_var)
model_check.pack(anchor="w", pady=2)

show_smoothed_var = tk.BooleanVar(value=True)
smoothed_check = ttk.Checkbutton(model_section, text="Show Smoothed Values", 
                                variable=show_smoothed_var)
smoothed_check.pack(anchor="w", pady=2)

advanced_section = ttk.LabelFrame(sidebar.content_frame, text="Advanced Features", 
                                 padding=10)
advanced_section.pack(fill="x", padx=10, pady=5)

show_backtest_var = tk.BooleanVar(value=False)
backtest_check = ttk.Checkbutton(advanced_section, text="Enable Backtesting", 
                                variable=show_backtest_var)
backtest_check.pack(anchor="w", pady=2)

backtest_frame = ttk.Frame(advanced_section)
backtest_frame.pack(fill="x", pady=2)

ttk.Label(backtest_frame, text="Test Date:", font=ProfessionalTheme.FONTS['small']).pack(side="left")
available_dates = sorted(_df.index) if not _df.empty else []
backtest_date_options = [d.strftime('%Y-%m') for d in available_dates[-24:-1]]

backtest_date_var = tk.StringVar(value=backtest_date_options[-1] if backtest_date_options else "")
backtest_date_dd = ttk.Combobox(backtest_frame, textvariable=backtest_date_var, 
                               values=backtest_date_options, state="readonly", width=10)
backtest_date_dd.pack(side="left", padx=5)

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



action_section = ttk.Frame(sidebar.content_frame)
action_section.pack(fill="x", padx=10, pady=20)

data_btn = ttk.Button(action_section, text="➕ Add Data", 
                     style="Primary.TButton", command=open_data_entry_window, width=20)
data_btn.pack(pady=5)

refresh_btn = ttk.Button(action_section, text="🔄 Refresh Chart", 
                        style="Accent.TButton", command=lambda: update_chart(), width=20)
refresh_btn.pack(pady=5)

mismatch_btn = ttk.Button(advanced_section, text="⚖️ Supply-Demand Analyzer", 
                         style="Accent.TButton", command=open_mismatch_analyzer)
mismatch_btn.pack(fill="x", pady=(15, 5))

mismatch_btn = ttk.Button(advanced_section, text="Top Industries", 
                         style="Accent.TButton", command=open_top_industries_chart)
mismatch_btn.pack(fill="x", pady=(15, 5))

export_btn = ttk.Button(action_section, text="📄 Export Report", 
                       command=export_analysis_report, width=20)
export_btn.pack(pady=5)

anomaly_btn = ttk.Button(action_section, text="⚠️ Detect Anomalies", 
                        command=lambda: detect_anomalies(), width=20)
anomaly_btn.pack(pady=5)

global chart_frame
chart_frame = ttk.Frame(chart_area.content_frame)
chart_frame.pack(fill="both", expand=True)
chart_frame.configure(height=500)
canvas = None

def update_chart(*args):
    global canvas, _df 
    _df = get_data()  
    
    update_kpi_dashboard()
    
    try:
        s_year = int(start_year_var.get())
        e_year = int(end_year_var.get())
        s_month = int(start_month_var.get()[:2])
        e_month = int(end_month_var.get()[:2])
    except Exception:
        s_year = default_start_year
        e_year = default_end_year
        s_month = default_start_month
        e_month = default_end_month
    
    start_date = pd.Timestamp(s_year, s_month, 1)
    end_date = pd.Timestamp(e_year, e_month, 1)
    
    if start_date > end_date:
        start_year_var.set(str(e_year))
        end_year_var.set(str(s_year))
        start_month_var.set(end_month_var.get())
        end_month_var.set(start_month_var.get())
        return

    compare_years = None
    if compare_year1_var.get() and compare_year2_var.get():
        try:
            compare_years = [int(compare_year1_var.get()), int(compare_year2_var.get())]
        except ValueError:
            compare_years = None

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

    canvas = FigureCanvasTkAgg(fig, master=chart_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)  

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

update_chart()
update_kpi_dashboard()  
root.mainloop()