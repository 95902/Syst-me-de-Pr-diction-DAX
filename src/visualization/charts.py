"""Plotly chart creation for data visualization."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Optional, List, Dict


def create_candlestick_chart(
    df: pd.DataFrame,
    title: str = "Price Chart",
    show_volume: bool = True,
    show_sma: bool = True,
    sma_periods: List[int] = [20, 50, 200]
) -> go.Figure:
    """
    Create candlestick chart with volume and moving averages.

    Args:
        df: DataFrame with OHLCV data
        title: Chart title
        show_volume: Whether to show volume subplot
        show_sma: Whether to show moving averages
        sma_periods: List of SMA periods to display

    Returns:
        Plotly Figure
    """
    # Create subplots
    if show_volume:
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.7, 0.3],
            subplot_titles=(title, 'Volume')
        )
    else:
        fig = go.Figure()

    # Candlestick
    candlestick = go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price',
        increasing_line_color='#26a69a',
        decreasing_line_color='#ef5350'
    )

    if show_volume:
        fig.add_trace(candlestick, row=1, col=1)
    else:
        fig.add_trace(candlestick)

    # Moving averages
    if show_sma:
        colors = ['orange', 'blue', 'purple']
        for i, period in enumerate(sma_periods):
            col_name = f'SMA_{period}'
            if col_name in df.columns:
                sma_trace = go.Scatter(
                    x=df.index,
                    y=df[col_name],
                    name=f'SMA {period}',
                    line=dict(color=colors[i % len(colors)], width=1.5)
                )
                if show_volume:
                    fig.add_trace(sma_trace, row=1, col=1)
                else:
                    fig.add_trace(sma_trace)

    # Volume
    if show_volume:
        volume_colors = [
            '#26a69a' if df['Close'].iloc[i] >= df['Open'].iloc[i] else '#ef5350'
            for i in range(len(df))
        ]

        volume = go.Bar(
            x=df.index,
            y=df['Volume'],
            name='Volume',
            marker_color=volume_colors,
            showlegend=False
        )
        fig.add_trace(volume, row=2, col=1)

    # Update layout
    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
        height=600,
        template='plotly_white',
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    fig.update_xaxes(title_text="Date", row=2 if show_volume else 1, col=1)
    fig.update_yaxes(title_text="Price (€)", row=1, col=1)

    if show_volume:
        fig.update_yaxes(title_text="Volume", row=2, col=1)

    return fig


def create_rsi_chart(df: pd.DataFrame, title: str = "RSI Indicator") -> go.Figure:
    """
    Create RSI indicator chart.

    Args:
        df: DataFrame with RSI column
        title: Chart title

    Returns:
        Plotly Figure
    """
    fig = go.Figure()

    # RSI line
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['RSI'],
        name='RSI',
        line=dict(color='blue', width=2)
    ))

    # Overbought line (70)
    fig.add_hline(
        y=70,
        line_dash="dash",
        line_color="red",
        annotation_text="Overbought",
        annotation_position="right"
    )

    # Oversold line (30)
    fig.add_hline(
        y=30,
        line_dash="dash",
        line_color="green",
        annotation_text="Oversold",
        annotation_position="right"
    )

    # Middle line (50)
    fig.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.5)

    # Shading
    fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.1, line_width=0)
    fig.add_hrect(y0=0, y1=30, fillcolor="green", opacity=0.1, line_width=0)

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="RSI",
        height=300,
        template='plotly_white',
        hovermode='x unified',
        yaxis=dict(range=[0, 100])
    )

    return fig


def create_macd_chart(df: pd.DataFrame, title: str = "MACD Indicator") -> go.Figure:
    """
    Create MACD indicator chart.

    Args:
        df: DataFrame with MACD columns
        title: Chart title

    Returns:
        Plotly Figure
    """
    fig = go.Figure()

    # MACD line
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['MACD'],
        name='MACD',
        line=dict(color='blue', width=2)
    ))

    # Signal line
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['MACD_Signal'],
        name='Signal',
        line=dict(color='orange', width=2)
    ))

    # Histogram
    colors = ['#26a69a' if val >= 0 else '#ef5350' for val in df['MACD_Hist']]
    fig.add_trace(go.Bar(
        x=df.index,
        y=df['MACD_Hist'],
        name='Histogram',
        marker_color=colors
    ))

    # Zero line
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="MACD",
        height=300,
        template='plotly_white',
        hovermode='x unified'
    )

    return fig


def create_stochastic_chart(df: pd.DataFrame, title: str = "Stochastic Oscillator") -> go.Figure:
    """
    Create Stochastic Oscillator chart.

    Args:
        df: DataFrame with Stochastic columns
        title: Chart title

    Returns:
        Plotly Figure
    """
    fig = go.Figure()

    # %K line
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['Stoch_K'],
        name='%K',
        line=dict(color='blue', width=2)
    ))

    # %D line
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['Stoch_D'],
        name='%D',
        line=dict(color='orange', width=2)
    ))

    # Overbought/Oversold lines
    fig.add_hline(y=80, line_dash="dash", line_color="red", annotation_text="Overbought")
    fig.add_hline(y=20, line_dash="dash", line_color="green", annotation_text="Oversold")

    # Shading
    fig.add_hrect(y0=80, y1=100, fillcolor="red", opacity=0.1, line_width=0)
    fig.add_hrect(y0=0, y1=20, fillcolor="green", opacity=0.1, line_width=0)

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Stochastic",
        height=300,
        template='plotly_white',
        hovermode='x unified',
        yaxis=dict(range=[0, 100])
    )

    return fig


def create_predictions_chart(
    df: pd.DataFrame,
    predictions_df: Optional[pd.DataFrame] = None,
    title: str = "Price Predictions"
) -> go.Figure:
    """
    Create chart showing historical prices and predictions.

    Args:
        df: DataFrame with historical prices
        predictions_df: DataFrame with predictions
        title: Chart title

    Returns:
        Plotly Figure
    """
    fig = go.Figure()

    # Historical prices
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['Close'],
        name='Historical Price',
        line=dict(color='blue', width=2)
    ))

    # Predictions
    if predictions_df is not None:
        fig.add_trace(go.Scatter(
            x=predictions_df['date'],
            y=predictions_df['predicted_price'],
            name='Predicted Price',
            line=dict(color='red', width=2, dash='dash')
        ))

        # Confidence interval
        if 'lower_bound' in predictions_df.columns and 'upper_bound' in predictions_df.columns:
            fig.add_trace(go.Scatter(
                x=predictions_df['date'].tolist() + predictions_df['date'].tolist()[::-1],
                y=predictions_df['upper_bound'].tolist() + predictions_df['lower_bound'].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(255,0,0,0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                name='95% Confidence Interval',
                showlegend=True
            ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price (€)",
        height=500,
        template='plotly_white',
        hovermode='x unified'
    )

    return fig


def create_training_history_chart(history: Dict) -> go.Figure:
    """
    Create chart showing model training history.

    Args:
        history: Training history dictionary

    Returns:
        Plotly Figure
    """
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Loss', 'MAE'),
        vertical_spacing=0.1
    )

    # Loss
    fig.add_trace(
        go.Scatter(y=history['loss'], name='Training Loss', line=dict(color='blue')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(y=history['val_loss'], name='Validation Loss', line=dict(color='orange')),
        row=1, col=1
    )

    # MAE
    fig.add_trace(
        go.Scatter(y=history['mae'], name='Training MAE', line=dict(color='blue')),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(y=history['val_mae'], name='Validation MAE', line=dict(color='orange')),
        row=2, col=1
    )

    fig.update_xaxes(title_text="Epoch", row=2, col=1)
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="MAE", row=2, col=1)

    fig.update_layout(
        height=600,
        template='plotly_white',
        showlegend=True
    )

    return fig


def create_technical_analysis_dashboard(df: pd.DataFrame) -> go.Figure:
    """
    Create comprehensive technical analysis dashboard.

    Args:
        df: DataFrame with all indicators

    Returns:
        Plotly Figure with multiple subplots
    """
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.4, 0.2, 0.2, 0.2],
        subplot_titles=('Price & Volume', 'RSI', 'MACD', 'Stochastic')
    )

    # 1. Price (Candlestick)
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price',
            increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350'
        ),
        row=1, col=1
    )

    # Add SMAs
    if 'SMA_20' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_20'], name='SMA 20', line=dict(color='orange', width=1)), row=1, col=1)
    if 'SMA_50' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], name='SMA 50', line=dict(color='blue', width=1)), row=1, col=1)

    # 2. RSI
    if 'RSI' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], name='RSI', line=dict(color='purple')), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    # 3. MACD
    if 'MACD' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['MACD'], name='MACD', line=dict(color='blue')), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['MACD_Signal'], name='Signal', line=dict(color='orange')), row=3, col=1)

        colors = ['#26a69a' if val >= 0 else '#ef5350' for val in df['MACD_Hist']]
        fig.add_trace(go.Bar(x=df.index, y=df['MACD_Hist'], name='Histogram', marker_color=colors, showlegend=False), row=3, col=1)

    # 4. Stochastic
    if 'Stoch_K' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['Stoch_K'], name='%K', line=dict(color='blue')), row=4, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['Stoch_D'], name='%D', line=dict(color='orange')), row=4, col=1)
        fig.add_hline(y=80, line_dash="dash", line_color="red", row=4, col=1)
        fig.add_hline(y=20, line_dash="dash", line_color="green", row=4, col=1)

    # Update layout
    fig.update_layout(
        height=1000,
        template='plotly_white',
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        showlegend=True
    )

    fig.update_yaxes(title_text="Price (€)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    fig.update_yaxes(title_text="Stochastic", row=4, col=1)
    fig.update_xaxes(title_text="Date", row=4, col=1)

    return fig


def create_correlation_heatmap(df: pd.DataFrame, features: Optional[List[str]] = None) -> go.Figure:
    """
    Create correlation heatmap for features.

    Args:
        df: DataFrame with features
        features: List of features to include. If None, uses all numeric columns.

    Returns:
        Plotly Figure
    """
    if features is None:
        features = df.select_dtypes(include=[np.number]).columns.tolist()

    corr_matrix = df[features].corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values,
        texttemplate='%{text:.2f}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))

    fig.update_layout(
        title="Feature Correlation Matrix",
        height=600,
        width=800,
        template='plotly_white'
    )

    return fig
