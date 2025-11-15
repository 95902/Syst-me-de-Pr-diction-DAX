"""Data fetcher module for downloading stock data from Yahoo Finance."""

import yfinance as yf
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional
import time
from src.utils.logger import log
from src.utils.config import config


class DataFetcher:
    """Fetches and caches stock data from Yahoo Finance."""

    def __init__(
        self,
        symbol: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize data fetcher.

        Args:
            symbol: Ticker symbol (e.g., ^GDAXI). If None, uses config value.
            cache_dir: Directory for caching data. If None, uses config value.
        """
        self.symbol = symbol or config.get("data.symbol", "^GDAXI")
        self.cache_dir = Path(cache_dir or config.get("data.cache_dir", "data/raw"))
        self.cache_expiry_hours = config.get("data.cache_expiry_hours", 24)

        # Create cache directory if it doesn't exist
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        log.info(f"DataFetcher initialized for symbol: {self.symbol}")

    def _get_cache_path(self, start_date: str, end_date: str) -> Path:
        """
        Get cache file path for given date range.

        Args:
            start_date: Start date string (YYYY-MM-DD)
            end_date: End date string (YYYY-MM-DD)

        Returns:
            Path to cache file
        """
        filename = f"{self.symbol}_{start_date}_{end_date}.parquet"
        # Remove invalid characters from filename
        filename = filename.replace("^", "").replace("/", "_")
        return self.cache_dir / filename

    def _is_cache_valid(self, cache_path: Path) -> bool:
        """
        Check if cached data is still valid (not expired).

        Args:
            cache_path: Path to cache file

        Returns:
            True if cache is valid, False otherwise
        """
        if not cache_path.exists():
            return False

        # Check file age
        file_age_hours = (
            datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        ).total_seconds() / 3600

        return file_age_hours < self.cache_expiry_hours

    def fetch_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        use_cache: bool = True,
        max_retries: int = 3,
    ) -> pd.DataFrame:
        """
        Fetch historical stock data from Yahoo Finance.

        Args:
            start_date: Start date (YYYY-MM-DD). If None, uses config value.
            end_date: End date (YYYY-MM-DD). If None, uses today.
            use_cache: Whether to use cached data if available
            max_retries: Maximum number of retry attempts on failure

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume, Adj Close

        Raises:
            Exception: If data fetch fails after all retries
        """
        # Set default dates
        start_date = start_date or config.get("data.start_date", "2015-01-01")
        end_date = end_date or config.get(
            "data.end_date", datetime.now().strftime("%Y-%m-%d")
        )

        log.info(f"Fetching data for {self.symbol} from {start_date} to {end_date}")

        # Check cache first
        cache_path = self._get_cache_path(start_date, end_date)
        if use_cache and self._is_cache_valid(cache_path):
            log.info(f"Loading data from cache: {cache_path}")
            df = pd.read_parquet(cache_path)
            if self.validate_data(df):
                return df
            else:
                log.warning("Cached data is invalid, fetching fresh data")

        # Fetch data with retry logic
        for attempt in range(max_retries):
            try:
                log.info(
                    f"Downloading data (attempt {attempt + 1}/{max_retries})..."
                )

                ticker = yf.Ticker(self.symbol)
                df = ticker.history(
                    start=start_date,
                    end=end_date,
                    auto_adjust=False,
                    actions=False,
                )

                if df.empty:
                    raise ValueError(f"No data returned for {self.symbol}")

                # Validate data
                if not self.validate_data(df):
                    raise ValueError("Downloaded data failed validation")

                # Save to cache
                df.to_parquet(cache_path, compression="gzip")
                log.info(f"Data cached to: {cache_path}")

                log.info(
                    f"Successfully fetched {len(df)} rows of data for {self.symbol}"
                )
                return df

            except Exception as e:
                log.error(f"Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    log.info(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    log.error(f"All {max_retries} attempts failed")
                    raise

    def update_data(self) -> pd.DataFrame:
        """
        Update existing cached data with latest data (incremental download).

        Returns:
            Updated DataFrame with latest data

        Raises:
            Exception: If no cached data exists or update fails
        """
        log.info("Updating data with latest information...")

        # Find most recent cache file
        cache_files = list(self.cache_dir.glob(f"{self.symbol.replace('^', '')}*.parquet"))

        if not cache_files:
            log.warning("No cached data found, performing full download")
            return self.fetch_data()

        # Load most recent cache
        latest_cache = max(cache_files, key=lambda p: p.stat().st_mtime)
        df_cached = pd.read_parquet(latest_cache)

        # Get last date in cache
        last_date = df_cached.index[-1].strftime("%Y-%m-%d")
        today = datetime.now().strftime("%Y-%m-%d")

        log.info(f"Cached data ends at {last_date}, updating to {today}")

        # Fetch new data
        df_new = self.fetch_data(
            start_date=last_date,
            end_date=today,
            use_cache=False,
        )

        # Combine old and new data (remove duplicates)
        df_combined = pd.concat([df_cached, df_new])
        df_combined = df_combined[~df_combined.index.duplicated(keep="last")]
        df_combined = df_combined.sort_index()

        # Save updated cache
        cache_path = self._get_cache_path(
            df_combined.index[0].strftime("%Y-%m-%d"),
            df_combined.index[-1].strftime("%Y-%m-%d"),
        )
        df_combined.to_parquet(cache_path, compression="gzip")

        log.info(f"Data updated successfully: {len(df_combined)} total rows")
        return df_combined

    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate data integrity.

        Args:
            df: DataFrame to validate

        Returns:
            True if data is valid, False otherwise
        """
        if df is None or df.empty:
            log.error("Data is empty")
            return False

        # Check required columns
        required_cols = ["Open", "High", "Low", "Close", "Volume"]
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            log.error(f"Missing required columns: {missing_cols}")
            return False

        # Check for null values
        null_counts = df[required_cols].isnull().sum()
        if null_counts.any():
            log.warning(f"Found null values: \n{null_counts[null_counts > 0]}")
            # Allow some null values but not too many
            if (null_counts / len(df) > 0.05).any():
                log.error("Too many null values (>5%)")
                return False

        # Check for non-positive prices
        price_cols = ["Open", "High", "Low", "Close"]
        if (df[price_cols] <= 0).any().any():
            log.error("Found non-positive prices")
            return False

        # Check for negative volume
        if (df["Volume"] < 0).any():
            log.error("Found negative volume")
            return False

        # Check High >= Low
        if (df["High"] < df["Low"]).any():
            log.error("Found High < Low")
            return False

        log.info("Data validation passed")
        return True

    def get_latest_price(self) -> float:
        """
        Get most recent close price.

        Returns:
            Latest close price

        Raises:
            Exception: If unable to fetch latest price
        """
        try:
            ticker = yf.Ticker(self.symbol)
            data = ticker.history(period="1d")

            if data.empty:
                raise ValueError(f"No data returned for {self.symbol}")

            latest_price = data["Close"].iloc[-1]
            log.info(f"Latest price for {self.symbol}: {latest_price:.2f}")
            return latest_price

        except Exception as e:
            log.error(f"Error fetching latest price: {e}")
            raise

    def get_info(self) -> dict:
        """
        Get stock/index information.

        Returns:
            Dictionary with stock information
        """
        try:
            ticker = yf.Ticker(self.symbol)
            info = ticker.info
            log.info(f"Retrieved info for {self.symbol}")
            return info
        except Exception as e:
            log.error(f"Error fetching info: {e}")
            return {}

    def clean_old_cache(self, keep_latest: int = 5) -> None:
        """
        Clean old cache files, keeping only the most recent ones.

        Args:
            keep_latest: Number of latest cache files to keep
        """
        cache_files = sorted(
            self.cache_dir.glob(f"{self.symbol.replace('^', '')}*.parquet"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        if len(cache_files) <= keep_latest:
            log.info("No old cache files to clean")
            return

        # Remove old files
        for cache_file in cache_files[keep_latest:]:
            cache_file.unlink()
            log.info(f"Removed old cache file: {cache_file}")

        log.info(f"Cleaned {len(cache_files) - keep_latest} old cache files")
