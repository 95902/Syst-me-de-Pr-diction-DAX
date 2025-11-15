"""Configuration management for DAX Predictor."""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from src.utils.logger import log


class Config:
    """Configuration manager for loading and accessing config values."""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize configuration manager.

        Args:
            config_path: Path to YAML configuration file
        """
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = {}
        self.load_config()

    def load_config(self) -> None:
        """Load configuration from YAML file."""
        try:
            if not self.config_path.exists():
                raise FileNotFoundError(f"Config file not found: {self.config_path}")

            with open(self.config_path, "r") as f:
                self.config = yaml.safe_load(f)

            log.info(f"Configuration loaded from {self.config_path}")
        except Exception as e:
            log.error(f"Error loading configuration: {e}")
            raise

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key (supports nested keys with dot notation).

        Args:
            key: Configuration key (e.g., 'data.symbol' or 'model.training.epochs')
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        keys = key.split(".")
        value = self.config

        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value by key (supports nested keys with dot notation).

        Args:
            key: Configuration key
            value: Value to set
        """
        keys = key.split(".")
        config = self.config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def save_config(self, path: Optional[str] = None) -> None:
        """
        Save configuration to YAML file.

        Args:
            path: Optional path to save to (defaults to original path)
        """
        save_path = Path(path) if path else self.config_path

        try:
            with open(save_path, "w") as f:
                yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
            log.info(f"Configuration saved to {save_path}")
        except Exception as e:
            log.error(f"Error saving configuration: {e}")
            raise

    def __repr__(self) -> str:
        """String representation of config."""
        return f"Config(path={self.config_path}, keys={list(self.config.keys())})"


# Global config instance
config = Config()
