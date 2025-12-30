"""
Configuration management
"""
import yaml
import os
from typing import Any, Dict
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Config:
    """Load and manage configuration from YAML files"""
    
    def __init__(self, config_path: str = "configs/pipeline_config.yaml"):
        """
        Initialize configuration
        
        Args:
            config_path: Path to main config file
        """
        self.config_path = config_path
        self.config = self._load_config(config_path)
    
    def _load_config(self, path: str) -> Dict[str, Any]:
        """Load YAML config file"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Loaded configuration from {path}")
        return config
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        
        Args:
            key: Config key (e.g., 'data.test_size')
            default: Default value if key not found
        
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            
            if value is None:
                return default
        
        return value
    
    def update(self, key: str, value: Any):
        """Update configuration value"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
        logger.info(f"Updated config: {key} = {value}")
    
    def save(self, path: str = None):
        """Save configuration to file"""
        save_path = path or self.config_path
        
        with open(save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        logger.info(f"Configuration saved to {save_path}")