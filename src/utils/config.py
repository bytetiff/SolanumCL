
import yaml
from pathlib import Path
from typing import Any, Dict
from omegaconf import OmegaConf


def load_config(config_path: str) -> Dict[str, Any]:
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = OmegaConf.load(config_path)

    config_dict = OmegaConf.to_container(cfg, resolve=True)

    return config_dict


def save_config(config: Dict[str, Any], save_path: str):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    print(f"[OK] Config saved: {save_path}")
