import os
from pathlib import Path
from omegaconf import OmegaConf, DictConfig
from dotenv import load_dotenv

load_dotenv()


class MissingCredentialError(RuntimeError):
    pass


def load_scenario(path: str | Path) -> DictConfig:
    return OmegaConf.load(Path(path))


def get_credential(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise MissingCredentialError(
            f"Missing required credential '{name}'. Copy .env.example to .env "
            f"and set {name}=<your key> before running this pipeline."
        )
    return value
