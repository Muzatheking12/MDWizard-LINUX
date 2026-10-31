import logging
from logging.handlers import RotatingFileHandler
import os
import sys
from pathlib import Path

# Force UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

current_file = Path(__file__)
project_root = current_file.parent.parent.parent.parent
logs_dir = project_root / 'logs'
log_file_path = logs_dir / 'info_eror.log'

os.makedirs(logs_dir, exist_ok=True)

rotating_handler = RotatingFileHandler(
    filename=log_file_path,
    maxBytes=5_000_000,
    backupCount=3,
    encoding="utf-8"
)

formatter = logging.Formatter(
    '%(asctime)s - %(levelname)s - [%(name)s:%(lineno)d] - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

rotating_handler.setFormatter(formatter)

# Use stdout explicitly
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[rotating_handler, console_handler]
)