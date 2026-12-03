from configparser import ConfigParser
from pathlib import Path


def read_input_file(filepath: Path) -> ConfigParser:
    parser = ConfigParser()
    parser.optionxform = str  # preserve case
    content = filepath.read_text()
    if not content.lstrip().startswith("["):
        content = "[PARAMETERS]\n" + content   # old flat files still work
    parser.read_string(content)
    return parser