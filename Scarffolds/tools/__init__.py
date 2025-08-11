from .bash import Shell
from .file_io import Editor
from .websearch import WebSearch
from .submit import Submit

tools = {
    "shell": Shell,
    "editor": Editor,
    "websearch": WebSearch,
    "submit": Submit
}