"""Platform-independent UTF-8 text output."""


def open_lf(path_or_fd, mode="w"):
    """Open a file or owned descriptor without platform newline translation."""
    return open(path_or_fd, mode, encoding="utf-8", newline="\n")
