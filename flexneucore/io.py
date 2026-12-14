"""Text I/O for model settings."""
def open_with_default_enc(file, mode="r"):
    return open(file, mode, encoding=None if "b" in mode else "utf-8")
