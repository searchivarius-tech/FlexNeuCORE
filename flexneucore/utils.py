"""Small utilities shared by the ported models."""
import sys


def if_none(input_value, default_value):
    return default_value if input_value is None else input_value


def clear_line_console():
    sys.stdout.write("\033[F\033[K")


class DictToObject:
    def __init__(self, input_dict):
        self.__dict__ = input_dict
