"""
Common functions for the data preprocess scripts
"""
import os


def get_file_name(path):
    """
    Extract the file name without the extension from a path
    """
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    return name
