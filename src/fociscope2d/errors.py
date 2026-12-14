"""Exception types. Every message names what the user has to set or fix."""

from __future__ import annotations


class FociscopeError(Exception):
    """Base class for all errors raised by fociscope2d."""


class ParameterError(FociscopeError, ValueError):
    """A parameter is missing, invalid, or inconsistent with the others."""


class ChannelError(FociscopeError, ValueError):
    """A channel given by index or name does not exist in the image."""


class MetadataError(FociscopeError, ValueError):
    """Required metadata (for example pixel size) is missing and no override was given."""


class ReaderError(FociscopeError, OSError):
    """The file cannot be read, or the optional reader package is not installed."""


class MissingExtraError(FociscopeError, ImportError):
    """An optional extra (for example Cellpose or the GUI) is needed but not installed."""
