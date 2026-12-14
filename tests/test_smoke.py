import fociscope2d


def test_version():
    assert fociscope2d.__version__.count(".") == 2


def test_error_hierarchy():
    from fociscope2d.errors import ChannelError, MetadataError, ParameterError, ReaderError

    for cls in (ChannelError, MetadataError, ParameterError, ReaderError):
        assert issubclass(cls, fociscope2d.FociscopeError)
