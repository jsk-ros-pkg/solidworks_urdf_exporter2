"""A fake file system limit: paths over N characters cannot be opened or made.

Works the same on every system, so a test can show what happens at a limit
without building a folder longer than some Windows can make.  ``limit(mp, n)``
also makes :func:`sw2robot.exporter.write_failure.longest_path` answer ``n``,
as it answers Windows' 259 there.
"""
import builtins
import errno
import io
import os

from sw2robot.exporter import write_failure


def _guard(real, n, *names):
    def call(*args, **kwargs):
        for p in args[:len(names)]:
            if isinstance(p, (str, bytes, os.PathLike)) and \
                    len(os.path.abspath(os.fsdecode(p))) > n:
                raise OSError(errno.ENAMETOOLONG, "File name too long",
                              os.fsdecode(p))
        return real(*args, **kwargs)
    return call


def limit(monkeypatch, n):
    """Refuse every path over ``n`` characters (open, mkdir, replace,
    rename) with ``ENAMETOOLONG``, as Windows refuses one over 259."""
    monkeypatch.setattr(write_failure, "longest_path", lambda: n)
    for mod, name, args in ((builtins, "open", 1), (io, "open", 1),
                            (os, "open", 1), (os, "mkdir", 1),
                            (os, "replace", 2), (os, "rename", 2)):
        monkeypatch.setattr(mod, name,
                            _guard(getattr(mod, name), n, *range(args)))
