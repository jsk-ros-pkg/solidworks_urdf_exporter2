"""The failure of a package file that exists but cannot be read.

A missing file is a normal state (a package built without one); an unreadable
or invalid one is not, and must not read as "there is none".  Every reader of a
package file raises this one type for it, so the editor's server can answer it
in one place as the user's to repair, naming the file.
"""


class PackageFileError(ValueError):
    """A package file that exists but cannot be read or parsed."""

    def __init__(self, path, reason):
        super().__init__(f"{path} cannot be read: {reason}")
        self.path = path
        self.reason = reason
