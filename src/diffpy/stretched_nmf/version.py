#!/usr/bin/env python
##############################################################################
#
# (c) 2026 The Trustees of Columbia University in the City of New York.
# (c) 2027 The developers of diffpy.stretched-nmf.
# All rights reserved.
#
# File coded by: Simon Billinge, John Halloran, Billinge Group members,
# and contributors to the diffpy.stretched-nmf project.
#
# See GitHub contributions for a more detailed list of contributors.
# https://github.com/diffpy/diffpy.stretched-nmf/graphs/contributors  # noqa: E501
#
# See LICENSE.rst for license information.
#
##############################################################################
"""Definition of __version__."""

#  We do not use the other three variables, but can be added back if needed.
#  __all__ = ["__date__", "__git_commit__", "__timestamp__", "__version__"]

# obtain version information
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("diffpy.stretched-nmf")
except PackageNotFoundError:
    __version__ = "unknown"
