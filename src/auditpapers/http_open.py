"""Opening an HTTP request that carries a key: at the address written, and nowhere else.

    open_without_redirect(request, timeout)    the answer of the request; a redirect raises HTTPError

`urllib.request.urlopen` follows a redirect and copies the request's headers to the new address,
the Authorization header among them. The registries (registries/base.py) and the gateway adapter
(providers/gateway.py) send a key, so both open their requests here.
"""

from __future__ import annotations

import urllib.request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A request is sent to the address written in it and nowhere else: a redirect would carry
    the request's headers, a key among them, to another host, or to the same one in clear."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None                      # urllib then raises the HTTPError of the redirect's status


_OPENER = urllib.request.build_opener(_NoRedirect)


def open_without_redirect(request: urllib.request.Request, timeout: float):
    """The answer of ``request``, as ``urlopen`` gives it; a 3xx answer raises its ``HTTPError``."""
    return _OPENER.open(request, timeout=timeout)
